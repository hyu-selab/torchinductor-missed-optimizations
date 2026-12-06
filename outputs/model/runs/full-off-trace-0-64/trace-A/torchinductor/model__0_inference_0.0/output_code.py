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


# kernel path: /artifact/work/model/cache/full-off/tmpea27n05b/6q/c6qy2e5yvqqlhtifanlnbypq6dyav7zox4ehoohv5fb3255rhiar.py
# Topologically Sorted Source Nodes: [linear_3, view, query_layer, linear_4, view_1, key_layer, linear_5, view_2, value_layer, result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_18, view_3, query_layer_1, linear_19, view_4, key_layer_1, linear_20, view_5, value_layer_1, attn_output_4, linear_33, view_6, query_layer_2, linear_34, view_7, key_layer_2, linear_35, view_8, value_layer_2, attn_output_8], Original ATen: [aten._unsafe_view, aten.view, aten.transpose, aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
# Source node to ATen node mapping:
#   attention_mask => convert_element_type
#   attention_mask_1 => expand
#   attn_output => _scaled_dot_product_efficient_attention, expand_1, full_default_2, full_default_3, where
#   attn_output_4 => _scaled_dot_product_efficient_attention_1, expand_2, full_default_4, full_default_5, where_1
#   attn_output_8 => _scaled_dot_product_efficient_attention_2, expand_3, full_default_6, full_default_7, where_2
#   batch_arange => iota
#   batch_indices => unsqueeze, unsqueeze_1, unsqueeze_2
#   ge => ge
#   getitem_7 => index
#   key_layer => permute_6
#   key_layer_1 => permute_25
#   key_layer_2 => permute_44
#   kv_arange => iota_3
#   kv_indices => unsqueeze_6, unsqueeze_7, unsqueeze_8
#   linear_18 => view_42
#   linear_19 => view_45
#   linear_20 => view_48
#   linear_3 => view_7
#   linear_33 => view_77
#   linear_34 => view_80
#   linear_35 => view_83
#   linear_4 => view_10
#   linear_5 => view_13
#   q_arange => iota_2
#   q_indices => unsqueeze_3, unsqueeze_4, unsqueeze_5
#   query_layer => permute_4
#   query_layer_1 => permute_23
#   query_layer_2 => permute_42
#   result => full_default_1
#   result_1 => bitwise_and
#   result_2 => bitwise_and_1
#   value_layer => permute_8
#   value_layer_1 => permute_27
#   value_layer_2 => permute_46
#   view => view_8
#   view_1 => view_11
#   view_2 => view_14
#   view_3 => view_43
#   view_4 => view_46
#   view_5 => view_49
#   view_6 => view_78
#   view_7 => view_81
#   view_8 => view_84
# Graph fragment:
#   %arg9_1 : Tensor "i64[2, 64][64, 1]cuda:0" = PlaceHolder[target=arg9_1]
#   %view_7 : Tensor "f32[2, 64, 128][8192, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_3, [2, 64, 128]), kwargs = {})
#   %view_8 : Tensor "f32[2, 64, 4, 32][8192, 128, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_7, [2, 64, -1, 32]), kwargs = {})
#   %permute_4 : Tensor "f32[2, 4, 64, 32][8192, 32, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_8, [0, 2, 1, 3]), kwargs = {})
#   %view_10 : Tensor "f32[2, 64, 128][8192, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_4, [2, 64, 128]), kwargs = {})
#   %view_11 : Tensor "f32[2, 64, 4, 32][8192, 128, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_10, [2, 64, -1, 32]), kwargs = {})
#   %permute_6 : Tensor "f32[2, 4, 64, 32][8192, 32, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_11, [0, 2, 1, 3]), kwargs = {})
#   %view_13 : Tensor "f32[2, 64, 128][8192, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_5, [2, 64, 128]), kwargs = {})
#   %view_14 : Tensor "f32[2, 64, 4, 32][8192, 128, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_13, [2, 64, -1, 32]), kwargs = {})
#   %permute_8 : Tensor "f32[2, 4, 64, 32][8192, 32, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_14, [0, 2, 1, 3]), kwargs = {})
#   %full_default_1 : Tensor "b8[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], True), kwargs = {dtype: torch.bool, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %iota_2 : Tensor "i64[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (64,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze_3 : Tensor "i64[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_2, 0), kwargs = {})
#   %unsqueeze_4 : Tensor "i64[1, 1, 64][64, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_3, 1), kwargs = {})
#   %unsqueeze_5 : Tensor "i64[1, 1, 64, 1][64, 64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_4, 3), kwargs = {})
#   %ge : Tensor "b8[1, 1, 64, 1][64, 64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%unsqueeze_5, 0), kwargs = {})
#   %bitwise_and : Tensor "b8[1, 1, 64, 1][64, 64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%full_default_1, %ge), kwargs = {})
#   %convert_element_type : Tensor "b8[2, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%arg9_1, torch.bool), kwargs = {})
#   %iota : Tensor "i64[2][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (2,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze : Tensor "i64[2, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota, 1), kwargs = {})
#   %unsqueeze_1 : Tensor "i64[2, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, 2), kwargs = {})
#   %unsqueeze_2 : Tensor "i64[2, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_1, 3), kwargs = {})
#   %iota_3 : Tensor "i64[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (64,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze_6 : Tensor "i64[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_3, 0), kwargs = {})
#   %unsqueeze_7 : Tensor "i64[1, 1, 64][64, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_6, 1), kwargs = {})
#   %unsqueeze_8 : Tensor "i64[1, 1, 1, 64][64, 64, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_7, 2), kwargs = {})
#   %index : Tensor "b8[2, 1, 1, 64][64, 64, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%convert_element_type, [%unsqueeze_2, %unsqueeze_8]), kwargs = {})
#   %bitwise_and_1 : Tensor "b8[2, 1, 64, 64][4096, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and, %index), kwargs = {})
#   %expand : Tensor "b8[2, 1, 64, 64][4096, 4096, 64, 1]cuda:0"[num_users=24] = call_function[target=torch.ops.aten.expand.default](args = (%bitwise_and_1, [2, -1, 64, 64]), kwargs = {})
#   %full_default_3 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %full_default_2 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -inf), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where : Tensor "f32[2, 1, 64, 64][4096, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%expand, %full_default_3, %full_default_2), kwargs = {})
#   %expand_1 : Tensor "f32[2, 4, 64, 64][4096, 0, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%where, [2, 4, 64, 64]), kwargs = {})
#   %_scaled_dot_product_efficient_attention : [num_users=1] = call_function[target=torch.ops.aten._scaled_dot_product_efficient_attention.default](args = (%permute_4, %permute_6, %permute_8, %expand_1, False), kwargs = {scale: 0.1767766952966369})
#   %view_42 : Tensor "f32[2, 64, 128][8192, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_18, [2, 64, 128]), kwargs = {})
#   %view_43 : Tensor "f32[2, 64, 4, 32][8192, 128, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_42, [2, 64, -1, 32]), kwargs = {})
#   %permute_23 : Tensor "f32[2, 4, 64, 32][8192, 32, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_43, [0, 2, 1, 3]), kwargs = {})
#   %view_45 : Tensor "f32[2, 64, 128][8192, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_19, [2, 64, 128]), kwargs = {})
#   %view_46 : Tensor "f32[2, 64, 4, 32][8192, 128, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_45, [2, 64, -1, 32]), kwargs = {})
#   %permute_25 : Tensor "f32[2, 4, 64, 32][8192, 32, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_46, [0, 2, 1, 3]), kwargs = {})
#   %view_48 : Tensor "f32[2, 64, 128][8192, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_20, [2, 64, 128]), kwargs = {})
#   %view_49 : Tensor "f32[2, 64, 4, 32][8192, 128, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_48, [2, 64, -1, 32]), kwargs = {})
#   %permute_27 : Tensor "f32[2, 4, 64, 32][8192, 32, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_49, [0, 2, 1, 3]), kwargs = {})
#   %full_default_5 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %full_default_4 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -inf), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_1 : Tensor "f32[2, 1, 64, 64][4096, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%expand, %full_default_5, %full_default_4), kwargs = {})
#   %expand_2 : Tensor "f32[2, 4, 64, 64][4096, 0, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%where_1, [2, 4, 64, 64]), kwargs = {})
#   %_scaled_dot_product_efficient_attention_1 : [num_users=1] = call_function[target=torch.ops.aten._scaled_dot_product_efficient_attention.default](args = (%permute_23, %permute_25, %permute_27, %expand_2, False), kwargs = {scale: 0.1767766952966369})
#   %view_77 : Tensor "f32[2, 64, 128][8192, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_33, [2, 64, 128]), kwargs = {})
#   %view_78 : Tensor "f32[2, 64, 4, 32][8192, 128, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_77, [2, 64, -1, 32]), kwargs = {})
#   %permute_42 : Tensor "f32[2, 4, 64, 32][8192, 32, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_78, [0, 2, 1, 3]), kwargs = {})
#   %view_80 : Tensor "f32[2, 64, 128][8192, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_34, [2, 64, 128]), kwargs = {})
#   %view_81 : Tensor "f32[2, 64, 4, 32][8192, 128, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_80, [2, 64, -1, 32]), kwargs = {})
#   %permute_44 : Tensor "f32[2, 4, 64, 32][8192, 32, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_81, [0, 2, 1, 3]), kwargs = {})
#   %view_83 : Tensor "f32[2, 64, 128][8192, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_35, [2, 64, 128]), kwargs = {})
#   %view_84 : Tensor "f32[2, 64, 4, 32][8192, 128, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_83, [2, 64, -1, 32]), kwargs = {})
#   %permute_46 : Tensor "f32[2, 4, 64, 32][8192, 32, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_84, [0, 2, 1, 3]), kwargs = {})
#   %full_default_7 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %full_default_6 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -inf), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_2 : Tensor "f32[2, 1, 64, 64][4096, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%expand, %full_default_7, %full_default_6), kwargs = {})
#   %expand_3 : Tensor "f32[2, 4, 64, 64][4096, 0, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%where_2, [2, 4, 64, 64]), kwargs = {})
#   %_scaled_dot_product_efficient_attention_2 : [num_users=1] = call_function[target=torch.ops.aten._scaled_dot_product_efficient_attention.default](args = (%permute_42, %permute_44, %permute_46, %expand_3, False), kwargs = {scale: 0.1767766952966369})
#   return %buf11,%buf43,%buf75
triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_transpose_unsqueeze_view_where_0 = async_compile.triton('triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_transpose_unsqueeze_view_where_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_transpose_unsqueeze_view_where_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 3, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 197632}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_transpose_unsqueeze_view_where_0(in_ptr0, out_ptr0, out_ptr1, out_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 8192
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x1 = ((xindex // 64) % 64)
    x0 = (xindex % 64)
    x2 = xindex // 4096
    x3 = xindex
    tmp6 = tl.load(in_ptr0 + (x0 + 64*x2), None, eviction_policy='evict_last')
    tmp0 = (x1).to(tl.int64)
    tmp1 = (tmp0).to(tl.int64)
    tmp2 = tl.full([1], 0, tl.int64)
    tmp3 = tmp1 >= tmp2
    tmp4 = tl.full([1], True, tl.int1)
    tmp5 = tmp4 & tmp3
    tmp7 = (tmp6 != 0)
    tmp8 = tmp5 & tmp7
    tmp9 = tl.full([1], 0.0, tl.float32)
    tmp10 = tl.full([1], float("-inf"), tl.float32)
    tmp11 = tl.where(tmp8, tmp9, tmp10)
    tl.store(out_ptr0 + (x3), tmp11, None)
    tl.store(out_ptr1 + (x3), tmp11, None)
    tl.store(out_ptr2 + (x3), tmp11, None)
''', device_str='cuda')


# kernel path: /artifact/work/model/cache/full-off/tmpea27n05b/hy/chyst43xu7osqxrzgj7xvtzv6y6ynhgszhtetq4lpd53c7ezmdyd.py
# Topologically Sorted Source Nodes: [inputs_embeds, getitem_1, pad, getitem_2, pad_1], Original ATen: [aten.embedding, aten.slice, aten.constant_pad_nd]
# Source node to ATen node mapping:
#   getitem_1 => slice_2
#   getitem_2 => slice_3
#   inputs_embeds => embedding
#   pad => constant_pad_nd
#   pad_1 => constant_pad_nd_1
# Graph fragment:
#   %arg0_1 : Tensor "i64[2, 64][64, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %arg2_1 : Tensor "f32[30522, 128][128, 1]cuda:0" = PlaceHolder[target=arg2_1]
#   %embedding : Tensor "f32[2, 64, 128][8192, 128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.embedding.default](args = (%arg2_1, %arg0_1, 0), kwargs = {})
#   %slice_2 : Tensor "f32[2, 63, 128][8192, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%embedding, 1, 1, 9223372036854775807), kwargs = {})
#   %constant_pad_nd : Tensor "f32[2, 64, 128][8192, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%slice_2, [0, 0, 0, 1, 0, 0], 0.0), kwargs = {})
#   %slice_3 : Tensor "f32[2, 63, 128][8192, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%embedding, 1, 0, -1), kwargs = {})
#   %constant_pad_nd_1 : Tensor "f32[2, 64, 128][8192, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%slice_3, [0, 0, 1, 0, 0, 0], 0.0), kwargs = {})
#   return %constant_pad_nd,%embedding,%constant_pad_nd_1
triton_poi_fused_constant_pad_nd_embedding_slice_1 = async_compile.triton('triton_poi_fused_constant_pad_nd_embedding_slice_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_constant_pad_nd_embedding_slice_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 3, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 396288}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_constant_pad_nd_embedding_slice_1(in_ptr0, in_ptr1, out_ptr0, out_ptr1, out_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 16384
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x1 = ((xindex // 128) % 64)
    x2 = xindex // 8192
    x0 = (xindex % 128)
    x3 = xindex // 128
    tmp17 = tl.load(in_ptr0 + (x3), None, eviction_policy='evict_last')
    tmp0 = (x1).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x1).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 63, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (1 + 64*x2 + (x1)), tmp6, eviction_policy='evict_last', other=0.0)
    tl.device_assert(((0 <= tl.broadcast_to(tmp7, [XBLOCK])) & (tl.broadcast_to(tmp7, [XBLOCK]) < 30522)) | ~(tmp6), "index out of bounds: 0 <= tl.broadcast_to(tmp7, [XBLOCK]) < 30522")
    tmp9 = tl.load(in_ptr1 + (x0 + 128*tmp7), tmp6, other=0.0)
    tmp10 = tmp0 >= tmp5
    tmp11 = tl.full([1], 64, tl.int64)
    tmp12 = tmp0 < tmp11
    tmp13 = tl.full([1], 0.0, tl.float32)
    tmp14 = tl.full(tmp13.shape, 0.0, tmp13.dtype)
    tmp15 = tl.where(tmp10, tmp13, tmp14)
    tmp16 = tl.where(tmp6, tmp9, tmp15)
    tl.device_assert((0 <= tmp17) & (tmp17 < 30522), "index out of bounds: 0 <= tmp17 < 30522")
    tmp19 = tl.load(in_ptr1 + (x0 + 128*tmp17), None)
    tmp20 = ((-1) + x1).to(tl.int32)
    tmp21 = tmp20 >= tmp1
    tmp22 = tl.load(in_ptr0 + ((-1) + x3), tmp21, eviction_policy='evict_last', other=0.0)
    tl.device_assert(((0 <= tl.broadcast_to(tmp22, [XBLOCK])) & (tl.broadcast_to(tmp22, [XBLOCK]) < 30522)) | ~(tmp21), "index out of bounds: 0 <= tl.broadcast_to(tmp22, [XBLOCK]) < 30522")
    tmp24 = tl.load(in_ptr1 + (x0 + 128*tmp22), tmp21, other=0.0)
    tl.store(out_ptr0 + (x0 + 384*x3), tmp16, None)
    tl.store(out_ptr1 + (x0 + 384*x3), tmp19, None)
    tl.store(out_ptr2 + (x0 + 384*x3), tmp24, None)
''', device_str='cuda')


# kernel path: /artifact/work/model/cache/full-off/tmpea27n05b/co/ccofe2mh4v42qw4sdjjforcav4qouzoe44nihofmwls6amvzx735.py
# Topologically Sorted Source Nodes: [inputs_embeds_2, position_ids, position_embeddings, add, token_type_ids, token_type_embeddings, embeddings, mul, embeddings_1], Original ATen: [aten.addmm, aten._unsafe_view, aten.slice, aten.embedding, aten.add, aten.zeros, aten.mul]
# Source node to ATen node mapping:
#   add => add
#   embeddings => add_1
#   embeddings_1 => add_2
#   inputs_embeds_2 => add_tensor_289, view_1
#   mul => mul
#   position_embeddings => embedding_1
#   position_ids => slice_1
#   token_type_embeddings => embedding_2
#   token_type_ids => full_default
# Graph fragment:
#   %arg4_1 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=arg4_1]
#   %mm_default_289 : Tensor "f32[128, 512][512, 1]cuda:0" = PlaceHolder[target=mm_default_289]
#   %arg1_1 : Tensor "i64[1, 512][512, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %arg5_1 : Tensor "f32[512, 512][512, 1]cuda:0" = PlaceHolder[target=arg5_1]
#   %arg6_1 : Tensor "f32[2, 512][512, 1]cuda:0" = PlaceHolder[target=arg6_1]
#   %arg7_1 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=arg7_1]
#   %arg8_1 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=arg8_1]
#   %add_tensor_289 : Tensor "f32[128, 512][512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg4_1, %mm_default_289), kwargs = {})
#   %view_1 : Tensor "f32[2, 64, 512][32768, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_289, [2, 64, 512]), kwargs = {})
#   %slice_1 : Tensor "i64[1, 64][512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg1_1, 1, 0, 64), kwargs = {})
#   %embedding_1 : Tensor "f32[1, 64, 512][32768, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%arg5_1, %slice_1), kwargs = {})
#   %add : Tensor "f32[2, 64, 512][32768, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_1, %embedding_1), kwargs = {})
#   %full_default : Tensor "i64[2, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([2, 64], 0), kwargs = {dtype: torch.int64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %embedding_2 : Tensor "f32[2, 64, 512][32768, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%arg6_1, %full_default), kwargs = {})
#   %add_1 : Tensor "f32[2, 64, 512][32768, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add, %embedding_2), kwargs = {})
#   %mul : Tensor "f32[2, 64, 512][32768, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_1, %arg7_1), kwargs = {})
#   %add_2 : Tensor "f32[2, 64, 512][32768, 512, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul, %arg8_1), kwargs = {})
#   return %add_2
triton_poi_fused__unsafe_view_add_addmm_embedding_mul_slice_zeros_2 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_embedding_mul_slice_zeros_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*i64', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_embedding_mul_slice_zeros_2', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 795136}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_embedding_mul_slice_zeros_2(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, xnumel, XBLOCK : tl.constexpr):
    xnumel = 65536
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 512)
    x3 = xindex
    x1 = ((xindex // 512) % 64)
    tmp0 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_out_ptr0 + (x3), None)
    tmp3 = tl.load(in_ptr1 + (x1), None, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr3 + (x0), None, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr4 + (x0), None, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr5 + (x0), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tl.device_assert((0 <= tmp3) & (tmp3 < 512), "index out of bounds: 0 <= tmp3 < 512")
    tmp5 = tl.load(in_ptr2 + (x0 + 512*tmp3), None)
    tmp6 = tmp2 + tmp5
    tmp8 = tmp6 + tmp7
    tmp10 = tmp8 * tmp9
    tmp12 = tmp10 + tmp11
    tl.store(in_out_ptr0 + (x3), tmp12, None)
''', device_str='cuda')


# kernel path: /artifact/work/model/cache/full-off/tmpea27n05b/6p/c6pwrv7ofy6lzbjpzb73obxokflht4d72ezra7xup2q7rsayl4iw.py
# Topologically Sorted Source Nodes: [layer_input_2, mul_2, layer_input_3], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
# Source node to ATen node mapping:
#   layer_input_2 => add_tensor_288, view_5
#   layer_input_3 => add_6
#   mul_2 => mul_2
# Graph fragment:
#   %arg15_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg15_1]
#   %mm_default_288 : Tensor "f32[128, 128][128, 1]cuda:0" = PlaceHolder[target=mm_default_288]
#   %arg16_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg16_1]
#   %arg17_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg17_1]
#   %add_tensor_288 : Tensor "f32[128, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg15_1, %mm_default_288), kwargs = {})
#   %view_5 : Tensor "f32[2, 64, 128][8192, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_288, [2, 64, 128]), kwargs = {})
#   %mul_2 : Tensor "f32[2, 64, 128][8192, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_5, %arg16_1), kwargs = {})
#   %add_6 : Tensor "f32[2, 64, 128][8192, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_2, %arg17_1), kwargs = {})
#   return %add_6
triton_poi_fused__unsafe_view_add_addmm_mul_3 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_mul_3', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_mul_3', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 198144}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_mul_3(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 16384
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 128)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_out_ptr0 + (x2), None)
    tmp3 = tl.load(in_ptr1 + (x0), None, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr2 + (x0), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 * tmp3
    tmp6 = tmp4 + tmp5
    tl.store(in_out_ptr0 + (x2), tmp6, None)
''', device_str='cuda')


# kernel path: /artifact/work/model/cache/full-off/tmpea27n05b/sq/csqorau4mlrv47gkqxn2cl7jpcvnjlaeipg44yj2wkurzwfwlc7z.py
# Topologically Sorted Source Nodes: [layer_outputs, layer_input, mul_1, layer_input_1, add_7, mul_3, layer_outputs_1], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
# Source node to ATen node mapping:
#   add_7 => add_7
#   layer_input => add_tensor_286, view_3
#   layer_input_1 => add_5
#   layer_outputs => add_tensor_287, view_18
#   layer_outputs_1 => add_8
#   mul_1 => mul_1
#   mul_3 => mul_3
# Graph fragment:
#   %arg25_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg25_1]
#   %mm_default_287 : Tensor "f32[128, 128][128, 1]cuda:0" = PlaceHolder[target=mm_default_287]
#   %arg11_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg11_1]
#   %mm_default_286 : Tensor "f32[128, 128][128, 1]cuda:0" = PlaceHolder[target=mm_default_286]
#   %arg12_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg12_1]
#   %arg13_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg13_1]
#   %arg26_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg26_1]
#   %arg27_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg27_1]
#   %add_tensor_287 : Tensor "f32[128, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg25_1, %mm_default_287), kwargs = {})
#   %view_18 : Tensor "f32[2, 64, 128][8192, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_287, [2, 64, 128]), kwargs = {})
#   %add_tensor_286 : Tensor "f32[128, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg11_1, %mm_default_286), kwargs = {})
#   %view_3 : Tensor "f32[2, 64, 128][8192, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_286, [2, 64, 128]), kwargs = {})
#   %mul_1 : Tensor "f32[2, 64, 128][8192, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_3, %arg12_1), kwargs = {})
#   %add_5 : Tensor "f32[2, 64, 128][8192, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %arg13_1), kwargs = {})
#   %add_7 : Tensor "f32[2, 64, 128][8192, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_18, %add_5), kwargs = {})
#   %mul_3 : Tensor "f32[2, 64, 128][8192, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_7, %arg26_1), kwargs = {})
#   %add_8 : Tensor "f32[2, 64, 128][8192, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_3, %arg27_1), kwargs = {})
#   return %add_8
triton_poi_fused__unsafe_view_add_addmm_mul_4 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_mul_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_mul_4', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 265216}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_mul_4(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, xnumel, XBLOCK : tl.constexpr):
    xnumel = 16384
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 128)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_out_ptr0 + (x2), None)
    tmp3 = tl.load(in_ptr1 + (x0), None, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr2 + (x2), None)
    tmp6 = tl.load(in_ptr3 + (x0), None, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr4 + (x0), None, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr5 + (x0), None, eviction_policy='evict_last')
    tmp13 = tl.load(in_ptr6 + (x0), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp5 = tmp3 + tmp4
    tmp7 = tmp5 * tmp6
    tmp9 = tmp7 + tmp8
    tmp10 = tmp2 + tmp9
    tmp12 = tmp10 * tmp11
    tmp14 = tmp12 + tmp13
    tl.store(in_out_ptr0 + (x2), tmp14, None)
''', device_str='cuda')


# kernel path: /artifact/work/model/cache/full-off/tmpea27n05b/w4/cw4mzhee6hvmuwfhqkrn7bpqoloavwqagjeinlwmji4iqfjr5jod.py
# Topologically Sorted Source Nodes: [hidden_states, hidden_states_1], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
# Source node to ATen node mapping:
#   hidden_states => add_tensor_285, view_20
#   hidden_states_1 => relu
# Graph fragment:
#   %arg29_1 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=arg29_1]
#   %mm_default_285 : Tensor "f32[128, 512][512, 1]cuda:0" = PlaceHolder[target=mm_default_285]
#   %add_tensor_285 : Tensor "f32[128, 512][512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg29_1, %mm_default_285), kwargs = {})
#   %view_20 : Tensor "f32[2, 64, 512][32768, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_285, [2, 64, 512]), kwargs = {})
#   %relu : Tensor "f32[2, 64, 512][32768, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%view_20,), kwargs = {})
#   return %relu
triton_poi_fused__unsafe_view_addmm_relu_5 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_relu_5', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_relu_5', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 788480}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_relu_5(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 65536
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 512)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_out_ptr0 + (x2), None)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1], 0, tl.int32)
    tmp4 = tl.maximum(tmp3, tmp2, tl.PropagateNan.ALL)
    tl.store(in_out_ptr0 + (x2), tmp4, None)
''', device_str='cuda')


# kernel path: /artifact/work/model/cache/full-off/tmpea27n05b/uw/cuwcijpn6gs326s4rs3s5n3p6jqe6l4dag7ecqreftiwph4wbzdh.py
# Topologically Sorted Source Nodes: [layer_outputs_2, add_9, mul_4, layer_outputs_3], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
# Source node to ATen node mapping:
#   add_9 => add_9
#   layer_outputs_2 => add_tensor_284, view_22
#   layer_outputs_3 => add_10
#   mul_4 => mul_4
# Graph fragment:
#   %arg31_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg31_1]
#   %mm_default_284 : Tensor "f32[128, 128][128, 1]cuda:0" = PlaceHolder[target=mm_default_284]
#   %add_8 : Tensor "f32[2, 64, 128][8192, 128, 1]cuda:0" = PlaceHolder[target=add_8]
#   %arg32_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg32_1]
#   %arg33_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg33_1]
#   %add_tensor_284 : Tensor "f32[128, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg31_1, %mm_default_284), kwargs = {})
#   %view_22 : Tensor "f32[2, 64, 128][8192, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_284, [2, 64, 128]), kwargs = {})
#   %add_9 : Tensor "f32[2, 64, 128][8192, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_22, %add_8), kwargs = {})
#   %mul_4 : Tensor "f32[2, 64, 128][8192, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_9, %arg32_1), kwargs = {})
#   %add_10 : Tensor "f32[2, 64, 128][8192, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_4, %arg33_1), kwargs = {})
#   return %add_10
triton_poi_fused__unsafe_view_add_addmm_mul_6 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_mul_6', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_mul_6', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 263680}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_mul_6(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 16384
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 128)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_out_ptr0 + (x2), None)
    tmp3 = tl.load(in_ptr1 + (x2), None)
    tmp5 = tl.load(in_ptr2 + (x0), None, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr3 + (x0), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 + tmp3
    tmp6 = tmp4 * tmp5
    tmp8 = tmp6 + tmp7
    tl.store(in_out_ptr0 + (x2), tmp8, None)
''', device_str='cuda')


# kernel path: /artifact/work/model/cache/full-off/tmpea27n05b/g2/cg2orkqmwdwcjas45zc3ertxx4no4kgfy7wmssffsvllb35qkgb3.py
# Topologically Sorted Source Nodes: [layer_outputs_8, add_17, mul_8, layer_outputs_10], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
# Source node to ATen node mapping:
#   add_17 => add_17
#   layer_outputs_10 => add_18
#   layer_outputs_8 => add_tensor_277, view_36
#   mul_8 => mul_8
# Graph fragment:
#   %arg53_1 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=arg53_1]
#   %mm_default_277 : Tensor "f32[128, 512][512, 1]cuda:0" = PlaceHolder[target=mm_default_277]
#   %add_2 : Tensor "f32[2, 64, 512][32768, 512, 1]cuda:0" = PlaceHolder[target=add_2]
#   %arg54_1 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=arg54_1]
#   %arg55_1 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=arg55_1]
#   %add_tensor_277 : Tensor "f32[128, 512][512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg53_1, %mm_default_277), kwargs = {})
#   %view_36 : Tensor "f32[2, 64, 512][32768, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_277, [2, 64, 512]), kwargs = {})
#   %add_17 : Tensor "f32[2, 64, 512][32768, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_36, %add_2), kwargs = {})
#   %mul_8 : Tensor "f32[2, 64, 512][32768, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_17, %arg54_1), kwargs = {})
#   %add_18 : Tensor "f32[2, 64, 512][32768, 512, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_8, %arg55_1), kwargs = {})
#   return %add_18
triton_poi_fused__unsafe_view_add_addmm_mul_7 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_mul_7', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_mul_7', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1054720}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_mul_7(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 65536
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 512)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_out_ptr0 + (x2), None)
    tmp3 = tl.load(in_ptr1 + (x2), None)
    tmp5 = tl.load(in_ptr2 + (x0), None, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr3 + (x0), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 + tmp3
    tmp6 = tmp4 * tmp5
    tmp8 = tmp6 + tmp7
    tl.store(in_out_ptr0 + (x2), tmp8, None)
''', device_str='cuda')


# kernel path: /artifact/work/model/cache/full-off/tmpea27n05b/ee/ceest5m3675ydbhw5td2dx5mhxfdq5jn5vo7ax2rppyr6dyivarm.py
# Topologically Sorted Source Nodes: [hidden_states_192, hidden_states_193, hidden_states_194], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.native_layer_norm]
# Source node to ATen node mapping:
#   hidden_states_192 => add_tensor, view_843
#   hidden_states_193 => relu_96
#   hidden_states_194 => add_341, add_342, mul_193, mul_194, rsqrt, sub, var_mean
# Graph fragment:
#   %arg1115_1 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=arg1115_1]
#   %mm_default : Tensor "f32[128, 512][512, 1]cuda:0" = PlaceHolder[target=mm_default]
#   %getitem_97 : Tensor "f32[2, 64, 1][64, 1, 128]cuda:0" = PlaceHolder[target=getitem_97]
#   %buf776 : Tensor "f32[2, 64, 1][64, 1, 128]cuda:0" = PlaceHolder[target=buf776]
#   %arg1116_1 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=arg1116_1]
#   %arg1117_1 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=arg1117_1]
#   %add_tensor : Tensor "f32[128, 512][512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg1115_1, %mm_default), kwargs = {})
#   %view_843 : Tensor "f32[2, 64, 512][32768, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor, [2, 64, 512]), kwargs = {})
#   %relu_96 : Tensor "f32[2, 64, 512][32768, 512, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%view_843,), kwargs = {})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%relu_96, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub : Tensor "f32[2, 64, 512][32768, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%relu_96, %getitem_97), kwargs = {})
#   %add_341 : Tensor "f32[2, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_96, 1e-12), kwargs = {})
#   %rsqrt : Tensor "f32[2, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_341,), kwargs = {})
#   %mul_193 : Tensor "f32[2, 64, 512][32768, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_194 : Tensor "f32[2, 64, 512][32768, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_193, %arg1116_1), kwargs = {})
#   %add_342 : Tensor "f32[2, 64, 512][32768, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_194, %arg1117_1), kwargs = {})
#   return %getitem_97,%buf776,%add_342
triton_per_fused__unsafe_view_addmm_native_layer_norm_relu_8 = async_compile.triton('triton_per_fused__unsafe_view_addmm_native_layer_norm_relu_8', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 128, 'r0_': 512},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_addmm_native_layer_norm_relu_8', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 792576}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_addmm_native_layer_norm_relu_8(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 128
    r0_numel = 512
    R0_BLOCK: tl.constexpr = 512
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
    tmp0 = tl.load(in_ptr0 + (r0_1), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_out_ptr0 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp27 = tl.load(in_ptr1 + (r0_1), None, eviction_policy='evict_last')
    tmp29 = tl.load(in_ptr2 + (r0_1), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1, 1], 0, tl.int32)
    tmp4 = tl.maximum(tmp3, tmp2, tl.PropagateNan.ALL)
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(xmask, tmp5, 0)
    tmp8 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
    tmp10 = tl.where(xmask, tmp8, 0)
    tmp11 = tl.sum(tmp10, 1)[:, None].to(tl.float32)
    tmp12 = (tl.full([1, 1], 512, tl.int32)).to(tl.float32)
    tmp13 = (tmp11 / tmp12)
    tmp14 = tmp5 - tmp13
    tmp15 = tmp14 * tmp14
    tmp16 = tl.broadcast_to(tmp15, [XBLOCK, R0_BLOCK])
    tmp18 = tl.where(xmask, tmp16, 0)
    tmp19 = tl.sum(tmp18, 1)[:, None].to(tl.float32)
    tmp20 = tmp4 - tmp13
    tmp21 = tl.full([1, 1], 512.0, tl.float32)
    tmp22 = (tmp19 / tmp21)
    tmp23 = tl.full([1, 1], 1e-12, tl.float32)
    tmp24 = tmp22 + tmp23
    tmp25 = libdevice.rsqrt(tmp24)
    tmp26 = tmp20 * tmp25
    tmp28 = tmp26 * tmp27
    tmp30 = tmp28 + tmp29
    tl.store(in_out_ptr0 + (r0_1 + 512*x0), tmp30, xmask)
''', device_str='cuda')


# kernel path: /artifact/work/model/cache/full-off/tmpea27n05b/or/cor7qyyjoqegb5ryojoud4hcct47cdsmcotlvckbx3tbzn7hnzi6.py
# Topologically Sorted Source Nodes: [t, cat_1], Original ATen: [aten.t, aten.cat]
# Source node to ATen node mapping:
#   cat_1 => cat_1
#   t => permute_458
# Graph fragment:
#   %arg2_1 : Tensor "f32[30522, 128][128, 1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg1118_1 : Tensor "f32[384, 30522][30522, 1]cuda:0" = PlaceHolder[target=arg1118_1]
#   %permute_458 : Tensor "f32[128, 30522][1, 128]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%arg2_1, [1, 0]), kwargs = {})
#   %cat_1 : Tensor "f32[512, 30522][30522, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%permute_458, %arg1118_1],), kwargs = {})
#   return %cat_1
triton_poi_fused_cat_t_9 = async_compile.triton('triton_poi_fused_cat_t_9', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 512, 'x': 32768}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_cat_t_9', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 15627264, 'x': 171899904}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_t_9(in_ptr0, in_ptr1, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 512
    xnumel = 30522
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    y0 = yindex
    x1 = xindex
    tmp0 = (y0).to(tl.int32)
    tmp1 = tl.full([1, 1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (y0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1, 1], 128, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (128*x1 + (y0)), tmp6 & xmask & ymask, eviction_policy='evict_last', other=0.0)
    tmp8 = tmp0 >= tmp5
    tmp9 = tl.full([1, 1], 512, tl.int64)
    tmp10 = tmp0 < tmp9
    tmp11 = tl.load(in_ptr1 + (x1 + 30522*((-128) + y0)), tmp8 & xmask & ymask, other=0.0)
    tmp12 = tl.where(tmp6, tmp7, tmp11)
    tl.store(out_ptr0 + (x1 + 30528*y0), tmp12, xmask & ymask)
''', device_str='cuda')


# kernel path: /artifact/work/model/cache/full-off/tmpea27n05b/65/c65dqeaxg5v2txszw67lqykyb5dcq42ud6ay3sxrl7hgeg4tz25n.py
# Topologically Sorted Source Nodes: [hidden_states_195, hidden_states_196], Original ATen: [aten._unsafe_view, aten.add]
# Source node to ATen node mapping:
#   hidden_states_195 => view_845
#   hidden_states_196 => add_343
# Graph fragment:
#   %mm : Tensor "f32[128, 30522][30522, 1]cuda:0" = PlaceHolder[target=mm]
#   %arg1119_1 : Tensor "f32[30522][1]cuda:0" = PlaceHolder[target=arg1119_1]
#   %view_845 : Tensor "f32[2, 64, 30522][1953408, 30522, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm, [2, 64, 30522]), kwargs = {})
#   %add_343 : Tensor "f32[2, 64, 30522][1953408, 30522, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_845, %arg1119_1), kwargs = {})
#   return %add_343
triton_poi_fused__unsafe_view_add_10 = async_compile.triton('triton_poi_fused__unsafe_view_add_10', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4194304}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_10', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 47003880}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_10(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 3906816
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 30522)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tl.store(in_out_ptr0 + (x2), tmp2, xmask)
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
        arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, arg256_1, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1, arg269_1, arg270_1, arg271_1, arg272_1, arg273_1, arg274_1, arg275_1, arg276_1, arg277_1, arg278_1, arg279_1, arg280_1, arg281_1, arg282_1, arg283_1, arg284_1, arg285_1, arg286_1, arg287_1, arg288_1, arg289_1, arg290_1, arg291_1, arg292_1, arg293_1, arg294_1, arg295_1, arg296_1, arg297_1, arg298_1, arg299_1, arg300_1, arg301_1, arg302_1, arg303_1, arg304_1, arg305_1, arg306_1, arg307_1, arg308_1, arg309_1, arg310_1, arg311_1, arg312_1, arg313_1, arg314_1, arg315_1, arg316_1, arg317_1, arg318_1, arg319_1, arg320_1, arg321_1, arg322_1, arg323_1, arg324_1, arg325_1, arg326_1, arg327_1, arg328_1, arg329_1, arg330_1, arg331_1, arg332_1, arg333_1, arg334_1, arg335_1, arg336_1, arg337_1, arg338_1, arg339_1, arg340_1, arg341_1, arg342_1, arg343_1, arg344_1, arg345_1, arg346_1, arg347_1, arg348_1, arg349_1, arg350_1, arg351_1, arg352_1, arg353_1, arg354_1, arg355_1, arg356_1, arg357_1, arg358_1, arg359_1, arg360_1, arg361_1, arg362_1, arg363_1, arg364_1, arg365_1, arg366_1, arg367_1, arg368_1, arg369_1, arg370_1, arg371_1, arg372_1, arg373_1, arg374_1, arg375_1, arg376_1, arg377_1, arg378_1, arg379_1, arg380_1, arg381_1, arg382_1, arg383_1, arg384_1, arg385_1, arg386_1, arg387_1, arg388_1, arg389_1, arg390_1, arg391_1, arg392_1, arg393_1, arg394_1, arg395_1, arg396_1, arg397_1, arg398_1, arg399_1, arg400_1, arg401_1, arg402_1, arg403_1, arg404_1, arg405_1, arg406_1, arg407_1, arg408_1, arg409_1, arg410_1, arg411_1, arg412_1, arg413_1, arg414_1, arg415_1, arg416_1, arg417_1, arg418_1, arg419_1, arg420_1, arg421_1, arg422_1, arg423_1, arg424_1, arg425_1, arg426_1, arg427_1, arg428_1, arg429_1, arg430_1, arg431_1, arg432_1, arg433_1, arg434_1, arg435_1, arg436_1, arg437_1, arg438_1, arg439_1, arg440_1, arg441_1, arg442_1, arg443_1, arg444_1, arg445_1, arg446_1, arg447_1, arg448_1, arg449_1, arg450_1, arg451_1, arg452_1, arg453_1, arg454_1, arg455_1, arg456_1, arg457_1, arg458_1, arg459_1, arg460_1, arg461_1, arg462_1, arg463_1, arg464_1, arg465_1, arg466_1, arg467_1, arg468_1, arg469_1, arg470_1, arg471_1, arg472_1, arg473_1, arg474_1, arg475_1, arg476_1, arg477_1, arg478_1, arg479_1, arg480_1, arg481_1, arg482_1, arg483_1, arg484_1, arg485_1, arg486_1, arg487_1, arg488_1, arg489_1, arg490_1, arg491_1, arg492_1, arg493_1, arg494_1, arg495_1, arg496_1, arg497_1, arg498_1, arg499_1, arg500_1, arg501_1, arg502_1, arg503_1, arg504_1, arg505_1, arg506_1, arg507_1, arg508_1, arg509_1, arg510_1, arg511_1, arg512_1, arg513_1, arg514_1, arg515_1, arg516_1, arg517_1, arg518_1, arg519_1, arg520_1, arg521_1, arg522_1, arg523_1, arg524_1, arg525_1, arg526_1, arg527_1, arg528_1, arg529_1, arg530_1, arg531_1, arg532_1, arg533_1, arg534_1, arg535_1, arg536_1, arg537_1, arg538_1, arg539_1, arg540_1, arg541_1, arg542_1, arg543_1, arg544_1, arg545_1, arg546_1, arg547_1, arg548_1, arg549_1, arg550_1, arg551_1, arg552_1, arg553_1, arg554_1, arg555_1, arg556_1, arg557_1, arg558_1, arg559_1, arg560_1, arg561_1, arg562_1, arg563_1, arg564_1, arg565_1, arg566_1, arg567_1, arg568_1, arg569_1, arg570_1, arg571_1, arg572_1, arg573_1, arg574_1, arg575_1, arg576_1, arg577_1, arg578_1, arg579_1, arg580_1, arg581_1, arg582_1, arg583_1, arg584_1, arg585_1, arg586_1, arg587_1, arg588_1, arg589_1, arg590_1, arg591_1, arg592_1, arg593_1, arg594_1, arg595_1, arg596_1, arg597_1, arg598_1, arg599_1, arg600_1, arg601_1, arg602_1, arg603_1, arg604_1, arg605_1, arg606_1, arg607_1, arg608_1, arg609_1, arg610_1, arg611_1, arg612_1, arg613_1, arg614_1, arg615_1, arg616_1, arg617_1, arg618_1, arg619_1, arg620_1, arg621_1, arg622_1, arg623_1, arg624_1, arg625_1, arg626_1, arg627_1, arg628_1, arg629_1, arg630_1, arg631_1, arg632_1, arg633_1, arg634_1, arg635_1, arg636_1, arg637_1, arg638_1, arg639_1, arg640_1, arg641_1, arg642_1, arg643_1, arg644_1, arg645_1, arg646_1, arg647_1, arg648_1, arg649_1, arg650_1, arg651_1, arg652_1, arg653_1, arg654_1, arg655_1, arg656_1, arg657_1, arg658_1, arg659_1, arg660_1, arg661_1, arg662_1, arg663_1, arg664_1, arg665_1, arg666_1, arg667_1, arg668_1, arg669_1, arg670_1, arg671_1, arg672_1, arg673_1, arg674_1, arg675_1, arg676_1, arg677_1, arg678_1, arg679_1, arg680_1, arg681_1, arg682_1, arg683_1, arg684_1, arg685_1, arg686_1, arg687_1, arg688_1, arg689_1, arg690_1, arg691_1, arg692_1, arg693_1, arg694_1, arg695_1, arg696_1, arg697_1, arg698_1, arg699_1, arg700_1, arg701_1, arg702_1, arg703_1, arg704_1, arg705_1, arg706_1, arg707_1, arg708_1, arg709_1, arg710_1, arg711_1, arg712_1, arg713_1, arg714_1, arg715_1, arg716_1, arg717_1, arg718_1, arg719_1, arg720_1, arg721_1, arg722_1, arg723_1, arg724_1, arg725_1, arg726_1, arg727_1, arg728_1, arg729_1, arg730_1, arg731_1, arg732_1, arg733_1, arg734_1, arg735_1, arg736_1, arg737_1, arg738_1, arg739_1, arg740_1, arg741_1, arg742_1, arg743_1, arg744_1, arg745_1, arg746_1, arg747_1, arg748_1, arg749_1, arg750_1, arg751_1, arg752_1, arg753_1, arg754_1, arg755_1, arg756_1, arg757_1, arg758_1, arg759_1, arg760_1, arg761_1, arg762_1, arg763_1, arg764_1, arg765_1, arg766_1, arg767_1, arg768_1, arg769_1, arg770_1, arg771_1, arg772_1, arg773_1, arg774_1, arg775_1, arg776_1, arg777_1, arg778_1, arg779_1, arg780_1, arg781_1, arg782_1, arg783_1, arg784_1, arg785_1, arg786_1, arg787_1, arg788_1, arg789_1, arg790_1, arg791_1, arg792_1, arg793_1, arg794_1, arg795_1, arg796_1, arg797_1, arg798_1, arg799_1, arg800_1, arg801_1, arg802_1, arg803_1, arg804_1, arg805_1, arg806_1, arg807_1, arg808_1, arg809_1, arg810_1, arg811_1, arg812_1, arg813_1, arg814_1, arg815_1, arg816_1, arg817_1, arg818_1, arg819_1, arg820_1, arg821_1, arg822_1, arg823_1, arg824_1, arg825_1, arg826_1, arg827_1, arg828_1, arg829_1, arg830_1, arg831_1, arg832_1, arg833_1, arg834_1, arg835_1, arg836_1, arg837_1, arg838_1, arg839_1, arg840_1, arg841_1, arg842_1, arg843_1, arg844_1, arg845_1, arg846_1, arg847_1, arg848_1, arg849_1, arg850_1, arg851_1, arg852_1, arg853_1, arg854_1, arg855_1, arg856_1, arg857_1, arg858_1, arg859_1, arg860_1, arg861_1, arg862_1, arg863_1, arg864_1, arg865_1, arg866_1, arg867_1, arg868_1, arg869_1, arg870_1, arg871_1, arg872_1, arg873_1, arg874_1, arg875_1, arg876_1, arg877_1, arg878_1, arg879_1, arg880_1, arg881_1, arg882_1, arg883_1, arg884_1, arg885_1, arg886_1, arg887_1, arg888_1, arg889_1, arg890_1, arg891_1, arg892_1, arg893_1, arg894_1, arg895_1, arg896_1, arg897_1, arg898_1, arg899_1, arg900_1, arg901_1, arg902_1, arg903_1, arg904_1, arg905_1, arg906_1, arg907_1, arg908_1, arg909_1, arg910_1, arg911_1, arg912_1, arg913_1, arg914_1, arg915_1, arg916_1, arg917_1, arg918_1, arg919_1, arg920_1, arg921_1, arg922_1, arg923_1, arg924_1, arg925_1, arg926_1, arg927_1, arg928_1, arg929_1, arg930_1, arg931_1, arg932_1, arg933_1, arg934_1, arg935_1, arg936_1, arg937_1, arg938_1, arg939_1, arg940_1, arg941_1, arg942_1, arg943_1, arg944_1, arg945_1, arg946_1, arg947_1, arg948_1, arg949_1, arg950_1, arg951_1, arg952_1, arg953_1, arg954_1, arg955_1, arg956_1, arg957_1, arg958_1, arg959_1, arg960_1, arg961_1, arg962_1, arg963_1, arg964_1, arg965_1, arg966_1, arg967_1, arg968_1, arg969_1, arg970_1, arg971_1, arg972_1, arg973_1, arg974_1, arg975_1, arg976_1, arg977_1, arg978_1, arg979_1, arg980_1, arg981_1, arg982_1, arg983_1, arg984_1, arg985_1, arg986_1, arg987_1, arg988_1, arg989_1, arg990_1, arg991_1, arg992_1, arg993_1, arg994_1, arg995_1, arg996_1, arg997_1, arg998_1, arg999_1, arg1000_1, arg1001_1, arg1002_1, arg1003_1, arg1004_1, arg1005_1, arg1006_1, arg1007_1, arg1008_1, arg1009_1, arg1010_1, arg1011_1, arg1012_1, arg1013_1, arg1014_1, arg1015_1, arg1016_1, arg1017_1, arg1018_1, arg1019_1, arg1020_1, arg1021_1, arg1022_1, arg1023_1, arg1024_1, arg1025_1, arg1026_1, arg1027_1, arg1028_1, arg1029_1, arg1030_1, arg1031_1, arg1032_1, arg1033_1, arg1034_1, arg1035_1, arg1036_1, arg1037_1, arg1038_1, arg1039_1, arg1040_1, arg1041_1, arg1042_1, arg1043_1, arg1044_1, arg1045_1, arg1046_1, arg1047_1, arg1048_1, arg1049_1, arg1050_1, arg1051_1, arg1052_1, arg1053_1, arg1054_1, arg1055_1, arg1056_1, arg1057_1, arg1058_1, arg1059_1, arg1060_1, arg1061_1, arg1062_1, arg1063_1, arg1064_1, arg1065_1, arg1066_1, arg1067_1, arg1068_1, arg1069_1, arg1070_1, arg1071_1, arg1072_1, arg1073_1, arg1074_1, arg1075_1, arg1076_1, arg1077_1, arg1078_1, arg1079_1, arg1080_1, arg1081_1, arg1082_1, arg1083_1, arg1084_1, arg1085_1, arg1086_1, arg1087_1, arg1088_1, arg1089_1, arg1090_1, arg1091_1, arg1092_1, arg1093_1, arg1094_1, arg1095_1, arg1096_1, arg1097_1, arg1098_1, arg1099_1, arg1100_1, arg1101_1, arg1102_1, arg1103_1, arg1104_1, arg1105_1, arg1106_1, arg1107_1, arg1108_1, arg1109_1, arg1110_1, arg1111_1, arg1112_1, arg1113_1, arg1114_1, arg1115_1, arg1116_1, arg1117_1, arg1118_1, arg1119_1, arg1120_1, arg1121_1 = args
        args.clear()
        assert_size_stride(arg9_1, (2, 64), (64, 1), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg9_1 = copy_if_misaligned(arg9_1)
            buf11 = empty_strided_cuda((2, 1, 64, 64), (4096, 0, 64, 1), torch.float32)
            buf43 = empty_strided_cuda((2, 1, 64, 64), (4096, 0, 64, 1), torch.float32)
            buf75 = empty_strided_cuda((2, 1, 64, 64), (4096, 0, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_3, view, query_layer, linear_4, view_1, key_layer, linear_5, view_2, value_layer, result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_7, result_2, attention_mask_1, attn_output, linear_18, view_3, query_layer_1, linear_19, view_4, key_layer_1, linear_20, view_5, value_layer_1, attn_output_4, linear_33, view_6, query_layer_2, linear_34, view_7, key_layer_2, linear_35, view_8, value_layer_2, attn_output_8], Original ATen: [aten._unsafe_view, aten.view, aten.transpose, aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_transpose_unsqueeze_view_where_0.run(arg9_1, buf11, buf43, buf75, 8192, stream=raw_stream0)
            buf107 = empty_strided_cuda((2, 1, 64, 64), (4096, 0, 64, 1), torch.float32)
            buf139 = empty_strided_cuda((2, 1, 64, 64), (4096, 0, 64, 1), torch.float32)
            buf171 = empty_strided_cuda((2, 1, 64, 64), (4096, 0, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_7, result_2, attention_mask_1, linear_48, view_9, query_layer_3, linear_49, view_10, key_layer_3, linear_50, view_11, value_layer_3, attn_output_12, linear_63, view_12, query_layer_4, linear_64, view_13, key_layer_4, linear_65, view_14, value_layer_4, attn_output_16, linear_78, view_15, query_layer_5, linear_79, view_16, key_layer_5, linear_80, view_17, value_layer_5, attn_output_20], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten._unsafe_view, aten.view, aten.transpose, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_transpose_unsqueeze_view_where_0.run(arg9_1, buf107, buf139, buf171, 8192, stream=raw_stream0)
            buf203 = empty_strided_cuda((2, 1, 64, 64), (4096, 0, 64, 1), torch.float32)
            buf235 = empty_strided_cuda((2, 1, 64, 64), (4096, 0, 64, 1), torch.float32)
            buf267 = empty_strided_cuda((2, 1, 64, 64), (4096, 0, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_7, result_2, attention_mask_1, linear_93, view_18, query_layer_6, linear_94, view_19, key_layer_6, linear_95, view_20, value_layer_6, attn_output_24, linear_108, view_21, query_layer_7, linear_109, view_22, key_layer_7, linear_110, view_23, value_layer_7, attn_output_28, linear_123, view_24, query_layer_8, linear_124, view_25, key_layer_8, linear_125, view_26, value_layer_8, attn_output_32], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten._unsafe_view, aten.view, aten.transpose, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_transpose_unsqueeze_view_where_0.run(arg9_1, buf203, buf235, buf267, 8192, stream=raw_stream0)
            buf299 = empty_strided_cuda((2, 1, 64, 64), (4096, 0, 64, 1), torch.float32)
            buf331 = empty_strided_cuda((2, 1, 64, 64), (4096, 0, 64, 1), torch.float32)
            buf363 = empty_strided_cuda((2, 1, 64, 64), (4096, 0, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_7, result_2, attention_mask_1, linear_138, view_27, query_layer_9, linear_139, view_28, key_layer_9, linear_140, view_29, value_layer_9, attn_output_36, linear_153, view_30, query_layer_10, linear_154, view_31, key_layer_10, linear_155, view_32, value_layer_10, attn_output_40, linear_168, view_33, query_layer_11, linear_169, view_34, key_layer_11, linear_170, view_35, value_layer_11, attn_output_44], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten._unsafe_view, aten.view, aten.transpose, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_transpose_unsqueeze_view_where_0.run(arg9_1, buf299, buf331, buf363, 8192, stream=raw_stream0)
            buf395 = empty_strided_cuda((2, 1, 64, 64), (4096, 0, 64, 1), torch.float32)
            buf427 = empty_strided_cuda((2, 1, 64, 64), (4096, 0, 64, 1), torch.float32)
            buf459 = empty_strided_cuda((2, 1, 64, 64), (4096, 0, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_7, result_2, attention_mask_1, linear_183, view_36, query_layer_12, linear_184, view_37, key_layer_12, linear_185, view_38, value_layer_12, attn_output_48, linear_198, view_39, query_layer_13, linear_199, view_40, key_layer_13, linear_200, view_41, value_layer_13, attn_output_52, linear_213, view_42, query_layer_14, linear_214, view_43, key_layer_14, linear_215, view_44, value_layer_14, attn_output_56], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten._unsafe_view, aten.view, aten.transpose, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_transpose_unsqueeze_view_where_0.run(arg9_1, buf395, buf427, buf459, 8192, stream=raw_stream0)
            buf491 = empty_strided_cuda((2, 1, 64, 64), (4096, 0, 64, 1), torch.float32)
            buf523 = empty_strided_cuda((2, 1, 64, 64), (4096, 0, 64, 1), torch.float32)
            buf555 = empty_strided_cuda((2, 1, 64, 64), (4096, 0, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_7, result_2, attention_mask_1, linear_228, view_45, query_layer_15, linear_229, view_46, key_layer_15, linear_230, view_47, value_layer_15, attn_output_60, linear_243, view_48, query_layer_16, linear_244, view_49, key_layer_16, linear_245, view_50, value_layer_16, attn_output_64, linear_258, view_51, query_layer_17, linear_259, view_52, key_layer_17, linear_260, view_53, value_layer_17, attn_output_68], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten._unsafe_view, aten.view, aten.transpose, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_transpose_unsqueeze_view_where_0.run(arg9_1, buf491, buf523, buf555, 8192, stream=raw_stream0)
            buf587 = empty_strided_cuda((2, 1, 64, 64), (4096, 0, 64, 1), torch.float32)
            buf619 = empty_strided_cuda((2, 1, 64, 64), (4096, 0, 64, 1), torch.float32)
            buf651 = empty_strided_cuda((2, 1, 64, 64), (4096, 0, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_7, result_2, attention_mask_1, linear_273, view_54, query_layer_18, linear_274, view_55, key_layer_18, linear_275, view_56, value_layer_18, attn_output_72, linear_288, view_57, query_layer_19, linear_289, view_58, key_layer_19, linear_290, view_59, value_layer_19, attn_output_76, linear_303, view_60, query_layer_20, linear_304, view_61, key_layer_20, linear_305, view_62, value_layer_20, attn_output_80], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten._unsafe_view, aten.view, aten.transpose, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_transpose_unsqueeze_view_where_0.run(arg9_1, buf587, buf619, buf651, 8192, stream=raw_stream0)
            buf683 = empty_strided_cuda((2, 1, 64, 64), (4096, 0, 64, 1), torch.float32)
            buf715 = empty_strided_cuda((2, 1, 64, 64), (4096, 0, 64, 1), torch.float32)
            buf747 = empty_strided_cuda((2, 1, 64, 64), (4096, 0, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_7, result_2, attention_mask_1, linear_318, view_63, query_layer_21, linear_319, view_64, key_layer_21, linear_320, view_65, value_layer_21, attn_output_84, linear_333, view_66, query_layer_22, linear_334, view_67, key_layer_22, linear_335, view_68, value_layer_22, attn_output_88, linear_348, view_69, query_layer_23, linear_349, view_70, key_layer_23, linear_350, view_71, value_layer_23, attn_output_92], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten._unsafe_view, aten.view, aten.transpose, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_transpose_unsqueeze_view_where_0.run(arg9_1, buf683, buf715, buf747, 8192, stream=raw_stream0)
            del arg9_1
            assert_size_stride_grouped((arg0_1, arg2_1), ((2, 64), (30522, 128)), ((64, 1), (128, 1)), 'input')
            arg0_1 = copy_if_misaligned(arg0_1)
            buf3 = empty_strided_cuda((2, 64, 384), (24576, 384, 1), torch.float32)
            buf0 = reinterpret_tensor(buf3, (2, 64, 128), (24576, 384, 1), 0)  # alias
            buf1 = reinterpret_tensor(buf3, (2, 64, 128), (24576, 384, 1), 128)  # alias
            buf2 = reinterpret_tensor(buf3, (2, 64, 128), (24576, 384, 1), 256)  # alias
            # Topologically Sorted Source Nodes: [inputs_embeds, getitem_1, pad, getitem_2, pad_1], Original ATen: [aten.embedding, aten.slice, aten.constant_pad_nd]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_constant_pad_nd_embedding_slice_1.run(arg0_1, arg2_1, buf0, buf1, buf2, 16384, stream=raw_stream0)
            del arg0_1
            assert_size_stride(arg3_1, (512, 384), (384, 1), 'input')
            del buf0
            del buf1
            del buf2
            buf4 = empty_strided_cuda((128, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [inputs_embeds_2], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf3, (128, 384), (384, 1), 0), reinterpret_tensor(arg3_1, (384, 512), (1, 384), 0), out=buf4)
            del arg3_1
            del buf3
            assert_size_stride_grouped((arg4_1, arg1_1, arg5_1, arg6_1, arg7_1, arg8_1), ((512, ), (1, 512), (512, 512), (2, 512), (512, ), (512, )), ((1, ), (512, 1), (512, 1), (512, 1), (1, ), (1, )), 'input')
            buf5 = reinterpret_tensor(buf4, (2, 64, 512), (32768, 512, 1), 0); del buf4  # reuse
            # Topologically Sorted Source Nodes: [inputs_embeds_2, position_ids, position_embeddings, add, token_type_ids, token_type_embeddings, embeddings, mul, embeddings_1], Original ATen: [aten.addmm, aten._unsafe_view, aten.slice, aten.embedding, aten.add, aten.zeros, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_embedding_mul_slice_zeros_2.run(buf5, arg4_1, arg1_1, arg5_1, arg6_1, arg7_1, arg8_1, 65536, stream=raw_stream0)
            del arg1_1
            del arg4_1
            del arg5_1
            del arg6_1
            del arg7_1
            del arg8_1
            assert_size_stride(arg14_1, (128, 512), (512, 1), 'input')
            buf6 = empty_strided_cuda((128, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_input_2], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf5, (128, 512), (512, 1), 0), reinterpret_tensor(arg14_1, (512, 128), (1, 512), 0), out=buf6)
            del arg14_1
            assert_size_stride_grouped((arg15_1, arg16_1, arg17_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf7 = reinterpret_tensor(buf6, (2, 64, 128), (8192, 128, 1), 0); del buf6  # reuse
            # Topologically Sorted Source Nodes: [layer_input_2, mul_2, layer_input_3], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_3.run(buf7, arg15_1, arg16_1, arg17_1, 16384, stream=raw_stream0)
            del arg15_1
            del arg16_1
            del arg17_1
            assert_size_stride_grouped((arg19_1, arg18_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf8 = empty_strided_cuda((128, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_input_2, mul_2, layer_input_3, linear_3], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.t]
            extern_kernels.addmm(arg19_1, reinterpret_tensor(buf7, (128, 128), (128, 1), 0), reinterpret_tensor(arg18_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf8)
            del arg18_1
            del arg19_1
            assert_size_stride_grouped((arg21_1, arg20_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf9 = empty_strided_cuda((128, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_4], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg21_1, reinterpret_tensor(buf7, (128, 128), (128, 1), 0), reinterpret_tensor(arg20_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf9)
            del arg20_1
            del arg21_1
            assert_size_stride_grouped((arg23_1, arg22_1), ((128, ), (128, 512)), ((1, ), (512, 1)), 'input')
            buf10 = reinterpret_tensor(buf7, (128, 128), (128, 1), 0); del buf7  # reuse
            # Topologically Sorted Source Nodes: [linear_5], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg23_1, reinterpret_tensor(buf5, (128, 512), (512, 1), 0), reinterpret_tensor(arg22_1, (512, 128), (1, 512), 0), alpha=1, beta=1, out=buf10)
            del arg22_1
            del arg23_1
            # Topologically Sorted Source Nodes: [linear_3, view, query_layer, linear_4, view_1, key_layer, linear_5, view_2, value_layer, result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_7, result_2, attention_mask_1, attn_output], Original ATen: [aten._unsafe_view, aten.view, aten.transpose, aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
            buf12 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf8, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf9, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf10, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf11, (2, 4, 64, 64), (4096, 0, 64, 1), 0), False, scale=0.1767766952966369)
            del buf10
            del buf11
            buf13 = buf12[0]
            assert_tensor_metadata(buf13, (2, 4, 64, 32), (8192, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf13, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf12
            assert_size_stride(arg24_1, (128, 128), (128, 1), 'input')
            buf17 = buf9; del buf9  # reuse
            # Topologically Sorted Source Nodes: [transpose_3, reshape_1, layer_outputs], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf13, (128, 128), (128, 1), 0), reinterpret_tensor(arg24_1, (128, 128), (1, 128), 0), out=buf17)
            del arg24_1
            assert_size_stride(arg10_1, (128, 512), (512, 1), 'input')
            buf18 = reinterpret_tensor(buf13, (128, 128), (128, 1), 0); del buf13  # reuse
            # Topologically Sorted Source Nodes: [layer_input], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf5, (128, 512), (512, 1), 0), reinterpret_tensor(arg10_1, (512, 128), (1, 512), 0), out=buf18)
            del arg10_1
            assert_size_stride_grouped((arg25_1, arg11_1, arg12_1, arg13_1, arg26_1, arg27_1), ((128, ), (128, ), (128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf19 = reinterpret_tensor(buf17, (2, 64, 128), (8192, 128, 1), 0); del buf17  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs, layer_input, mul_1, layer_input_1, add_7, mul_3, layer_outputs_1], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_4.run(buf19, arg25_1, arg11_1, buf18, arg12_1, arg13_1, arg26_1, arg27_1, 16384, stream=raw_stream0)
            del arg11_1
            del arg12_1
            del arg13_1
            del arg25_1
            del arg26_1
            del arg27_1
            assert_size_stride(arg28_1, (512, 128), (128, 1), 'input')
            buf20 = empty_strided_cuda((128, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf19, (128, 128), (128, 1), 0), reinterpret_tensor(arg28_1, (128, 512), (1, 128), 0), out=buf20)
            del arg28_1
            assert_size_stride(arg29_1, (512, ), (1, ), 'input')
            buf21 = reinterpret_tensor(buf20, (2, 64, 512), (32768, 512, 1), 0); del buf20  # reuse
            # Topologically Sorted Source Nodes: [hidden_states, hidden_states_1], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf21, arg29_1, 65536, stream=raw_stream0)
            del arg29_1
            assert_size_stride(arg30_1, (128, 512), (512, 1), 'input')
            buf22 = buf18; del buf18  # reuse
            # Topologically Sorted Source Nodes: [hidden_states, hidden_states_1, layer_outputs_2], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf21, (128, 512), (512, 1), 0), reinterpret_tensor(arg30_1, (512, 128), (1, 512), 0), out=buf22)
            del arg30_1
            assert_size_stride_grouped((arg31_1, arg32_1, arg33_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf23 = reinterpret_tensor(buf22, (2, 64, 128), (8192, 128, 1), 0); del buf22  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_2, add_9, mul_4, layer_outputs_3], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf23, arg31_1, buf19, arg32_1, arg33_1, 16384, stream=raw_stream0)
            del arg31_1
            del arg32_1
            del arg33_1
            assert_size_stride(arg34_1, (512, 128), (128, 1), 'input')
            buf24 = reinterpret_tensor(buf21, (128, 512), (512, 1), 0); del buf21  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_2], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf23, (128, 128), (128, 1), 0), reinterpret_tensor(arg34_1, (128, 512), (1, 128), 0), out=buf24)
            del arg34_1
            assert_size_stride(arg35_1, (512, ), (1, ), 'input')
            buf25 = reinterpret_tensor(buf24, (2, 64, 512), (32768, 512, 1), 0); del buf24  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_2, hidden_states_3], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf25, arg35_1, 65536, stream=raw_stream0)
            del arg35_1
            assert_size_stride(arg36_1, (128, 512), (512, 1), 'input')
            buf26 = reinterpret_tensor(buf19, (128, 128), (128, 1), 0); del buf19  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_2, hidden_states_3, layer_outputs_4], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf25, (128, 512), (512, 1), 0), reinterpret_tensor(arg36_1, (512, 128), (1, 512), 0), out=buf26)
            del arg36_1
            assert_size_stride_grouped((arg37_1, arg38_1, arg39_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf27 = reinterpret_tensor(buf26, (2, 64, 128), (8192, 128, 1), 0); del buf26  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_4, add_11, mul_5, layer_outputs_5], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf27, arg37_1, buf23, arg38_1, arg39_1, 16384, stream=raw_stream0)
            del arg37_1
            del arg38_1
            del arg39_1
            assert_size_stride(arg40_1, (512, 128), (128, 1), 'input')
            buf28 = reinterpret_tensor(buf25, (128, 512), (512, 1), 0); del buf25  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_4], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf27, (128, 128), (128, 1), 0), reinterpret_tensor(arg40_1, (128, 512), (1, 128), 0), out=buf28)
            del arg40_1
            assert_size_stride(arg41_1, (512, ), (1, ), 'input')
            buf29 = reinterpret_tensor(buf28, (2, 64, 512), (32768, 512, 1), 0); del buf28  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_4, hidden_states_5], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf29, arg41_1, 65536, stream=raw_stream0)
            del arg41_1
            assert_size_stride(arg42_1, (128, 512), (512, 1), 'input')
            buf30 = reinterpret_tensor(buf23, (128, 128), (128, 1), 0); del buf23  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_4, hidden_states_5, layer_outputs_6], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf29, (128, 512), (512, 1), 0), reinterpret_tensor(arg42_1, (512, 128), (1, 512), 0), out=buf30)
            del arg42_1
            assert_size_stride_grouped((arg43_1, arg44_1, arg45_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf31 = reinterpret_tensor(buf30, (2, 64, 128), (8192, 128, 1), 0); del buf30  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_6, add_13, mul_6, layer_outputs_7], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf31, arg43_1, buf27, arg44_1, arg45_1, 16384, stream=raw_stream0)
            del arg43_1
            del arg44_1
            del arg45_1
            assert_size_stride(arg46_1, (512, 128), (128, 1), 'input')
            buf32 = reinterpret_tensor(buf29, (128, 512), (512, 1), 0); del buf29  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_6], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf31, (128, 128), (128, 1), 0), reinterpret_tensor(arg46_1, (128, 512), (1, 128), 0), out=buf32)
            del arg46_1
            assert_size_stride(arg47_1, (512, ), (1, ), 'input')
            buf33 = reinterpret_tensor(buf32, (2, 64, 512), (32768, 512, 1), 0); del buf32  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_6, hidden_states_7], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf33, arg47_1, 65536, stream=raw_stream0)
            del arg47_1
            assert_size_stride(arg48_1, (128, 512), (512, 1), 'input')
            buf34 = reinterpret_tensor(buf27, (128, 128), (128, 1), 0); del buf27  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_6, hidden_states_7, layer_output], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf33, (128, 512), (512, 1), 0), reinterpret_tensor(arg48_1, (512, 128), (1, 512), 0), out=buf34)
            del arg48_1
            assert_size_stride_grouped((arg49_1, arg50_1, arg51_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf35 = reinterpret_tensor(buf34, (2, 64, 128), (8192, 128, 1), 0); del buf34  # reuse
            # Topologically Sorted Source Nodes: [layer_output, add_15, mul_7, layer_output_1], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf35, arg49_1, buf31, arg50_1, arg51_1, 16384, stream=raw_stream0)
            del arg49_1
            del arg50_1
            del arg51_1
            assert_size_stride(arg52_1, (512, 128), (128, 1), 'input')
            buf36 = reinterpret_tensor(buf33, (128, 512), (512, 1), 0); del buf33  # reuse
            # Topologically Sorted Source Nodes: [layer_output, add_15, mul_7, layer_output_1, layer_outputs_8], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf35, (128, 128), (128, 1), 0), reinterpret_tensor(arg52_1, (128, 512), (1, 128), 0), out=buf36)
            del arg52_1
            assert_size_stride_grouped((arg53_1, arg54_1, arg55_1), ((512, ), (512, ), (512, )), ((1, ), (1, ), (1, )), 'input')
            buf37 = reinterpret_tensor(buf36, (2, 64, 512), (32768, 512, 1), 0); del buf36  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_8, add_17, mul_8, layer_outputs_10], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf37, arg53_1, buf5, arg54_1, arg55_1, 65536, stream=raw_stream0)
            del arg53_1
            del arg54_1
            del arg55_1
            assert_size_stride(arg60_1, (128, 512), (512, 1), 'input')
            buf38 = reinterpret_tensor(buf35, (128, 128), (128, 1), 0); del buf35  # reuse
            # Topologically Sorted Source Nodes: [layer_input_6], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf37, (128, 512), (512, 1), 0), reinterpret_tensor(arg60_1, (512, 128), (1, 512), 0), out=buf38)
            del arg60_1
            assert_size_stride_grouped((arg61_1, arg62_1, arg63_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf39 = reinterpret_tensor(buf38, (2, 64, 128), (8192, 128, 1), 0); del buf38  # reuse
            # Topologically Sorted Source Nodes: [layer_input_6, mul_10, layer_input_7], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_3.run(buf39, arg61_1, arg62_1, arg63_1, 16384, stream=raw_stream0)
            del arg61_1
            del arg62_1
            del arg63_1
            assert_size_stride_grouped((arg65_1, arg64_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf40 = reinterpret_tensor(buf31, (128, 128), (128, 1), 0); del buf31  # reuse
            # Topologically Sorted Source Nodes: [layer_input_6, mul_10, layer_input_7, linear_18], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.t]
            extern_kernels.addmm(arg65_1, reinterpret_tensor(buf39, (128, 128), (128, 1), 0), reinterpret_tensor(arg64_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf40)
            del arg64_1
            del arg65_1
            assert_size_stride_grouped((arg67_1, arg66_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf41 = buf8; del buf8  # reuse
            # Topologically Sorted Source Nodes: [linear_19], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg67_1, reinterpret_tensor(buf39, (128, 128), (128, 1), 0), reinterpret_tensor(arg66_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf41)
            del arg66_1
            del arg67_1
            assert_size_stride_grouped((arg69_1, arg68_1), ((128, ), (128, 512)), ((1, ), (512, 1)), 'input')
            buf42 = reinterpret_tensor(buf39, (128, 128), (128, 1), 0); del buf39  # reuse
            # Topologically Sorted Source Nodes: [linear_20], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg69_1, reinterpret_tensor(buf37, (128, 512), (512, 1), 0), reinterpret_tensor(arg68_1, (512, 128), (1, 512), 0), alpha=1, beta=1, out=buf42)
            del arg68_1
            del arg69_1
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_7, result_2, attention_mask_1, linear_18, view_3, query_layer_1, linear_19, view_4, key_layer_1, linear_20, view_5, value_layer_1, attn_output_4], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten._unsafe_view, aten.view, aten.transpose, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
            buf44 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf40, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf41, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf42, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf43, (2, 4, 64, 64), (4096, 0, 64, 1), 0), False, scale=0.1767766952966369)
            del buf40
            del buf43
            buf45 = buf44[0]
            assert_tensor_metadata(buf45, (2, 4, 64, 32), (8192, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf45, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf44
            assert_size_stride(arg70_1, (128, 128), (128, 1), 'input')
            buf49 = buf42; del buf42  # reuse
            # Topologically Sorted Source Nodes: [transpose_7, reshape_3, layer_outputs_11], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf45, (128, 128), (128, 1), 0), reinterpret_tensor(arg70_1, (128, 128), (1, 128), 0), out=buf49)
            del arg70_1
            assert_size_stride(arg56_1, (128, 512), (512, 1), 'input')
            buf50 = reinterpret_tensor(buf45, (128, 128), (128, 1), 0); del buf45  # reuse
            # Topologically Sorted Source Nodes: [layer_input_4], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf37, (128, 512), (512, 1), 0), reinterpret_tensor(arg56_1, (512, 128), (1, 512), 0), out=buf50)
            del arg56_1
            assert_size_stride_grouped((arg71_1, arg57_1, arg58_1, arg59_1, arg72_1, arg73_1), ((128, ), (128, ), (128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf51 = reinterpret_tensor(buf49, (2, 64, 128), (8192, 128, 1), 0); del buf49  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_11, layer_input_4, mul_9, layer_input_5, add_21, mul_11, layer_outputs_12], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_4.run(buf51, arg71_1, arg57_1, buf50, arg58_1, arg59_1, arg72_1, arg73_1, 16384, stream=raw_stream0)
            del arg57_1
            del arg58_1
            del arg59_1
            del arg71_1
            del arg72_1
            del arg73_1
            assert_size_stride(arg74_1, (512, 128), (128, 1), 'input')
            buf52 = reinterpret_tensor(buf5, (128, 512), (512, 1), 0); del buf5  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_8], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf51, (128, 128), (128, 1), 0), reinterpret_tensor(arg74_1, (128, 512), (1, 128), 0), out=buf52)
            del arg74_1
            assert_size_stride(arg75_1, (512, ), (1, ), 'input')
            buf53 = reinterpret_tensor(buf52, (2, 64, 512), (32768, 512, 1), 0); del buf52  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_8, hidden_states_9], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf53, arg75_1, 65536, stream=raw_stream0)
            del arg75_1
            assert_size_stride(arg76_1, (128, 512), (512, 1), 'input')
            buf54 = buf50; del buf50  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_8, hidden_states_9, layer_outputs_13], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf53, (128, 512), (512, 1), 0), reinterpret_tensor(arg76_1, (512, 128), (1, 512), 0), out=buf54)
            del arg76_1
            assert_size_stride_grouped((arg77_1, arg78_1, arg79_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf55 = reinterpret_tensor(buf54, (2, 64, 128), (8192, 128, 1), 0); del buf54  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_13, add_23, mul_12, layer_outputs_14], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf55, arg77_1, buf51, arg78_1, arg79_1, 16384, stream=raw_stream0)
            del arg77_1
            del arg78_1
            del arg79_1
            assert_size_stride(arg80_1, (512, 128), (128, 1), 'input')
            buf56 = reinterpret_tensor(buf53, (128, 512), (512, 1), 0); del buf53  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_10], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf55, (128, 128), (128, 1), 0), reinterpret_tensor(arg80_1, (128, 512), (1, 128), 0), out=buf56)
            del arg80_1
            assert_size_stride(arg81_1, (512, ), (1, ), 'input')
            buf57 = reinterpret_tensor(buf56, (2, 64, 512), (32768, 512, 1), 0); del buf56  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_10, hidden_states_11], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf57, arg81_1, 65536, stream=raw_stream0)
            del arg81_1
            assert_size_stride(arg82_1, (128, 512), (512, 1), 'input')
            buf58 = reinterpret_tensor(buf51, (128, 128), (128, 1), 0); del buf51  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_10, hidden_states_11, layer_outputs_15], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf57, (128, 512), (512, 1), 0), reinterpret_tensor(arg82_1, (512, 128), (1, 512), 0), out=buf58)
            del arg82_1
            assert_size_stride_grouped((arg83_1, arg84_1, arg85_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf59 = reinterpret_tensor(buf58, (2, 64, 128), (8192, 128, 1), 0); del buf58  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_15, add_25, mul_13, layer_outputs_16], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf59, arg83_1, buf55, arg84_1, arg85_1, 16384, stream=raw_stream0)
            del arg83_1
            del arg84_1
            del arg85_1
            assert_size_stride(arg86_1, (512, 128), (128, 1), 'input')
            buf60 = reinterpret_tensor(buf57, (128, 512), (512, 1), 0); del buf57  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_12], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf59, (128, 128), (128, 1), 0), reinterpret_tensor(arg86_1, (128, 512), (1, 128), 0), out=buf60)
            del arg86_1
            assert_size_stride(arg87_1, (512, ), (1, ), 'input')
            buf61 = reinterpret_tensor(buf60, (2, 64, 512), (32768, 512, 1), 0); del buf60  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_12, hidden_states_13], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf61, arg87_1, 65536, stream=raw_stream0)
            del arg87_1
            assert_size_stride(arg88_1, (128, 512), (512, 1), 'input')
            buf62 = reinterpret_tensor(buf55, (128, 128), (128, 1), 0); del buf55  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_12, hidden_states_13, layer_outputs_17], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf61, (128, 512), (512, 1), 0), reinterpret_tensor(arg88_1, (512, 128), (1, 512), 0), out=buf62)
            del arg88_1
            assert_size_stride_grouped((arg89_1, arg90_1, arg91_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf63 = reinterpret_tensor(buf62, (2, 64, 128), (8192, 128, 1), 0); del buf62  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_17, add_27, mul_14, layer_outputs_18], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf63, arg89_1, buf59, arg90_1, arg91_1, 16384, stream=raw_stream0)
            del arg89_1
            del arg90_1
            del arg91_1
            assert_size_stride(arg92_1, (512, 128), (128, 1), 'input')
            buf64 = reinterpret_tensor(buf61, (128, 512), (512, 1), 0); del buf61  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_14], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf63, (128, 128), (128, 1), 0), reinterpret_tensor(arg92_1, (128, 512), (1, 128), 0), out=buf64)
            del arg92_1
            assert_size_stride(arg93_1, (512, ), (1, ), 'input')
            buf65 = reinterpret_tensor(buf64, (2, 64, 512), (32768, 512, 1), 0); del buf64  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_14, hidden_states_15], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf65, arg93_1, 65536, stream=raw_stream0)
            del arg93_1
            assert_size_stride(arg94_1, (128, 512), (512, 1), 'input')
            buf66 = reinterpret_tensor(buf59, (128, 128), (128, 1), 0); del buf59  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_14, hidden_states_15, layer_output_2], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf65, (128, 512), (512, 1), 0), reinterpret_tensor(arg94_1, (512, 128), (1, 512), 0), out=buf66)
            del arg94_1
            assert_size_stride_grouped((arg95_1, arg96_1, arg97_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf67 = reinterpret_tensor(buf66, (2, 64, 128), (8192, 128, 1), 0); del buf66  # reuse
            # Topologically Sorted Source Nodes: [layer_output_2, add_29, mul_15, layer_output_3], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf67, arg95_1, buf63, arg96_1, arg97_1, 16384, stream=raw_stream0)
            del arg95_1
            del arg96_1
            del arg97_1
            assert_size_stride(arg98_1, (512, 128), (128, 1), 'input')
            buf68 = reinterpret_tensor(buf65, (128, 512), (512, 1), 0); del buf65  # reuse
            # Topologically Sorted Source Nodes: [layer_output_2, add_29, mul_15, layer_output_3, layer_outputs_19], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf67, (128, 128), (128, 1), 0), reinterpret_tensor(arg98_1, (128, 512), (1, 128), 0), out=buf68)
            del arg98_1
            assert_size_stride_grouped((arg99_1, arg100_1, arg101_1), ((512, ), (512, ), (512, )), ((1, ), (1, ), (1, )), 'input')
            buf69 = reinterpret_tensor(buf68, (2, 64, 512), (32768, 512, 1), 0); del buf68  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_19, add_31, mul_16, layer_outputs_21], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf69, arg99_1, buf37, arg100_1, arg101_1, 65536, stream=raw_stream0)
            del arg100_1
            del arg101_1
            del arg99_1
            assert_size_stride(arg106_1, (128, 512), (512, 1), 'input')
            buf70 = reinterpret_tensor(buf67, (128, 128), (128, 1), 0); del buf67  # reuse
            # Topologically Sorted Source Nodes: [layer_input_10], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf69, (128, 512), (512, 1), 0), reinterpret_tensor(arg106_1, (512, 128), (1, 512), 0), out=buf70)
            del arg106_1
            assert_size_stride_grouped((arg107_1, arg108_1, arg109_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf71 = reinterpret_tensor(buf70, (2, 64, 128), (8192, 128, 1), 0); del buf70  # reuse
            # Topologically Sorted Source Nodes: [layer_input_10, mul_18, layer_input_11], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_3.run(buf71, arg107_1, arg108_1, arg109_1, 16384, stream=raw_stream0)
            del arg107_1
            del arg108_1
            del arg109_1
            assert_size_stride_grouped((arg111_1, arg110_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf72 = reinterpret_tensor(buf63, (128, 128), (128, 1), 0); del buf63  # reuse
            # Topologically Sorted Source Nodes: [layer_input_10, mul_18, layer_input_11, linear_33], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.t]
            extern_kernels.addmm(arg111_1, reinterpret_tensor(buf71, (128, 128), (128, 1), 0), reinterpret_tensor(arg110_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf72)
            del arg110_1
            del arg111_1
            assert_size_stride_grouped((arg113_1, arg112_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf73 = buf41; del buf41  # reuse
            # Topologically Sorted Source Nodes: [linear_34], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg113_1, reinterpret_tensor(buf71, (128, 128), (128, 1), 0), reinterpret_tensor(arg112_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf73)
            del arg112_1
            del arg113_1
            assert_size_stride_grouped((arg115_1, arg114_1), ((128, ), (128, 512)), ((1, ), (512, 1)), 'input')
            buf74 = reinterpret_tensor(buf71, (128, 128), (128, 1), 0); del buf71  # reuse
            # Topologically Sorted Source Nodes: [linear_35], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg115_1, reinterpret_tensor(buf69, (128, 512), (512, 1), 0), reinterpret_tensor(arg114_1, (512, 128), (1, 512), 0), alpha=1, beta=1, out=buf74)
            del arg114_1
            del arg115_1
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_7, result_2, attention_mask_1, linear_33, view_6, query_layer_2, linear_34, view_7, key_layer_2, linear_35, view_8, value_layer_2, attn_output_8], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten._unsafe_view, aten.view, aten.transpose, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
            buf76 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf72, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf73, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf74, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf75, (2, 4, 64, 64), (4096, 0, 64, 1), 0), False, scale=0.1767766952966369)
            del buf72
            del buf75
            buf77 = buf76[0]
            assert_tensor_metadata(buf77, (2, 4, 64, 32), (8192, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf77, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf76
            assert_size_stride(arg116_1, (128, 128), (128, 1), 'input')
            buf81 = buf74; del buf74  # reuse
            # Topologically Sorted Source Nodes: [transpose_11, reshape_5, layer_outputs_22], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf77, (128, 128), (128, 1), 0), reinterpret_tensor(arg116_1, (128, 128), (1, 128), 0), out=buf81)
            del arg116_1
            assert_size_stride(arg102_1, (128, 512), (512, 1), 'input')
            buf82 = reinterpret_tensor(buf77, (128, 128), (128, 1), 0); del buf77  # reuse
            # Topologically Sorted Source Nodes: [layer_input_8], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf69, (128, 512), (512, 1), 0), reinterpret_tensor(arg102_1, (512, 128), (1, 512), 0), out=buf82)
            del arg102_1
            assert_size_stride_grouped((arg117_1, arg103_1, arg104_1, arg105_1, arg118_1, arg119_1), ((128, ), (128, ), (128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf83 = reinterpret_tensor(buf81, (2, 64, 128), (8192, 128, 1), 0); del buf81  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_22, layer_input_8, mul_17, layer_input_9, add_35, mul_19, layer_outputs_23], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_4.run(buf83, arg117_1, arg103_1, buf82, arg104_1, arg105_1, arg118_1, arg119_1, 16384, stream=raw_stream0)
            del arg103_1
            del arg104_1
            del arg105_1
            del arg117_1
            del arg118_1
            del arg119_1
            assert_size_stride(arg120_1, (512, 128), (128, 1), 'input')
            buf84 = reinterpret_tensor(buf37, (128, 512), (512, 1), 0); del buf37  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_16], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf83, (128, 128), (128, 1), 0), reinterpret_tensor(arg120_1, (128, 512), (1, 128), 0), out=buf84)
            del arg120_1
            assert_size_stride(arg121_1, (512, ), (1, ), 'input')
            buf85 = reinterpret_tensor(buf84, (2, 64, 512), (32768, 512, 1), 0); del buf84  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_16, hidden_states_17], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf85, arg121_1, 65536, stream=raw_stream0)
            del arg121_1
            assert_size_stride(arg122_1, (128, 512), (512, 1), 'input')
            buf86 = buf82; del buf82  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_16, hidden_states_17, layer_outputs_24], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf85, (128, 512), (512, 1), 0), reinterpret_tensor(arg122_1, (512, 128), (1, 512), 0), out=buf86)
            del arg122_1
            assert_size_stride_grouped((arg123_1, arg124_1, arg125_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf87 = reinterpret_tensor(buf86, (2, 64, 128), (8192, 128, 1), 0); del buf86  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_24, add_37, mul_20, layer_outputs_25], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf87, arg123_1, buf83, arg124_1, arg125_1, 16384, stream=raw_stream0)
            del arg123_1
            del arg124_1
            del arg125_1
            assert_size_stride(arg126_1, (512, 128), (128, 1), 'input')
            buf88 = reinterpret_tensor(buf85, (128, 512), (512, 1), 0); del buf85  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_18], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf87, (128, 128), (128, 1), 0), reinterpret_tensor(arg126_1, (128, 512), (1, 128), 0), out=buf88)
            del arg126_1
            assert_size_stride(arg127_1, (512, ), (1, ), 'input')
            buf89 = reinterpret_tensor(buf88, (2, 64, 512), (32768, 512, 1), 0); del buf88  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_18, hidden_states_19], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf89, arg127_1, 65536, stream=raw_stream0)
            del arg127_1
            assert_size_stride(arg128_1, (128, 512), (512, 1), 'input')
            buf90 = reinterpret_tensor(buf83, (128, 128), (128, 1), 0); del buf83  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_18, hidden_states_19, layer_outputs_26], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf89, (128, 512), (512, 1), 0), reinterpret_tensor(arg128_1, (512, 128), (1, 512), 0), out=buf90)
            del arg128_1
            assert_size_stride_grouped((arg129_1, arg130_1, arg131_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf91 = reinterpret_tensor(buf90, (2, 64, 128), (8192, 128, 1), 0); del buf90  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_26, add_39, mul_21, layer_outputs_27], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf91, arg129_1, buf87, arg130_1, arg131_1, 16384, stream=raw_stream0)
            del arg129_1
            del arg130_1
            del arg131_1
            assert_size_stride(arg132_1, (512, 128), (128, 1), 'input')
            buf92 = reinterpret_tensor(buf89, (128, 512), (512, 1), 0); del buf89  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_20], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf91, (128, 128), (128, 1), 0), reinterpret_tensor(arg132_1, (128, 512), (1, 128), 0), out=buf92)
            del arg132_1
            assert_size_stride(arg133_1, (512, ), (1, ), 'input')
            buf93 = reinterpret_tensor(buf92, (2, 64, 512), (32768, 512, 1), 0); del buf92  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_20, hidden_states_21], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf93, arg133_1, 65536, stream=raw_stream0)
            del arg133_1
            assert_size_stride(arg134_1, (128, 512), (512, 1), 'input')
            buf94 = reinterpret_tensor(buf87, (128, 128), (128, 1), 0); del buf87  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_20, hidden_states_21, layer_outputs_28], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf93, (128, 512), (512, 1), 0), reinterpret_tensor(arg134_1, (512, 128), (1, 512), 0), out=buf94)
            del arg134_1
            assert_size_stride_grouped((arg135_1, arg136_1, arg137_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf95 = reinterpret_tensor(buf94, (2, 64, 128), (8192, 128, 1), 0); del buf94  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_28, add_41, mul_22, layer_outputs_29], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf95, arg135_1, buf91, arg136_1, arg137_1, 16384, stream=raw_stream0)
            del arg135_1
            del arg136_1
            del arg137_1
            assert_size_stride(arg138_1, (512, 128), (128, 1), 'input')
            buf96 = reinterpret_tensor(buf93, (128, 512), (512, 1), 0); del buf93  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_22], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf95, (128, 128), (128, 1), 0), reinterpret_tensor(arg138_1, (128, 512), (1, 128), 0), out=buf96)
            del arg138_1
            assert_size_stride(arg139_1, (512, ), (1, ), 'input')
            buf97 = reinterpret_tensor(buf96, (2, 64, 512), (32768, 512, 1), 0); del buf96  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_22, hidden_states_23], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf97, arg139_1, 65536, stream=raw_stream0)
            del arg139_1
            assert_size_stride(arg140_1, (128, 512), (512, 1), 'input')
            buf98 = reinterpret_tensor(buf91, (128, 128), (128, 1), 0); del buf91  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_22, hidden_states_23, layer_output_4], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf97, (128, 512), (512, 1), 0), reinterpret_tensor(arg140_1, (512, 128), (1, 512), 0), out=buf98)
            del arg140_1
            assert_size_stride_grouped((arg141_1, arg142_1, arg143_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf99 = reinterpret_tensor(buf98, (2, 64, 128), (8192, 128, 1), 0); del buf98  # reuse
            # Topologically Sorted Source Nodes: [layer_output_4, add_43, mul_23, layer_output_5], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf99, arg141_1, buf95, arg142_1, arg143_1, 16384, stream=raw_stream0)
            del arg141_1
            del arg142_1
            del arg143_1
            assert_size_stride(arg144_1, (512, 128), (128, 1), 'input')
            buf100 = reinterpret_tensor(buf97, (128, 512), (512, 1), 0); del buf97  # reuse
            # Topologically Sorted Source Nodes: [layer_output_4, add_43, mul_23, layer_output_5, layer_outputs_30], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf99, (128, 128), (128, 1), 0), reinterpret_tensor(arg144_1, (128, 512), (1, 128), 0), out=buf100)
            del arg144_1
            assert_size_stride_grouped((arg145_1, arg146_1, arg147_1), ((512, ), (512, ), (512, )), ((1, ), (1, ), (1, )), 'input')
            buf101 = reinterpret_tensor(buf100, (2, 64, 512), (32768, 512, 1), 0); del buf100  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_30, add_45, mul_24, layer_outputs_32], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf101, arg145_1, buf69, arg146_1, arg147_1, 65536, stream=raw_stream0)
            del arg145_1
            del arg146_1
            del arg147_1
            assert_size_stride(arg152_1, (128, 512), (512, 1), 'input')
            buf102 = reinterpret_tensor(buf99, (128, 128), (128, 1), 0); del buf99  # reuse
            # Topologically Sorted Source Nodes: [layer_input_14], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf101, (128, 512), (512, 1), 0), reinterpret_tensor(arg152_1, (512, 128), (1, 512), 0), out=buf102)
            del arg152_1
            assert_size_stride_grouped((arg153_1, arg154_1, arg155_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf103 = reinterpret_tensor(buf102, (2, 64, 128), (8192, 128, 1), 0); del buf102  # reuse
            # Topologically Sorted Source Nodes: [layer_input_14, mul_26, layer_input_15], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_3.run(buf103, arg153_1, arg154_1, arg155_1, 16384, stream=raw_stream0)
            del arg153_1
            del arg154_1
            del arg155_1
            assert_size_stride_grouped((arg157_1, arg156_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf104 = reinterpret_tensor(buf95, (128, 128), (128, 1), 0); del buf95  # reuse
            # Topologically Sorted Source Nodes: [layer_input_14, mul_26, layer_input_15, linear_48], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.t]
            extern_kernels.addmm(arg157_1, reinterpret_tensor(buf103, (128, 128), (128, 1), 0), reinterpret_tensor(arg156_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf104)
            del arg156_1
            del arg157_1
            assert_size_stride_grouped((arg159_1, arg158_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf105 = buf73; del buf73  # reuse
            # Topologically Sorted Source Nodes: [linear_49], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg159_1, reinterpret_tensor(buf103, (128, 128), (128, 1), 0), reinterpret_tensor(arg158_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf105)
            del arg158_1
            del arg159_1
            assert_size_stride_grouped((arg161_1, arg160_1), ((128, ), (128, 512)), ((1, ), (512, 1)), 'input')
            buf106 = reinterpret_tensor(buf103, (128, 128), (128, 1), 0); del buf103  # reuse
            # Topologically Sorted Source Nodes: [linear_50], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg161_1, reinterpret_tensor(buf101, (128, 512), (512, 1), 0), reinterpret_tensor(arg160_1, (512, 128), (1, 512), 0), alpha=1, beta=1, out=buf106)
            del arg160_1
            del arg161_1
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_7, result_2, attention_mask_1, linear_48, view_9, query_layer_3, linear_49, view_10, key_layer_3, linear_50, view_11, value_layer_3, attn_output_12], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten._unsafe_view, aten.view, aten.transpose, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
            buf108 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf104, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf105, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf106, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf107, (2, 4, 64, 64), (4096, 0, 64, 1), 0), False, scale=0.1767766952966369)
            del buf104
            del buf107
            buf109 = buf108[0]
            assert_tensor_metadata(buf109, (2, 4, 64, 32), (8192, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf109, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf108
            assert_size_stride(arg162_1, (128, 128), (128, 1), 'input')
            buf113 = buf106; del buf106  # reuse
            # Topologically Sorted Source Nodes: [transpose_15, reshape_7, layer_outputs_33], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf109, (128, 128), (128, 1), 0), reinterpret_tensor(arg162_1, (128, 128), (1, 128), 0), out=buf113)
            del arg162_1
            assert_size_stride(arg148_1, (128, 512), (512, 1), 'input')
            buf114 = reinterpret_tensor(buf109, (128, 128), (128, 1), 0); del buf109  # reuse
            # Topologically Sorted Source Nodes: [layer_input_12], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf101, (128, 512), (512, 1), 0), reinterpret_tensor(arg148_1, (512, 128), (1, 512), 0), out=buf114)
            del arg148_1
            assert_size_stride_grouped((arg163_1, arg149_1, arg150_1, arg151_1, arg164_1, arg165_1), ((128, ), (128, ), (128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf115 = reinterpret_tensor(buf113, (2, 64, 128), (8192, 128, 1), 0); del buf113  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_33, layer_input_12, mul_25, layer_input_13, add_49, mul_27, layer_outputs_34], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_4.run(buf115, arg163_1, arg149_1, buf114, arg150_1, arg151_1, arg164_1, arg165_1, 16384, stream=raw_stream0)
            del arg149_1
            del arg150_1
            del arg151_1
            del arg163_1
            del arg164_1
            del arg165_1
            assert_size_stride(arg166_1, (512, 128), (128, 1), 'input')
            buf116 = reinterpret_tensor(buf69, (128, 512), (512, 1), 0); del buf69  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_24], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf115, (128, 128), (128, 1), 0), reinterpret_tensor(arg166_1, (128, 512), (1, 128), 0), out=buf116)
            del arg166_1
            assert_size_stride(arg167_1, (512, ), (1, ), 'input')
            buf117 = reinterpret_tensor(buf116, (2, 64, 512), (32768, 512, 1), 0); del buf116  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_24, hidden_states_25], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf117, arg167_1, 65536, stream=raw_stream0)
            del arg167_1
            assert_size_stride(arg168_1, (128, 512), (512, 1), 'input')
            buf118 = buf114; del buf114  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_24, hidden_states_25, layer_outputs_35], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf117, (128, 512), (512, 1), 0), reinterpret_tensor(arg168_1, (512, 128), (1, 512), 0), out=buf118)
            del arg168_1
            assert_size_stride_grouped((arg169_1, arg170_1, arg171_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf119 = reinterpret_tensor(buf118, (2, 64, 128), (8192, 128, 1), 0); del buf118  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_35, add_51, mul_28, layer_outputs_36], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf119, arg169_1, buf115, arg170_1, arg171_1, 16384, stream=raw_stream0)
            del arg169_1
            del arg170_1
            del arg171_1
            assert_size_stride(arg172_1, (512, 128), (128, 1), 'input')
            buf120 = reinterpret_tensor(buf117, (128, 512), (512, 1), 0); del buf117  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_26], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf119, (128, 128), (128, 1), 0), reinterpret_tensor(arg172_1, (128, 512), (1, 128), 0), out=buf120)
            del arg172_1
            assert_size_stride(arg173_1, (512, ), (1, ), 'input')
            buf121 = reinterpret_tensor(buf120, (2, 64, 512), (32768, 512, 1), 0); del buf120  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_26, hidden_states_27], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf121, arg173_1, 65536, stream=raw_stream0)
            del arg173_1
            assert_size_stride(arg174_1, (128, 512), (512, 1), 'input')
            buf122 = reinterpret_tensor(buf115, (128, 128), (128, 1), 0); del buf115  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_26, hidden_states_27, layer_outputs_37], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf121, (128, 512), (512, 1), 0), reinterpret_tensor(arg174_1, (512, 128), (1, 512), 0), out=buf122)
            del arg174_1
            assert_size_stride_grouped((arg175_1, arg176_1, arg177_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf123 = reinterpret_tensor(buf122, (2, 64, 128), (8192, 128, 1), 0); del buf122  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_37, add_53, mul_29, layer_outputs_38], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf123, arg175_1, buf119, arg176_1, arg177_1, 16384, stream=raw_stream0)
            del arg175_1
            del arg176_1
            del arg177_1
            assert_size_stride(arg178_1, (512, 128), (128, 1), 'input')
            buf124 = reinterpret_tensor(buf121, (128, 512), (512, 1), 0); del buf121  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_28], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf123, (128, 128), (128, 1), 0), reinterpret_tensor(arg178_1, (128, 512), (1, 128), 0), out=buf124)
            del arg178_1
            assert_size_stride(arg179_1, (512, ), (1, ), 'input')
            buf125 = reinterpret_tensor(buf124, (2, 64, 512), (32768, 512, 1), 0); del buf124  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_28, hidden_states_29], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf125, arg179_1, 65536, stream=raw_stream0)
            del arg179_1
            assert_size_stride(arg180_1, (128, 512), (512, 1), 'input')
            buf126 = reinterpret_tensor(buf119, (128, 128), (128, 1), 0); del buf119  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_28, hidden_states_29, layer_outputs_39], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf125, (128, 512), (512, 1), 0), reinterpret_tensor(arg180_1, (512, 128), (1, 512), 0), out=buf126)
            del arg180_1
            assert_size_stride_grouped((arg181_1, arg182_1, arg183_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf127 = reinterpret_tensor(buf126, (2, 64, 128), (8192, 128, 1), 0); del buf126  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_39, add_55, mul_30, layer_outputs_40], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf127, arg181_1, buf123, arg182_1, arg183_1, 16384, stream=raw_stream0)
            del arg181_1
            del arg182_1
            del arg183_1
            assert_size_stride(arg184_1, (512, 128), (128, 1), 'input')
            buf128 = reinterpret_tensor(buf125, (128, 512), (512, 1), 0); del buf125  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_30], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf127, (128, 128), (128, 1), 0), reinterpret_tensor(arg184_1, (128, 512), (1, 128), 0), out=buf128)
            del arg184_1
            assert_size_stride(arg185_1, (512, ), (1, ), 'input')
            buf129 = reinterpret_tensor(buf128, (2, 64, 512), (32768, 512, 1), 0); del buf128  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_30, hidden_states_31], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf129, arg185_1, 65536, stream=raw_stream0)
            del arg185_1
            assert_size_stride(arg186_1, (128, 512), (512, 1), 'input')
            buf130 = reinterpret_tensor(buf123, (128, 128), (128, 1), 0); del buf123  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_30, hidden_states_31, layer_output_6], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf129, (128, 512), (512, 1), 0), reinterpret_tensor(arg186_1, (512, 128), (1, 512), 0), out=buf130)
            del arg186_1
            assert_size_stride_grouped((arg187_1, arg188_1, arg189_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf131 = reinterpret_tensor(buf130, (2, 64, 128), (8192, 128, 1), 0); del buf130  # reuse
            # Topologically Sorted Source Nodes: [layer_output_6, add_57, mul_31, layer_output_7], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf131, arg187_1, buf127, arg188_1, arg189_1, 16384, stream=raw_stream0)
            del arg187_1
            del arg188_1
            del arg189_1
            assert_size_stride(arg190_1, (512, 128), (128, 1), 'input')
            buf132 = reinterpret_tensor(buf129, (128, 512), (512, 1), 0); del buf129  # reuse
            # Topologically Sorted Source Nodes: [layer_output_6, add_57, mul_31, layer_output_7, layer_outputs_41], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf131, (128, 128), (128, 1), 0), reinterpret_tensor(arg190_1, (128, 512), (1, 128), 0), out=buf132)
            del arg190_1
            assert_size_stride_grouped((arg191_1, arg192_1, arg193_1), ((512, ), (512, ), (512, )), ((1, ), (1, ), (1, )), 'input')
            buf133 = reinterpret_tensor(buf132, (2, 64, 512), (32768, 512, 1), 0); del buf132  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_41, add_59, mul_32, layer_outputs_43], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf133, arg191_1, buf101, arg192_1, arg193_1, 65536, stream=raw_stream0)
            del arg191_1
            del arg192_1
            del arg193_1
            assert_size_stride(arg198_1, (128, 512), (512, 1), 'input')
            buf134 = reinterpret_tensor(buf131, (128, 128), (128, 1), 0); del buf131  # reuse
            # Topologically Sorted Source Nodes: [layer_input_18], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf133, (128, 512), (512, 1), 0), reinterpret_tensor(arg198_1, (512, 128), (1, 512), 0), out=buf134)
            del arg198_1
            assert_size_stride_grouped((arg199_1, arg200_1, arg201_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf135 = reinterpret_tensor(buf134, (2, 64, 128), (8192, 128, 1), 0); del buf134  # reuse
            # Topologically Sorted Source Nodes: [layer_input_18, mul_34, layer_input_19], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_3.run(buf135, arg199_1, arg200_1, arg201_1, 16384, stream=raw_stream0)
            del arg199_1
            del arg200_1
            del arg201_1
            assert_size_stride_grouped((arg203_1, arg202_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf136 = reinterpret_tensor(buf127, (128, 128), (128, 1), 0); del buf127  # reuse
            # Topologically Sorted Source Nodes: [layer_input_18, mul_34, layer_input_19, linear_63], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.t]
            extern_kernels.addmm(arg203_1, reinterpret_tensor(buf135, (128, 128), (128, 1), 0), reinterpret_tensor(arg202_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf136)
            del arg202_1
            del arg203_1
            assert_size_stride_grouped((arg205_1, arg204_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf137 = buf105; del buf105  # reuse
            # Topologically Sorted Source Nodes: [linear_64], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg205_1, reinterpret_tensor(buf135, (128, 128), (128, 1), 0), reinterpret_tensor(arg204_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf137)
            del arg204_1
            del arg205_1
            assert_size_stride_grouped((arg207_1, arg206_1), ((128, ), (128, 512)), ((1, ), (512, 1)), 'input')
            buf138 = reinterpret_tensor(buf135, (128, 128), (128, 1), 0); del buf135  # reuse
            # Topologically Sorted Source Nodes: [linear_65], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg207_1, reinterpret_tensor(buf133, (128, 512), (512, 1), 0), reinterpret_tensor(arg206_1, (512, 128), (1, 512), 0), alpha=1, beta=1, out=buf138)
            del arg206_1
            del arg207_1
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_7, result_2, attention_mask_1, linear_63, view_12, query_layer_4, linear_64, view_13, key_layer_4, linear_65, view_14, value_layer_4, attn_output_16], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten._unsafe_view, aten.view, aten.transpose, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
            buf140 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf136, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf137, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf138, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf139, (2, 4, 64, 64), (4096, 0, 64, 1), 0), False, scale=0.1767766952966369)
            del buf136
            del buf139
            buf141 = buf140[0]
            assert_tensor_metadata(buf141, (2, 4, 64, 32), (8192, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf141, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf140
            assert_size_stride(arg208_1, (128, 128), (128, 1), 'input')
            buf145 = buf138; del buf138  # reuse
            # Topologically Sorted Source Nodes: [transpose_19, reshape_9, layer_outputs_44], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf141, (128, 128), (128, 1), 0), reinterpret_tensor(arg208_1, (128, 128), (1, 128), 0), out=buf145)
            del arg208_1
            assert_size_stride(arg194_1, (128, 512), (512, 1), 'input')
            buf146 = reinterpret_tensor(buf141, (128, 128), (128, 1), 0); del buf141  # reuse
            # Topologically Sorted Source Nodes: [layer_input_16], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf133, (128, 512), (512, 1), 0), reinterpret_tensor(arg194_1, (512, 128), (1, 512), 0), out=buf146)
            del arg194_1
            assert_size_stride_grouped((arg209_1, arg195_1, arg196_1, arg197_1, arg210_1, arg211_1), ((128, ), (128, ), (128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf147 = reinterpret_tensor(buf145, (2, 64, 128), (8192, 128, 1), 0); del buf145  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_44, layer_input_16, mul_33, layer_input_17, add_63, mul_35, layer_outputs_45], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_4.run(buf147, arg209_1, arg195_1, buf146, arg196_1, arg197_1, arg210_1, arg211_1, 16384, stream=raw_stream0)
            del arg195_1
            del arg196_1
            del arg197_1
            del arg209_1
            del arg210_1
            del arg211_1
            assert_size_stride(arg212_1, (512, 128), (128, 1), 'input')
            buf148 = reinterpret_tensor(buf101, (128, 512), (512, 1), 0); del buf101  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_32], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf147, (128, 128), (128, 1), 0), reinterpret_tensor(arg212_1, (128, 512), (1, 128), 0), out=buf148)
            del arg212_1
            assert_size_stride(arg213_1, (512, ), (1, ), 'input')
            buf149 = reinterpret_tensor(buf148, (2, 64, 512), (32768, 512, 1), 0); del buf148  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_32, hidden_states_33], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf149, arg213_1, 65536, stream=raw_stream0)
            del arg213_1
            assert_size_stride(arg214_1, (128, 512), (512, 1), 'input')
            buf150 = buf146; del buf146  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_32, hidden_states_33, layer_outputs_46], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf149, (128, 512), (512, 1), 0), reinterpret_tensor(arg214_1, (512, 128), (1, 512), 0), out=buf150)
            del arg214_1
            assert_size_stride_grouped((arg215_1, arg216_1, arg217_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf151 = reinterpret_tensor(buf150, (2, 64, 128), (8192, 128, 1), 0); del buf150  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_46, add_65, mul_36, layer_outputs_47], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf151, arg215_1, buf147, arg216_1, arg217_1, 16384, stream=raw_stream0)
            del arg215_1
            del arg216_1
            del arg217_1
            assert_size_stride(arg218_1, (512, 128), (128, 1), 'input')
            buf152 = reinterpret_tensor(buf149, (128, 512), (512, 1), 0); del buf149  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_34], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf151, (128, 128), (128, 1), 0), reinterpret_tensor(arg218_1, (128, 512), (1, 128), 0), out=buf152)
            del arg218_1
            assert_size_stride(arg219_1, (512, ), (1, ), 'input')
            buf153 = reinterpret_tensor(buf152, (2, 64, 512), (32768, 512, 1), 0); del buf152  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_34, hidden_states_35], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf153, arg219_1, 65536, stream=raw_stream0)
            del arg219_1
            assert_size_stride(arg220_1, (128, 512), (512, 1), 'input')
            buf154 = reinterpret_tensor(buf147, (128, 128), (128, 1), 0); del buf147  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_34, hidden_states_35, layer_outputs_48], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf153, (128, 512), (512, 1), 0), reinterpret_tensor(arg220_1, (512, 128), (1, 512), 0), out=buf154)
            del arg220_1
            assert_size_stride_grouped((arg221_1, arg222_1, arg223_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf155 = reinterpret_tensor(buf154, (2, 64, 128), (8192, 128, 1), 0); del buf154  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_48, add_67, mul_37, layer_outputs_49], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf155, arg221_1, buf151, arg222_1, arg223_1, 16384, stream=raw_stream0)
            del arg221_1
            del arg222_1
            del arg223_1
            assert_size_stride(arg224_1, (512, 128), (128, 1), 'input')
            buf156 = reinterpret_tensor(buf153, (128, 512), (512, 1), 0); del buf153  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_36], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf155, (128, 128), (128, 1), 0), reinterpret_tensor(arg224_1, (128, 512), (1, 128), 0), out=buf156)
            del arg224_1
            assert_size_stride(arg225_1, (512, ), (1, ), 'input')
            buf157 = reinterpret_tensor(buf156, (2, 64, 512), (32768, 512, 1), 0); del buf156  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_36, hidden_states_37], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf157, arg225_1, 65536, stream=raw_stream0)
            del arg225_1
            assert_size_stride(arg226_1, (128, 512), (512, 1), 'input')
            buf158 = reinterpret_tensor(buf151, (128, 128), (128, 1), 0); del buf151  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_36, hidden_states_37, layer_outputs_50], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf157, (128, 512), (512, 1), 0), reinterpret_tensor(arg226_1, (512, 128), (1, 512), 0), out=buf158)
            del arg226_1
            assert_size_stride_grouped((arg227_1, arg228_1, arg229_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf159 = reinterpret_tensor(buf158, (2, 64, 128), (8192, 128, 1), 0); del buf158  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_50, add_69, mul_38, layer_outputs_51], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf159, arg227_1, buf155, arg228_1, arg229_1, 16384, stream=raw_stream0)
            del arg227_1
            del arg228_1
            del arg229_1
            assert_size_stride(arg230_1, (512, 128), (128, 1), 'input')
            buf160 = reinterpret_tensor(buf157, (128, 512), (512, 1), 0); del buf157  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_38], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf159, (128, 128), (128, 1), 0), reinterpret_tensor(arg230_1, (128, 512), (1, 128), 0), out=buf160)
            del arg230_1
            assert_size_stride(arg231_1, (512, ), (1, ), 'input')
            buf161 = reinterpret_tensor(buf160, (2, 64, 512), (32768, 512, 1), 0); del buf160  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_38, hidden_states_39], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf161, arg231_1, 65536, stream=raw_stream0)
            del arg231_1
            assert_size_stride(arg232_1, (128, 512), (512, 1), 'input')
            buf162 = reinterpret_tensor(buf155, (128, 128), (128, 1), 0); del buf155  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_38, hidden_states_39, layer_output_8], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf161, (128, 512), (512, 1), 0), reinterpret_tensor(arg232_1, (512, 128), (1, 512), 0), out=buf162)
            del arg232_1
            assert_size_stride_grouped((arg233_1, arg234_1, arg235_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf163 = reinterpret_tensor(buf162, (2, 64, 128), (8192, 128, 1), 0); del buf162  # reuse
            # Topologically Sorted Source Nodes: [layer_output_8, add_71, mul_39, layer_output_9], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf163, arg233_1, buf159, arg234_1, arg235_1, 16384, stream=raw_stream0)
            del arg233_1
            del arg234_1
            del arg235_1
            assert_size_stride(arg236_1, (512, 128), (128, 1), 'input')
            buf164 = reinterpret_tensor(buf161, (128, 512), (512, 1), 0); del buf161  # reuse
            # Topologically Sorted Source Nodes: [layer_output_8, add_71, mul_39, layer_output_9, layer_outputs_52], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf163, (128, 128), (128, 1), 0), reinterpret_tensor(arg236_1, (128, 512), (1, 128), 0), out=buf164)
            del arg236_1
            assert_size_stride_grouped((arg237_1, arg238_1, arg239_1), ((512, ), (512, ), (512, )), ((1, ), (1, ), (1, )), 'input')
            buf165 = reinterpret_tensor(buf164, (2, 64, 512), (32768, 512, 1), 0); del buf164  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_52, add_73, mul_40, layer_outputs_54], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf165, arg237_1, buf133, arg238_1, arg239_1, 65536, stream=raw_stream0)
            del arg237_1
            del arg238_1
            del arg239_1
            assert_size_stride(arg244_1, (128, 512), (512, 1), 'input')
            buf166 = reinterpret_tensor(buf163, (128, 128), (128, 1), 0); del buf163  # reuse
            # Topologically Sorted Source Nodes: [layer_input_22], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf165, (128, 512), (512, 1), 0), reinterpret_tensor(arg244_1, (512, 128), (1, 512), 0), out=buf166)
            del arg244_1
            assert_size_stride_grouped((arg245_1, arg246_1, arg247_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf167 = reinterpret_tensor(buf166, (2, 64, 128), (8192, 128, 1), 0); del buf166  # reuse
            # Topologically Sorted Source Nodes: [layer_input_22, mul_42, layer_input_23], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_3.run(buf167, arg245_1, arg246_1, arg247_1, 16384, stream=raw_stream0)
            del arg245_1
            del arg246_1
            del arg247_1
            assert_size_stride_grouped((arg249_1, arg248_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf168 = reinterpret_tensor(buf159, (128, 128), (128, 1), 0); del buf159  # reuse
            # Topologically Sorted Source Nodes: [layer_input_22, mul_42, layer_input_23, linear_78], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.t]
            extern_kernels.addmm(arg249_1, reinterpret_tensor(buf167, (128, 128), (128, 1), 0), reinterpret_tensor(arg248_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf168)
            del arg248_1
            del arg249_1
            assert_size_stride_grouped((arg251_1, arg250_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf169 = buf137; del buf137  # reuse
            # Topologically Sorted Source Nodes: [linear_79], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg251_1, reinterpret_tensor(buf167, (128, 128), (128, 1), 0), reinterpret_tensor(arg250_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf169)
            del arg250_1
            del arg251_1
            assert_size_stride_grouped((arg253_1, arg252_1), ((128, ), (128, 512)), ((1, ), (512, 1)), 'input')
            buf170 = reinterpret_tensor(buf167, (128, 128), (128, 1), 0); del buf167  # reuse
            # Topologically Sorted Source Nodes: [linear_80], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg253_1, reinterpret_tensor(buf165, (128, 512), (512, 1), 0), reinterpret_tensor(arg252_1, (512, 128), (1, 512), 0), alpha=1, beta=1, out=buf170)
            del arg252_1
            del arg253_1
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_7, result_2, attention_mask_1, linear_78, view_15, query_layer_5, linear_79, view_16, key_layer_5, linear_80, view_17, value_layer_5, attn_output_20], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten._unsafe_view, aten.view, aten.transpose, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
            buf172 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf168, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf169, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf170, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf171, (2, 4, 64, 64), (4096, 0, 64, 1), 0), False, scale=0.1767766952966369)
            del buf168
            del buf171
            buf173 = buf172[0]
            assert_tensor_metadata(buf173, (2, 4, 64, 32), (8192, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf173, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf172
            assert_size_stride(arg254_1, (128, 128), (128, 1), 'input')
            buf177 = buf170; del buf170  # reuse
            # Topologically Sorted Source Nodes: [transpose_23, reshape_11, layer_outputs_55], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf173, (128, 128), (128, 1), 0), reinterpret_tensor(arg254_1, (128, 128), (1, 128), 0), out=buf177)
            del arg254_1
            assert_size_stride(arg240_1, (128, 512), (512, 1), 'input')
            buf178 = reinterpret_tensor(buf173, (128, 128), (128, 1), 0); del buf173  # reuse
            # Topologically Sorted Source Nodes: [layer_input_20], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf165, (128, 512), (512, 1), 0), reinterpret_tensor(arg240_1, (512, 128), (1, 512), 0), out=buf178)
            del arg240_1
            assert_size_stride_grouped((arg255_1, arg241_1, arg242_1, arg243_1, arg256_1, arg257_1), ((128, ), (128, ), (128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf179 = reinterpret_tensor(buf177, (2, 64, 128), (8192, 128, 1), 0); del buf177  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_55, layer_input_20, mul_41, layer_input_21, add_77, mul_43, layer_outputs_56], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_4.run(buf179, arg255_1, arg241_1, buf178, arg242_1, arg243_1, arg256_1, arg257_1, 16384, stream=raw_stream0)
            del arg241_1
            del arg242_1
            del arg243_1
            del arg255_1
            del arg256_1
            del arg257_1
            assert_size_stride(arg258_1, (512, 128), (128, 1), 'input')
            buf180 = reinterpret_tensor(buf133, (128, 512), (512, 1), 0); del buf133  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_40], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf179, (128, 128), (128, 1), 0), reinterpret_tensor(arg258_1, (128, 512), (1, 128), 0), out=buf180)
            del arg258_1
            assert_size_stride(arg259_1, (512, ), (1, ), 'input')
            buf181 = reinterpret_tensor(buf180, (2, 64, 512), (32768, 512, 1), 0); del buf180  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_40, hidden_states_41], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf181, arg259_1, 65536, stream=raw_stream0)
            del arg259_1
            assert_size_stride(arg260_1, (128, 512), (512, 1), 'input')
            buf182 = buf178; del buf178  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_40, hidden_states_41, layer_outputs_57], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf181, (128, 512), (512, 1), 0), reinterpret_tensor(arg260_1, (512, 128), (1, 512), 0), out=buf182)
            del arg260_1
            assert_size_stride_grouped((arg261_1, arg262_1, arg263_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf183 = reinterpret_tensor(buf182, (2, 64, 128), (8192, 128, 1), 0); del buf182  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_57, add_79, mul_44, layer_outputs_58], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf183, arg261_1, buf179, arg262_1, arg263_1, 16384, stream=raw_stream0)
            del arg261_1
            del arg262_1
            del arg263_1
            assert_size_stride(arg264_1, (512, 128), (128, 1), 'input')
            buf184 = reinterpret_tensor(buf181, (128, 512), (512, 1), 0); del buf181  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_42], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf183, (128, 128), (128, 1), 0), reinterpret_tensor(arg264_1, (128, 512), (1, 128), 0), out=buf184)
            del arg264_1
            assert_size_stride(arg265_1, (512, ), (1, ), 'input')
            buf185 = reinterpret_tensor(buf184, (2, 64, 512), (32768, 512, 1), 0); del buf184  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_42, hidden_states_43], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf185, arg265_1, 65536, stream=raw_stream0)
            del arg265_1
            assert_size_stride(arg266_1, (128, 512), (512, 1), 'input')
            buf186 = reinterpret_tensor(buf179, (128, 128), (128, 1), 0); del buf179  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_42, hidden_states_43, layer_outputs_59], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf185, (128, 512), (512, 1), 0), reinterpret_tensor(arg266_1, (512, 128), (1, 512), 0), out=buf186)
            del arg266_1
            assert_size_stride_grouped((arg267_1, arg268_1, arg269_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf187 = reinterpret_tensor(buf186, (2, 64, 128), (8192, 128, 1), 0); del buf186  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_59, add_81, mul_45, layer_outputs_60], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf187, arg267_1, buf183, arg268_1, arg269_1, 16384, stream=raw_stream0)
            del arg267_1
            del arg268_1
            del arg269_1
            assert_size_stride(arg270_1, (512, 128), (128, 1), 'input')
            buf188 = reinterpret_tensor(buf185, (128, 512), (512, 1), 0); del buf185  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_44], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf187, (128, 128), (128, 1), 0), reinterpret_tensor(arg270_1, (128, 512), (1, 128), 0), out=buf188)
            del arg270_1
            assert_size_stride(arg271_1, (512, ), (1, ), 'input')
            buf189 = reinterpret_tensor(buf188, (2, 64, 512), (32768, 512, 1), 0); del buf188  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_44, hidden_states_45], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf189, arg271_1, 65536, stream=raw_stream0)
            del arg271_1
            assert_size_stride(arg272_1, (128, 512), (512, 1), 'input')
            buf190 = reinterpret_tensor(buf183, (128, 128), (128, 1), 0); del buf183  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_44, hidden_states_45, layer_outputs_61], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf189, (128, 512), (512, 1), 0), reinterpret_tensor(arg272_1, (512, 128), (1, 512), 0), out=buf190)
            del arg272_1
            assert_size_stride_grouped((arg273_1, arg274_1, arg275_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf191 = reinterpret_tensor(buf190, (2, 64, 128), (8192, 128, 1), 0); del buf190  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_61, add_83, mul_46, layer_outputs_62], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf191, arg273_1, buf187, arg274_1, arg275_1, 16384, stream=raw_stream0)
            del arg273_1
            del arg274_1
            del arg275_1
            assert_size_stride(arg276_1, (512, 128), (128, 1), 'input')
            buf192 = reinterpret_tensor(buf189, (128, 512), (512, 1), 0); del buf189  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_46], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf191, (128, 128), (128, 1), 0), reinterpret_tensor(arg276_1, (128, 512), (1, 128), 0), out=buf192)
            del arg276_1
            assert_size_stride(arg277_1, (512, ), (1, ), 'input')
            buf193 = reinterpret_tensor(buf192, (2, 64, 512), (32768, 512, 1), 0); del buf192  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_46, hidden_states_47], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf193, arg277_1, 65536, stream=raw_stream0)
            del arg277_1
            assert_size_stride(arg278_1, (128, 512), (512, 1), 'input')
            buf194 = reinterpret_tensor(buf187, (128, 128), (128, 1), 0); del buf187  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_46, hidden_states_47, layer_output_10], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf193, (128, 512), (512, 1), 0), reinterpret_tensor(arg278_1, (512, 128), (1, 512), 0), out=buf194)
            del arg278_1
            assert_size_stride_grouped((arg279_1, arg280_1, arg281_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf195 = reinterpret_tensor(buf194, (2, 64, 128), (8192, 128, 1), 0); del buf194  # reuse
            # Topologically Sorted Source Nodes: [layer_output_10, add_85, mul_47, layer_output_11], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf195, arg279_1, buf191, arg280_1, arg281_1, 16384, stream=raw_stream0)
            del arg279_1
            del arg280_1
            del arg281_1
            assert_size_stride(arg282_1, (512, 128), (128, 1), 'input')
            buf196 = reinterpret_tensor(buf193, (128, 512), (512, 1), 0); del buf193  # reuse
            # Topologically Sorted Source Nodes: [layer_output_10, add_85, mul_47, layer_output_11, layer_outputs_63], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf195, (128, 128), (128, 1), 0), reinterpret_tensor(arg282_1, (128, 512), (1, 128), 0), out=buf196)
            del arg282_1
            assert_size_stride_grouped((arg283_1, arg284_1, arg285_1), ((512, ), (512, ), (512, )), ((1, ), (1, ), (1, )), 'input')
            buf197 = reinterpret_tensor(buf196, (2, 64, 512), (32768, 512, 1), 0); del buf196  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_63, add_87, mul_48, layer_outputs_65], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf197, arg283_1, buf165, arg284_1, arg285_1, 65536, stream=raw_stream0)
            del arg283_1
            del arg284_1
            del arg285_1
            assert_size_stride(arg290_1, (128, 512), (512, 1), 'input')
            buf198 = reinterpret_tensor(buf195, (128, 128), (128, 1), 0); del buf195  # reuse
            # Topologically Sorted Source Nodes: [layer_input_26], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf197, (128, 512), (512, 1), 0), reinterpret_tensor(arg290_1, (512, 128), (1, 512), 0), out=buf198)
            del arg290_1
            assert_size_stride_grouped((arg291_1, arg292_1, arg293_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf199 = reinterpret_tensor(buf198, (2, 64, 128), (8192, 128, 1), 0); del buf198  # reuse
            # Topologically Sorted Source Nodes: [layer_input_26, mul_50, layer_input_27], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_3.run(buf199, arg291_1, arg292_1, arg293_1, 16384, stream=raw_stream0)
            del arg291_1
            del arg292_1
            del arg293_1
            assert_size_stride_grouped((arg295_1, arg294_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf200 = reinterpret_tensor(buf191, (128, 128), (128, 1), 0); del buf191  # reuse
            # Topologically Sorted Source Nodes: [layer_input_26, mul_50, layer_input_27, linear_93], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.t]
            extern_kernels.addmm(arg295_1, reinterpret_tensor(buf199, (128, 128), (128, 1), 0), reinterpret_tensor(arg294_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf200)
            del arg294_1
            del arg295_1
            assert_size_stride_grouped((arg297_1, arg296_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf201 = buf169; del buf169  # reuse
            # Topologically Sorted Source Nodes: [linear_94], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg297_1, reinterpret_tensor(buf199, (128, 128), (128, 1), 0), reinterpret_tensor(arg296_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf201)
            del arg296_1
            del arg297_1
            assert_size_stride_grouped((arg299_1, arg298_1), ((128, ), (128, 512)), ((1, ), (512, 1)), 'input')
            buf202 = reinterpret_tensor(buf199, (128, 128), (128, 1), 0); del buf199  # reuse
            # Topologically Sorted Source Nodes: [linear_95], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg299_1, reinterpret_tensor(buf197, (128, 512), (512, 1), 0), reinterpret_tensor(arg298_1, (512, 128), (1, 512), 0), alpha=1, beta=1, out=buf202)
            del arg298_1
            del arg299_1
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_7, result_2, attention_mask_1, linear_93, view_18, query_layer_6, linear_94, view_19, key_layer_6, linear_95, view_20, value_layer_6, attn_output_24], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten._unsafe_view, aten.view, aten.transpose, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
            buf204 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf200, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf201, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf202, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf203, (2, 4, 64, 64), (4096, 0, 64, 1), 0), False, scale=0.1767766952966369)
            del buf200
            del buf203
            buf205 = buf204[0]
            assert_tensor_metadata(buf205, (2, 4, 64, 32), (8192, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf205, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf204
            assert_size_stride(arg300_1, (128, 128), (128, 1), 'input')
            buf209 = buf202; del buf202  # reuse
            # Topologically Sorted Source Nodes: [transpose_27, reshape_13, layer_outputs_66], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf205, (128, 128), (128, 1), 0), reinterpret_tensor(arg300_1, (128, 128), (1, 128), 0), out=buf209)
            del arg300_1
            assert_size_stride(arg286_1, (128, 512), (512, 1), 'input')
            buf210 = reinterpret_tensor(buf205, (128, 128), (128, 1), 0); del buf205  # reuse
            # Topologically Sorted Source Nodes: [layer_input_24], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf197, (128, 512), (512, 1), 0), reinterpret_tensor(arg286_1, (512, 128), (1, 512), 0), out=buf210)
            del arg286_1
            assert_size_stride_grouped((arg301_1, arg287_1, arg288_1, arg289_1, arg302_1, arg303_1), ((128, ), (128, ), (128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf211 = reinterpret_tensor(buf209, (2, 64, 128), (8192, 128, 1), 0); del buf209  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_66, layer_input_24, mul_49, layer_input_25, add_91, mul_51, layer_outputs_67], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_4.run(buf211, arg301_1, arg287_1, buf210, arg288_1, arg289_1, arg302_1, arg303_1, 16384, stream=raw_stream0)
            del arg287_1
            del arg288_1
            del arg289_1
            del arg301_1
            del arg302_1
            del arg303_1
            assert_size_stride(arg304_1, (512, 128), (128, 1), 'input')
            buf212 = reinterpret_tensor(buf165, (128, 512), (512, 1), 0); del buf165  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_48], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf211, (128, 128), (128, 1), 0), reinterpret_tensor(arg304_1, (128, 512), (1, 128), 0), out=buf212)
            del arg304_1
            assert_size_stride(arg305_1, (512, ), (1, ), 'input')
            buf213 = reinterpret_tensor(buf212, (2, 64, 512), (32768, 512, 1), 0); del buf212  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_48, hidden_states_49], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf213, arg305_1, 65536, stream=raw_stream0)
            del arg305_1
            assert_size_stride(arg306_1, (128, 512), (512, 1), 'input')
            buf214 = buf210; del buf210  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_48, hidden_states_49, layer_outputs_68], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf213, (128, 512), (512, 1), 0), reinterpret_tensor(arg306_1, (512, 128), (1, 512), 0), out=buf214)
            del arg306_1
            assert_size_stride_grouped((arg307_1, arg308_1, arg309_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf215 = reinterpret_tensor(buf214, (2, 64, 128), (8192, 128, 1), 0); del buf214  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_68, add_93, mul_52, layer_outputs_69], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf215, arg307_1, buf211, arg308_1, arg309_1, 16384, stream=raw_stream0)
            del arg307_1
            del arg308_1
            del arg309_1
            assert_size_stride(arg310_1, (512, 128), (128, 1), 'input')
            buf216 = reinterpret_tensor(buf213, (128, 512), (512, 1), 0); del buf213  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_50], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf215, (128, 128), (128, 1), 0), reinterpret_tensor(arg310_1, (128, 512), (1, 128), 0), out=buf216)
            del arg310_1
            assert_size_stride(arg311_1, (512, ), (1, ), 'input')
            buf217 = reinterpret_tensor(buf216, (2, 64, 512), (32768, 512, 1), 0); del buf216  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_50, hidden_states_51], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf217, arg311_1, 65536, stream=raw_stream0)
            del arg311_1
            assert_size_stride(arg312_1, (128, 512), (512, 1), 'input')
            buf218 = reinterpret_tensor(buf211, (128, 128), (128, 1), 0); del buf211  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_50, hidden_states_51, layer_outputs_70], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf217, (128, 512), (512, 1), 0), reinterpret_tensor(arg312_1, (512, 128), (1, 512), 0), out=buf218)
            del arg312_1
            assert_size_stride_grouped((arg313_1, arg314_1, arg315_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf219 = reinterpret_tensor(buf218, (2, 64, 128), (8192, 128, 1), 0); del buf218  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_70, add_95, mul_53, layer_outputs_71], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf219, arg313_1, buf215, arg314_1, arg315_1, 16384, stream=raw_stream0)
            del arg313_1
            del arg314_1
            del arg315_1
            assert_size_stride(arg316_1, (512, 128), (128, 1), 'input')
            buf220 = reinterpret_tensor(buf217, (128, 512), (512, 1), 0); del buf217  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_52], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf219, (128, 128), (128, 1), 0), reinterpret_tensor(arg316_1, (128, 512), (1, 128), 0), out=buf220)
            del arg316_1
            assert_size_stride(arg317_1, (512, ), (1, ), 'input')
            buf221 = reinterpret_tensor(buf220, (2, 64, 512), (32768, 512, 1), 0); del buf220  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_52, hidden_states_53], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf221, arg317_1, 65536, stream=raw_stream0)
            del arg317_1
            assert_size_stride(arg318_1, (128, 512), (512, 1), 'input')
            buf222 = reinterpret_tensor(buf215, (128, 128), (128, 1), 0); del buf215  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_52, hidden_states_53, layer_outputs_72], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf221, (128, 512), (512, 1), 0), reinterpret_tensor(arg318_1, (512, 128), (1, 512), 0), out=buf222)
            del arg318_1
            assert_size_stride_grouped((arg319_1, arg320_1, arg321_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf223 = reinterpret_tensor(buf222, (2, 64, 128), (8192, 128, 1), 0); del buf222  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_72, add_97, mul_54, layer_outputs_73], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf223, arg319_1, buf219, arg320_1, arg321_1, 16384, stream=raw_stream0)
            del arg319_1
            del arg320_1
            del arg321_1
            assert_size_stride(arg322_1, (512, 128), (128, 1), 'input')
            buf224 = reinterpret_tensor(buf221, (128, 512), (512, 1), 0); del buf221  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_54], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf223, (128, 128), (128, 1), 0), reinterpret_tensor(arg322_1, (128, 512), (1, 128), 0), out=buf224)
            del arg322_1
            assert_size_stride(arg323_1, (512, ), (1, ), 'input')
            buf225 = reinterpret_tensor(buf224, (2, 64, 512), (32768, 512, 1), 0); del buf224  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_54, hidden_states_55], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf225, arg323_1, 65536, stream=raw_stream0)
            del arg323_1
            assert_size_stride(arg324_1, (128, 512), (512, 1), 'input')
            buf226 = reinterpret_tensor(buf219, (128, 128), (128, 1), 0); del buf219  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_54, hidden_states_55, layer_output_12], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf225, (128, 512), (512, 1), 0), reinterpret_tensor(arg324_1, (512, 128), (1, 512), 0), out=buf226)
            del arg324_1
            assert_size_stride_grouped((arg325_1, arg326_1, arg327_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf227 = reinterpret_tensor(buf226, (2, 64, 128), (8192, 128, 1), 0); del buf226  # reuse
            # Topologically Sorted Source Nodes: [layer_output_12, add_99, mul_55, layer_output_13], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf227, arg325_1, buf223, arg326_1, arg327_1, 16384, stream=raw_stream0)
            del arg325_1
            del arg326_1
            del arg327_1
            assert_size_stride(arg328_1, (512, 128), (128, 1), 'input')
            buf228 = reinterpret_tensor(buf225, (128, 512), (512, 1), 0); del buf225  # reuse
            # Topologically Sorted Source Nodes: [layer_output_12, add_99, mul_55, layer_output_13, layer_outputs_74], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf227, (128, 128), (128, 1), 0), reinterpret_tensor(arg328_1, (128, 512), (1, 128), 0), out=buf228)
            del arg328_1
            assert_size_stride_grouped((arg329_1, arg330_1, arg331_1), ((512, ), (512, ), (512, )), ((1, ), (1, ), (1, )), 'input')
            buf229 = reinterpret_tensor(buf228, (2, 64, 512), (32768, 512, 1), 0); del buf228  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_74, add_101, mul_56, layer_outputs_76], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf229, arg329_1, buf197, arg330_1, arg331_1, 65536, stream=raw_stream0)
            del arg329_1
            del arg330_1
            del arg331_1
            assert_size_stride(arg336_1, (128, 512), (512, 1), 'input')
            buf230 = reinterpret_tensor(buf227, (128, 128), (128, 1), 0); del buf227  # reuse
            # Topologically Sorted Source Nodes: [layer_input_30], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf229, (128, 512), (512, 1), 0), reinterpret_tensor(arg336_1, (512, 128), (1, 512), 0), out=buf230)
            del arg336_1
            assert_size_stride_grouped((arg337_1, arg338_1, arg339_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf231 = reinterpret_tensor(buf230, (2, 64, 128), (8192, 128, 1), 0); del buf230  # reuse
            # Topologically Sorted Source Nodes: [layer_input_30, mul_58, layer_input_31], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_3.run(buf231, arg337_1, arg338_1, arg339_1, 16384, stream=raw_stream0)
            del arg337_1
            del arg338_1
            del arg339_1
            assert_size_stride_grouped((arg341_1, arg340_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf232 = reinterpret_tensor(buf223, (128, 128), (128, 1), 0); del buf223  # reuse
            # Topologically Sorted Source Nodes: [layer_input_30, mul_58, layer_input_31, linear_108], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.t]
            extern_kernels.addmm(arg341_1, reinterpret_tensor(buf231, (128, 128), (128, 1), 0), reinterpret_tensor(arg340_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf232)
            del arg340_1
            del arg341_1
            assert_size_stride_grouped((arg343_1, arg342_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf233 = buf201; del buf201  # reuse
            # Topologically Sorted Source Nodes: [linear_109], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg343_1, reinterpret_tensor(buf231, (128, 128), (128, 1), 0), reinterpret_tensor(arg342_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf233)
            del arg342_1
            del arg343_1
            assert_size_stride_grouped((arg345_1, arg344_1), ((128, ), (128, 512)), ((1, ), (512, 1)), 'input')
            buf234 = reinterpret_tensor(buf231, (128, 128), (128, 1), 0); del buf231  # reuse
            # Topologically Sorted Source Nodes: [linear_110], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg345_1, reinterpret_tensor(buf229, (128, 512), (512, 1), 0), reinterpret_tensor(arg344_1, (512, 128), (1, 512), 0), alpha=1, beta=1, out=buf234)
            del arg344_1
            del arg345_1
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_7, result_2, attention_mask_1, linear_108, view_21, query_layer_7, linear_109, view_22, key_layer_7, linear_110, view_23, value_layer_7, attn_output_28], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten._unsafe_view, aten.view, aten.transpose, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
            buf236 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf232, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf233, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf234, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf235, (2, 4, 64, 64), (4096, 0, 64, 1), 0), False, scale=0.1767766952966369)
            del buf232
            del buf235
            buf237 = buf236[0]
            assert_tensor_metadata(buf237, (2, 4, 64, 32), (8192, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf237, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf236
            assert_size_stride(arg346_1, (128, 128), (128, 1), 'input')
            buf241 = buf234; del buf234  # reuse
            # Topologically Sorted Source Nodes: [transpose_31, reshape_15, layer_outputs_77], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf237, (128, 128), (128, 1), 0), reinterpret_tensor(arg346_1, (128, 128), (1, 128), 0), out=buf241)
            del arg346_1
            assert_size_stride(arg332_1, (128, 512), (512, 1), 'input')
            buf242 = reinterpret_tensor(buf237, (128, 128), (128, 1), 0); del buf237  # reuse
            # Topologically Sorted Source Nodes: [layer_input_28], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf229, (128, 512), (512, 1), 0), reinterpret_tensor(arg332_1, (512, 128), (1, 512), 0), out=buf242)
            del arg332_1
            assert_size_stride_grouped((arg347_1, arg333_1, arg334_1, arg335_1, arg348_1, arg349_1), ((128, ), (128, ), (128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf243 = reinterpret_tensor(buf241, (2, 64, 128), (8192, 128, 1), 0); del buf241  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_77, layer_input_28, mul_57, layer_input_29, add_105, mul_59, layer_outputs_78], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_4.run(buf243, arg347_1, arg333_1, buf242, arg334_1, arg335_1, arg348_1, arg349_1, 16384, stream=raw_stream0)
            del arg333_1
            del arg334_1
            del arg335_1
            del arg347_1
            del arg348_1
            del arg349_1
            assert_size_stride(arg350_1, (512, 128), (128, 1), 'input')
            buf244 = reinterpret_tensor(buf197, (128, 512), (512, 1), 0); del buf197  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_56], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf243, (128, 128), (128, 1), 0), reinterpret_tensor(arg350_1, (128, 512), (1, 128), 0), out=buf244)
            del arg350_1
            assert_size_stride(arg351_1, (512, ), (1, ), 'input')
            buf245 = reinterpret_tensor(buf244, (2, 64, 512), (32768, 512, 1), 0); del buf244  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_56, hidden_states_57], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf245, arg351_1, 65536, stream=raw_stream0)
            del arg351_1
            assert_size_stride(arg352_1, (128, 512), (512, 1), 'input')
            buf246 = buf242; del buf242  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_56, hidden_states_57, layer_outputs_79], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf245, (128, 512), (512, 1), 0), reinterpret_tensor(arg352_1, (512, 128), (1, 512), 0), out=buf246)
            del arg352_1
            assert_size_stride_grouped((arg353_1, arg354_1, arg355_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf247 = reinterpret_tensor(buf246, (2, 64, 128), (8192, 128, 1), 0); del buf246  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_79, add_107, mul_60, layer_outputs_80], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf247, arg353_1, buf243, arg354_1, arg355_1, 16384, stream=raw_stream0)
            del arg353_1
            del arg354_1
            del arg355_1
            assert_size_stride(arg356_1, (512, 128), (128, 1), 'input')
            buf248 = reinterpret_tensor(buf245, (128, 512), (512, 1), 0); del buf245  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_58], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf247, (128, 128), (128, 1), 0), reinterpret_tensor(arg356_1, (128, 512), (1, 128), 0), out=buf248)
            del arg356_1
            assert_size_stride(arg357_1, (512, ), (1, ), 'input')
            buf249 = reinterpret_tensor(buf248, (2, 64, 512), (32768, 512, 1), 0); del buf248  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_58, hidden_states_59], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf249, arg357_1, 65536, stream=raw_stream0)
            del arg357_1
            assert_size_stride(arg358_1, (128, 512), (512, 1), 'input')
            buf250 = reinterpret_tensor(buf243, (128, 128), (128, 1), 0); del buf243  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_58, hidden_states_59, layer_outputs_81], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf249, (128, 512), (512, 1), 0), reinterpret_tensor(arg358_1, (512, 128), (1, 512), 0), out=buf250)
            del arg358_1
            assert_size_stride_grouped((arg359_1, arg360_1, arg361_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf251 = reinterpret_tensor(buf250, (2, 64, 128), (8192, 128, 1), 0); del buf250  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_81, add_109, mul_61, layer_outputs_82], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf251, arg359_1, buf247, arg360_1, arg361_1, 16384, stream=raw_stream0)
            del arg359_1
            del arg360_1
            del arg361_1
            assert_size_stride(arg362_1, (512, 128), (128, 1), 'input')
            buf252 = reinterpret_tensor(buf249, (128, 512), (512, 1), 0); del buf249  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_60], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf251, (128, 128), (128, 1), 0), reinterpret_tensor(arg362_1, (128, 512), (1, 128), 0), out=buf252)
            del arg362_1
            assert_size_stride(arg363_1, (512, ), (1, ), 'input')
            buf253 = reinterpret_tensor(buf252, (2, 64, 512), (32768, 512, 1), 0); del buf252  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_60, hidden_states_61], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf253, arg363_1, 65536, stream=raw_stream0)
            del arg363_1
            assert_size_stride(arg364_1, (128, 512), (512, 1), 'input')
            buf254 = reinterpret_tensor(buf247, (128, 128), (128, 1), 0); del buf247  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_60, hidden_states_61, layer_outputs_83], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf253, (128, 512), (512, 1), 0), reinterpret_tensor(arg364_1, (512, 128), (1, 512), 0), out=buf254)
            del arg364_1
            assert_size_stride_grouped((arg365_1, arg366_1, arg367_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf255 = reinterpret_tensor(buf254, (2, 64, 128), (8192, 128, 1), 0); del buf254  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_83, add_111, mul_62, layer_outputs_84], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf255, arg365_1, buf251, arg366_1, arg367_1, 16384, stream=raw_stream0)
            del arg365_1
            del arg366_1
            del arg367_1
            assert_size_stride(arg368_1, (512, 128), (128, 1), 'input')
            buf256 = reinterpret_tensor(buf253, (128, 512), (512, 1), 0); del buf253  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_62], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf255, (128, 128), (128, 1), 0), reinterpret_tensor(arg368_1, (128, 512), (1, 128), 0), out=buf256)
            del arg368_1
            assert_size_stride(arg369_1, (512, ), (1, ), 'input')
            buf257 = reinterpret_tensor(buf256, (2, 64, 512), (32768, 512, 1), 0); del buf256  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_62, hidden_states_63], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf257, arg369_1, 65536, stream=raw_stream0)
            del arg369_1
            assert_size_stride(arg370_1, (128, 512), (512, 1), 'input')
            buf258 = reinterpret_tensor(buf251, (128, 128), (128, 1), 0); del buf251  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_62, hidden_states_63, layer_output_14], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf257, (128, 512), (512, 1), 0), reinterpret_tensor(arg370_1, (512, 128), (1, 512), 0), out=buf258)
            del arg370_1
            assert_size_stride_grouped((arg371_1, arg372_1, arg373_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf259 = reinterpret_tensor(buf258, (2, 64, 128), (8192, 128, 1), 0); del buf258  # reuse
            # Topologically Sorted Source Nodes: [layer_output_14, add_113, mul_63, layer_output_15], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf259, arg371_1, buf255, arg372_1, arg373_1, 16384, stream=raw_stream0)
            del arg371_1
            del arg372_1
            del arg373_1
            assert_size_stride(arg374_1, (512, 128), (128, 1), 'input')
            buf260 = reinterpret_tensor(buf257, (128, 512), (512, 1), 0); del buf257  # reuse
            # Topologically Sorted Source Nodes: [layer_output_14, add_113, mul_63, layer_output_15, layer_outputs_85], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf259, (128, 128), (128, 1), 0), reinterpret_tensor(arg374_1, (128, 512), (1, 128), 0), out=buf260)
            del arg374_1
            assert_size_stride_grouped((arg375_1, arg376_1, arg377_1), ((512, ), (512, ), (512, )), ((1, ), (1, ), (1, )), 'input')
            buf261 = reinterpret_tensor(buf260, (2, 64, 512), (32768, 512, 1), 0); del buf260  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_85, add_115, mul_64, layer_outputs_87], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf261, arg375_1, buf229, arg376_1, arg377_1, 65536, stream=raw_stream0)
            del arg375_1
            del arg376_1
            del arg377_1
            assert_size_stride(arg382_1, (128, 512), (512, 1), 'input')
            buf262 = reinterpret_tensor(buf259, (128, 128), (128, 1), 0); del buf259  # reuse
            # Topologically Sorted Source Nodes: [layer_input_34], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf261, (128, 512), (512, 1), 0), reinterpret_tensor(arg382_1, (512, 128), (1, 512), 0), out=buf262)
            del arg382_1
            assert_size_stride_grouped((arg383_1, arg384_1, arg385_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf263 = reinterpret_tensor(buf262, (2, 64, 128), (8192, 128, 1), 0); del buf262  # reuse
            # Topologically Sorted Source Nodes: [layer_input_34, mul_66, layer_input_35], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_3.run(buf263, arg383_1, arg384_1, arg385_1, 16384, stream=raw_stream0)
            del arg383_1
            del arg384_1
            del arg385_1
            assert_size_stride_grouped((arg387_1, arg386_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf264 = reinterpret_tensor(buf255, (128, 128), (128, 1), 0); del buf255  # reuse
            # Topologically Sorted Source Nodes: [layer_input_34, mul_66, layer_input_35, linear_123], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.t]
            extern_kernels.addmm(arg387_1, reinterpret_tensor(buf263, (128, 128), (128, 1), 0), reinterpret_tensor(arg386_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf264)
            del arg386_1
            del arg387_1
            assert_size_stride_grouped((arg389_1, arg388_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf265 = buf233; del buf233  # reuse
            # Topologically Sorted Source Nodes: [linear_124], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg389_1, reinterpret_tensor(buf263, (128, 128), (128, 1), 0), reinterpret_tensor(arg388_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf265)
            del arg388_1
            del arg389_1
            assert_size_stride_grouped((arg391_1, arg390_1), ((128, ), (128, 512)), ((1, ), (512, 1)), 'input')
            buf266 = reinterpret_tensor(buf263, (128, 128), (128, 1), 0); del buf263  # reuse
            # Topologically Sorted Source Nodes: [linear_125], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg391_1, reinterpret_tensor(buf261, (128, 512), (512, 1), 0), reinterpret_tensor(arg390_1, (512, 128), (1, 512), 0), alpha=1, beta=1, out=buf266)
            del arg390_1
            del arg391_1
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_7, result_2, attention_mask_1, linear_123, view_24, query_layer_8, linear_124, view_25, key_layer_8, linear_125, view_26, value_layer_8, attn_output_32], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten._unsafe_view, aten.view, aten.transpose, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
            buf268 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf264, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf265, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf266, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf267, (2, 4, 64, 64), (4096, 0, 64, 1), 0), False, scale=0.1767766952966369)
            del buf264
            del buf267
            buf269 = buf268[0]
            assert_tensor_metadata(buf269, (2, 4, 64, 32), (8192, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf269, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf268
            assert_size_stride(arg392_1, (128, 128), (128, 1), 'input')
            buf273 = buf266; del buf266  # reuse
            # Topologically Sorted Source Nodes: [transpose_35, reshape_17, layer_outputs_88], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf269, (128, 128), (128, 1), 0), reinterpret_tensor(arg392_1, (128, 128), (1, 128), 0), out=buf273)
            del arg392_1
            assert_size_stride(arg378_1, (128, 512), (512, 1), 'input')
            buf274 = reinterpret_tensor(buf269, (128, 128), (128, 1), 0); del buf269  # reuse
            # Topologically Sorted Source Nodes: [layer_input_32], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf261, (128, 512), (512, 1), 0), reinterpret_tensor(arg378_1, (512, 128), (1, 512), 0), out=buf274)
            del arg378_1
            assert_size_stride_grouped((arg393_1, arg379_1, arg380_1, arg381_1, arg394_1, arg395_1), ((128, ), (128, ), (128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf275 = reinterpret_tensor(buf273, (2, 64, 128), (8192, 128, 1), 0); del buf273  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_88, layer_input_32, mul_65, layer_input_33, add_119, mul_67, layer_outputs_89], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_4.run(buf275, arg393_1, arg379_1, buf274, arg380_1, arg381_1, arg394_1, arg395_1, 16384, stream=raw_stream0)
            del arg379_1
            del arg380_1
            del arg381_1
            del arg393_1
            del arg394_1
            del arg395_1
            assert_size_stride(arg396_1, (512, 128), (128, 1), 'input')
            buf276 = reinterpret_tensor(buf229, (128, 512), (512, 1), 0); del buf229  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_64], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf275, (128, 128), (128, 1), 0), reinterpret_tensor(arg396_1, (128, 512), (1, 128), 0), out=buf276)
            del arg396_1
            assert_size_stride(arg397_1, (512, ), (1, ), 'input')
            buf277 = reinterpret_tensor(buf276, (2, 64, 512), (32768, 512, 1), 0); del buf276  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_64, hidden_states_65], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf277, arg397_1, 65536, stream=raw_stream0)
            del arg397_1
            assert_size_stride(arg398_1, (128, 512), (512, 1), 'input')
            buf278 = buf274; del buf274  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_64, hidden_states_65, layer_outputs_90], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf277, (128, 512), (512, 1), 0), reinterpret_tensor(arg398_1, (512, 128), (1, 512), 0), out=buf278)
            del arg398_1
            assert_size_stride_grouped((arg399_1, arg400_1, arg401_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf279 = reinterpret_tensor(buf278, (2, 64, 128), (8192, 128, 1), 0); del buf278  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_90, add_121, mul_68, layer_outputs_91], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf279, arg399_1, buf275, arg400_1, arg401_1, 16384, stream=raw_stream0)
            del arg399_1
            del arg400_1
            del arg401_1
            assert_size_stride(arg402_1, (512, 128), (128, 1), 'input')
            buf280 = reinterpret_tensor(buf277, (128, 512), (512, 1), 0); del buf277  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_66], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf279, (128, 128), (128, 1), 0), reinterpret_tensor(arg402_1, (128, 512), (1, 128), 0), out=buf280)
            del arg402_1
            assert_size_stride(arg403_1, (512, ), (1, ), 'input')
            buf281 = reinterpret_tensor(buf280, (2, 64, 512), (32768, 512, 1), 0); del buf280  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_66, hidden_states_67], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf281, arg403_1, 65536, stream=raw_stream0)
            del arg403_1
            assert_size_stride(arg404_1, (128, 512), (512, 1), 'input')
            buf282 = reinterpret_tensor(buf275, (128, 128), (128, 1), 0); del buf275  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_66, hidden_states_67, layer_outputs_92], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf281, (128, 512), (512, 1), 0), reinterpret_tensor(arg404_1, (512, 128), (1, 512), 0), out=buf282)
            del arg404_1
            assert_size_stride_grouped((arg405_1, arg406_1, arg407_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf283 = reinterpret_tensor(buf282, (2, 64, 128), (8192, 128, 1), 0); del buf282  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_92, add_123, mul_69, layer_outputs_93], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf283, arg405_1, buf279, arg406_1, arg407_1, 16384, stream=raw_stream0)
            del arg405_1
            del arg406_1
            del arg407_1
            assert_size_stride(arg408_1, (512, 128), (128, 1), 'input')
            buf284 = reinterpret_tensor(buf281, (128, 512), (512, 1), 0); del buf281  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_68], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf283, (128, 128), (128, 1), 0), reinterpret_tensor(arg408_1, (128, 512), (1, 128), 0), out=buf284)
            del arg408_1
            assert_size_stride(arg409_1, (512, ), (1, ), 'input')
            buf285 = reinterpret_tensor(buf284, (2, 64, 512), (32768, 512, 1), 0); del buf284  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_68, hidden_states_69], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf285, arg409_1, 65536, stream=raw_stream0)
            del arg409_1
            assert_size_stride(arg410_1, (128, 512), (512, 1), 'input')
            buf286 = reinterpret_tensor(buf279, (128, 128), (128, 1), 0); del buf279  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_68, hidden_states_69, layer_outputs_94], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf285, (128, 512), (512, 1), 0), reinterpret_tensor(arg410_1, (512, 128), (1, 512), 0), out=buf286)
            del arg410_1
            assert_size_stride_grouped((arg411_1, arg412_1, arg413_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf287 = reinterpret_tensor(buf286, (2, 64, 128), (8192, 128, 1), 0); del buf286  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_94, add_125, mul_70, layer_outputs_95], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf287, arg411_1, buf283, arg412_1, arg413_1, 16384, stream=raw_stream0)
            del arg411_1
            del arg412_1
            del arg413_1
            assert_size_stride(arg414_1, (512, 128), (128, 1), 'input')
            buf288 = reinterpret_tensor(buf285, (128, 512), (512, 1), 0); del buf285  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_70], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf287, (128, 128), (128, 1), 0), reinterpret_tensor(arg414_1, (128, 512), (1, 128), 0), out=buf288)
            del arg414_1
            assert_size_stride(arg415_1, (512, ), (1, ), 'input')
            buf289 = reinterpret_tensor(buf288, (2, 64, 512), (32768, 512, 1), 0); del buf288  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_70, hidden_states_71], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf289, arg415_1, 65536, stream=raw_stream0)
            del arg415_1
            assert_size_stride(arg416_1, (128, 512), (512, 1), 'input')
            buf290 = reinterpret_tensor(buf283, (128, 128), (128, 1), 0); del buf283  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_70, hidden_states_71, layer_output_16], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf289, (128, 512), (512, 1), 0), reinterpret_tensor(arg416_1, (512, 128), (1, 512), 0), out=buf290)
            del arg416_1
            assert_size_stride_grouped((arg417_1, arg418_1, arg419_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf291 = reinterpret_tensor(buf290, (2, 64, 128), (8192, 128, 1), 0); del buf290  # reuse
            # Topologically Sorted Source Nodes: [layer_output_16, add_127, mul_71, layer_output_17], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf291, arg417_1, buf287, arg418_1, arg419_1, 16384, stream=raw_stream0)
            del arg417_1
            del arg418_1
            del arg419_1
            assert_size_stride(arg420_1, (512, 128), (128, 1), 'input')
            buf292 = reinterpret_tensor(buf289, (128, 512), (512, 1), 0); del buf289  # reuse
            # Topologically Sorted Source Nodes: [layer_output_16, add_127, mul_71, layer_output_17, layer_outputs_96], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf291, (128, 128), (128, 1), 0), reinterpret_tensor(arg420_1, (128, 512), (1, 128), 0), out=buf292)
            del arg420_1
            assert_size_stride_grouped((arg421_1, arg422_1, arg423_1), ((512, ), (512, ), (512, )), ((1, ), (1, ), (1, )), 'input')
            buf293 = reinterpret_tensor(buf292, (2, 64, 512), (32768, 512, 1), 0); del buf292  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_96, add_129, mul_72, layer_outputs_98], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf293, arg421_1, buf261, arg422_1, arg423_1, 65536, stream=raw_stream0)
            del arg421_1
            del arg422_1
            del arg423_1
            assert_size_stride(arg428_1, (128, 512), (512, 1), 'input')
            buf294 = reinterpret_tensor(buf291, (128, 128), (128, 1), 0); del buf291  # reuse
            # Topologically Sorted Source Nodes: [layer_input_38], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf293, (128, 512), (512, 1), 0), reinterpret_tensor(arg428_1, (512, 128), (1, 512), 0), out=buf294)
            del arg428_1
            assert_size_stride_grouped((arg429_1, arg430_1, arg431_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf295 = reinterpret_tensor(buf294, (2, 64, 128), (8192, 128, 1), 0); del buf294  # reuse
            # Topologically Sorted Source Nodes: [layer_input_38, mul_74, layer_input_39], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_3.run(buf295, arg429_1, arg430_1, arg431_1, 16384, stream=raw_stream0)
            del arg429_1
            del arg430_1
            del arg431_1
            assert_size_stride_grouped((arg433_1, arg432_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf296 = reinterpret_tensor(buf287, (128, 128), (128, 1), 0); del buf287  # reuse
            # Topologically Sorted Source Nodes: [layer_input_38, mul_74, layer_input_39, linear_138], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.t]
            extern_kernels.addmm(arg433_1, reinterpret_tensor(buf295, (128, 128), (128, 1), 0), reinterpret_tensor(arg432_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf296)
            del arg432_1
            del arg433_1
            assert_size_stride_grouped((arg435_1, arg434_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf297 = buf265; del buf265  # reuse
            # Topologically Sorted Source Nodes: [linear_139], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg435_1, reinterpret_tensor(buf295, (128, 128), (128, 1), 0), reinterpret_tensor(arg434_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf297)
            del arg434_1
            del arg435_1
            assert_size_stride_grouped((arg437_1, arg436_1), ((128, ), (128, 512)), ((1, ), (512, 1)), 'input')
            buf298 = reinterpret_tensor(buf295, (128, 128), (128, 1), 0); del buf295  # reuse
            # Topologically Sorted Source Nodes: [linear_140], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg437_1, reinterpret_tensor(buf293, (128, 512), (512, 1), 0), reinterpret_tensor(arg436_1, (512, 128), (1, 512), 0), alpha=1, beta=1, out=buf298)
            del arg436_1
            del arg437_1
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_7, result_2, attention_mask_1, linear_138, view_27, query_layer_9, linear_139, view_28, key_layer_9, linear_140, view_29, value_layer_9, attn_output_36], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten._unsafe_view, aten.view, aten.transpose, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
            buf300 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf296, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf297, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf298, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf299, (2, 4, 64, 64), (4096, 0, 64, 1), 0), False, scale=0.1767766952966369)
            del buf296
            del buf299
            buf301 = buf300[0]
            assert_tensor_metadata(buf301, (2, 4, 64, 32), (8192, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf301, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf300
            assert_size_stride(arg438_1, (128, 128), (128, 1), 'input')
            buf305 = buf298; del buf298  # reuse
            # Topologically Sorted Source Nodes: [transpose_39, reshape_19, layer_outputs_99], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf301, (128, 128), (128, 1), 0), reinterpret_tensor(arg438_1, (128, 128), (1, 128), 0), out=buf305)
            del arg438_1
            assert_size_stride(arg424_1, (128, 512), (512, 1), 'input')
            buf306 = reinterpret_tensor(buf301, (128, 128), (128, 1), 0); del buf301  # reuse
            # Topologically Sorted Source Nodes: [layer_input_36], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf293, (128, 512), (512, 1), 0), reinterpret_tensor(arg424_1, (512, 128), (1, 512), 0), out=buf306)
            del arg424_1
            assert_size_stride_grouped((arg439_1, arg425_1, arg426_1, arg427_1, arg440_1, arg441_1), ((128, ), (128, ), (128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf307 = reinterpret_tensor(buf305, (2, 64, 128), (8192, 128, 1), 0); del buf305  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_99, layer_input_36, mul_73, layer_input_37, add_133, mul_75, layer_outputs_100], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_4.run(buf307, arg439_1, arg425_1, buf306, arg426_1, arg427_1, arg440_1, arg441_1, 16384, stream=raw_stream0)
            del arg425_1
            del arg426_1
            del arg427_1
            del arg439_1
            del arg440_1
            del arg441_1
            assert_size_stride(arg442_1, (512, 128), (128, 1), 'input')
            buf308 = reinterpret_tensor(buf261, (128, 512), (512, 1), 0); del buf261  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_72], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf307, (128, 128), (128, 1), 0), reinterpret_tensor(arg442_1, (128, 512), (1, 128), 0), out=buf308)
            del arg442_1
            assert_size_stride(arg443_1, (512, ), (1, ), 'input')
            buf309 = reinterpret_tensor(buf308, (2, 64, 512), (32768, 512, 1), 0); del buf308  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_72, hidden_states_73], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf309, arg443_1, 65536, stream=raw_stream0)
            del arg443_1
            assert_size_stride(arg444_1, (128, 512), (512, 1), 'input')
            buf310 = buf306; del buf306  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_72, hidden_states_73, layer_outputs_101], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf309, (128, 512), (512, 1), 0), reinterpret_tensor(arg444_1, (512, 128), (1, 512), 0), out=buf310)
            del arg444_1
            assert_size_stride_grouped((arg445_1, arg446_1, arg447_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf311 = reinterpret_tensor(buf310, (2, 64, 128), (8192, 128, 1), 0); del buf310  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_101, add_135, mul_76, layer_outputs_102], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf311, arg445_1, buf307, arg446_1, arg447_1, 16384, stream=raw_stream0)
            del arg445_1
            del arg446_1
            del arg447_1
            assert_size_stride(arg448_1, (512, 128), (128, 1), 'input')
            buf312 = reinterpret_tensor(buf309, (128, 512), (512, 1), 0); del buf309  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_74], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf311, (128, 128), (128, 1), 0), reinterpret_tensor(arg448_1, (128, 512), (1, 128), 0), out=buf312)
            del arg448_1
            assert_size_stride(arg449_1, (512, ), (1, ), 'input')
            buf313 = reinterpret_tensor(buf312, (2, 64, 512), (32768, 512, 1), 0); del buf312  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_74, hidden_states_75], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf313, arg449_1, 65536, stream=raw_stream0)
            del arg449_1
            assert_size_stride(arg450_1, (128, 512), (512, 1), 'input')
            buf314 = reinterpret_tensor(buf307, (128, 128), (128, 1), 0); del buf307  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_74, hidden_states_75, layer_outputs_103], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf313, (128, 512), (512, 1), 0), reinterpret_tensor(arg450_1, (512, 128), (1, 512), 0), out=buf314)
            del arg450_1
            assert_size_stride_grouped((arg451_1, arg452_1, arg453_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf315 = reinterpret_tensor(buf314, (2, 64, 128), (8192, 128, 1), 0); del buf314  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_103, add_137, mul_77, layer_outputs_104], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf315, arg451_1, buf311, arg452_1, arg453_1, 16384, stream=raw_stream0)
            del arg451_1
            del arg452_1
            del arg453_1
            assert_size_stride(arg454_1, (512, 128), (128, 1), 'input')
            buf316 = reinterpret_tensor(buf313, (128, 512), (512, 1), 0); del buf313  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_76], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf315, (128, 128), (128, 1), 0), reinterpret_tensor(arg454_1, (128, 512), (1, 128), 0), out=buf316)
            del arg454_1
            assert_size_stride(arg455_1, (512, ), (1, ), 'input')
            buf317 = reinterpret_tensor(buf316, (2, 64, 512), (32768, 512, 1), 0); del buf316  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_76, hidden_states_77], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf317, arg455_1, 65536, stream=raw_stream0)
            del arg455_1
            assert_size_stride(arg456_1, (128, 512), (512, 1), 'input')
            buf318 = reinterpret_tensor(buf311, (128, 128), (128, 1), 0); del buf311  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_76, hidden_states_77, layer_outputs_105], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf317, (128, 512), (512, 1), 0), reinterpret_tensor(arg456_1, (512, 128), (1, 512), 0), out=buf318)
            del arg456_1
            assert_size_stride_grouped((arg457_1, arg458_1, arg459_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf319 = reinterpret_tensor(buf318, (2, 64, 128), (8192, 128, 1), 0); del buf318  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_105, add_139, mul_78, layer_outputs_106], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf319, arg457_1, buf315, arg458_1, arg459_1, 16384, stream=raw_stream0)
            del arg457_1
            del arg458_1
            del arg459_1
            assert_size_stride(arg460_1, (512, 128), (128, 1), 'input')
            buf320 = reinterpret_tensor(buf317, (128, 512), (512, 1), 0); del buf317  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_78], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf319, (128, 128), (128, 1), 0), reinterpret_tensor(arg460_1, (128, 512), (1, 128), 0), out=buf320)
            del arg460_1
            assert_size_stride(arg461_1, (512, ), (1, ), 'input')
            buf321 = reinterpret_tensor(buf320, (2, 64, 512), (32768, 512, 1), 0); del buf320  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_78, hidden_states_79], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf321, arg461_1, 65536, stream=raw_stream0)
            del arg461_1
            assert_size_stride(arg462_1, (128, 512), (512, 1), 'input')
            buf322 = reinterpret_tensor(buf315, (128, 128), (128, 1), 0); del buf315  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_78, hidden_states_79, layer_output_18], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf321, (128, 512), (512, 1), 0), reinterpret_tensor(arg462_1, (512, 128), (1, 512), 0), out=buf322)
            del arg462_1
            assert_size_stride_grouped((arg463_1, arg464_1, arg465_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf323 = reinterpret_tensor(buf322, (2, 64, 128), (8192, 128, 1), 0); del buf322  # reuse
            # Topologically Sorted Source Nodes: [layer_output_18, add_141, mul_79, layer_output_19], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf323, arg463_1, buf319, arg464_1, arg465_1, 16384, stream=raw_stream0)
            del arg463_1
            del arg464_1
            del arg465_1
            assert_size_stride(arg466_1, (512, 128), (128, 1), 'input')
            buf324 = reinterpret_tensor(buf321, (128, 512), (512, 1), 0); del buf321  # reuse
            # Topologically Sorted Source Nodes: [layer_output_18, add_141, mul_79, layer_output_19, layer_outputs_107], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf323, (128, 128), (128, 1), 0), reinterpret_tensor(arg466_1, (128, 512), (1, 128), 0), out=buf324)
            del arg466_1
            assert_size_stride_grouped((arg467_1, arg468_1, arg469_1), ((512, ), (512, ), (512, )), ((1, ), (1, ), (1, )), 'input')
            buf325 = reinterpret_tensor(buf324, (2, 64, 512), (32768, 512, 1), 0); del buf324  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_107, add_143, mul_80, layer_outputs_109], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf325, arg467_1, buf293, arg468_1, arg469_1, 65536, stream=raw_stream0)
            del arg467_1
            del arg468_1
            del arg469_1
            assert_size_stride(arg474_1, (128, 512), (512, 1), 'input')
            buf326 = reinterpret_tensor(buf323, (128, 128), (128, 1), 0); del buf323  # reuse
            # Topologically Sorted Source Nodes: [layer_input_42], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf325, (128, 512), (512, 1), 0), reinterpret_tensor(arg474_1, (512, 128), (1, 512), 0), out=buf326)
            del arg474_1
            assert_size_stride_grouped((arg475_1, arg476_1, arg477_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf327 = reinterpret_tensor(buf326, (2, 64, 128), (8192, 128, 1), 0); del buf326  # reuse
            # Topologically Sorted Source Nodes: [layer_input_42, mul_82, layer_input_43], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_3.run(buf327, arg475_1, arg476_1, arg477_1, 16384, stream=raw_stream0)
            del arg475_1
            del arg476_1
            del arg477_1
            assert_size_stride_grouped((arg479_1, arg478_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf328 = reinterpret_tensor(buf319, (128, 128), (128, 1), 0); del buf319  # reuse
            # Topologically Sorted Source Nodes: [layer_input_42, mul_82, layer_input_43, linear_153], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.t]
            extern_kernels.addmm(arg479_1, reinterpret_tensor(buf327, (128, 128), (128, 1), 0), reinterpret_tensor(arg478_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf328)
            del arg478_1
            del arg479_1
            assert_size_stride_grouped((arg481_1, arg480_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf329 = buf297; del buf297  # reuse
            # Topologically Sorted Source Nodes: [linear_154], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg481_1, reinterpret_tensor(buf327, (128, 128), (128, 1), 0), reinterpret_tensor(arg480_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf329)
            del arg480_1
            del arg481_1
            assert_size_stride_grouped((arg483_1, arg482_1), ((128, ), (128, 512)), ((1, ), (512, 1)), 'input')
            buf330 = reinterpret_tensor(buf327, (128, 128), (128, 1), 0); del buf327  # reuse
            # Topologically Sorted Source Nodes: [linear_155], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg483_1, reinterpret_tensor(buf325, (128, 512), (512, 1), 0), reinterpret_tensor(arg482_1, (512, 128), (1, 512), 0), alpha=1, beta=1, out=buf330)
            del arg482_1
            del arg483_1
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_7, result_2, attention_mask_1, linear_153, view_30, query_layer_10, linear_154, view_31, key_layer_10, linear_155, view_32, value_layer_10, attn_output_40], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten._unsafe_view, aten.view, aten.transpose, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
            buf332 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf328, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf329, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf330, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf331, (2, 4, 64, 64), (4096, 0, 64, 1), 0), False, scale=0.1767766952966369)
            del buf328
            del buf331
            buf333 = buf332[0]
            assert_tensor_metadata(buf333, (2, 4, 64, 32), (8192, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf333, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf332
            assert_size_stride(arg484_1, (128, 128), (128, 1), 'input')
            buf337 = buf330; del buf330  # reuse
            # Topologically Sorted Source Nodes: [transpose_43, reshape_21, layer_outputs_110], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf333, (128, 128), (128, 1), 0), reinterpret_tensor(arg484_1, (128, 128), (1, 128), 0), out=buf337)
            del arg484_1
            assert_size_stride(arg470_1, (128, 512), (512, 1), 'input')
            buf338 = reinterpret_tensor(buf333, (128, 128), (128, 1), 0); del buf333  # reuse
            # Topologically Sorted Source Nodes: [layer_input_40], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf325, (128, 512), (512, 1), 0), reinterpret_tensor(arg470_1, (512, 128), (1, 512), 0), out=buf338)
            del arg470_1
            assert_size_stride_grouped((arg485_1, arg471_1, arg472_1, arg473_1, arg486_1, arg487_1), ((128, ), (128, ), (128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf339 = reinterpret_tensor(buf337, (2, 64, 128), (8192, 128, 1), 0); del buf337  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_110, layer_input_40, mul_81, layer_input_41, add_147, mul_83, layer_outputs_111], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_4.run(buf339, arg485_1, arg471_1, buf338, arg472_1, arg473_1, arg486_1, arg487_1, 16384, stream=raw_stream0)
            del arg471_1
            del arg472_1
            del arg473_1
            del arg485_1
            del arg486_1
            del arg487_1
            assert_size_stride(arg488_1, (512, 128), (128, 1), 'input')
            buf340 = reinterpret_tensor(buf293, (128, 512), (512, 1), 0); del buf293  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_80], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf339, (128, 128), (128, 1), 0), reinterpret_tensor(arg488_1, (128, 512), (1, 128), 0), out=buf340)
            del arg488_1
            assert_size_stride(arg489_1, (512, ), (1, ), 'input')
            buf341 = reinterpret_tensor(buf340, (2, 64, 512), (32768, 512, 1), 0); del buf340  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_80, hidden_states_81], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf341, arg489_1, 65536, stream=raw_stream0)
            del arg489_1
            assert_size_stride(arg490_1, (128, 512), (512, 1), 'input')
            buf342 = buf338; del buf338  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_80, hidden_states_81, layer_outputs_112], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf341, (128, 512), (512, 1), 0), reinterpret_tensor(arg490_1, (512, 128), (1, 512), 0), out=buf342)
            del arg490_1
            assert_size_stride_grouped((arg491_1, arg492_1, arg493_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf343 = reinterpret_tensor(buf342, (2, 64, 128), (8192, 128, 1), 0); del buf342  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_112, add_149, mul_84, layer_outputs_113], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf343, arg491_1, buf339, arg492_1, arg493_1, 16384, stream=raw_stream0)
            del arg491_1
            del arg492_1
            del arg493_1
            assert_size_stride(arg494_1, (512, 128), (128, 1), 'input')
            buf344 = reinterpret_tensor(buf341, (128, 512), (512, 1), 0); del buf341  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_82], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf343, (128, 128), (128, 1), 0), reinterpret_tensor(arg494_1, (128, 512), (1, 128), 0), out=buf344)
            del arg494_1
            assert_size_stride(arg495_1, (512, ), (1, ), 'input')
            buf345 = reinterpret_tensor(buf344, (2, 64, 512), (32768, 512, 1), 0); del buf344  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_82, hidden_states_83], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf345, arg495_1, 65536, stream=raw_stream0)
            del arg495_1
            assert_size_stride(arg496_1, (128, 512), (512, 1), 'input')
            buf346 = reinterpret_tensor(buf339, (128, 128), (128, 1), 0); del buf339  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_82, hidden_states_83, layer_outputs_114], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf345, (128, 512), (512, 1), 0), reinterpret_tensor(arg496_1, (512, 128), (1, 512), 0), out=buf346)
            del arg496_1
            assert_size_stride_grouped((arg497_1, arg498_1, arg499_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf347 = reinterpret_tensor(buf346, (2, 64, 128), (8192, 128, 1), 0); del buf346  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_114, add_151, mul_85, layer_outputs_115], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf347, arg497_1, buf343, arg498_1, arg499_1, 16384, stream=raw_stream0)
            del arg497_1
            del arg498_1
            del arg499_1
            assert_size_stride(arg500_1, (512, 128), (128, 1), 'input')
            buf348 = reinterpret_tensor(buf345, (128, 512), (512, 1), 0); del buf345  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_84], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf347, (128, 128), (128, 1), 0), reinterpret_tensor(arg500_1, (128, 512), (1, 128), 0), out=buf348)
            del arg500_1
            assert_size_stride(arg501_1, (512, ), (1, ), 'input')
            buf349 = reinterpret_tensor(buf348, (2, 64, 512), (32768, 512, 1), 0); del buf348  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_84, hidden_states_85], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf349, arg501_1, 65536, stream=raw_stream0)
            del arg501_1
            assert_size_stride(arg502_1, (128, 512), (512, 1), 'input')
            buf350 = reinterpret_tensor(buf343, (128, 128), (128, 1), 0); del buf343  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_84, hidden_states_85, layer_outputs_116], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf349, (128, 512), (512, 1), 0), reinterpret_tensor(arg502_1, (512, 128), (1, 512), 0), out=buf350)
            del arg502_1
            assert_size_stride_grouped((arg503_1, arg504_1, arg505_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf351 = reinterpret_tensor(buf350, (2, 64, 128), (8192, 128, 1), 0); del buf350  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_116, add_153, mul_86, layer_outputs_117], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf351, arg503_1, buf347, arg504_1, arg505_1, 16384, stream=raw_stream0)
            del arg503_1
            del arg504_1
            del arg505_1
            assert_size_stride(arg506_1, (512, 128), (128, 1), 'input')
            buf352 = reinterpret_tensor(buf349, (128, 512), (512, 1), 0); del buf349  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_86], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf351, (128, 128), (128, 1), 0), reinterpret_tensor(arg506_1, (128, 512), (1, 128), 0), out=buf352)
            del arg506_1
            assert_size_stride(arg507_1, (512, ), (1, ), 'input')
            buf353 = reinterpret_tensor(buf352, (2, 64, 512), (32768, 512, 1), 0); del buf352  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_86, hidden_states_87], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf353, arg507_1, 65536, stream=raw_stream0)
            del arg507_1
            assert_size_stride(arg508_1, (128, 512), (512, 1), 'input')
            buf354 = reinterpret_tensor(buf347, (128, 128), (128, 1), 0); del buf347  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_86, hidden_states_87, layer_output_20], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf353, (128, 512), (512, 1), 0), reinterpret_tensor(arg508_1, (512, 128), (1, 512), 0), out=buf354)
            del arg508_1
            assert_size_stride_grouped((arg509_1, arg510_1, arg511_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf355 = reinterpret_tensor(buf354, (2, 64, 128), (8192, 128, 1), 0); del buf354  # reuse
            # Topologically Sorted Source Nodes: [layer_output_20, add_155, mul_87, layer_output_21], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf355, arg509_1, buf351, arg510_1, arg511_1, 16384, stream=raw_stream0)
            del arg509_1
            del arg510_1
            del arg511_1
            assert_size_stride(arg512_1, (512, 128), (128, 1), 'input')
            buf356 = reinterpret_tensor(buf353, (128, 512), (512, 1), 0); del buf353  # reuse
            # Topologically Sorted Source Nodes: [layer_output_20, add_155, mul_87, layer_output_21, layer_outputs_118], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf355, (128, 128), (128, 1), 0), reinterpret_tensor(arg512_1, (128, 512), (1, 128), 0), out=buf356)
            del arg512_1
            assert_size_stride_grouped((arg513_1, arg514_1, arg515_1), ((512, ), (512, ), (512, )), ((1, ), (1, ), (1, )), 'input')
            buf357 = reinterpret_tensor(buf356, (2, 64, 512), (32768, 512, 1), 0); del buf356  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_118, add_157, mul_88, layer_outputs_120], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf357, arg513_1, buf325, arg514_1, arg515_1, 65536, stream=raw_stream0)
            del arg513_1
            del arg514_1
            del arg515_1
            assert_size_stride(arg520_1, (128, 512), (512, 1), 'input')
            buf358 = reinterpret_tensor(buf355, (128, 128), (128, 1), 0); del buf355  # reuse
            # Topologically Sorted Source Nodes: [layer_input_46], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf357, (128, 512), (512, 1), 0), reinterpret_tensor(arg520_1, (512, 128), (1, 512), 0), out=buf358)
            del arg520_1
            assert_size_stride_grouped((arg521_1, arg522_1, arg523_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf359 = reinterpret_tensor(buf358, (2, 64, 128), (8192, 128, 1), 0); del buf358  # reuse
            # Topologically Sorted Source Nodes: [layer_input_46, mul_90, layer_input_47], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_3.run(buf359, arg521_1, arg522_1, arg523_1, 16384, stream=raw_stream0)
            del arg521_1
            del arg522_1
            del arg523_1
            assert_size_stride_grouped((arg525_1, arg524_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf360 = reinterpret_tensor(buf351, (128, 128), (128, 1), 0); del buf351  # reuse
            # Topologically Sorted Source Nodes: [layer_input_46, mul_90, layer_input_47, linear_168], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.t]
            extern_kernels.addmm(arg525_1, reinterpret_tensor(buf359, (128, 128), (128, 1), 0), reinterpret_tensor(arg524_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf360)
            del arg524_1
            del arg525_1
            assert_size_stride_grouped((arg527_1, arg526_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf361 = buf329; del buf329  # reuse
            # Topologically Sorted Source Nodes: [linear_169], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg527_1, reinterpret_tensor(buf359, (128, 128), (128, 1), 0), reinterpret_tensor(arg526_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf361)
            del arg526_1
            del arg527_1
            assert_size_stride_grouped((arg529_1, arg528_1), ((128, ), (128, 512)), ((1, ), (512, 1)), 'input')
            buf362 = reinterpret_tensor(buf359, (128, 128), (128, 1), 0); del buf359  # reuse
            # Topologically Sorted Source Nodes: [linear_170], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg529_1, reinterpret_tensor(buf357, (128, 512), (512, 1), 0), reinterpret_tensor(arg528_1, (512, 128), (1, 512), 0), alpha=1, beta=1, out=buf362)
            del arg528_1
            del arg529_1
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_7, result_2, attention_mask_1, linear_168, view_33, query_layer_11, linear_169, view_34, key_layer_11, linear_170, view_35, value_layer_11, attn_output_44], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten._unsafe_view, aten.view, aten.transpose, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
            buf364 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf360, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf361, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf362, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf363, (2, 4, 64, 64), (4096, 0, 64, 1), 0), False, scale=0.1767766952966369)
            del buf360
            del buf363
            buf365 = buf364[0]
            assert_tensor_metadata(buf365, (2, 4, 64, 32), (8192, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf365, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf364
            assert_size_stride(arg530_1, (128, 128), (128, 1), 'input')
            buf369 = buf362; del buf362  # reuse
            # Topologically Sorted Source Nodes: [transpose_47, reshape_23, layer_outputs_121], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf365, (128, 128), (128, 1), 0), reinterpret_tensor(arg530_1, (128, 128), (1, 128), 0), out=buf369)
            del arg530_1
            assert_size_stride(arg516_1, (128, 512), (512, 1), 'input')
            buf370 = reinterpret_tensor(buf365, (128, 128), (128, 1), 0); del buf365  # reuse
            # Topologically Sorted Source Nodes: [layer_input_44], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf357, (128, 512), (512, 1), 0), reinterpret_tensor(arg516_1, (512, 128), (1, 512), 0), out=buf370)
            del arg516_1
            assert_size_stride_grouped((arg531_1, arg517_1, arg518_1, arg519_1, arg532_1, arg533_1), ((128, ), (128, ), (128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf371 = reinterpret_tensor(buf369, (2, 64, 128), (8192, 128, 1), 0); del buf369  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_121, layer_input_44, mul_89, layer_input_45, add_161, mul_91, layer_outputs_122], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_4.run(buf371, arg531_1, arg517_1, buf370, arg518_1, arg519_1, arg532_1, arg533_1, 16384, stream=raw_stream0)
            del arg517_1
            del arg518_1
            del arg519_1
            del arg531_1
            del arg532_1
            del arg533_1
            assert_size_stride(arg534_1, (512, 128), (128, 1), 'input')
            buf372 = reinterpret_tensor(buf325, (128, 512), (512, 1), 0); del buf325  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_88], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf371, (128, 128), (128, 1), 0), reinterpret_tensor(arg534_1, (128, 512), (1, 128), 0), out=buf372)
            del arg534_1
            assert_size_stride(arg535_1, (512, ), (1, ), 'input')
            buf373 = reinterpret_tensor(buf372, (2, 64, 512), (32768, 512, 1), 0); del buf372  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_88, hidden_states_89], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf373, arg535_1, 65536, stream=raw_stream0)
            del arg535_1
            assert_size_stride(arg536_1, (128, 512), (512, 1), 'input')
            buf374 = buf370; del buf370  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_88, hidden_states_89, layer_outputs_123], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf373, (128, 512), (512, 1), 0), reinterpret_tensor(arg536_1, (512, 128), (1, 512), 0), out=buf374)
            del arg536_1
            assert_size_stride_grouped((arg537_1, arg538_1, arg539_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf375 = reinterpret_tensor(buf374, (2, 64, 128), (8192, 128, 1), 0); del buf374  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_123, add_163, mul_92, layer_outputs_124], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf375, arg537_1, buf371, arg538_1, arg539_1, 16384, stream=raw_stream0)
            del arg537_1
            del arg538_1
            del arg539_1
            assert_size_stride(arg540_1, (512, 128), (128, 1), 'input')
            buf376 = reinterpret_tensor(buf373, (128, 512), (512, 1), 0); del buf373  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_90], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf375, (128, 128), (128, 1), 0), reinterpret_tensor(arg540_1, (128, 512), (1, 128), 0), out=buf376)
            del arg540_1
            assert_size_stride(arg541_1, (512, ), (1, ), 'input')
            buf377 = reinterpret_tensor(buf376, (2, 64, 512), (32768, 512, 1), 0); del buf376  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_90, hidden_states_91], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf377, arg541_1, 65536, stream=raw_stream0)
            del arg541_1
            assert_size_stride(arg542_1, (128, 512), (512, 1), 'input')
            buf378 = reinterpret_tensor(buf371, (128, 128), (128, 1), 0); del buf371  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_90, hidden_states_91, layer_outputs_125], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf377, (128, 512), (512, 1), 0), reinterpret_tensor(arg542_1, (512, 128), (1, 512), 0), out=buf378)
            del arg542_1
            assert_size_stride_grouped((arg543_1, arg544_1, arg545_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf379 = reinterpret_tensor(buf378, (2, 64, 128), (8192, 128, 1), 0); del buf378  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_125, add_165, mul_93, layer_outputs_126], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf379, arg543_1, buf375, arg544_1, arg545_1, 16384, stream=raw_stream0)
            del arg543_1
            del arg544_1
            del arg545_1
            assert_size_stride(arg546_1, (512, 128), (128, 1), 'input')
            buf380 = reinterpret_tensor(buf377, (128, 512), (512, 1), 0); del buf377  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_92], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf379, (128, 128), (128, 1), 0), reinterpret_tensor(arg546_1, (128, 512), (1, 128), 0), out=buf380)
            del arg546_1
            assert_size_stride(arg547_1, (512, ), (1, ), 'input')
            buf381 = reinterpret_tensor(buf380, (2, 64, 512), (32768, 512, 1), 0); del buf380  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_92, hidden_states_93], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf381, arg547_1, 65536, stream=raw_stream0)
            del arg547_1
            assert_size_stride(arg548_1, (128, 512), (512, 1), 'input')
            buf382 = reinterpret_tensor(buf375, (128, 128), (128, 1), 0); del buf375  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_92, hidden_states_93, layer_outputs_127], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf381, (128, 512), (512, 1), 0), reinterpret_tensor(arg548_1, (512, 128), (1, 512), 0), out=buf382)
            del arg548_1
            assert_size_stride_grouped((arg549_1, arg550_1, arg551_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf383 = reinterpret_tensor(buf382, (2, 64, 128), (8192, 128, 1), 0); del buf382  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_127, add_167, mul_94, layer_outputs_128], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf383, arg549_1, buf379, arg550_1, arg551_1, 16384, stream=raw_stream0)
            del arg549_1
            del arg550_1
            del arg551_1
            assert_size_stride(arg552_1, (512, 128), (128, 1), 'input')
            buf384 = reinterpret_tensor(buf381, (128, 512), (512, 1), 0); del buf381  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_94], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf383, (128, 128), (128, 1), 0), reinterpret_tensor(arg552_1, (128, 512), (1, 128), 0), out=buf384)
            del arg552_1
            assert_size_stride(arg553_1, (512, ), (1, ), 'input')
            buf385 = reinterpret_tensor(buf384, (2, 64, 512), (32768, 512, 1), 0); del buf384  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_94, hidden_states_95], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf385, arg553_1, 65536, stream=raw_stream0)
            del arg553_1
            assert_size_stride(arg554_1, (128, 512), (512, 1), 'input')
            buf386 = reinterpret_tensor(buf379, (128, 128), (128, 1), 0); del buf379  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_94, hidden_states_95, layer_output_22], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf385, (128, 512), (512, 1), 0), reinterpret_tensor(arg554_1, (512, 128), (1, 512), 0), out=buf386)
            del arg554_1
            assert_size_stride_grouped((arg555_1, arg556_1, arg557_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf387 = reinterpret_tensor(buf386, (2, 64, 128), (8192, 128, 1), 0); del buf386  # reuse
            # Topologically Sorted Source Nodes: [layer_output_22, add_169, mul_95, layer_output_23], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf387, arg555_1, buf383, arg556_1, arg557_1, 16384, stream=raw_stream0)
            del arg555_1
            del arg556_1
            del arg557_1
            assert_size_stride(arg558_1, (512, 128), (128, 1), 'input')
            buf388 = reinterpret_tensor(buf385, (128, 512), (512, 1), 0); del buf385  # reuse
            # Topologically Sorted Source Nodes: [layer_output_22, add_169, mul_95, layer_output_23, layer_outputs_129], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf387, (128, 128), (128, 1), 0), reinterpret_tensor(arg558_1, (128, 512), (1, 128), 0), out=buf388)
            del arg558_1
            assert_size_stride_grouped((arg559_1, arg560_1, arg561_1), ((512, ), (512, ), (512, )), ((1, ), (1, ), (1, )), 'input')
            buf389 = reinterpret_tensor(buf388, (2, 64, 512), (32768, 512, 1), 0); del buf388  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_129, add_171, mul_96, layer_outputs_131], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf389, arg559_1, buf357, arg560_1, arg561_1, 65536, stream=raw_stream0)
            del arg559_1
            del arg560_1
            del arg561_1
            assert_size_stride(arg566_1, (128, 512), (512, 1), 'input')
            buf390 = reinterpret_tensor(buf387, (128, 128), (128, 1), 0); del buf387  # reuse
            # Topologically Sorted Source Nodes: [layer_input_50], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf389, (128, 512), (512, 1), 0), reinterpret_tensor(arg566_1, (512, 128), (1, 512), 0), out=buf390)
            del arg566_1
            assert_size_stride_grouped((arg567_1, arg568_1, arg569_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf391 = reinterpret_tensor(buf390, (2, 64, 128), (8192, 128, 1), 0); del buf390  # reuse
            # Topologically Sorted Source Nodes: [layer_input_50, mul_98, layer_input_51], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_3.run(buf391, arg567_1, arg568_1, arg569_1, 16384, stream=raw_stream0)
            del arg567_1
            del arg568_1
            del arg569_1
            assert_size_stride_grouped((arg571_1, arg570_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf392 = reinterpret_tensor(buf383, (128, 128), (128, 1), 0); del buf383  # reuse
            # Topologically Sorted Source Nodes: [layer_input_50, mul_98, layer_input_51, linear_183], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.t]
            extern_kernels.addmm(arg571_1, reinterpret_tensor(buf391, (128, 128), (128, 1), 0), reinterpret_tensor(arg570_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf392)
            del arg570_1
            del arg571_1
            assert_size_stride_grouped((arg573_1, arg572_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf393 = buf361; del buf361  # reuse
            # Topologically Sorted Source Nodes: [linear_184], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg573_1, reinterpret_tensor(buf391, (128, 128), (128, 1), 0), reinterpret_tensor(arg572_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf393)
            del arg572_1
            del arg573_1
            assert_size_stride_grouped((arg575_1, arg574_1), ((128, ), (128, 512)), ((1, ), (512, 1)), 'input')
            buf394 = reinterpret_tensor(buf391, (128, 128), (128, 1), 0); del buf391  # reuse
            # Topologically Sorted Source Nodes: [linear_185], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg575_1, reinterpret_tensor(buf389, (128, 512), (512, 1), 0), reinterpret_tensor(arg574_1, (512, 128), (1, 512), 0), alpha=1, beta=1, out=buf394)
            del arg574_1
            del arg575_1
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_7, result_2, attention_mask_1, linear_183, view_36, query_layer_12, linear_184, view_37, key_layer_12, linear_185, view_38, value_layer_12, attn_output_48], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten._unsafe_view, aten.view, aten.transpose, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
            buf396 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf392, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf393, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf394, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf395, (2, 4, 64, 64), (4096, 0, 64, 1), 0), False, scale=0.1767766952966369)
            del buf392
            del buf395
            buf397 = buf396[0]
            assert_tensor_metadata(buf397, (2, 4, 64, 32), (8192, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf397, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf396
            assert_size_stride(arg576_1, (128, 128), (128, 1), 'input')
            buf401 = buf394; del buf394  # reuse
            # Topologically Sorted Source Nodes: [transpose_51, reshape_25, layer_outputs_132], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf397, (128, 128), (128, 1), 0), reinterpret_tensor(arg576_1, (128, 128), (1, 128), 0), out=buf401)
            del arg576_1
            assert_size_stride(arg562_1, (128, 512), (512, 1), 'input')
            buf402 = reinterpret_tensor(buf397, (128, 128), (128, 1), 0); del buf397  # reuse
            # Topologically Sorted Source Nodes: [layer_input_48], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf389, (128, 512), (512, 1), 0), reinterpret_tensor(arg562_1, (512, 128), (1, 512), 0), out=buf402)
            del arg562_1
            assert_size_stride_grouped((arg577_1, arg563_1, arg564_1, arg565_1, arg578_1, arg579_1), ((128, ), (128, ), (128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf403 = reinterpret_tensor(buf401, (2, 64, 128), (8192, 128, 1), 0); del buf401  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_132, layer_input_48, mul_97, layer_input_49, add_175, mul_99, layer_outputs_133], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_4.run(buf403, arg577_1, arg563_1, buf402, arg564_1, arg565_1, arg578_1, arg579_1, 16384, stream=raw_stream0)
            del arg563_1
            del arg564_1
            del arg565_1
            del arg577_1
            del arg578_1
            del arg579_1
            assert_size_stride(arg580_1, (512, 128), (128, 1), 'input')
            buf404 = reinterpret_tensor(buf357, (128, 512), (512, 1), 0); del buf357  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_96], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf403, (128, 128), (128, 1), 0), reinterpret_tensor(arg580_1, (128, 512), (1, 128), 0), out=buf404)
            del arg580_1
            assert_size_stride(arg581_1, (512, ), (1, ), 'input')
            buf405 = reinterpret_tensor(buf404, (2, 64, 512), (32768, 512, 1), 0); del buf404  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_96, hidden_states_97], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf405, arg581_1, 65536, stream=raw_stream0)
            del arg581_1
            assert_size_stride(arg582_1, (128, 512), (512, 1), 'input')
            buf406 = buf402; del buf402  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_96, hidden_states_97, layer_outputs_134], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf405, (128, 512), (512, 1), 0), reinterpret_tensor(arg582_1, (512, 128), (1, 512), 0), out=buf406)
            del arg582_1
            assert_size_stride_grouped((arg583_1, arg584_1, arg585_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf407 = reinterpret_tensor(buf406, (2, 64, 128), (8192, 128, 1), 0); del buf406  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_134, add_177, mul_100, layer_outputs_135], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf407, arg583_1, buf403, arg584_1, arg585_1, 16384, stream=raw_stream0)
            del arg583_1
            del arg584_1
            del arg585_1
            assert_size_stride(arg586_1, (512, 128), (128, 1), 'input')
            buf408 = reinterpret_tensor(buf405, (128, 512), (512, 1), 0); del buf405  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_98], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf407, (128, 128), (128, 1), 0), reinterpret_tensor(arg586_1, (128, 512), (1, 128), 0), out=buf408)
            del arg586_1
            assert_size_stride(arg587_1, (512, ), (1, ), 'input')
            buf409 = reinterpret_tensor(buf408, (2, 64, 512), (32768, 512, 1), 0); del buf408  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_98, hidden_states_99], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf409, arg587_1, 65536, stream=raw_stream0)
            del arg587_1
            assert_size_stride(arg588_1, (128, 512), (512, 1), 'input')
            buf410 = reinterpret_tensor(buf403, (128, 128), (128, 1), 0); del buf403  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_98, hidden_states_99, layer_outputs_136], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf409, (128, 512), (512, 1), 0), reinterpret_tensor(arg588_1, (512, 128), (1, 512), 0), out=buf410)
            del arg588_1
            assert_size_stride_grouped((arg589_1, arg590_1, arg591_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf411 = reinterpret_tensor(buf410, (2, 64, 128), (8192, 128, 1), 0); del buf410  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_136, add_179, mul_101, layer_outputs_137], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf411, arg589_1, buf407, arg590_1, arg591_1, 16384, stream=raw_stream0)
            del arg589_1
            del arg590_1
            del arg591_1
            assert_size_stride(arg592_1, (512, 128), (128, 1), 'input')
            buf412 = reinterpret_tensor(buf409, (128, 512), (512, 1), 0); del buf409  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_100], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf411, (128, 128), (128, 1), 0), reinterpret_tensor(arg592_1, (128, 512), (1, 128), 0), out=buf412)
            del arg592_1
            assert_size_stride(arg593_1, (512, ), (1, ), 'input')
            buf413 = reinterpret_tensor(buf412, (2, 64, 512), (32768, 512, 1), 0); del buf412  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_100, hidden_states_101], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf413, arg593_1, 65536, stream=raw_stream0)
            del arg593_1
            assert_size_stride(arg594_1, (128, 512), (512, 1), 'input')
            buf414 = reinterpret_tensor(buf407, (128, 128), (128, 1), 0); del buf407  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_100, hidden_states_101, layer_outputs_138], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf413, (128, 512), (512, 1), 0), reinterpret_tensor(arg594_1, (512, 128), (1, 512), 0), out=buf414)
            del arg594_1
            assert_size_stride_grouped((arg595_1, arg596_1, arg597_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf415 = reinterpret_tensor(buf414, (2, 64, 128), (8192, 128, 1), 0); del buf414  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_138, add_181, mul_102, layer_outputs_139], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf415, arg595_1, buf411, arg596_1, arg597_1, 16384, stream=raw_stream0)
            del arg595_1
            del arg596_1
            del arg597_1
            assert_size_stride(arg598_1, (512, 128), (128, 1), 'input')
            buf416 = reinterpret_tensor(buf413, (128, 512), (512, 1), 0); del buf413  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_102], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf415, (128, 128), (128, 1), 0), reinterpret_tensor(arg598_1, (128, 512), (1, 128), 0), out=buf416)
            del arg598_1
            assert_size_stride(arg599_1, (512, ), (1, ), 'input')
            buf417 = reinterpret_tensor(buf416, (2, 64, 512), (32768, 512, 1), 0); del buf416  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_102, hidden_states_103], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf417, arg599_1, 65536, stream=raw_stream0)
            del arg599_1
            assert_size_stride(arg600_1, (128, 512), (512, 1), 'input')
            buf418 = reinterpret_tensor(buf411, (128, 128), (128, 1), 0); del buf411  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_102, hidden_states_103, layer_output_24], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf417, (128, 512), (512, 1), 0), reinterpret_tensor(arg600_1, (512, 128), (1, 512), 0), out=buf418)
            del arg600_1
            assert_size_stride_grouped((arg601_1, arg602_1, arg603_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf419 = reinterpret_tensor(buf418, (2, 64, 128), (8192, 128, 1), 0); del buf418  # reuse
            # Topologically Sorted Source Nodes: [layer_output_24, add_183, mul_103, layer_output_25], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf419, arg601_1, buf415, arg602_1, arg603_1, 16384, stream=raw_stream0)
            del arg601_1
            del arg602_1
            del arg603_1
            assert_size_stride(arg604_1, (512, 128), (128, 1), 'input')
            buf420 = reinterpret_tensor(buf417, (128, 512), (512, 1), 0); del buf417  # reuse
            # Topologically Sorted Source Nodes: [layer_output_24, add_183, mul_103, layer_output_25, layer_outputs_140], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf419, (128, 128), (128, 1), 0), reinterpret_tensor(arg604_1, (128, 512), (1, 128), 0), out=buf420)
            del arg604_1
            assert_size_stride_grouped((arg605_1, arg606_1, arg607_1), ((512, ), (512, ), (512, )), ((1, ), (1, ), (1, )), 'input')
            buf421 = reinterpret_tensor(buf420, (2, 64, 512), (32768, 512, 1), 0); del buf420  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_140, add_185, mul_104, layer_outputs_142], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf421, arg605_1, buf389, arg606_1, arg607_1, 65536, stream=raw_stream0)
            del arg605_1
            del arg606_1
            del arg607_1
            assert_size_stride(arg612_1, (128, 512), (512, 1), 'input')
            buf422 = reinterpret_tensor(buf419, (128, 128), (128, 1), 0); del buf419  # reuse
            # Topologically Sorted Source Nodes: [layer_input_54], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf421, (128, 512), (512, 1), 0), reinterpret_tensor(arg612_1, (512, 128), (1, 512), 0), out=buf422)
            del arg612_1
            assert_size_stride_grouped((arg613_1, arg614_1, arg615_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf423 = reinterpret_tensor(buf422, (2, 64, 128), (8192, 128, 1), 0); del buf422  # reuse
            # Topologically Sorted Source Nodes: [layer_input_54, mul_106, layer_input_55], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_3.run(buf423, arg613_1, arg614_1, arg615_1, 16384, stream=raw_stream0)
            del arg613_1
            del arg614_1
            del arg615_1
            assert_size_stride_grouped((arg617_1, arg616_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf424 = reinterpret_tensor(buf415, (128, 128), (128, 1), 0); del buf415  # reuse
            # Topologically Sorted Source Nodes: [layer_input_54, mul_106, layer_input_55, linear_198], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.t]
            extern_kernels.addmm(arg617_1, reinterpret_tensor(buf423, (128, 128), (128, 1), 0), reinterpret_tensor(arg616_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf424)
            del arg616_1
            del arg617_1
            assert_size_stride_grouped((arg619_1, arg618_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf425 = buf393; del buf393  # reuse
            # Topologically Sorted Source Nodes: [linear_199], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg619_1, reinterpret_tensor(buf423, (128, 128), (128, 1), 0), reinterpret_tensor(arg618_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf425)
            del arg618_1
            del arg619_1
            assert_size_stride_grouped((arg621_1, arg620_1), ((128, ), (128, 512)), ((1, ), (512, 1)), 'input')
            buf426 = reinterpret_tensor(buf423, (128, 128), (128, 1), 0); del buf423  # reuse
            # Topologically Sorted Source Nodes: [linear_200], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg621_1, reinterpret_tensor(buf421, (128, 512), (512, 1), 0), reinterpret_tensor(arg620_1, (512, 128), (1, 512), 0), alpha=1, beta=1, out=buf426)
            del arg620_1
            del arg621_1
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_7, result_2, attention_mask_1, linear_198, view_39, query_layer_13, linear_199, view_40, key_layer_13, linear_200, view_41, value_layer_13, attn_output_52], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten._unsafe_view, aten.view, aten.transpose, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
            buf428 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf424, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf425, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf426, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf427, (2, 4, 64, 64), (4096, 0, 64, 1), 0), False, scale=0.1767766952966369)
            del buf424
            del buf427
            buf429 = buf428[0]
            assert_tensor_metadata(buf429, (2, 4, 64, 32), (8192, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf429, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf428
            assert_size_stride(arg622_1, (128, 128), (128, 1), 'input')
            buf433 = buf426; del buf426  # reuse
            # Topologically Sorted Source Nodes: [transpose_55, reshape_27, layer_outputs_143], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf429, (128, 128), (128, 1), 0), reinterpret_tensor(arg622_1, (128, 128), (1, 128), 0), out=buf433)
            del arg622_1
            assert_size_stride(arg608_1, (128, 512), (512, 1), 'input')
            buf434 = reinterpret_tensor(buf429, (128, 128), (128, 1), 0); del buf429  # reuse
            # Topologically Sorted Source Nodes: [layer_input_52], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf421, (128, 512), (512, 1), 0), reinterpret_tensor(arg608_1, (512, 128), (1, 512), 0), out=buf434)
            del arg608_1
            assert_size_stride_grouped((arg623_1, arg609_1, arg610_1, arg611_1, arg624_1, arg625_1), ((128, ), (128, ), (128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf435 = reinterpret_tensor(buf433, (2, 64, 128), (8192, 128, 1), 0); del buf433  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_143, layer_input_52, mul_105, layer_input_53, add_189, mul_107, layer_outputs_144], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_4.run(buf435, arg623_1, arg609_1, buf434, arg610_1, arg611_1, arg624_1, arg625_1, 16384, stream=raw_stream0)
            del arg609_1
            del arg610_1
            del arg611_1
            del arg623_1
            del arg624_1
            del arg625_1
            assert_size_stride(arg626_1, (512, 128), (128, 1), 'input')
            buf436 = reinterpret_tensor(buf389, (128, 512), (512, 1), 0); del buf389  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_104], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf435, (128, 128), (128, 1), 0), reinterpret_tensor(arg626_1, (128, 512), (1, 128), 0), out=buf436)
            del arg626_1
            assert_size_stride(arg627_1, (512, ), (1, ), 'input')
            buf437 = reinterpret_tensor(buf436, (2, 64, 512), (32768, 512, 1), 0); del buf436  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_104, hidden_states_105], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf437, arg627_1, 65536, stream=raw_stream0)
            del arg627_1
            assert_size_stride(arg628_1, (128, 512), (512, 1), 'input')
            buf438 = buf434; del buf434  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_104, hidden_states_105, layer_outputs_145], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf437, (128, 512), (512, 1), 0), reinterpret_tensor(arg628_1, (512, 128), (1, 512), 0), out=buf438)
            del arg628_1
            assert_size_stride_grouped((arg629_1, arg630_1, arg631_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf439 = reinterpret_tensor(buf438, (2, 64, 128), (8192, 128, 1), 0); del buf438  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_145, add_191, mul_108, layer_outputs_146], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf439, arg629_1, buf435, arg630_1, arg631_1, 16384, stream=raw_stream0)
            del arg629_1
            del arg630_1
            del arg631_1
            assert_size_stride(arg632_1, (512, 128), (128, 1), 'input')
            buf440 = reinterpret_tensor(buf437, (128, 512), (512, 1), 0); del buf437  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_106], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf439, (128, 128), (128, 1), 0), reinterpret_tensor(arg632_1, (128, 512), (1, 128), 0), out=buf440)
            del arg632_1
            assert_size_stride(arg633_1, (512, ), (1, ), 'input')
            buf441 = reinterpret_tensor(buf440, (2, 64, 512), (32768, 512, 1), 0); del buf440  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_106, hidden_states_107], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf441, arg633_1, 65536, stream=raw_stream0)
            del arg633_1
            assert_size_stride(arg634_1, (128, 512), (512, 1), 'input')
            buf442 = reinterpret_tensor(buf435, (128, 128), (128, 1), 0); del buf435  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_106, hidden_states_107, layer_outputs_147], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf441, (128, 512), (512, 1), 0), reinterpret_tensor(arg634_1, (512, 128), (1, 512), 0), out=buf442)
            del arg634_1
            assert_size_stride_grouped((arg635_1, arg636_1, arg637_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf443 = reinterpret_tensor(buf442, (2, 64, 128), (8192, 128, 1), 0); del buf442  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_147, add_193, mul_109, layer_outputs_148], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf443, arg635_1, buf439, arg636_1, arg637_1, 16384, stream=raw_stream0)
            del arg635_1
            del arg636_1
            del arg637_1
            assert_size_stride(arg638_1, (512, 128), (128, 1), 'input')
            buf444 = reinterpret_tensor(buf441, (128, 512), (512, 1), 0); del buf441  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_108], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf443, (128, 128), (128, 1), 0), reinterpret_tensor(arg638_1, (128, 512), (1, 128), 0), out=buf444)
            del arg638_1
            assert_size_stride(arg639_1, (512, ), (1, ), 'input')
            buf445 = reinterpret_tensor(buf444, (2, 64, 512), (32768, 512, 1), 0); del buf444  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_108, hidden_states_109], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf445, arg639_1, 65536, stream=raw_stream0)
            del arg639_1
            assert_size_stride(arg640_1, (128, 512), (512, 1), 'input')
            buf446 = reinterpret_tensor(buf439, (128, 128), (128, 1), 0); del buf439  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_108, hidden_states_109, layer_outputs_149], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf445, (128, 512), (512, 1), 0), reinterpret_tensor(arg640_1, (512, 128), (1, 512), 0), out=buf446)
            del arg640_1
            assert_size_stride_grouped((arg641_1, arg642_1, arg643_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf447 = reinterpret_tensor(buf446, (2, 64, 128), (8192, 128, 1), 0); del buf446  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_149, add_195, mul_110, layer_outputs_150], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf447, arg641_1, buf443, arg642_1, arg643_1, 16384, stream=raw_stream0)
            del arg641_1
            del arg642_1
            del arg643_1
            assert_size_stride(arg644_1, (512, 128), (128, 1), 'input')
            buf448 = reinterpret_tensor(buf445, (128, 512), (512, 1), 0); del buf445  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_110], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf447, (128, 128), (128, 1), 0), reinterpret_tensor(arg644_1, (128, 512), (1, 128), 0), out=buf448)
            del arg644_1
            assert_size_stride(arg645_1, (512, ), (1, ), 'input')
            buf449 = reinterpret_tensor(buf448, (2, 64, 512), (32768, 512, 1), 0); del buf448  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_110, hidden_states_111], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf449, arg645_1, 65536, stream=raw_stream0)
            del arg645_1
            assert_size_stride(arg646_1, (128, 512), (512, 1), 'input')
            buf450 = reinterpret_tensor(buf443, (128, 128), (128, 1), 0); del buf443  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_110, hidden_states_111, layer_output_26], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf449, (128, 512), (512, 1), 0), reinterpret_tensor(arg646_1, (512, 128), (1, 512), 0), out=buf450)
            del arg646_1
            assert_size_stride_grouped((arg647_1, arg648_1, arg649_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf451 = reinterpret_tensor(buf450, (2, 64, 128), (8192, 128, 1), 0); del buf450  # reuse
            # Topologically Sorted Source Nodes: [layer_output_26, add_197, mul_111, layer_output_27], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf451, arg647_1, buf447, arg648_1, arg649_1, 16384, stream=raw_stream0)
            del arg647_1
            del arg648_1
            del arg649_1
            assert_size_stride(arg650_1, (512, 128), (128, 1), 'input')
            buf452 = reinterpret_tensor(buf449, (128, 512), (512, 1), 0); del buf449  # reuse
            # Topologically Sorted Source Nodes: [layer_output_26, add_197, mul_111, layer_output_27, layer_outputs_151], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf451, (128, 128), (128, 1), 0), reinterpret_tensor(arg650_1, (128, 512), (1, 128), 0), out=buf452)
            del arg650_1
            assert_size_stride_grouped((arg651_1, arg652_1, arg653_1), ((512, ), (512, ), (512, )), ((1, ), (1, ), (1, )), 'input')
            buf453 = reinterpret_tensor(buf452, (2, 64, 512), (32768, 512, 1), 0); del buf452  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_151, add_199, mul_112, layer_outputs_153], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf453, arg651_1, buf421, arg652_1, arg653_1, 65536, stream=raw_stream0)
            del arg651_1
            del arg652_1
            del arg653_1
            assert_size_stride(arg658_1, (128, 512), (512, 1), 'input')
            buf454 = reinterpret_tensor(buf451, (128, 128), (128, 1), 0); del buf451  # reuse
            # Topologically Sorted Source Nodes: [layer_input_58], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf453, (128, 512), (512, 1), 0), reinterpret_tensor(arg658_1, (512, 128), (1, 512), 0), out=buf454)
            del arg658_1
            assert_size_stride_grouped((arg659_1, arg660_1, arg661_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf455 = reinterpret_tensor(buf454, (2, 64, 128), (8192, 128, 1), 0); del buf454  # reuse
            # Topologically Sorted Source Nodes: [layer_input_58, mul_114, layer_input_59], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_3.run(buf455, arg659_1, arg660_1, arg661_1, 16384, stream=raw_stream0)
            del arg659_1
            del arg660_1
            del arg661_1
            assert_size_stride_grouped((arg663_1, arg662_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf456 = reinterpret_tensor(buf447, (128, 128), (128, 1), 0); del buf447  # reuse
            # Topologically Sorted Source Nodes: [layer_input_58, mul_114, layer_input_59, linear_213], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.t]
            extern_kernels.addmm(arg663_1, reinterpret_tensor(buf455, (128, 128), (128, 1), 0), reinterpret_tensor(arg662_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf456)
            del arg662_1
            del arg663_1
            assert_size_stride_grouped((arg665_1, arg664_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf457 = buf425; del buf425  # reuse
            # Topologically Sorted Source Nodes: [linear_214], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg665_1, reinterpret_tensor(buf455, (128, 128), (128, 1), 0), reinterpret_tensor(arg664_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf457)
            del arg664_1
            del arg665_1
            assert_size_stride_grouped((arg667_1, arg666_1), ((128, ), (128, 512)), ((1, ), (512, 1)), 'input')
            buf458 = reinterpret_tensor(buf455, (128, 128), (128, 1), 0); del buf455  # reuse
            # Topologically Sorted Source Nodes: [linear_215], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg667_1, reinterpret_tensor(buf453, (128, 512), (512, 1), 0), reinterpret_tensor(arg666_1, (512, 128), (1, 512), 0), alpha=1, beta=1, out=buf458)
            del arg666_1
            del arg667_1
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_7, result_2, attention_mask_1, linear_213, view_42, query_layer_14, linear_214, view_43, key_layer_14, linear_215, view_44, value_layer_14, attn_output_56], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten._unsafe_view, aten.view, aten.transpose, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
            buf460 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf456, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf457, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf458, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf459, (2, 4, 64, 64), (4096, 0, 64, 1), 0), False, scale=0.1767766952966369)
            del buf456
            del buf459
            buf461 = buf460[0]
            assert_tensor_metadata(buf461, (2, 4, 64, 32), (8192, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf461, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf460
            assert_size_stride(arg668_1, (128, 128), (128, 1), 'input')
            buf465 = buf458; del buf458  # reuse
            # Topologically Sorted Source Nodes: [transpose_59, reshape_29, layer_outputs_154], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf461, (128, 128), (128, 1), 0), reinterpret_tensor(arg668_1, (128, 128), (1, 128), 0), out=buf465)
            del arg668_1
            assert_size_stride(arg654_1, (128, 512), (512, 1), 'input')
            buf466 = reinterpret_tensor(buf461, (128, 128), (128, 1), 0); del buf461  # reuse
            # Topologically Sorted Source Nodes: [layer_input_56], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf453, (128, 512), (512, 1), 0), reinterpret_tensor(arg654_1, (512, 128), (1, 512), 0), out=buf466)
            del arg654_1
            assert_size_stride_grouped((arg669_1, arg655_1, arg656_1, arg657_1, arg670_1, arg671_1), ((128, ), (128, ), (128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf467 = reinterpret_tensor(buf465, (2, 64, 128), (8192, 128, 1), 0); del buf465  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_154, layer_input_56, mul_113, layer_input_57, add_203, mul_115, layer_outputs_155], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_4.run(buf467, arg669_1, arg655_1, buf466, arg656_1, arg657_1, arg670_1, arg671_1, 16384, stream=raw_stream0)
            del arg655_1
            del arg656_1
            del arg657_1
            del arg669_1
            del arg670_1
            del arg671_1
            assert_size_stride(arg672_1, (512, 128), (128, 1), 'input')
            buf468 = reinterpret_tensor(buf421, (128, 512), (512, 1), 0); del buf421  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_112], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf467, (128, 128), (128, 1), 0), reinterpret_tensor(arg672_1, (128, 512), (1, 128), 0), out=buf468)
            del arg672_1
            assert_size_stride(arg673_1, (512, ), (1, ), 'input')
            buf469 = reinterpret_tensor(buf468, (2, 64, 512), (32768, 512, 1), 0); del buf468  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_112, hidden_states_113], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf469, arg673_1, 65536, stream=raw_stream0)
            del arg673_1
            assert_size_stride(arg674_1, (128, 512), (512, 1), 'input')
            buf470 = buf466; del buf466  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_112, hidden_states_113, layer_outputs_156], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf469, (128, 512), (512, 1), 0), reinterpret_tensor(arg674_1, (512, 128), (1, 512), 0), out=buf470)
            del arg674_1
            assert_size_stride_grouped((arg675_1, arg676_1, arg677_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf471 = reinterpret_tensor(buf470, (2, 64, 128), (8192, 128, 1), 0); del buf470  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_156, add_205, mul_116, layer_outputs_157], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf471, arg675_1, buf467, arg676_1, arg677_1, 16384, stream=raw_stream0)
            del arg675_1
            del arg676_1
            del arg677_1
            assert_size_stride(arg678_1, (512, 128), (128, 1), 'input')
            buf472 = reinterpret_tensor(buf469, (128, 512), (512, 1), 0); del buf469  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_114], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf471, (128, 128), (128, 1), 0), reinterpret_tensor(arg678_1, (128, 512), (1, 128), 0), out=buf472)
            del arg678_1
            assert_size_stride(arg679_1, (512, ), (1, ), 'input')
            buf473 = reinterpret_tensor(buf472, (2, 64, 512), (32768, 512, 1), 0); del buf472  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_114, hidden_states_115], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf473, arg679_1, 65536, stream=raw_stream0)
            del arg679_1
            assert_size_stride(arg680_1, (128, 512), (512, 1), 'input')
            buf474 = reinterpret_tensor(buf467, (128, 128), (128, 1), 0); del buf467  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_114, hidden_states_115, layer_outputs_158], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf473, (128, 512), (512, 1), 0), reinterpret_tensor(arg680_1, (512, 128), (1, 512), 0), out=buf474)
            del arg680_1
            assert_size_stride_grouped((arg681_1, arg682_1, arg683_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf475 = reinterpret_tensor(buf474, (2, 64, 128), (8192, 128, 1), 0); del buf474  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_158, add_207, mul_117, layer_outputs_159], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf475, arg681_1, buf471, arg682_1, arg683_1, 16384, stream=raw_stream0)
            del arg681_1
            del arg682_1
            del arg683_1
            assert_size_stride(arg684_1, (512, 128), (128, 1), 'input')
            buf476 = reinterpret_tensor(buf473, (128, 512), (512, 1), 0); del buf473  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_116], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf475, (128, 128), (128, 1), 0), reinterpret_tensor(arg684_1, (128, 512), (1, 128), 0), out=buf476)
            del arg684_1
            assert_size_stride(arg685_1, (512, ), (1, ), 'input')
            buf477 = reinterpret_tensor(buf476, (2, 64, 512), (32768, 512, 1), 0); del buf476  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_116, hidden_states_117], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf477, arg685_1, 65536, stream=raw_stream0)
            del arg685_1
            assert_size_stride(arg686_1, (128, 512), (512, 1), 'input')
            buf478 = reinterpret_tensor(buf471, (128, 128), (128, 1), 0); del buf471  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_116, hidden_states_117, layer_outputs_160], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf477, (128, 512), (512, 1), 0), reinterpret_tensor(arg686_1, (512, 128), (1, 512), 0), out=buf478)
            del arg686_1
            assert_size_stride_grouped((arg687_1, arg688_1, arg689_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf479 = reinterpret_tensor(buf478, (2, 64, 128), (8192, 128, 1), 0); del buf478  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_160, add_209, mul_118, layer_outputs_161], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf479, arg687_1, buf475, arg688_1, arg689_1, 16384, stream=raw_stream0)
            del arg687_1
            del arg688_1
            del arg689_1
            assert_size_stride(arg690_1, (512, 128), (128, 1), 'input')
            buf480 = reinterpret_tensor(buf477, (128, 512), (512, 1), 0); del buf477  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_118], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf479, (128, 128), (128, 1), 0), reinterpret_tensor(arg690_1, (128, 512), (1, 128), 0), out=buf480)
            del arg690_1
            assert_size_stride(arg691_1, (512, ), (1, ), 'input')
            buf481 = reinterpret_tensor(buf480, (2, 64, 512), (32768, 512, 1), 0); del buf480  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_118, hidden_states_119], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf481, arg691_1, 65536, stream=raw_stream0)
            del arg691_1
            assert_size_stride(arg692_1, (128, 512), (512, 1), 'input')
            buf482 = reinterpret_tensor(buf475, (128, 128), (128, 1), 0); del buf475  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_118, hidden_states_119, layer_output_28], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf481, (128, 512), (512, 1), 0), reinterpret_tensor(arg692_1, (512, 128), (1, 512), 0), out=buf482)
            del arg692_1
            assert_size_stride_grouped((arg693_1, arg694_1, arg695_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf483 = reinterpret_tensor(buf482, (2, 64, 128), (8192, 128, 1), 0); del buf482  # reuse
            # Topologically Sorted Source Nodes: [layer_output_28, add_211, mul_119, layer_output_29], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf483, arg693_1, buf479, arg694_1, arg695_1, 16384, stream=raw_stream0)
            del arg693_1
            del arg694_1
            del arg695_1
            assert_size_stride(arg696_1, (512, 128), (128, 1), 'input')
            buf484 = reinterpret_tensor(buf481, (128, 512), (512, 1), 0); del buf481  # reuse
            # Topologically Sorted Source Nodes: [layer_output_28, add_211, mul_119, layer_output_29, layer_outputs_162], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf483, (128, 128), (128, 1), 0), reinterpret_tensor(arg696_1, (128, 512), (1, 128), 0), out=buf484)
            del arg696_1
            assert_size_stride_grouped((arg697_1, arg698_1, arg699_1), ((512, ), (512, ), (512, )), ((1, ), (1, ), (1, )), 'input')
            buf485 = reinterpret_tensor(buf484, (2, 64, 512), (32768, 512, 1), 0); del buf484  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_162, add_213, mul_120, layer_outputs_164], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf485, arg697_1, buf453, arg698_1, arg699_1, 65536, stream=raw_stream0)
            del arg697_1
            del arg698_1
            del arg699_1
            assert_size_stride(arg704_1, (128, 512), (512, 1), 'input')
            buf486 = reinterpret_tensor(buf483, (128, 128), (128, 1), 0); del buf483  # reuse
            # Topologically Sorted Source Nodes: [layer_input_62], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf485, (128, 512), (512, 1), 0), reinterpret_tensor(arg704_1, (512, 128), (1, 512), 0), out=buf486)
            del arg704_1
            assert_size_stride_grouped((arg705_1, arg706_1, arg707_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf487 = reinterpret_tensor(buf486, (2, 64, 128), (8192, 128, 1), 0); del buf486  # reuse
            # Topologically Sorted Source Nodes: [layer_input_62, mul_122, layer_input_63], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_3.run(buf487, arg705_1, arg706_1, arg707_1, 16384, stream=raw_stream0)
            del arg705_1
            del arg706_1
            del arg707_1
            assert_size_stride_grouped((arg709_1, arg708_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf488 = reinterpret_tensor(buf479, (128, 128), (128, 1), 0); del buf479  # reuse
            # Topologically Sorted Source Nodes: [layer_input_62, mul_122, layer_input_63, linear_228], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.t]
            extern_kernels.addmm(arg709_1, reinterpret_tensor(buf487, (128, 128), (128, 1), 0), reinterpret_tensor(arg708_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf488)
            del arg708_1
            del arg709_1
            assert_size_stride_grouped((arg711_1, arg710_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf489 = buf457; del buf457  # reuse
            # Topologically Sorted Source Nodes: [linear_229], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg711_1, reinterpret_tensor(buf487, (128, 128), (128, 1), 0), reinterpret_tensor(arg710_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf489)
            del arg710_1
            del arg711_1
            assert_size_stride_grouped((arg713_1, arg712_1), ((128, ), (128, 512)), ((1, ), (512, 1)), 'input')
            buf490 = reinterpret_tensor(buf487, (128, 128), (128, 1), 0); del buf487  # reuse
            # Topologically Sorted Source Nodes: [linear_230], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg713_1, reinterpret_tensor(buf485, (128, 512), (512, 1), 0), reinterpret_tensor(arg712_1, (512, 128), (1, 512), 0), alpha=1, beta=1, out=buf490)
            del arg712_1
            del arg713_1
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_7, result_2, attention_mask_1, linear_228, view_45, query_layer_15, linear_229, view_46, key_layer_15, linear_230, view_47, value_layer_15, attn_output_60], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten._unsafe_view, aten.view, aten.transpose, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
            buf492 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf488, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf489, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf490, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf491, (2, 4, 64, 64), (4096, 0, 64, 1), 0), False, scale=0.1767766952966369)
            del buf488
            del buf491
            buf493 = buf492[0]
            assert_tensor_metadata(buf493, (2, 4, 64, 32), (8192, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf493, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf492
            assert_size_stride(arg714_1, (128, 128), (128, 1), 'input')
            buf497 = buf490; del buf490  # reuse
            # Topologically Sorted Source Nodes: [transpose_63, reshape_31, layer_outputs_165], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf493, (128, 128), (128, 1), 0), reinterpret_tensor(arg714_1, (128, 128), (1, 128), 0), out=buf497)
            del arg714_1
            assert_size_stride(arg700_1, (128, 512), (512, 1), 'input')
            buf498 = reinterpret_tensor(buf493, (128, 128), (128, 1), 0); del buf493  # reuse
            # Topologically Sorted Source Nodes: [layer_input_60], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf485, (128, 512), (512, 1), 0), reinterpret_tensor(arg700_1, (512, 128), (1, 512), 0), out=buf498)
            del arg700_1
            assert_size_stride_grouped((arg715_1, arg701_1, arg702_1, arg703_1, arg716_1, arg717_1), ((128, ), (128, ), (128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf499 = reinterpret_tensor(buf497, (2, 64, 128), (8192, 128, 1), 0); del buf497  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_165, layer_input_60, mul_121, layer_input_61, add_217, mul_123, layer_outputs_166], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_4.run(buf499, arg715_1, arg701_1, buf498, arg702_1, arg703_1, arg716_1, arg717_1, 16384, stream=raw_stream0)
            del arg701_1
            del arg702_1
            del arg703_1
            del arg715_1
            del arg716_1
            del arg717_1
            assert_size_stride(arg718_1, (512, 128), (128, 1), 'input')
            buf500 = reinterpret_tensor(buf453, (128, 512), (512, 1), 0); del buf453  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_120], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf499, (128, 128), (128, 1), 0), reinterpret_tensor(arg718_1, (128, 512), (1, 128), 0), out=buf500)
            del arg718_1
            assert_size_stride(arg719_1, (512, ), (1, ), 'input')
            buf501 = reinterpret_tensor(buf500, (2, 64, 512), (32768, 512, 1), 0); del buf500  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_120, hidden_states_121], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf501, arg719_1, 65536, stream=raw_stream0)
            del arg719_1
            assert_size_stride(arg720_1, (128, 512), (512, 1), 'input')
            buf502 = buf498; del buf498  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_120, hidden_states_121, layer_outputs_167], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf501, (128, 512), (512, 1), 0), reinterpret_tensor(arg720_1, (512, 128), (1, 512), 0), out=buf502)
            del arg720_1
            assert_size_stride_grouped((arg721_1, arg722_1, arg723_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf503 = reinterpret_tensor(buf502, (2, 64, 128), (8192, 128, 1), 0); del buf502  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_167, add_219, mul_124, layer_outputs_168], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf503, arg721_1, buf499, arg722_1, arg723_1, 16384, stream=raw_stream0)
            del arg721_1
            del arg722_1
            del arg723_1
            assert_size_stride(arg724_1, (512, 128), (128, 1), 'input')
            buf504 = reinterpret_tensor(buf501, (128, 512), (512, 1), 0); del buf501  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_122], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf503, (128, 128), (128, 1), 0), reinterpret_tensor(arg724_1, (128, 512), (1, 128), 0), out=buf504)
            del arg724_1
            assert_size_stride(arg725_1, (512, ), (1, ), 'input')
            buf505 = reinterpret_tensor(buf504, (2, 64, 512), (32768, 512, 1), 0); del buf504  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_122, hidden_states_123], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf505, arg725_1, 65536, stream=raw_stream0)
            del arg725_1
            assert_size_stride(arg726_1, (128, 512), (512, 1), 'input')
            buf506 = reinterpret_tensor(buf499, (128, 128), (128, 1), 0); del buf499  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_122, hidden_states_123, layer_outputs_169], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf505, (128, 512), (512, 1), 0), reinterpret_tensor(arg726_1, (512, 128), (1, 512), 0), out=buf506)
            del arg726_1
            assert_size_stride_grouped((arg727_1, arg728_1, arg729_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf507 = reinterpret_tensor(buf506, (2, 64, 128), (8192, 128, 1), 0); del buf506  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_169, add_221, mul_125, layer_outputs_170], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf507, arg727_1, buf503, arg728_1, arg729_1, 16384, stream=raw_stream0)
            del arg727_1
            del arg728_1
            del arg729_1
            assert_size_stride(arg730_1, (512, 128), (128, 1), 'input')
            buf508 = reinterpret_tensor(buf505, (128, 512), (512, 1), 0); del buf505  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_124], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf507, (128, 128), (128, 1), 0), reinterpret_tensor(arg730_1, (128, 512), (1, 128), 0), out=buf508)
            del arg730_1
            assert_size_stride(arg731_1, (512, ), (1, ), 'input')
            buf509 = reinterpret_tensor(buf508, (2, 64, 512), (32768, 512, 1), 0); del buf508  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_124, hidden_states_125], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf509, arg731_1, 65536, stream=raw_stream0)
            del arg731_1
            assert_size_stride(arg732_1, (128, 512), (512, 1), 'input')
            buf510 = reinterpret_tensor(buf503, (128, 128), (128, 1), 0); del buf503  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_124, hidden_states_125, layer_outputs_171], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf509, (128, 512), (512, 1), 0), reinterpret_tensor(arg732_1, (512, 128), (1, 512), 0), out=buf510)
            del arg732_1
            assert_size_stride_grouped((arg733_1, arg734_1, arg735_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf511 = reinterpret_tensor(buf510, (2, 64, 128), (8192, 128, 1), 0); del buf510  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_171, add_223, mul_126, layer_outputs_172], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf511, arg733_1, buf507, arg734_1, arg735_1, 16384, stream=raw_stream0)
            del arg733_1
            del arg734_1
            del arg735_1
            assert_size_stride(arg736_1, (512, 128), (128, 1), 'input')
            buf512 = reinterpret_tensor(buf509, (128, 512), (512, 1), 0); del buf509  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_126], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf511, (128, 128), (128, 1), 0), reinterpret_tensor(arg736_1, (128, 512), (1, 128), 0), out=buf512)
            del arg736_1
            assert_size_stride(arg737_1, (512, ), (1, ), 'input')
            buf513 = reinterpret_tensor(buf512, (2, 64, 512), (32768, 512, 1), 0); del buf512  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_126, hidden_states_127], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf513, arg737_1, 65536, stream=raw_stream0)
            del arg737_1
            assert_size_stride(arg738_1, (128, 512), (512, 1), 'input')
            buf514 = reinterpret_tensor(buf507, (128, 128), (128, 1), 0); del buf507  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_126, hidden_states_127, layer_output_30], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf513, (128, 512), (512, 1), 0), reinterpret_tensor(arg738_1, (512, 128), (1, 512), 0), out=buf514)
            del arg738_1
            assert_size_stride_grouped((arg739_1, arg740_1, arg741_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf515 = reinterpret_tensor(buf514, (2, 64, 128), (8192, 128, 1), 0); del buf514  # reuse
            # Topologically Sorted Source Nodes: [layer_output_30, add_225, mul_127, layer_output_31], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf515, arg739_1, buf511, arg740_1, arg741_1, 16384, stream=raw_stream0)
            del arg739_1
            del arg740_1
            del arg741_1
            assert_size_stride(arg742_1, (512, 128), (128, 1), 'input')
            buf516 = reinterpret_tensor(buf513, (128, 512), (512, 1), 0); del buf513  # reuse
            # Topologically Sorted Source Nodes: [layer_output_30, add_225, mul_127, layer_output_31, layer_outputs_173], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf515, (128, 128), (128, 1), 0), reinterpret_tensor(arg742_1, (128, 512), (1, 128), 0), out=buf516)
            del arg742_1
            assert_size_stride_grouped((arg743_1, arg744_1, arg745_1), ((512, ), (512, ), (512, )), ((1, ), (1, ), (1, )), 'input')
            buf517 = reinterpret_tensor(buf516, (2, 64, 512), (32768, 512, 1), 0); del buf516  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_173, add_227, mul_128, layer_outputs_175], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf517, arg743_1, buf485, arg744_1, arg745_1, 65536, stream=raw_stream0)
            del arg743_1
            del arg744_1
            del arg745_1
            assert_size_stride(arg750_1, (128, 512), (512, 1), 'input')
            buf518 = reinterpret_tensor(buf515, (128, 128), (128, 1), 0); del buf515  # reuse
            # Topologically Sorted Source Nodes: [layer_input_66], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf517, (128, 512), (512, 1), 0), reinterpret_tensor(arg750_1, (512, 128), (1, 512), 0), out=buf518)
            del arg750_1
            assert_size_stride_grouped((arg751_1, arg752_1, arg753_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf519 = reinterpret_tensor(buf518, (2, 64, 128), (8192, 128, 1), 0); del buf518  # reuse
            # Topologically Sorted Source Nodes: [layer_input_66, mul_130, layer_input_67], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_3.run(buf519, arg751_1, arg752_1, arg753_1, 16384, stream=raw_stream0)
            del arg751_1
            del arg752_1
            del arg753_1
            assert_size_stride_grouped((arg755_1, arg754_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf520 = reinterpret_tensor(buf511, (128, 128), (128, 1), 0); del buf511  # reuse
            # Topologically Sorted Source Nodes: [layer_input_66, mul_130, layer_input_67, linear_243], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.t]
            extern_kernels.addmm(arg755_1, reinterpret_tensor(buf519, (128, 128), (128, 1), 0), reinterpret_tensor(arg754_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf520)
            del arg754_1
            del arg755_1
            assert_size_stride_grouped((arg757_1, arg756_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf521 = buf489; del buf489  # reuse
            # Topologically Sorted Source Nodes: [linear_244], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg757_1, reinterpret_tensor(buf519, (128, 128), (128, 1), 0), reinterpret_tensor(arg756_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf521)
            del arg756_1
            del arg757_1
            assert_size_stride_grouped((arg759_1, arg758_1), ((128, ), (128, 512)), ((1, ), (512, 1)), 'input')
            buf522 = reinterpret_tensor(buf519, (128, 128), (128, 1), 0); del buf519  # reuse
            # Topologically Sorted Source Nodes: [linear_245], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg759_1, reinterpret_tensor(buf517, (128, 512), (512, 1), 0), reinterpret_tensor(arg758_1, (512, 128), (1, 512), 0), alpha=1, beta=1, out=buf522)
            del arg758_1
            del arg759_1
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_7, result_2, attention_mask_1, linear_243, view_48, query_layer_16, linear_244, view_49, key_layer_16, linear_245, view_50, value_layer_16, attn_output_64], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten._unsafe_view, aten.view, aten.transpose, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
            buf524 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf520, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf521, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf522, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf523, (2, 4, 64, 64), (4096, 0, 64, 1), 0), False, scale=0.1767766952966369)
            del buf520
            del buf523
            buf525 = buf524[0]
            assert_tensor_metadata(buf525, (2, 4, 64, 32), (8192, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf525, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf524
            assert_size_stride(arg760_1, (128, 128), (128, 1), 'input')
            buf529 = buf522; del buf522  # reuse
            # Topologically Sorted Source Nodes: [transpose_67, reshape_33, layer_outputs_176], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf525, (128, 128), (128, 1), 0), reinterpret_tensor(arg760_1, (128, 128), (1, 128), 0), out=buf529)
            del arg760_1
            assert_size_stride(arg746_1, (128, 512), (512, 1), 'input')
            buf530 = reinterpret_tensor(buf525, (128, 128), (128, 1), 0); del buf525  # reuse
            # Topologically Sorted Source Nodes: [layer_input_64], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf517, (128, 512), (512, 1), 0), reinterpret_tensor(arg746_1, (512, 128), (1, 512), 0), out=buf530)
            del arg746_1
            assert_size_stride_grouped((arg761_1, arg747_1, arg748_1, arg749_1, arg762_1, arg763_1), ((128, ), (128, ), (128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf531 = reinterpret_tensor(buf529, (2, 64, 128), (8192, 128, 1), 0); del buf529  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_176, layer_input_64, mul_129, layer_input_65, add_231, mul_131, layer_outputs_177], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_4.run(buf531, arg761_1, arg747_1, buf530, arg748_1, arg749_1, arg762_1, arg763_1, 16384, stream=raw_stream0)
            del arg747_1
            del arg748_1
            del arg749_1
            del arg761_1
            del arg762_1
            del arg763_1
            assert_size_stride(arg764_1, (512, 128), (128, 1), 'input')
            buf532 = reinterpret_tensor(buf485, (128, 512), (512, 1), 0); del buf485  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_128], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf531, (128, 128), (128, 1), 0), reinterpret_tensor(arg764_1, (128, 512), (1, 128), 0), out=buf532)
            del arg764_1
            assert_size_stride(arg765_1, (512, ), (1, ), 'input')
            buf533 = reinterpret_tensor(buf532, (2, 64, 512), (32768, 512, 1), 0); del buf532  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_128, hidden_states_129], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf533, arg765_1, 65536, stream=raw_stream0)
            del arg765_1
            assert_size_stride(arg766_1, (128, 512), (512, 1), 'input')
            buf534 = buf530; del buf530  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_128, hidden_states_129, layer_outputs_178], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf533, (128, 512), (512, 1), 0), reinterpret_tensor(arg766_1, (512, 128), (1, 512), 0), out=buf534)
            del arg766_1
            assert_size_stride_grouped((arg767_1, arg768_1, arg769_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf535 = reinterpret_tensor(buf534, (2, 64, 128), (8192, 128, 1), 0); del buf534  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_178, add_233, mul_132, layer_outputs_179], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf535, arg767_1, buf531, arg768_1, arg769_1, 16384, stream=raw_stream0)
            del arg767_1
            del arg768_1
            del arg769_1
            assert_size_stride(arg770_1, (512, 128), (128, 1), 'input')
            buf536 = reinterpret_tensor(buf533, (128, 512), (512, 1), 0); del buf533  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_130], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf535, (128, 128), (128, 1), 0), reinterpret_tensor(arg770_1, (128, 512), (1, 128), 0), out=buf536)
            del arg770_1
            assert_size_stride(arg771_1, (512, ), (1, ), 'input')
            buf537 = reinterpret_tensor(buf536, (2, 64, 512), (32768, 512, 1), 0); del buf536  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_130, hidden_states_131], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf537, arg771_1, 65536, stream=raw_stream0)
            del arg771_1
            assert_size_stride(arg772_1, (128, 512), (512, 1), 'input')
            buf538 = reinterpret_tensor(buf531, (128, 128), (128, 1), 0); del buf531  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_130, hidden_states_131, layer_outputs_180], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf537, (128, 512), (512, 1), 0), reinterpret_tensor(arg772_1, (512, 128), (1, 512), 0), out=buf538)
            del arg772_1
            assert_size_stride_grouped((arg773_1, arg774_1, arg775_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf539 = reinterpret_tensor(buf538, (2, 64, 128), (8192, 128, 1), 0); del buf538  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_180, add_235, mul_133, layer_outputs_181], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf539, arg773_1, buf535, arg774_1, arg775_1, 16384, stream=raw_stream0)
            del arg773_1
            del arg774_1
            del arg775_1
            assert_size_stride(arg776_1, (512, 128), (128, 1), 'input')
            buf540 = reinterpret_tensor(buf537, (128, 512), (512, 1), 0); del buf537  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_132], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf539, (128, 128), (128, 1), 0), reinterpret_tensor(arg776_1, (128, 512), (1, 128), 0), out=buf540)
            del arg776_1
            assert_size_stride(arg777_1, (512, ), (1, ), 'input')
            buf541 = reinterpret_tensor(buf540, (2, 64, 512), (32768, 512, 1), 0); del buf540  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_132, hidden_states_133], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf541, arg777_1, 65536, stream=raw_stream0)
            del arg777_1
            assert_size_stride(arg778_1, (128, 512), (512, 1), 'input')
            buf542 = reinterpret_tensor(buf535, (128, 128), (128, 1), 0); del buf535  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_132, hidden_states_133, layer_outputs_182], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf541, (128, 512), (512, 1), 0), reinterpret_tensor(arg778_1, (512, 128), (1, 512), 0), out=buf542)
            del arg778_1
            assert_size_stride_grouped((arg779_1, arg780_1, arg781_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf543 = reinterpret_tensor(buf542, (2, 64, 128), (8192, 128, 1), 0); del buf542  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_182, add_237, mul_134, layer_outputs_183], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf543, arg779_1, buf539, arg780_1, arg781_1, 16384, stream=raw_stream0)
            del arg779_1
            del arg780_1
            del arg781_1
            assert_size_stride(arg782_1, (512, 128), (128, 1), 'input')
            buf544 = reinterpret_tensor(buf541, (128, 512), (512, 1), 0); del buf541  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_134], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf543, (128, 128), (128, 1), 0), reinterpret_tensor(arg782_1, (128, 512), (1, 128), 0), out=buf544)
            del arg782_1
            assert_size_stride(arg783_1, (512, ), (1, ), 'input')
            buf545 = reinterpret_tensor(buf544, (2, 64, 512), (32768, 512, 1), 0); del buf544  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_134, hidden_states_135], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf545, arg783_1, 65536, stream=raw_stream0)
            del arg783_1
            assert_size_stride(arg784_1, (128, 512), (512, 1), 'input')
            buf546 = reinterpret_tensor(buf539, (128, 128), (128, 1), 0); del buf539  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_134, hidden_states_135, layer_output_32], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf545, (128, 512), (512, 1), 0), reinterpret_tensor(arg784_1, (512, 128), (1, 512), 0), out=buf546)
            del arg784_1
            assert_size_stride_grouped((arg785_1, arg786_1, arg787_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf547 = reinterpret_tensor(buf546, (2, 64, 128), (8192, 128, 1), 0); del buf546  # reuse
            # Topologically Sorted Source Nodes: [layer_output_32, add_239, mul_135, layer_output_33], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf547, arg785_1, buf543, arg786_1, arg787_1, 16384, stream=raw_stream0)
            del arg785_1
            del arg786_1
            del arg787_1
            assert_size_stride(arg788_1, (512, 128), (128, 1), 'input')
            buf548 = reinterpret_tensor(buf545, (128, 512), (512, 1), 0); del buf545  # reuse
            # Topologically Sorted Source Nodes: [layer_output_32, add_239, mul_135, layer_output_33, layer_outputs_184], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf547, (128, 128), (128, 1), 0), reinterpret_tensor(arg788_1, (128, 512), (1, 128), 0), out=buf548)
            del arg788_1
            assert_size_stride_grouped((arg789_1, arg790_1, arg791_1), ((512, ), (512, ), (512, )), ((1, ), (1, ), (1, )), 'input')
            buf549 = reinterpret_tensor(buf548, (2, 64, 512), (32768, 512, 1), 0); del buf548  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_184, add_241, mul_136, layer_outputs_186], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf549, arg789_1, buf517, arg790_1, arg791_1, 65536, stream=raw_stream0)
            del arg789_1
            del arg790_1
            del arg791_1
            assert_size_stride(arg796_1, (128, 512), (512, 1), 'input')
            buf550 = reinterpret_tensor(buf547, (128, 128), (128, 1), 0); del buf547  # reuse
            # Topologically Sorted Source Nodes: [layer_input_70], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf549, (128, 512), (512, 1), 0), reinterpret_tensor(arg796_1, (512, 128), (1, 512), 0), out=buf550)
            del arg796_1
            assert_size_stride_grouped((arg797_1, arg798_1, arg799_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf551 = reinterpret_tensor(buf550, (2, 64, 128), (8192, 128, 1), 0); del buf550  # reuse
            # Topologically Sorted Source Nodes: [layer_input_70, mul_138, layer_input_71], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_3.run(buf551, arg797_1, arg798_1, arg799_1, 16384, stream=raw_stream0)
            del arg797_1
            del arg798_1
            del arg799_1
            assert_size_stride_grouped((arg801_1, arg800_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf552 = reinterpret_tensor(buf543, (128, 128), (128, 1), 0); del buf543  # reuse
            # Topologically Sorted Source Nodes: [layer_input_70, mul_138, layer_input_71, linear_258], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.t]
            extern_kernels.addmm(arg801_1, reinterpret_tensor(buf551, (128, 128), (128, 1), 0), reinterpret_tensor(arg800_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf552)
            del arg800_1
            del arg801_1
            assert_size_stride_grouped((arg803_1, arg802_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf553 = buf521; del buf521  # reuse
            # Topologically Sorted Source Nodes: [linear_259], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg803_1, reinterpret_tensor(buf551, (128, 128), (128, 1), 0), reinterpret_tensor(arg802_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf553)
            del arg802_1
            del arg803_1
            assert_size_stride_grouped((arg805_1, arg804_1), ((128, ), (128, 512)), ((1, ), (512, 1)), 'input')
            buf554 = reinterpret_tensor(buf551, (128, 128), (128, 1), 0); del buf551  # reuse
            # Topologically Sorted Source Nodes: [linear_260], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg805_1, reinterpret_tensor(buf549, (128, 512), (512, 1), 0), reinterpret_tensor(arg804_1, (512, 128), (1, 512), 0), alpha=1, beta=1, out=buf554)
            del arg804_1
            del arg805_1
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_7, result_2, attention_mask_1, linear_258, view_51, query_layer_17, linear_259, view_52, key_layer_17, linear_260, view_53, value_layer_17, attn_output_68], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten._unsafe_view, aten.view, aten.transpose, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
            buf556 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf552, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf553, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf554, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf555, (2, 4, 64, 64), (4096, 0, 64, 1), 0), False, scale=0.1767766952966369)
            del buf552
            del buf555
            buf557 = buf556[0]
            assert_tensor_metadata(buf557, (2, 4, 64, 32), (8192, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf557, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf556
            assert_size_stride(arg806_1, (128, 128), (128, 1), 'input')
            buf561 = buf554; del buf554  # reuse
            # Topologically Sorted Source Nodes: [transpose_71, reshape_35, layer_outputs_187], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf557, (128, 128), (128, 1), 0), reinterpret_tensor(arg806_1, (128, 128), (1, 128), 0), out=buf561)
            del arg806_1
            assert_size_stride(arg792_1, (128, 512), (512, 1), 'input')
            buf562 = reinterpret_tensor(buf557, (128, 128), (128, 1), 0); del buf557  # reuse
            # Topologically Sorted Source Nodes: [layer_input_68], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf549, (128, 512), (512, 1), 0), reinterpret_tensor(arg792_1, (512, 128), (1, 512), 0), out=buf562)
            del arg792_1
            assert_size_stride_grouped((arg807_1, arg793_1, arg794_1, arg795_1, arg808_1, arg809_1), ((128, ), (128, ), (128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf563 = reinterpret_tensor(buf561, (2, 64, 128), (8192, 128, 1), 0); del buf561  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_187, layer_input_68, mul_137, layer_input_69, add_245, mul_139, layer_outputs_188], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_4.run(buf563, arg807_1, arg793_1, buf562, arg794_1, arg795_1, arg808_1, arg809_1, 16384, stream=raw_stream0)
            del arg793_1
            del arg794_1
            del arg795_1
            del arg807_1
            del arg808_1
            del arg809_1
            assert_size_stride(arg810_1, (512, 128), (128, 1), 'input')
            buf564 = reinterpret_tensor(buf517, (128, 512), (512, 1), 0); del buf517  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_136], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf563, (128, 128), (128, 1), 0), reinterpret_tensor(arg810_1, (128, 512), (1, 128), 0), out=buf564)
            del arg810_1
            assert_size_stride(arg811_1, (512, ), (1, ), 'input')
            buf565 = reinterpret_tensor(buf564, (2, 64, 512), (32768, 512, 1), 0); del buf564  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_136, hidden_states_137], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf565, arg811_1, 65536, stream=raw_stream0)
            del arg811_1
            assert_size_stride(arg812_1, (128, 512), (512, 1), 'input')
            buf566 = buf562; del buf562  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_136, hidden_states_137, layer_outputs_189], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf565, (128, 512), (512, 1), 0), reinterpret_tensor(arg812_1, (512, 128), (1, 512), 0), out=buf566)
            del arg812_1
            assert_size_stride_grouped((arg813_1, arg814_1, arg815_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf567 = reinterpret_tensor(buf566, (2, 64, 128), (8192, 128, 1), 0); del buf566  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_189, add_247, mul_140, layer_outputs_190], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf567, arg813_1, buf563, arg814_1, arg815_1, 16384, stream=raw_stream0)
            del arg813_1
            del arg814_1
            del arg815_1
            assert_size_stride(arg816_1, (512, 128), (128, 1), 'input')
            buf568 = reinterpret_tensor(buf565, (128, 512), (512, 1), 0); del buf565  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_138], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf567, (128, 128), (128, 1), 0), reinterpret_tensor(arg816_1, (128, 512), (1, 128), 0), out=buf568)
            del arg816_1
            assert_size_stride(arg817_1, (512, ), (1, ), 'input')
            buf569 = reinterpret_tensor(buf568, (2, 64, 512), (32768, 512, 1), 0); del buf568  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_138, hidden_states_139], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf569, arg817_1, 65536, stream=raw_stream0)
            del arg817_1
            assert_size_stride(arg818_1, (128, 512), (512, 1), 'input')
            buf570 = reinterpret_tensor(buf563, (128, 128), (128, 1), 0); del buf563  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_138, hidden_states_139, layer_outputs_191], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf569, (128, 512), (512, 1), 0), reinterpret_tensor(arg818_1, (512, 128), (1, 512), 0), out=buf570)
            del arg818_1
            assert_size_stride_grouped((arg819_1, arg820_1, arg821_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf571 = reinterpret_tensor(buf570, (2, 64, 128), (8192, 128, 1), 0); del buf570  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_191, add_249, mul_141, layer_outputs_192], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf571, arg819_1, buf567, arg820_1, arg821_1, 16384, stream=raw_stream0)
            del arg819_1
            del arg820_1
            del arg821_1
            assert_size_stride(arg822_1, (512, 128), (128, 1), 'input')
            buf572 = reinterpret_tensor(buf569, (128, 512), (512, 1), 0); del buf569  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_140], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf571, (128, 128), (128, 1), 0), reinterpret_tensor(arg822_1, (128, 512), (1, 128), 0), out=buf572)
            del arg822_1
            assert_size_stride(arg823_1, (512, ), (1, ), 'input')
            buf573 = reinterpret_tensor(buf572, (2, 64, 512), (32768, 512, 1), 0); del buf572  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_140, hidden_states_141], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf573, arg823_1, 65536, stream=raw_stream0)
            del arg823_1
            assert_size_stride(arg824_1, (128, 512), (512, 1), 'input')
            buf574 = reinterpret_tensor(buf567, (128, 128), (128, 1), 0); del buf567  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_140, hidden_states_141, layer_outputs_193], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf573, (128, 512), (512, 1), 0), reinterpret_tensor(arg824_1, (512, 128), (1, 512), 0), out=buf574)
            del arg824_1
            assert_size_stride_grouped((arg825_1, arg826_1, arg827_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf575 = reinterpret_tensor(buf574, (2, 64, 128), (8192, 128, 1), 0); del buf574  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_193, add_251, mul_142, layer_outputs_194], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf575, arg825_1, buf571, arg826_1, arg827_1, 16384, stream=raw_stream0)
            del arg825_1
            del arg826_1
            del arg827_1
            assert_size_stride(arg828_1, (512, 128), (128, 1), 'input')
            buf576 = reinterpret_tensor(buf573, (128, 512), (512, 1), 0); del buf573  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_142], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf575, (128, 128), (128, 1), 0), reinterpret_tensor(arg828_1, (128, 512), (1, 128), 0), out=buf576)
            del arg828_1
            assert_size_stride(arg829_1, (512, ), (1, ), 'input')
            buf577 = reinterpret_tensor(buf576, (2, 64, 512), (32768, 512, 1), 0); del buf576  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_142, hidden_states_143], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf577, arg829_1, 65536, stream=raw_stream0)
            del arg829_1
            assert_size_stride(arg830_1, (128, 512), (512, 1), 'input')
            buf578 = reinterpret_tensor(buf571, (128, 128), (128, 1), 0); del buf571  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_142, hidden_states_143, layer_output_34], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf577, (128, 512), (512, 1), 0), reinterpret_tensor(arg830_1, (512, 128), (1, 512), 0), out=buf578)
            del arg830_1
            assert_size_stride_grouped((arg831_1, arg832_1, arg833_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf579 = reinterpret_tensor(buf578, (2, 64, 128), (8192, 128, 1), 0); del buf578  # reuse
            # Topologically Sorted Source Nodes: [layer_output_34, add_253, mul_143, layer_output_35], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf579, arg831_1, buf575, arg832_1, arg833_1, 16384, stream=raw_stream0)
            del arg831_1
            del arg832_1
            del arg833_1
            assert_size_stride(arg834_1, (512, 128), (128, 1), 'input')
            buf580 = reinterpret_tensor(buf577, (128, 512), (512, 1), 0); del buf577  # reuse
            # Topologically Sorted Source Nodes: [layer_output_34, add_253, mul_143, layer_output_35, layer_outputs_195], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf579, (128, 128), (128, 1), 0), reinterpret_tensor(arg834_1, (128, 512), (1, 128), 0), out=buf580)
            del arg834_1
            assert_size_stride_grouped((arg835_1, arg836_1, arg837_1), ((512, ), (512, ), (512, )), ((1, ), (1, ), (1, )), 'input')
            buf581 = reinterpret_tensor(buf580, (2, 64, 512), (32768, 512, 1), 0); del buf580  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_195, add_255, mul_144, layer_outputs_197], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf581, arg835_1, buf549, arg836_1, arg837_1, 65536, stream=raw_stream0)
            del arg835_1
            del arg836_1
            del arg837_1
            assert_size_stride(arg842_1, (128, 512), (512, 1), 'input')
            buf582 = reinterpret_tensor(buf579, (128, 128), (128, 1), 0); del buf579  # reuse
            # Topologically Sorted Source Nodes: [layer_input_74], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf581, (128, 512), (512, 1), 0), reinterpret_tensor(arg842_1, (512, 128), (1, 512), 0), out=buf582)
            del arg842_1
            assert_size_stride_grouped((arg843_1, arg844_1, arg845_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf583 = reinterpret_tensor(buf582, (2, 64, 128), (8192, 128, 1), 0); del buf582  # reuse
            # Topologically Sorted Source Nodes: [layer_input_74, mul_146, layer_input_75], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_3.run(buf583, arg843_1, arg844_1, arg845_1, 16384, stream=raw_stream0)
            del arg843_1
            del arg844_1
            del arg845_1
            assert_size_stride_grouped((arg847_1, arg846_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf584 = reinterpret_tensor(buf575, (128, 128), (128, 1), 0); del buf575  # reuse
            # Topologically Sorted Source Nodes: [layer_input_74, mul_146, layer_input_75, linear_273], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.t]
            extern_kernels.addmm(arg847_1, reinterpret_tensor(buf583, (128, 128), (128, 1), 0), reinterpret_tensor(arg846_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf584)
            del arg846_1
            del arg847_1
            assert_size_stride_grouped((arg849_1, arg848_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf585 = buf553; del buf553  # reuse
            # Topologically Sorted Source Nodes: [linear_274], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg849_1, reinterpret_tensor(buf583, (128, 128), (128, 1), 0), reinterpret_tensor(arg848_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf585)
            del arg848_1
            del arg849_1
            assert_size_stride_grouped((arg851_1, arg850_1), ((128, ), (128, 512)), ((1, ), (512, 1)), 'input')
            buf586 = reinterpret_tensor(buf583, (128, 128), (128, 1), 0); del buf583  # reuse
            # Topologically Sorted Source Nodes: [linear_275], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg851_1, reinterpret_tensor(buf581, (128, 512), (512, 1), 0), reinterpret_tensor(arg850_1, (512, 128), (1, 512), 0), alpha=1, beta=1, out=buf586)
            del arg850_1
            del arg851_1
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_7, result_2, attention_mask_1, linear_273, view_54, query_layer_18, linear_274, view_55, key_layer_18, linear_275, view_56, value_layer_18, attn_output_72], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten._unsafe_view, aten.view, aten.transpose, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
            buf588 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf584, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf585, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf586, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf587, (2, 4, 64, 64), (4096, 0, 64, 1), 0), False, scale=0.1767766952966369)
            del buf584
            del buf587
            buf589 = buf588[0]
            assert_tensor_metadata(buf589, (2, 4, 64, 32), (8192, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf589, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf588
            assert_size_stride(arg852_1, (128, 128), (128, 1), 'input')
            buf593 = buf586; del buf586  # reuse
            # Topologically Sorted Source Nodes: [transpose_75, reshape_37, layer_outputs_198], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf589, (128, 128), (128, 1), 0), reinterpret_tensor(arg852_1, (128, 128), (1, 128), 0), out=buf593)
            del arg852_1
            assert_size_stride(arg838_1, (128, 512), (512, 1), 'input')
            buf594 = reinterpret_tensor(buf589, (128, 128), (128, 1), 0); del buf589  # reuse
            # Topologically Sorted Source Nodes: [layer_input_72], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf581, (128, 512), (512, 1), 0), reinterpret_tensor(arg838_1, (512, 128), (1, 512), 0), out=buf594)
            del arg838_1
            assert_size_stride_grouped((arg853_1, arg839_1, arg840_1, arg841_1, arg854_1, arg855_1), ((128, ), (128, ), (128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf595 = reinterpret_tensor(buf593, (2, 64, 128), (8192, 128, 1), 0); del buf593  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_198, layer_input_72, mul_145, layer_input_73, add_259, mul_147, layer_outputs_199], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_4.run(buf595, arg853_1, arg839_1, buf594, arg840_1, arg841_1, arg854_1, arg855_1, 16384, stream=raw_stream0)
            del arg839_1
            del arg840_1
            del arg841_1
            del arg853_1
            del arg854_1
            del arg855_1
            assert_size_stride(arg856_1, (512, 128), (128, 1), 'input')
            buf596 = reinterpret_tensor(buf549, (128, 512), (512, 1), 0); del buf549  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_144], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf595, (128, 128), (128, 1), 0), reinterpret_tensor(arg856_1, (128, 512), (1, 128), 0), out=buf596)
            del arg856_1
            assert_size_stride(arg857_1, (512, ), (1, ), 'input')
            buf597 = reinterpret_tensor(buf596, (2, 64, 512), (32768, 512, 1), 0); del buf596  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_144, hidden_states_145], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf597, arg857_1, 65536, stream=raw_stream0)
            del arg857_1
            assert_size_stride(arg858_1, (128, 512), (512, 1), 'input')
            buf598 = buf594; del buf594  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_144, hidden_states_145, layer_outputs_200], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf597, (128, 512), (512, 1), 0), reinterpret_tensor(arg858_1, (512, 128), (1, 512), 0), out=buf598)
            del arg858_1
            assert_size_stride_grouped((arg859_1, arg860_1, arg861_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf599 = reinterpret_tensor(buf598, (2, 64, 128), (8192, 128, 1), 0); del buf598  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_200, add_261, mul_148, layer_outputs_201], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf599, arg859_1, buf595, arg860_1, arg861_1, 16384, stream=raw_stream0)
            del arg859_1
            del arg860_1
            del arg861_1
            assert_size_stride(arg862_1, (512, 128), (128, 1), 'input')
            buf600 = reinterpret_tensor(buf597, (128, 512), (512, 1), 0); del buf597  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_146], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf599, (128, 128), (128, 1), 0), reinterpret_tensor(arg862_1, (128, 512), (1, 128), 0), out=buf600)
            del arg862_1
            assert_size_stride(arg863_1, (512, ), (1, ), 'input')
            buf601 = reinterpret_tensor(buf600, (2, 64, 512), (32768, 512, 1), 0); del buf600  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_146, hidden_states_147], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf601, arg863_1, 65536, stream=raw_stream0)
            del arg863_1
            assert_size_stride(arg864_1, (128, 512), (512, 1), 'input')
            buf602 = reinterpret_tensor(buf595, (128, 128), (128, 1), 0); del buf595  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_146, hidden_states_147, layer_outputs_202], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf601, (128, 512), (512, 1), 0), reinterpret_tensor(arg864_1, (512, 128), (1, 512), 0), out=buf602)
            del arg864_1
            assert_size_stride_grouped((arg865_1, arg866_1, arg867_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf603 = reinterpret_tensor(buf602, (2, 64, 128), (8192, 128, 1), 0); del buf602  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_202, add_263, mul_149, layer_outputs_203], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf603, arg865_1, buf599, arg866_1, arg867_1, 16384, stream=raw_stream0)
            del arg865_1
            del arg866_1
            del arg867_1
            assert_size_stride(arg868_1, (512, 128), (128, 1), 'input')
            buf604 = reinterpret_tensor(buf601, (128, 512), (512, 1), 0); del buf601  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_148], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf603, (128, 128), (128, 1), 0), reinterpret_tensor(arg868_1, (128, 512), (1, 128), 0), out=buf604)
            del arg868_1
            assert_size_stride(arg869_1, (512, ), (1, ), 'input')
            buf605 = reinterpret_tensor(buf604, (2, 64, 512), (32768, 512, 1), 0); del buf604  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_148, hidden_states_149], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf605, arg869_1, 65536, stream=raw_stream0)
            del arg869_1
            assert_size_stride(arg870_1, (128, 512), (512, 1), 'input')
            buf606 = reinterpret_tensor(buf599, (128, 128), (128, 1), 0); del buf599  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_148, hidden_states_149, layer_outputs_204], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf605, (128, 512), (512, 1), 0), reinterpret_tensor(arg870_1, (512, 128), (1, 512), 0), out=buf606)
            del arg870_1
            assert_size_stride_grouped((arg871_1, arg872_1, arg873_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf607 = reinterpret_tensor(buf606, (2, 64, 128), (8192, 128, 1), 0); del buf606  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_204, add_265, mul_150, layer_outputs_205], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf607, arg871_1, buf603, arg872_1, arg873_1, 16384, stream=raw_stream0)
            del arg871_1
            del arg872_1
            del arg873_1
            assert_size_stride(arg874_1, (512, 128), (128, 1), 'input')
            buf608 = reinterpret_tensor(buf605, (128, 512), (512, 1), 0); del buf605  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_150], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf607, (128, 128), (128, 1), 0), reinterpret_tensor(arg874_1, (128, 512), (1, 128), 0), out=buf608)
            del arg874_1
            assert_size_stride(arg875_1, (512, ), (1, ), 'input')
            buf609 = reinterpret_tensor(buf608, (2, 64, 512), (32768, 512, 1), 0); del buf608  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_150, hidden_states_151], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf609, arg875_1, 65536, stream=raw_stream0)
            del arg875_1
            assert_size_stride(arg876_1, (128, 512), (512, 1), 'input')
            buf610 = reinterpret_tensor(buf603, (128, 128), (128, 1), 0); del buf603  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_150, hidden_states_151, layer_output_36], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf609, (128, 512), (512, 1), 0), reinterpret_tensor(arg876_1, (512, 128), (1, 512), 0), out=buf610)
            del arg876_1
            assert_size_stride_grouped((arg877_1, arg878_1, arg879_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf611 = reinterpret_tensor(buf610, (2, 64, 128), (8192, 128, 1), 0); del buf610  # reuse
            # Topologically Sorted Source Nodes: [layer_output_36, add_267, mul_151, layer_output_37], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf611, arg877_1, buf607, arg878_1, arg879_1, 16384, stream=raw_stream0)
            del arg877_1
            del arg878_1
            del arg879_1
            assert_size_stride(arg880_1, (512, 128), (128, 1), 'input')
            buf612 = reinterpret_tensor(buf609, (128, 512), (512, 1), 0); del buf609  # reuse
            # Topologically Sorted Source Nodes: [layer_output_36, add_267, mul_151, layer_output_37, layer_outputs_206], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf611, (128, 128), (128, 1), 0), reinterpret_tensor(arg880_1, (128, 512), (1, 128), 0), out=buf612)
            del arg880_1
            assert_size_stride_grouped((arg881_1, arg882_1, arg883_1), ((512, ), (512, ), (512, )), ((1, ), (1, ), (1, )), 'input')
            buf613 = reinterpret_tensor(buf612, (2, 64, 512), (32768, 512, 1), 0); del buf612  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_206, add_269, mul_152, layer_outputs_208], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf613, arg881_1, buf581, arg882_1, arg883_1, 65536, stream=raw_stream0)
            del arg881_1
            del arg882_1
            del arg883_1
            assert_size_stride(arg888_1, (128, 512), (512, 1), 'input')
            buf614 = reinterpret_tensor(buf611, (128, 128), (128, 1), 0); del buf611  # reuse
            # Topologically Sorted Source Nodes: [layer_input_78], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf613, (128, 512), (512, 1), 0), reinterpret_tensor(arg888_1, (512, 128), (1, 512), 0), out=buf614)
            del arg888_1
            assert_size_stride_grouped((arg889_1, arg890_1, arg891_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf615 = reinterpret_tensor(buf614, (2, 64, 128), (8192, 128, 1), 0); del buf614  # reuse
            # Topologically Sorted Source Nodes: [layer_input_78, mul_154, layer_input_79], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_3.run(buf615, arg889_1, arg890_1, arg891_1, 16384, stream=raw_stream0)
            del arg889_1
            del arg890_1
            del arg891_1
            assert_size_stride_grouped((arg893_1, arg892_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf616 = reinterpret_tensor(buf607, (128, 128), (128, 1), 0); del buf607  # reuse
            # Topologically Sorted Source Nodes: [layer_input_78, mul_154, layer_input_79, linear_288], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.t]
            extern_kernels.addmm(arg893_1, reinterpret_tensor(buf615, (128, 128), (128, 1), 0), reinterpret_tensor(arg892_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf616)
            del arg892_1
            del arg893_1
            assert_size_stride_grouped((arg895_1, arg894_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf617 = buf585; del buf585  # reuse
            # Topologically Sorted Source Nodes: [linear_289], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg895_1, reinterpret_tensor(buf615, (128, 128), (128, 1), 0), reinterpret_tensor(arg894_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf617)
            del arg894_1
            del arg895_1
            assert_size_stride_grouped((arg897_1, arg896_1), ((128, ), (128, 512)), ((1, ), (512, 1)), 'input')
            buf618 = reinterpret_tensor(buf615, (128, 128), (128, 1), 0); del buf615  # reuse
            # Topologically Sorted Source Nodes: [linear_290], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg897_1, reinterpret_tensor(buf613, (128, 512), (512, 1), 0), reinterpret_tensor(arg896_1, (512, 128), (1, 512), 0), alpha=1, beta=1, out=buf618)
            del arg896_1
            del arg897_1
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_7, result_2, attention_mask_1, linear_288, view_57, query_layer_19, linear_289, view_58, key_layer_19, linear_290, view_59, value_layer_19, attn_output_76], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten._unsafe_view, aten.view, aten.transpose, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
            buf620 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf616, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf617, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf618, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf619, (2, 4, 64, 64), (4096, 0, 64, 1), 0), False, scale=0.1767766952966369)
            del buf616
            del buf619
            buf621 = buf620[0]
            assert_tensor_metadata(buf621, (2, 4, 64, 32), (8192, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf621, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf620
            assert_size_stride(arg898_1, (128, 128), (128, 1), 'input')
            buf625 = buf618; del buf618  # reuse
            # Topologically Sorted Source Nodes: [transpose_79, reshape_39, layer_outputs_209], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf621, (128, 128), (128, 1), 0), reinterpret_tensor(arg898_1, (128, 128), (1, 128), 0), out=buf625)
            del arg898_1
            assert_size_stride(arg884_1, (128, 512), (512, 1), 'input')
            buf626 = reinterpret_tensor(buf621, (128, 128), (128, 1), 0); del buf621  # reuse
            # Topologically Sorted Source Nodes: [layer_input_76], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf613, (128, 512), (512, 1), 0), reinterpret_tensor(arg884_1, (512, 128), (1, 512), 0), out=buf626)
            del arg884_1
            assert_size_stride_grouped((arg899_1, arg885_1, arg886_1, arg887_1, arg900_1, arg901_1), ((128, ), (128, ), (128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf627 = reinterpret_tensor(buf625, (2, 64, 128), (8192, 128, 1), 0); del buf625  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_209, layer_input_76, mul_153, layer_input_77, add_273, mul_155, layer_outputs_210], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_4.run(buf627, arg899_1, arg885_1, buf626, arg886_1, arg887_1, arg900_1, arg901_1, 16384, stream=raw_stream0)
            del arg885_1
            del arg886_1
            del arg887_1
            del arg899_1
            del arg900_1
            del arg901_1
            assert_size_stride(arg902_1, (512, 128), (128, 1), 'input')
            buf628 = reinterpret_tensor(buf581, (128, 512), (512, 1), 0); del buf581  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_152], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf627, (128, 128), (128, 1), 0), reinterpret_tensor(arg902_1, (128, 512), (1, 128), 0), out=buf628)
            del arg902_1
            assert_size_stride(arg903_1, (512, ), (1, ), 'input')
            buf629 = reinterpret_tensor(buf628, (2, 64, 512), (32768, 512, 1), 0); del buf628  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_152, hidden_states_153], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf629, arg903_1, 65536, stream=raw_stream0)
            del arg903_1
            assert_size_stride(arg904_1, (128, 512), (512, 1), 'input')
            buf630 = buf626; del buf626  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_152, hidden_states_153, layer_outputs_211], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf629, (128, 512), (512, 1), 0), reinterpret_tensor(arg904_1, (512, 128), (1, 512), 0), out=buf630)
            del arg904_1
            assert_size_stride_grouped((arg905_1, arg906_1, arg907_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf631 = reinterpret_tensor(buf630, (2, 64, 128), (8192, 128, 1), 0); del buf630  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_211, add_275, mul_156, layer_outputs_212], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf631, arg905_1, buf627, arg906_1, arg907_1, 16384, stream=raw_stream0)
            del arg905_1
            del arg906_1
            del arg907_1
            assert_size_stride(arg908_1, (512, 128), (128, 1), 'input')
            buf632 = reinterpret_tensor(buf629, (128, 512), (512, 1), 0); del buf629  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_154], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf631, (128, 128), (128, 1), 0), reinterpret_tensor(arg908_1, (128, 512), (1, 128), 0), out=buf632)
            del arg908_1
            assert_size_stride(arg909_1, (512, ), (1, ), 'input')
            buf633 = reinterpret_tensor(buf632, (2, 64, 512), (32768, 512, 1), 0); del buf632  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_154, hidden_states_155], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf633, arg909_1, 65536, stream=raw_stream0)
            del arg909_1
            assert_size_stride(arg910_1, (128, 512), (512, 1), 'input')
            buf634 = reinterpret_tensor(buf627, (128, 128), (128, 1), 0); del buf627  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_154, hidden_states_155, layer_outputs_213], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf633, (128, 512), (512, 1), 0), reinterpret_tensor(arg910_1, (512, 128), (1, 512), 0), out=buf634)
            del arg910_1
            assert_size_stride_grouped((arg911_1, arg912_1, arg913_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf635 = reinterpret_tensor(buf634, (2, 64, 128), (8192, 128, 1), 0); del buf634  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_213, add_277, mul_157, layer_outputs_214], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf635, arg911_1, buf631, arg912_1, arg913_1, 16384, stream=raw_stream0)
            del arg911_1
            del arg912_1
            del arg913_1
            assert_size_stride(arg914_1, (512, 128), (128, 1), 'input')
            buf636 = reinterpret_tensor(buf633, (128, 512), (512, 1), 0); del buf633  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_156], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf635, (128, 128), (128, 1), 0), reinterpret_tensor(arg914_1, (128, 512), (1, 128), 0), out=buf636)
            del arg914_1
            assert_size_stride(arg915_1, (512, ), (1, ), 'input')
            buf637 = reinterpret_tensor(buf636, (2, 64, 512), (32768, 512, 1), 0); del buf636  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_156, hidden_states_157], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf637, arg915_1, 65536, stream=raw_stream0)
            del arg915_1
            assert_size_stride(arg916_1, (128, 512), (512, 1), 'input')
            buf638 = reinterpret_tensor(buf631, (128, 128), (128, 1), 0); del buf631  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_156, hidden_states_157, layer_outputs_215], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf637, (128, 512), (512, 1), 0), reinterpret_tensor(arg916_1, (512, 128), (1, 512), 0), out=buf638)
            del arg916_1
            assert_size_stride_grouped((arg917_1, arg918_1, arg919_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf639 = reinterpret_tensor(buf638, (2, 64, 128), (8192, 128, 1), 0); del buf638  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_215, add_279, mul_158, layer_outputs_216], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf639, arg917_1, buf635, arg918_1, arg919_1, 16384, stream=raw_stream0)
            del arg917_1
            del arg918_1
            del arg919_1
            assert_size_stride(arg920_1, (512, 128), (128, 1), 'input')
            buf640 = reinterpret_tensor(buf637, (128, 512), (512, 1), 0); del buf637  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_158], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf639, (128, 128), (128, 1), 0), reinterpret_tensor(arg920_1, (128, 512), (1, 128), 0), out=buf640)
            del arg920_1
            assert_size_stride(arg921_1, (512, ), (1, ), 'input')
            buf641 = reinterpret_tensor(buf640, (2, 64, 512), (32768, 512, 1), 0); del buf640  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_158, hidden_states_159], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf641, arg921_1, 65536, stream=raw_stream0)
            del arg921_1
            assert_size_stride(arg922_1, (128, 512), (512, 1), 'input')
            buf642 = reinterpret_tensor(buf635, (128, 128), (128, 1), 0); del buf635  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_158, hidden_states_159, layer_output_38], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf641, (128, 512), (512, 1), 0), reinterpret_tensor(arg922_1, (512, 128), (1, 512), 0), out=buf642)
            del arg922_1
            assert_size_stride_grouped((arg923_1, arg924_1, arg925_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf643 = reinterpret_tensor(buf642, (2, 64, 128), (8192, 128, 1), 0); del buf642  # reuse
            # Topologically Sorted Source Nodes: [layer_output_38, add_281, mul_159, layer_output_39], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf643, arg923_1, buf639, arg924_1, arg925_1, 16384, stream=raw_stream0)
            del arg923_1
            del arg924_1
            del arg925_1
            assert_size_stride(arg926_1, (512, 128), (128, 1), 'input')
            buf644 = reinterpret_tensor(buf641, (128, 512), (512, 1), 0); del buf641  # reuse
            # Topologically Sorted Source Nodes: [layer_output_38, add_281, mul_159, layer_output_39, layer_outputs_217], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf643, (128, 128), (128, 1), 0), reinterpret_tensor(arg926_1, (128, 512), (1, 128), 0), out=buf644)
            del arg926_1
            assert_size_stride_grouped((arg927_1, arg928_1, arg929_1), ((512, ), (512, ), (512, )), ((1, ), (1, ), (1, )), 'input')
            buf645 = reinterpret_tensor(buf644, (2, 64, 512), (32768, 512, 1), 0); del buf644  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_217, add_283, mul_160, layer_outputs_219], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf645, arg927_1, buf613, arg928_1, arg929_1, 65536, stream=raw_stream0)
            del arg927_1
            del arg928_1
            del arg929_1
            assert_size_stride(arg934_1, (128, 512), (512, 1), 'input')
            buf646 = reinterpret_tensor(buf643, (128, 128), (128, 1), 0); del buf643  # reuse
            # Topologically Sorted Source Nodes: [layer_input_82], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf645, (128, 512), (512, 1), 0), reinterpret_tensor(arg934_1, (512, 128), (1, 512), 0), out=buf646)
            del arg934_1
            assert_size_stride_grouped((arg935_1, arg936_1, arg937_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf647 = reinterpret_tensor(buf646, (2, 64, 128), (8192, 128, 1), 0); del buf646  # reuse
            # Topologically Sorted Source Nodes: [layer_input_82, mul_162, layer_input_83], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_3.run(buf647, arg935_1, arg936_1, arg937_1, 16384, stream=raw_stream0)
            del arg935_1
            del arg936_1
            del arg937_1
            assert_size_stride_grouped((arg939_1, arg938_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf648 = reinterpret_tensor(buf639, (128, 128), (128, 1), 0); del buf639  # reuse
            # Topologically Sorted Source Nodes: [layer_input_82, mul_162, layer_input_83, linear_303], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.t]
            extern_kernels.addmm(arg939_1, reinterpret_tensor(buf647, (128, 128), (128, 1), 0), reinterpret_tensor(arg938_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf648)
            del arg938_1
            del arg939_1
            assert_size_stride_grouped((arg941_1, arg940_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf649 = buf617; del buf617  # reuse
            # Topologically Sorted Source Nodes: [linear_304], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg941_1, reinterpret_tensor(buf647, (128, 128), (128, 1), 0), reinterpret_tensor(arg940_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf649)
            del arg940_1
            del arg941_1
            assert_size_stride_grouped((arg943_1, arg942_1), ((128, ), (128, 512)), ((1, ), (512, 1)), 'input')
            buf650 = reinterpret_tensor(buf647, (128, 128), (128, 1), 0); del buf647  # reuse
            # Topologically Sorted Source Nodes: [linear_305], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg943_1, reinterpret_tensor(buf645, (128, 512), (512, 1), 0), reinterpret_tensor(arg942_1, (512, 128), (1, 512), 0), alpha=1, beta=1, out=buf650)
            del arg942_1
            del arg943_1
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_7, result_2, attention_mask_1, linear_303, view_60, query_layer_20, linear_304, view_61, key_layer_20, linear_305, view_62, value_layer_20, attn_output_80], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten._unsafe_view, aten.view, aten.transpose, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
            buf652 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf648, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf649, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf650, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf651, (2, 4, 64, 64), (4096, 0, 64, 1), 0), False, scale=0.1767766952966369)
            del buf648
            del buf651
            buf653 = buf652[0]
            assert_tensor_metadata(buf653, (2, 4, 64, 32), (8192, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf653, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf652
            assert_size_stride(arg944_1, (128, 128), (128, 1), 'input')
            buf657 = buf650; del buf650  # reuse
            # Topologically Sorted Source Nodes: [transpose_83, reshape_41, layer_outputs_220], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf653, (128, 128), (128, 1), 0), reinterpret_tensor(arg944_1, (128, 128), (1, 128), 0), out=buf657)
            del arg944_1
            assert_size_stride(arg930_1, (128, 512), (512, 1), 'input')
            buf658 = reinterpret_tensor(buf653, (128, 128), (128, 1), 0); del buf653  # reuse
            # Topologically Sorted Source Nodes: [layer_input_80], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf645, (128, 512), (512, 1), 0), reinterpret_tensor(arg930_1, (512, 128), (1, 512), 0), out=buf658)
            del arg930_1
            assert_size_stride_grouped((arg945_1, arg931_1, arg932_1, arg933_1, arg946_1, arg947_1), ((128, ), (128, ), (128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf659 = reinterpret_tensor(buf657, (2, 64, 128), (8192, 128, 1), 0); del buf657  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_220, layer_input_80, mul_161, layer_input_81, add_287, mul_163, layer_outputs_221], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_4.run(buf659, arg945_1, arg931_1, buf658, arg932_1, arg933_1, arg946_1, arg947_1, 16384, stream=raw_stream0)
            del arg931_1
            del arg932_1
            del arg933_1
            del arg945_1
            del arg946_1
            del arg947_1
            assert_size_stride(arg948_1, (512, 128), (128, 1), 'input')
            buf660 = reinterpret_tensor(buf613, (128, 512), (512, 1), 0); del buf613  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_160], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf659, (128, 128), (128, 1), 0), reinterpret_tensor(arg948_1, (128, 512), (1, 128), 0), out=buf660)
            del arg948_1
            assert_size_stride(arg949_1, (512, ), (1, ), 'input')
            buf661 = reinterpret_tensor(buf660, (2, 64, 512), (32768, 512, 1), 0); del buf660  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_160, hidden_states_161], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf661, arg949_1, 65536, stream=raw_stream0)
            del arg949_1
            assert_size_stride(arg950_1, (128, 512), (512, 1), 'input')
            buf662 = buf658; del buf658  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_160, hidden_states_161, layer_outputs_222], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf661, (128, 512), (512, 1), 0), reinterpret_tensor(arg950_1, (512, 128), (1, 512), 0), out=buf662)
            del arg950_1
            assert_size_stride_grouped((arg951_1, arg952_1, arg953_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf663 = reinterpret_tensor(buf662, (2, 64, 128), (8192, 128, 1), 0); del buf662  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_222, add_289, mul_164, layer_outputs_223], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf663, arg951_1, buf659, arg952_1, arg953_1, 16384, stream=raw_stream0)
            del arg951_1
            del arg952_1
            del arg953_1
            assert_size_stride(arg954_1, (512, 128), (128, 1), 'input')
            buf664 = reinterpret_tensor(buf661, (128, 512), (512, 1), 0); del buf661  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_162], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf663, (128, 128), (128, 1), 0), reinterpret_tensor(arg954_1, (128, 512), (1, 128), 0), out=buf664)
            del arg954_1
            assert_size_stride(arg955_1, (512, ), (1, ), 'input')
            buf665 = reinterpret_tensor(buf664, (2, 64, 512), (32768, 512, 1), 0); del buf664  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_162, hidden_states_163], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf665, arg955_1, 65536, stream=raw_stream0)
            del arg955_1
            assert_size_stride(arg956_1, (128, 512), (512, 1), 'input')
            buf666 = reinterpret_tensor(buf659, (128, 128), (128, 1), 0); del buf659  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_162, hidden_states_163, layer_outputs_224], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf665, (128, 512), (512, 1), 0), reinterpret_tensor(arg956_1, (512, 128), (1, 512), 0), out=buf666)
            del arg956_1
            assert_size_stride_grouped((arg957_1, arg958_1, arg959_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf667 = reinterpret_tensor(buf666, (2, 64, 128), (8192, 128, 1), 0); del buf666  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_224, add_291, mul_165, layer_outputs_225], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf667, arg957_1, buf663, arg958_1, arg959_1, 16384, stream=raw_stream0)
            del arg957_1
            del arg958_1
            del arg959_1
            assert_size_stride(arg960_1, (512, 128), (128, 1), 'input')
            buf668 = reinterpret_tensor(buf665, (128, 512), (512, 1), 0); del buf665  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_164], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf667, (128, 128), (128, 1), 0), reinterpret_tensor(arg960_1, (128, 512), (1, 128), 0), out=buf668)
            del arg960_1
            assert_size_stride(arg961_1, (512, ), (1, ), 'input')
            buf669 = reinterpret_tensor(buf668, (2, 64, 512), (32768, 512, 1), 0); del buf668  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_164, hidden_states_165], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf669, arg961_1, 65536, stream=raw_stream0)
            del arg961_1
            assert_size_stride(arg962_1, (128, 512), (512, 1), 'input')
            buf670 = reinterpret_tensor(buf663, (128, 128), (128, 1), 0); del buf663  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_164, hidden_states_165, layer_outputs_226], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf669, (128, 512), (512, 1), 0), reinterpret_tensor(arg962_1, (512, 128), (1, 512), 0), out=buf670)
            del arg962_1
            assert_size_stride_grouped((arg963_1, arg964_1, arg965_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf671 = reinterpret_tensor(buf670, (2, 64, 128), (8192, 128, 1), 0); del buf670  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_226, add_293, mul_166, layer_outputs_227], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf671, arg963_1, buf667, arg964_1, arg965_1, 16384, stream=raw_stream0)
            del arg963_1
            del arg964_1
            del arg965_1
            assert_size_stride(arg966_1, (512, 128), (128, 1), 'input')
            buf672 = reinterpret_tensor(buf669, (128, 512), (512, 1), 0); del buf669  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_166], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf671, (128, 128), (128, 1), 0), reinterpret_tensor(arg966_1, (128, 512), (1, 128), 0), out=buf672)
            del arg966_1
            assert_size_stride(arg967_1, (512, ), (1, ), 'input')
            buf673 = reinterpret_tensor(buf672, (2, 64, 512), (32768, 512, 1), 0); del buf672  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_166, hidden_states_167], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf673, arg967_1, 65536, stream=raw_stream0)
            del arg967_1
            assert_size_stride(arg968_1, (128, 512), (512, 1), 'input')
            buf674 = reinterpret_tensor(buf667, (128, 128), (128, 1), 0); del buf667  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_166, hidden_states_167, layer_output_40], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf673, (128, 512), (512, 1), 0), reinterpret_tensor(arg968_1, (512, 128), (1, 512), 0), out=buf674)
            del arg968_1
            assert_size_stride_grouped((arg969_1, arg970_1, arg971_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf675 = reinterpret_tensor(buf674, (2, 64, 128), (8192, 128, 1), 0); del buf674  # reuse
            # Topologically Sorted Source Nodes: [layer_output_40, add_295, mul_167, layer_output_41], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf675, arg969_1, buf671, arg970_1, arg971_1, 16384, stream=raw_stream0)
            del arg969_1
            del arg970_1
            del arg971_1
            assert_size_stride(arg972_1, (512, 128), (128, 1), 'input')
            buf676 = reinterpret_tensor(buf673, (128, 512), (512, 1), 0); del buf673  # reuse
            # Topologically Sorted Source Nodes: [layer_output_40, add_295, mul_167, layer_output_41, layer_outputs_228], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf675, (128, 128), (128, 1), 0), reinterpret_tensor(arg972_1, (128, 512), (1, 128), 0), out=buf676)
            del arg972_1
            assert_size_stride_grouped((arg973_1, arg974_1, arg975_1), ((512, ), (512, ), (512, )), ((1, ), (1, ), (1, )), 'input')
            buf677 = reinterpret_tensor(buf676, (2, 64, 512), (32768, 512, 1), 0); del buf676  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_228, add_297, mul_168, layer_outputs_230], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf677, arg973_1, buf645, arg974_1, arg975_1, 65536, stream=raw_stream0)
            del arg973_1
            del arg974_1
            del arg975_1
            assert_size_stride(arg980_1, (128, 512), (512, 1), 'input')
            buf678 = reinterpret_tensor(buf675, (128, 128), (128, 1), 0); del buf675  # reuse
            # Topologically Sorted Source Nodes: [layer_input_86], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf677, (128, 512), (512, 1), 0), reinterpret_tensor(arg980_1, (512, 128), (1, 512), 0), out=buf678)
            del arg980_1
            assert_size_stride_grouped((arg981_1, arg982_1, arg983_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf679 = reinterpret_tensor(buf678, (2, 64, 128), (8192, 128, 1), 0); del buf678  # reuse
            # Topologically Sorted Source Nodes: [layer_input_86, mul_170, layer_input_87], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_3.run(buf679, arg981_1, arg982_1, arg983_1, 16384, stream=raw_stream0)
            del arg981_1
            del arg982_1
            del arg983_1
            assert_size_stride_grouped((arg985_1, arg984_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf680 = reinterpret_tensor(buf671, (128, 128), (128, 1), 0); del buf671  # reuse
            # Topologically Sorted Source Nodes: [layer_input_86, mul_170, layer_input_87, linear_318], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.t]
            extern_kernels.addmm(arg985_1, reinterpret_tensor(buf679, (128, 128), (128, 1), 0), reinterpret_tensor(arg984_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf680)
            del arg984_1
            del arg985_1
            assert_size_stride_grouped((arg987_1, arg986_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf681 = buf649; del buf649  # reuse
            # Topologically Sorted Source Nodes: [linear_319], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg987_1, reinterpret_tensor(buf679, (128, 128), (128, 1), 0), reinterpret_tensor(arg986_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf681)
            del arg986_1
            del arg987_1
            assert_size_stride_grouped((arg989_1, arg988_1), ((128, ), (128, 512)), ((1, ), (512, 1)), 'input')
            buf682 = reinterpret_tensor(buf679, (128, 128), (128, 1), 0); del buf679  # reuse
            # Topologically Sorted Source Nodes: [linear_320], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg989_1, reinterpret_tensor(buf677, (128, 512), (512, 1), 0), reinterpret_tensor(arg988_1, (512, 128), (1, 512), 0), alpha=1, beta=1, out=buf682)
            del arg988_1
            del arg989_1
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_7, result_2, attention_mask_1, linear_318, view_63, query_layer_21, linear_319, view_64, key_layer_21, linear_320, view_65, value_layer_21, attn_output_84], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten._unsafe_view, aten.view, aten.transpose, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
            buf684 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf680, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf681, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf682, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf683, (2, 4, 64, 64), (4096, 0, 64, 1), 0), False, scale=0.1767766952966369)
            del buf680
            del buf683
            buf685 = buf684[0]
            assert_tensor_metadata(buf685, (2, 4, 64, 32), (8192, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf685, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf684
            assert_size_stride(arg990_1, (128, 128), (128, 1), 'input')
            buf689 = buf682; del buf682  # reuse
            # Topologically Sorted Source Nodes: [transpose_87, reshape_43, layer_outputs_231], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf685, (128, 128), (128, 1), 0), reinterpret_tensor(arg990_1, (128, 128), (1, 128), 0), out=buf689)
            del arg990_1
            assert_size_stride(arg976_1, (128, 512), (512, 1), 'input')
            buf690 = reinterpret_tensor(buf685, (128, 128), (128, 1), 0); del buf685  # reuse
            # Topologically Sorted Source Nodes: [layer_input_84], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf677, (128, 512), (512, 1), 0), reinterpret_tensor(arg976_1, (512, 128), (1, 512), 0), out=buf690)
            del arg976_1
            assert_size_stride_grouped((arg991_1, arg977_1, arg978_1, arg979_1, arg992_1, arg993_1), ((128, ), (128, ), (128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf691 = reinterpret_tensor(buf689, (2, 64, 128), (8192, 128, 1), 0); del buf689  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_231, layer_input_84, mul_169, layer_input_85, add_301, mul_171, layer_outputs_232], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_4.run(buf691, arg991_1, arg977_1, buf690, arg978_1, arg979_1, arg992_1, arg993_1, 16384, stream=raw_stream0)
            del arg977_1
            del arg978_1
            del arg979_1
            del arg991_1
            del arg992_1
            del arg993_1
            assert_size_stride(arg994_1, (512, 128), (128, 1), 'input')
            buf692 = reinterpret_tensor(buf645, (128, 512), (512, 1), 0); del buf645  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_168], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf691, (128, 128), (128, 1), 0), reinterpret_tensor(arg994_1, (128, 512), (1, 128), 0), out=buf692)
            del arg994_1
            assert_size_stride(arg995_1, (512, ), (1, ), 'input')
            buf693 = reinterpret_tensor(buf692, (2, 64, 512), (32768, 512, 1), 0); del buf692  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_168, hidden_states_169], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf693, arg995_1, 65536, stream=raw_stream0)
            del arg995_1
            assert_size_stride(arg996_1, (128, 512), (512, 1), 'input')
            buf694 = buf690; del buf690  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_168, hidden_states_169, layer_outputs_233], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf693, (128, 512), (512, 1), 0), reinterpret_tensor(arg996_1, (512, 128), (1, 512), 0), out=buf694)
            del arg996_1
            assert_size_stride_grouped((arg997_1, arg998_1, arg999_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf695 = reinterpret_tensor(buf694, (2, 64, 128), (8192, 128, 1), 0); del buf694  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_233, add_303, mul_172, layer_outputs_234], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf695, arg997_1, buf691, arg998_1, arg999_1, 16384, stream=raw_stream0)
            del arg997_1
            del arg998_1
            del arg999_1
            assert_size_stride(arg1000_1, (512, 128), (128, 1), 'input')
            buf696 = reinterpret_tensor(buf693, (128, 512), (512, 1), 0); del buf693  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_170], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf695, (128, 128), (128, 1), 0), reinterpret_tensor(arg1000_1, (128, 512), (1, 128), 0), out=buf696)
            del arg1000_1
            assert_size_stride(arg1001_1, (512, ), (1, ), 'input')
            buf697 = reinterpret_tensor(buf696, (2, 64, 512), (32768, 512, 1), 0); del buf696  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_170, hidden_states_171], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf697, arg1001_1, 65536, stream=raw_stream0)
            del arg1001_1
            assert_size_stride(arg1002_1, (128, 512), (512, 1), 'input')
            buf698 = reinterpret_tensor(buf691, (128, 128), (128, 1), 0); del buf691  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_170, hidden_states_171, layer_outputs_235], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf697, (128, 512), (512, 1), 0), reinterpret_tensor(arg1002_1, (512, 128), (1, 512), 0), out=buf698)
            del arg1002_1
            assert_size_stride_grouped((arg1003_1, arg1004_1, arg1005_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf699 = reinterpret_tensor(buf698, (2, 64, 128), (8192, 128, 1), 0); del buf698  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_235, add_305, mul_173, layer_outputs_236], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf699, arg1003_1, buf695, arg1004_1, arg1005_1, 16384, stream=raw_stream0)
            del arg1003_1
            del arg1004_1
            del arg1005_1
            assert_size_stride(arg1006_1, (512, 128), (128, 1), 'input')
            buf700 = reinterpret_tensor(buf697, (128, 512), (512, 1), 0); del buf697  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_172], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf699, (128, 128), (128, 1), 0), reinterpret_tensor(arg1006_1, (128, 512), (1, 128), 0), out=buf700)
            del arg1006_1
            assert_size_stride(arg1007_1, (512, ), (1, ), 'input')
            buf701 = reinterpret_tensor(buf700, (2, 64, 512), (32768, 512, 1), 0); del buf700  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_172, hidden_states_173], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf701, arg1007_1, 65536, stream=raw_stream0)
            del arg1007_1
            assert_size_stride(arg1008_1, (128, 512), (512, 1), 'input')
            buf702 = reinterpret_tensor(buf695, (128, 128), (128, 1), 0); del buf695  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_172, hidden_states_173, layer_outputs_237], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf701, (128, 512), (512, 1), 0), reinterpret_tensor(arg1008_1, (512, 128), (1, 512), 0), out=buf702)
            del arg1008_1
            assert_size_stride_grouped((arg1009_1, arg1010_1, arg1011_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf703 = reinterpret_tensor(buf702, (2, 64, 128), (8192, 128, 1), 0); del buf702  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_237, add_307, mul_174, layer_outputs_238], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf703, arg1009_1, buf699, arg1010_1, arg1011_1, 16384, stream=raw_stream0)
            del arg1009_1
            del arg1010_1
            del arg1011_1
            assert_size_stride(arg1012_1, (512, 128), (128, 1), 'input')
            buf704 = reinterpret_tensor(buf701, (128, 512), (512, 1), 0); del buf701  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_174], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf703, (128, 128), (128, 1), 0), reinterpret_tensor(arg1012_1, (128, 512), (1, 128), 0), out=buf704)
            del arg1012_1
            assert_size_stride(arg1013_1, (512, ), (1, ), 'input')
            buf705 = reinterpret_tensor(buf704, (2, 64, 512), (32768, 512, 1), 0); del buf704  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_174, hidden_states_175], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf705, arg1013_1, 65536, stream=raw_stream0)
            del arg1013_1
            assert_size_stride(arg1014_1, (128, 512), (512, 1), 'input')
            buf706 = reinterpret_tensor(buf699, (128, 128), (128, 1), 0); del buf699  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_174, hidden_states_175, layer_output_42], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf705, (128, 512), (512, 1), 0), reinterpret_tensor(arg1014_1, (512, 128), (1, 512), 0), out=buf706)
            del arg1014_1
            assert_size_stride_grouped((arg1015_1, arg1016_1, arg1017_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf707 = reinterpret_tensor(buf706, (2, 64, 128), (8192, 128, 1), 0); del buf706  # reuse
            # Topologically Sorted Source Nodes: [layer_output_42, add_309, mul_175, layer_output_43], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf707, arg1015_1, buf703, arg1016_1, arg1017_1, 16384, stream=raw_stream0)
            del arg1015_1
            del arg1016_1
            del arg1017_1
            assert_size_stride(arg1018_1, (512, 128), (128, 1), 'input')
            buf708 = reinterpret_tensor(buf705, (128, 512), (512, 1), 0); del buf705  # reuse
            # Topologically Sorted Source Nodes: [layer_output_42, add_309, mul_175, layer_output_43, layer_outputs_239], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf707, (128, 128), (128, 1), 0), reinterpret_tensor(arg1018_1, (128, 512), (1, 128), 0), out=buf708)
            del arg1018_1
            assert_size_stride_grouped((arg1019_1, arg1020_1, arg1021_1), ((512, ), (512, ), (512, )), ((1, ), (1, ), (1, )), 'input')
            buf709 = reinterpret_tensor(buf708, (2, 64, 512), (32768, 512, 1), 0); del buf708  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_239, add_311, mul_176, layer_outputs_241], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf709, arg1019_1, buf677, arg1020_1, arg1021_1, 65536, stream=raw_stream0)
            del arg1019_1
            del arg1020_1
            del arg1021_1
            assert_size_stride(arg1026_1, (128, 512), (512, 1), 'input')
            buf710 = reinterpret_tensor(buf707, (128, 128), (128, 1), 0); del buf707  # reuse
            # Topologically Sorted Source Nodes: [layer_input_90], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf709, (128, 512), (512, 1), 0), reinterpret_tensor(arg1026_1, (512, 128), (1, 512), 0), out=buf710)
            del arg1026_1
            assert_size_stride_grouped((arg1027_1, arg1028_1, arg1029_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf711 = reinterpret_tensor(buf710, (2, 64, 128), (8192, 128, 1), 0); del buf710  # reuse
            # Topologically Sorted Source Nodes: [layer_input_90, mul_178, layer_input_91], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_3.run(buf711, arg1027_1, arg1028_1, arg1029_1, 16384, stream=raw_stream0)
            del arg1027_1
            del arg1028_1
            del arg1029_1
            assert_size_stride_grouped((arg1031_1, arg1030_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf712 = reinterpret_tensor(buf703, (128, 128), (128, 1), 0); del buf703  # reuse
            # Topologically Sorted Source Nodes: [layer_input_90, mul_178, layer_input_91, linear_333], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.t]
            extern_kernels.addmm(arg1031_1, reinterpret_tensor(buf711, (128, 128), (128, 1), 0), reinterpret_tensor(arg1030_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf712)
            del arg1030_1
            del arg1031_1
            assert_size_stride_grouped((arg1033_1, arg1032_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf713 = buf681; del buf681  # reuse
            # Topologically Sorted Source Nodes: [linear_334], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg1033_1, reinterpret_tensor(buf711, (128, 128), (128, 1), 0), reinterpret_tensor(arg1032_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf713)
            del arg1032_1
            del arg1033_1
            assert_size_stride_grouped((arg1035_1, arg1034_1), ((128, ), (128, 512)), ((1, ), (512, 1)), 'input')
            buf714 = reinterpret_tensor(buf711, (128, 128), (128, 1), 0); del buf711  # reuse
            # Topologically Sorted Source Nodes: [linear_335], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg1035_1, reinterpret_tensor(buf709, (128, 512), (512, 1), 0), reinterpret_tensor(arg1034_1, (512, 128), (1, 512), 0), alpha=1, beta=1, out=buf714)
            del arg1034_1
            del arg1035_1
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_7, result_2, attention_mask_1, linear_333, view_66, query_layer_22, linear_334, view_67, key_layer_22, linear_335, view_68, value_layer_22, attn_output_88], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten._unsafe_view, aten.view, aten.transpose, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
            buf716 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf712, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf713, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf714, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf715, (2, 4, 64, 64), (4096, 0, 64, 1), 0), False, scale=0.1767766952966369)
            del buf712
            del buf715
            buf717 = buf716[0]
            assert_tensor_metadata(buf717, (2, 4, 64, 32), (8192, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf717, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf716
            assert_size_stride(arg1036_1, (128, 128), (128, 1), 'input')
            buf721 = buf714; del buf714  # reuse
            # Topologically Sorted Source Nodes: [transpose_91, reshape_45, layer_outputs_242], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf717, (128, 128), (128, 1), 0), reinterpret_tensor(arg1036_1, (128, 128), (1, 128), 0), out=buf721)
            del arg1036_1
            assert_size_stride(arg1022_1, (128, 512), (512, 1), 'input')
            buf722 = reinterpret_tensor(buf717, (128, 128), (128, 1), 0); del buf717  # reuse
            # Topologically Sorted Source Nodes: [layer_input_88], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf709, (128, 512), (512, 1), 0), reinterpret_tensor(arg1022_1, (512, 128), (1, 512), 0), out=buf722)
            del arg1022_1
            assert_size_stride_grouped((arg1037_1, arg1023_1, arg1024_1, arg1025_1, arg1038_1, arg1039_1), ((128, ), (128, ), (128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf723 = reinterpret_tensor(buf721, (2, 64, 128), (8192, 128, 1), 0); del buf721  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_242, layer_input_88, mul_177, layer_input_89, add_315, mul_179, layer_outputs_243], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_4.run(buf723, arg1037_1, arg1023_1, buf722, arg1024_1, arg1025_1, arg1038_1, arg1039_1, 16384, stream=raw_stream0)
            del arg1023_1
            del arg1024_1
            del arg1025_1
            del arg1037_1
            del arg1038_1
            del arg1039_1
            assert_size_stride(arg1040_1, (512, 128), (128, 1), 'input')
            buf724 = reinterpret_tensor(buf677, (128, 512), (512, 1), 0); del buf677  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_176], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf723, (128, 128), (128, 1), 0), reinterpret_tensor(arg1040_1, (128, 512), (1, 128), 0), out=buf724)
            del arg1040_1
            assert_size_stride(arg1041_1, (512, ), (1, ), 'input')
            buf725 = reinterpret_tensor(buf724, (2, 64, 512), (32768, 512, 1), 0); del buf724  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_176, hidden_states_177], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf725, arg1041_1, 65536, stream=raw_stream0)
            del arg1041_1
            assert_size_stride(arg1042_1, (128, 512), (512, 1), 'input')
            buf726 = buf722; del buf722  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_176, hidden_states_177, layer_outputs_244], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf725, (128, 512), (512, 1), 0), reinterpret_tensor(arg1042_1, (512, 128), (1, 512), 0), out=buf726)
            del arg1042_1
            assert_size_stride_grouped((arg1043_1, arg1044_1, arg1045_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf727 = reinterpret_tensor(buf726, (2, 64, 128), (8192, 128, 1), 0); del buf726  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_244, add_317, mul_180, layer_outputs_245], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf727, arg1043_1, buf723, arg1044_1, arg1045_1, 16384, stream=raw_stream0)
            del arg1043_1
            del arg1044_1
            del arg1045_1
            assert_size_stride(arg1046_1, (512, 128), (128, 1), 'input')
            buf728 = reinterpret_tensor(buf725, (128, 512), (512, 1), 0); del buf725  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_178], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf727, (128, 128), (128, 1), 0), reinterpret_tensor(arg1046_1, (128, 512), (1, 128), 0), out=buf728)
            del arg1046_1
            assert_size_stride(arg1047_1, (512, ), (1, ), 'input')
            buf729 = reinterpret_tensor(buf728, (2, 64, 512), (32768, 512, 1), 0); del buf728  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_178, hidden_states_179], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf729, arg1047_1, 65536, stream=raw_stream0)
            del arg1047_1
            assert_size_stride(arg1048_1, (128, 512), (512, 1), 'input')
            buf730 = reinterpret_tensor(buf723, (128, 128), (128, 1), 0); del buf723  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_178, hidden_states_179, layer_outputs_246], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf729, (128, 512), (512, 1), 0), reinterpret_tensor(arg1048_1, (512, 128), (1, 512), 0), out=buf730)
            del arg1048_1
            assert_size_stride_grouped((arg1049_1, arg1050_1, arg1051_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf731 = reinterpret_tensor(buf730, (2, 64, 128), (8192, 128, 1), 0); del buf730  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_246, add_319, mul_181, layer_outputs_247], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf731, arg1049_1, buf727, arg1050_1, arg1051_1, 16384, stream=raw_stream0)
            del arg1049_1
            del arg1050_1
            del arg1051_1
            assert_size_stride(arg1052_1, (512, 128), (128, 1), 'input')
            buf732 = reinterpret_tensor(buf729, (128, 512), (512, 1), 0); del buf729  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_180], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf731, (128, 128), (128, 1), 0), reinterpret_tensor(arg1052_1, (128, 512), (1, 128), 0), out=buf732)
            del arg1052_1
            assert_size_stride(arg1053_1, (512, ), (1, ), 'input')
            buf733 = reinterpret_tensor(buf732, (2, 64, 512), (32768, 512, 1), 0); del buf732  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_180, hidden_states_181], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf733, arg1053_1, 65536, stream=raw_stream0)
            del arg1053_1
            assert_size_stride(arg1054_1, (128, 512), (512, 1), 'input')
            buf734 = reinterpret_tensor(buf727, (128, 128), (128, 1), 0); del buf727  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_180, hidden_states_181, layer_outputs_248], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf733, (128, 512), (512, 1), 0), reinterpret_tensor(arg1054_1, (512, 128), (1, 512), 0), out=buf734)
            del arg1054_1
            assert_size_stride_grouped((arg1055_1, arg1056_1, arg1057_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf735 = reinterpret_tensor(buf734, (2, 64, 128), (8192, 128, 1), 0); del buf734  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_248, add_321, mul_182, layer_outputs_249], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf735, arg1055_1, buf731, arg1056_1, arg1057_1, 16384, stream=raw_stream0)
            del arg1055_1
            del arg1056_1
            del arg1057_1
            assert_size_stride(arg1058_1, (512, 128), (128, 1), 'input')
            buf736 = reinterpret_tensor(buf733, (128, 512), (512, 1), 0); del buf733  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_182], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf735, (128, 128), (128, 1), 0), reinterpret_tensor(arg1058_1, (128, 512), (1, 128), 0), out=buf736)
            del arg1058_1
            assert_size_stride(arg1059_1, (512, ), (1, ), 'input')
            buf737 = reinterpret_tensor(buf736, (2, 64, 512), (32768, 512, 1), 0); del buf736  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_182, hidden_states_183], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf737, arg1059_1, 65536, stream=raw_stream0)
            del arg1059_1
            assert_size_stride(arg1060_1, (128, 512), (512, 1), 'input')
            buf738 = reinterpret_tensor(buf731, (128, 128), (128, 1), 0); del buf731  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_182, hidden_states_183, layer_output_44], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf737, (128, 512), (512, 1), 0), reinterpret_tensor(arg1060_1, (512, 128), (1, 512), 0), out=buf738)
            del arg1060_1
            assert_size_stride_grouped((arg1061_1, arg1062_1, arg1063_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf739 = reinterpret_tensor(buf738, (2, 64, 128), (8192, 128, 1), 0); del buf738  # reuse
            # Topologically Sorted Source Nodes: [layer_output_44, add_323, mul_183, layer_output_45], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf739, arg1061_1, buf735, arg1062_1, arg1063_1, 16384, stream=raw_stream0)
            del arg1061_1
            del arg1062_1
            del arg1063_1
            assert_size_stride(arg1064_1, (512, 128), (128, 1), 'input')
            buf740 = reinterpret_tensor(buf737, (128, 512), (512, 1), 0); del buf737  # reuse
            # Topologically Sorted Source Nodes: [layer_output_44, add_323, mul_183, layer_output_45, layer_outputs_250], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf739, (128, 128), (128, 1), 0), reinterpret_tensor(arg1064_1, (128, 512), (1, 128), 0), out=buf740)
            del arg1064_1
            assert_size_stride_grouped((arg1065_1, arg1066_1, arg1067_1), ((512, ), (512, ), (512, )), ((1, ), (1, ), (1, )), 'input')
            buf741 = reinterpret_tensor(buf740, (2, 64, 512), (32768, 512, 1), 0); del buf740  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_250, add_325, mul_184, layer_outputs_252], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf741, arg1065_1, buf709, arg1066_1, arg1067_1, 65536, stream=raw_stream0)
            del arg1065_1
            del arg1066_1
            del arg1067_1
            assert_size_stride(arg1072_1, (128, 512), (512, 1), 'input')
            buf742 = reinterpret_tensor(buf739, (128, 128), (128, 1), 0); del buf739  # reuse
            # Topologically Sorted Source Nodes: [layer_input_94], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf741, (128, 512), (512, 1), 0), reinterpret_tensor(arg1072_1, (512, 128), (1, 512), 0), out=buf742)
            del arg1072_1
            assert_size_stride_grouped((arg1073_1, arg1074_1, arg1075_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf743 = reinterpret_tensor(buf742, (2, 64, 128), (8192, 128, 1), 0); del buf742  # reuse
            # Topologically Sorted Source Nodes: [layer_input_94, mul_186, layer_input_95], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_3.run(buf743, arg1073_1, arg1074_1, arg1075_1, 16384, stream=raw_stream0)
            del arg1073_1
            del arg1074_1
            del arg1075_1
            assert_size_stride_grouped((arg1077_1, arg1076_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf744 = reinterpret_tensor(buf735, (128, 128), (128, 1), 0); del buf735  # reuse
            # Topologically Sorted Source Nodes: [layer_input_94, mul_186, layer_input_95, linear_348], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.view, aten.t]
            extern_kernels.addmm(arg1077_1, reinterpret_tensor(buf743, (128, 128), (128, 1), 0), reinterpret_tensor(arg1076_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf744)
            del arg1076_1
            del arg1077_1
            assert_size_stride_grouped((arg1079_1, arg1078_1), ((128, ), (128, 128)), ((1, ), (128, 1)), 'input')
            buf745 = buf713; del buf713  # reuse
            # Topologically Sorted Source Nodes: [linear_349], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg1079_1, reinterpret_tensor(buf743, (128, 128), (128, 1), 0), reinterpret_tensor(arg1078_1, (128, 128), (1, 128), 0), alpha=1, beta=1, out=buf745)
            del arg1078_1
            del arg1079_1
            assert_size_stride_grouped((arg1081_1, arg1080_1), ((128, ), (128, 512)), ((1, ), (512, 1)), 'input')
            buf746 = reinterpret_tensor(buf743, (128, 128), (128, 1), 0); del buf743  # reuse
            # Topologically Sorted Source Nodes: [linear_350], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg1081_1, reinterpret_tensor(buf741, (128, 512), (512, 1), 0), reinterpret_tensor(arg1080_1, (512, 128), (1, 512), 0), alpha=1, beta=1, out=buf746)
            del arg1080_1
            del arg1081_1
            # Topologically Sorted Source Nodes: [result, q_arange, q_indices, ge, result_1, attention_mask, batch_arange, batch_indices, kv_arange, kv_indices, getitem_7, result_2, attention_mask_1, linear_348, view_69, query_layer_23, linear_349, view_70, key_layer_23, linear_350, view_71, value_layer_23, attn_output_92], Original ATen: [aten.new_ones, aten.add, aten.unsqueeze, aten.ge, aten.bitwise_and, aten._to_copy, aten.arange, aten.index, aten.expand, aten._unsafe_view, aten.view, aten.transpose, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
            buf748 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf744, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf745, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf746, (2, 4, 64, 32), (8192, 32, 128, 1), 0), reinterpret_tensor(buf747, (2, 4, 64, 64), (4096, 0, 64, 1), 0), False, scale=0.1767766952966369)
            del buf744
            del buf745
            del buf747
            buf749 = buf748[0]
            assert_tensor_metadata(buf749, (2, 4, 64, 32), (8192, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf749, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf748
            assert_size_stride(arg1082_1, (128, 128), (128, 1), 'input')
            buf753 = buf746; del buf746  # reuse
            # Topologically Sorted Source Nodes: [transpose_95, reshape_47, layer_outputs_253], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf749, (128, 128), (128, 1), 0), reinterpret_tensor(arg1082_1, (128, 128), (1, 128), 0), out=buf753)
            del arg1082_1
            assert_size_stride(arg1068_1, (128, 512), (512, 1), 'input')
            buf754 = reinterpret_tensor(buf749, (128, 128), (128, 1), 0); del buf749  # reuse
            # Topologically Sorted Source Nodes: [layer_input_92], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf741, (128, 512), (512, 1), 0), reinterpret_tensor(arg1068_1, (512, 128), (1, 512), 0), out=buf754)
            del arg1068_1
            assert_size_stride_grouped((arg1083_1, arg1069_1, arg1070_1, arg1071_1, arg1084_1, arg1085_1), ((128, ), (128, ), (128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf755 = reinterpret_tensor(buf753, (2, 64, 128), (8192, 128, 1), 0); del buf753  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_253, layer_input_92, mul_185, layer_input_93, add_329, mul_187, layer_outputs_254], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_4.run(buf755, arg1083_1, arg1069_1, buf754, arg1070_1, arg1071_1, arg1084_1, arg1085_1, 16384, stream=raw_stream0)
            del arg1069_1
            del arg1070_1
            del arg1071_1
            del arg1083_1
            del arg1084_1
            del arg1085_1
            assert_size_stride(arg1086_1, (512, 128), (128, 1), 'input')
            buf756 = reinterpret_tensor(buf709, (128, 512), (512, 1), 0); del buf709  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_184], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf755, (128, 128), (128, 1), 0), reinterpret_tensor(arg1086_1, (128, 512), (1, 128), 0), out=buf756)
            del arg1086_1
            assert_size_stride(arg1087_1, (512, ), (1, ), 'input')
            buf757 = reinterpret_tensor(buf756, (2, 64, 512), (32768, 512, 1), 0); del buf756  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_184, hidden_states_185], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf757, arg1087_1, 65536, stream=raw_stream0)
            del arg1087_1
            assert_size_stride(arg1088_1, (128, 512), (512, 1), 'input')
            buf758 = buf754; del buf754  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_184, hidden_states_185, layer_outputs_255], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf757, (128, 512), (512, 1), 0), reinterpret_tensor(arg1088_1, (512, 128), (1, 512), 0), out=buf758)
            del arg1088_1
            assert_size_stride_grouped((arg1089_1, arg1090_1, arg1091_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf759 = reinterpret_tensor(buf758, (2, 64, 128), (8192, 128, 1), 0); del buf758  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_255, add_331, mul_188, layer_outputs_256], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf759, arg1089_1, buf755, arg1090_1, arg1091_1, 16384, stream=raw_stream0)
            del arg1089_1
            del arg1090_1
            del arg1091_1
            assert_size_stride(arg1092_1, (512, 128), (128, 1), 'input')
            buf760 = reinterpret_tensor(buf757, (128, 512), (512, 1), 0); del buf757  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_186], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf759, (128, 128), (128, 1), 0), reinterpret_tensor(arg1092_1, (128, 512), (1, 128), 0), out=buf760)
            del arg1092_1
            assert_size_stride(arg1093_1, (512, ), (1, ), 'input')
            buf761 = reinterpret_tensor(buf760, (2, 64, 512), (32768, 512, 1), 0); del buf760  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_186, hidden_states_187], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf761, arg1093_1, 65536, stream=raw_stream0)
            del arg1093_1
            assert_size_stride(arg1094_1, (128, 512), (512, 1), 'input')
            buf762 = reinterpret_tensor(buf755, (128, 128), (128, 1), 0); del buf755  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_186, hidden_states_187, layer_outputs_257], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf761, (128, 512), (512, 1), 0), reinterpret_tensor(arg1094_1, (512, 128), (1, 512), 0), out=buf762)
            del arg1094_1
            assert_size_stride_grouped((arg1095_1, arg1096_1, arg1097_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf763 = reinterpret_tensor(buf762, (2, 64, 128), (8192, 128, 1), 0); del buf762  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_257, add_333, mul_189, layer_outputs_258], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf763, arg1095_1, buf759, arg1096_1, arg1097_1, 16384, stream=raw_stream0)
            del arg1095_1
            del arg1096_1
            del arg1097_1
            assert_size_stride(arg1098_1, (512, 128), (128, 1), 'input')
            buf764 = reinterpret_tensor(buf761, (128, 512), (512, 1), 0); del buf761  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_188], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf763, (128, 128), (128, 1), 0), reinterpret_tensor(arg1098_1, (128, 512), (1, 128), 0), out=buf764)
            del arg1098_1
            assert_size_stride(arg1099_1, (512, ), (1, ), 'input')
            buf765 = reinterpret_tensor(buf764, (2, 64, 512), (32768, 512, 1), 0); del buf764  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_188, hidden_states_189], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf765, arg1099_1, 65536, stream=raw_stream0)
            del arg1099_1
            assert_size_stride(arg1100_1, (128, 512), (512, 1), 'input')
            buf766 = reinterpret_tensor(buf759, (128, 128), (128, 1), 0); del buf759  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_188, hidden_states_189, layer_outputs_259], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf765, (128, 512), (512, 1), 0), reinterpret_tensor(arg1100_1, (512, 128), (1, 512), 0), out=buf766)
            del arg1100_1
            assert_size_stride_grouped((arg1101_1, arg1102_1, arg1103_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf767 = reinterpret_tensor(buf766, (2, 64, 128), (8192, 128, 1), 0); del buf766  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_259, add_335, mul_190, layer_outputs_260], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf767, arg1101_1, buf763, arg1102_1, arg1103_1, 16384, stream=raw_stream0)
            del arg1101_1
            del arg1102_1
            del arg1103_1
            assert_size_stride(arg1104_1, (512, 128), (128, 1), 'input')
            buf768 = reinterpret_tensor(buf765, (128, 512), (512, 1), 0); del buf765  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_190], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf767, (128, 128), (128, 1), 0), reinterpret_tensor(arg1104_1, (128, 512), (1, 128), 0), out=buf768)
            del arg1104_1
            assert_size_stride(arg1105_1, (512, ), (1, ), 'input')
            buf769 = reinterpret_tensor(buf768, (2, 64, 512), (32768, 512, 1), 0); del buf768  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_190, hidden_states_191], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_relu_5.run(buf769, arg1105_1, 65536, stream=raw_stream0)
            del arg1105_1
            assert_size_stride(arg1106_1, (128, 512), (512, 1), 'input')
            buf770 = reinterpret_tensor(buf763, (128, 128), (128, 1), 0); del buf763  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_190, hidden_states_191, layer_output_46], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf769, (128, 512), (512, 1), 0), reinterpret_tensor(arg1106_1, (512, 128), (1, 512), 0), out=buf770)
            del arg1106_1
            assert_size_stride_grouped((arg1107_1, arg1108_1, arg1109_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf771 = reinterpret_tensor(buf770, (2, 64, 128), (8192, 128, 1), 0); del buf770  # reuse
            # Topologically Sorted Source Nodes: [layer_output_46, add_337, mul_191, layer_output_47], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_6.run(buf771, arg1107_1, buf767, arg1108_1, arg1109_1, 16384, stream=raw_stream0)
            del arg1107_1
            del arg1108_1
            del arg1109_1
            del buf767
            assert_size_stride(arg1110_1, (512, 128), (128, 1), 'input')
            buf772 = reinterpret_tensor(buf769, (128, 512), (512, 1), 0); del buf769  # reuse
            # Topologically Sorted Source Nodes: [layer_output_46, add_337, mul_191, layer_output_47, layer_outputs_261], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf771, (128, 128), (128, 1), 0), reinterpret_tensor(arg1110_1, (128, 512), (1, 128), 0), out=buf772)
            del arg1110_1
            del buf771
            assert_size_stride_grouped((arg1111_1, arg1112_1, arg1113_1), ((512, ), (512, ), (512, )), ((1, ), (1, ), (1, )), 'input')
            buf773 = reinterpret_tensor(buf772, (2, 64, 512), (32768, 512, 1), 0); del buf772  # reuse
            # Topologically Sorted Source Nodes: [layer_outputs_261, add_339, mul_192, layer_outputs_263], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_7.run(buf773, arg1111_1, buf741, arg1112_1, arg1113_1, 65536, stream=raw_stream0)
            del arg1111_1
            del arg1112_1
            del arg1113_1
            assert_size_stride_grouped((arg1121_1, arg1120_1), ((2, ), (2, 512)), ((1, ), (512, 1)), 'input')
            buf782 = empty_strided_cuda((2, 2), (2, 1), torch.float32)
            # Topologically Sorted Source Nodes: [first_token_tensor, seq_relationship_score], Original ATen: [aten.select, aten.t, aten.addmm]
            extern_kernels.addmm(arg1121_1, reinterpret_tensor(buf773, (2, 512), (32768, 1), 0), reinterpret_tensor(arg1120_1, (512, 2), (1, 512), 0), alpha=1, beta=1, out=buf782)
            del arg1120_1
            del arg1121_1
            assert_size_stride(arg1114_1, (512, 512), (512, 1), 'input')
            buf774 = reinterpret_tensor(buf741, (128, 512), (512, 1), 0); del buf741  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_192], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf773, (128, 512), (512, 1), 0), reinterpret_tensor(arg1114_1, (512, 512), (1, 512), 0), out=buf774)
            del arg1114_1
            del buf773
            assert_size_stride_grouped((arg1115_1, arg1116_1, arg1117_1), ((512, ), (512, ), (512, )), ((1, ), (1, ), (1, )), 'input')
            buf778 = reinterpret_tensor(buf774, (2, 64, 512), (32768, 512, 1), 0); del buf774  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_192, hidden_states_193, hidden_states_194], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_addmm_native_layer_norm_relu_8.run(buf778, arg1115_1, arg1116_1, arg1117_1, 128, 512, stream=raw_stream0)
            del arg1115_1
            del arg1116_1
            del arg1117_1
            assert_size_stride(arg1118_1, (384, 30522), (30522, 1), 'input')
            buf779 = empty_strided_cuda((512, 30522), (30528, 1), torch.float32)
            # Topologically Sorted Source Nodes: [t, cat_1], Original ATen: [aten.t, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_t_9.run(arg2_1, arg1118_1, buf779, 512, 30522, stream=raw_stream0)
            del arg1118_1
            del arg2_1
            buf780 = empty_strided_cuda((128, 30522), (30522, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_192, hidden_states_193, hidden_states_194, hidden_states_195, t, cat_1], Original ATen: [aten.addmm, aten._unsafe_view, aten.relu, aten.native_layer_norm, aten.view, aten.t, aten.cat, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf778, (128, 512), (512, 1), 0), buf779, out=buf780)
            del buf778
            del buf779
            assert_size_stride(arg1119_1, (30522, ), (1, ), 'input')
            buf781 = reinterpret_tensor(buf780, (2, 64, 30522), (1953408, 30522, 1), 0); del buf780  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_195, hidden_states_196], Original ATen: [aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_10.run(buf781, arg1119_1, 3906816, stream=raw_stream0)
            del arg1119_1
        return (buf781, buf782, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((2, 64), (64, 1), device='cuda:0', dtype=torch.int64)
    arg1_1 = rand_strided((1, 512), (512, 1), device='cuda:0', dtype=torch.int64)
    arg2_1 = rand_strided((30522, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg3_1 = rand_strided((512, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    arg4_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg5_1 = rand_strided((512, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg6_1 = rand_strided((2, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg7_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg8_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg9_1 = rand_strided((2, 64), (64, 1), device='cuda:0', dtype=torch.int64)
    arg10_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg11_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg12_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg13_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg14_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg15_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg16_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg17_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg18_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg19_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg20_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg21_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg22_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg23_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg24_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg25_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg26_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg27_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg28_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg29_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg30_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg31_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg32_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg33_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg34_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg35_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg36_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg37_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg38_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg39_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg40_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg41_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg42_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg43_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg44_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg45_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg46_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg47_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg48_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg49_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg50_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg51_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg52_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg53_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg54_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg55_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg56_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg57_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg58_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg59_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg60_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg61_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg62_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg63_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg64_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg65_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg66_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg67_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg68_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg69_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg70_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg71_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg72_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg73_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg74_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg75_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg76_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg77_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg78_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg79_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg80_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg81_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg82_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg83_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg84_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg85_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg86_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg87_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg88_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg89_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg90_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg91_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg92_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg93_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg94_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg95_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg96_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg97_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg98_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg99_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg100_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg101_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg102_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg103_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg104_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg105_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg106_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg107_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg108_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg109_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg110_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg111_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg112_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg113_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg114_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg115_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg116_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg117_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg118_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg119_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg120_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg121_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg122_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg123_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg124_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg125_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg126_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg127_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg128_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg129_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg130_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg131_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg132_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg133_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg134_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg135_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg136_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg137_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg138_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg139_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg140_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg141_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg142_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg143_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg144_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg145_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg146_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg147_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg148_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg149_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg150_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg151_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg152_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg153_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg154_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg155_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg156_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg157_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg158_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg159_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg160_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg161_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg162_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg163_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg164_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg165_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg166_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg167_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg168_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg169_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg170_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg171_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg172_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg173_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg174_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg175_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg176_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg177_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg178_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg179_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg180_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg181_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg182_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg183_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg184_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg185_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg186_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg187_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg188_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg189_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg190_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg191_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg192_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg193_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg194_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg195_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg196_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg197_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg198_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg199_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg200_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg201_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg202_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg203_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg204_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg205_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg206_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg207_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg208_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg209_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg210_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg211_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg212_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg213_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg214_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg215_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg216_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg217_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg218_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg219_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg220_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg221_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg222_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg223_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg224_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg225_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg226_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg227_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg228_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg229_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg230_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg231_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg232_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg233_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg234_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg235_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg236_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg237_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg238_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg239_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg240_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg241_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg242_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg243_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg244_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg245_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg246_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg247_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg248_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg249_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg250_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg251_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg252_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg253_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg254_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg255_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg256_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg257_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg258_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg259_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg260_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg261_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg262_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg263_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg264_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg265_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg266_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg267_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg268_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg269_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg270_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg271_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg272_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg273_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg274_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg275_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg276_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg277_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg278_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg279_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg280_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg281_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg282_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg283_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg284_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg285_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg286_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg287_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg288_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg289_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg290_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg291_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg292_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg293_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg294_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg295_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg296_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg297_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg298_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg299_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg300_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg301_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg302_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg303_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg304_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg305_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg306_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg307_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg308_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg309_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg310_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg311_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg312_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg313_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg314_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg315_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg316_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg317_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg318_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg319_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg320_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg321_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg322_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg323_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg324_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg325_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg326_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg327_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg328_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg329_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg330_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg331_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg332_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg333_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg334_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg335_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg336_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg337_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg338_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg339_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg340_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg341_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg342_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg343_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg344_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg345_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg346_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg347_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg348_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg349_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg350_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg351_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg352_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg353_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg354_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg355_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg356_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg357_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg358_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg359_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg360_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg361_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg362_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg363_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg364_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg365_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg366_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg367_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg368_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg369_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg370_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg371_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg372_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg373_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg374_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg375_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg376_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg377_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg378_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg379_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg380_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg381_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg382_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg383_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg384_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg385_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg386_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg387_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg388_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg389_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg390_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg391_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg392_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg393_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg394_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg395_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg396_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg397_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg398_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg399_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg400_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg401_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg402_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg403_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg404_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg405_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg406_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg407_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg408_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg409_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg410_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg411_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg412_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg413_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg414_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg415_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg416_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg417_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg418_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg419_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg420_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg421_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg422_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg423_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg424_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg425_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg426_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg427_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg428_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg429_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg430_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg431_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg432_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg433_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg434_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg435_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg436_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg437_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg438_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg439_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg440_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg441_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg442_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg443_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg444_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg445_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg446_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg447_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg448_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg449_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg450_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg451_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg452_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg453_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg454_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg455_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg456_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg457_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg458_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg459_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg460_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg461_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg462_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg463_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg464_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg465_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg466_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg467_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg468_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg469_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg470_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg471_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg472_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg473_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg474_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg475_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg476_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg477_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg478_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg479_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg480_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg481_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg482_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg483_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg484_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg485_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg486_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg487_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg488_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg489_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg490_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg491_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg492_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg493_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg494_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg495_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg496_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg497_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg498_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg499_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg500_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg501_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg502_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg503_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg504_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg505_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg506_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg507_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg508_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg509_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg510_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg511_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg512_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg513_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg514_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg515_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg516_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg517_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg518_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg519_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg520_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg521_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg522_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg523_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg524_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg525_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg526_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg527_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg528_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg529_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg530_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg531_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg532_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg533_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg534_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg535_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg536_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg537_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg538_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg539_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg540_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg541_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg542_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg543_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg544_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg545_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg546_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg547_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg548_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg549_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg550_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg551_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg552_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg553_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg554_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg555_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg556_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg557_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg558_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg559_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg560_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg561_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg562_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg563_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg564_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg565_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg566_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg567_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg568_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg569_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg570_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg571_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg572_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg573_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg574_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg575_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg576_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg577_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg578_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg579_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg580_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg581_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg582_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg583_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg584_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg585_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg586_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg587_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg588_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg589_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg590_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg591_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg592_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg593_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg594_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg595_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg596_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg597_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg598_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg599_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg600_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg601_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg602_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg603_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg604_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg605_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg606_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg607_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg608_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg609_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg610_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg611_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg612_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg613_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg614_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg615_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg616_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg617_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg618_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg619_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg620_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg621_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg622_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg623_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg624_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg625_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg626_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg627_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg628_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg629_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg630_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg631_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg632_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg633_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg634_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg635_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg636_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg637_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg638_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg639_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg640_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg641_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg642_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg643_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg644_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg645_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg646_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg647_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg648_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg649_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg650_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg651_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg652_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg653_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg654_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg655_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg656_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg657_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg658_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg659_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg660_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg661_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg662_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg663_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg664_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg665_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg666_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg667_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg668_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg669_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg670_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg671_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg672_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg673_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg674_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg675_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg676_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg677_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg678_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg679_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg680_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg681_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg682_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg683_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg684_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg685_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg686_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg687_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg688_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg689_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg690_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg691_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg692_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg693_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg694_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg695_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg696_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg697_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg698_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg699_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg700_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg701_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg702_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg703_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg704_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg705_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg706_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg707_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg708_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg709_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg710_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg711_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg712_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg713_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg714_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg715_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg716_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg717_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg718_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg719_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg720_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg721_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg722_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg723_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg724_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg725_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg726_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg727_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg728_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg729_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg730_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg731_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg732_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg733_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg734_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg735_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg736_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg737_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg738_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg739_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg740_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg741_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg742_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg743_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg744_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg745_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg746_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg747_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg748_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg749_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg750_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg751_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg752_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg753_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg754_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg755_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg756_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg757_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg758_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg759_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg760_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg761_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg762_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg763_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg764_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg765_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg766_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg767_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg768_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg769_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg770_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg771_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg772_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg773_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg774_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg775_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg776_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg777_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg778_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg779_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg780_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg781_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg782_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg783_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg784_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg785_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg786_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg787_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg788_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg789_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg790_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg791_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg792_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg793_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg794_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg795_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg796_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg797_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg798_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg799_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg800_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg801_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg802_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg803_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg804_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg805_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg806_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg807_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg808_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg809_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg810_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg811_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg812_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg813_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg814_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg815_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg816_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg817_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg818_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg819_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg820_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg821_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg822_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg823_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg824_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg825_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg826_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg827_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg828_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg829_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg830_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg831_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg832_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg833_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg834_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg835_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg836_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg837_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg838_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg839_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg840_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg841_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg842_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg843_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg844_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg845_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg846_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg847_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg848_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg849_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg850_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg851_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg852_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg853_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg854_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg855_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg856_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg857_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg858_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg859_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg860_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg861_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg862_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg863_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg864_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg865_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg866_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg867_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg868_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg869_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg870_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg871_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg872_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg873_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg874_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg875_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg876_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg877_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg878_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg879_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg880_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg881_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg882_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg883_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg884_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg885_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg886_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg887_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg888_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg889_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg890_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg891_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg892_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg893_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg894_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg895_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg896_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg897_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg898_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg899_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg900_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg901_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg902_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg903_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg904_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg905_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg906_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg907_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg908_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg909_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg910_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg911_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg912_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg913_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg914_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg915_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg916_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg917_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg918_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg919_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg920_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg921_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg922_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg923_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg924_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg925_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg926_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg927_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg928_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg929_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg930_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg931_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg932_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg933_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg934_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg935_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg936_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg937_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg938_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg939_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg940_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg941_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg942_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg943_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg944_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg945_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg946_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg947_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg948_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg949_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg950_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg951_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg952_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg953_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg954_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg955_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg956_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg957_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg958_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg959_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg960_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg961_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg962_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg963_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg964_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg965_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg966_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg967_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg968_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg969_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg970_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg971_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg972_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg973_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg974_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg975_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg976_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg977_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg978_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg979_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg980_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg981_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg982_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg983_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg984_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg985_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg986_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg987_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg988_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg989_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg990_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg991_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg992_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg993_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg994_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg995_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg996_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg997_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg998_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg999_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1000_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg1001_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1002_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg1003_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1004_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1005_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1006_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg1007_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1008_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg1009_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1010_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1011_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1012_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg1013_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1014_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg1015_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1016_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1017_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1018_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg1019_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1020_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1021_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1022_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg1023_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1024_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1025_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1026_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg1027_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1028_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1029_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1030_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg1031_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1032_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg1033_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1034_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg1035_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1036_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg1037_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1038_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1039_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1040_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg1041_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1042_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg1043_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1044_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1045_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1046_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg1047_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1048_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg1049_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1050_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1051_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1052_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg1053_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1054_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg1055_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1056_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1057_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1058_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg1059_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1060_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg1061_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1062_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1063_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1064_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg1065_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1066_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1067_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1068_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg1069_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1070_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1071_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1072_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg1073_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1074_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1075_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1076_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg1077_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1078_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg1079_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1080_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg1081_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1082_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg1083_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1084_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1085_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1086_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg1087_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1088_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg1089_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1090_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1091_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1092_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg1093_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1094_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg1095_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1096_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1097_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1098_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg1099_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1100_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg1101_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1102_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1103_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1104_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg1105_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1106_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg1107_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1108_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1109_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1110_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg1111_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1112_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1113_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1114_1 = rand_strided((512, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg1115_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1116_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1117_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1118_1 = rand_strided((384, 30522), (30522, 1), device='cuda:0', dtype=torch.float32)
    arg1119_1 = rand_strided((30522, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg1120_1 = rand_strided((2, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg1121_1 = rand_strided((2, ), (1, ), device='cuda:0', dtype=torch.float32)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, arg256_1, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1, arg269_1, arg270_1, arg271_1, arg272_1, arg273_1, arg274_1, arg275_1, arg276_1, arg277_1, arg278_1, arg279_1, arg280_1, arg281_1, arg282_1, arg283_1, arg284_1, arg285_1, arg286_1, arg287_1, arg288_1, arg289_1, arg290_1, arg291_1, arg292_1, arg293_1, arg294_1, arg295_1, arg296_1, arg297_1, arg298_1, arg299_1, arg300_1, arg301_1, arg302_1, arg303_1, arg304_1, arg305_1, arg306_1, arg307_1, arg308_1, arg309_1, arg310_1, arg311_1, arg312_1, arg313_1, arg314_1, arg315_1, arg316_1, arg317_1, arg318_1, arg319_1, arg320_1, arg321_1, arg322_1, arg323_1, arg324_1, arg325_1, arg326_1, arg327_1, arg328_1, arg329_1, arg330_1, arg331_1, arg332_1, arg333_1, arg334_1, arg335_1, arg336_1, arg337_1, arg338_1, arg339_1, arg340_1, arg341_1, arg342_1, arg343_1, arg344_1, arg345_1, arg346_1, arg347_1, arg348_1, arg349_1, arg350_1, arg351_1, arg352_1, arg353_1, arg354_1, arg355_1, arg356_1, arg357_1, arg358_1, arg359_1, arg360_1, arg361_1, arg362_1, arg363_1, arg364_1, arg365_1, arg366_1, arg367_1, arg368_1, arg369_1, arg370_1, arg371_1, arg372_1, arg373_1, arg374_1, arg375_1, arg376_1, arg377_1, arg378_1, arg379_1, arg380_1, arg381_1, arg382_1, arg383_1, arg384_1, arg385_1, arg386_1, arg387_1, arg388_1, arg389_1, arg390_1, arg391_1, arg392_1, arg393_1, arg394_1, arg395_1, arg396_1, arg397_1, arg398_1, arg399_1, arg400_1, arg401_1, arg402_1, arg403_1, arg404_1, arg405_1, arg406_1, arg407_1, arg408_1, arg409_1, arg410_1, arg411_1, arg412_1, arg413_1, arg414_1, arg415_1, arg416_1, arg417_1, arg418_1, arg419_1, arg420_1, arg421_1, arg422_1, arg423_1, arg424_1, arg425_1, arg426_1, arg427_1, arg428_1, arg429_1, arg430_1, arg431_1, arg432_1, arg433_1, arg434_1, arg435_1, arg436_1, arg437_1, arg438_1, arg439_1, arg440_1, arg441_1, arg442_1, arg443_1, arg444_1, arg445_1, arg446_1, arg447_1, arg448_1, arg449_1, arg450_1, arg451_1, arg452_1, arg453_1, arg454_1, arg455_1, arg456_1, arg457_1, arg458_1, arg459_1, arg460_1, arg461_1, arg462_1, arg463_1, arg464_1, arg465_1, arg466_1, arg467_1, arg468_1, arg469_1, arg470_1, arg471_1, arg472_1, arg473_1, arg474_1, arg475_1, arg476_1, arg477_1, arg478_1, arg479_1, arg480_1, arg481_1, arg482_1, arg483_1, arg484_1, arg485_1, arg486_1, arg487_1, arg488_1, arg489_1, arg490_1, arg491_1, arg492_1, arg493_1, arg494_1, arg495_1, arg496_1, arg497_1, arg498_1, arg499_1, arg500_1, arg501_1, arg502_1, arg503_1, arg504_1, arg505_1, arg506_1, arg507_1, arg508_1, arg509_1, arg510_1, arg511_1, arg512_1, arg513_1, arg514_1, arg515_1, arg516_1, arg517_1, arg518_1, arg519_1, arg520_1, arg521_1, arg522_1, arg523_1, arg524_1, arg525_1, arg526_1, arg527_1, arg528_1, arg529_1, arg530_1, arg531_1, arg532_1, arg533_1, arg534_1, arg535_1, arg536_1, arg537_1, arg538_1, arg539_1, arg540_1, arg541_1, arg542_1, arg543_1, arg544_1, arg545_1, arg546_1, arg547_1, arg548_1, arg549_1, arg550_1, arg551_1, arg552_1, arg553_1, arg554_1, arg555_1, arg556_1, arg557_1, arg558_1, arg559_1, arg560_1, arg561_1, arg562_1, arg563_1, arg564_1, arg565_1, arg566_1, arg567_1, arg568_1, arg569_1, arg570_1, arg571_1, arg572_1, arg573_1, arg574_1, arg575_1, arg576_1, arg577_1, arg578_1, arg579_1, arg580_1, arg581_1, arg582_1, arg583_1, arg584_1, arg585_1, arg586_1, arg587_1, arg588_1, arg589_1, arg590_1, arg591_1, arg592_1, arg593_1, arg594_1, arg595_1, arg596_1, arg597_1, arg598_1, arg599_1, arg600_1, arg601_1, arg602_1, arg603_1, arg604_1, arg605_1, arg606_1, arg607_1, arg608_1, arg609_1, arg610_1, arg611_1, arg612_1, arg613_1, arg614_1, arg615_1, arg616_1, arg617_1, arg618_1, arg619_1, arg620_1, arg621_1, arg622_1, arg623_1, arg624_1, arg625_1, arg626_1, arg627_1, arg628_1, arg629_1, arg630_1, arg631_1, arg632_1, arg633_1, arg634_1, arg635_1, arg636_1, arg637_1, arg638_1, arg639_1, arg640_1, arg641_1, arg642_1, arg643_1, arg644_1, arg645_1, arg646_1, arg647_1, arg648_1, arg649_1, arg650_1, arg651_1, arg652_1, arg653_1, arg654_1, arg655_1, arg656_1, arg657_1, arg658_1, arg659_1, arg660_1, arg661_1, arg662_1, arg663_1, arg664_1, arg665_1, arg666_1, arg667_1, arg668_1, arg669_1, arg670_1, arg671_1, arg672_1, arg673_1, arg674_1, arg675_1, arg676_1, arg677_1, arg678_1, arg679_1, arg680_1, arg681_1, arg682_1, arg683_1, arg684_1, arg685_1, arg686_1, arg687_1, arg688_1, arg689_1, arg690_1, arg691_1, arg692_1, arg693_1, arg694_1, arg695_1, arg696_1, arg697_1, arg698_1, arg699_1, arg700_1, arg701_1, arg702_1, arg703_1, arg704_1, arg705_1, arg706_1, arg707_1, arg708_1, arg709_1, arg710_1, arg711_1, arg712_1, arg713_1, arg714_1, arg715_1, arg716_1, arg717_1, arg718_1, arg719_1, arg720_1, arg721_1, arg722_1, arg723_1, arg724_1, arg725_1, arg726_1, arg727_1, arg728_1, arg729_1, arg730_1, arg731_1, arg732_1, arg733_1, arg734_1, arg735_1, arg736_1, arg737_1, arg738_1, arg739_1, arg740_1, arg741_1, arg742_1, arg743_1, arg744_1, arg745_1, arg746_1, arg747_1, arg748_1, arg749_1, arg750_1, arg751_1, arg752_1, arg753_1, arg754_1, arg755_1, arg756_1, arg757_1, arg758_1, arg759_1, arg760_1, arg761_1, arg762_1, arg763_1, arg764_1, arg765_1, arg766_1, arg767_1, arg768_1, arg769_1, arg770_1, arg771_1, arg772_1, arg773_1, arg774_1, arg775_1, arg776_1, arg777_1, arg778_1, arg779_1, arg780_1, arg781_1, arg782_1, arg783_1, arg784_1, arg785_1, arg786_1, arg787_1, arg788_1, arg789_1, arg790_1, arg791_1, arg792_1, arg793_1, arg794_1, arg795_1, arg796_1, arg797_1, arg798_1, arg799_1, arg800_1, arg801_1, arg802_1, arg803_1, arg804_1, arg805_1, arg806_1, arg807_1, arg808_1, arg809_1, arg810_1, arg811_1, arg812_1, arg813_1, arg814_1, arg815_1, arg816_1, arg817_1, arg818_1, arg819_1, arg820_1, arg821_1, arg822_1, arg823_1, arg824_1, arg825_1, arg826_1, arg827_1, arg828_1, arg829_1, arg830_1, arg831_1, arg832_1, arg833_1, arg834_1, arg835_1, arg836_1, arg837_1, arg838_1, arg839_1, arg840_1, arg841_1, arg842_1, arg843_1, arg844_1, arg845_1, arg846_1, arg847_1, arg848_1, arg849_1, arg850_1, arg851_1, arg852_1, arg853_1, arg854_1, arg855_1, arg856_1, arg857_1, arg858_1, arg859_1, arg860_1, arg861_1, arg862_1, arg863_1, arg864_1, arg865_1, arg866_1, arg867_1, arg868_1, arg869_1, arg870_1, arg871_1, arg872_1, arg873_1, arg874_1, arg875_1, arg876_1, arg877_1, arg878_1, arg879_1, arg880_1, arg881_1, arg882_1, arg883_1, arg884_1, arg885_1, arg886_1, arg887_1, arg888_1, arg889_1, arg890_1, arg891_1, arg892_1, arg893_1, arg894_1, arg895_1, arg896_1, arg897_1, arg898_1, arg899_1, arg900_1, arg901_1, arg902_1, arg903_1, arg904_1, arg905_1, arg906_1, arg907_1, arg908_1, arg909_1, arg910_1, arg911_1, arg912_1, arg913_1, arg914_1, arg915_1, arg916_1, arg917_1, arg918_1, arg919_1, arg920_1, arg921_1, arg922_1, arg923_1, arg924_1, arg925_1, arg926_1, arg927_1, arg928_1, arg929_1, arg930_1, arg931_1, arg932_1, arg933_1, arg934_1, arg935_1, arg936_1, arg937_1, arg938_1, arg939_1, arg940_1, arg941_1, arg942_1, arg943_1, arg944_1, arg945_1, arg946_1, arg947_1, arg948_1, arg949_1, arg950_1, arg951_1, arg952_1, arg953_1, arg954_1, arg955_1, arg956_1, arg957_1, arg958_1, arg959_1, arg960_1, arg961_1, arg962_1, arg963_1, arg964_1, arg965_1, arg966_1, arg967_1, arg968_1, arg969_1, arg970_1, arg971_1, arg972_1, arg973_1, arg974_1, arg975_1, arg976_1, arg977_1, arg978_1, arg979_1, arg980_1, arg981_1, arg982_1, arg983_1, arg984_1, arg985_1, arg986_1, arg987_1, arg988_1, arg989_1, arg990_1, arg991_1, arg992_1, arg993_1, arg994_1, arg995_1, arg996_1, arg997_1, arg998_1, arg999_1, arg1000_1, arg1001_1, arg1002_1, arg1003_1, arg1004_1, arg1005_1, arg1006_1, arg1007_1, arg1008_1, arg1009_1, arg1010_1, arg1011_1, arg1012_1, arg1013_1, arg1014_1, arg1015_1, arg1016_1, arg1017_1, arg1018_1, arg1019_1, arg1020_1, arg1021_1, arg1022_1, arg1023_1, arg1024_1, arg1025_1, arg1026_1, arg1027_1, arg1028_1, arg1029_1, arg1030_1, arg1031_1, arg1032_1, arg1033_1, arg1034_1, arg1035_1, arg1036_1, arg1037_1, arg1038_1, arg1039_1, arg1040_1, arg1041_1, arg1042_1, arg1043_1, arg1044_1, arg1045_1, arg1046_1, arg1047_1, arg1048_1, arg1049_1, arg1050_1, arg1051_1, arg1052_1, arg1053_1, arg1054_1, arg1055_1, arg1056_1, arg1057_1, arg1058_1, arg1059_1, arg1060_1, arg1061_1, arg1062_1, arg1063_1, arg1064_1, arg1065_1, arg1066_1, arg1067_1, arg1068_1, arg1069_1, arg1070_1, arg1071_1, arg1072_1, arg1073_1, arg1074_1, arg1075_1, arg1076_1, arg1077_1, arg1078_1, arg1079_1, arg1080_1, arg1081_1, arg1082_1, arg1083_1, arg1084_1, arg1085_1, arg1086_1, arg1087_1, arg1088_1, arg1089_1, arg1090_1, arg1091_1, arg1092_1, arg1093_1, arg1094_1, arg1095_1, arg1096_1, arg1097_1, arg1098_1, arg1099_1, arg1100_1, arg1101_1, arg1102_1, arg1103_1, arg1104_1, arg1105_1, arg1106_1, arg1107_1, arg1108_1, arg1109_1, arg1110_1, arg1111_1, arg1112_1, arg1113_1, arg1114_1, arg1115_1, arg1116_1, arg1117_1, arg1118_1, arg1119_1, arg1120_1, arg1121_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))

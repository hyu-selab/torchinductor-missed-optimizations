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
_frozen_param0 = None  # device(type='cuda', index=0) torch.float32 (32128, 512) (512, 1) 7ca28f079610
_frozen_param1 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7ca28f07ab70
_frozen_param5 = None  # device(type='cuda', index=0) torch.float32 (32, 8) (8, 1) 7ca28f07ad50
_frozen_param7 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7ca28f07ac90
_frozen_param10 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7ca28f07aa50
_frozen_param15 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7ca28f07a870
_frozen_param18 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7ca28f07a750
_frozen_param23 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7ca28f07a6f0
_frozen_param26 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7ca2a24661b0
_frozen_param31 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7ca28f078e90
_frozen_param34 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7ca28f079070
_frozen_param39 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7ca28f079190
_frozen_param42 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7ca28f079370
_frozen_param47 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7ca28f079490
_frozen_param50 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7ca28f0795b0
_frozen_param51 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7ca28f079730
_frozen_param55 = None  # device(type='cuda', index=0) torch.float32 (32, 8) (8, 1) 7ca28f079670
_frozen_param57 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7ca28f0798b0
_frozen_param62 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7ca28f079970
_frozen_param65 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7ca28f079c10
_frozen_param70 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7ca28e6d2c30
_frozen_param75 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7ca28e6d2db0
_frozen_param78 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7ca28e6d30b0
_frozen_param83 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7ca28e6d3230
_frozen_param88 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7ca28e6d3650
_frozen_param91 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7ca28e6d3a10
_frozen_param96 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7ca28e6d39b0
_frozen_param101 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7ca28e6d3dd0
_frozen_param104 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7ca28e6d34d0
_frozen_param109 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7ca28e6d3470
_frozen_param114 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7ca28e6d3fb0
_frozen_param117 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7ca28f07af90
_frozen_param122 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7ca28f07b0b0
_frozen_param127 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7ca28f07b230
_frozen_param130 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7ca28f07b3b0
_frozen_param227 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 7ca015d16ad0
_frozen_param134 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7ca271a52d50
_frozen_param135 = None  # device(type='cuda', index=0) torch.float32 (512, 2048) (1, 512) 7ca271a52e50
_frozen_param136 = None  # device(type='cuda', index=0) torch.float32 (2048, 512) (1, 2048) 7ca271a52ed0
_frozen_param228 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 7ca271ab9950
_frozen_param140 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7ca271a52c50
_frozen_param141 = None  # device(type='cuda', index=0) torch.float32 (512, 2048) (1, 512) 7ca271a530d0
_frozen_param142 = None  # device(type='cuda', index=0) torch.float32 (2048, 512) (1, 2048) 7ca271a53150
_frozen_param229 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 7ca2723bc050
_frozen_param146 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7ca05c4fc6d0
_frozen_param147 = None  # device(type='cuda', index=0) torch.float32 (512, 2048) (1, 512) 7ca271a53050
_frozen_param148 = None  # device(type='cuda', index=0) torch.float32 (2048, 512) (1, 2048) 7ca271a533d0
_frozen_param230 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 7ca015d617d0
_frozen_param152 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7ca271a53350
_frozen_param153 = None  # device(type='cuda', index=0) torch.float32 (512, 2048) (1, 512) 7ca271a53650
_frozen_param154 = None  # device(type='cuda', index=0) torch.float32 (2048, 512) (1, 2048) 7ca271a536d0
_frozen_param231 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 7ca015d63cd0
_frozen_param158 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7ca271a535d0
_frozen_param159 = None  # device(type='cuda', index=0) torch.float32 (512, 2048) (1, 512) 7ca271a53950
_frozen_param160 = None  # device(type='cuda', index=0) torch.float32 (2048, 512) (1, 2048) 7ca271a539d0
_frozen_param232 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 7ca015d7c1d0
_frozen_param164 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7ca271a538d0
_frozen_param165 = None  # device(type='cuda', index=0) torch.float32 (512, 2048) (1, 512) 7ca271a53c50
_frozen_param166 = None  # device(type='cuda', index=0) torch.float32 (2048, 512) (1, 2048) 7ca271a53cd0
_frozen_param233 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 7ca015d7c0d0
_frozen_param170 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7ca271a53ed0
_frozen_param171 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7ca271a53f50
_frozen_param174 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7ca0380d4150
_frozen_param175 = None  # device(type='cuda', index=0) torch.float32 (512, 2048) (1, 512) 7ca0380d41d0
_frozen_param176 = None  # device(type='cuda', index=0) torch.float32 (2048, 512) (1, 2048) 7ca0380d4250
_frozen_param234 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 7ca015d7c2d0
_frozen_param180 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7ca271a53bd0
_frozen_param181 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7ca0380d44d0
_frozen_param184 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7ca0380d4450
_frozen_param185 = None  # device(type='cuda', index=0) torch.float32 (512, 2048) (1, 512) 7ca0380d46d0
_frozen_param186 = None  # device(type='cuda', index=0) torch.float32 (2048, 512) (1, 2048) 7ca0380d4750
_frozen_param235 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 7ca015d7c350
_frozen_param190 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7ca0380d4650
_frozen_param191 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7ca0380d49d0
_frozen_param194 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7ca0380d4950
_frozen_param195 = None  # device(type='cuda', index=0) torch.float32 (512, 2048) (1, 512) 7ca0380d4bd0
_frozen_param196 = None  # device(type='cuda', index=0) torch.float32 (2048, 512) (1, 2048) 7ca0380d4c50
_frozen_param236 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 7ca015d7c3d0
_frozen_param200 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7ca0380d4b50
_frozen_param201 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7ca0380d4ed0
_frozen_param204 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7ca0380d4e50
_frozen_param205 = None  # device(type='cuda', index=0) torch.float32 (512, 2048) (1, 512) 7ca0380d50d0
_frozen_param206 = None  # device(type='cuda', index=0) torch.float32 (2048, 512) (1, 2048) 7ca0380d5150
_frozen_param237 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 7ca015d7c450
_frozen_param210 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7ca0380d5050
_frozen_param211 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7ca0380d53d0
_frozen_param238 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 7ca015d7c4d0
_frozen_param239 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 7ca015d7c550
_frozen_param214 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7ca0380d5350
_frozen_param215 = None  # device(type='cuda', index=0) torch.float32 (512, 2048) (1, 512) 7ca0380d55d0
_frozen_param216 = None  # device(type='cuda', index=0) torch.float32 (2048, 512) (1, 2048) 7ca0380d5650
_frozen_param240 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 7ca015d7c5d0
_frozen_param220 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7ca0380d5550
_frozen_param221 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7ca0380d58d0
_frozen_param241 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 7ca015d7c650
_frozen_param242 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 7ca015d7c6d0
_frozen_param224 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7ca0380d5850
_frozen_param225 = None  # device(type='cuda', index=0) torch.float32 (512, 2048) (1, 512) 7ca0380d5ad0
_frozen_param226 = None  # device(type='cuda', index=0) torch.float32 (2048, 512) (1, 2048) 7ca0380d5b50


# kernel path: /workspace/work/survey/cache/vj/cvjh2stiflal5vdzdg7ozjiji3srsvonpguxshuk2q5kcthbdjom.py
# Topologically Sorted Source Nodes: [linear, view, query_states, linear_1, view_1, key_states, linear_2, view_2, value_states, arange, memory_position, context_position, relative_position, gt, to_1, relative_buckets, relative_position_1, is_small, float_1, truediv, log, truediv_1, mul_3, to_2, relative_position_if_large, full_like, relative_position_if_large_1, where, relative_buckets_1, values, permute, values_1, attention_mask, attn_output, linear_6, view_3, query_states_1, linear_7, view_4, key_states_1, linear_8, view_5, value_states_1, attn_output_5, linear_12, view_6, query_states_2, linear_13, view_7, key_states_2, linear_14, view_8, value_states_2, attn_output_10, linear_18, view_9, query_states_3, linear_19, view_10, key_states_3, linear_20, view_11, value_states_3, attn_output_15, linear_24, view_12, query_states_4, linear_25, view_13, key_states_4, linear_26, view_14, value_states_4, attn_output_20, linear_30, view_15, query_states_5, linear_31, view_16, key_states_5, linear_32, view_17, value_states_5, attn_output_25], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.arange, aten.unsqueeze, aten.add, aten.sub, aten.gt, aten._to_copy, aten.abs, aten.lt, aten.div, aten.log, aten.mul, aten.full_like, aten.minimum, aten.where, aten.embedding, aten.permute, aten.clone, aten.expand, aten._scaled_dot_product_efficient_attention]
# Source node to ATen node mapping:
#   arange => iota
#   attention_mask => clone
#   attn_output => _scaled_dot_product_efficient_attention, expand
#   attn_output_10 => _scaled_dot_product_efficient_attention_2
#   attn_output_15 => _scaled_dot_product_efficient_attention_3
#   attn_output_20 => _scaled_dot_product_efficient_attention_4
#   attn_output_25 => _scaled_dot_product_efficient_attention_5
#   attn_output_5 => _scaled_dot_product_efficient_attention_1
#   context_position => unsqueeze
#   float_1 => convert_element_type_1
#   full_like => full_default
#   gt => gt
#   is_small => lt
#   key_states => permute_3
#   key_states_1 => permute_14
#   key_states_2 => permute_24
#   key_states_3 => permute_34
#   key_states_4 => permute_44
#   key_states_5 => permute_54
#   linear => view_1
#   linear_1 => view_4
#   linear_12 => view_47
#   linear_13 => view_50
#   linear_14 => view_53
#   linear_18 => view_70
#   linear_19 => view_73
#   linear_2 => view_7
#   linear_20 => view_76
#   linear_24 => view_93
#   linear_25 => view_96
#   linear_26 => view_99
#   linear_30 => view_116
#   linear_31 => view_119
#   linear_32 => view_122
#   linear_6 => view_24
#   linear_7 => view_27
#   linear_8 => view_30
#   log => log
#   memory_position => unsqueeze_1
#   mul_3 => mul_3
#   permute => permute_6
#   query_states => permute_1
#   query_states_1 => permute_12
#   query_states_2 => permute_22
#   query_states_3 => permute_32
#   query_states_4 => permute_42
#   query_states_5 => permute_52
#   relative_buckets => mul_2
#   relative_buckets_1 => add_4
#   relative_position => sub
#   relative_position_1 => abs_1
#   relative_position_if_large => add_3
#   relative_position_if_large_1 => minimum
#   to_1 => convert_element_type
#   to_2 => convert_element_type_2
#   truediv => div
#   truediv_1 => div_1
#   value_states => permute_5
#   value_states_1 => permute_16
#   value_states_2 => permute_26
#   value_states_3 => permute_36
#   value_states_4 => permute_46
#   value_states_5 => permute_56
#   values => embedding_1
#   values_1 => unsqueeze_2
#   view => view_2
#   view_1 => view_5
#   view_10 => view_74
#   view_11 => view_77
#   view_12 => view_94
#   view_13 => view_97
#   view_14 => view_100
#   view_15 => view_117
#   view_16 => view_120
#   view_17 => view_123
#   view_2 => view_8
#   view_3 => view_25
#   view_4 => view_28
#   view_5 => view_31
#   view_6 => view_48
#   view_7 => view_51
#   view_8 => view_54
#   view_9 => view_71
#   where => where
# Graph fragment:
#   %_frozen_param5 : Tensor "f32[32, 8][8, 1]cuda:0" = PlaceHolder[target=_frozen_param5]
#   %split_with_sizes_default_15 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%mm_default_15, [512, 512, 512], 1), kwargs = {})
#   %view_1 : Tensor "f32[2, 32, 512][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_115, [2, 32, 512]), kwargs = {})
#   %view_2 : Tensor "f32[2, 32, 8, 64][49152, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_1, [2, 32, -1, 64]), kwargs = {})
#   %permute_1 : Tensor "f32[2, 8, 32, 64][49152, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_2, [0, 2, 1, 3]), kwargs = {})
#   %view_4 : Tensor "f32[2, 32, 512][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_116, [2, 32, 512]), kwargs = {})
#   %view_5 : Tensor "f32[2, 32, 8, 64][49152, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_4, [2, 32, -1, 64]), kwargs = {})
#   %permute_3 : Tensor "f32[2, 8, 32, 64][49152, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_5, [0, 2, 1, 3]), kwargs = {})
#   %view_7 : Tensor "f32[2, 32, 512][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_114, [2, 32, 512]), kwargs = {})
#   %view_8 : Tensor "f32[2, 32, 8, 64][49152, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_7, [2, 32, -1, 64]), kwargs = {})
#   %permute_5 : Tensor "f32[2, 8, 32, 64][49152, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_8, [0, 2, 1, 3]), kwargs = {})
#   %iota : Tensor "i64[32][1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.iota.default](args = (32,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze_1 : Tensor "i64[1, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota, 0), kwargs = {})
#   %unsqueeze : Tensor "i64[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota, 1), kwargs = {})
#   %sub : Tensor "i64[32, 32][32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%unsqueeze_1, %unsqueeze), kwargs = {})
#   %gt : Tensor "b8[32, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%sub, 0), kwargs = {})
#   %convert_element_type : Tensor "i64[32, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%gt, torch.int64), kwargs = {})
#   %mul_2 : Tensor "i64[32, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type, 16), kwargs = {})
#   %abs_1 : Tensor "i64[32, 32][32, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.abs.default](args = (%sub,), kwargs = {})
#   %lt : Tensor "b8[32, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%abs_1, 8), kwargs = {})
#   %convert_element_type_1 : Tensor "f32[32, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%abs_1, torch.float32), kwargs = {})
#   %div : Tensor "f32[32, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convert_element_type_1, 8), kwargs = {})
#   %log : Tensor "f32[32, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.log.default](args = (%div,), kwargs = {})
#   %div_1 : Tensor "f32[32, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%log, 2.772588722239781), kwargs = {})
#   %mul_3 : Tensor "f32[32, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_1, 8), kwargs = {})
#   %convert_element_type_2 : Tensor "i64[32, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_3, torch.int64), kwargs = {})
#   %add_3 : Tensor "i64[32, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_2, 8), kwargs = {})
#   %full_default : Tensor "i64[32, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([32, 32], 15), kwargs = {dtype: torch.int64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %minimum : Tensor "i64[32, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.minimum.default](args = (%add_3, %full_default), kwargs = {})
#   %where : Tensor "i64[32, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%lt, %abs_1, %minimum), kwargs = {})
#   %add_4 : Tensor "i64[32, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_2, %where), kwargs = {})
#   %embedding_1 : Tensor "f32[32, 32, 8][256, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%arg5_1, %add_4), kwargs = {})
#   %permute_6 : Tensor "f32[8, 32, 32][1, 256, 8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%embedding_1, [2, 0, 1]), kwargs = {})
#   %unsqueeze_2 : Tensor "f32[1, 8, 32, 32][8, 1, 256, 8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%permute_6, 0), kwargs = {})
#   %clone : Tensor "f32[1, 8, 32, 32][8192, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%unsqueeze_2,), kwargs = {memory_format: torch.contiguous_format})
#   %expand : Tensor "f32[2, 8, 32, 32][0, 1024, 32, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.expand.default](args = (%clone, [2, 8, 32, 32]), kwargs = {})
#   %_scaled_dot_product_efficient_attention : [num_users=1] = call_function[target=torch.ops.aten._scaled_dot_product_efficient_attention.default](args = (%permute_1, %permute_3, %permute_5, %expand, False), kwargs = {scale: 1.0})
#   %split_with_sizes_default_14 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%mm_default_14, [512, 512, 512], 1), kwargs = {})
#   %view_24 : Tensor "f32[2, 32, 512][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_112, [2, 32, 512]), kwargs = {})
#   %view_25 : Tensor "f32[2, 32, 8, 64][49152, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_24, [2, 32, -1, 64]), kwargs = {})
#   %permute_12 : Tensor "f32[2, 8, 32, 64][49152, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_25, [0, 2, 1, 3]), kwargs = {})
#   %view_27 : Tensor "f32[2, 32, 512][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_113, [2, 32, 512]), kwargs = {})
#   %view_28 : Tensor "f32[2, 32, 8, 64][49152, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_27, [2, 32, -1, 64]), kwargs = {})
#   %permute_14 : Tensor "f32[2, 8, 32, 64][49152, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_28, [0, 2, 1, 3]), kwargs = {})
#   %view_30 : Tensor "f32[2, 32, 512][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_111, [2, 32, 512]), kwargs = {})
#   %view_31 : Tensor "f32[2, 32, 8, 64][49152, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_30, [2, 32, -1, 64]), kwargs = {})
#   %permute_16 : Tensor "f32[2, 8, 32, 64][49152, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_31, [0, 2, 1, 3]), kwargs = {})
#   %_scaled_dot_product_efficient_attention_1 : [num_users=1] = call_function[target=torch.ops.aten._scaled_dot_product_efficient_attention.default](args = (%permute_12, %permute_14, %permute_16, %expand, False), kwargs = {scale: 1.0})
#   %split_with_sizes_default_13 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%mm_default_13, [512, 512, 512], 1), kwargs = {})
#   %view_47 : Tensor "f32[2, 32, 512][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_109, [2, 32, 512]), kwargs = {})
#   %view_48 : Tensor "f32[2, 32, 8, 64][49152, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_47, [2, 32, -1, 64]), kwargs = {})
#   %permute_22 : Tensor "f32[2, 8, 32, 64][49152, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_48, [0, 2, 1, 3]), kwargs = {})
#   %view_50 : Tensor "f32[2, 32, 512][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_110, [2, 32, 512]), kwargs = {})
#   %view_51 : Tensor "f32[2, 32, 8, 64][49152, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_50, [2, 32, -1, 64]), kwargs = {})
#   %permute_24 : Tensor "f32[2, 8, 32, 64][49152, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_51, [0, 2, 1, 3]), kwargs = {})
#   %view_53 : Tensor "f32[2, 32, 512][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_108, [2, 32, 512]), kwargs = {})
#   %view_54 : Tensor "f32[2, 32, 8, 64][49152, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_53, [2, 32, -1, 64]), kwargs = {})
#   %permute_26 : Tensor "f32[2, 8, 32, 64][49152, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_54, [0, 2, 1, 3]), kwargs = {})
#   %_scaled_dot_product_efficient_attention_2 : [num_users=1] = call_function[target=torch.ops.aten._scaled_dot_product_efficient_attention.default](args = (%permute_22, %permute_24, %permute_26, %expand, False), kwargs = {scale: 1.0})
#   %split_with_sizes_default_12 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%mm_default_12, [512, 512, 512], 1), kwargs = {})
#   %view_70 : Tensor "f32[2, 32, 512][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_106, [2, 32, 512]), kwargs = {})
#   %view_71 : Tensor "f32[2, 32, 8, 64][49152, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_70, [2, 32, -1, 64]), kwargs = {})
#   %permute_32 : Tensor "f32[2, 8, 32, 64][49152, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_71, [0, 2, 1, 3]), kwargs = {})
#   %view_73 : Tensor "f32[2, 32, 512][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_107, [2, 32, 512]), kwargs = {})
#   %view_74 : Tensor "f32[2, 32, 8, 64][49152, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_73, [2, 32, -1, 64]), kwargs = {})
#   %permute_34 : Tensor "f32[2, 8, 32, 64][49152, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_74, [0, 2, 1, 3]), kwargs = {})
#   %view_76 : Tensor "f32[2, 32, 512][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_105, [2, 32, 512]), kwargs = {})
#   %view_77 : Tensor "f32[2, 32, 8, 64][49152, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_76, [2, 32, -1, 64]), kwargs = {})
#   %permute_36 : Tensor "f32[2, 8, 32, 64][49152, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_77, [0, 2, 1, 3]), kwargs = {})
#   %_scaled_dot_product_efficient_attention_3 : [num_users=1] = call_function[target=torch.ops.aten._scaled_dot_product_efficient_attention.default](args = (%permute_32, %permute_34, %permute_36, %expand, False), kwargs = {scale: 1.0})
#   %split_with_sizes_default_11 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%mm_default_11, [512, 512, 512], 1), kwargs = {})
#   %view_93 : Tensor "f32[2, 32, 512][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_103, [2, 32, 512]), kwargs = {})
#   %view_94 : Tensor "f32[2, 32, 8, 64][49152, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_93, [2, 32, -1, 64]), kwargs = {})
#   %permute_42 : Tensor "f32[2, 8, 32, 64][49152, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_94, [0, 2, 1, 3]), kwargs = {})
#   %view_96 : Tensor "f32[2, 32, 512][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_104, [2, 32, 512]), kwargs = {})
#   %view_97 : Tensor "f32[2, 32, 8, 64][49152, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_96, [2, 32, -1, 64]), kwargs = {})
#   %permute_44 : Tensor "f32[2, 8, 32, 64][49152, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_97, [0, 2, 1, 3]), kwargs = {})
#   %view_99 : Tensor "f32[2, 32, 512][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_102, [2, 32, 512]), kwargs = {})
#   %view_100 : Tensor "f32[2, 32, 8, 64][49152, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_99, [2, 32, -1, 64]), kwargs = {})
#   %permute_46 : Tensor "f32[2, 8, 32, 64][49152, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_100, [0, 2, 1, 3]), kwargs = {})
#   %_scaled_dot_product_efficient_attention_4 : [num_users=1] = call_function[target=torch.ops.aten._scaled_dot_product_efficient_attention.default](args = (%permute_42, %permute_44, %permute_46, %expand, False), kwargs = {scale: 1.0})
#   %split_with_sizes_default_10 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%mm_default_10, [512, 512, 512], 1), kwargs = {})
#   %view_116 : Tensor "f32[2, 32, 512][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_100, [2, 32, 512]), kwargs = {})
#   %view_117 : Tensor "f32[2, 32, 8, 64][49152, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_116, [2, 32, -1, 64]), kwargs = {})
#   %permute_52 : Tensor "f32[2, 8, 32, 64][49152, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_117, [0, 2, 1, 3]), kwargs = {})
#   %view_119 : Tensor "f32[2, 32, 512][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_101, [2, 32, 512]), kwargs = {})
#   %view_120 : Tensor "f32[2, 32, 8, 64][49152, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_119, [2, 32, -1, 64]), kwargs = {})
#   %permute_54 : Tensor "f32[2, 8, 32, 64][49152, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_120, [0, 2, 1, 3]), kwargs = {})
#   %view_122 : Tensor "f32[2, 32, 512][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_99, [2, 32, 512]), kwargs = {})
#   %view_123 : Tensor "f32[2, 32, 8, 64][49152, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_122, [2, 32, -1, 64]), kwargs = {})
#   %permute_56 : Tensor "f32[2, 8, 32, 64][49152, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_123, [0, 2, 1, 3]), kwargs = {})
#   %_scaled_dot_product_efficient_attention_5 : [num_users=1] = call_function[target=torch.ops.aten._scaled_dot_product_efficient_attention.default](args = (%permute_52, %permute_54, %permute_56, %expand, False), kwargs = {scale: 1.0})
#   return %buf3,%buf19,%buf34,%buf49,%buf64,%buf79
triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_abs_add_arange_clone_div_embedding_expand_full_like_gt_log_lt_minimum_mul_permute_split_with_sizes_sub_transpose_unsqueeze_view_where_0 = async_compile.triton('triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_abs_add_arange_clone_div_embedding_expand_full_like_gt_log_lt_minimum_mul_permute_split_with_sizes_sub_transpose_unsqueeze_view_where_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'out_ptr3': '*fp32', 'out_ptr4': '*fp32', 'out_ptr5': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_abs_add_arange_clone_div_embedding_expand_full_like_gt_log_lt_minimum_mul_permute_split_with_sizes_sub_transpose_unsqueeze_view_where_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 6, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 393216}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_abs_add_arange_clone_div_embedding_expand_full_like_gt_log_lt_minimum_mul_permute_split_with_sizes_sub_transpose_unsqueeze_view_where_0(in_ptr0, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, out_ptr5, xnumel, XBLOCK : tl.constexpr):
    xnumel = 8192
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 32)
    x1 = ((xindex // 32) % 32)
    x2 = xindex // 1024
    x4 = xindex
    tmp0 = (x0 + ((-1)*x1)).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 > tmp1
    tmp3 = tmp2.to(tl.int64)
    tmp4 = tl.full([1], 16, tl.int64)
    tmp5 = tmp3 * tmp4
    tmp6 = (tl_math.abs(x0 + ((-1)*x1))).to(tl.int32)
    tmp7 = tl.full([1], 8, tl.int64)
    tmp8 = tmp6 < tmp7
    tmp9 = (tl_math.abs(x0 + ((-1)*x1))).to(tl.float32)
    tmp10 = tl.full([1], 0.125, tl.float32)
    tmp11 = tmp9 * tmp10
    tmp12 = tl_math.log(tmp11)
    tmp13 = tl.full([1], 0.36067376022224085, tl.float32)
    tmp14 = tmp12 * tmp13
    tmp15 = tl.full([1], 8.0, tl.float32)
    tmp16 = tmp14 * tmp15
    tmp17 = tmp16.to(tl.int64)
    tmp18 = tmp17 + tmp7
    tmp19 = tl.full([1], 15, tl.int64)
    tmp20 = tl.minimum(tmp18, tmp19, tl.PropagateNan.ALL)
    tmp21 = tl.where(tmp8, tmp6, tmp20)
    tmp22 = tmp5 + tmp21
    tl.device_assert((0 <= tmp22) & (tmp22 < 32), "index out of bounds: 0 <= tmp22 < 32")
    tmp24 = tl.load(in_ptr0 + (x2 + 8*tmp22), None, eviction_policy='evict_last')
    tl.store(out_ptr0 + (x4), tmp24, None)
    tl.store(out_ptr1 + (x4), tmp24, None)
    tl.store(out_ptr2 + (x4), tmp24, None)
    tl.store(out_ptr3 + (x4), tmp24, None)
    tl.store(out_ptr4 + (x4), tmp24, None)
    tl.store(out_ptr5 + (x4), tmp24, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/bp/cbpjdjfrzwy6otultvovnqv2b3zbxfab57xd7zytupwbxzhn75k6.py
# Topologically Sorted Source Nodes: [inputs_embeds, pow_1, variance, add, rsqrt, hidden_states_1, normed_hidden_states], Original ATen: [aten.embedding, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add => add
#   hidden_states_1 => mul
#   inputs_embeds => embedding
#   normed_hidden_states => mul_1
#   pow_1 => pow_1
#   rsqrt => rsqrt
#   variance => mean
# Graph fragment:
#   %arg131_1 : Tensor "i64[2, 32][32, 1]cuda:0" = PlaceHolder[target=arg131_1]
#   %_frozen_param0 : Tensor "f32[32128, 512][512, 1]cuda:0" = PlaceHolder[target=_frozen_param0]
#   %_frozen_param1 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param1]
#   %buf0 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf0]
#   %embedding : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.embedding.default](args = (%arg0_1, %arg131_1), kwargs = {})
#   %pow_1 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%embedding, 2), kwargs = {})
#   %mean : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_1, [-1], True), kwargs = {})
#   %add : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean, 1e-06), kwargs = {})
#   %rsqrt : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add,), kwargs = {})
#   %mul : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%embedding, %rsqrt), kwargs = {})
#   %mul_1 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg1_1, %mul), kwargs = {})
#   return %buf0,%mul_1,%embedding
triton_per_fused_add_embedding_mean_mul_pow_rsqrt_1 = async_compile.triton('triton_per_fused_add_embedding_mean_mul_pow_rsqrt_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 64, 'r0_': 512},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_embedding_mean_mul_pow_rsqrt_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 2, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 512, 'r0_': 526336}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_embedding_mean_mul_pow_rsqrt_1(in_ptr0, in_ptr1, in_ptr2, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 64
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
    x0 = xindex
    r0_1 = r0_index
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr2 + (r0_1), None, eviction_policy='evict_last')
    tl.device_assert(((0 <= tmp0) & (tmp0 < 32128)) | ~(xmask), "index out of bounds: 0 <= tmp0 < 32128")
    tmp2 = tl.load(in_ptr1 + (r0_1 + 512*tmp0), xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tmp2 * tmp2
    tmp4 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
    tmp6 = tl.where(xmask, tmp4, 0)
    tmp7 = tl.sum(tmp6, 1)[:, None].to(tl.float32)
    tmp9 = tl.full([1, 1], 512.0, tl.float32)
    tmp10 = (tmp7 / tmp9)
    tmp11 = tl.full([1, 1], 1e-06, tl.float32)
    tmp12 = tmp10 + tmp11
    tmp13 = libdevice.rsqrt(tmp12)
    tmp14 = tmp2 * tmp13
    tmp15 = tmp8 * tmp14
    tl.store(out_ptr1 + (r0_1 + 512*x0), tmp15, xmask)
    tl.store(out_ptr2 + (r0_1 + 512*x0), tmp2, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/c7/cc7ijzunbjk2lcdp2oks4qflvgdhuqjgzftozjivzjjyu4bagrf7.py
# Topologically Sorted Source Nodes: [attention_output, pow_2, variance_1, add_5, rsqrt_1, hidden_states_2, forwarded_states], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_5 => add_6
#   attention_output => view_15
#   forwarded_states => mul_5
#   hidden_states_2 => mul_4
#   pow_2 => pow_2
#   rsqrt_1 => rsqrt_1
#   variance_1 => mean_1
# Graph fragment:
#   %addmm_default_29 : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=addmm_default_29]
#   %_frozen_param7 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param7]
#   %buf11 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf11]
#   %view_15 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_default_29, [2, 32, 512]), kwargs = {})
#   %pow_2 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%view_15, 2), kwargs = {})
#   %mean_1 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_2, [-1], True), kwargs = {})
#   %add_6 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_1, 1e-06), kwargs = {})
#   %rsqrt_1 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_6,), kwargs = {})
#   %mul_4 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_15, %rsqrt_1), kwargs = {})
#   %mul_5 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg7_1, %mul_4), kwargs = {})
#   return %buf11,%mul_5
triton_per_fused_add_mean_mul_pow_rsqrt_view_2 = async_compile.triton('triton_per_fused_add_mean_mul_pow_rsqrt_view_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 64, 'r0_': 512},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_mean_mul_pow_rsqrt_view_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 395264}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_mean_mul_pow_rsqrt_view_2(in_ptr0, in_ptr1, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 64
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
    tmp0 = tl.load(in_ptr0 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp6 = tl.load(in_ptr1 + (r0_1), None, eviction_policy='evict_last')
    tmp1 = tmp0 * tmp0
    tmp2 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp4 = tl.where(xmask, tmp2, 0)
    tmp5 = tl.sum(tmp4, 1)[:, None].to(tl.float32)
    tmp7 = tl.full([1, 1], 512.0, tl.float32)
    tmp8 = (tmp5 / tmp7)
    tmp9 = tl.full([1, 1], 1e-06, tl.float32)
    tmp10 = tmp8 + tmp9
    tmp11 = libdevice.rsqrt(tmp10)
    tmp12 = tmp0 * tmp11
    tmp13 = tmp6 * tmp12
    tl.store(out_ptr1 + (r0_1 + 512*x0), tmp13, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/d2/cd2f6jri5bbw43rw3c56h2yhm5yr4kllgs72fnrb62us3vusr3ri.py
# Topologically Sorted Source Nodes: [hidden_states_3, hidden_states_4], Original ATen: [aten._unsafe_view, aten.relu]
# Source node to ATen node mapping:
#   hidden_states_3 => view_17
#   hidden_states_4 => relu
# Graph fragment:
#   %mm_4 : Tensor "f32[64, 2048][2048, 1]cuda:0" = PlaceHolder[target=mm_4]
#   %view_17 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_4, [2, 32, 2048]), kwargs = {})
#   %relu : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%view_17,), kwargs = {})
#   return %relu
triton_poi_fused__unsafe_view_relu_3 = async_compile.triton('triton_poi_fused__unsafe_view_relu_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 131072}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_relu_3', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1572864}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_relu_3(in_out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 131072
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (x0), None)
    tmp1 = tl.full([1], 0, tl.int32)
    tmp2 = tl.maximum(tmp1, tmp0, tl.PropagateNan.ALL)
    tl.store(in_out_ptr0 + (x0), tmp2, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/iz/ciz3xlilky3opiqu36q2xn5mt44wvrgz4ad6v74gtm76ib5ka3ul.py
# Topologically Sorted Source Nodes: [linear_36, view_18, query_states_6, linear_37, view_19, key_states_6, linear_38, view_20, value_states_6, arange_2, context_position_1, memory_position_1, causal_mask, causal_mask_1, relative_position_2, zeros_like, min_2, relative_position_3, is_small_1, float_2, truediv_2, log_1, truediv_3, mul_30, to_16, relative_position_if_large_2, full_like_1, relative_position_if_large_3, relative_buckets_2, values_2, permute_1, values_3, position_bias_mask, attention_mask_6, attn_output_30], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.arange, aten.add, aten.unsqueeze, aten.ge, aten.sub, aten.zeros_like, aten.minimum, aten.neg, aten.lt, aten._to_copy, aten.div, aten.log, aten.mul, aten.full_like, aten.embedding, aten.permute, aten.scalar_tensor, aten.where, aten.clone, aten.expand, aten._scaled_dot_product_efficient_attention]
# Source node to ATen node mapping:
#   arange_2 => iota_2
#   attention_mask_6 => clone_6
#   attn_output_30 => _scaled_dot_product_efficient_attention_6, expand_6
#   causal_mask => ge
#   causal_mask_1 => view_147
#   context_position_1 => unsqueeze_3
#   float_2 => convert_element_type_3
#   full_like_1 => full_default_2
#   is_small_1 => lt_1
#   key_states_6 => permute_64
#   linear_36 => view_139
#   linear_37 => view_142
#   linear_38 => view_145
#   log_1 => log_1
#   memory_position_1 => unsqueeze_4
#   min_2 => minimum_1
#   mul_30 => mul_30
#   permute_1 => permute_67
#   position_bias_mask => full_default_3, where_2
#   query_states_6 => permute_62
#   relative_buckets_2 => where_1
#   relative_position_2 => sub_1
#   relative_position_3 => neg
#   relative_position_if_large_2 => add_31
#   relative_position_if_large_3 => minimum_2
#   to_16 => convert_element_type_4
#   truediv_2 => div_2
#   truediv_3 => div_3
#   value_states_6 => permute_66
#   values_2 => embedding_3
#   values_3 => unsqueeze_5
#   view_18 => view_140
#   view_19 => view_143
#   view_20 => view_146
#   zeros_like => full_default_1
# Graph fragment:
#   %_frozen_param55 : Tensor "f32[32, 8][8, 1]cuda:0" = PlaceHolder[target=_frozen_param55]
#   %split_with_sizes_default_9 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%mm_default_9, [512, 512, 512], 1), kwargs = {})
#   %view_139 : Tensor "f32[2, 16, 512][24576, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_97, [2, 16, 512]), kwargs = {})
#   %view_140 : Tensor "f32[2, 16, 8, 64][24576, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_139, [2, 16, -1, 64]), kwargs = {})
#   %permute_62 : Tensor "f32[2, 8, 16, 64][24576, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_140, [0, 2, 1, 3]), kwargs = {})
#   %view_142 : Tensor "f32[2, 16, 512][24576, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_98, [2, 16, 512]), kwargs = {})
#   %view_143 : Tensor "f32[2, 16, 8, 64][24576, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_142, [2, 16, -1, 64]), kwargs = {})
#   %permute_64 : Tensor "f32[2, 8, 16, 64][24576, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_143, [0, 2, 1, 3]), kwargs = {})
#   %view_145 : Tensor "f32[2, 16, 512][24576, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_96, [2, 16, 512]), kwargs = {})
#   %view_146 : Tensor "f32[2, 16, 8, 64][24576, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_145, [2, 16, -1, 64]), kwargs = {})
#   %permute_66 : Tensor "f32[2, 8, 16, 64][24576, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_146, [0, 2, 1, 3]), kwargs = {})
#   %iota_2 : Tensor "i64[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.iota.default](args = (16,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze_3 : Tensor "i64[16, 1][1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_2, 1), kwargs = {})
#   %unsqueeze_4 : Tensor "i64[1, 16][16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_2, 0), kwargs = {})
#   %ge : Tensor "b8[16, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Tensor](args = (%unsqueeze_3, %unsqueeze_4), kwargs = {})
#   %view_147 : Tensor "b8[1, 1, 16, 16][256, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%ge, [1, 1, 16, 16]), kwargs = {})
#   %sub_1 : Tensor "i64[16, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%unsqueeze_4, %unsqueeze_3), kwargs = {})
#   %full_default_1 : Tensor "i64[16, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([16, 16], 0), kwargs = {dtype: torch.int64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %minimum_1 : Tensor "i64[16, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.minimum.default](args = (%sub_1, %full_default_1), kwargs = {})
#   %neg : Tensor "i64[16, 16][16, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.neg.default](args = (%minimum_1,), kwargs = {})
#   %lt_1 : Tensor "b8[16, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%neg, 16), kwargs = {})
#   %convert_element_type_3 : Tensor "f32[16, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%neg, torch.float32), kwargs = {})
#   %div_2 : Tensor "f32[16, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convert_element_type_3, 16), kwargs = {})
#   %log_1 : Tensor "f32[16, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.log.default](args = (%div_2,), kwargs = {})
#   %div_3 : Tensor "f32[16, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%log_1, 2.0794415416798357), kwargs = {})
#   %mul_30 : Tensor "f32[16, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_3, 16), kwargs = {})
#   %convert_element_type_4 : Tensor "i64[16, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_30, torch.int64), kwargs = {})
#   %add_31 : Tensor "i64[16, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_4, 16), kwargs = {})
#   %full_default_2 : Tensor "i64[16, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([16, 16], 31), kwargs = {dtype: torch.int64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %minimum_2 : Tensor "i64[16, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.minimum.default](args = (%add_31, %full_default_2), kwargs = {})
#   %where_1 : Tensor "i64[16, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%lt_1, %neg, %minimum_2), kwargs = {})
#   %embedding_3 : Tensor "f32[16, 16, 8][128, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%arg55_1, %where_1), kwargs = {})
#   %permute_67 : Tensor "f32[8, 16, 16][1, 128, 8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%embedding_3, [2, 0, 1]), kwargs = {})
#   %unsqueeze_5 : Tensor "f32[1, 8, 16, 16][8, 1, 128, 8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%permute_67, 0), kwargs = {})
#   %full_default_3 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -3.4028234663852886e+38), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_2 : Tensor "f32[1, 8, 16, 16][2048, 1, 128, 8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%view_147, %unsqueeze_5, %full_default_3), kwargs = {})
#   %clone_6 : Tensor "f32[1, 8, 16, 16][2048, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%where_2,), kwargs = {memory_format: torch.contiguous_format})
#   %expand_6 : Tensor "f32[2, 8, 16, 16][0, 256, 16, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.expand.default](args = (%clone_6, [2, 8, 16, 16]), kwargs = {})
#   %_scaled_dot_product_efficient_attention_6 : [num_users=1] = call_function[target=torch.ops.aten._scaled_dot_product_efficient_attention.default](args = (%permute_62, %permute_64, %permute_66, %expand_6, False), kwargs = {scale: 1.0})
#   return %buf88
triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_clone_div_embedding_expand_full_like_ge_log_lt_minimum_mul_neg_permute_scalar_tensor_split_with_sizes_sub_transpose_unsqueeze_view_where_zeros_like_4 = async_compile.triton('triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_clone_div_embedding_expand_full_like_ge_log_lt_minimum_mul_neg_permute_scalar_tensor_split_with_sizes_sub_transpose_unsqueeze_view_where_zeros_like_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2048}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_clone_div_embedding_expand_full_like_ge_log_lt_minimum_mul_neg_permute_scalar_tensor_split_with_sizes_sub_transpose_unsqueeze_view_where_zeros_like_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 16384}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_clone_div_embedding_expand_full_like_ge_log_lt_minimum_mul_neg_permute_scalar_tensor_split_with_sizes_sub_transpose_unsqueeze_view_where_zeros_like_4(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2048
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = ((xindex // 16) % 16)
    x0 = (xindex % 16)
    x2 = xindex // 256
    x4 = xindex
    tmp0 = (x1).to(tl.int64)
    tmp1 = (tmp0).to(tl.int64)
    tmp2 = (x0).to(tl.int64)
    tmp3 = (tmp2).to(tl.int64)
    tmp4 = tmp1 >= tmp3
    tmp5 = ((-1)*((0) * ((0) <= (x0 + ((-1)*x1))) + (x0 + ((-1)*x1)) * ((x0 + ((-1)*x1)) < (0)))).to(tl.int32)
    tmp6 = tl.full([1], 16, tl.int64)
    tmp7 = tmp5 < tmp6
    tmp8 = ((-1)*((0) * ((0) <= (x0 + ((-1)*x1))) + (x0 + ((-1)*x1)) * ((x0 + ((-1)*x1)) < (0)))).to(tl.float32)
    tmp9 = tl.full([1], 0.0625, tl.float32)
    tmp10 = tmp8 * tmp9
    tmp11 = tl_math.log(tmp10)
    tmp12 = tl.full([1], 0.48089834696298783, tl.float32)
    tmp13 = tmp11 * tmp12
    tmp14 = tl.full([1], 16.0, tl.float32)
    tmp15 = tmp13 * tmp14
    tmp16 = tmp15.to(tl.int64)
    tmp17 = tmp16 + tmp6
    tmp18 = tl.full([1], 31, tl.int64)
    tmp19 = tl.minimum(tmp17, tmp18, tl.PropagateNan.ALL)
    tmp20 = tl.where(tmp7, tmp5, tmp19)
    tl.device_assert((0 <= tmp20) | ~(xmask), "index out of bounds: 0 <= tmp20")
    tmp22 = tl.load(in_ptr0 + (x2 + 8*tmp20), xmask, eviction_policy='evict_last')
    tmp23 = tl.full([1], -3.4028234663852886e+38, tl.float32)
    tmp24 = tl.where(tmp4, tmp22, tmp23)
    tl.store(out_ptr0 + (x4), tmp24, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ia/ciahqqjukw5rkmwxkk4v2o74j5ausrtnzrxb6yjaas5yulwjtwrz.py
# Topologically Sorted Source Nodes: [getitem, inputs_embeds_1, pow_14, variance_13, add_28, rsqrt_13, hidden_states_47, normed_hidden_states_6], Original ATen: [aten.slice, aten.embedding, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_28 => add_29
#   getitem => slice_1
#   hidden_states_47 => mul_28
#   inputs_embeds_1 => embedding_2
#   normed_hidden_states_6 => mul_29
#   pow_14 => pow_14
#   rsqrt_13 => rsqrt_13
#   variance_13 => mean_13
# Graph fragment:
#   %arg131_1 : Tensor "i64[2, 32][32, 1]cuda:0" = PlaceHolder[target=arg131_1]
#   %_frozen_param0 : Tensor "f32[32128, 512][512, 1]cuda:0" = PlaceHolder[target=_frozen_param0]
#   %_frozen_param51 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param51]
#   %buf85 : Tensor "f32[2, 16, 1][16, 1, 32]cuda:0" = PlaceHolder[target=buf85]
#   %slice_1 : Tensor "i64[2, 16][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg131_1, 1, 0, 16), kwargs = {})
#   %embedding_2 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.embedding.default](args = (%arg0_1, %slice_1), kwargs = {})
#   %pow_14 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%embedding_2, 2), kwargs = {})
#   %mean_13 : Tensor "f32[2, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_14, [-1], True), kwargs = {})
#   %add_29 : Tensor "f32[2, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_13, 1e-06), kwargs = {})
#   %rsqrt_13 : Tensor "f32[2, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_29,), kwargs = {})
#   %mul_28 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%embedding_2, %rsqrt_13), kwargs = {})
#   %mul_29 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg51_1, %mul_28), kwargs = {})
#   return %buf85,%mul_29,%embedding_2
triton_per_fused_add_embedding_mean_mul_pow_rsqrt_slice_5 = async_compile.triton('triton_per_fused_add_embedding_mean_mul_pow_rsqrt_slice_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 32, 'r0_': 512},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_embedding_mean_mul_pow_rsqrt_slice_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 2, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 256, 'r0_': 264192}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_embedding_mean_mul_pow_rsqrt_slice_5(in_ptr0, in_ptr1, in_ptr2, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 32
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
    x0 = (xindex % 16)
    x1 = xindex // 16
    r0_2 = r0_index
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 32*x1), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr2 + (r0_2), None, eviction_policy='evict_last')
    tl.device_assert(((0 <= tmp0) & (tmp0 < 32128)) | ~(xmask), "index out of bounds: 0 <= tmp0 < 32128")
    tmp2 = tl.load(in_ptr1 + (r0_2 + 512*tmp0), xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tmp2 * tmp2
    tmp4 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
    tmp6 = tl.where(xmask, tmp4, 0)
    tmp7 = tl.sum(tmp6, 1)[:, None].to(tl.float32)
    tmp9 = tl.full([1, 1], 512.0, tl.float32)
    tmp10 = (tmp7 / tmp9)
    tmp11 = tl.full([1, 1], 1e-06, tl.float32)
    tmp12 = tmp10 + tmp11
    tmp13 = libdevice.rsqrt(tmp12)
    tmp14 = tmp2 * tmp13
    tmp15 = tmp8 * tmp14
    tl.store(out_ptr1 + (r0_2 + 512*x3), tmp15, xmask)
    tl.store(out_ptr2 + (r0_2 + 512*x3), tmp2, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/3m/c3mbqbbljnc2hv26tbrmzoyoqvjbl2udqc2ysdfhrtc6cyp7qtx4.py
# Topologically Sorted Source Nodes: [attention_output_6, pow_15, variance_14, add_33, rsqrt_14, hidden_states_48, normed_hidden_states_7], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_33 => add_34
#   attention_output_6 => view_154
#   hidden_states_48 => mul_31
#   normed_hidden_states_7 => mul_32
#   pow_15 => pow_15
#   rsqrt_14 => rsqrt_14
#   variance_14 => mean_14
# Graph fragment:
#   %addmm_default_17 : Tensor "f32[32, 512][512, 1]cuda:0" = PlaceHolder[target=addmm_default_17]
#   %_frozen_param57 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param57]
#   %buf108 : Tensor "f32[2, 16, 1][16, 1, 32]cuda:0" = PlaceHolder[target=buf108]
#   %view_154 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_default_17, [2, 16, 512]), kwargs = {})
#   %pow_15 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%view_154, 2), kwargs = {})
#   %mean_14 : Tensor "f32[2, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_15, [-1], True), kwargs = {})
#   %add_34 : Tensor "f32[2, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_14, 1e-06), kwargs = {})
#   %rsqrt_14 : Tensor "f32[2, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_34,), kwargs = {})
#   %mul_31 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_154, %rsqrt_14), kwargs = {})
#   %mul_32 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg57_1, %mul_31), kwargs = {})
#   return %buf108,%mul_32
triton_per_fused_add_mean_mul_pow_rsqrt_view_6 = async_compile.triton('triton_per_fused_add_mean_mul_pow_rsqrt_view_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 32, 'r0_': 512},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_mean_mul_pow_rsqrt_view_6', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 198656}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_mean_mul_pow_rsqrt_view_6(in_ptr0, in_ptr1, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 32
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
    tmp0 = tl.load(in_ptr0 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp6 = tl.load(in_ptr1 + (r0_1), None, eviction_policy='evict_last')
    tmp1 = tmp0 * tmp0
    tmp2 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp4 = tl.where(xmask, tmp2, 0)
    tmp5 = tl.sum(tmp4, 1)[:, None].to(tl.float32)
    tmp7 = tl.full([1, 1], 512.0, tl.float32)
    tmp8 = (tmp5 / tmp7)
    tmp9 = tl.full([1, 1], 1e-06, tl.float32)
    tmp10 = tmp8 + tmp9
    tmp11 = libdevice.rsqrt(tmp10)
    tmp12 = tmp0 * tmp11
    tmp13 = tmp6 * tmp12
    tl.store(out_ptr1 + (r0_1 + 512*x0), tmp13, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/5r/c5rlw5mrykbml3u2krfnmbuvlc7h6tf3ekl5zdzjw7hlxhboresb.py
# Topologically Sorted Source Nodes: [hidden_states_42, pow_13, variance_12, add_27, rsqrt_12, hidden_states_43, hidden_states_44], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_27 => add_28
#   hidden_states_42 => view_137
#   hidden_states_43 => mul_26
#   hidden_states_44 => mul_27
#   pow_13 => pow_13
#   rsqrt_12 => rsqrt_12
#   variance_12 => mean_12
# Graph fragment:
#   %addmm_default_18 : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=addmm_default_18]
#   %_frozen_param50 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param50]
#   %buf100 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf100]
#   %view_137 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_default_18, [2, 32, 512]), kwargs = {})
#   %pow_13 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%view_137, 2), kwargs = {})
#   %mean_12 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_13, [-1], True), kwargs = {})
#   %add_28 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_12, 1e-06), kwargs = {})
#   %rsqrt_12 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_28,), kwargs = {})
#   %mul_26 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_137, %rsqrt_12), kwargs = {})
#   %mul_27 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg50_1, %mul_26), kwargs = {})
#   return %buf100,%mul_27
triton_per_fused_add_mean_mul_pow_rsqrt_view_7 = async_compile.triton('triton_per_fused_add_mean_mul_pow_rsqrt_view_7', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 64, 'r0_': 512},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_mean_mul_pow_rsqrt_view_7', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 395264}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_mean_mul_pow_rsqrt_view_7(in_out_ptr0, in_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 64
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
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp6 = tl.load(in_ptr0 + (r0_1), None, eviction_policy='evict_last')
    tmp1 = tmp0 * tmp0
    tmp2 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp4 = tl.where(xmask, tmp2, 0)
    tmp5 = tl.sum(tmp4, 1)[:, None].to(tl.float32)
    tmp7 = tl.full([1, 1], 512.0, tl.float32)
    tmp8 = (tmp5 / tmp7)
    tmp9 = tl.full([1, 1], 1e-06, tl.float32)
    tmp10 = tmp8 + tmp9
    tmp11 = libdevice.rsqrt(tmp10)
    tmp12 = tmp0 * tmp11
    tmp13 = tmp6 * tmp12
    tl.store(in_out_ptr0 + (r0_1 + 512*x0), tmp13, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/vs/cvsyqb44mqxd6hilc4gcj3xktst62rknedccbouqdwb24wftamc6.py
# Topologically Sorted Source Nodes: [arange_2, context_position_1, memory_position_1, causal_mask, causal_mask_1, relative_position_2, zeros_like, min_2, relative_position_3, is_small_1, float_2, truediv_2, log_1, truediv_3, mul_30, to_16, relative_position_if_large_2, full_like_1, relative_position_if_large_3, relative_buckets_2, values_2, permute_1, values_3, position_bias_mask, attention_mask_6, attn_output_30, linear_46, view_25, query_states_8, linear_47, view_26, key_states_8, linear_48, view_27, value_states_8, attn_output_40, linear_56, view_32, query_states_10, linear_57, view_33, key_states_10, linear_58, view_34, value_states_10, attn_output_50, linear_66, view_39, query_states_12, linear_67, view_40, key_states_12, linear_68, view_41, value_states_12, attn_output_60, linear_76, view_46, query_states_14, linear_77, view_47, key_states_14, linear_78, view_48, value_states_14, attn_output_70], Original ATen: [aten.arange, aten.add, aten.unsqueeze, aten.ge, aten.view, aten.sub, aten.zeros_like, aten.minimum, aten.neg, aten.lt, aten._to_copy, aten.div, aten.log, aten.mul, aten.full_like, aten.embedding, aten.permute, aten.scalar_tensor, aten.where, aten.clone, aten.expand, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten._scaled_dot_product_efficient_attention]
# Source node to ATen node mapping:
#   arange_2 => iota_2
#   attention_mask_6 => clone_6
#   attn_output_30 => expand_6
#   attn_output_40 => _scaled_dot_product_efficient_attention_8
#   attn_output_50 => _scaled_dot_product_efficient_attention_10
#   attn_output_60 => _scaled_dot_product_efficient_attention_12
#   attn_output_70 => _scaled_dot_product_efficient_attention_14
#   causal_mask => ge
#   causal_mask_1 => view_147
#   context_position_1 => unsqueeze_3
#   float_2 => convert_element_type_3
#   full_like_1 => full_default_2
#   is_small_1 => lt_1
#   key_states_10 => permute_101
#   key_states_12 => permute_119
#   key_states_14 => permute_137
#   key_states_8 => permute_83
#   linear_46 => view_179
#   linear_47 => view_182
#   linear_48 => view_185
#   linear_56 => view_219
#   linear_57 => view_222
#   linear_58 => view_225
#   linear_66 => view_259
#   linear_67 => view_262
#   linear_68 => view_265
#   linear_76 => view_299
#   linear_77 => view_302
#   linear_78 => view_305
#   log_1 => log_1
#   memory_position_1 => unsqueeze_4
#   min_2 => minimum_1
#   mul_30 => mul_30
#   permute_1 => permute_67
#   position_bias_mask => full_default_3, where_2
#   query_states_10 => permute_99
#   query_states_12 => permute_117
#   query_states_14 => permute_135
#   query_states_8 => permute_81
#   relative_buckets_2 => where_1
#   relative_position_2 => sub_1
#   relative_position_3 => neg
#   relative_position_if_large_2 => add_31
#   relative_position_if_large_3 => minimum_2
#   to_16 => convert_element_type_4
#   truediv_2 => div_2
#   truediv_3 => div_3
#   value_states_10 => permute_103
#   value_states_12 => permute_121
#   value_states_14 => permute_139
#   value_states_8 => permute_85
#   values_2 => embedding_3
#   values_3 => unsqueeze_5
#   view_25 => view_180
#   view_26 => view_183
#   view_27 => view_186
#   view_32 => view_220
#   view_33 => view_223
#   view_34 => view_226
#   view_39 => view_260
#   view_40 => view_263
#   view_41 => view_266
#   view_46 => view_300
#   view_47 => view_303
#   view_48 => view_306
#   zeros_like => full_default_1
# Graph fragment:
#   %_frozen_param55 : Tensor "f32[32, 8][8, 1]cuda:0" = PlaceHolder[target=_frozen_param55]
#   %iota_2 : Tensor "i64[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.iota.default](args = (16,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze_3 : Tensor "i64[16, 1][1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_2, 1), kwargs = {})
#   %unsqueeze_4 : Tensor "i64[1, 16][16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_2, 0), kwargs = {})
#   %ge : Tensor "b8[16, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Tensor](args = (%unsqueeze_3, %unsqueeze_4), kwargs = {})
#   %view_147 : Tensor "b8[1, 1, 16, 16][256, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%ge, [1, 1, 16, 16]), kwargs = {})
#   %sub_1 : Tensor "i64[16, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%unsqueeze_4, %unsqueeze_3), kwargs = {})
#   %full_default_1 : Tensor "i64[16, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([16, 16], 0), kwargs = {dtype: torch.int64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %minimum_1 : Tensor "i64[16, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.minimum.default](args = (%sub_1, %full_default_1), kwargs = {})
#   %neg : Tensor "i64[16, 16][16, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.neg.default](args = (%minimum_1,), kwargs = {})
#   %lt_1 : Tensor "b8[16, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%neg, 16), kwargs = {})
#   %convert_element_type_3 : Tensor "f32[16, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%neg, torch.float32), kwargs = {})
#   %div_2 : Tensor "f32[16, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convert_element_type_3, 16), kwargs = {})
#   %log_1 : Tensor "f32[16, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.log.default](args = (%div_2,), kwargs = {})
#   %div_3 : Tensor "f32[16, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%log_1, 2.0794415416798357), kwargs = {})
#   %mul_30 : Tensor "f32[16, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_3, 16), kwargs = {})
#   %convert_element_type_4 : Tensor "i64[16, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_30, torch.int64), kwargs = {})
#   %add_31 : Tensor "i64[16, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_4, 16), kwargs = {})
#   %full_default_2 : Tensor "i64[16, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([16, 16], 31), kwargs = {dtype: torch.int64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %minimum_2 : Tensor "i64[16, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.minimum.default](args = (%add_31, %full_default_2), kwargs = {})
#   %where_1 : Tensor "i64[16, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%lt_1, %neg, %minimum_2), kwargs = {})
#   %embedding_3 : Tensor "f32[16, 16, 8][128, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%arg55_1, %where_1), kwargs = {})
#   %permute_67 : Tensor "f32[8, 16, 16][1, 128, 8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%embedding_3, [2, 0, 1]), kwargs = {})
#   %unsqueeze_5 : Tensor "f32[1, 8, 16, 16][8, 1, 128, 8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%permute_67, 0), kwargs = {})
#   %full_default_3 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -3.4028234663852886e+38), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_2 : Tensor "f32[1, 8, 16, 16][2048, 1, 128, 8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%view_147, %unsqueeze_5, %full_default_3), kwargs = {})
#   %clone_6 : Tensor "f32[1, 8, 16, 16][2048, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%where_2,), kwargs = {memory_format: torch.contiguous_format})
#   %expand_6 : Tensor "f32[2, 8, 16, 16][0, 256, 16, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.expand.default](args = (%clone_6, [2, 8, 16, 16]), kwargs = {})
#   %split_with_sizes_default_8 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%mm_default_8, [512, 512, 512], 1), kwargs = {})
#   %view_179 : Tensor "f32[2, 16, 512][24576, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_94, [2, 16, 512]), kwargs = {})
#   %view_180 : Tensor "f32[2, 16, 8, 64][24576, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_179, [2, 16, -1, 64]), kwargs = {})
#   %permute_81 : Tensor "f32[2, 8, 16, 64][24576, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_180, [0, 2, 1, 3]), kwargs = {})
#   %view_182 : Tensor "f32[2, 16, 512][24576, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_95, [2, 16, 512]), kwargs = {})
#   %view_183 : Tensor "f32[2, 16, 8, 64][24576, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_182, [2, 16, -1, 64]), kwargs = {})
#   %permute_83 : Tensor "f32[2, 8, 16, 64][24576, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_183, [0, 2, 1, 3]), kwargs = {})
#   %view_185 : Tensor "f32[2, 16, 512][24576, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_93, [2, 16, 512]), kwargs = {})
#   %view_186 : Tensor "f32[2, 16, 8, 64][24576, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_185, [2, 16, -1, 64]), kwargs = {})
#   %permute_85 : Tensor "f32[2, 8, 16, 64][24576, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_186, [0, 2, 1, 3]), kwargs = {})
#   %_scaled_dot_product_efficient_attention_8 : [num_users=1] = call_function[target=torch.ops.aten._scaled_dot_product_efficient_attention.default](args = (%permute_81, %permute_83, %permute_85, %expand_6, False), kwargs = {scale: 1.0})
#   %split_with_sizes_default_7 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%mm_default_7, [512, 512, 512], 1), kwargs = {})
#   %view_219 : Tensor "f32[2, 16, 512][24576, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_91, [2, 16, 512]), kwargs = {})
#   %view_220 : Tensor "f32[2, 16, 8, 64][24576, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_219, [2, 16, -1, 64]), kwargs = {})
#   %permute_99 : Tensor "f32[2, 8, 16, 64][24576, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_220, [0, 2, 1, 3]), kwargs = {})
#   %view_222 : Tensor "f32[2, 16, 512][24576, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_92, [2, 16, 512]), kwargs = {})
#   %view_223 : Tensor "f32[2, 16, 8, 64][24576, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_222, [2, 16, -1, 64]), kwargs = {})
#   %permute_101 : Tensor "f32[2, 8, 16, 64][24576, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_223, [0, 2, 1, 3]), kwargs = {})
#   %view_225 : Tensor "f32[2, 16, 512][24576, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_90, [2, 16, 512]), kwargs = {})
#   %view_226 : Tensor "f32[2, 16, 8, 64][24576, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_225, [2, 16, -1, 64]), kwargs = {})
#   %permute_103 : Tensor "f32[2, 8, 16, 64][24576, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_226, [0, 2, 1, 3]), kwargs = {})
#   %_scaled_dot_product_efficient_attention_10 : [num_users=1] = call_function[target=torch.ops.aten._scaled_dot_product_efficient_attention.default](args = (%permute_99, %permute_101, %permute_103, %expand_6, False), kwargs = {scale: 1.0})
#   %split_with_sizes_default_6 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%mm_default_6, [512, 512, 512], 1), kwargs = {})
#   %view_259 : Tensor "f32[2, 16, 512][24576, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_88, [2, 16, 512]), kwargs = {})
#   %view_260 : Tensor "f32[2, 16, 8, 64][24576, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_259, [2, 16, -1, 64]), kwargs = {})
#   %permute_117 : Tensor "f32[2, 8, 16, 64][24576, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_260, [0, 2, 1, 3]), kwargs = {})
#   %view_262 : Tensor "f32[2, 16, 512][24576, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_89, [2, 16, 512]), kwargs = {})
#   %view_263 : Tensor "f32[2, 16, 8, 64][24576, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_262, [2, 16, -1, 64]), kwargs = {})
#   %permute_119 : Tensor "f32[2, 8, 16, 64][24576, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_263, [0, 2, 1, 3]), kwargs = {})
#   %view_265 : Tensor "f32[2, 16, 512][24576, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_87, [2, 16, 512]), kwargs = {})
#   %view_266 : Tensor "f32[2, 16, 8, 64][24576, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_265, [2, 16, -1, 64]), kwargs = {})
#   %permute_121 : Tensor "f32[2, 8, 16, 64][24576, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_266, [0, 2, 1, 3]), kwargs = {})
#   %_scaled_dot_product_efficient_attention_12 : [num_users=1] = call_function[target=torch.ops.aten._scaled_dot_product_efficient_attention.default](args = (%permute_117, %permute_119, %permute_121, %expand_6, False), kwargs = {scale: 1.0})
#   %split_with_sizes_default_5 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%mm_default_5, [512, 512, 512], 1), kwargs = {})
#   %view_299 : Tensor "f32[2, 16, 512][24576, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_85, [2, 16, 512]), kwargs = {})
#   %view_300 : Tensor "f32[2, 16, 8, 64][24576, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_299, [2, 16, -1, 64]), kwargs = {})
#   %permute_135 : Tensor "f32[2, 8, 16, 64][24576, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_300, [0, 2, 1, 3]), kwargs = {})
#   %view_302 : Tensor "f32[2, 16, 512][24576, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_86, [2, 16, 512]), kwargs = {})
#   %view_303 : Tensor "f32[2, 16, 8, 64][24576, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_302, [2, 16, -1, 64]), kwargs = {})
#   %permute_137 : Tensor "f32[2, 8, 16, 64][24576, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_303, [0, 2, 1, 3]), kwargs = {})
#   %view_305 : Tensor "f32[2, 16, 512][24576, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_84, [2, 16, 512]), kwargs = {})
#   %view_306 : Tensor "f32[2, 16, 8, 64][24576, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_305, [2, 16, -1, 64]), kwargs = {})
#   %permute_139 : Tensor "f32[2, 8, 16, 64][24576, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_306, [0, 2, 1, 3]), kwargs = {})
#   %_scaled_dot_product_efficient_attention_14 : [num_users=1] = call_function[target=torch.ops.aten._scaled_dot_product_efficient_attention.default](args = (%permute_135, %permute_137, %permute_139, %expand_6, False), kwargs = {scale: 1.0})
#   return %buf125,%buf149,%buf173,%buf197
triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_clone_div_embedding_expand_full_like_ge_log_lt_minimum_mul_neg_permute_scalar_tensor_split_with_sizes_sub_transpose_unsqueeze_view_where_zeros_like_8 = async_compile.triton('triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_clone_div_embedding_expand_full_like_ge_log_lt_minimum_mul_neg_permute_scalar_tensor_split_with_sizes_sub_transpose_unsqueeze_view_where_zeros_like_8', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2048}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'out_ptr3': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_clone_div_embedding_expand_full_like_ge_log_lt_minimum_mul_neg_permute_scalar_tensor_split_with_sizes_sub_transpose_unsqueeze_view_where_zeros_like_8', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 4, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 65536}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_clone_div_embedding_expand_full_like_ge_log_lt_minimum_mul_neg_permute_scalar_tensor_split_with_sizes_sub_transpose_unsqueeze_view_where_zeros_like_8(in_ptr0, out_ptr0, out_ptr1, out_ptr2, out_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2048
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = ((xindex // 16) % 16)
    x0 = (xindex % 16)
    x2 = xindex // 256
    x4 = xindex
    tmp0 = (x1).to(tl.int64)
    tmp1 = (tmp0).to(tl.int64)
    tmp2 = (x0).to(tl.int64)
    tmp3 = (tmp2).to(tl.int64)
    tmp4 = tmp1 >= tmp3
    tmp5 = ((-1)*((0) * ((0) <= (x0 + ((-1)*x1))) + (x0 + ((-1)*x1)) * ((x0 + ((-1)*x1)) < (0)))).to(tl.int32)
    tmp6 = tl.full([1], 16, tl.int64)
    tmp7 = tmp5 < tmp6
    tmp8 = ((-1)*((0) * ((0) <= (x0 + ((-1)*x1))) + (x0 + ((-1)*x1)) * ((x0 + ((-1)*x1)) < (0)))).to(tl.float32)
    tmp9 = tl.full([1], 0.0625, tl.float32)
    tmp10 = tmp8 * tmp9
    tmp11 = tl_math.log(tmp10)
    tmp12 = tl.full([1], 0.48089834696298783, tl.float32)
    tmp13 = tmp11 * tmp12
    tmp14 = tl.full([1], 16.0, tl.float32)
    tmp15 = tmp13 * tmp14
    tmp16 = tmp15.to(tl.int64)
    tmp17 = tmp16 + tmp6
    tmp18 = tl.full([1], 31, tl.int64)
    tmp19 = tl.minimum(tmp17, tmp18, tl.PropagateNan.ALL)
    tmp20 = tl.where(tmp7, tmp5, tmp19)
    tl.device_assert((0 <= tmp20) | ~(xmask), "index out of bounds: 0 <= tmp20")
    tmp22 = tl.load(in_ptr0 + (x2 + 8*tmp20), xmask, eviction_policy='evict_last')
    tmp23 = tl.full([1], -3.4028234663852886e+38, tl.float32)
    tmp24 = tl.where(tmp4, tmp22, tmp23)
    tl.store(out_ptr0 + (x4), tmp24, xmask)
    tl.store(out_ptr1 + (x4), tmp24, xmask)
    tl.store(out_ptr2 + (x4), tmp24, xmask)
    tl.store(out_ptr3 + (x4), tmp24, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/py/cpynhqpovonmg5qroao7gyjg4q43phbeej4uw3dpxkbllqibeg6o.py
# Topologically Sorted Source Nodes: [hidden_states_50, hidden_states_51], Original ATen: [aten._unsafe_view, aten.relu]
# Source node to ATen node mapping:
#   hidden_states_50 => view_172
#   hidden_states_51 => relu_6
# Graph fragment:
#   %mm_44 : Tensor "f32[32, 2048][2048, 1]cuda:0" = PlaceHolder[target=mm_44]
#   %view_172 : Tensor "f32[2, 16, 2048][32768, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_44, [2, 16, 2048]), kwargs = {})
#   %relu_6 : Tensor "f32[2, 16, 2048][32768, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%view_172,), kwargs = {})
#   return %relu_6
triton_poi_fused__unsafe_view_relu_9 = async_compile.triton('triton_poi_fused__unsafe_view_relu_9', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_relu_9', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 786432}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_relu_9(in_out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 65536
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (x0), None)
    tmp1 = tl.full([1], 0, tl.int32)
    tmp2 = tl.maximum(tmp1, tmp0, tl.PropagateNan.ALL)
    tl.store(in_out_ptr0 + (x0), tmp2, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/m6/cm63vc7ch5lthacujrj3jfymtu7zya25u5awn6nnxmqtdpzqd45e.py
# Topologically Sorted Source Nodes: [hidden_states_94, pow_32, variance_31, add_67, rsqrt_31, hidden_states_95, hidden_states_96], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_67 => add_68
#   hidden_states_94 => view_377
#   hidden_states_95 => mul_65
#   hidden_states_96 => mul_66
#   pow_32 => pow_32
#   rsqrt_31 => rsqrt_31
#   variance_31 => mean_31
# Graph fragment:
#   %addmm_default : Tensor "f32[32, 512][512, 1]cuda:0" = PlaceHolder[target=addmm_default]
#   %_frozen_param130 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param130]
#   %buf242 : Tensor "f32[2, 16, 1][16, 1, 32]cuda:0" = PlaceHolder[target=buf242]
#   %view_377 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_default, [2, 16, 512]), kwargs = {})
#   %pow_32 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%view_377, 2), kwargs = {})
#   %mean_31 : Tensor "f32[2, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_32, [-1], True), kwargs = {})
#   %add_68 : Tensor "f32[2, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_31, 1e-06), kwargs = {})
#   %rsqrt_31 : Tensor "f32[2, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_68,), kwargs = {})
#   %mul_65 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_377, %rsqrt_31), kwargs = {})
#   %mul_66 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg130_1, %mul_65), kwargs = {})
#   return %buf242,%mul_66
triton_per_fused_add_mean_mul_pow_rsqrt_view_10 = async_compile.triton('triton_per_fused_add_mean_mul_pow_rsqrt_view_10', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 32, 'r0_': 512},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_mean_mul_pow_rsqrt_view_10', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 198656}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_mean_mul_pow_rsqrt_view_10(in_out_ptr0, in_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 32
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
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp6 = tl.load(in_ptr0 + (r0_1), None, eviction_policy='evict_last')
    tmp1 = tmp0 * tmp0
    tmp2 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp4 = tl.where(xmask, tmp2, 0)
    tmp5 = tl.sum(tmp4, 1)[:, None].to(tl.float32)
    tmp7 = tl.full([1, 1], 512.0, tl.float32)
    tmp8 = (tmp5 / tmp7)
    tmp9 = tl.full([1, 1], 1e-06, tl.float32)
    tmp10 = tmp8 + tmp9
    tmp11 = libdevice.rsqrt(tmp10)
    tmp12 = tmp0 * tmp11
    tmp13 = tmp6 * tmp12
    tl.store(in_out_ptr0 + (r0_1 + 512*x0), tmp13, xmask)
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
        arg131_1, = args
        args.clear()
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf3 = empty_strided_cuda((1, 8, 32, 32), (0, 1024, 32, 1), torch.float32)
            buf19 = empty_strided_cuda((1, 8, 32, 32), (0, 1024, 32, 1), torch.float32)
            buf34 = empty_strided_cuda((1, 8, 32, 32), (0, 1024, 32, 1), torch.float32)
            buf49 = empty_strided_cuda((1, 8, 32, 32), (0, 1024, 32, 1), torch.float32)
            buf64 = empty_strided_cuda((1, 8, 32, 32), (0, 1024, 32, 1), torch.float32)
            buf79 = empty_strided_cuda((1, 8, 32, 32), (0, 1024, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear, view, query_states, linear_1, view_1, key_states, linear_2, view_2, value_states, arange, memory_position, context_position, relative_position, gt, to_1, relative_buckets, relative_position_1, is_small, float_1, truediv, log, truediv_1, mul_3, to_2, relative_position_if_large, full_like, relative_position_if_large_1, where, relative_buckets_1, values, permute, values_1, attention_mask, attn_output, linear_6, view_3, query_states_1, linear_7, view_4, key_states_1, linear_8, view_5, value_states_1, attn_output_5, linear_12, view_6, query_states_2, linear_13, view_7, key_states_2, linear_14, view_8, value_states_2, attn_output_10, linear_18, view_9, query_states_3, linear_19, view_10, key_states_3, linear_20, view_11, value_states_3, attn_output_15, linear_24, view_12, query_states_4, linear_25, view_13, key_states_4, linear_26, view_14, value_states_4, attn_output_20, linear_30, view_15, query_states_5, linear_31, view_16, key_states_5, linear_32, view_17, value_states_5, attn_output_25], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.arange, aten.unsqueeze, aten.add, aten.sub, aten.gt, aten._to_copy, aten.abs, aten.lt, aten.div, aten.log, aten.mul, aten.full_like, aten.minimum, aten.where, aten.embedding, aten.permute, aten.clone, aten.expand, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_abs_add_arange_clone_div_embedding_expand_full_like_gt_log_lt_minimum_mul_permute_split_with_sizes_sub_transpose_unsqueeze_view_where_0.run(_frozen_param5, buf3, buf19, buf34, buf49, buf64, buf79, 8192, stream=raw_stream0)
            assert_size_stride(arg131_1, (2, 32), (32, 1), 'input')
            arg131_1 = copy_if_misaligned(arg131_1)
            buf1 = empty_strided_cuda((2, 32, 512), (16384, 512, 1), torch.float32)
            buf9 = empty_strided_cuda((2, 32, 512), (16384, 512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [inputs_embeds, pow_1, variance, add, rsqrt, hidden_states_1, normed_hidden_states], Original ATen: [aten.embedding, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_embedding_mean_mul_pow_rsqrt_1.run(arg131_1, _frozen_param0, _frozen_param1, buf1, buf9, 64, 512, stream=raw_stream0)
            buf2 = empty_strided_cuda((64, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [inputs_embeds, pow_1, variance, add, rsqrt, hidden_states_1, normed_hidden_states, linear], Original ATen: [aten.embedding, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf1, (64, 512), (512, 1), 0), _frozen_param227, out=buf2)
            # Topologically Sorted Source Nodes: [linear, view, query_states, linear_1, view_1, key_states, linear_2, view_2, value_states, arange, memory_position, context_position, relative_position, gt, to_1, relative_buckets, relative_position_1, is_small, float_1, truediv, log, truediv_1, mul_3, to_2, relative_position_if_large, full_like, relative_position_if_large_1, where, relative_buckets_1, values, permute, values_1, attention_mask, attn_output], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.arange, aten.unsqueeze, aten.add, aten.sub, aten.gt, aten._to_copy, aten.abs, aten.lt, aten.div, aten.log, aten.mul, aten.full_like, aten.minimum, aten.where, aten.embedding, aten.permute, aten.clone, aten.expand, aten._scaled_dot_product_efficient_attention]
            buf4 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf2, (2, 8, 32, 64), (49152, 64, 1536, 1), 512), reinterpret_tensor(buf2, (2, 8, 32, 64), (49152, 64, 1536, 1), 1024), reinterpret_tensor(buf2, (2, 8, 32, 64), (49152, 64, 1536, 1), 0), reinterpret_tensor(buf3, (2, 8, 32, 32), (0, 1024, 32, 1), 0), False, scale=1.0)
            del buf3
            buf5 = buf4[0]
            assert_tensor_metadata(buf5, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf5, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf4
            buf10 = reinterpret_tensor(buf1, (64, 512), (512, 1), 0); del buf1  # reuse
            # Topologically Sorted Source Nodes: [inputs_embeds, flatten, transpose_3, reshape_1, attn_output_4, add_4], Original ATen: [aten.embedding, aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(reinterpret_tensor(buf9, (64, 512), (512, 1), 0), reinterpret_tensor(buf5, (64, 512), (512, 1), 0), _frozen_param134, alpha=1, beta=1, out=buf10)
            del buf5
            buf12 = buf9; del buf9  # reuse
            # Topologically Sorted Source Nodes: [attention_output, pow_2, variance_1, add_5, rsqrt_1, hidden_states_2, forwarded_states], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_2.run(buf10, _frozen_param7, buf12, 64, 512, stream=raw_stream0)
            buf13 = empty_strided_cuda((64, 2048), (2048, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attention_output, pow_2, variance_1, add_5, rsqrt_1, hidden_states_2, forwarded_states, hidden_states_3], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf12, (64, 512), (512, 1), 0), _frozen_param135, out=buf13)
            buf14 = reinterpret_tensor(buf13, (2, 32, 2048), (65536, 2048, 1), 0); del buf13  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_3, hidden_states_4], Original ATen: [aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_relu_3.run(buf14, 131072, stream=raw_stream0)
            buf15 = reinterpret_tensor(buf12, (64, 512), (512, 1), 0); del buf12  # reuse
            # Topologically Sorted Source Nodes: [attention_output, flatten_2, hidden_states_3, hidden_states_4, hidden_states_6, add_6], Original ATen: [aten.view, aten._unsafe_view, aten.relu, aten.add]
            extern_kernels.addmm(buf10, reinterpret_tensor(buf14, (64, 2048), (2048, 1), 0), _frozen_param136, alpha=1, beta=1, out=buf15)
            buf17 = reinterpret_tensor(buf10, (2, 32, 512), (16384, 512, 1), 0); del buf10  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_7, pow_3, variance_2, add_7, rsqrt_2, hidden_states_8, normed_hidden_states_1], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_2.run(buf15, _frozen_param10, buf17, 64, 512, stream=raw_stream0)
            buf18 = buf2; del buf2  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_7, pow_3, variance_2, add_7, rsqrt_2, hidden_states_8, normed_hidden_states_1, linear_6], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf17, (64, 512), (512, 1), 0), _frozen_param228, out=buf18)
            # Topologically Sorted Source Nodes: [arange, memory_position, context_position, relative_position, gt, to_1, relative_buckets, relative_position_1, is_small, float_1, truediv, log, truediv_1, mul_3, to_2, relative_position_if_large, full_like, relative_position_if_large_1, where, relative_buckets_1, values, permute, values_1, attention_mask, attn_output, linear_6, view_3, query_states_1, linear_7, view_4, key_states_1, linear_8, view_5, value_states_1, attn_output_5], Original ATen: [aten.arange, aten.unsqueeze, aten.add, aten.sub, aten.gt, aten._to_copy, aten.abs, aten.lt, aten.div, aten.log, aten.mul, aten.full_like, aten.minimum, aten.where, aten.embedding, aten.permute, aten.clone, aten.expand, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf20 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf18, (2, 8, 32, 64), (49152, 64, 1536, 1), 512), reinterpret_tensor(buf18, (2, 8, 32, 64), (49152, 64, 1536, 1), 1024), reinterpret_tensor(buf18, (2, 8, 32, 64), (49152, 64, 1536, 1), 0), reinterpret_tensor(buf19, (2, 8, 32, 32), (0, 1024, 32, 1), 0), False, scale=1.0)
            del buf19
            buf21 = buf20[0]
            assert_tensor_metadata(buf21, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf21, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf20
            buf25 = reinterpret_tensor(buf17, (64, 512), (512, 1), 0); del buf17  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_7, flatten_4, transpose_7, reshape_3, attn_output_9, add_8], Original ATen: [aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(buf15, reinterpret_tensor(buf21, (64, 512), (512, 1), 0), _frozen_param140, alpha=1, beta=1, out=buf25)
            del buf15
            buf27 = reinterpret_tensor(buf21, (2, 32, 512), (16384, 512, 1), 0); del buf21  # reuse
            # Topologically Sorted Source Nodes: [attention_output_1, pow_4, variance_3, add_9, rsqrt_3, hidden_states_9, forwarded_states_1], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_2.run(buf25, _frozen_param15, buf27, 64, 512, stream=raw_stream0)
            buf28 = reinterpret_tensor(buf14, (64, 2048), (2048, 1), 0); del buf14  # reuse
            # Topologically Sorted Source Nodes: [attention_output_1, pow_4, variance_3, add_9, rsqrt_3, hidden_states_9, forwarded_states_1, hidden_states_10], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf27, (64, 512), (512, 1), 0), _frozen_param141, out=buf28)
            buf29 = reinterpret_tensor(buf28, (2, 32, 2048), (65536, 2048, 1), 0); del buf28  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_10, hidden_states_11], Original ATen: [aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_relu_3.run(buf29, 131072, stream=raw_stream0)
            buf30 = reinterpret_tensor(buf27, (64, 512), (512, 1), 0); del buf27  # reuse
            # Topologically Sorted Source Nodes: [attention_output_1, flatten_6, hidden_states_10, hidden_states_11, hidden_states_13, add_10], Original ATen: [aten.view, aten._unsafe_view, aten.relu, aten.add]
            extern_kernels.addmm(buf25, reinterpret_tensor(buf29, (64, 2048), (2048, 1), 0), _frozen_param142, alpha=1, beta=1, out=buf30)
            buf32 = reinterpret_tensor(buf25, (2, 32, 512), (16384, 512, 1), 0); del buf25  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_14, pow_5, variance_4, add_11, rsqrt_4, hidden_states_15, normed_hidden_states_2], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_2.run(buf30, _frozen_param18, buf32, 64, 512, stream=raw_stream0)
            buf33 = buf18; del buf18  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_14, pow_5, variance_4, add_11, rsqrt_4, hidden_states_15, normed_hidden_states_2, linear_12], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf32, (64, 512), (512, 1), 0), _frozen_param229, out=buf33)
            # Topologically Sorted Source Nodes: [arange, memory_position, context_position, relative_position, gt, to_1, relative_buckets, relative_position_1, is_small, float_1, truediv, log, truediv_1, mul_3, to_2, relative_position_if_large, full_like, relative_position_if_large_1, where, relative_buckets_1, values, permute, values_1, attention_mask, attn_output, linear_12, view_6, query_states_2, linear_13, view_7, key_states_2, linear_14, view_8, value_states_2, attn_output_10], Original ATen: [aten.arange, aten.unsqueeze, aten.add, aten.sub, aten.gt, aten._to_copy, aten.abs, aten.lt, aten.div, aten.log, aten.mul, aten.full_like, aten.minimum, aten.where, aten.embedding, aten.permute, aten.clone, aten.expand, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf35 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf33, (2, 8, 32, 64), (49152, 64, 1536, 1), 512), reinterpret_tensor(buf33, (2, 8, 32, 64), (49152, 64, 1536, 1), 1024), reinterpret_tensor(buf33, (2, 8, 32, 64), (49152, 64, 1536, 1), 0), reinterpret_tensor(buf34, (2, 8, 32, 32), (0, 1024, 32, 1), 0), False, scale=1.0)
            del buf34
            buf36 = buf35[0]
            assert_tensor_metadata(buf36, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf36, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf35
            buf40 = reinterpret_tensor(buf32, (64, 512), (512, 1), 0); del buf32  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_14, flatten_8, transpose_11, reshape_5, attn_output_14, add_12], Original ATen: [aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(buf30, reinterpret_tensor(buf36, (64, 512), (512, 1), 0), _frozen_param146, alpha=1, beta=1, out=buf40)
            del buf30
            buf42 = reinterpret_tensor(buf36, (2, 32, 512), (16384, 512, 1), 0); del buf36  # reuse
            # Topologically Sorted Source Nodes: [attention_output_2, pow_6, variance_5, add_13, rsqrt_5, hidden_states_16, forwarded_states_2], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_2.run(buf40, _frozen_param23, buf42, 64, 512, stream=raw_stream0)
            buf43 = reinterpret_tensor(buf29, (64, 2048), (2048, 1), 0); del buf29  # reuse
            # Topologically Sorted Source Nodes: [attention_output_2, pow_6, variance_5, add_13, rsqrt_5, hidden_states_16, forwarded_states_2, hidden_states_17], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf42, (64, 512), (512, 1), 0), _frozen_param147, out=buf43)
            buf44 = reinterpret_tensor(buf43, (2, 32, 2048), (65536, 2048, 1), 0); del buf43  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_17, hidden_states_18], Original ATen: [aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_relu_3.run(buf44, 131072, stream=raw_stream0)
            buf45 = reinterpret_tensor(buf42, (64, 512), (512, 1), 0); del buf42  # reuse
            # Topologically Sorted Source Nodes: [attention_output_2, flatten_10, hidden_states_17, hidden_states_18, hidden_states_20, add_14], Original ATen: [aten.view, aten._unsafe_view, aten.relu, aten.add]
            extern_kernels.addmm(buf40, reinterpret_tensor(buf44, (64, 2048), (2048, 1), 0), _frozen_param148, alpha=1, beta=1, out=buf45)
            buf47 = reinterpret_tensor(buf40, (2, 32, 512), (16384, 512, 1), 0); del buf40  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_21, pow_7, variance_6, add_15, rsqrt_6, hidden_states_22, normed_hidden_states_3], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_2.run(buf45, _frozen_param26, buf47, 64, 512, stream=raw_stream0)
            buf48 = buf33; del buf33  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_21, pow_7, variance_6, add_15, rsqrt_6, hidden_states_22, normed_hidden_states_3, linear_18], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf47, (64, 512), (512, 1), 0), _frozen_param230, out=buf48)
            # Topologically Sorted Source Nodes: [arange, memory_position, context_position, relative_position, gt, to_1, relative_buckets, relative_position_1, is_small, float_1, truediv, log, truediv_1, mul_3, to_2, relative_position_if_large, full_like, relative_position_if_large_1, where, relative_buckets_1, values, permute, values_1, attention_mask, attn_output, linear_18, view_9, query_states_3, linear_19, view_10, key_states_3, linear_20, view_11, value_states_3, attn_output_15], Original ATen: [aten.arange, aten.unsqueeze, aten.add, aten.sub, aten.gt, aten._to_copy, aten.abs, aten.lt, aten.div, aten.log, aten.mul, aten.full_like, aten.minimum, aten.where, aten.embedding, aten.permute, aten.clone, aten.expand, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf50 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf48, (2, 8, 32, 64), (49152, 64, 1536, 1), 512), reinterpret_tensor(buf48, (2, 8, 32, 64), (49152, 64, 1536, 1), 1024), reinterpret_tensor(buf48, (2, 8, 32, 64), (49152, 64, 1536, 1), 0), reinterpret_tensor(buf49, (2, 8, 32, 32), (0, 1024, 32, 1), 0), False, scale=1.0)
            del buf49
            buf51 = buf50[0]
            assert_tensor_metadata(buf51, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf51, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf50
            buf55 = reinterpret_tensor(buf47, (64, 512), (512, 1), 0); del buf47  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_21, flatten_12, transpose_15, reshape_7, attn_output_19, add_16], Original ATen: [aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(buf45, reinterpret_tensor(buf51, (64, 512), (512, 1), 0), _frozen_param152, alpha=1, beta=1, out=buf55)
            del buf45
            buf57 = reinterpret_tensor(buf51, (2, 32, 512), (16384, 512, 1), 0); del buf51  # reuse
            # Topologically Sorted Source Nodes: [attention_output_3, pow_8, variance_7, add_17, rsqrt_7, hidden_states_23, forwarded_states_3], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_2.run(buf55, _frozen_param31, buf57, 64, 512, stream=raw_stream0)
            buf58 = reinterpret_tensor(buf44, (64, 2048), (2048, 1), 0); del buf44  # reuse
            # Topologically Sorted Source Nodes: [attention_output_3, pow_8, variance_7, add_17, rsqrt_7, hidden_states_23, forwarded_states_3, hidden_states_24], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf57, (64, 512), (512, 1), 0), _frozen_param153, out=buf58)
            buf59 = reinterpret_tensor(buf58, (2, 32, 2048), (65536, 2048, 1), 0); del buf58  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_24, hidden_states_25], Original ATen: [aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_relu_3.run(buf59, 131072, stream=raw_stream0)
            buf60 = reinterpret_tensor(buf57, (64, 512), (512, 1), 0); del buf57  # reuse
            # Topologically Sorted Source Nodes: [attention_output_3, flatten_14, hidden_states_24, hidden_states_25, hidden_states_27, add_18], Original ATen: [aten.view, aten._unsafe_view, aten.relu, aten.add]
            extern_kernels.addmm(buf55, reinterpret_tensor(buf59, (64, 2048), (2048, 1), 0), _frozen_param154, alpha=1, beta=1, out=buf60)
            buf62 = reinterpret_tensor(buf55, (2, 32, 512), (16384, 512, 1), 0); del buf55  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_28, pow_9, variance_8, add_19, rsqrt_8, hidden_states_29, normed_hidden_states_4], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_2.run(buf60, _frozen_param34, buf62, 64, 512, stream=raw_stream0)
            buf63 = buf48; del buf48  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_28, pow_9, variance_8, add_19, rsqrt_8, hidden_states_29, normed_hidden_states_4, linear_24], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf62, (64, 512), (512, 1), 0), _frozen_param231, out=buf63)
            # Topologically Sorted Source Nodes: [arange, memory_position, context_position, relative_position, gt, to_1, relative_buckets, relative_position_1, is_small, float_1, truediv, log, truediv_1, mul_3, to_2, relative_position_if_large, full_like, relative_position_if_large_1, where, relative_buckets_1, values, permute, values_1, attention_mask, attn_output, linear_24, view_12, query_states_4, linear_25, view_13, key_states_4, linear_26, view_14, value_states_4, attn_output_20], Original ATen: [aten.arange, aten.unsqueeze, aten.add, aten.sub, aten.gt, aten._to_copy, aten.abs, aten.lt, aten.div, aten.log, aten.mul, aten.full_like, aten.minimum, aten.where, aten.embedding, aten.permute, aten.clone, aten.expand, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf65 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf63, (2, 8, 32, 64), (49152, 64, 1536, 1), 512), reinterpret_tensor(buf63, (2, 8, 32, 64), (49152, 64, 1536, 1), 1024), reinterpret_tensor(buf63, (2, 8, 32, 64), (49152, 64, 1536, 1), 0), reinterpret_tensor(buf64, (2, 8, 32, 32), (0, 1024, 32, 1), 0), False, scale=1.0)
            del buf64
            buf66 = buf65[0]
            assert_tensor_metadata(buf66, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf66, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf65
            buf70 = reinterpret_tensor(buf62, (64, 512), (512, 1), 0); del buf62  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_28, flatten_16, transpose_19, reshape_9, attn_output_24, add_20], Original ATen: [aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(buf60, reinterpret_tensor(buf66, (64, 512), (512, 1), 0), _frozen_param158, alpha=1, beta=1, out=buf70)
            del buf60
            buf72 = reinterpret_tensor(buf66, (2, 32, 512), (16384, 512, 1), 0); del buf66  # reuse
            # Topologically Sorted Source Nodes: [attention_output_4, pow_10, variance_9, add_21, rsqrt_9, hidden_states_30, forwarded_states_4], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_2.run(buf70, _frozen_param39, buf72, 64, 512, stream=raw_stream0)
            buf73 = reinterpret_tensor(buf59, (64, 2048), (2048, 1), 0); del buf59  # reuse
            # Topologically Sorted Source Nodes: [attention_output_4, pow_10, variance_9, add_21, rsqrt_9, hidden_states_30, forwarded_states_4, hidden_states_31], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf72, (64, 512), (512, 1), 0), _frozen_param159, out=buf73)
            buf74 = reinterpret_tensor(buf73, (2, 32, 2048), (65536, 2048, 1), 0); del buf73  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_31, hidden_states_32], Original ATen: [aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_relu_3.run(buf74, 131072, stream=raw_stream0)
            buf75 = reinterpret_tensor(buf72, (64, 512), (512, 1), 0); del buf72  # reuse
            # Topologically Sorted Source Nodes: [attention_output_4, flatten_18, hidden_states_31, hidden_states_32, hidden_states_34, add_22], Original ATen: [aten.view, aten._unsafe_view, aten.relu, aten.add]
            extern_kernels.addmm(buf70, reinterpret_tensor(buf74, (64, 2048), (2048, 1), 0), _frozen_param160, alpha=1, beta=1, out=buf75)
            buf77 = reinterpret_tensor(buf70, (2, 32, 512), (16384, 512, 1), 0); del buf70  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_35, pow_11, variance_10, add_23, rsqrt_10, hidden_states_36, normed_hidden_states_5], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_2.run(buf75, _frozen_param42, buf77, 64, 512, stream=raw_stream0)
            buf78 = buf63; del buf63  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_35, pow_11, variance_10, add_23, rsqrt_10, hidden_states_36, normed_hidden_states_5, linear_30], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf77, (64, 512), (512, 1), 0), _frozen_param232, out=buf78)
            # Topologically Sorted Source Nodes: [arange, memory_position, context_position, relative_position, gt, to_1, relative_buckets, relative_position_1, is_small, float_1, truediv, log, truediv_1, mul_3, to_2, relative_position_if_large, full_like, relative_position_if_large_1, where, relative_buckets_1, values, permute, values_1, attention_mask, attn_output, linear_30, view_15, query_states_5, linear_31, view_16, key_states_5, linear_32, view_17, value_states_5, attn_output_25], Original ATen: [aten.arange, aten.unsqueeze, aten.add, aten.sub, aten.gt, aten._to_copy, aten.abs, aten.lt, aten.div, aten.log, aten.mul, aten.full_like, aten.minimum, aten.where, aten.embedding, aten.permute, aten.clone, aten.expand, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf80 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf78, (2, 8, 32, 64), (49152, 64, 1536, 1), 512), reinterpret_tensor(buf78, (2, 8, 32, 64), (49152, 64, 1536, 1), 1024), reinterpret_tensor(buf78, (2, 8, 32, 64), (49152, 64, 1536, 1), 0), reinterpret_tensor(buf79, (2, 8, 32, 32), (0, 1024, 32, 1), 0), False, scale=1.0)
            del buf79
            buf81 = buf80[0]
            assert_tensor_metadata(buf81, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf81, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf80
            buf88 = empty_strided_cuda((1, 8, 16, 16), (0, 256, 16, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_36, view_18, query_states_6, linear_37, view_19, key_states_6, linear_38, view_20, value_states_6, arange_2, context_position_1, memory_position_1, causal_mask, causal_mask_1, relative_position_2, zeros_like, min_2, relative_position_3, is_small_1, float_2, truediv_2, log_1, truediv_3, mul_30, to_16, relative_position_if_large_2, full_like_1, relative_position_if_large_3, relative_buckets_2, values_2, permute_1, values_3, position_bias_mask, attention_mask_6, attn_output_30], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.arange, aten.add, aten.unsqueeze, aten.ge, aten.sub, aten.zeros_like, aten.minimum, aten.neg, aten.lt, aten._to_copy, aten.div, aten.log, aten.mul, aten.full_like, aten.embedding, aten.permute, aten.scalar_tensor, aten.where, aten.clone, aten.expand, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_clone_div_embedding_expand_full_like_ge_log_lt_minimum_mul_neg_permute_scalar_tensor_split_with_sizes_sub_transpose_unsqueeze_view_where_zeros_like_4.run(_frozen_param55, buf88, 2048, stream=raw_stream0)
            buf86 = empty_strided_cuda((2, 16, 512), (8192, 512, 1), torch.float32)
            buf106 = empty_strided_cuda((2, 16, 512), (8192, 512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [getitem, inputs_embeds_1, pow_14, variance_13, add_28, rsqrt_13, hidden_states_47, normed_hidden_states_6], Original ATen: [aten.slice, aten.embedding, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_embedding_mean_mul_pow_rsqrt_slice_5.run(arg131_1, _frozen_param0, _frozen_param51, buf86, buf106, 32, 512, stream=raw_stream0)
            del arg131_1
            buf87 = empty_strided_cuda((32, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [getitem, inputs_embeds_1, pow_14, variance_13, add_28, rsqrt_13, hidden_states_47, normed_hidden_states_6, linear_36], Original ATen: [aten.slice, aten.embedding, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf86, (32, 512), (512, 1), 0), _frozen_param233, out=buf87)
            # Topologically Sorted Source Nodes: [linear_36, view_18, query_states_6, linear_37, view_19, key_states_6, linear_38, view_20, value_states_6, arange_2, context_position_1, memory_position_1, causal_mask, causal_mask_1, relative_position_2, zeros_like, min_2, relative_position_3, is_small_1, float_2, truediv_2, log_1, truediv_3, mul_30, to_16, relative_position_if_large_2, full_like_1, relative_position_if_large_3, relative_buckets_2, values_2, permute_1, values_3, position_bias_mask, attention_mask_6, attn_output_30], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.arange, aten.add, aten.unsqueeze, aten.ge, aten.sub, aten.zeros_like, aten.minimum, aten.neg, aten.lt, aten._to_copy, aten.div, aten.log, aten.mul, aten.full_like, aten.embedding, aten.permute, aten.scalar_tensor, aten.where, aten.clone, aten.expand, aten._scaled_dot_product_efficient_attention]
            buf89 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf87, (2, 8, 16, 64), (24576, 64, 1536, 1), 512), reinterpret_tensor(buf87, (2, 8, 16, 64), (24576, 64, 1536, 1), 1024), reinterpret_tensor(buf87, (2, 8, 16, 64), (24576, 64, 1536, 1), 0), reinterpret_tensor(buf88, (2, 8, 16, 16), (0, 256, 16, 1), 0), False, scale=1.0)
            buf90 = buf89[0]
            assert_tensor_metadata(buf90, (2, 8, 16, 64), (8192, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf90, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf89
            buf107 = reinterpret_tensor(buf86, (32, 512), (512, 1), 0); del buf86  # reuse
            # Topologically Sorted Source Nodes: [getitem, inputs_embeds_1, flatten_24, transpose_27, reshape_13, attn_output_34, add_32], Original ATen: [aten.slice, aten.embedding, aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(reinterpret_tensor(buf106, (32, 512), (512, 1), 0), reinterpret_tensor(buf90, (32, 512), (512, 1), 0), _frozen_param170, alpha=1, beta=1, out=buf107)
            buf109 = reinterpret_tensor(buf90, (2, 16, 512), (8192, 512, 1), 0); del buf90  # reuse
            # Topologically Sorted Source Nodes: [attention_output_6, pow_15, variance_14, add_33, rsqrt_14, hidden_states_48, normed_hidden_states_7], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_6.run(buf107, _frozen_param57, buf109, 32, 512, stream=raw_stream0)
            buf110 = reinterpret_tensor(buf106, (32, 512), (512, 1), 0); del buf106  # reuse
            # Topologically Sorted Source Nodes: [attention_output_6, pow_15, variance_14, add_33, rsqrt_14, hidden_states_48, normed_hidden_states_7, linear_40], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf109, (32, 512), (512, 1), 0), _frozen_param171, out=buf110)
            del buf109
            buf94 = reinterpret_tensor(buf77, (64, 512), (512, 1), 0); del buf77  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_35, flatten_20, transpose_23, reshape_11, attn_output_29, add_24], Original ATen: [aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(buf75, reinterpret_tensor(buf81, (64, 512), (512, 1), 0), _frozen_param164, alpha=1, beta=1, out=buf94)
            del buf75
            buf96 = reinterpret_tensor(buf81, (2, 32, 512), (16384, 512, 1), 0); del buf81  # reuse
            # Topologically Sorted Source Nodes: [attention_output_5, pow_12, variance_11, add_25, rsqrt_11, hidden_states_37, forwarded_states_5], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_2.run(buf94, _frozen_param47, buf96, 64, 512, stream=raw_stream0)
            buf97 = reinterpret_tensor(buf74, (64, 2048), (2048, 1), 0); del buf74  # reuse
            # Topologically Sorted Source Nodes: [attention_output_5, pow_12, variance_11, add_25, rsqrt_11, hidden_states_37, forwarded_states_5, hidden_states_38], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf96, (64, 512), (512, 1), 0), _frozen_param165, out=buf97)
            buf98 = reinterpret_tensor(buf97, (2, 32, 2048), (65536, 2048, 1), 0); del buf97  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_38, hidden_states_39], Original ATen: [aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_relu_3.run(buf98, 131072, stream=raw_stream0)
            buf99 = reinterpret_tensor(buf96, (64, 512), (512, 1), 0); del buf96  # reuse
            # Topologically Sorted Source Nodes: [attention_output_5, flatten_22, hidden_states_38, hidden_states_39, hidden_states_41, add_26], Original ATen: [aten.view, aten._unsafe_view, aten.relu, aten.add]
            extern_kernels.addmm(buf94, reinterpret_tensor(buf98, (64, 2048), (2048, 1), 0), _frozen_param166, alpha=1, beta=1, out=buf99)
            del buf94
            del buf98
            buf101 = reinterpret_tensor(buf99, (2, 32, 512), (16384, 512, 1), 0); del buf99  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_42, pow_13, variance_12, add_27, rsqrt_12, hidden_states_43, hidden_states_44], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_7.run(buf101, _frozen_param50, 64, 512, stream=raw_stream0)
            buf105 = buf78; del buf78  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_42, pow_13, variance_12, add_27, rsqrt_12, hidden_states_43, hidden_states_44, linear_41], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf101, (64, 512), (512, 1), 0), _frozen_param242, out=buf105)
            # Topologically Sorted Source Nodes: [linear_40, view_22, query_states_7, linear_41, view_23, key_states_7, linear_42, view_24, value_states_7, attn_output_35], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf111 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf110, (2, 8, 16, 64), (8192, 64, 512, 1), 0), reinterpret_tensor(buf105, (2, 8, 32, 64), (49152, 64, 1536, 1), 512), reinterpret_tensor(buf105, (2, 8, 32, 64), (49152, 64, 1536, 1), 1024), None, False, scale=1.0)
            buf112 = buf111[0]
            assert_tensor_metadata(buf112, (2, 8, 16, 64), (8192, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf112, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf111
            buf125 = buf88; del buf88  # reuse
            buf149 = empty_strided_cuda((1, 8, 16, 16), (0, 256, 16, 1), torch.float32)
            buf173 = empty_strided_cuda((1, 8, 16, 16), (0, 256, 16, 1), torch.float32)
            buf197 = empty_strided_cuda((1, 8, 16, 16), (0, 256, 16, 1), torch.float32)
            # Topologically Sorted Source Nodes: [arange_2, context_position_1, memory_position_1, causal_mask, causal_mask_1, relative_position_2, zeros_like, min_2, relative_position_3, is_small_1, float_2, truediv_2, log_1, truediv_3, mul_30, to_16, relative_position_if_large_2, full_like_1, relative_position_if_large_3, relative_buckets_2, values_2, permute_1, values_3, position_bias_mask, attention_mask_6, attn_output_30, linear_46, view_25, query_states_8, linear_47, view_26, key_states_8, linear_48, view_27, value_states_8, attn_output_40, linear_56, view_32, query_states_10, linear_57, view_33, key_states_10, linear_58, view_34, value_states_10, attn_output_50, linear_66, view_39, query_states_12, linear_67, view_40, key_states_12, linear_68, view_41, value_states_12, attn_output_60, linear_76, view_46, query_states_14, linear_77, view_47, key_states_14, linear_78, view_48, value_states_14, attn_output_70], Original ATen: [aten.arange, aten.add, aten.unsqueeze, aten.ge, aten.view, aten.sub, aten.zeros_like, aten.minimum, aten.neg, aten.lt, aten._to_copy, aten.div, aten.log, aten.mul, aten.full_like, aten.embedding, aten.permute, aten.scalar_tensor, aten.where, aten.clone, aten.expand, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_clone_div_embedding_expand_full_like_ge_log_lt_minimum_mul_neg_permute_scalar_tensor_split_with_sizes_sub_transpose_unsqueeze_view_where_zeros_like_8.run(_frozen_param55, buf125, buf149, buf173, buf197, 2048, stream=raw_stream0)
            buf116 = buf110; del buf110  # reuse
            # Topologically Sorted Source Nodes: [attention_output_6, flatten_26, transpose_31, reshape_15, attn_output_39, add_34], Original ATen: [aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(buf107, reinterpret_tensor(buf112, (32, 512), (512, 1), 0), _frozen_param174, alpha=1, beta=1, out=buf116)
            del buf107
            buf118 = reinterpret_tensor(buf112, (2, 16, 512), (8192, 512, 1), 0); del buf112  # reuse
            # Topologically Sorted Source Nodes: [layer_output, pow_16, variance_15, add_35, rsqrt_15, hidden_states_49, forwarded_states_6], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_6.run(buf116, _frozen_param62, buf118, 32, 512, stream=raw_stream0)
            buf119 = empty_strided_cuda((32, 2048), (2048, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_output, pow_16, variance_15, add_35, rsqrt_15, hidden_states_49, forwarded_states_6, hidden_states_50], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf118, (32, 512), (512, 1), 0), _frozen_param175, out=buf119)
            buf120 = reinterpret_tensor(buf119, (2, 16, 2048), (32768, 2048, 1), 0); del buf119  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_50, hidden_states_51], Original ATen: [aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_relu_9.run(buf120, 65536, stream=raw_stream0)
            buf121 = reinterpret_tensor(buf118, (32, 512), (512, 1), 0); del buf118  # reuse
            # Topologically Sorted Source Nodes: [layer_output, flatten_28, hidden_states_50, hidden_states_51, hidden_states_53, add_36], Original ATen: [aten.view, aten._unsafe_view, aten.relu, aten.add]
            extern_kernels.addmm(buf116, reinterpret_tensor(buf120, (32, 2048), (2048, 1), 0), _frozen_param176, alpha=1, beta=1, out=buf121)
            buf123 = reinterpret_tensor(buf116, (2, 16, 512), (8192, 512, 1), 0); del buf116  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_54, pow_17, variance_16, add_37, rsqrt_16, hidden_states_55, normed_hidden_states_8], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_6.run(buf121, _frozen_param65, buf123, 32, 512, stream=raw_stream0)
            buf124 = buf87; del buf87  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_54, pow_17, variance_16, add_37, rsqrt_16, hidden_states_55, normed_hidden_states_8, linear_46], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf123, (32, 512), (512, 1), 0), _frozen_param234, out=buf124)
            # Topologically Sorted Source Nodes: [arange_2, context_position_1, memory_position_1, causal_mask, causal_mask_1, relative_position_2, zeros_like, min_2, relative_position_3, is_small_1, float_2, truediv_2, log_1, truediv_3, mul_30, to_16, relative_position_if_large_2, full_like_1, relative_position_if_large_3, relative_buckets_2, values_2, permute_1, values_3, position_bias_mask, attention_mask_6, attn_output_30, linear_46, view_25, query_states_8, linear_47, view_26, key_states_8, linear_48, view_27, value_states_8, attn_output_40], Original ATen: [aten.arange, aten.add, aten.unsqueeze, aten.ge, aten.view, aten.sub, aten.zeros_like, aten.minimum, aten.neg, aten.lt, aten._to_copy, aten.div, aten.log, aten.mul, aten.full_like, aten.embedding, aten.permute, aten.scalar_tensor, aten.where, aten.clone, aten.expand, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf126 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf124, (2, 8, 16, 64), (24576, 64, 1536, 1), 512), reinterpret_tensor(buf124, (2, 8, 16, 64), (24576, 64, 1536, 1), 1024), reinterpret_tensor(buf124, (2, 8, 16, 64), (24576, 64, 1536, 1), 0), reinterpret_tensor(buf125, (2, 8, 16, 16), (0, 256, 16, 1), 0), False, scale=1.0)
            del buf125
            buf127 = buf126[0]
            assert_tensor_metadata(buf127, (2, 8, 16, 64), (8192, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf127, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf126
            buf131 = reinterpret_tensor(buf123, (32, 512), (512, 1), 0); del buf123  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_54, flatten_30, transpose_35, reshape_17, attn_output_44, add_38], Original ATen: [aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(buf121, reinterpret_tensor(buf127, (32, 512), (512, 1), 0), _frozen_param180, alpha=1, beta=1, out=buf131)
            buf133 = reinterpret_tensor(buf127, (2, 16, 512), (8192, 512, 1), 0); del buf127  # reuse
            # Topologically Sorted Source Nodes: [attention_output_7, pow_18, variance_17, add_39, rsqrt_17, hidden_states_56, normed_hidden_states_9], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_6.run(buf131, _frozen_param70, buf133, 32, 512, stream=raw_stream0)
            buf134 = buf121; del buf121  # reuse
            # Topologically Sorted Source Nodes: [attention_output_7, pow_18, variance_17, add_39, rsqrt_17, hidden_states_56, normed_hidden_states_9, linear_50], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf133, (32, 512), (512, 1), 0), _frozen_param181, out=buf134)
            del buf133
            buf104 = empty_strided_cuda((64, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_42, pow_13, variance_12, add_27, rsqrt_12, hidden_states_43, hidden_states_44, linear_41], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf101, (64, 512), (512, 1), 0), _frozen_param241, out=buf104)
            # Topologically Sorted Source Nodes: [linear_50, view_29, query_states_9, linear_51, view_30, key_states_9, linear_52, view_31, value_states_9, attn_output_45], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf135 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf134, (2, 8, 16, 64), (8192, 64, 512, 1), 0), reinterpret_tensor(buf104, (2, 8, 32, 64), (49152, 64, 1536, 1), 512), reinterpret_tensor(buf104, (2, 8, 32, 64), (49152, 64, 1536, 1), 1024), None, False, scale=1.0)
            buf136 = buf135[0]
            assert_tensor_metadata(buf136, (2, 8, 16, 64), (8192, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf136, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf135
            buf140 = buf134; del buf134  # reuse
            # Topologically Sorted Source Nodes: [attention_output_7, flatten_32, transpose_39, reshape_19, attn_output_49, add_40], Original ATen: [aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(buf131, reinterpret_tensor(buf136, (32, 512), (512, 1), 0), _frozen_param184, alpha=1, beta=1, out=buf140)
            del buf131
            buf142 = reinterpret_tensor(buf136, (2, 16, 512), (8192, 512, 1), 0); del buf136  # reuse
            # Topologically Sorted Source Nodes: [layer_output_1, pow_19, variance_18, add_41, rsqrt_18, hidden_states_57, forwarded_states_7], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_6.run(buf140, _frozen_param75, buf142, 32, 512, stream=raw_stream0)
            buf143 = reinterpret_tensor(buf120, (32, 2048), (2048, 1), 0); del buf120  # reuse
            # Topologically Sorted Source Nodes: [layer_output_1, pow_19, variance_18, add_41, rsqrt_18, hidden_states_57, forwarded_states_7, hidden_states_58], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf142, (32, 512), (512, 1), 0), _frozen_param185, out=buf143)
            buf144 = reinterpret_tensor(buf143, (2, 16, 2048), (32768, 2048, 1), 0); del buf143  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_58, hidden_states_59], Original ATen: [aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_relu_9.run(buf144, 65536, stream=raw_stream0)
            buf145 = reinterpret_tensor(buf142, (32, 512), (512, 1), 0); del buf142  # reuse
            # Topologically Sorted Source Nodes: [layer_output_1, flatten_34, hidden_states_58, hidden_states_59, hidden_states_61, add_42], Original ATen: [aten.view, aten._unsafe_view, aten.relu, aten.add]
            extern_kernels.addmm(buf140, reinterpret_tensor(buf144, (32, 2048), (2048, 1), 0), _frozen_param186, alpha=1, beta=1, out=buf145)
            buf147 = reinterpret_tensor(buf140, (2, 16, 512), (8192, 512, 1), 0); del buf140  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_62, pow_20, variance_19, add_43, rsqrt_19, hidden_states_63, normed_hidden_states_10], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_6.run(buf145, _frozen_param78, buf147, 32, 512, stream=raw_stream0)
            buf148 = buf124; del buf124  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_62, pow_20, variance_19, add_43, rsqrt_19, hidden_states_63, normed_hidden_states_10, linear_56], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf147, (32, 512), (512, 1), 0), _frozen_param235, out=buf148)
            # Topologically Sorted Source Nodes: [arange_2, context_position_1, memory_position_1, causal_mask, causal_mask_1, relative_position_2, zeros_like, min_2, relative_position_3, is_small_1, float_2, truediv_2, log_1, truediv_3, mul_30, to_16, relative_position_if_large_2, full_like_1, relative_position_if_large_3, relative_buckets_2, values_2, permute_1, values_3, position_bias_mask, attention_mask_6, attn_output_30, linear_56, view_32, query_states_10, linear_57, view_33, key_states_10, linear_58, view_34, value_states_10, attn_output_50], Original ATen: [aten.arange, aten.add, aten.unsqueeze, aten.ge, aten.view, aten.sub, aten.zeros_like, aten.minimum, aten.neg, aten.lt, aten._to_copy, aten.div, aten.log, aten.mul, aten.full_like, aten.embedding, aten.permute, aten.scalar_tensor, aten.where, aten.clone, aten.expand, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf150 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf148, (2, 8, 16, 64), (24576, 64, 1536, 1), 512), reinterpret_tensor(buf148, (2, 8, 16, 64), (24576, 64, 1536, 1), 1024), reinterpret_tensor(buf148, (2, 8, 16, 64), (24576, 64, 1536, 1), 0), reinterpret_tensor(buf149, (2, 8, 16, 16), (0, 256, 16, 1), 0), False, scale=1.0)
            del buf148
            del buf149
            buf151 = buf150[0]
            assert_tensor_metadata(buf151, (2, 8, 16, 64), (8192, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf151, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf150
            buf155 = reinterpret_tensor(buf147, (32, 512), (512, 1), 0); del buf147  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_62, flatten_36, transpose_43, reshape_21, attn_output_54, add_44], Original ATen: [aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(buf145, reinterpret_tensor(buf151, (32, 512), (512, 1), 0), _frozen_param190, alpha=1, beta=1, out=buf155)
            buf157 = reinterpret_tensor(buf151, (2, 16, 512), (8192, 512, 1), 0); del buf151  # reuse
            # Topologically Sorted Source Nodes: [attention_output_8, pow_21, variance_20, add_45, rsqrt_20, hidden_states_64, normed_hidden_states_11], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_6.run(buf155, _frozen_param83, buf157, 32, 512, stream=raw_stream0)
            buf158 = buf145; del buf145  # reuse
            # Topologically Sorted Source Nodes: [attention_output_8, pow_21, variance_20, add_45, rsqrt_20, hidden_states_64, normed_hidden_states_11, linear_60], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf157, (32, 512), (512, 1), 0), _frozen_param191, out=buf158)
            del buf157
            buf103 = empty_strided_cuda((64, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_42, pow_13, variance_12, add_27, rsqrt_12, hidden_states_43, hidden_states_44, linear_41], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf101, (64, 512), (512, 1), 0), _frozen_param239, out=buf103)
            # Topologically Sorted Source Nodes: [linear_60, view_36, query_states_11, linear_61, view_37, key_states_11, linear_62, view_38, value_states_11, attn_output_55], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf159 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf158, (2, 8, 16, 64), (8192, 64, 512, 1), 0), reinterpret_tensor(buf103, (2, 8, 32, 64), (49152, 64, 1536, 1), 512), reinterpret_tensor(buf103, (2, 8, 32, 64), (49152, 64, 1536, 1), 1024), None, False, scale=1.0)
            buf160 = buf159[0]
            assert_tensor_metadata(buf160, (2, 8, 16, 64), (8192, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf160, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf159
            buf164 = buf158; del buf158  # reuse
            # Topologically Sorted Source Nodes: [attention_output_8, flatten_38, transpose_47, reshape_23, attn_output_59, add_46], Original ATen: [aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(buf155, reinterpret_tensor(buf160, (32, 512), (512, 1), 0), _frozen_param194, alpha=1, beta=1, out=buf164)
            del buf155
            buf166 = reinterpret_tensor(buf160, (2, 16, 512), (8192, 512, 1), 0); del buf160  # reuse
            # Topologically Sorted Source Nodes: [layer_output_2, pow_22, variance_21, add_47, rsqrt_21, hidden_states_65, forwarded_states_8], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_6.run(buf164, _frozen_param88, buf166, 32, 512, stream=raw_stream0)
            buf167 = reinterpret_tensor(buf144, (32, 2048), (2048, 1), 0); del buf144  # reuse
            # Topologically Sorted Source Nodes: [layer_output_2, pow_22, variance_21, add_47, rsqrt_21, hidden_states_65, forwarded_states_8, hidden_states_66], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf166, (32, 512), (512, 1), 0), _frozen_param195, out=buf167)
            buf168 = reinterpret_tensor(buf167, (2, 16, 2048), (32768, 2048, 1), 0); del buf167  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_66, hidden_states_67], Original ATen: [aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_relu_9.run(buf168, 65536, stream=raw_stream0)
            buf169 = reinterpret_tensor(buf166, (32, 512), (512, 1), 0); del buf166  # reuse
            # Topologically Sorted Source Nodes: [layer_output_2, flatten_40, hidden_states_66, hidden_states_67, hidden_states_69, add_48], Original ATen: [aten.view, aten._unsafe_view, aten.relu, aten.add]
            extern_kernels.addmm(buf164, reinterpret_tensor(buf168, (32, 2048), (2048, 1), 0), _frozen_param196, alpha=1, beta=1, out=buf169)
            buf171 = reinterpret_tensor(buf164, (2, 16, 512), (8192, 512, 1), 0); del buf164  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_70, pow_23, variance_22, add_49, rsqrt_22, hidden_states_71, normed_hidden_states_12], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_6.run(buf169, _frozen_param91, buf171, 32, 512, stream=raw_stream0)
            buf172 = empty_strided_cuda((32, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_70, pow_23, variance_22, add_49, rsqrt_22, hidden_states_71, normed_hidden_states_12, linear_66], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf171, (32, 512), (512, 1), 0), _frozen_param236, out=buf172)
            # Topologically Sorted Source Nodes: [arange_2, context_position_1, memory_position_1, causal_mask, causal_mask_1, relative_position_2, zeros_like, min_2, relative_position_3, is_small_1, float_2, truediv_2, log_1, truediv_3, mul_30, to_16, relative_position_if_large_2, full_like_1, relative_position_if_large_3, relative_buckets_2, values_2, permute_1, values_3, position_bias_mask, attention_mask_6, attn_output_30, linear_66, view_39, query_states_12, linear_67, view_40, key_states_12, linear_68, view_41, value_states_12, attn_output_60], Original ATen: [aten.arange, aten.add, aten.unsqueeze, aten.ge, aten.view, aten.sub, aten.zeros_like, aten.minimum, aten.neg, aten.lt, aten._to_copy, aten.div, aten.log, aten.mul, aten.full_like, aten.embedding, aten.permute, aten.scalar_tensor, aten.where, aten.clone, aten.expand, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf174 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf172, (2, 8, 16, 64), (24576, 64, 1536, 1), 512), reinterpret_tensor(buf172, (2, 8, 16, 64), (24576, 64, 1536, 1), 1024), reinterpret_tensor(buf172, (2, 8, 16, 64), (24576, 64, 1536, 1), 0), reinterpret_tensor(buf173, (2, 8, 16, 16), (0, 256, 16, 1), 0), False, scale=1.0)
            del buf172
            del buf173
            buf175 = buf174[0]
            assert_tensor_metadata(buf175, (2, 8, 16, 64), (8192, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf175, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf174
            buf179 = reinterpret_tensor(buf171, (32, 512), (512, 1), 0); del buf171  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_70, flatten_42, transpose_51, reshape_25, attn_output_64, add_50], Original ATen: [aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(buf169, reinterpret_tensor(buf175, (32, 512), (512, 1), 0), _frozen_param200, alpha=1, beta=1, out=buf179)
            buf181 = reinterpret_tensor(buf175, (2, 16, 512), (8192, 512, 1), 0); del buf175  # reuse
            # Topologically Sorted Source Nodes: [attention_output_9, pow_24, variance_23, add_51, rsqrt_23, hidden_states_72, normed_hidden_states_13], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_6.run(buf179, _frozen_param96, buf181, 32, 512, stream=raw_stream0)
            buf182 = buf169; del buf169  # reuse
            # Topologically Sorted Source Nodes: [attention_output_9, pow_24, variance_23, add_51, rsqrt_23, hidden_states_72, normed_hidden_states_13, linear_70], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf181, (32, 512), (512, 1), 0), _frozen_param201, out=buf182)
            del buf181
            buf102 = empty_strided_cuda((64, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_42, pow_13, variance_12, add_27, rsqrt_12, hidden_states_43, hidden_states_44, linear_41], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf101, (64, 512), (512, 1), 0), _frozen_param238, out=buf102)
            del buf101
            # Topologically Sorted Source Nodes: [linear_70, view_43, query_states_13, linear_71, view_44, key_states_13, linear_72, view_45, value_states_13, attn_output_65], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf183 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf182, (2, 8, 16, 64), (8192, 64, 512, 1), 0), reinterpret_tensor(buf102, (2, 8, 32, 64), (49152, 64, 1536, 1), 512), reinterpret_tensor(buf102, (2, 8, 32, 64), (49152, 64, 1536, 1), 1024), None, False, scale=1.0)
            buf184 = buf183[0]
            assert_tensor_metadata(buf184, (2, 8, 16, 64), (8192, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf184, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf183
            buf188 = buf182; del buf182  # reuse
            # Topologically Sorted Source Nodes: [attention_output_9, flatten_44, transpose_55, reshape_27, attn_output_69, add_52], Original ATen: [aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(buf179, reinterpret_tensor(buf184, (32, 512), (512, 1), 0), _frozen_param204, alpha=1, beta=1, out=buf188)
            del buf179
            buf190 = reinterpret_tensor(buf184, (2, 16, 512), (8192, 512, 1), 0); del buf184  # reuse
            # Topologically Sorted Source Nodes: [layer_output_3, pow_25, variance_24, add_53, rsqrt_24, hidden_states_73, forwarded_states_9], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_6.run(buf188, _frozen_param101, buf190, 32, 512, stream=raw_stream0)
            buf191 = reinterpret_tensor(buf168, (32, 2048), (2048, 1), 0); del buf168  # reuse
            # Topologically Sorted Source Nodes: [layer_output_3, pow_25, variance_24, add_53, rsqrt_24, hidden_states_73, forwarded_states_9, hidden_states_74], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf190, (32, 512), (512, 1), 0), _frozen_param205, out=buf191)
            del buf190
            buf192 = reinterpret_tensor(buf191, (2, 16, 2048), (32768, 2048, 1), 0); del buf191  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_74, hidden_states_75], Original ATen: [aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_relu_9.run(buf192, 65536, stream=raw_stream0)
            buf193 = empty_strided_cuda((32, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_output_3, flatten_46, hidden_states_74, hidden_states_75, hidden_states_77, add_54], Original ATen: [aten.view, aten._unsafe_view, aten.relu, aten.add]
            extern_kernels.addmm(buf188, reinterpret_tensor(buf192, (32, 2048), (2048, 1), 0), _frozen_param206, alpha=1, beta=1, out=buf193)
            del buf192
            buf195 = reinterpret_tensor(buf188, (2, 16, 512), (8192, 512, 1), 0); del buf188  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_78, pow_26, variance_25, add_55, rsqrt_25, hidden_states_79, normed_hidden_states_14], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_6.run(buf193, _frozen_param104, buf195, 32, 512, stream=raw_stream0)
            buf196 = empty_strided_cuda((32, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_78, pow_26, variance_25, add_55, rsqrt_25, hidden_states_79, normed_hidden_states_14, linear_76], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf195, (32, 512), (512, 1), 0), _frozen_param237, out=buf196)
            # Topologically Sorted Source Nodes: [arange_2, context_position_1, memory_position_1, causal_mask, causal_mask_1, relative_position_2, zeros_like, min_2, relative_position_3, is_small_1, float_2, truediv_2, log_1, truediv_3, mul_30, to_16, relative_position_if_large_2, full_like_1, relative_position_if_large_3, relative_buckets_2, values_2, permute_1, values_3, position_bias_mask, attention_mask_6, attn_output_30, linear_76, view_46, query_states_14, linear_77, view_47, key_states_14, linear_78, view_48, value_states_14, attn_output_70], Original ATen: [aten.arange, aten.add, aten.unsqueeze, aten.ge, aten.view, aten.sub, aten.zeros_like, aten.minimum, aten.neg, aten.lt, aten._to_copy, aten.div, aten.log, aten.mul, aten.full_like, aten.embedding, aten.permute, aten.scalar_tensor, aten.where, aten.clone, aten.expand, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf198 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf196, (2, 8, 16, 64), (24576, 64, 1536, 1), 512), reinterpret_tensor(buf196, (2, 8, 16, 64), (24576, 64, 1536, 1), 1024), reinterpret_tensor(buf196, (2, 8, 16, 64), (24576, 64, 1536, 1), 0), reinterpret_tensor(buf197, (2, 8, 16, 16), (0, 256, 16, 1), 0), False, scale=1.0)
            buf199 = buf198[0]
            assert_tensor_metadata(buf199, (2, 8, 16, 64), (8192, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf199, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf198
            buf203 = reinterpret_tensor(buf195, (32, 512), (512, 1), 0); del buf195  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_78, flatten_48, transpose_59, reshape_29, attn_output_74, add_56], Original ATen: [aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(buf193, reinterpret_tensor(buf199, (32, 512), (512, 1), 0), _frozen_param210, alpha=1, beta=1, out=buf203)
            buf205 = reinterpret_tensor(buf199, (2, 16, 512), (8192, 512, 1), 0); del buf199  # reuse
            # Topologically Sorted Source Nodes: [attention_output_10, pow_27, variance_26, add_57, rsqrt_26, hidden_states_80, normed_hidden_states_15], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_6.run(buf203, _frozen_param109, buf205, 32, 512, stream=raw_stream0)
            buf206 = buf193; del buf193  # reuse
            # Topologically Sorted Source Nodes: [attention_output_10, pow_27, variance_26, add_57, rsqrt_26, hidden_states_80, normed_hidden_states_15, linear_80], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf205, (32, 512), (512, 1), 0), _frozen_param211, out=buf206)
            del buf205
            # Topologically Sorted Source Nodes: [linear_80, view_50, query_states_15, linear_81, view_51, key_states_15, linear_82, view_52, value_states_15, attn_output_75], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf207 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf206, (2, 8, 16, 64), (8192, 64, 512, 1), 0), reinterpret_tensor(buf102, (2, 8, 32, 64), (49152, 64, 1536, 1), 0), reinterpret_tensor(buf103, (2, 8, 32, 64), (49152, 64, 1536, 1), 0), None, False, scale=1.0)
            del buf102
            del buf103
            buf208 = buf207[0]
            assert_tensor_metadata(buf208, (2, 8, 16, 64), (8192, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf208, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf207
            buf221 = buf197; del buf197  # reuse
            # Topologically Sorted Source Nodes: [arange_2, context_position_1, memory_position_1, causal_mask, causal_mask_1, relative_position_2, zeros_like, min_2, relative_position_3, is_small_1, float_2, truediv_2, log_1, truediv_3, mul_30, to_16, relative_position_if_large_2, full_like_1, relative_position_if_large_3, relative_buckets_2, values_2, permute_1, values_3, position_bias_mask, attention_mask_6, attn_output_30, linear_86, view_53, query_states_16, linear_87, view_54, key_states_16, linear_88, view_55, value_states_16, attn_output_80], Original ATen: [aten.arange, aten.add, aten.unsqueeze, aten.ge, aten.view, aten.sub, aten.zeros_like, aten.minimum, aten.neg, aten.lt, aten._to_copy, aten.div, aten.log, aten.mul, aten.full_like, aten.embedding, aten.permute, aten.scalar_tensor, aten.where, aten.clone, aten.expand, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_clone_div_embedding_expand_full_like_ge_log_lt_minimum_mul_neg_permute_scalar_tensor_split_with_sizes_sub_transpose_unsqueeze_view_where_zeros_like_4.run(_frozen_param55, buf221, 2048, stream=raw_stream0)
            buf212 = buf206; del buf206  # reuse
            # Topologically Sorted Source Nodes: [attention_output_10, flatten_50, transpose_63, reshape_31, attn_output_79, add_58], Original ATen: [aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(buf203, reinterpret_tensor(buf208, (32, 512), (512, 1), 0), _frozen_param214, alpha=1, beta=1, out=buf212)
            del buf203
            buf214 = reinterpret_tensor(buf208, (2, 16, 512), (8192, 512, 1), 0); del buf208  # reuse
            # Topologically Sorted Source Nodes: [layer_output_4, pow_28, variance_27, add_59, rsqrt_27, hidden_states_81, forwarded_states_10], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_6.run(buf212, _frozen_param114, buf214, 32, 512, stream=raw_stream0)
            buf215 = empty_strided_cuda((32, 2048), (2048, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_output_4, pow_28, variance_27, add_59, rsqrt_27, hidden_states_81, forwarded_states_10, hidden_states_82], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf214, (32, 512), (512, 1), 0), _frozen_param215, out=buf215)
            buf216 = reinterpret_tensor(buf215, (2, 16, 2048), (32768, 2048, 1), 0); del buf215  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_82, hidden_states_83], Original ATen: [aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_relu_9.run(buf216, 65536, stream=raw_stream0)
            buf217 = reinterpret_tensor(buf214, (32, 512), (512, 1), 0); del buf214  # reuse
            # Topologically Sorted Source Nodes: [layer_output_4, flatten_52, hidden_states_82, hidden_states_83, hidden_states_85, add_60], Original ATen: [aten.view, aten._unsafe_view, aten.relu, aten.add]
            extern_kernels.addmm(buf212, reinterpret_tensor(buf216, (32, 2048), (2048, 1), 0), _frozen_param216, alpha=1, beta=1, out=buf217)
            buf219 = reinterpret_tensor(buf212, (2, 16, 512), (8192, 512, 1), 0); del buf212  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_86, pow_29, variance_28, add_61, rsqrt_28, hidden_states_87, normed_hidden_states_16], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_6.run(buf217, _frozen_param117, buf219, 32, 512, stream=raw_stream0)
            buf220 = buf196; del buf196  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_86, pow_29, variance_28, add_61, rsqrt_28, hidden_states_87, normed_hidden_states_16, linear_86], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf219, (32, 512), (512, 1), 0), _frozen_param240, out=buf220)
            # Topologically Sorted Source Nodes: [arange_2, context_position_1, memory_position_1, causal_mask, causal_mask_1, relative_position_2, zeros_like, min_2, relative_position_3, is_small_1, float_2, truediv_2, log_1, truediv_3, mul_30, to_16, relative_position_if_large_2, full_like_1, relative_position_if_large_3, relative_buckets_2, values_2, permute_1, values_3, position_bias_mask, attention_mask_6, attn_output_30, linear_86, view_53, query_states_16, linear_87, view_54, key_states_16, linear_88, view_55, value_states_16, attn_output_80], Original ATen: [aten.arange, aten.add, aten.unsqueeze, aten.ge, aten.view, aten.sub, aten.zeros_like, aten.minimum, aten.neg, aten.lt, aten._to_copy, aten.div, aten.log, aten.mul, aten.full_like, aten.embedding, aten.permute, aten.scalar_tensor, aten.where, aten.clone, aten.expand, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf222 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf220, (2, 8, 16, 64), (24576, 64, 1536, 1), 512), reinterpret_tensor(buf220, (2, 8, 16, 64), (24576, 64, 1536, 1), 1024), reinterpret_tensor(buf220, (2, 8, 16, 64), (24576, 64, 1536, 1), 0), reinterpret_tensor(buf221, (2, 8, 16, 16), (0, 256, 16, 1), 0), False, scale=1.0)
            del buf220
            del buf221
            buf223 = buf222[0]
            assert_tensor_metadata(buf223, (2, 8, 16, 64), (8192, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf223, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf222
            buf227 = reinterpret_tensor(buf219, (32, 512), (512, 1), 0); del buf219  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_86, flatten_54, transpose_67, reshape_33, attn_output_84, add_62], Original ATen: [aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(buf217, reinterpret_tensor(buf223, (32, 512), (512, 1), 0), _frozen_param220, alpha=1, beta=1, out=buf227)
            buf229 = reinterpret_tensor(buf223, (2, 16, 512), (8192, 512, 1), 0); del buf223  # reuse
            # Topologically Sorted Source Nodes: [attention_output_11, pow_30, variance_29, add_63, rsqrt_29, hidden_states_88, normed_hidden_states_17], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_6.run(buf227, _frozen_param122, buf229, 32, 512, stream=raw_stream0)
            buf230 = buf217; del buf217  # reuse
            # Topologically Sorted Source Nodes: [attention_output_11, pow_30, variance_29, add_63, rsqrt_29, hidden_states_88, normed_hidden_states_17, linear_90], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf229, (32, 512), (512, 1), 0), _frozen_param221, out=buf230)
            del buf229
            # Topologically Sorted Source Nodes: [linear_90, view_57, query_states_17, linear_91, view_58, key_states_17, linear_92, view_59, value_states_17, attn_output_85], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf231 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf230, (2, 8, 16, 64), (8192, 64, 512, 1), 0), reinterpret_tensor(buf104, (2, 8, 32, 64), (49152, 64, 1536, 1), 0), reinterpret_tensor(buf105, (2, 8, 32, 64), (49152, 64, 1536, 1), 0), None, False, scale=1.0)
            del buf104
            del buf105
            buf232 = buf231[0]
            assert_tensor_metadata(buf232, (2, 8, 16, 64), (8192, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf232, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf231
            buf236 = buf230; del buf230  # reuse
            # Topologically Sorted Source Nodes: [attention_output_11, flatten_56, transpose_71, reshape_35, attn_output_89, add_64], Original ATen: [aten.view, aten.transpose, aten.add]
            extern_kernels.addmm(buf227, reinterpret_tensor(buf232, (32, 512), (512, 1), 0), _frozen_param224, alpha=1, beta=1, out=buf236)
            del buf227
            buf238 = reinterpret_tensor(buf232, (2, 16, 512), (8192, 512, 1), 0); del buf232  # reuse
            # Topologically Sorted Source Nodes: [layer_output_5, pow_31, variance_30, add_65, rsqrt_30, hidden_states_89, forwarded_states_11], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_6.run(buf236, _frozen_param127, buf238, 32, 512, stream=raw_stream0)
            buf239 = reinterpret_tensor(buf216, (32, 2048), (2048, 1), 0); del buf216  # reuse
            # Topologically Sorted Source Nodes: [layer_output_5, pow_31, variance_30, add_65, rsqrt_30, hidden_states_89, forwarded_states_11, hidden_states_90], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf238, (32, 512), (512, 1), 0), _frozen_param225, out=buf239)
            buf240 = reinterpret_tensor(buf239, (2, 16, 2048), (32768, 2048, 1), 0); del buf239  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_90, hidden_states_91], Original ATen: [aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_relu_9.run(buf240, 65536, stream=raw_stream0)
            buf241 = reinterpret_tensor(buf238, (32, 512), (512, 1), 0); del buf238  # reuse
            # Topologically Sorted Source Nodes: [layer_output_5, flatten_58, hidden_states_90, hidden_states_91, hidden_states_93, add_66], Original ATen: [aten.view, aten._unsafe_view, aten.relu, aten.add]
            extern_kernels.addmm(buf236, reinterpret_tensor(buf240, (32, 2048), (2048, 1), 0), _frozen_param226, alpha=1, beta=1, out=buf241)
            del buf236
            del buf240
            buf243 = reinterpret_tensor(buf241, (2, 16, 512), (8192, 512, 1), 0); del buf241  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_94, pow_32, variance_31, add_67, rsqrt_31, hidden_states_95, hidden_states_96], Original ATen: [aten.view, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_pow_rsqrt_view_10.run(buf243, _frozen_param130, 32, 512, stream=raw_stream0)
        return (buf243, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    global _frozen_param0
    _frozen_param0 = rand_strided((32128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param1
    _frozen_param1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param5
    _frozen_param5 = rand_strided((32, 8), (8, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param7
    _frozen_param7 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param10
    _frozen_param10 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param15
    _frozen_param15 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param18
    _frozen_param18 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param23
    _frozen_param23 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param26
    _frozen_param26 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param31
    _frozen_param31 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param34
    _frozen_param34 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param39
    _frozen_param39 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param42
    _frozen_param42 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param47
    _frozen_param47 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param50
    _frozen_param50 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param51
    _frozen_param51 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param55
    _frozen_param55 = rand_strided((32, 8), (8, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param57
    _frozen_param57 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param62
    _frozen_param62 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param65
    _frozen_param65 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param70
    _frozen_param70 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param75
    _frozen_param75 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param78
    _frozen_param78 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param83
    _frozen_param83 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param88
    _frozen_param88 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param91
    _frozen_param91 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param96
    _frozen_param96 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param101
    _frozen_param101 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param104
    _frozen_param104 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param109
    _frozen_param109 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param114
    _frozen_param114 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param117
    _frozen_param117 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param122
    _frozen_param122 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param127
    _frozen_param127 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param130
    _frozen_param130 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param227
    _frozen_param227 = rand_strided((512, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param134
    _frozen_param134 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param135
    _frozen_param135 = rand_strided((512, 2048), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param136
    _frozen_param136 = rand_strided((2048, 512), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param228
    _frozen_param228 = rand_strided((512, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param140
    _frozen_param140 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param141
    _frozen_param141 = rand_strided((512, 2048), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param142
    _frozen_param142 = rand_strided((2048, 512), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param229
    _frozen_param229 = rand_strided((512, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param146
    _frozen_param146 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param147
    _frozen_param147 = rand_strided((512, 2048), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param148
    _frozen_param148 = rand_strided((2048, 512), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param230
    _frozen_param230 = rand_strided((512, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param152
    _frozen_param152 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param153
    _frozen_param153 = rand_strided((512, 2048), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param154
    _frozen_param154 = rand_strided((2048, 512), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param231
    _frozen_param231 = rand_strided((512, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param158
    _frozen_param158 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param159
    _frozen_param159 = rand_strided((512, 2048), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param160
    _frozen_param160 = rand_strided((2048, 512), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param232
    _frozen_param232 = rand_strided((512, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param164
    _frozen_param164 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param165
    _frozen_param165 = rand_strided((512, 2048), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param166
    _frozen_param166 = rand_strided((2048, 512), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param233
    _frozen_param233 = rand_strided((512, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param170
    _frozen_param170 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param171
    _frozen_param171 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param174
    _frozen_param174 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param175
    _frozen_param175 = rand_strided((512, 2048), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param176
    _frozen_param176 = rand_strided((2048, 512), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param234
    _frozen_param234 = rand_strided((512, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param180
    _frozen_param180 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param181
    _frozen_param181 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param184
    _frozen_param184 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param185
    _frozen_param185 = rand_strided((512, 2048), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param186
    _frozen_param186 = rand_strided((2048, 512), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param235
    _frozen_param235 = rand_strided((512, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param190
    _frozen_param190 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param191
    _frozen_param191 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param194
    _frozen_param194 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param195
    _frozen_param195 = rand_strided((512, 2048), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param196
    _frozen_param196 = rand_strided((2048, 512), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param236
    _frozen_param236 = rand_strided((512, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param200
    _frozen_param200 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param201
    _frozen_param201 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param204
    _frozen_param204 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param205
    _frozen_param205 = rand_strided((512, 2048), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param206
    _frozen_param206 = rand_strided((2048, 512), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param237
    _frozen_param237 = rand_strided((512, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param210
    _frozen_param210 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param211
    _frozen_param211 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param238
    _frozen_param238 = rand_strided((512, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param239
    _frozen_param239 = rand_strided((512, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param214
    _frozen_param214 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param215
    _frozen_param215 = rand_strided((512, 2048), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param216
    _frozen_param216 = rand_strided((2048, 512), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param240
    _frozen_param240 = rand_strided((512, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param220
    _frozen_param220 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param221
    _frozen_param221 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param241
    _frozen_param241 = rand_strided((512, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param242
    _frozen_param242 = rand_strided((512, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param224
    _frozen_param224 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param225
    _frozen_param225 = rand_strided((512, 2048), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param226
    _frozen_param226 = rand_strided((2048, 512), (1, 2048), device='cuda:0', dtype=torch.float32)
    arg131_1 = rand_strided((2, 32), (32, 1), device='cuda:0', dtype=torch.int64)
    return [arg131_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))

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
_frozen_param0 = None  # device(type='cuda', index=0) torch.float32 (32128, 512) (512, 1) 7e08e57acfb0
_frozen_param1 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7e08e55abe30
_frozen_param5 = None  # device(type='cuda', index=0) torch.float32 (32, 8) (8, 1) 7e08e55abfb0
_frozen_param7 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7e08e55abf50
_frozen_param10 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7e08e55aba70
_frozen_param15 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7e08e55ab830
_frozen_param18 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7e08e55ab590
_frozen_param23 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7e08e55ab710
_frozen_param26 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7e08e93494f0
_frozen_param31 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7e08e57ac890
_frozen_param34 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7e08e57aca10
_frozen_param39 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7e08e57acb30
_frozen_param42 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7e08e57acd10
_frozen_param47 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7e08e57ace30
_frozen_param50 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7e08e57acf50
_frozen_param51 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7e08e57ad0d0
_frozen_param55 = None  # device(type='cuda', index=0) torch.float32 (32, 8) (8, 1) 7e08e57ad010
_frozen_param57 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7e08e57ad3d0
_frozen_param62 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7e08e57ad310
_frozen_param65 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7e08e57ad610
_frozen_param70 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7e08f933db50
_frozen_param75 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7e08e57ad7f0
_frozen_param78 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7e08e57adaf0
_frozen_param83 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7e08e57adbb0
_frozen_param88 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7e08e57ade50
_frozen_param91 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7e08e57adfd0
_frozen_param96 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7e08f94ead50
_frozen_param101 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7e08e57ae270
_frozen_param104 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7e08e57ae330
_frozen_param109 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7e08e57ae5d0
_frozen_param114 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7e08e57ae810
_frozen_param117 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7e08e57ae990
_frozen_param122 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7e08e57aeab0
_frozen_param127 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7e08e57aec90
_frozen_param130 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7e08e57aedb0
_frozen_param227 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 7e0667283650
_frozen_param134 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7e0667557ad0
_frozen_param135 = None  # device(type='cuda', index=0) torch.float32 (512, 2048) (1, 512) 7e06675578d0
_frozen_param136 = None  # device(type='cuda', index=0) torch.float32 (2048, 512) (1, 2048) 7e0667557750
_frozen_param228 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 7e06672a7a50
_frozen_param140 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7e06675574d0
_frozen_param141 = None  # device(type='cuda', index=0) torch.float32 (512, 2048) (1, 512) 7e0667557f50
_frozen_param142 = None  # device(type='cuda', index=0) torch.float32 (2048, 512) (1, 2048) 7e0667478050
_frozen_param229 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 7e06672ea3d0
_frozen_param146 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7e0667557ed0
_frozen_param147 = None  # device(type='cuda', index=0) torch.float32 (512, 2048) (1, 512) 7e06674782d0
_frozen_param148 = None  # device(type='cuda', index=0) torch.float32 (2048, 512) (1, 2048) 7e0667478350
_frozen_param230 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 7e0667557250
_frozen_param152 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7e0667478250
_frozen_param153 = None  # device(type='cuda', index=0) torch.float32 (512, 2048) (1, 512) 7e06674785d0
_frozen_param154 = None  # device(type='cuda', index=0) torch.float32 (2048, 512) (1, 2048) 7e0667478650
_frozen_param231 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 7e0667557a50
_frozen_param158 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7e0667478550
_frozen_param159 = None  # device(type='cuda', index=0) torch.float32 (512, 2048) (1, 512) 7e06674788d0
_frozen_param160 = None  # device(type='cuda', index=0) torch.float32 (2048, 512) (1, 2048) 7e0667478950
_frozen_param232 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 7e06675554d0
_frozen_param164 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7e0667478850
_frozen_param165 = None  # device(type='cuda', index=0) torch.float32 (512, 2048) (1, 512) 7e0667478bd0
_frozen_param166 = None  # device(type='cuda', index=0) torch.float32 (2048, 512) (1, 2048) 7e0667478c50
_frozen_param233 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 7e0666918950
_frozen_param170 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7e0667478e50
_frozen_param171 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7e0667478ed0
_frozen_param174 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7e0667479050
_frozen_param175 = None  # device(type='cuda', index=0) torch.float32 (512, 2048) (1, 512) 7e06674790d0
_frozen_param176 = None  # device(type='cuda', index=0) torch.float32 (2048, 512) (1, 2048) 7e0667479150
_frozen_param234 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 7e0666918a50
_frozen_param180 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7e0667478b50
_frozen_param181 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7e06674793d0
_frozen_param184 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7e0667479350
_frozen_param185 = None  # device(type='cuda', index=0) torch.float32 (512, 2048) (1, 512) 7e06674795d0
_frozen_param186 = None  # device(type='cuda', index=0) torch.float32 (2048, 512) (1, 2048) 7e0667479650
_frozen_param235 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 7e0666918ad0
_frozen_param190 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7e0667479550
_frozen_param191 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7e06674798d0
_frozen_param194 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7e0667479850
_frozen_param195 = None  # device(type='cuda', index=0) torch.float32 (512, 2048) (1, 512) 7e0667479ad0
_frozen_param196 = None  # device(type='cuda', index=0) torch.float32 (2048, 512) (1, 2048) 7e0667479b50
_frozen_param236 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 7e0666918b50
_frozen_param200 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7e0667479a50
_frozen_param201 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7e0667479dd0
_frozen_param204 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7e0667479d50
_frozen_param205 = None  # device(type='cuda', index=0) torch.float32 (512, 2048) (1, 512) 7e0667479fd0
_frozen_param206 = None  # device(type='cuda', index=0) torch.float32 (2048, 512) (1, 2048) 7e066747a050
_frozen_param237 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 7e0666918bd0
_frozen_param210 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7e0667479f50
_frozen_param211 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7e066747a2d0
_frozen_param238 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 7e0666918c50
_frozen_param239 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 7e0666918cd0
_frozen_param214 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7e066747a250
_frozen_param215 = None  # device(type='cuda', index=0) torch.float32 (512, 2048) (1, 512) 7e066747a4d0
_frozen_param216 = None  # device(type='cuda', index=0) torch.float32 (2048, 512) (1, 2048) 7e066747a550
_frozen_param240 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 7e0666918d50
_frozen_param220 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7e066747a450
_frozen_param221 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7e066747a7d0
_frozen_param241 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 7e0666918dd0
_frozen_param242 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 7e0666918e50
_frozen_param224 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 7e066747a750
_frozen_param225 = None  # device(type='cuda', index=0) torch.float32 (512, 2048) (1, 512) 7e066747a9d0
_frozen_param226 = None  # device(type='cuda', index=0) torch.float32 (2048, 512) (1, 2048) 7e066747aa50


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
#   linear_12 => view_35
#   linear_13 => view_38
#   linear_14 => view_41
#   linear_18 => view_52
#   linear_19 => view_55
#   linear_2 => view_7
#   linear_20 => view_58
#   linear_24 => view_69
#   linear_25 => view_72
#   linear_26 => view_75
#   linear_30 => view_86
#   linear_31 => view_89
#   linear_32 => view_92
#   linear_6 => view_18
#   linear_7 => view_21
#   linear_8 => view_24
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
#   view_10 => view_56
#   view_11 => view_59
#   view_12 => view_70
#   view_13 => view_73
#   view_14 => view_76
#   view_15 => view_87
#   view_16 => view_90
#   view_17 => view_93
#   view_2 => view_8
#   view_3 => view_19
#   view_4 => view_22
#   view_5 => view_25
#   view_6 => view_36
#   view_7 => view_39
#   view_8 => view_42
#   view_9 => view_53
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
#   %view_18 : Tensor "f32[2, 32, 512][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_112, [2, 32, 512]), kwargs = {})
#   %view_19 : Tensor "f32[2, 32, 8, 64][49152, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_18, [2, 32, -1, 64]), kwargs = {})
#   %permute_12 : Tensor "f32[2, 8, 32, 64][49152, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_19, [0, 2, 1, 3]), kwargs = {})
#   %view_21 : Tensor "f32[2, 32, 512][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_113, [2, 32, 512]), kwargs = {})
#   %view_22 : Tensor "f32[2, 32, 8, 64][49152, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_21, [2, 32, -1, 64]), kwargs = {})
#   %permute_14 : Tensor "f32[2, 8, 32, 64][49152, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_22, [0, 2, 1, 3]), kwargs = {})
#   %view_24 : Tensor "f32[2, 32, 512][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_111, [2, 32, 512]), kwargs = {})
#   %view_25 : Tensor "f32[2, 32, 8, 64][49152, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_24, [2, 32, -1, 64]), kwargs = {})
#   %permute_16 : Tensor "f32[2, 8, 32, 64][49152, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_25, [0, 2, 1, 3]), kwargs = {})
#   %_scaled_dot_product_efficient_attention_1 : [num_users=1] = call_function[target=torch.ops.aten._scaled_dot_product_efficient_attention.default](args = (%permute_12, %permute_14, %permute_16, %expand, False), kwargs = {scale: 1.0})
#   %split_with_sizes_default_13 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%mm_default_13, [512, 512, 512], 1), kwargs = {})
#   %view_35 : Tensor "f32[2, 32, 512][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_109, [2, 32, 512]), kwargs = {})
#   %view_36 : Tensor "f32[2, 32, 8, 64][49152, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_35, [2, 32, -1, 64]), kwargs = {})
#   %permute_22 : Tensor "f32[2, 8, 32, 64][49152, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_36, [0, 2, 1, 3]), kwargs = {})
#   %view_38 : Tensor "f32[2, 32, 512][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_110, [2, 32, 512]), kwargs = {})
#   %view_39 : Tensor "f32[2, 32, 8, 64][49152, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_38, [2, 32, -1, 64]), kwargs = {})
#   %permute_24 : Tensor "f32[2, 8, 32, 64][49152, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_39, [0, 2, 1, 3]), kwargs = {})
#   %view_41 : Tensor "f32[2, 32, 512][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_108, [2, 32, 512]), kwargs = {})
#   %view_42 : Tensor "f32[2, 32, 8, 64][49152, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_41, [2, 32, -1, 64]), kwargs = {})
#   %permute_26 : Tensor "f32[2, 8, 32, 64][49152, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_42, [0, 2, 1, 3]), kwargs = {})
#   %_scaled_dot_product_efficient_attention_2 : [num_users=1] = call_function[target=torch.ops.aten._scaled_dot_product_efficient_attention.default](args = (%permute_22, %permute_24, %permute_26, %expand, False), kwargs = {scale: 1.0})
#   %split_with_sizes_default_12 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%mm_default_12, [512, 512, 512], 1), kwargs = {})
#   %view_52 : Tensor "f32[2, 32, 512][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_106, [2, 32, 512]), kwargs = {})
#   %view_53 : Tensor "f32[2, 32, 8, 64][49152, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_52, [2, 32, -1, 64]), kwargs = {})
#   %permute_32 : Tensor "f32[2, 8, 32, 64][49152, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_53, [0, 2, 1, 3]), kwargs = {})
#   %view_55 : Tensor "f32[2, 32, 512][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_107, [2, 32, 512]), kwargs = {})
#   %view_56 : Tensor "f32[2, 32, 8, 64][49152, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_55, [2, 32, -1, 64]), kwargs = {})
#   %permute_34 : Tensor "f32[2, 8, 32, 64][49152, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_56, [0, 2, 1, 3]), kwargs = {})
#   %view_58 : Tensor "f32[2, 32, 512][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_105, [2, 32, 512]), kwargs = {})
#   %view_59 : Tensor "f32[2, 32, 8, 64][49152, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_58, [2, 32, -1, 64]), kwargs = {})
#   %permute_36 : Tensor "f32[2, 8, 32, 64][49152, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_59, [0, 2, 1, 3]), kwargs = {})
#   %_scaled_dot_product_efficient_attention_3 : [num_users=1] = call_function[target=torch.ops.aten._scaled_dot_product_efficient_attention.default](args = (%permute_32, %permute_34, %permute_36, %expand, False), kwargs = {scale: 1.0})
#   %split_with_sizes_default_11 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%mm_default_11, [512, 512, 512], 1), kwargs = {})
#   %view_69 : Tensor "f32[2, 32, 512][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_103, [2, 32, 512]), kwargs = {})
#   %view_70 : Tensor "f32[2, 32, 8, 64][49152, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_69, [2, 32, -1, 64]), kwargs = {})
#   %permute_42 : Tensor "f32[2, 8, 32, 64][49152, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_70, [0, 2, 1, 3]), kwargs = {})
#   %view_72 : Tensor "f32[2, 32, 512][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_104, [2, 32, 512]), kwargs = {})
#   %view_73 : Tensor "f32[2, 32, 8, 64][49152, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_72, [2, 32, -1, 64]), kwargs = {})
#   %permute_44 : Tensor "f32[2, 8, 32, 64][49152, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_73, [0, 2, 1, 3]), kwargs = {})
#   %view_75 : Tensor "f32[2, 32, 512][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_102, [2, 32, 512]), kwargs = {})
#   %view_76 : Tensor "f32[2, 32, 8, 64][49152, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_75, [2, 32, -1, 64]), kwargs = {})
#   %permute_46 : Tensor "f32[2, 8, 32, 64][49152, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_76, [0, 2, 1, 3]), kwargs = {})
#   %_scaled_dot_product_efficient_attention_4 : [num_users=1] = call_function[target=torch.ops.aten._scaled_dot_product_efficient_attention.default](args = (%permute_42, %permute_44, %permute_46, %expand, False), kwargs = {scale: 1.0})
#   %split_with_sizes_default_10 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%mm_default_10, [512, 512, 512], 1), kwargs = {})
#   %view_86 : Tensor "f32[2, 32, 512][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_100, [2, 32, 512]), kwargs = {})
#   %view_87 : Tensor "f32[2, 32, 8, 64][49152, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_86, [2, 32, -1, 64]), kwargs = {})
#   %permute_52 : Tensor "f32[2, 8, 32, 64][49152, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_87, [0, 2, 1, 3]), kwargs = {})
#   %view_89 : Tensor "f32[2, 32, 512][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_101, [2, 32, 512]), kwargs = {})
#   %view_90 : Tensor "f32[2, 32, 8, 64][49152, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_89, [2, 32, -1, 64]), kwargs = {})
#   %permute_54 : Tensor "f32[2, 8, 32, 64][49152, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_90, [0, 2, 1, 3]), kwargs = {})
#   %view_92 : Tensor "f32[2, 32, 512][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_99, [2, 32, 512]), kwargs = {})
#   %view_93 : Tensor "f32[2, 32, 8, 64][49152, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_92, [2, 32, -1, 64]), kwargs = {})
#   %permute_56 : Tensor "f32[2, 8, 32, 64][49152, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_93, [0, 2, 1, 3]), kwargs = {})
#   %_scaled_dot_product_efficient_attention_5 : [num_users=1] = call_function[target=torch.ops.aten._scaled_dot_product_efficient_attention.default](args = (%permute_52, %permute_54, %permute_56, %expand, False), kwargs = {scale: 1.0})
#   return %buf3,%buf18,%buf34,%buf49,%buf65,%buf80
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


# kernel path: /workspace/work/survey/cache/ag/caguuz7ztfepy2qjdjrom3s2mjwlwn2aihapc7ppr5otdils2r3i.py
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
#   return %buf0,%mul_1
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
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_embedding_mean_mul_pow_rsqrt_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 512, 'r0_': 264192}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_embedding_mean_mul_pow_rsqrt_1(in_ptr0, in_ptr1, in_ptr2, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ls/clsgausieyjv4hgpfbswwgqbcqbatowfavxjuhm4m6rouefct34u.py
# Topologically Sorted Source Nodes: [inputs_embeds, attn_output_4, attention_output, pow_2, variance_1, add_5, rsqrt_1, hidden_states_2, forwarded_states], Original ATen: [aten.embedding, aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_5 => add_6
#   attention_output => add_5
#   attn_output_4 => view_12
#   forwarded_states => mul_5
#   hidden_states_2 => mul_4
#   inputs_embeds => embedding
#   pow_2 => pow_2
#   rsqrt_1 => rsqrt_1
#   variance_1 => mean_1
# Graph fragment:
#   %arg131_1 : Tensor "i64[2, 32][32, 1]cuda:0" = PlaceHolder[target=arg131_1]
#   %_frozen_param0 : Tensor "f32[32128, 512][512, 1]cuda:0" = PlaceHolder[target=_frozen_param0]
#   %mm_3 : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=mm_3]
#   %_frozen_param7 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param7]
#   %buf10 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf10]
#   %embedding : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.embedding.default](args = (%arg0_1, %arg131_1), kwargs = {})
#   %view_12 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_3, [2, 32, 512]), kwargs = {})
#   %add_5 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%embedding, %view_12), kwargs = {})
#   %pow_2 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%add_5, 2), kwargs = {})
#   %mean_1 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_2, [-1], True), kwargs = {})
#   %add_6 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_1, 1e-06), kwargs = {})
#   %rsqrt_1 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_6,), kwargs = {})
#   %mul_4 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_5, %rsqrt_1), kwargs = {})
#   %mul_5 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg7_1, %mul_4), kwargs = {})
#   return %buf10,%mul_5
triton_per_fused__unsafe_view_add_embedding_mean_mul_pow_rsqrt_2 = async_compile.triton('triton_per_fused__unsafe_view_add_embedding_mean_mul_pow_rsqrt_2', '''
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
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_embedding_mean_mul_pow_rsqrt_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 512, 'r0_': 395264}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_embedding_mean_mul_pow_rsqrt_2(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp3 = tl.load(in_ptr2 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp10 = tl.load(in_ptr3 + (r0_1), None, eviction_policy='evict_last')
    tl.device_assert(((0 <= tmp0) & (tmp0 < 32128)) | ~(xmask), "index out of bounds: 0 <= tmp0 < 32128")
    tmp2 = tl.load(in_ptr1 + (r0_1 + 512*tmp0), xmask, eviction_policy='evict_first', other=0.0)
    tmp4 = tmp2 + tmp3
    tmp5 = tmp4 * tmp4
    tmp6 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
    tmp8 = tl.where(xmask, tmp6, 0)
    tmp9 = tl.sum(tmp8, 1)[:, None].to(tl.float32)
    tmp11 = tl.full([1, 1], 512.0, tl.float32)
    tmp12 = (tmp9 / tmp11)
    tmp13 = tl.full([1, 1], 1e-06, tl.float32)
    tmp14 = tmp12 + tmp13
    tmp15 = libdevice.rsqrt(tmp14)
    tmp16 = tmp4 * tmp15
    tmp17 = tmp10 * tmp16
    tl.store(out_ptr1 + (r0_1 + 512*x0), tmp17, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/d2/cd2f6jri5bbw43rw3c56h2yhm5yr4kllgs72fnrb62us3vusr3ri.py
# Topologically Sorted Source Nodes: [hidden_states_3, hidden_states_4], Original ATen: [aten._unsafe_view, aten.relu]
# Source node to ATen node mapping:
#   hidden_states_3 => view_14
#   hidden_states_4 => relu
# Graph fragment:
#   %mm_4 : Tensor "f32[64, 2048][2048, 1]cuda:0" = PlaceHolder[target=mm_4]
#   %view_14 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_4, [2, 32, 2048]), kwargs = {})
#   %relu : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%view_14,), kwargs = {})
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


# kernel path: /workspace/work/survey/cache/sl/cslumbz4x4j6gvafbpdt5anelw7l3elortvv7iqh5wipg7amporo.py
# Topologically Sorted Source Nodes: [inputs_embeds, attn_output_4, attention_output, hidden_states_6, hidden_states_7, pow_3, variance_2, add_7, rsqrt_2, hidden_states_8, normed_hidden_states_1], Original ATen: [aten.embedding, aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_7 => add_8
#   attention_output => add_5
#   attn_output_4 => view_12
#   hidden_states_6 => view_16
#   hidden_states_7 => add_7
#   hidden_states_8 => mul_6
#   inputs_embeds => embedding
#   normed_hidden_states_1 => mul_7
#   pow_3 => pow_3
#   rsqrt_2 => rsqrt_2
#   variance_2 => mean_2
# Graph fragment:
#   %arg131_1 : Tensor "i64[2, 32][32, 1]cuda:0" = PlaceHolder[target=arg131_1]
#   %_frozen_param0 : Tensor "f32[32128, 512][512, 1]cuda:0" = PlaceHolder[target=_frozen_param0]
#   %mm_3 : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=mm_3]
#   %mm_5 : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=mm_5]
#   %_frozen_param10 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param10]
#   %buf15 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf15]
#   %embedding : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.embedding.default](args = (%arg0_1, %arg131_1), kwargs = {})
#   %view_12 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_3, [2, 32, 512]), kwargs = {})
#   %add_5 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%embedding, %view_12), kwargs = {})
#   %view_16 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_5, [2, 32, 512]), kwargs = {})
#   %add_7 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_5, %view_16), kwargs = {})
#   %pow_3 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%add_7, 2), kwargs = {})
#   %mean_2 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_3, [-1], True), kwargs = {})
#   %add_8 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_2, 1e-06), kwargs = {})
#   %rsqrt_2 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_8,), kwargs = {})
#   %mul_6 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_7, %rsqrt_2), kwargs = {})
#   %mul_7 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg10_1, %mul_6), kwargs = {})
#   return %buf15,%mul_7
triton_per_fused__unsafe_view_add_embedding_mean_mul_pow_rsqrt_4 = async_compile.triton('triton_per_fused__unsafe_view_add_embedding_mean_mul_pow_rsqrt_4', '''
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
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_embedding_mean_mul_pow_rsqrt_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 512, 'r0_': 526336}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_embedding_mean_mul_pow_rsqrt_4(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp3 = tl.load(in_ptr2 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp5 = tl.load(in_ptr3 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp12 = tl.load(in_ptr4 + (r0_1), None, eviction_policy='evict_last')
    tl.device_assert(((0 <= tmp0) & (tmp0 < 32128)) | ~(xmask), "index out of bounds: 0 <= tmp0 < 32128")
    tmp2 = tl.load(in_ptr1 + (r0_1 + 512*tmp0), xmask, eviction_policy='evict_first', other=0.0)
    tmp4 = tmp2 + tmp3
    tmp6 = tmp4 + tmp5
    tmp7 = tmp6 * tmp6
    tmp8 = tl.broadcast_to(tmp7, [XBLOCK, R0_BLOCK])
    tmp10 = tl.where(xmask, tmp8, 0)
    tmp11 = tl.sum(tmp10, 1)[:, None].to(tl.float32)
    tmp13 = tl.full([1, 1], 512.0, tl.float32)
    tmp14 = (tmp11 / tmp13)
    tmp15 = tl.full([1, 1], 1e-06, tl.float32)
    tmp16 = tmp14 + tmp15
    tmp17 = libdevice.rsqrt(tmp16)
    tmp18 = tmp6 * tmp17
    tmp19 = tmp12 * tmp18
    tl.store(out_ptr1 + (r0_1 + 512*x0), tmp19, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/i4/ci4tiufmiwtzq7fhfeeqxr5vn2of4abkn24yt3juajitjawjoy62.py
# Topologically Sorted Source Nodes: [inputs_embeds, attn_output_4, attention_output, hidden_states_6, hidden_states_7, attn_output_9, attention_output_1, pow_4, variance_3, add_9, rsqrt_3, hidden_states_9, forwarded_states_1], Original ATen: [aten.embedding, aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_9 => add_10
#   attention_output => add_5
#   attention_output_1 => add_9
#   attn_output_4 => view_12
#   attn_output_9 => view_29
#   forwarded_states_1 => mul_9
#   hidden_states_6 => view_16
#   hidden_states_7 => add_7
#   hidden_states_9 => mul_8
#   inputs_embeds => embedding
#   pow_4 => pow_4
#   rsqrt_3 => rsqrt_3
#   variance_3 => mean_3
# Graph fragment:
#   %arg131_1 : Tensor "i64[2, 32][32, 1]cuda:0" = PlaceHolder[target=arg131_1]
#   %_frozen_param0 : Tensor "f32[32128, 512][512, 1]cuda:0" = PlaceHolder[target=_frozen_param0]
#   %mm_3 : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=mm_3]
#   %mm_5 : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=mm_5]
#   %mm_9 : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=mm_9]
#   %add_9 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0" = PlaceHolder[target=add_9]
#   %_frozen_param15 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param15]
#   %buf26 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf26]
#   %embedding : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.embedding.default](args = (%arg0_1, %arg131_1), kwargs = {})
#   %view_12 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_3, [2, 32, 512]), kwargs = {})
#   %add_5 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%embedding, %view_12), kwargs = {})
#   %view_16 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_5, [2, 32, 512]), kwargs = {})
#   %add_7 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_5, %view_16), kwargs = {})
#   %view_29 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_9, [2, 32, 512]), kwargs = {})
#   %add_9 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_7, %view_29), kwargs = {})
#   %pow_4 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%add_9, 2), kwargs = {})
#   %mean_3 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_4, [-1], True), kwargs = {})
#   %add_10 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_3, 1e-06), kwargs = {})
#   %rsqrt_3 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_10,), kwargs = {})
#   %mul_8 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_9, %rsqrt_3), kwargs = {})
#   %mul_9 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg15_1, %mul_8), kwargs = {})
#   return %add_9,%buf26,%mul_9
triton_per_fused__unsafe_view_add_embedding_mean_mul_pow_rsqrt_5 = async_compile.triton('triton_per_fused__unsafe_view_add_embedding_mean_mul_pow_rsqrt_5', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_embedding_mean_mul_pow_rsqrt_5', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 2, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 512, 'r0_': 919552}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_embedding_mean_mul_pow_rsqrt_5(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp3 = tl.load(in_out_ptr0 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp5 = tl.load(in_ptr2 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp7 = tl.load(in_ptr3 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp14 = tl.load(in_ptr4 + (r0_1), None, eviction_policy='evict_last')
    tl.device_assert(((0 <= tmp0) & (tmp0 < 32128)) | ~(xmask), "index out of bounds: 0 <= tmp0 < 32128")
    tmp2 = tl.load(in_ptr1 + (r0_1 + 512*tmp0), xmask, eviction_policy='evict_first', other=0.0)
    tmp4 = tmp2 + tmp3
    tmp6 = tmp4 + tmp5
    tmp8 = tmp6 + tmp7
    tmp9 = tmp8 * tmp8
    tmp10 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
    tmp12 = tl.where(xmask, tmp10, 0)
    tmp13 = tl.sum(tmp12, 1)[:, None].to(tl.float32)
    tmp15 = tl.full([1, 1], 512.0, tl.float32)
    tmp16 = (tmp13 / tmp15)
    tmp17 = tl.full([1, 1], 1e-06, tl.float32)
    tmp18 = tmp16 + tmp17
    tmp19 = libdevice.rsqrt(tmp18)
    tmp20 = tmp8 * tmp19
    tmp21 = tmp14 * tmp20
    tl.store(in_out_ptr0 + (r0_1 + 512*x0), tmp8, xmask)
    tl.store(out_ptr1 + (r0_1 + 512*x0), tmp21, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/vc/cvcegt77aifs2a4havzlruqjcioa3e436ujo5itdno7bvsddghpv.py
# Topologically Sorted Source Nodes: [hidden_states_13, hidden_states_14, pow_5, variance_4, add_11, rsqrt_4, hidden_states_15, normed_hidden_states_2], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_11 => add_12
#   hidden_states_13 => view_33
#   hidden_states_14 => add_11
#   hidden_states_15 => mul_10
#   normed_hidden_states_2 => mul_11
#   pow_5 => pow_5
#   rsqrt_4 => rsqrt_4
#   variance_4 => mean_4
# Graph fragment:
#   %add_9 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0" = PlaceHolder[target=add_9]
#   %mm_11 : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=mm_11]
#   %_frozen_param18 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param18]
#   %buf31 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf31]
#   %view_33 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_11, [2, 32, 512]), kwargs = {})
#   %add_11 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_9, %view_33), kwargs = {})
#   %pow_5 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%add_11, 2), kwargs = {})
#   %mean_4 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_5, [-1], True), kwargs = {})
#   %add_12 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_4, 1e-06), kwargs = {})
#   %rsqrt_4 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_12,), kwargs = {})
#   %mul_10 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_11, %rsqrt_4), kwargs = {})
#   %mul_11 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg18_1, %mul_10), kwargs = {})
#   return %buf31,%mul_11
triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_6 = async_compile.triton('triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_6', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_6', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 526336}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_6(in_ptr0, in_ptr1, in_ptr2, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp1 = tl.load(in_ptr1 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp8 = tl.load(in_ptr2 + (r0_1), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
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
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/l7/cl7kalq3swpk7r7pxxjgg6y3gumnx46gujgeick6pxlxccvqmyf7.py
# Topologically Sorted Source Nodes: [hidden_states_13, hidden_states_14, attn_output_14, attention_output_2, pow_6, variance_5, add_13, rsqrt_5, hidden_states_16, forwarded_states_2], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_13 => add_14
#   attention_output_2 => add_13
#   attn_output_14 => view_46
#   forwarded_states_2 => mul_13
#   hidden_states_13 => view_33
#   hidden_states_14 => add_11
#   hidden_states_16 => mul_12
#   pow_6 => pow_6
#   rsqrt_5 => rsqrt_5
#   variance_5 => mean_5
# Graph fragment:
#   %add_9 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0" = PlaceHolder[target=add_9]
#   %mm_11 : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=mm_11]
#   %mm_15 : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=mm_15]
#   %_frozen_param23 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param23]
#   %buf41 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf41]
#   %view_33 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_11, [2, 32, 512]), kwargs = {})
#   %add_11 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_9, %view_33), kwargs = {})
#   %view_46 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_15, [2, 32, 512]), kwargs = {})
#   %add_13 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_11, %view_46), kwargs = {})
#   %pow_6 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%add_13, 2), kwargs = {})
#   %mean_5 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_6, [-1], True), kwargs = {})
#   %add_14 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_5, 1e-06), kwargs = {})
#   %rsqrt_5 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_14,), kwargs = {})
#   %mul_12 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_13, %rsqrt_5), kwargs = {})
#   %mul_13 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg23_1, %mul_12), kwargs = {})
#   return %buf41,%mul_13
triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_7 = async_compile.triton('triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_7', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 657408}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_7(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp1 = tl.load(in_ptr1 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tl.load(in_ptr2 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp10 = tl.load(in_ptr3 + (r0_1), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 + tmp3
    tmp5 = tmp4 * tmp4
    tmp6 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
    tmp8 = tl.where(xmask, tmp6, 0)
    tmp9 = tl.sum(tmp8, 1)[:, None].to(tl.float32)
    tmp11 = tl.full([1, 1], 512.0, tl.float32)
    tmp12 = (tmp9 / tmp11)
    tmp13 = tl.full([1, 1], 1e-06, tl.float32)
    tmp14 = tmp12 + tmp13
    tmp15 = libdevice.rsqrt(tmp14)
    tmp16 = tmp4 * tmp15
    tmp17 = tmp10 * tmp16
    tl.store(out_ptr1 + (r0_1 + 512*x0), tmp17, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/5k/c5kcl3ogwhh7tptmo4j3hex6latk57vf3sdo5nwaw6fq5mrpcdkg.py
# Topologically Sorted Source Nodes: [hidden_states_13, hidden_states_14, attn_output_14, attention_output_2, hidden_states_20, hidden_states_21, pow_7, variance_6, add_15, rsqrt_6, hidden_states_22, normed_hidden_states_3], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_15 => add_16
#   attention_output_2 => add_13
#   attn_output_14 => view_46
#   hidden_states_13 => view_33
#   hidden_states_14 => add_11
#   hidden_states_20 => view_50
#   hidden_states_21 => add_15
#   hidden_states_22 => mul_14
#   normed_hidden_states_3 => mul_15
#   pow_7 => pow_7
#   rsqrt_6 => rsqrt_6
#   variance_6 => mean_6
# Graph fragment:
#   %add_9 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0" = PlaceHolder[target=add_9]
#   %mm_11 : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=mm_11]
#   %mm_15 : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=mm_15]
#   %mm_17 : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=mm_17]
#   %_frozen_param26 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param26]
#   %buf46 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf46]
#   %view_33 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_11, [2, 32, 512]), kwargs = {})
#   %add_11 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_9, %view_33), kwargs = {})
#   %view_46 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_15, [2, 32, 512]), kwargs = {})
#   %add_13 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_11, %view_46), kwargs = {})
#   %view_50 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_17, [2, 32, 512]), kwargs = {})
#   %add_15 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_13, %view_50), kwargs = {})
#   %pow_7 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%add_15, 2), kwargs = {})
#   %mean_6 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_7, [-1], True), kwargs = {})
#   %add_16 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_6, 1e-06), kwargs = {})
#   %rsqrt_6 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_16,), kwargs = {})
#   %mul_14 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_15, %rsqrt_6), kwargs = {})
#   %mul_15 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg26_1, %mul_14), kwargs = {})
#   return %buf46,%mul_15
triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_8 = async_compile.triton('triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_8', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_8', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 788480}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_8(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp1 = tl.load(in_ptr1 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tl.load(in_ptr2 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp5 = tl.load(in_ptr3 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp12 = tl.load(in_ptr4 + (r0_1), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 + tmp3
    tmp6 = tmp4 + tmp5
    tmp7 = tmp6 * tmp6
    tmp8 = tl.broadcast_to(tmp7, [XBLOCK, R0_BLOCK])
    tmp10 = tl.where(xmask, tmp8, 0)
    tmp11 = tl.sum(tmp10, 1)[:, None].to(tl.float32)
    tmp13 = tl.full([1, 1], 512.0, tl.float32)
    tmp14 = (tmp11 / tmp13)
    tmp15 = tl.full([1, 1], 1e-06, tl.float32)
    tmp16 = tmp14 + tmp15
    tmp17 = libdevice.rsqrt(tmp16)
    tmp18 = tmp6 * tmp17
    tmp19 = tmp12 * tmp18
    tl.store(out_ptr1 + (r0_1 + 512*x0), tmp19, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/vq/cvqwcucglk2lpvwzkdpwyxbja6qtd6wckvkkmn2qtvrhcu6twgic.py
# Topologically Sorted Source Nodes: [hidden_states_13, hidden_states_14, attn_output_14, attention_output_2, hidden_states_20, hidden_states_21, attn_output_19, attention_output_3, pow_8, variance_7, add_17, rsqrt_7, hidden_states_23, forwarded_states_3], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_17 => add_18
#   attention_output_2 => add_13
#   attention_output_3 => add_17
#   attn_output_14 => view_46
#   attn_output_19 => view_63
#   forwarded_states_3 => mul_17
#   hidden_states_13 => view_33
#   hidden_states_14 => add_11
#   hidden_states_20 => view_50
#   hidden_states_21 => add_15
#   hidden_states_23 => mul_16
#   pow_8 => pow_8
#   rsqrt_7 => rsqrt_7
#   variance_7 => mean_7
# Graph fragment:
#   %add_9 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0" = PlaceHolder[target=add_9]
#   %mm_11 : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=mm_11]
#   %mm_15 : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=mm_15]
#   %mm_17 : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=mm_17]
#   %mm_21 : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=mm_21]
#   %add_17 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0" = PlaceHolder[target=add_17]
#   %_frozen_param31 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param31]
#   %buf57 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf57]
#   %view_33 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_11, [2, 32, 512]), kwargs = {})
#   %add_11 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_9, %view_33), kwargs = {})
#   %view_46 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_15, [2, 32, 512]), kwargs = {})
#   %add_13 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_11, %view_46), kwargs = {})
#   %view_50 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_17, [2, 32, 512]), kwargs = {})
#   %add_15 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_13, %view_50), kwargs = {})
#   %view_63 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_21, [2, 32, 512]), kwargs = {})
#   %add_17 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_15, %view_63), kwargs = {})
#   %pow_8 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%add_17, 2), kwargs = {})
#   %mean_7 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_8, [-1], True), kwargs = {})
#   %add_18 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_7, 1e-06), kwargs = {})
#   %rsqrt_7 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_18,), kwargs = {})
#   %mul_16 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_17, %rsqrt_7), kwargs = {})
#   %mul_17 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg31_1, %mul_16), kwargs = {})
#   return %add_17,%buf57,%mul_17
triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_9 = async_compile.triton('triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_9', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_9', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 6, 'num_store': 2, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 1181696}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_9(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp1 = tl.load(in_ptr0 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tl.load(in_ptr1 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp5 = tl.load(in_ptr2 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp7 = tl.load(in_ptr3 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp14 = tl.load(in_ptr4 + (r0_1), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 + tmp3
    tmp6 = tmp4 + tmp5
    tmp8 = tmp6 + tmp7
    tmp9 = tmp8 * tmp8
    tmp10 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
    tmp12 = tl.where(xmask, tmp10, 0)
    tmp13 = tl.sum(tmp12, 1)[:, None].to(tl.float32)
    tmp15 = tl.full([1, 1], 512.0, tl.float32)
    tmp16 = (tmp13 / tmp15)
    tmp17 = tl.full([1, 1], 1e-06, tl.float32)
    tmp18 = tmp16 + tmp17
    tmp19 = libdevice.rsqrt(tmp18)
    tmp20 = tmp8 * tmp19
    tmp21 = tmp14 * tmp20
    tl.store(in_out_ptr0 + (r0_1 + 512*x0), tmp8, xmask)
    tl.store(out_ptr1 + (r0_1 + 512*x0), tmp21, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/lj/cljjnvly2e7ud3nq23426qyouppubmeyb4w2o4otfgqiekfmeqrk.py
# Topologically Sorted Source Nodes: [linear_36, view_18, query_states_6, linear_37, view_19, key_states_6, linear_38, view_20, value_states_6, arange_2, context_position_1, memory_position_1, causal_mask, causal_mask_1, relative_position_2, zeros_like, min_2, relative_position_3, is_small_1, float_2, truediv_2, log_1, truediv_3, mul_30, to_16, relative_position_if_large_2, full_like_1, relative_position_if_large_3, relative_buckets_2, values_2, permute_1, values_3, position_bias_mask, attention_mask_6, attn_output_30], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.arange, aten.add, aten.unsqueeze, aten.ge, aten.sub, aten.zeros_like, aten.minimum, aten.neg, aten.lt, aten._to_copy, aten.div, aten.log, aten.mul, aten.full_like, aten.embedding, aten.permute, aten.scalar_tensor, aten.where, aten.clone, aten.expand, aten._scaled_dot_product_efficient_attention]
# Source node to ATen node mapping:
#   arange_2 => iota_2
#   attention_mask_6 => clone_6
#   attn_output_30 => _scaled_dot_product_efficient_attention_6, expand_6
#   causal_mask => ge
#   causal_mask_1 => view_111
#   context_position_1 => unsqueeze_3
#   float_2 => convert_element_type_3
#   full_like_1 => full_default_2
#   is_small_1 => lt_1
#   key_states_6 => permute_64
#   linear_36 => view_103
#   linear_37 => view_106
#   linear_38 => view_109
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
#   view_18 => view_104
#   view_19 => view_107
#   view_20 => view_110
#   zeros_like => full_default_1
# Graph fragment:
#   %_frozen_param55 : Tensor "f32[32, 8][8, 1]cuda:0" = PlaceHolder[target=_frozen_param55]
#   %split_with_sizes_default_9 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%mm_default_9, [512, 512, 512], 1), kwargs = {})
#   %view_103 : Tensor "f32[2, 16, 512][24576, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_97, [2, 16, 512]), kwargs = {})
#   %view_104 : Tensor "f32[2, 16, 8, 64][24576, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_103, [2, 16, -1, 64]), kwargs = {})
#   %permute_62 : Tensor "f32[2, 8, 16, 64][24576, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_104, [0, 2, 1, 3]), kwargs = {})
#   %view_106 : Tensor "f32[2, 16, 512][24576, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_98, [2, 16, 512]), kwargs = {})
#   %view_107 : Tensor "f32[2, 16, 8, 64][24576, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_106, [2, 16, -1, 64]), kwargs = {})
#   %permute_64 : Tensor "f32[2, 8, 16, 64][24576, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_107, [0, 2, 1, 3]), kwargs = {})
#   %view_109 : Tensor "f32[2, 16, 512][24576, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_96, [2, 16, 512]), kwargs = {})
#   %view_110 : Tensor "f32[2, 16, 8, 64][24576, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_109, [2, 16, -1, 64]), kwargs = {})
#   %permute_66 : Tensor "f32[2, 8, 16, 64][24576, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_110, [0, 2, 1, 3]), kwargs = {})
#   %iota_2 : Tensor "i64[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.iota.default](args = (16,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze_3 : Tensor "i64[16, 1][1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_2, 1), kwargs = {})
#   %unsqueeze_4 : Tensor "i64[1, 16][16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_2, 0), kwargs = {})
#   %ge : Tensor "b8[16, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Tensor](args = (%unsqueeze_3, %unsqueeze_4), kwargs = {})
#   %view_111 : Tensor "b8[1, 1, 16, 16][256, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%ge, [1, 1, 16, 16]), kwargs = {})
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
#   %where_2 : Tensor "f32[1, 8, 16, 16][2048, 1, 128, 8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%view_111, %unsqueeze_5, %full_default_3), kwargs = {})
#   %clone_6 : Tensor "f32[1, 8, 16, 16][2048, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%where_2,), kwargs = {memory_format: torch.contiguous_format})
#   %expand_6 : Tensor "f32[2, 8, 16, 16][0, 256, 16, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.expand.default](args = (%clone_6, [2, 8, 16, 16]), kwargs = {})
#   %_scaled_dot_product_efficient_attention_6 : [num_users=1] = call_function[target=torch.ops.aten._scaled_dot_product_efficient_attention.default](args = (%permute_62, %permute_64, %permute_66, %expand_6, False), kwargs = {scale: 1.0})
#   return %buf89
triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_clone_div_embedding_expand_full_like_ge_log_lt_minimum_mul_neg_permute_scalar_tensor_split_with_sizes_sub_transpose_unsqueeze_view_where_zeros_like_10 = async_compile.triton('triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_clone_div_embedding_expand_full_like_ge_log_lt_minimum_mul_neg_permute_scalar_tensor_split_with_sizes_sub_transpose_unsqueeze_view_where_zeros_like_10', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_clone_div_embedding_expand_full_like_ge_log_lt_minimum_mul_neg_permute_scalar_tensor_split_with_sizes_sub_transpose_unsqueeze_view_where_zeros_like_10', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 16384}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_clone_div_embedding_expand_full_like_ge_log_lt_minimum_mul_neg_permute_scalar_tensor_split_with_sizes_sub_transpose_unsqueeze_view_where_zeros_like_10(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/v3/cv3natpyacrvtibbnnmpihvjo27xsfwvzfakjzabtnfjcknwwghu.py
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
#   %buf86 : Tensor "f32[2, 16, 1][16, 1, 32]cuda:0" = PlaceHolder[target=buf86]
#   %slice_1 : Tensor "i64[2, 16][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg131_1, 1, 0, 16), kwargs = {})
#   %embedding_2 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.embedding.default](args = (%arg0_1, %slice_1), kwargs = {})
#   %pow_14 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%embedding_2, 2), kwargs = {})
#   %mean_13 : Tensor "f32[2, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_14, [-1], True), kwargs = {})
#   %add_29 : Tensor "f32[2, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_13, 1e-06), kwargs = {})
#   %rsqrt_13 : Tensor "f32[2, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_29,), kwargs = {})
#   %mul_28 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%embedding_2, %rsqrt_13), kwargs = {})
#   %mul_29 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg51_1, %mul_28), kwargs = {})
#   return %buf86,%mul_29
triton_per_fused_add_embedding_mean_mul_pow_rsqrt_slice_11 = async_compile.triton('triton_per_fused_add_embedding_mean_mul_pow_rsqrt_slice_11', '''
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
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_embedding_mean_mul_pow_rsqrt_slice_11', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 256, 'r0_': 133120}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_embedding_mean_mul_pow_rsqrt_slice_11(in_ptr0, in_ptr1, in_ptr2, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/2r/c2rq4n5u2syn7mejdok2kyhyrv5jkhbzt2kemcsqdttxkuei2tru.py
# Topologically Sorted Source Nodes: [getitem, inputs_embeds_1, attn_output_34, attention_output_6, pow_15, variance_14, add_33, rsqrt_14, hidden_states_48, normed_hidden_states_7], Original ATen: [aten.slice, aten.embedding, aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_33 => add_34
#   attention_output_6 => add_33
#   attn_output_34 => view_115
#   getitem => slice_1
#   hidden_states_48 => mul_31
#   inputs_embeds_1 => embedding_2
#   normed_hidden_states_7 => mul_32
#   pow_15 => pow_15
#   rsqrt_14 => rsqrt_14
#   variance_14 => mean_14
# Graph fragment:
#   %arg131_1 : Tensor "i64[2, 32][32, 1]cuda:0" = PlaceHolder[target=arg131_1]
#   %_frozen_param0 : Tensor "f32[32128, 512][512, 1]cuda:0" = PlaceHolder[target=_frozen_param0]
#   %mm_39 : Tensor "f32[32, 512][512, 1]cuda:0" = PlaceHolder[target=mm_39]
#   %_frozen_param57 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param57]
#   %buf109 : Tensor "f32[2, 16, 1][16, 1, 32]cuda:0" = PlaceHolder[target=buf109]
#   %slice_1 : Tensor "i64[2, 16][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg131_1, 1, 0, 16), kwargs = {})
#   %embedding_2 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.embedding.default](args = (%arg0_1, %slice_1), kwargs = {})
#   %view_115 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_39, [2, 16, 512]), kwargs = {})
#   %add_33 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%embedding_2, %view_115), kwargs = {})
#   %pow_15 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%add_33, 2), kwargs = {})
#   %mean_14 : Tensor "f32[2, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_15, [-1], True), kwargs = {})
#   %add_34 : Tensor "f32[2, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_14, 1e-06), kwargs = {})
#   %rsqrt_14 : Tensor "f32[2, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_34,), kwargs = {})
#   %mul_31 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_33, %rsqrt_14), kwargs = {})
#   %mul_32 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg57_1, %mul_31), kwargs = {})
#   return %buf109,%mul_32
triton_per_fused__unsafe_view_add_embedding_mean_mul_pow_rsqrt_slice_12 = async_compile.triton('triton_per_fused__unsafe_view_add_embedding_mean_mul_pow_rsqrt_slice_12', '''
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
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_embedding_mean_mul_pow_rsqrt_slice_12', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 256, 'r0_': 198656}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_embedding_mean_mul_pow_rsqrt_slice_12(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp3 = tl.load(in_ptr2 + (r0_2 + 512*x3), xmask, eviction_policy='evict_first', other=0.0)
    tmp10 = tl.load(in_ptr3 + (r0_2), None, eviction_policy='evict_last')
    tl.device_assert(((0 <= tmp0) & (tmp0 < 32128)) | ~(xmask), "index out of bounds: 0 <= tmp0 < 32128")
    tmp2 = tl.load(in_ptr1 + (r0_2 + 512*tmp0), xmask, eviction_policy='evict_first', other=0.0)
    tmp4 = tmp2 + tmp3
    tmp5 = tmp4 * tmp4
    tmp6 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
    tmp8 = tl.where(xmask, tmp6, 0)
    tmp9 = tl.sum(tmp8, 1)[:, None].to(tl.float32)
    tmp11 = tl.full([1, 1], 512.0, tl.float32)
    tmp12 = (tmp9 / tmp11)
    tmp13 = tl.full([1, 1], 1e-06, tl.float32)
    tmp14 = tmp12 + tmp13
    tmp15 = libdevice.rsqrt(tmp14)
    tmp16 = tmp4 * tmp15
    tmp17 = tmp10 * tmp16
    tl.store(out_ptr1 + (r0_2 + 512*x3), tmp17, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ni/cni45gg7pr7tgusljxobssopf7427jwwy225k2l6mj5kbql7wjxq.py
# Topologically Sorted Source Nodes: [hidden_states_41, hidden_states_42, pow_13, variance_12, add_27, rsqrt_12, hidden_states_43, hidden_states_44], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_27 => add_28
#   hidden_states_41 => view_101
#   hidden_states_42 => add_27
#   hidden_states_43 => mul_26
#   hidden_states_44 => mul_27
#   pow_13 => pow_13
#   rsqrt_12 => rsqrt_12
#   variance_12 => mean_12
# Graph fragment:
#   %add_25 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0" = PlaceHolder[target=add_25]
#   %mm_35 : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=mm_35]
#   %_frozen_param50 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param50]
#   %buf102 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf102]
#   %view_101 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_35, [2, 32, 512]), kwargs = {})
#   %add_27 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_25, %view_101), kwargs = {})
#   %pow_13 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%add_27, 2), kwargs = {})
#   %mean_12 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_13, [-1], True), kwargs = {})
#   %add_28 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_12, 1e-06), kwargs = {})
#   %rsqrt_12 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_28,), kwargs = {})
#   %mul_26 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_27, %rsqrt_12), kwargs = {})
#   %mul_27 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg50_1, %mul_26), kwargs = {})
#   return %buf102,%mul_27
triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_13 = async_compile.triton('triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_13', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_13', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 526336}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_13(in_out_ptr0, in_ptr0, in_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp1 = tl.load(in_ptr0 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp8 = tl.load(in_ptr1 + (r0_1), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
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
    tl.store(in_out_ptr0 + (r0_1 + 512*x0), tmp15, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/uu/cuuxpbn6u6undwb53nglu2amim5skzscngih7jiruzibry7v4wjf.py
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
#   causal_mask_1 => view_111
#   context_position_1 => unsqueeze_3
#   float_2 => convert_element_type_3
#   full_like_1 => full_default_2
#   is_small_1 => lt_1
#   key_states_10 => permute_101
#   key_states_12 => permute_119
#   key_states_14 => permute_137
#   key_states_8 => permute_83
#   linear_46 => view_134
#   linear_47 => view_137
#   linear_48 => view_140
#   linear_56 => view_165
#   linear_57 => view_168
#   linear_58 => view_171
#   linear_66 => view_196
#   linear_67 => view_199
#   linear_68 => view_202
#   linear_76 => view_227
#   linear_77 => view_230
#   linear_78 => view_233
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
#   view_25 => view_135
#   view_26 => view_138
#   view_27 => view_141
#   view_32 => view_166
#   view_33 => view_169
#   view_34 => view_172
#   view_39 => view_197
#   view_40 => view_200
#   view_41 => view_203
#   view_46 => view_228
#   view_47 => view_231
#   view_48 => view_234
#   zeros_like => full_default_1
# Graph fragment:
#   %_frozen_param55 : Tensor "f32[32, 8][8, 1]cuda:0" = PlaceHolder[target=_frozen_param55]
#   %iota_2 : Tensor "i64[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.iota.default](args = (16,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze_3 : Tensor "i64[16, 1][1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_2, 1), kwargs = {})
#   %unsqueeze_4 : Tensor "i64[1, 16][16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_2, 0), kwargs = {})
#   %ge : Tensor "b8[16, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Tensor](args = (%unsqueeze_3, %unsqueeze_4), kwargs = {})
#   %view_111 : Tensor "b8[1, 1, 16, 16][256, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%ge, [1, 1, 16, 16]), kwargs = {})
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
#   %where_2 : Tensor "f32[1, 8, 16, 16][2048, 1, 128, 8]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%view_111, %unsqueeze_5, %full_default_3), kwargs = {})
#   %clone_6 : Tensor "f32[1, 8, 16, 16][2048, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%where_2,), kwargs = {memory_format: torch.contiguous_format})
#   %expand_6 : Tensor "f32[2, 8, 16, 16][0, 256, 16, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.expand.default](args = (%clone_6, [2, 8, 16, 16]), kwargs = {})
#   %split_with_sizes_default_8 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%mm_default_8, [512, 512, 512], 1), kwargs = {})
#   %view_134 : Tensor "f32[2, 16, 512][24576, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_94, [2, 16, 512]), kwargs = {})
#   %view_135 : Tensor "f32[2, 16, 8, 64][24576, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_134, [2, 16, -1, 64]), kwargs = {})
#   %permute_81 : Tensor "f32[2, 8, 16, 64][24576, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_135, [0, 2, 1, 3]), kwargs = {})
#   %view_137 : Tensor "f32[2, 16, 512][24576, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_95, [2, 16, 512]), kwargs = {})
#   %view_138 : Tensor "f32[2, 16, 8, 64][24576, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_137, [2, 16, -1, 64]), kwargs = {})
#   %permute_83 : Tensor "f32[2, 8, 16, 64][24576, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_138, [0, 2, 1, 3]), kwargs = {})
#   %view_140 : Tensor "f32[2, 16, 512][24576, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_93, [2, 16, 512]), kwargs = {})
#   %view_141 : Tensor "f32[2, 16, 8, 64][24576, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_140, [2, 16, -1, 64]), kwargs = {})
#   %permute_85 : Tensor "f32[2, 8, 16, 64][24576, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_141, [0, 2, 1, 3]), kwargs = {})
#   %_scaled_dot_product_efficient_attention_8 : [num_users=1] = call_function[target=torch.ops.aten._scaled_dot_product_efficient_attention.default](args = (%permute_81, %permute_83, %permute_85, %expand_6, False), kwargs = {scale: 1.0})
#   %split_with_sizes_default_7 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%mm_default_7, [512, 512, 512], 1), kwargs = {})
#   %view_165 : Tensor "f32[2, 16, 512][24576, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_91, [2, 16, 512]), kwargs = {})
#   %view_166 : Tensor "f32[2, 16, 8, 64][24576, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_165, [2, 16, -1, 64]), kwargs = {})
#   %permute_99 : Tensor "f32[2, 8, 16, 64][24576, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_166, [0, 2, 1, 3]), kwargs = {})
#   %view_168 : Tensor "f32[2, 16, 512][24576, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_92, [2, 16, 512]), kwargs = {})
#   %view_169 : Tensor "f32[2, 16, 8, 64][24576, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_168, [2, 16, -1, 64]), kwargs = {})
#   %permute_101 : Tensor "f32[2, 8, 16, 64][24576, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_169, [0, 2, 1, 3]), kwargs = {})
#   %view_171 : Tensor "f32[2, 16, 512][24576, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_90, [2, 16, 512]), kwargs = {})
#   %view_172 : Tensor "f32[2, 16, 8, 64][24576, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_171, [2, 16, -1, 64]), kwargs = {})
#   %permute_103 : Tensor "f32[2, 8, 16, 64][24576, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_172, [0, 2, 1, 3]), kwargs = {})
#   %_scaled_dot_product_efficient_attention_10 : [num_users=1] = call_function[target=torch.ops.aten._scaled_dot_product_efficient_attention.default](args = (%permute_99, %permute_101, %permute_103, %expand_6, False), kwargs = {scale: 1.0})
#   %split_with_sizes_default_6 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%mm_default_6, [512, 512, 512], 1), kwargs = {})
#   %view_196 : Tensor "f32[2, 16, 512][24576, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_88, [2, 16, 512]), kwargs = {})
#   %view_197 : Tensor "f32[2, 16, 8, 64][24576, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_196, [2, 16, -1, 64]), kwargs = {})
#   %permute_117 : Tensor "f32[2, 8, 16, 64][24576, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_197, [0, 2, 1, 3]), kwargs = {})
#   %view_199 : Tensor "f32[2, 16, 512][24576, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_89, [2, 16, 512]), kwargs = {})
#   %view_200 : Tensor "f32[2, 16, 8, 64][24576, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_199, [2, 16, -1, 64]), kwargs = {})
#   %permute_119 : Tensor "f32[2, 8, 16, 64][24576, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_200, [0, 2, 1, 3]), kwargs = {})
#   %view_202 : Tensor "f32[2, 16, 512][24576, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_87, [2, 16, 512]), kwargs = {})
#   %view_203 : Tensor "f32[2, 16, 8, 64][24576, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_202, [2, 16, -1, 64]), kwargs = {})
#   %permute_121 : Tensor "f32[2, 8, 16, 64][24576, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_203, [0, 2, 1, 3]), kwargs = {})
#   %_scaled_dot_product_efficient_attention_12 : [num_users=1] = call_function[target=torch.ops.aten._scaled_dot_product_efficient_attention.default](args = (%permute_117, %permute_119, %permute_121, %expand_6, False), kwargs = {scale: 1.0})
#   %split_with_sizes_default_5 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%mm_default_5, [512, 512, 512], 1), kwargs = {})
#   %view_227 : Tensor "f32[2, 16, 512][24576, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_85, [2, 16, 512]), kwargs = {})
#   %view_228 : Tensor "f32[2, 16, 8, 64][24576, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_227, [2, 16, -1, 64]), kwargs = {})
#   %permute_135 : Tensor "f32[2, 8, 16, 64][24576, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_228, [0, 2, 1, 3]), kwargs = {})
#   %view_230 : Tensor "f32[2, 16, 512][24576, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_86, [2, 16, 512]), kwargs = {})
#   %view_231 : Tensor "f32[2, 16, 8, 64][24576, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_230, [2, 16, -1, 64]), kwargs = {})
#   %permute_137 : Tensor "f32[2, 8, 16, 64][24576, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_231, [0, 2, 1, 3]), kwargs = {})
#   %view_233 : Tensor "f32[2, 16, 512][24576, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%getitem_84, [2, 16, 512]), kwargs = {})
#   %view_234 : Tensor "f32[2, 16, 8, 64][24576, 1536, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_233, [2, 16, -1, 64]), kwargs = {})
#   %permute_139 : Tensor "f32[2, 8, 16, 64][24576, 64, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_234, [0, 2, 1, 3]), kwargs = {})
#   %_scaled_dot_product_efficient_attention_14 : [num_users=1] = call_function[target=torch.ops.aten._scaled_dot_product_efficient_attention.default](args = (%permute_135, %permute_137, %permute_139, %expand_6, False), kwargs = {scale: 1.0})
#   return %buf127,%buf151,%buf176,%buf201
triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_clone_div_embedding_expand_full_like_ge_log_lt_minimum_mul_neg_permute_scalar_tensor_split_with_sizes_sub_transpose_unsqueeze_view_where_zeros_like_14 = async_compile.triton('triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_clone_div_embedding_expand_full_like_ge_log_lt_minimum_mul_neg_permute_scalar_tensor_split_with_sizes_sub_transpose_unsqueeze_view_where_zeros_like_14', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_clone_div_embedding_expand_full_like_ge_log_lt_minimum_mul_neg_permute_scalar_tensor_split_with_sizes_sub_transpose_unsqueeze_view_where_zeros_like_14', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 4, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 65536}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_clone_div_embedding_expand_full_like_ge_log_lt_minimum_mul_neg_permute_scalar_tensor_split_with_sizes_sub_transpose_unsqueeze_view_where_zeros_like_14(in_ptr0, out_ptr0, out_ptr1, out_ptr2, out_ptr3, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/4f/c4ffauvktrc72ewrxynw6xv5oscuh7texrja7xheplzj3rwe2rhj.py
# Topologically Sorted Source Nodes: [getitem, inputs_embeds_1, attn_output_34, attention_output_6, attn_output_39, layer_output, pow_16, variance_15, add_35, rsqrt_15, hidden_states_49, forwarded_states_6], Original ATen: [aten.slice, aten.embedding, aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_35 => add_36
#   attention_output_6 => add_33
#   attn_output_34 => view_115
#   attn_output_39 => view_128
#   forwarded_states_6 => mul_34
#   getitem => slice_1
#   hidden_states_49 => mul_33
#   inputs_embeds_1 => embedding_2
#   layer_output => add_35
#   pow_16 => pow_16
#   rsqrt_15 => rsqrt_15
#   variance_15 => mean_15
# Graph fragment:
#   %arg131_1 : Tensor "i64[2, 32][32, 1]cuda:0" = PlaceHolder[target=arg131_1]
#   %_frozen_param0 : Tensor "f32[32128, 512][512, 1]cuda:0" = PlaceHolder[target=_frozen_param0]
#   %mm_39 : Tensor "f32[32, 512][512, 1]cuda:0" = PlaceHolder[target=mm_39]
#   %mm_43 : Tensor "f32[32, 512][512, 1]cuda:0" = PlaceHolder[target=mm_43]
#   %_frozen_param62 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param62]
#   %buf118 : Tensor "f32[2, 16, 1][16, 1, 32]cuda:0" = PlaceHolder[target=buf118]
#   %slice_1 : Tensor "i64[2, 16][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg131_1, 1, 0, 16), kwargs = {})
#   %embedding_2 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.embedding.default](args = (%arg0_1, %slice_1), kwargs = {})
#   %view_115 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_39, [2, 16, 512]), kwargs = {})
#   %add_33 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%embedding_2, %view_115), kwargs = {})
#   %view_128 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_43, [2, 16, 512]), kwargs = {})
#   %add_35 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_33, %view_128), kwargs = {})
#   %pow_16 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%add_35, 2), kwargs = {})
#   %mean_15 : Tensor "f32[2, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_16, [-1], True), kwargs = {})
#   %add_36 : Tensor "f32[2, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_15, 1e-06), kwargs = {})
#   %rsqrt_15 : Tensor "f32[2, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_36,), kwargs = {})
#   %mul_33 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_35, %rsqrt_15), kwargs = {})
#   %mul_34 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg62_1, %mul_33), kwargs = {})
#   return %buf118,%mul_34
triton_per_fused__unsafe_view_add_embedding_mean_mul_pow_rsqrt_slice_15 = async_compile.triton('triton_per_fused__unsafe_view_add_embedding_mean_mul_pow_rsqrt_slice_15', '''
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
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_embedding_mean_mul_pow_rsqrt_slice_15', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 256, 'r0_': 264192}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_embedding_mean_mul_pow_rsqrt_slice_15(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp3 = tl.load(in_ptr2 + (r0_2 + 512*x3), xmask, eviction_policy='evict_first', other=0.0)
    tmp5 = tl.load(in_ptr3 + (r0_2 + 512*x3), xmask, eviction_policy='evict_first', other=0.0)
    tmp12 = tl.load(in_ptr4 + (r0_2), None, eviction_policy='evict_last')
    tl.device_assert(((0 <= tmp0) & (tmp0 < 32128)) | ~(xmask), "index out of bounds: 0 <= tmp0 < 32128")
    tmp2 = tl.load(in_ptr1 + (r0_2 + 512*tmp0), xmask, eviction_policy='evict_first', other=0.0)
    tmp4 = tmp2 + tmp3
    tmp6 = tmp4 + tmp5
    tmp7 = tmp6 * tmp6
    tmp8 = tl.broadcast_to(tmp7, [XBLOCK, R0_BLOCK])
    tmp10 = tl.where(xmask, tmp8, 0)
    tmp11 = tl.sum(tmp10, 1)[:, None].to(tl.float32)
    tmp13 = tl.full([1, 1], 512.0, tl.float32)
    tmp14 = (tmp11 / tmp13)
    tmp15 = tl.full([1, 1], 1e-06, tl.float32)
    tmp16 = tmp14 + tmp15
    tmp17 = libdevice.rsqrt(tmp16)
    tmp18 = tmp6 * tmp17
    tmp19 = tmp12 * tmp18
    tl.store(out_ptr1 + (r0_2 + 512*x3), tmp19, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ik/cikwpe5x7t5canfph6alyhwlrvt6j4ja7g2v6gmradgjv4zmjwhq.py
# Topologically Sorted Source Nodes: [hidden_states_50, hidden_states_51], Original ATen: [aten._unsafe_view, aten.relu]
# Source node to ATen node mapping:
#   hidden_states_50 => view_130
#   hidden_states_51 => relu_6
# Graph fragment:
#   %mm_44 : Tensor "f32[32, 2048][2048, 1]cuda:0" = PlaceHolder[target=mm_44]
#   %view_130 : Tensor "f32[2, 16, 2048][32768, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_44, [2, 16, 2048]), kwargs = {})
#   %relu_6 : Tensor "f32[2, 16, 2048][32768, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%view_130,), kwargs = {})
#   return %relu_6
triton_poi_fused__unsafe_view_relu_16 = async_compile.triton('triton_poi_fused__unsafe_view_relu_16', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_relu_16', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 786432}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_relu_16(in_out_ptr0, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/c6/cc63k6guxan7wjzi4ybfoyrfonq3jx3wsx6cqxawxr7acclimxre.py
# Topologically Sorted Source Nodes: [getitem, inputs_embeds_1, attn_output_34, attention_output_6, attn_output_39, layer_output, hidden_states_53, hidden_states_54, pow_17, variance_16, add_37, rsqrt_16, hidden_states_55, normed_hidden_states_8], Original ATen: [aten.slice, aten.embedding, aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_37 => add_38
#   attention_output_6 => add_33
#   attn_output_34 => view_115
#   attn_output_39 => view_128
#   getitem => slice_1
#   hidden_states_53 => view_132
#   hidden_states_54 => add_37
#   hidden_states_55 => mul_35
#   inputs_embeds_1 => embedding_2
#   layer_output => add_35
#   normed_hidden_states_8 => mul_36
#   pow_17 => pow_17
#   rsqrt_16 => rsqrt_16
#   variance_16 => mean_16
# Graph fragment:
#   %arg131_1 : Tensor "i64[2, 32][32, 1]cuda:0" = PlaceHolder[target=arg131_1]
#   %_frozen_param0 : Tensor "f32[32128, 512][512, 1]cuda:0" = PlaceHolder[target=_frozen_param0]
#   %mm_39 : Tensor "f32[32, 512][512, 1]cuda:0" = PlaceHolder[target=mm_39]
#   %mm_43 : Tensor "f32[32, 512][512, 1]cuda:0" = PlaceHolder[target=mm_43]
#   %mm_45 : Tensor "f32[32, 512][512, 1]cuda:0" = PlaceHolder[target=mm_45]
#   %add_37 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0" = PlaceHolder[target=add_37]
#   %_frozen_param65 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param65]
#   %buf124 : Tensor "f32[2, 16, 1][16, 1, 32]cuda:0" = PlaceHolder[target=buf124]
#   %slice_1 : Tensor "i64[2, 16][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg131_1, 1, 0, 16), kwargs = {})
#   %embedding_2 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.embedding.default](args = (%arg0_1, %slice_1), kwargs = {})
#   %view_115 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_39, [2, 16, 512]), kwargs = {})
#   %add_33 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%embedding_2, %view_115), kwargs = {})
#   %view_128 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_43, [2, 16, 512]), kwargs = {})
#   %add_35 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_33, %view_128), kwargs = {})
#   %view_132 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_45, [2, 16, 512]), kwargs = {})
#   %add_37 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_35, %view_132), kwargs = {})
#   %pow_17 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%add_37, 2), kwargs = {})
#   %mean_16 : Tensor "f32[2, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_17, [-1], True), kwargs = {})
#   %add_38 : Tensor "f32[2, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_16, 1e-06), kwargs = {})
#   %rsqrt_16 : Tensor "f32[2, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_38,), kwargs = {})
#   %mul_35 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_37, %rsqrt_16), kwargs = {})
#   %mul_36 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg65_1, %mul_35), kwargs = {})
#   return %add_37,%buf124,%mul_36
triton_per_fused__unsafe_view_add_embedding_mean_mul_pow_rsqrt_slice_17 = async_compile.triton('triton_per_fused__unsafe_view_add_embedding_mean_mul_pow_rsqrt_slice_17', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_embedding_mean_mul_pow_rsqrt_slice_17', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 2, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 256, 'r0_': 460800}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_embedding_mean_mul_pow_rsqrt_slice_17(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp3 = tl.load(in_out_ptr0 + (r0_2 + 512*x3), xmask, eviction_policy='evict_first', other=0.0)
    tmp5 = tl.load(in_ptr2 + (r0_2 + 512*x3), xmask, eviction_policy='evict_first', other=0.0)
    tmp7 = tl.load(in_ptr3 + (r0_2 + 512*x3), xmask, eviction_policy='evict_first', other=0.0)
    tmp14 = tl.load(in_ptr4 + (r0_2), None, eviction_policy='evict_last')
    tl.device_assert(((0 <= tmp0) & (tmp0 < 32128)) | ~(xmask), "index out of bounds: 0 <= tmp0 < 32128")
    tmp2 = tl.load(in_ptr1 + (r0_2 + 512*tmp0), xmask, eviction_policy='evict_first', other=0.0)
    tmp4 = tmp2 + tmp3
    tmp6 = tmp4 + tmp5
    tmp8 = tmp6 + tmp7
    tmp9 = tmp8 * tmp8
    tmp10 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
    tmp12 = tl.where(xmask, tmp10, 0)
    tmp13 = tl.sum(tmp12, 1)[:, None].to(tl.float32)
    tmp15 = tl.full([1, 1], 512.0, tl.float32)
    tmp16 = (tmp13 / tmp15)
    tmp17 = tl.full([1, 1], 1e-06, tl.float32)
    tmp18 = tmp16 + tmp17
    tmp19 = libdevice.rsqrt(tmp18)
    tmp20 = tmp8 * tmp19
    tmp21 = tmp14 * tmp20
    tl.store(in_out_ptr0 + (r0_2 + 512*x3), tmp8, xmask)
    tl.store(out_ptr1 + (r0_2 + 512*x3), tmp21, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/q2/cq2u7mrr4sfluyp6tmbbrpwsdthjldztk5p6dm3n4ixyfnf6ay5w.py
# Topologically Sorted Source Nodes: [attn_output_44, attention_output_7, pow_18, variance_17, add_39, rsqrt_17, hidden_states_56, normed_hidden_states_9], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_39 => add_40
#   attention_output_7 => add_39
#   attn_output_44 => view_146
#   hidden_states_56 => mul_37
#   normed_hidden_states_9 => mul_38
#   pow_18 => pow_18
#   rsqrt_17 => rsqrt_17
#   variance_17 => mean_17
# Graph fragment:
#   %add_37 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0" = PlaceHolder[target=add_37]
#   %mm_49 : Tensor "f32[32, 512][512, 1]cuda:0" = PlaceHolder[target=mm_49]
#   %_frozen_param70 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param70]
#   %buf134 : Tensor "f32[2, 16, 1][16, 1, 32]cuda:0" = PlaceHolder[target=buf134]
#   %view_146 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_49, [2, 16, 512]), kwargs = {})
#   %add_39 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_37, %view_146), kwargs = {})
#   %pow_18 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%add_39, 2), kwargs = {})
#   %mean_17 : Tensor "f32[2, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_18, [-1], True), kwargs = {})
#   %add_40 : Tensor "f32[2, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_17, 1e-06), kwargs = {})
#   %rsqrt_17 : Tensor "f32[2, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_40,), kwargs = {})
#   %mul_37 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_39, %rsqrt_17), kwargs = {})
#   %mul_38 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg70_1, %mul_37), kwargs = {})
#   return %buf134,%mul_38
triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_18 = async_compile.triton('triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_18', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_18', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 264192}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_18(in_ptr0, in_ptr1, in_ptr2, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp1 = tl.load(in_ptr1 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp8 = tl.load(in_ptr2 + (r0_1), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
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
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ig/cighfutnzgayhq6trn2zjxfqi5lkttavvdrjebzdps6hs5j4wo65.py
# Topologically Sorted Source Nodes: [attn_output_44, attention_output_7, attn_output_49, layer_output_1, pow_19, variance_18, add_41, rsqrt_18, hidden_states_57, forwarded_states_7], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_41 => add_42
#   attention_output_7 => add_39
#   attn_output_44 => view_146
#   attn_output_49 => view_159
#   forwarded_states_7 => mul_40
#   hidden_states_57 => mul_39
#   layer_output_1 => add_41
#   pow_19 => pow_19
#   rsqrt_18 => rsqrt_18
#   variance_18 => mean_18
# Graph fragment:
#   %add_37 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0" = PlaceHolder[target=add_37]
#   %mm_49 : Tensor "f32[32, 512][512, 1]cuda:0" = PlaceHolder[target=mm_49]
#   %mm_53 : Tensor "f32[32, 512][512, 1]cuda:0" = PlaceHolder[target=mm_53]
#   %_frozen_param75 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param75]
#   %buf143 : Tensor "f32[2, 16, 1][16, 1, 32]cuda:0" = PlaceHolder[target=buf143]
#   %view_146 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_49, [2, 16, 512]), kwargs = {})
#   %add_39 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_37, %view_146), kwargs = {})
#   %view_159 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_53, [2, 16, 512]), kwargs = {})
#   %add_41 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_39, %view_159), kwargs = {})
#   %pow_19 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%add_41, 2), kwargs = {})
#   %mean_18 : Tensor "f32[2, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_19, [-1], True), kwargs = {})
#   %add_42 : Tensor "f32[2, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_18, 1e-06), kwargs = {})
#   %rsqrt_18 : Tensor "f32[2, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_42,), kwargs = {})
#   %mul_39 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_41, %rsqrt_18), kwargs = {})
#   %mul_40 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg75_1, %mul_39), kwargs = {})
#   return %buf143,%mul_40
triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_19 = async_compile.triton('triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_19', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_19', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 329728}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_19(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp1 = tl.load(in_ptr1 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tl.load(in_ptr2 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp10 = tl.load(in_ptr3 + (r0_1), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 + tmp3
    tmp5 = tmp4 * tmp4
    tmp6 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
    tmp8 = tl.where(xmask, tmp6, 0)
    tmp9 = tl.sum(tmp8, 1)[:, None].to(tl.float32)
    tmp11 = tl.full([1, 1], 512.0, tl.float32)
    tmp12 = (tmp9 / tmp11)
    tmp13 = tl.full([1, 1], 1e-06, tl.float32)
    tmp14 = tmp12 + tmp13
    tmp15 = libdevice.rsqrt(tmp14)
    tmp16 = tmp4 * tmp15
    tmp17 = tmp10 * tmp16
    tl.store(out_ptr1 + (r0_1 + 512*x0), tmp17, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/h4/ch4rr6jfbnrmnsfcseywdllmz2kfuiasqeqejzpvd3pobikjfr3l.py
# Topologically Sorted Source Nodes: [attn_output_44, attention_output_7, attn_output_49, layer_output_1, hidden_states_61, hidden_states_62, pow_20, variance_19, add_43, rsqrt_19, hidden_states_63, normed_hidden_states_10], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_43 => add_44
#   attention_output_7 => add_39
#   attn_output_44 => view_146
#   attn_output_49 => view_159
#   hidden_states_61 => view_163
#   hidden_states_62 => add_43
#   hidden_states_63 => mul_41
#   layer_output_1 => add_41
#   normed_hidden_states_10 => mul_42
#   pow_20 => pow_20
#   rsqrt_19 => rsqrt_19
#   variance_19 => mean_19
# Graph fragment:
#   %add_37 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0" = PlaceHolder[target=add_37]
#   %mm_49 : Tensor "f32[32, 512][512, 1]cuda:0" = PlaceHolder[target=mm_49]
#   %mm_53 : Tensor "f32[32, 512][512, 1]cuda:0" = PlaceHolder[target=mm_53]
#   %mm_55 : Tensor "f32[32, 512][512, 1]cuda:0" = PlaceHolder[target=mm_55]
#   %_frozen_param78 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param78]
#   %buf148 : Tensor "f32[2, 16, 1][16, 1, 32]cuda:0" = PlaceHolder[target=buf148]
#   %view_146 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_49, [2, 16, 512]), kwargs = {})
#   %add_39 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_37, %view_146), kwargs = {})
#   %view_159 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_53, [2, 16, 512]), kwargs = {})
#   %add_41 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_39, %view_159), kwargs = {})
#   %view_163 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_55, [2, 16, 512]), kwargs = {})
#   %add_43 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_41, %view_163), kwargs = {})
#   %pow_20 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%add_43, 2), kwargs = {})
#   %mean_19 : Tensor "f32[2, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_20, [-1], True), kwargs = {})
#   %add_44 : Tensor "f32[2, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_19, 1e-06), kwargs = {})
#   %rsqrt_19 : Tensor "f32[2, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_44,), kwargs = {})
#   %mul_41 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_43, %rsqrt_19), kwargs = {})
#   %mul_42 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg78_1, %mul_41), kwargs = {})
#   return %buf148,%mul_42
triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_20 = async_compile.triton('triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_20', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_20', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 395264}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_20(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp1 = tl.load(in_ptr1 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tl.load(in_ptr2 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp5 = tl.load(in_ptr3 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp12 = tl.load(in_ptr4 + (r0_1), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 + tmp3
    tmp6 = tmp4 + tmp5
    tmp7 = tmp6 * tmp6
    tmp8 = tl.broadcast_to(tmp7, [XBLOCK, R0_BLOCK])
    tmp10 = tl.where(xmask, tmp8, 0)
    tmp11 = tl.sum(tmp10, 1)[:, None].to(tl.float32)
    tmp13 = tl.full([1, 1], 512.0, tl.float32)
    tmp14 = (tmp11 / tmp13)
    tmp15 = tl.full([1, 1], 1e-06, tl.float32)
    tmp16 = tmp14 + tmp15
    tmp17 = libdevice.rsqrt(tmp16)
    tmp18 = tmp6 * tmp17
    tmp19 = tmp12 * tmp18
    tl.store(out_ptr1 + (r0_1 + 512*x0), tmp19, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/xq/cxqzcrhuwxbtlmkwmhmjjqf7tqx23h6vnfvut6o5lglkitmpwwjm.py
# Topologically Sorted Source Nodes: [attn_output_44, attention_output_7, attn_output_49, layer_output_1, hidden_states_61, hidden_states_62, attn_output_54, attention_output_8, pow_21, variance_20, add_45, rsqrt_20, hidden_states_64, normed_hidden_states_11], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_45 => add_46
#   attention_output_7 => add_39
#   attention_output_8 => add_45
#   attn_output_44 => view_146
#   attn_output_49 => view_159
#   attn_output_54 => view_177
#   hidden_states_61 => view_163
#   hidden_states_62 => add_43
#   hidden_states_64 => mul_43
#   layer_output_1 => add_41
#   normed_hidden_states_11 => mul_44
#   pow_21 => pow_21
#   rsqrt_20 => rsqrt_20
#   variance_20 => mean_20
# Graph fragment:
#   %add_37 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0" = PlaceHolder[target=add_37]
#   %mm_49 : Tensor "f32[32, 512][512, 1]cuda:0" = PlaceHolder[target=mm_49]
#   %mm_53 : Tensor "f32[32, 512][512, 1]cuda:0" = PlaceHolder[target=mm_53]
#   %mm_55 : Tensor "f32[32, 512][512, 1]cuda:0" = PlaceHolder[target=mm_55]
#   %mm_59 : Tensor "f32[32, 512][512, 1]cuda:0" = PlaceHolder[target=mm_59]
#   %add_45 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0" = PlaceHolder[target=add_45]
#   %_frozen_param83 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param83]
#   %buf159 : Tensor "f32[2, 16, 1][16, 1, 32]cuda:0" = PlaceHolder[target=buf159]
#   %view_146 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_49, [2, 16, 512]), kwargs = {})
#   %add_39 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_37, %view_146), kwargs = {})
#   %view_159 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_53, [2, 16, 512]), kwargs = {})
#   %add_41 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_39, %view_159), kwargs = {})
#   %view_163 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_55, [2, 16, 512]), kwargs = {})
#   %add_43 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_41, %view_163), kwargs = {})
#   %view_177 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_59, [2, 16, 512]), kwargs = {})
#   %add_45 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_43, %view_177), kwargs = {})
#   %pow_21 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%add_45, 2), kwargs = {})
#   %mean_20 : Tensor "f32[2, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_21, [-1], True), kwargs = {})
#   %add_46 : Tensor "f32[2, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_20, 1e-06), kwargs = {})
#   %rsqrt_20 : Tensor "f32[2, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_46,), kwargs = {})
#   %mul_43 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_45, %rsqrt_20), kwargs = {})
#   %mul_44 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg83_1, %mul_43), kwargs = {})
#   return %add_45,%buf159,%mul_44
triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_21 = async_compile.triton('triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_21', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_21', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 6, 'num_store': 2, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 591872}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_21(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp1 = tl.load(in_ptr0 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tl.load(in_ptr1 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp5 = tl.load(in_ptr2 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp7 = tl.load(in_ptr3 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp14 = tl.load(in_ptr4 + (r0_1), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 + tmp3
    tmp6 = tmp4 + tmp5
    tmp8 = tmp6 + tmp7
    tmp9 = tmp8 * tmp8
    tmp10 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
    tmp12 = tl.where(xmask, tmp10, 0)
    tmp13 = tl.sum(tmp12, 1)[:, None].to(tl.float32)
    tmp15 = tl.full([1, 1], 512.0, tl.float32)
    tmp16 = (tmp13 / tmp15)
    tmp17 = tl.full([1, 1], 1e-06, tl.float32)
    tmp18 = tmp16 + tmp17
    tmp19 = libdevice.rsqrt(tmp18)
    tmp20 = tmp8 * tmp19
    tmp21 = tmp14 * tmp20
    tl.store(in_out_ptr0 + (r0_1 + 512*x0), tmp8, xmask)
    tl.store(out_ptr1 + (r0_1 + 512*x0), tmp21, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/sm/csmnkcufvn2a35hxznivma5mb6mqcz5gba34bszx4k46e2mje3ys.py
# Topologically Sorted Source Nodes: [attn_output_84, attention_output_11, attn_output_89, layer_output_5, hidden_states_93, hidden_states_94, pow_32, variance_31, add_67, rsqrt_31, hidden_states_95, hidden_states_96], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_67 => add_68
#   attention_output_11 => add_63
#   attn_output_84 => view_270
#   attn_output_89 => view_283
#   hidden_states_93 => view_287
#   hidden_states_94 => add_67
#   hidden_states_95 => mul_65
#   hidden_states_96 => mul_66
#   layer_output_5 => add_65
#   pow_32 => pow_32
#   rsqrt_31 => rsqrt_31
#   variance_31 => mean_31
# Graph fragment:
#   %add_61 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0" = PlaceHolder[target=add_61]
#   %mm_89 : Tensor "f32[32, 512][512, 1]cuda:0" = PlaceHolder[target=mm_89]
#   %mm_93 : Tensor "f32[32, 512][512, 1]cuda:0" = PlaceHolder[target=mm_93]
#   %mm_95 : Tensor "f32[32, 512][512, 1]cuda:0" = PlaceHolder[target=mm_95]
#   %_frozen_param130 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param130]
#   %buf247 : Tensor "f32[2, 16, 1][16, 1, 32]cuda:0" = PlaceHolder[target=buf247]
#   %view_270 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_89, [2, 16, 512]), kwargs = {})
#   %add_63 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_61, %view_270), kwargs = {})
#   %view_283 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_93, [2, 16, 512]), kwargs = {})
#   %add_65 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_63, %view_283), kwargs = {})
#   %view_287 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_95, [2, 16, 512]), kwargs = {})
#   %add_67 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_65, %view_287), kwargs = {})
#   %pow_32 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%add_67, 2), kwargs = {})
#   %mean_31 : Tensor "f32[2, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_32, [-1], True), kwargs = {})
#   %add_68 : Tensor "f32[2, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_31, 1e-06), kwargs = {})
#   %rsqrt_31 : Tensor "f32[2, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_68,), kwargs = {})
#   %mul_65 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_67, %rsqrt_31), kwargs = {})
#   %mul_66 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg130_1, %mul_65), kwargs = {})
#   return %buf247,%mul_66
triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_22 = async_compile.triton('triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_22', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_22', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 395264}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_22(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp1 = tl.load(in_ptr0 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tl.load(in_ptr1 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp5 = tl.load(in_ptr2 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp12 = tl.load(in_ptr3 + (r0_1), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 + tmp3
    tmp6 = tmp4 + tmp5
    tmp7 = tmp6 * tmp6
    tmp8 = tl.broadcast_to(tmp7, [XBLOCK, R0_BLOCK])
    tmp10 = tl.where(xmask, tmp8, 0)
    tmp11 = tl.sum(tmp10, 1)[:, None].to(tl.float32)
    tmp13 = tl.full([1, 1], 512.0, tl.float32)
    tmp14 = (tmp11 / tmp13)
    tmp15 = tl.full([1, 1], 1e-06, tl.float32)
    tmp16 = tmp14 + tmp15
    tmp17 = libdevice.rsqrt(tmp16)
    tmp18 = tmp6 * tmp17
    tmp19 = tmp12 * tmp18
    tl.store(in_out_ptr0 + (r0_1 + 512*x0), tmp19, xmask)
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
            buf18 = empty_strided_cuda((1, 8, 32, 32), (0, 1024, 32, 1), torch.float32)
            buf34 = empty_strided_cuda((1, 8, 32, 32), (0, 1024, 32, 1), torch.float32)
            buf49 = empty_strided_cuda((1, 8, 32, 32), (0, 1024, 32, 1), torch.float32)
            buf65 = empty_strided_cuda((1, 8, 32, 32), (0, 1024, 32, 1), torch.float32)
            buf80 = empty_strided_cuda((1, 8, 32, 32), (0, 1024, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear, view, query_states, linear_1, view_1, key_states, linear_2, view_2, value_states, arange, memory_position, context_position, relative_position, gt, to_1, relative_buckets, relative_position_1, is_small, float_1, truediv, log, truediv_1, mul_3, to_2, relative_position_if_large, full_like, relative_position_if_large_1, where, relative_buckets_1, values, permute, values_1, attention_mask, attn_output, linear_6, view_3, query_states_1, linear_7, view_4, key_states_1, linear_8, view_5, value_states_1, attn_output_5, linear_12, view_6, query_states_2, linear_13, view_7, key_states_2, linear_14, view_8, value_states_2, attn_output_10, linear_18, view_9, query_states_3, linear_19, view_10, key_states_3, linear_20, view_11, value_states_3, attn_output_15, linear_24, view_12, query_states_4, linear_25, view_13, key_states_4, linear_26, view_14, value_states_4, attn_output_20, linear_30, view_15, query_states_5, linear_31, view_16, key_states_5, linear_32, view_17, value_states_5, attn_output_25], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.arange, aten.unsqueeze, aten.add, aten.sub, aten.gt, aten._to_copy, aten.abs, aten.lt, aten.div, aten.log, aten.mul, aten.full_like, aten.minimum, aten.where, aten.embedding, aten.permute, aten.clone, aten.expand, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_abs_add_arange_clone_div_embedding_expand_full_like_gt_log_lt_minimum_mul_permute_split_with_sizes_sub_transpose_unsqueeze_view_where_0.run(_frozen_param5, buf3, buf18, buf34, buf49, buf65, buf80, 8192, stream=raw_stream0)
            assert_size_stride(arg131_1, (2, 32), (32, 1), 'input')
            arg131_1 = copy_if_misaligned(arg131_1)
            buf1 = empty_strided_cuda((2, 32, 512), (16384, 512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [inputs_embeds, pow_1, variance, add, rsqrt, hidden_states_1, normed_hidden_states], Original ATen: [aten.embedding, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_embedding_mean_mul_pow_rsqrt_1.run(arg131_1, _frozen_param0, _frozen_param1, buf1, 64, 512, stream=raw_stream0)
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
            buf9 = reinterpret_tensor(buf1, (64, 512), (512, 1), 0); del buf1  # reuse
            # Topologically Sorted Source Nodes: [transpose_3, reshape_1, attn_output_4], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf5, (64, 512), (512, 1), 0), _frozen_param134, out=buf9)
            buf11 = reinterpret_tensor(buf5, (2, 32, 512), (16384, 512, 1), 0); del buf5  # reuse
            # Topologically Sorted Source Nodes: [inputs_embeds, attn_output_4, attention_output, pow_2, variance_1, add_5, rsqrt_1, hidden_states_2, forwarded_states], Original ATen: [aten.embedding, aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_embedding_mean_mul_pow_rsqrt_2.run(arg131_1, _frozen_param0, buf9, _frozen_param7, buf11, 64, 512, stream=raw_stream0)
            buf12 = empty_strided_cuda((64, 2048), (2048, 1), torch.float32)
            # Topologically Sorted Source Nodes: [inputs_embeds, attn_output_4, attention_output, pow_2, variance_1, add_5, rsqrt_1, hidden_states_2, forwarded_states, hidden_states_3], Original ATen: [aten.embedding, aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf11, (64, 512), (512, 1), 0), _frozen_param135, out=buf12)
            buf13 = reinterpret_tensor(buf12, (2, 32, 2048), (65536, 2048, 1), 0); del buf12  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_3, hidden_states_4], Original ATen: [aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_relu_3.run(buf13, 131072, stream=raw_stream0)
            buf14 = reinterpret_tensor(buf11, (64, 512), (512, 1), 0); del buf11  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_3, hidden_states_4, hidden_states_6], Original ATen: [aten._unsafe_view, aten.relu, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf13, (64, 2048), (2048, 1), 0), _frozen_param136, out=buf14)
            buf16 = empty_strided_cuda((2, 32, 512), (16384, 512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [inputs_embeds, attn_output_4, attention_output, hidden_states_6, hidden_states_7, pow_3, variance_2, add_7, rsqrt_2, hidden_states_8, normed_hidden_states_1], Original ATen: [aten.embedding, aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_embedding_mean_mul_pow_rsqrt_4.run(arg131_1, _frozen_param0, buf9, buf14, _frozen_param10, buf16, 64, 512, stream=raw_stream0)
            buf17 = buf2; del buf2  # reuse
            # Topologically Sorted Source Nodes: [inputs_embeds, attn_output_4, attention_output, hidden_states_6, hidden_states_7, pow_3, variance_2, add_7, rsqrt_2, hidden_states_8, normed_hidden_states_1, linear_6], Original ATen: [aten.embedding, aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf16, (64, 512), (512, 1), 0), _frozen_param228, out=buf17)
            # Topologically Sorted Source Nodes: [arange, memory_position, context_position, relative_position, gt, to_1, relative_buckets, relative_position_1, is_small, float_1, truediv, log, truediv_1, mul_3, to_2, relative_position_if_large, full_like, relative_position_if_large_1, where, relative_buckets_1, values, permute, values_1, attention_mask, attn_output, linear_6, view_3, query_states_1, linear_7, view_4, key_states_1, linear_8, view_5, value_states_1, attn_output_5], Original ATen: [aten.arange, aten.unsqueeze, aten.add, aten.sub, aten.gt, aten._to_copy, aten.abs, aten.lt, aten.div, aten.log, aten.mul, aten.full_like, aten.minimum, aten.where, aten.embedding, aten.permute, aten.clone, aten.expand, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf19 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf17, (2, 8, 32, 64), (49152, 64, 1536, 1), 512), reinterpret_tensor(buf17, (2, 8, 32, 64), (49152, 64, 1536, 1), 1024), reinterpret_tensor(buf17, (2, 8, 32, 64), (49152, 64, 1536, 1), 0), reinterpret_tensor(buf18, (2, 8, 32, 32), (0, 1024, 32, 1), 0), False, scale=1.0)
            del buf18
            buf20 = buf19[0]
            assert_tensor_metadata(buf20, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf20, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf19
            buf24 = reinterpret_tensor(buf16, (64, 512), (512, 1), 0); del buf16  # reuse
            # Topologically Sorted Source Nodes: [transpose_7, reshape_3, attn_output_9], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf20, (64, 512), (512, 1), 0), _frozen_param140, out=buf24)
            buf25 = reinterpret_tensor(buf9, (2, 32, 512), (16384, 512, 1), 0); del buf9  # reuse
            buf27 = reinterpret_tensor(buf20, (2, 32, 512), (16384, 512, 1), 0); del buf20  # reuse
            # Topologically Sorted Source Nodes: [inputs_embeds, attn_output_4, attention_output, hidden_states_6, hidden_states_7, attn_output_9, attention_output_1, pow_4, variance_3, add_9, rsqrt_3, hidden_states_9, forwarded_states_1], Original ATen: [aten.embedding, aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_embedding_mean_mul_pow_rsqrt_5.run(buf25, arg131_1, _frozen_param0, buf14, buf24, _frozen_param15, buf27, 64, 512, stream=raw_stream0)
            buf28 = reinterpret_tensor(buf13, (64, 2048), (2048, 1), 0); del buf13  # reuse
            # Topologically Sorted Source Nodes: [pow_4, variance_3, add_9, rsqrt_3, hidden_states_9, forwarded_states_1, hidden_states_10], Original ATen: [aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf27, (64, 512), (512, 1), 0), _frozen_param141, out=buf28)
            buf29 = reinterpret_tensor(buf28, (2, 32, 2048), (65536, 2048, 1), 0); del buf28  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_10, hidden_states_11], Original ATen: [aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_relu_3.run(buf29, 131072, stream=raw_stream0)
            buf30 = reinterpret_tensor(buf27, (64, 512), (512, 1), 0); del buf27  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_10, hidden_states_11, hidden_states_13], Original ATen: [aten._unsafe_view, aten.relu, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf29, (64, 2048), (2048, 1), 0), _frozen_param142, out=buf30)
            buf32 = reinterpret_tensor(buf24, (2, 32, 512), (16384, 512, 1), 0); del buf24  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_13, hidden_states_14, pow_5, variance_4, add_11, rsqrt_4, hidden_states_15, normed_hidden_states_2], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_6.run(buf25, buf30, _frozen_param18, buf32, 64, 512, stream=raw_stream0)
            buf33 = buf17; del buf17  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_13, hidden_states_14, pow_5, variance_4, add_11, rsqrt_4, hidden_states_15, normed_hidden_states_2, linear_12], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf32, (64, 512), (512, 1), 0), _frozen_param229, out=buf33)
            # Topologically Sorted Source Nodes: [arange, memory_position, context_position, relative_position, gt, to_1, relative_buckets, relative_position_1, is_small, float_1, truediv, log, truediv_1, mul_3, to_2, relative_position_if_large, full_like, relative_position_if_large_1, where, relative_buckets_1, values, permute, values_1, attention_mask, attn_output, linear_12, view_6, query_states_2, linear_13, view_7, key_states_2, linear_14, view_8, value_states_2, attn_output_10], Original ATen: [aten.arange, aten.unsqueeze, aten.add, aten.sub, aten.gt, aten._to_copy, aten.abs, aten.lt, aten.div, aten.log, aten.mul, aten.full_like, aten.minimum, aten.where, aten.embedding, aten.permute, aten.clone, aten.expand, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf35 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf33, (2, 8, 32, 64), (49152, 64, 1536, 1), 512), reinterpret_tensor(buf33, (2, 8, 32, 64), (49152, 64, 1536, 1), 1024), reinterpret_tensor(buf33, (2, 8, 32, 64), (49152, 64, 1536, 1), 0), reinterpret_tensor(buf34, (2, 8, 32, 32), (0, 1024, 32, 1), 0), False, scale=1.0)
            del buf33
            del buf34
            buf36 = buf35[0]
            assert_tensor_metadata(buf36, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf36, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf35
            buf40 = reinterpret_tensor(buf32, (64, 512), (512, 1), 0); del buf32  # reuse
            # Topologically Sorted Source Nodes: [transpose_11, reshape_5, attn_output_14], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf36, (64, 512), (512, 1), 0), _frozen_param146, out=buf40)
            buf42 = reinterpret_tensor(buf36, (2, 32, 512), (16384, 512, 1), 0); del buf36  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_13, hidden_states_14, attn_output_14, attention_output_2, pow_6, variance_5, add_13, rsqrt_5, hidden_states_16, forwarded_states_2], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_7.run(buf25, buf30, buf40, _frozen_param23, buf42, 64, 512, stream=raw_stream0)
            buf43 = reinterpret_tensor(buf29, (64, 2048), (2048, 1), 0); del buf29  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_13, hidden_states_14, attn_output_14, attention_output_2, pow_6, variance_5, add_13, rsqrt_5, hidden_states_16, forwarded_states_2, hidden_states_17], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf42, (64, 512), (512, 1), 0), _frozen_param147, out=buf43)
            buf44 = reinterpret_tensor(buf43, (2, 32, 2048), (65536, 2048, 1), 0); del buf43  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_17, hidden_states_18], Original ATen: [aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_relu_3.run(buf44, 131072, stream=raw_stream0)
            buf45 = reinterpret_tensor(buf42, (64, 512), (512, 1), 0); del buf42  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_17, hidden_states_18, hidden_states_20], Original ATen: [aten._unsafe_view, aten.relu, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf44, (64, 2048), (2048, 1), 0), _frozen_param148, out=buf45)
            buf47 = reinterpret_tensor(buf14, (2, 32, 512), (16384, 512, 1), 0); del buf14  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_13, hidden_states_14, attn_output_14, attention_output_2, hidden_states_20, hidden_states_21, pow_7, variance_6, add_15, rsqrt_6, hidden_states_22, normed_hidden_states_3], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_8.run(buf25, buf30, buf40, buf45, _frozen_param26, buf47, 64, 512, stream=raw_stream0)
            buf48 = empty_strided_cuda((64, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_13, hidden_states_14, attn_output_14, attention_output_2, hidden_states_20, hidden_states_21, pow_7, variance_6, add_15, rsqrt_6, hidden_states_22, normed_hidden_states_3, linear_18], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf47, (64, 512), (512, 1), 0), _frozen_param230, out=buf48)
            # Topologically Sorted Source Nodes: [arange, memory_position, context_position, relative_position, gt, to_1, relative_buckets, relative_position_1, is_small, float_1, truediv, log, truediv_1, mul_3, to_2, relative_position_if_large, full_like, relative_position_if_large_1, where, relative_buckets_1, values, permute, values_1, attention_mask, attn_output, linear_18, view_9, query_states_3, linear_19, view_10, key_states_3, linear_20, view_11, value_states_3, attn_output_15], Original ATen: [aten.arange, aten.unsqueeze, aten.add, aten.sub, aten.gt, aten._to_copy, aten.abs, aten.lt, aten.div, aten.log, aten.mul, aten.full_like, aten.minimum, aten.where, aten.embedding, aten.permute, aten.clone, aten.expand, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf50 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf48, (2, 8, 32, 64), (49152, 64, 1536, 1), 512), reinterpret_tensor(buf48, (2, 8, 32, 64), (49152, 64, 1536, 1), 1024), reinterpret_tensor(buf48, (2, 8, 32, 64), (49152, 64, 1536, 1), 0), reinterpret_tensor(buf49, (2, 8, 32, 32), (0, 1024, 32, 1), 0), False, scale=1.0)
            del buf49
            buf51 = buf50[0]
            assert_tensor_metadata(buf51, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf51, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf50
            buf55 = reinterpret_tensor(buf47, (64, 512), (512, 1), 0); del buf47  # reuse
            # Topologically Sorted Source Nodes: [transpose_15, reshape_7, attn_output_19], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf51, (64, 512), (512, 1), 0), _frozen_param152, out=buf55)
            buf56 = buf25; del buf25  # reuse
            buf58 = reinterpret_tensor(buf51, (2, 32, 512), (16384, 512, 1), 0); del buf51  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_13, hidden_states_14, attn_output_14, attention_output_2, hidden_states_20, hidden_states_21, attn_output_19, attention_output_3, pow_8, variance_7, add_17, rsqrt_7, hidden_states_23, forwarded_states_3], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_9.run(buf56, buf30, buf40, buf45, buf55, _frozen_param31, buf58, 64, 512, stream=raw_stream0)
            del buf30
            del buf40
            buf59 = reinterpret_tensor(buf44, (64, 2048), (2048, 1), 0); del buf44  # reuse
            # Topologically Sorted Source Nodes: [pow_8, variance_7, add_17, rsqrt_7, hidden_states_23, forwarded_states_3, hidden_states_24], Original ATen: [aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf58, (64, 512), (512, 1), 0), _frozen_param153, out=buf59)
            buf60 = reinterpret_tensor(buf59, (2, 32, 2048), (65536, 2048, 1), 0); del buf59  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_24, hidden_states_25], Original ATen: [aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_relu_3.run(buf60, 131072, stream=raw_stream0)
            buf61 = reinterpret_tensor(buf58, (64, 512), (512, 1), 0); del buf58  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_24, hidden_states_25, hidden_states_27], Original ATen: [aten._unsafe_view, aten.relu, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf60, (64, 2048), (2048, 1), 0), _frozen_param154, out=buf61)
            buf63 = reinterpret_tensor(buf55, (2, 32, 512), (16384, 512, 1), 0); del buf55  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_27, hidden_states_28, pow_9, variance_8, add_19, rsqrt_8, hidden_states_29, normed_hidden_states_4], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_6.run(buf56, buf61, _frozen_param34, buf63, 64, 512, stream=raw_stream0)
            buf64 = buf48; del buf48  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_27, hidden_states_28, pow_9, variance_8, add_19, rsqrt_8, hidden_states_29, normed_hidden_states_4, linear_24], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf63, (64, 512), (512, 1), 0), _frozen_param231, out=buf64)
            # Topologically Sorted Source Nodes: [arange, memory_position, context_position, relative_position, gt, to_1, relative_buckets, relative_position_1, is_small, float_1, truediv, log, truediv_1, mul_3, to_2, relative_position_if_large, full_like, relative_position_if_large_1, where, relative_buckets_1, values, permute, values_1, attention_mask, attn_output, linear_24, view_12, query_states_4, linear_25, view_13, key_states_4, linear_26, view_14, value_states_4, attn_output_20], Original ATen: [aten.arange, aten.unsqueeze, aten.add, aten.sub, aten.gt, aten._to_copy, aten.abs, aten.lt, aten.div, aten.log, aten.mul, aten.full_like, aten.minimum, aten.where, aten.embedding, aten.permute, aten.clone, aten.expand, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf66 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf64, (2, 8, 32, 64), (49152, 64, 1536, 1), 512), reinterpret_tensor(buf64, (2, 8, 32, 64), (49152, 64, 1536, 1), 1024), reinterpret_tensor(buf64, (2, 8, 32, 64), (49152, 64, 1536, 1), 0), reinterpret_tensor(buf65, (2, 8, 32, 32), (0, 1024, 32, 1), 0), False, scale=1.0)
            del buf65
            buf67 = buf66[0]
            assert_tensor_metadata(buf67, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf67, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf66
            buf71 = reinterpret_tensor(buf63, (64, 512), (512, 1), 0); del buf63  # reuse
            # Topologically Sorted Source Nodes: [transpose_19, reshape_9, attn_output_24], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf67, (64, 512), (512, 1), 0), _frozen_param158, out=buf71)
            buf73 = reinterpret_tensor(buf67, (2, 32, 512), (16384, 512, 1), 0); del buf67  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_27, hidden_states_28, attn_output_24, attention_output_4, pow_10, variance_9, add_21, rsqrt_9, hidden_states_30, forwarded_states_4], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_7.run(buf56, buf61, buf71, _frozen_param39, buf73, 64, 512, stream=raw_stream0)
            buf74 = reinterpret_tensor(buf60, (64, 2048), (2048, 1), 0); del buf60  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_27, hidden_states_28, attn_output_24, attention_output_4, pow_10, variance_9, add_21, rsqrt_9, hidden_states_30, forwarded_states_4, hidden_states_31], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf73, (64, 512), (512, 1), 0), _frozen_param159, out=buf74)
            buf75 = reinterpret_tensor(buf74, (2, 32, 2048), (65536, 2048, 1), 0); del buf74  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_31, hidden_states_32], Original ATen: [aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_relu_3.run(buf75, 131072, stream=raw_stream0)
            buf76 = reinterpret_tensor(buf73, (64, 512), (512, 1), 0); del buf73  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_31, hidden_states_32, hidden_states_34], Original ATen: [aten._unsafe_view, aten.relu, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf75, (64, 2048), (2048, 1), 0), _frozen_param160, out=buf76)
            buf78 = reinterpret_tensor(buf45, (2, 32, 512), (16384, 512, 1), 0); del buf45  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_27, hidden_states_28, attn_output_24, attention_output_4, hidden_states_34, hidden_states_35, pow_11, variance_10, add_23, rsqrt_10, hidden_states_36, normed_hidden_states_5], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_8.run(buf56, buf61, buf71, buf76, _frozen_param42, buf78, 64, 512, stream=raw_stream0)
            buf79 = buf64; del buf64  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_27, hidden_states_28, attn_output_24, attention_output_4, hidden_states_34, hidden_states_35, pow_11, variance_10, add_23, rsqrt_10, hidden_states_36, normed_hidden_states_5, linear_30], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf78, (64, 512), (512, 1), 0), _frozen_param232, out=buf79)
            # Topologically Sorted Source Nodes: [arange, memory_position, context_position, relative_position, gt, to_1, relative_buckets, relative_position_1, is_small, float_1, truediv, log, truediv_1, mul_3, to_2, relative_position_if_large, full_like, relative_position_if_large_1, where, relative_buckets_1, values, permute, values_1, attention_mask, attn_output, linear_30, view_15, query_states_5, linear_31, view_16, key_states_5, linear_32, view_17, value_states_5, attn_output_25], Original ATen: [aten.arange, aten.unsqueeze, aten.add, aten.sub, aten.gt, aten._to_copy, aten.abs, aten.lt, aten.div, aten.log, aten.mul, aten.full_like, aten.minimum, aten.where, aten.embedding, aten.permute, aten.clone, aten.expand, aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf81 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf79, (2, 8, 32, 64), (49152, 64, 1536, 1), 512), reinterpret_tensor(buf79, (2, 8, 32, 64), (49152, 64, 1536, 1), 1024), reinterpret_tensor(buf79, (2, 8, 32, 64), (49152, 64, 1536, 1), 0), reinterpret_tensor(buf80, (2, 8, 32, 32), (0, 1024, 32, 1), 0), False, scale=1.0)
            del buf80
            buf82 = buf81[0]
            assert_tensor_metadata(buf82, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf82, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf81
            buf89 = empty_strided_cuda((1, 8, 16, 16), (0, 256, 16, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_36, view_18, query_states_6, linear_37, view_19, key_states_6, linear_38, view_20, value_states_6, arange_2, context_position_1, memory_position_1, causal_mask, causal_mask_1, relative_position_2, zeros_like, min_2, relative_position_3, is_small_1, float_2, truediv_2, log_1, truediv_3, mul_30, to_16, relative_position_if_large_2, full_like_1, relative_position_if_large_3, relative_buckets_2, values_2, permute_1, values_3, position_bias_mask, attention_mask_6, attn_output_30], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.arange, aten.add, aten.unsqueeze, aten.ge, aten.sub, aten.zeros_like, aten.minimum, aten.neg, aten.lt, aten._to_copy, aten.div, aten.log, aten.mul, aten.full_like, aten.embedding, aten.permute, aten.scalar_tensor, aten.where, aten.clone, aten.expand, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_clone_div_embedding_expand_full_like_ge_log_lt_minimum_mul_neg_permute_scalar_tensor_split_with_sizes_sub_transpose_unsqueeze_view_where_zeros_like_10.run(_frozen_param55, buf89, 2048, stream=raw_stream0)
            buf87 = empty_strided_cuda((2, 16, 512), (8192, 512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [getitem, inputs_embeds_1, pow_14, variance_13, add_28, rsqrt_13, hidden_states_47, normed_hidden_states_6], Original ATen: [aten.slice, aten.embedding, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_embedding_mean_mul_pow_rsqrt_slice_11.run(arg131_1, _frozen_param0, _frozen_param51, buf87, 32, 512, stream=raw_stream0)
            buf88 = empty_strided_cuda((32, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [getitem, inputs_embeds_1, pow_14, variance_13, add_28, rsqrt_13, hidden_states_47, normed_hidden_states_6, linear_36], Original ATen: [aten.slice, aten.embedding, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf87, (32, 512), (512, 1), 0), _frozen_param233, out=buf88)
            # Topologically Sorted Source Nodes: [linear_36, view_18, query_states_6, linear_37, view_19, key_states_6, linear_38, view_20, value_states_6, arange_2, context_position_1, memory_position_1, causal_mask, causal_mask_1, relative_position_2, zeros_like, min_2, relative_position_3, is_small_1, float_2, truediv_2, log_1, truediv_3, mul_30, to_16, relative_position_if_large_2, full_like_1, relative_position_if_large_3, relative_buckets_2, values_2, permute_1, values_3, position_bias_mask, attention_mask_6, attn_output_30], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten.arange, aten.add, aten.unsqueeze, aten.ge, aten.sub, aten.zeros_like, aten.minimum, aten.neg, aten.lt, aten._to_copy, aten.div, aten.log, aten.mul, aten.full_like, aten.embedding, aten.permute, aten.scalar_tensor, aten.where, aten.clone, aten.expand, aten._scaled_dot_product_efficient_attention]
            buf90 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf88, (2, 8, 16, 64), (24576, 64, 1536, 1), 512), reinterpret_tensor(buf88, (2, 8, 16, 64), (24576, 64, 1536, 1), 1024), reinterpret_tensor(buf88, (2, 8, 16, 64), (24576, 64, 1536, 1), 0), reinterpret_tensor(buf89, (2, 8, 16, 16), (0, 256, 16, 1), 0), False, scale=1.0)
            del buf88
            buf91 = buf90[0]
            assert_tensor_metadata(buf91, (2, 8, 16, 64), (8192, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf91, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf90
            buf108 = reinterpret_tensor(buf87, (32, 512), (512, 1), 0); del buf87  # reuse
            # Topologically Sorted Source Nodes: [transpose_27, reshape_13, attn_output_34], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf91, (32, 512), (512, 1), 0), _frozen_param170, out=buf108)
            buf110 = reinterpret_tensor(buf91, (2, 16, 512), (8192, 512, 1), 0); del buf91  # reuse
            # Topologically Sorted Source Nodes: [getitem, inputs_embeds_1, attn_output_34, attention_output_6, pow_15, variance_14, add_33, rsqrt_14, hidden_states_48, normed_hidden_states_7], Original ATen: [aten.slice, aten.embedding, aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_embedding_mean_mul_pow_rsqrt_slice_12.run(arg131_1, _frozen_param0, buf108, _frozen_param57, buf110, 32, 512, stream=raw_stream0)
            buf111 = empty_strided_cuda((32, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [getitem, inputs_embeds_1, attn_output_34, attention_output_6, pow_15, variance_14, add_33, rsqrt_14, hidden_states_48, normed_hidden_states_7, linear_40], Original ATen: [aten.slice, aten.embedding, aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf110, (32, 512), (512, 1), 0), _frozen_param171, out=buf111)
            buf95 = reinterpret_tensor(buf78, (64, 512), (512, 1), 0); del buf78  # reuse
            # Topologically Sorted Source Nodes: [transpose_23, reshape_11, attn_output_29], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf82, (64, 512), (512, 1), 0), _frozen_param164, out=buf95)
            buf96 = buf56; del buf56  # reuse
            buf98 = reinterpret_tensor(buf82, (2, 32, 512), (16384, 512, 1), 0); del buf82  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_27, hidden_states_28, attn_output_24, attention_output_4, hidden_states_34, hidden_states_35, attn_output_29, attention_output_5, pow_12, variance_11, add_25, rsqrt_11, hidden_states_37, forwarded_states_5], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_9.run(buf96, buf61, buf71, buf76, buf95, _frozen_param47, buf98, 64, 512, stream=raw_stream0)
            del buf61
            del buf71
            del buf76
            del buf95
            buf99 = reinterpret_tensor(buf75, (64, 2048), (2048, 1), 0); del buf75  # reuse
            # Topologically Sorted Source Nodes: [pow_12, variance_11, add_25, rsqrt_11, hidden_states_37, forwarded_states_5, hidden_states_38], Original ATen: [aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf98, (64, 512), (512, 1), 0), _frozen_param165, out=buf99)
            buf100 = reinterpret_tensor(buf99, (2, 32, 2048), (65536, 2048, 1), 0); del buf99  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_38, hidden_states_39], Original ATen: [aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_relu_3.run(buf100, 131072, stream=raw_stream0)
            buf101 = reinterpret_tensor(buf98, (64, 512), (512, 1), 0); del buf98  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_38, hidden_states_39, hidden_states_41], Original ATen: [aten._unsafe_view, aten.relu, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf100, (64, 2048), (2048, 1), 0), _frozen_param166, out=buf101)
            del buf100
            buf103 = buf96; del buf96  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_41, hidden_states_42, pow_13, variance_12, add_27, rsqrt_12, hidden_states_43, hidden_states_44], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_13.run(buf103, buf101, _frozen_param50, 64, 512, stream=raw_stream0)
            del buf101
            buf107 = buf79; del buf79  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_41, hidden_states_42, pow_13, variance_12, add_27, rsqrt_12, hidden_states_43, hidden_states_44, linear_41], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf103, (64, 512), (512, 1), 0), _frozen_param242, out=buf107)
            # Topologically Sorted Source Nodes: [linear_40, view_22, query_states_7, linear_41, view_23, key_states_7, linear_42, view_24, value_states_7, attn_output_35], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf112 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf111, (2, 8, 16, 64), (8192, 64, 512, 1), 0), reinterpret_tensor(buf107, (2, 8, 32, 64), (49152, 64, 1536, 1), 512), reinterpret_tensor(buf107, (2, 8, 32, 64), (49152, 64, 1536, 1), 1024), None, False, scale=1.0)
            buf113 = buf112[0]
            assert_tensor_metadata(buf113, (2, 8, 16, 64), (8192, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf113, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf112
            buf127 = buf89; del buf89  # reuse
            buf151 = empty_strided_cuda((1, 8, 16, 16), (0, 256, 16, 1), torch.float32)
            buf176 = empty_strided_cuda((1, 8, 16, 16), (0, 256, 16, 1), torch.float32)
            buf201 = empty_strided_cuda((1, 8, 16, 16), (0, 256, 16, 1), torch.float32)
            # Topologically Sorted Source Nodes: [arange_2, context_position_1, memory_position_1, causal_mask, causal_mask_1, relative_position_2, zeros_like, min_2, relative_position_3, is_small_1, float_2, truediv_2, log_1, truediv_3, mul_30, to_16, relative_position_if_large_2, full_like_1, relative_position_if_large_3, relative_buckets_2, values_2, permute_1, values_3, position_bias_mask, attention_mask_6, attn_output_30, linear_46, view_25, query_states_8, linear_47, view_26, key_states_8, linear_48, view_27, value_states_8, attn_output_40, linear_56, view_32, query_states_10, linear_57, view_33, key_states_10, linear_58, view_34, value_states_10, attn_output_50, linear_66, view_39, query_states_12, linear_67, view_40, key_states_12, linear_68, view_41, value_states_12, attn_output_60, linear_76, view_46, query_states_14, linear_77, view_47, key_states_14, linear_78, view_48, value_states_14, attn_output_70], Original ATen: [aten.arange, aten.add, aten.unsqueeze, aten.ge, aten.view, aten.sub, aten.zeros_like, aten.minimum, aten.neg, aten.lt, aten._to_copy, aten.div, aten.log, aten.mul, aten.full_like, aten.embedding, aten.permute, aten.scalar_tensor, aten.where, aten.clone, aten.expand, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_clone_div_embedding_expand_full_like_ge_log_lt_minimum_mul_neg_permute_scalar_tensor_split_with_sizes_sub_transpose_unsqueeze_view_where_zeros_like_14.run(_frozen_param55, buf127, buf151, buf176, buf201, 2048, stream=raw_stream0)
            buf117 = buf111; del buf111  # reuse
            # Topologically Sorted Source Nodes: [transpose_31, reshape_15, attn_output_39], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf113, (32, 512), (512, 1), 0), _frozen_param174, out=buf117)
            buf119 = reinterpret_tensor(buf113, (2, 16, 512), (8192, 512, 1), 0); del buf113  # reuse
            # Topologically Sorted Source Nodes: [getitem, inputs_embeds_1, attn_output_34, attention_output_6, attn_output_39, layer_output, pow_16, variance_15, add_35, rsqrt_15, hidden_states_49, forwarded_states_6], Original ATen: [aten.slice, aten.embedding, aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_embedding_mean_mul_pow_rsqrt_slice_15.run(arg131_1, _frozen_param0, buf108, buf117, _frozen_param62, buf119, 32, 512, stream=raw_stream0)
            buf120 = empty_strided_cuda((32, 2048), (2048, 1), torch.float32)
            # Topologically Sorted Source Nodes: [getitem, inputs_embeds_1, attn_output_34, attention_output_6, attn_output_39, layer_output, pow_16, variance_15, add_35, rsqrt_15, hidden_states_49, forwarded_states_6, hidden_states_50], Original ATen: [aten.slice, aten.embedding, aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf119, (32, 512), (512, 1), 0), _frozen_param175, out=buf120)
            buf121 = reinterpret_tensor(buf120, (2, 16, 2048), (32768, 2048, 1), 0); del buf120  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_50, hidden_states_51], Original ATen: [aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_relu_16.run(buf121, 65536, stream=raw_stream0)
            buf122 = reinterpret_tensor(buf119, (32, 512), (512, 1), 0); del buf119  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_50, hidden_states_51, hidden_states_53], Original ATen: [aten._unsafe_view, aten.relu, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf121, (32, 2048), (2048, 1), 0), _frozen_param176, out=buf122)
            buf123 = reinterpret_tensor(buf108, (2, 16, 512), (8192, 512, 1), 0); del buf108  # reuse
            buf125 = buf110; del buf110  # reuse
            # Topologically Sorted Source Nodes: [getitem, inputs_embeds_1, attn_output_34, attention_output_6, attn_output_39, layer_output, hidden_states_53, hidden_states_54, pow_17, variance_16, add_37, rsqrt_16, hidden_states_55, normed_hidden_states_8], Original ATen: [aten.slice, aten.embedding, aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_embedding_mean_mul_pow_rsqrt_slice_17.run(buf123, arg131_1, _frozen_param0, buf117, buf122, _frozen_param65, buf125, 32, 512, stream=raw_stream0)
            del arg131_1
            del buf117
            buf126 = empty_strided_cuda((32, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [pow_17, variance_16, add_37, rsqrt_16, hidden_states_55, normed_hidden_states_8, linear_46], Original ATen: [aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf125, (32, 512), (512, 1), 0), _frozen_param234, out=buf126)
            # Topologically Sorted Source Nodes: [arange_2, context_position_1, memory_position_1, causal_mask, causal_mask_1, relative_position_2, zeros_like, min_2, relative_position_3, is_small_1, float_2, truediv_2, log_1, truediv_3, mul_30, to_16, relative_position_if_large_2, full_like_1, relative_position_if_large_3, relative_buckets_2, values_2, permute_1, values_3, position_bias_mask, attention_mask_6, attn_output_30, linear_46, view_25, query_states_8, linear_47, view_26, key_states_8, linear_48, view_27, value_states_8, attn_output_40], Original ATen: [aten.arange, aten.add, aten.unsqueeze, aten.ge, aten.view, aten.sub, aten.zeros_like, aten.minimum, aten.neg, aten.lt, aten._to_copy, aten.div, aten.log, aten.mul, aten.full_like, aten.embedding, aten.permute, aten.scalar_tensor, aten.where, aten.clone, aten.expand, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf128 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf126, (2, 8, 16, 64), (24576, 64, 1536, 1), 512), reinterpret_tensor(buf126, (2, 8, 16, 64), (24576, 64, 1536, 1), 1024), reinterpret_tensor(buf126, (2, 8, 16, 64), (24576, 64, 1536, 1), 0), reinterpret_tensor(buf127, (2, 8, 16, 16), (0, 256, 16, 1), 0), False, scale=1.0)
            del buf127
            buf129 = buf128[0]
            assert_tensor_metadata(buf129, (2, 8, 16, 64), (8192, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf129, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf128
            buf133 = reinterpret_tensor(buf125, (32, 512), (512, 1), 0); del buf125  # reuse
            # Topologically Sorted Source Nodes: [transpose_35, reshape_17, attn_output_44], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf129, (32, 512), (512, 1), 0), _frozen_param180, out=buf133)
            buf135 = reinterpret_tensor(buf129, (2, 16, 512), (8192, 512, 1), 0); del buf129  # reuse
            # Topologically Sorted Source Nodes: [attn_output_44, attention_output_7, pow_18, variance_17, add_39, rsqrt_17, hidden_states_56, normed_hidden_states_9], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_18.run(buf123, buf133, _frozen_param70, buf135, 32, 512, stream=raw_stream0)
            buf136 = buf122; del buf122  # reuse
            # Topologically Sorted Source Nodes: [attn_output_44, attention_output_7, pow_18, variance_17, add_39, rsqrt_17, hidden_states_56, normed_hidden_states_9, linear_50], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf135, (32, 512), (512, 1), 0), _frozen_param181, out=buf136)
            buf106 = empty_strided_cuda((64, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_41, hidden_states_42, pow_13, variance_12, add_27, rsqrt_12, hidden_states_43, hidden_states_44, linear_41], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf103, (64, 512), (512, 1), 0), _frozen_param241, out=buf106)
            # Topologically Sorted Source Nodes: [linear_50, view_29, query_states_9, linear_51, view_30, key_states_9, linear_52, view_31, value_states_9, attn_output_45], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf137 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf136, (2, 8, 16, 64), (8192, 64, 512, 1), 0), reinterpret_tensor(buf106, (2, 8, 32, 64), (49152, 64, 1536, 1), 512), reinterpret_tensor(buf106, (2, 8, 32, 64), (49152, 64, 1536, 1), 1024), None, False, scale=1.0)
            buf138 = buf137[0]
            assert_tensor_metadata(buf138, (2, 8, 16, 64), (8192, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf138, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf137
            buf142 = buf136; del buf136  # reuse
            # Topologically Sorted Source Nodes: [transpose_39, reshape_19, attn_output_49], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf138, (32, 512), (512, 1), 0), _frozen_param184, out=buf142)
            buf144 = reinterpret_tensor(buf138, (2, 16, 512), (8192, 512, 1), 0); del buf138  # reuse
            # Topologically Sorted Source Nodes: [attn_output_44, attention_output_7, attn_output_49, layer_output_1, pow_19, variance_18, add_41, rsqrt_18, hidden_states_57, forwarded_states_7], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_19.run(buf123, buf133, buf142, _frozen_param75, buf144, 32, 512, stream=raw_stream0)
            buf145 = reinterpret_tensor(buf121, (32, 2048), (2048, 1), 0); del buf121  # reuse
            # Topologically Sorted Source Nodes: [attn_output_44, attention_output_7, attn_output_49, layer_output_1, pow_19, variance_18, add_41, rsqrt_18, hidden_states_57, forwarded_states_7, hidden_states_58], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf144, (32, 512), (512, 1), 0), _frozen_param185, out=buf145)
            buf146 = reinterpret_tensor(buf145, (2, 16, 2048), (32768, 2048, 1), 0); del buf145  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_58, hidden_states_59], Original ATen: [aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_relu_16.run(buf146, 65536, stream=raw_stream0)
            buf147 = reinterpret_tensor(buf144, (32, 512), (512, 1), 0); del buf144  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_58, hidden_states_59, hidden_states_61], Original ATen: [aten._unsafe_view, aten.relu, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf146, (32, 2048), (2048, 1), 0), _frozen_param186, out=buf147)
            buf149 = buf135; del buf135  # reuse
            # Topologically Sorted Source Nodes: [attn_output_44, attention_output_7, attn_output_49, layer_output_1, hidden_states_61, hidden_states_62, pow_20, variance_19, add_43, rsqrt_19, hidden_states_63, normed_hidden_states_10], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_20.run(buf123, buf133, buf142, buf147, _frozen_param78, buf149, 32, 512, stream=raw_stream0)
            buf150 = buf126; del buf126  # reuse
            # Topologically Sorted Source Nodes: [attn_output_44, attention_output_7, attn_output_49, layer_output_1, hidden_states_61, hidden_states_62, pow_20, variance_19, add_43, rsqrt_19, hidden_states_63, normed_hidden_states_10, linear_56], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf149, (32, 512), (512, 1), 0), _frozen_param235, out=buf150)
            # Topologically Sorted Source Nodes: [arange_2, context_position_1, memory_position_1, causal_mask, causal_mask_1, relative_position_2, zeros_like, min_2, relative_position_3, is_small_1, float_2, truediv_2, log_1, truediv_3, mul_30, to_16, relative_position_if_large_2, full_like_1, relative_position_if_large_3, relative_buckets_2, values_2, permute_1, values_3, position_bias_mask, attention_mask_6, attn_output_30, linear_56, view_32, query_states_10, linear_57, view_33, key_states_10, linear_58, view_34, value_states_10, attn_output_50], Original ATen: [aten.arange, aten.add, aten.unsqueeze, aten.ge, aten.view, aten.sub, aten.zeros_like, aten.minimum, aten.neg, aten.lt, aten._to_copy, aten.div, aten.log, aten.mul, aten.full_like, aten.embedding, aten.permute, aten.scalar_tensor, aten.where, aten.clone, aten.expand, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf152 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf150, (2, 8, 16, 64), (24576, 64, 1536, 1), 512), reinterpret_tensor(buf150, (2, 8, 16, 64), (24576, 64, 1536, 1), 1024), reinterpret_tensor(buf150, (2, 8, 16, 64), (24576, 64, 1536, 1), 0), reinterpret_tensor(buf151, (2, 8, 16, 16), (0, 256, 16, 1), 0), False, scale=1.0)
            del buf150
            del buf151
            buf153 = buf152[0]
            assert_tensor_metadata(buf153, (2, 8, 16, 64), (8192, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf153, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf152
            buf157 = reinterpret_tensor(buf149, (32, 512), (512, 1), 0); del buf149  # reuse
            # Topologically Sorted Source Nodes: [transpose_43, reshape_21, attn_output_54], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf153, (32, 512), (512, 1), 0), _frozen_param190, out=buf157)
            buf158 = buf123; del buf123  # reuse
            buf160 = reinterpret_tensor(buf153, (2, 16, 512), (8192, 512, 1), 0); del buf153  # reuse
            # Topologically Sorted Source Nodes: [attn_output_44, attention_output_7, attn_output_49, layer_output_1, hidden_states_61, hidden_states_62, attn_output_54, attention_output_8, pow_21, variance_20, add_45, rsqrt_20, hidden_states_64, normed_hidden_states_11], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_21.run(buf158, buf133, buf142, buf147, buf157, _frozen_param83, buf160, 32, 512, stream=raw_stream0)
            del buf133
            del buf142
            del buf147
            buf161 = buf157; del buf157  # reuse
            # Topologically Sorted Source Nodes: [pow_21, variance_20, add_45, rsqrt_20, hidden_states_64, normed_hidden_states_11, linear_60], Original ATen: [aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf160, (32, 512), (512, 1), 0), _frozen_param191, out=buf161)
            buf105 = empty_strided_cuda((64, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_41, hidden_states_42, pow_13, variance_12, add_27, rsqrt_12, hidden_states_43, hidden_states_44, linear_41], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf103, (64, 512), (512, 1), 0), _frozen_param239, out=buf105)
            # Topologically Sorted Source Nodes: [linear_60, view_36, query_states_11, linear_61, view_37, key_states_11, linear_62, view_38, value_states_11, attn_output_55], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf162 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf161, (2, 8, 16, 64), (8192, 64, 512, 1), 0), reinterpret_tensor(buf105, (2, 8, 32, 64), (49152, 64, 1536, 1), 512), reinterpret_tensor(buf105, (2, 8, 32, 64), (49152, 64, 1536, 1), 1024), None, False, scale=1.0)
            buf163 = buf162[0]
            assert_tensor_metadata(buf163, (2, 8, 16, 64), (8192, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf163, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf162
            buf167 = buf161; del buf161  # reuse
            # Topologically Sorted Source Nodes: [transpose_47, reshape_23, attn_output_59], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf163, (32, 512), (512, 1), 0), _frozen_param194, out=buf167)
            buf169 = reinterpret_tensor(buf163, (2, 16, 512), (8192, 512, 1), 0); del buf163  # reuse
            # Topologically Sorted Source Nodes: [attn_output_59, layer_output_2, pow_22, variance_21, add_47, rsqrt_21, hidden_states_65, forwarded_states_8], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_18.run(buf158, buf167, _frozen_param88, buf169, 32, 512, stream=raw_stream0)
            buf170 = reinterpret_tensor(buf146, (32, 2048), (2048, 1), 0); del buf146  # reuse
            # Topologically Sorted Source Nodes: [attn_output_59, layer_output_2, pow_22, variance_21, add_47, rsqrt_21, hidden_states_65, forwarded_states_8, hidden_states_66], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf169, (32, 512), (512, 1), 0), _frozen_param195, out=buf170)
            buf171 = reinterpret_tensor(buf170, (2, 16, 2048), (32768, 2048, 1), 0); del buf170  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_66, hidden_states_67], Original ATen: [aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_relu_16.run(buf171, 65536, stream=raw_stream0)
            buf172 = reinterpret_tensor(buf169, (32, 512), (512, 1), 0); del buf169  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_66, hidden_states_67, hidden_states_69], Original ATen: [aten._unsafe_view, aten.relu, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf171, (32, 2048), (2048, 1), 0), _frozen_param196, out=buf172)
            del buf171
            buf174 = buf160; del buf160  # reuse
            # Topologically Sorted Source Nodes: [attn_output_59, layer_output_2, hidden_states_69, hidden_states_70, pow_23, variance_22, add_49, rsqrt_22, hidden_states_71, normed_hidden_states_12], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_19.run(buf158, buf167, buf172, _frozen_param91, buf174, 32, 512, stream=raw_stream0)
            buf175 = empty_strided_cuda((32, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_output_59, layer_output_2, hidden_states_69, hidden_states_70, pow_23, variance_22, add_49, rsqrt_22, hidden_states_71, normed_hidden_states_12, linear_66], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf174, (32, 512), (512, 1), 0), _frozen_param236, out=buf175)
            # Topologically Sorted Source Nodes: [arange_2, context_position_1, memory_position_1, causal_mask, causal_mask_1, relative_position_2, zeros_like, min_2, relative_position_3, is_small_1, float_2, truediv_2, log_1, truediv_3, mul_30, to_16, relative_position_if_large_2, full_like_1, relative_position_if_large_3, relative_buckets_2, values_2, permute_1, values_3, position_bias_mask, attention_mask_6, attn_output_30, linear_66, view_39, query_states_12, linear_67, view_40, key_states_12, linear_68, view_41, value_states_12, attn_output_60], Original ATen: [aten.arange, aten.add, aten.unsqueeze, aten.ge, aten.view, aten.sub, aten.zeros_like, aten.minimum, aten.neg, aten.lt, aten._to_copy, aten.div, aten.log, aten.mul, aten.full_like, aten.embedding, aten.permute, aten.scalar_tensor, aten.where, aten.clone, aten.expand, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf177 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf175, (2, 8, 16, 64), (24576, 64, 1536, 1), 512), reinterpret_tensor(buf175, (2, 8, 16, 64), (24576, 64, 1536, 1), 1024), reinterpret_tensor(buf175, (2, 8, 16, 64), (24576, 64, 1536, 1), 0), reinterpret_tensor(buf176, (2, 8, 16, 16), (0, 256, 16, 1), 0), False, scale=1.0)
            del buf175
            del buf176
            buf178 = buf177[0]
            assert_tensor_metadata(buf178, (2, 8, 16, 64), (8192, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf178, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf177
            buf182 = reinterpret_tensor(buf174, (32, 512), (512, 1), 0); del buf174  # reuse
            # Topologically Sorted Source Nodes: [transpose_51, reshape_25, attn_output_64], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf178, (32, 512), (512, 1), 0), _frozen_param200, out=buf182)
            buf184 = reinterpret_tensor(buf178, (2, 16, 512), (8192, 512, 1), 0); del buf178  # reuse
            # Topologically Sorted Source Nodes: [attn_output_59, layer_output_2, hidden_states_69, hidden_states_70, attn_output_64, attention_output_9, pow_24, variance_23, add_51, rsqrt_23, hidden_states_72, normed_hidden_states_13], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_20.run(buf158, buf167, buf172, buf182, _frozen_param96, buf184, 32, 512, stream=raw_stream0)
            buf185 = empty_strided_cuda((32, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_output_59, layer_output_2, hidden_states_69, hidden_states_70, attn_output_64, attention_output_9, pow_24, variance_23, add_51, rsqrt_23, hidden_states_72, normed_hidden_states_13, linear_70], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf184, (32, 512), (512, 1), 0), _frozen_param201, out=buf185)
            del buf184
            buf104 = empty_strided_cuda((64, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_41, hidden_states_42, pow_13, variance_12, add_27, rsqrt_12, hidden_states_43, hidden_states_44, linear_41], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf103, (64, 512), (512, 1), 0), _frozen_param238, out=buf104)
            del buf103
            # Topologically Sorted Source Nodes: [linear_70, view_43, query_states_13, linear_71, view_44, key_states_13, linear_72, view_45, value_states_13, attn_output_65], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf186 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf185, (2, 8, 16, 64), (8192, 64, 512, 1), 0), reinterpret_tensor(buf104, (2, 8, 32, 64), (49152, 64, 1536, 1), 512), reinterpret_tensor(buf104, (2, 8, 32, 64), (49152, 64, 1536, 1), 1024), None, False, scale=1.0)
            buf187 = buf186[0]
            assert_tensor_metadata(buf187, (2, 8, 16, 64), (8192, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf187, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf186
            buf191 = buf185; del buf185  # reuse
            # Topologically Sorted Source Nodes: [transpose_55, reshape_27, attn_output_69], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf187, (32, 512), (512, 1), 0), _frozen_param204, out=buf191)
            buf192 = buf158; del buf158  # reuse
            buf194 = reinterpret_tensor(buf187, (2, 16, 512), (8192, 512, 1), 0); del buf187  # reuse
            # Topologically Sorted Source Nodes: [attn_output_59, layer_output_2, hidden_states_69, hidden_states_70, attn_output_64, attention_output_9, attn_output_69, layer_output_3, pow_25, variance_24, add_53, rsqrt_24, hidden_states_73, forwarded_states_9], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_21.run(buf192, buf167, buf172, buf182, buf191, _frozen_param101, buf194, 32, 512, stream=raw_stream0)
            del buf167
            del buf172
            del buf182
            del buf191
            buf195 = empty_strided_cuda((32, 2048), (2048, 1), torch.float32)
            # Topologically Sorted Source Nodes: [pow_25, variance_24, add_53, rsqrt_24, hidden_states_73, forwarded_states_9, hidden_states_74], Original ATen: [aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf194, (32, 512), (512, 1), 0), _frozen_param205, out=buf195)
            del buf194
            buf196 = reinterpret_tensor(buf195, (2, 16, 2048), (32768, 2048, 1), 0); del buf195  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_74, hidden_states_75], Original ATen: [aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_relu_16.run(buf196, 65536, stream=raw_stream0)
            buf197 = empty_strided_cuda((32, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_74, hidden_states_75, hidden_states_77], Original ATen: [aten._unsafe_view, aten.relu, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf196, (32, 2048), (2048, 1), 0), _frozen_param206, out=buf197)
            del buf196
            buf199 = empty_strided_cuda((2, 16, 512), (8192, 512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_77, hidden_states_78, pow_26, variance_25, add_55, rsqrt_25, hidden_states_79, normed_hidden_states_14], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_18.run(buf192, buf197, _frozen_param104, buf199, 32, 512, stream=raw_stream0)
            buf200 = empty_strided_cuda((32, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_77, hidden_states_78, pow_26, variance_25, add_55, rsqrt_25, hidden_states_79, normed_hidden_states_14, linear_76], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf199, (32, 512), (512, 1), 0), _frozen_param237, out=buf200)
            # Topologically Sorted Source Nodes: [arange_2, context_position_1, memory_position_1, causal_mask, causal_mask_1, relative_position_2, zeros_like, min_2, relative_position_3, is_small_1, float_2, truediv_2, log_1, truediv_3, mul_30, to_16, relative_position_if_large_2, full_like_1, relative_position_if_large_3, relative_buckets_2, values_2, permute_1, values_3, position_bias_mask, attention_mask_6, attn_output_30, linear_76, view_46, query_states_14, linear_77, view_47, key_states_14, linear_78, view_48, value_states_14, attn_output_70], Original ATen: [aten.arange, aten.add, aten.unsqueeze, aten.ge, aten.view, aten.sub, aten.zeros_like, aten.minimum, aten.neg, aten.lt, aten._to_copy, aten.div, aten.log, aten.mul, aten.full_like, aten.embedding, aten.permute, aten.scalar_tensor, aten.where, aten.clone, aten.expand, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf202 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf200, (2, 8, 16, 64), (24576, 64, 1536, 1), 512), reinterpret_tensor(buf200, (2, 8, 16, 64), (24576, 64, 1536, 1), 1024), reinterpret_tensor(buf200, (2, 8, 16, 64), (24576, 64, 1536, 1), 0), reinterpret_tensor(buf201, (2, 8, 16, 16), (0, 256, 16, 1), 0), False, scale=1.0)
            buf203 = buf202[0]
            assert_tensor_metadata(buf203, (2, 8, 16, 64), (8192, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf203, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf202
            buf207 = reinterpret_tensor(buf199, (32, 512), (512, 1), 0); del buf199  # reuse
            # Topologically Sorted Source Nodes: [transpose_59, reshape_29, attn_output_74], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf203, (32, 512), (512, 1), 0), _frozen_param210, out=buf207)
            buf209 = reinterpret_tensor(buf203, (2, 16, 512), (8192, 512, 1), 0); del buf203  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_77, hidden_states_78, attn_output_74, attention_output_10, pow_27, variance_26, add_57, rsqrt_26, hidden_states_80, normed_hidden_states_15], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_19.run(buf192, buf197, buf207, _frozen_param109, buf209, 32, 512, stream=raw_stream0)
            buf210 = empty_strided_cuda((32, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_77, hidden_states_78, attn_output_74, attention_output_10, pow_27, variance_26, add_57, rsqrt_26, hidden_states_80, normed_hidden_states_15, linear_80], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf209, (32, 512), (512, 1), 0), _frozen_param211, out=buf210)
            # Topologically Sorted Source Nodes: [linear_80, view_50, query_states_15, linear_81, view_51, key_states_15, linear_82, view_52, value_states_15, attn_output_75], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf211 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf210, (2, 8, 16, 64), (8192, 64, 512, 1), 0), reinterpret_tensor(buf104, (2, 8, 32, 64), (49152, 64, 1536, 1), 0), reinterpret_tensor(buf105, (2, 8, 32, 64), (49152, 64, 1536, 1), 0), None, False, scale=1.0)
            del buf104
            del buf105
            buf212 = buf211[0]
            assert_tensor_metadata(buf212, (2, 8, 16, 64), (8192, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf212, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf211
            buf226 = buf201; del buf201  # reuse
            # Topologically Sorted Source Nodes: [arange_2, context_position_1, memory_position_1, causal_mask, causal_mask_1, relative_position_2, zeros_like, min_2, relative_position_3, is_small_1, float_2, truediv_2, log_1, truediv_3, mul_30, to_16, relative_position_if_large_2, full_like_1, relative_position_if_large_3, relative_buckets_2, values_2, permute_1, values_3, position_bias_mask, attention_mask_6, attn_output_30, linear_86, view_53, query_states_16, linear_87, view_54, key_states_16, linear_88, view_55, value_states_16, attn_output_80], Original ATen: [aten.arange, aten.add, aten.unsqueeze, aten.ge, aten.view, aten.sub, aten.zeros_like, aten.minimum, aten.neg, aten.lt, aten._to_copy, aten.div, aten.log, aten.mul, aten.full_like, aten.embedding, aten.permute, aten.scalar_tensor, aten.where, aten.clone, aten.expand, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__to_copy__unsafe_view_add_arange_clone_div_embedding_expand_full_like_ge_log_lt_minimum_mul_neg_permute_scalar_tensor_split_with_sizes_sub_transpose_unsqueeze_view_where_zeros_like_10.run(_frozen_param55, buf226, 2048, stream=raw_stream0)
            buf216 = buf210; del buf210  # reuse
            # Topologically Sorted Source Nodes: [transpose_63, reshape_31, attn_output_79], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf212, (32, 512), (512, 1), 0), _frozen_param214, out=buf216)
            buf218 = reinterpret_tensor(buf212, (2, 16, 512), (8192, 512, 1), 0); del buf212  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_77, hidden_states_78, attn_output_74, attention_output_10, attn_output_79, layer_output_4, pow_28, variance_27, add_59, rsqrt_27, hidden_states_81, forwarded_states_10], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_20.run(buf192, buf197, buf207, buf216, _frozen_param114, buf218, 32, 512, stream=raw_stream0)
            buf219 = empty_strided_cuda((32, 2048), (2048, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_77, hidden_states_78, attn_output_74, attention_output_10, attn_output_79, layer_output_4, pow_28, variance_27, add_59, rsqrt_27, hidden_states_81, forwarded_states_10, hidden_states_82], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf218, (32, 512), (512, 1), 0), _frozen_param215, out=buf219)
            buf220 = reinterpret_tensor(buf219, (2, 16, 2048), (32768, 2048, 1), 0); del buf219  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_82, hidden_states_83], Original ATen: [aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_relu_16.run(buf220, 65536, stream=raw_stream0)
            buf221 = reinterpret_tensor(buf218, (32, 512), (512, 1), 0); del buf218  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_82, hidden_states_83, hidden_states_85], Original ATen: [aten._unsafe_view, aten.relu, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf220, (32, 2048), (2048, 1), 0), _frozen_param216, out=buf221)
            buf222 = buf192; del buf192  # reuse
            buf224 = buf209; del buf209  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_77, hidden_states_78, attn_output_74, attention_output_10, attn_output_79, layer_output_4, hidden_states_85, hidden_states_86, pow_29, variance_28, add_61, rsqrt_28, hidden_states_87, normed_hidden_states_16], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_21.run(buf222, buf197, buf207, buf216, buf221, _frozen_param117, buf224, 32, 512, stream=raw_stream0)
            del buf197
            del buf207
            del buf216
            buf225 = buf200; del buf200  # reuse
            # Topologically Sorted Source Nodes: [pow_29, variance_28, add_61, rsqrt_28, hidden_states_87, normed_hidden_states_16, linear_86], Original ATen: [aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf224, (32, 512), (512, 1), 0), _frozen_param240, out=buf225)
            # Topologically Sorted Source Nodes: [arange_2, context_position_1, memory_position_1, causal_mask, causal_mask_1, relative_position_2, zeros_like, min_2, relative_position_3, is_small_1, float_2, truediv_2, log_1, truediv_3, mul_30, to_16, relative_position_if_large_2, full_like_1, relative_position_if_large_3, relative_buckets_2, values_2, permute_1, values_3, position_bias_mask, attention_mask_6, attn_output_30, linear_86, view_53, query_states_16, linear_87, view_54, key_states_16, linear_88, view_55, value_states_16, attn_output_80], Original ATen: [aten.arange, aten.add, aten.unsqueeze, aten.ge, aten.view, aten.sub, aten.zeros_like, aten.minimum, aten.neg, aten.lt, aten._to_copy, aten.div, aten.log, aten.mul, aten.full_like, aten.embedding, aten.permute, aten.scalar_tensor, aten.where, aten.clone, aten.expand, aten.split_with_sizes, aten._unsafe_view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf227 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf225, (2, 8, 16, 64), (24576, 64, 1536, 1), 512), reinterpret_tensor(buf225, (2, 8, 16, 64), (24576, 64, 1536, 1), 1024), reinterpret_tensor(buf225, (2, 8, 16, 64), (24576, 64, 1536, 1), 0), reinterpret_tensor(buf226, (2, 8, 16, 16), (0, 256, 16, 1), 0), False, scale=1.0)
            del buf225
            del buf226
            buf228 = buf227[0]
            assert_tensor_metadata(buf228, (2, 8, 16, 64), (8192, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf228, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf227
            buf232 = reinterpret_tensor(buf224, (32, 512), (512, 1), 0); del buf224  # reuse
            # Topologically Sorted Source Nodes: [transpose_67, reshape_33, attn_output_84], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf228, (32, 512), (512, 1), 0), _frozen_param220, out=buf232)
            buf234 = reinterpret_tensor(buf228, (2, 16, 512), (8192, 512, 1), 0); del buf228  # reuse
            # Topologically Sorted Source Nodes: [attn_output_84, attention_output_11, pow_30, variance_29, add_63, rsqrt_29, hidden_states_88, normed_hidden_states_17], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_18.run(buf222, buf232, _frozen_param122, buf234, 32, 512, stream=raw_stream0)
            buf235 = buf221; del buf221  # reuse
            # Topologically Sorted Source Nodes: [attn_output_84, attention_output_11, pow_30, variance_29, add_63, rsqrt_29, hidden_states_88, normed_hidden_states_17, linear_90], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf234, (32, 512), (512, 1), 0), _frozen_param221, out=buf235)
            del buf234
            # Topologically Sorted Source Nodes: [linear_90, view_57, query_states_17, linear_91, view_58, key_states_17, linear_92, view_59, value_states_17, attn_output_85], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf236 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf235, (2, 8, 16, 64), (8192, 64, 512, 1), 0), reinterpret_tensor(buf106, (2, 8, 32, 64), (49152, 64, 1536, 1), 0), reinterpret_tensor(buf107, (2, 8, 32, 64), (49152, 64, 1536, 1), 0), None, False, scale=1.0)
            del buf106
            del buf107
            buf237 = buf236[0]
            assert_tensor_metadata(buf237, (2, 8, 16, 64), (8192, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf237, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf236
            buf241 = buf235; del buf235  # reuse
            # Topologically Sorted Source Nodes: [transpose_71, reshape_35, attn_output_89], Original ATen: [aten.transpose, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf237, (32, 512), (512, 1), 0), _frozen_param224, out=buf241)
            buf243 = reinterpret_tensor(buf237, (2, 16, 512), (8192, 512, 1), 0); del buf237  # reuse
            # Topologically Sorted Source Nodes: [attn_output_84, attention_output_11, attn_output_89, layer_output_5, pow_31, variance_30, add_65, rsqrt_30, hidden_states_89, forwarded_states_11], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_19.run(buf222, buf232, buf241, _frozen_param127, buf243, 32, 512, stream=raw_stream0)
            buf244 = reinterpret_tensor(buf220, (32, 2048), (2048, 1), 0); del buf220  # reuse
            # Topologically Sorted Source Nodes: [attn_output_84, attention_output_11, attn_output_89, layer_output_5, pow_31, variance_30, add_65, rsqrt_30, hidden_states_89, forwarded_states_11, hidden_states_90], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf243, (32, 512), (512, 1), 0), _frozen_param225, out=buf244)
            buf245 = reinterpret_tensor(buf244, (2, 16, 2048), (32768, 2048, 1), 0); del buf244  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_90, hidden_states_91], Original ATen: [aten._unsafe_view, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_relu_16.run(buf245, 65536, stream=raw_stream0)
            buf246 = reinterpret_tensor(buf243, (32, 512), (512, 1), 0); del buf243  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_90, hidden_states_91, hidden_states_93], Original ATen: [aten._unsafe_view, aten.relu, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf245, (32, 2048), (2048, 1), 0), _frozen_param226, out=buf246)
            del buf245
            buf248 = buf222; del buf222  # reuse
            # Topologically Sorted Source Nodes: [attn_output_84, attention_output_11, attn_output_89, layer_output_5, hidden_states_93, hidden_states_94, pow_32, variance_31, add_67, rsqrt_31, hidden_states_95, hidden_states_96], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_22.run(buf248, buf232, buf241, buf246, _frozen_param130, 32, 512, stream=raw_stream0)
            del buf232
            del buf241
            del buf246
        return (buf248, )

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

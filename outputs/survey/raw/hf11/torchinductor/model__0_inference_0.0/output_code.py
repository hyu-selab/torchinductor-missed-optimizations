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
_frozen_param0 = None  # device(type='cuda', index=0) torch.float32 (50304, 512) (512, 1) 7545effa53d0
_frozen_param1 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7545efd2fd70
_frozen_param2 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7545efd2fe30
_frozen_param4 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 7545efd2fe90
_frozen_param6 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7545effa5310
_frozen_param7 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7545efd2f9b0
_frozen_param8 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7545efd2f950
_frozen_param10 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7545efd2fa70
_frozen_param12 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7545efd2fcb0
_frozen_param13 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7545efd2f6b0
_frozen_param14 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7545efd2f770
_frozen_param16 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 7545efd2f7d0
_frozen_param18 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7545efd2f890
_frozen_param19 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7545efd60d10
_frozen_param20 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7545efd2f2f0
_frozen_param22 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7545efd2f110
_frozen_param24 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7545efd2f5f0
_frozen_param25 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7545f3b5cbf0
_frozen_param26 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7545effa4ef0
_frozen_param28 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 7545efd60e30
_frozen_param30 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7545efd2f290
_frozen_param31 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7545efd60c50
_frozen_param32 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7545efd60bf0
_frozen_param34 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7545effa4470
_frozen_param36 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7545efd60d70
_frozen_param37 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7545effa4590
_frozen_param38 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7545effa4770
_frozen_param40 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 7545efd609b0
_frozen_param42 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7545effa43b0
_frozen_param43 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7545effa4650
_frozen_param44 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7545effa46b0
_frozen_param46 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7545effa48f0
_frozen_param48 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7545effa4530
_frozen_param49 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7545effa4a10
_frozen_param50 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7545effa4bf0
_frozen_param52 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 7545effa45f0
_frozen_param54 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7545effa4830
_frozen_param55 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7545effa4ad0
_frozen_param56 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7545effa4b30
_frozen_param58 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7545effa4d70
_frozen_param60 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7545effa49b0
_frozen_param61 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7545effa4e90
_frozen_param62 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7545effa50d0
_frozen_param64 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 7545effa4a70
_frozen_param66 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7545effa4cb0
_frozen_param67 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7545effa4fb0
_frozen_param68 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7545effa5010
_frozen_param70 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 7545effa5250
_frozen_param72 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7545effa4e30
_frozen_param73 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7545effa5370
_frozen_param74 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 7545efd2f470
_frozen_param77 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1, 512) 75437a02e250
_frozen_param78 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 75437ac76850
_frozen_param79 = None  # device(type='cuda', index=0) torch.float32 (512, 2048) (1, 512) 75437a04d7d0
_frozen_param80 = None  # device(type='cuda', index=0) torch.float32 (2048, 512) (1, 2048) 75437a04d750
_frozen_param81 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1, 512) 75437ad79d50
_frozen_param82 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 75437a04d6d0
_frozen_param83 = None  # device(type='cuda', index=0) torch.float32 (512, 2048) (1, 512) 75437a04d8d0
_frozen_param84 = None  # device(type='cuda', index=0) torch.float32 (2048, 512) (1, 2048) 75437a04d950
_frozen_param85 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1, 512) 75437a04d850
_frozen_param86 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 75437a04d9d0
_frozen_param87 = None  # device(type='cuda', index=0) torch.float32 (512, 2048) (1, 512) 75437a04dad0
_frozen_param88 = None  # device(type='cuda', index=0) torch.float32 (2048, 512) (1, 2048) 75437a04db50
_frozen_param89 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1, 512) 75437a04da50
_frozen_param90 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 75437a04dbd0
_frozen_param91 = None  # device(type='cuda', index=0) torch.float32 (512, 2048) (1, 512) 75437a04dcd0
_frozen_param92 = None  # device(type='cuda', index=0) torch.float32 (2048, 512) (1, 2048) 75437a04dd50
_frozen_param93 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1, 512) 75437a04dc50
_frozen_param94 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 75437a04ddd0
_frozen_param95 = None  # device(type='cuda', index=0) torch.float32 (512, 2048) (1, 512) 75437a04ded0
_frozen_param96 = None  # device(type='cuda', index=0) torch.float32 (2048, 512) (1, 2048) 75437a04df50
_frozen_param97 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1, 512) 75437a04de50
_frozen_param98 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 75437a04dfd0
_frozen_param99 = None  # device(type='cuda', index=0) torch.float32 (512, 2048) (1, 512) 75437a04e0d0
_frozen_param100 = None  # device(type='cuda', index=0) torch.float32 (2048, 512) (1, 2048) 75437a04e150
_frozen_param101 = None  # device(type='cuda', index=0) torch.float32 (512, 50304) (1, 512) 75437a04e050


# kernel path: /workspace/work/survey/cache/uv/cuvkvyszipax6z3pfubzg2eokn6yejcsvtsc6l7tef2osbap7pya.py
# Topologically Sorted Source Nodes: [inputs_embeds, layer_norm, layer_norm_1], Original ATen: [aten.embedding, aten.native_layer_norm]
# Source node to ATen node mapping:
#   inputs_embeds => embedding
#   layer_norm => add_3, add_4, mul_3, mul_4, rsqrt, sub_2, var_mean
#   layer_norm_1 => add_8, mul_10
# Graph fragment:
#   %arg77_1 : Tensor "i64[2, 32][32, 1]cuda:0" = PlaceHolder[target=arg77_1]
#   %_frozen_param0 : Tensor "f32[50304, 512][512, 1]cuda:0" = PlaceHolder[target=_frozen_param0]
#   %getitem_1 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=getitem_1]
#   %buf1 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf1]
#   %_frozen_param1 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param1]
#   %_frozen_param2 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param2]
#   %_frozen_param7 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param7]
#   %_frozen_param8 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param8]
#   %embedding : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.embedding.default](args = (%arg0_1, %arg77_1), kwargs = {})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%embedding, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_2 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%embedding, %getitem_1), kwargs = {})
#   %add_3 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-05), kwargs = {})
#   %rsqrt : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_3,), kwargs = {})
#   %mul_3 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_2, %rsqrt), kwargs = {})
#   %mul_4 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_3, %arg1_1), kwargs = {})
#   %add_4 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_4, %arg2_1), kwargs = {})
#   %mul_10 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_3, %arg7_1), kwargs = {})
#   %add_8 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_10, %arg8_1), kwargs = {})
#   return %getitem_1,%buf1,%add_4,%add_8
triton_per_fused_embedding_native_layer_norm_0 = async_compile.triton('triton_per_fused_embedding_native_layer_norm_0', '''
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
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr2': '*fp32', 'out_ptr3': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_embedding_native_layer_norm_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 2, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 512, 'r0_': 532480}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_embedding_native_layer_norm_0(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr2, out_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp25 = tl.load(in_ptr2 + (r0_1), None, eviction_policy='evict_last')
    tmp27 = tl.load(in_ptr3 + (r0_1), None, eviction_policy='evict_last')
    tmp29 = tl.load(in_ptr4 + (r0_1), None, eviction_policy='evict_last')
    tmp31 = tl.load(in_ptr5 + (r0_1), None, eviction_policy='evict_last')
    tl.device_assert(((0 <= tmp0) & (tmp0 < 50304)) | ~(xmask), "index out of bounds: 0 <= tmp0 < 50304")
    tmp2 = tl.load(in_ptr1 + (r0_1 + 512*tmp0), xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(xmask, tmp3, 0)
    tmp6 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
    tmp8 = tl.where(xmask, tmp6, 0)
    tmp9 = tl.sum(tmp8, 1)[:, None].to(tl.float32)
    tmp10 = (tl.full([1, 1], 512, tl.int32)).to(tl.float32)
    tmp11 = (tmp9 / tmp10)
    tmp12 = tmp3 - tmp11
    tmp13 = tmp12 * tmp12
    tmp14 = tl.broadcast_to(tmp13, [XBLOCK, R0_BLOCK])
    tmp16 = tl.where(xmask, tmp14, 0)
    tmp17 = tl.sum(tmp16, 1)[:, None].to(tl.float32)
    tmp18 = tmp2 - tmp11
    tmp19 = tl.full([1, 1], 512.0, tl.float32)
    tmp20 = (tmp17 / tmp19)
    tmp21 = tl.full([1, 1], 1e-05, tl.float32)
    tmp22 = tmp20 + tmp21
    tmp23 = libdevice.rsqrt(tmp22)
    tmp24 = tmp18 * tmp23
    tmp26 = tmp24 * tmp25
    tmp28 = tmp26 + tmp27
    tmp30 = tmp24 * tmp29
    tmp32 = tmp30 + tmp31
    tl.store(out_ptr2 + (r0_1 + 512*x0), tmp28, xmask)
    tl.store(out_ptr3 + (r0_1 + 512*x0), tmp32, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/fl/cflorgrwkjxlrpow5cxzqxjwqhtfiueolayq4nnqhromyeftxygt.py
# Topologically Sorted Source Nodes: [linear, view, qkv, chunk, q_rot, position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, mul_3, x2, neg, x1, cat_1, sin_1, sin_3, mul_4, q_embed], Original ATen: [aten._unsafe_view, aten.view, aten.transpose, aten.split, aten.slice, aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.neg]
# Source node to ATen node mapping:
#   cat_1 => cat_1
#   chunk => split
#   cos_1 => cos
#   cos_3 => unsqueeze_12
#   emb => clone, expand_3, unsqueeze_11, view
#   float_1 => convert_element_type
#   freqs => mul
#   getitem_9 => unsqueeze_10
#   linear => view_2
#   mul_3 => mul_5
#   mul_4 => mul_6
#   neg => neg
#   position_ids => iota
#   position_ids_1 => unsqueeze
#   q_embed => add_5
#   q_rot => slice_4
#   qkv => permute_1
#   sin_1 => sin
#   sin_3 => unsqueeze_13
#   view => view_3
#   x1 => slice_8
#   x2 => slice_9
# Graph fragment:
#   %addmm : Tensor "f32[64, 1536][1536, 1]cuda:0" = PlaceHolder[target=addmm]
#   %mul_6 : Tensor "f32[2, 8, 32, 16][4096, 16, 128, 1]cuda:0" = PlaceHolder[target=mul_6]
#   %view_2 : Tensor "f32[2, 32, 1536][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm, [2, 32, 1536]), kwargs = {})
#   %view_3 : Tensor "f32[2, 32, 8, 192][49152, 1536, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_2, [2, 32, -1, 192]), kwargs = {})
#   %permute_1 : Tensor "f32[2, 8, 32, 192][49152, 192, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_3, [0, 2, 1, 3]), kwargs = {})
#   %split : [num_users=3] = call_function[target=torch.ops.aten.split.Tensor](args = (%permute_1, 64, -1), kwargs = {})
#   %slice_4 : Tensor "f32[2, 8, 32, 16][49152, 192, 1536, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.slice.Tensor](args = (%getitem_2, 3, 0, 16), kwargs = {})
#   %iota : Tensor "i64[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (32,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze : Tensor "i64[1, 32][32, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota, 0), kwargs = {})
#   %unsqueeze_10 : Tensor "i64[1, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, 2), kwargs = {})
#   %convert_element_type : Tensor "f32[1, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%unsqueeze_10, torch.float32), kwargs = {})
#   %mul : Tensor "f32[1, 32, 8][256, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type, %arg76_1), kwargs = {})
#   %unsqueeze_11 : Tensor "f32[1, 32, 1, 8][256, 8, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul, 2), kwargs = {})
#   %expand_3 : Tensor "f32[1, 32, 2, 8][256, 8, 0, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_11, [1, 32, 2, 8]), kwargs = {})
#   %clone : Tensor "f32[1, 32, 2, 8][512, 16, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_3,), kwargs = {memory_format: torch.contiguous_format})
#   %view : Tensor "f32[1, 32, 16][512, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%clone, [1, 32, 16]), kwargs = {})
#   %cos : Tensor "f32[1, 32, 16][512, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cos.default](args = (%view,), kwargs = {})
#   %unsqueeze_12 : Tensor "f32[1, 1, 32, 16][512, 512, 16, 1]cuda:0"[num_users=12] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cos, 1), kwargs = {})
#   %mul_5 : Tensor "f32[2, 8, 32, 16][4096, 16, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_4, %unsqueeze_12), kwargs = {})
#   %slice_9 : Tensor "f32[2, 8, 32, 8][49152, 192, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_4, 3, 8, 9223372036854775807), kwargs = {})
#   %neg : Tensor "f32[2, 8, 32, 8][2048, 8, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%slice_9,), kwargs = {})
#   %slice_8 : Tensor "f32[2, 8, 32, 8][49152, 192, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_4, 3, 0, 8), kwargs = {})
#   %cat_1 : Tensor "f32[2, 8, 32, 16][4096, 512, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%neg, %slice_8], -1), kwargs = {})
#   %sin : Tensor "f32[1, 32, 16][512, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%view,), kwargs = {})
#   %unsqueeze_13 : Tensor "f32[1, 1, 32, 16][512, 512, 16, 1]cuda:0"[num_users=12] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sin, 1), kwargs = {})
#   %mul_6 : Tensor "f32[2, 8, 32, 16][4096, 512, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cat_1, %unsqueeze_13), kwargs = {})
#   %add_5 : Tensor "f32[2, 8, 32, 16][4096, 16, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_5, %mul_6), kwargs = {})
#   return %mul_6,%add_5
triton_poi_fused__to_copy__unsafe_view_add_cat_mul_neg_slice_split_transpose_unsqueeze_view_1 = async_compile.triton('triton_poi_fused__to_copy__unsafe_view_add_cat_mul_neg_slice_split_transpose_unsqueeze_view_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__to_copy__unsafe_view_add_cat_mul_neg_slice_split_transpose_unsqueeze_view_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 163840}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy__unsafe_view_add_cat_mul_neg_slice_split_transpose_unsqueeze_view_1(in_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 8192
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 16)
    x4 = xindex // 16
    x5 = xindex
    x2 = ((xindex // 128) % 32)
    x1 = ((xindex // 16) % 8)
    x3 = xindex // 4096
    tmp52 = tl.load(in_ptr0 + (x0 + 192*x4), None)
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 8, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (8 + 192*x4 + (x0)), tmp6, eviction_policy='evict_last', other=0.0)
    tmp8 = -tmp7
    tmp9 = tl.full(tmp8.shape, 0.0, tmp8.dtype)
    tmp10 = tl.where(tmp6, tmp8, tmp9)
    tmp11 = tmp0 >= tmp5
    tmp12 = tl.full([1], 16, tl.int64)
    tmp13 = tmp0 < tmp12
    tmp14 = tl.load(in_ptr0 + (192*x4 + ((-8) + x0)), tmp11, eviction_policy='evict_last', other=0.0)
    tmp15 = tl.where(tmp6, tmp10, tmp14)
    tmp16 = ((x5 % 8)).to(tl.int64)
    tmp17 = (tmp16).to(tl.int64)
    tmp18 = tl.full([1], 4, tl.int64)
    tmp19 = tmp17 < tmp18
    tmp20 = tl.full([1], 2, tl.int64)
    tmp21 = tmp17 < tmp20
    tmp22 = tl.full([1], 1, tl.int64)
    tmp23 = tmp17 < tmp22
    tmp24 = tl.full([1], 1.0, tl.float32)
    tmp25 = tl.full([1], 0.3162277638912201, tl.float32)
    tmp26 = tl.where(tmp23, tmp24, tmp25)
    tmp27 = tl.full([1], 3, tl.int64)
    tmp28 = tmp17 < tmp27
    tmp29 = tl.full([1], 0.10000000149011612, tl.float32)
    tmp30 = tl.full([1], 0.03162277862429619, tl.float32)
    tmp31 = tl.where(tmp28, tmp29, tmp30)
    tmp32 = tl.where(tmp21, tmp26, tmp31)
    tmp33 = tl.full([1], 6, tl.int64)
    tmp34 = tmp17 < tmp33
    tmp35 = tl.full([1], 5, tl.int64)
    tmp36 = tmp17 < tmp35
    tmp37 = tl.full([1], 0.009999999776482582, tl.float32)
    tmp38 = tl.full([1], 0.003162277862429619, tl.float32)
    tmp39 = tl.where(tmp36, tmp37, tmp38)
    tmp40 = tl.full([1], 7, tl.int64)
    tmp41 = tmp17 < tmp40
    tmp42 = tl.full([1], 0.0010000000474974513, tl.float32)
    tmp43 = tl.full([1], 0.0003162277862429619, tl.float32)
    tmp44 = tl.where(tmp41, tmp42, tmp43)
    tmp45 = tl.where(tmp34, tmp39, tmp44)
    tmp46 = tl.where(tmp19, tmp32, tmp45)
    tmp47 = (x2).to(tl.float32)
    tmp48 = (tmp47).to(tl.float32)
    tmp49 = tmp48 * tmp46
    tmp50 = tl_math.sin(tmp49)
    tmp51 = tmp15 * tmp50
    tmp53 = tl_math.cos(tmp49)
    tmp54 = tmp52 * tmp53
    tmp55 = tmp54 + tmp51
    tl.store(out_ptr1 + (x0 + 64*x2 + 2048*x1 + 16384*x3), tmp55, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/33/c33uk5noebhofialt76cnmqwqqyd2dw7imhunjqrmbzu22onzhu7.py
# Topologically Sorted Source Nodes: [linear, view, qkv, chunk, q_pass, q_embed_1], Original ATen: [aten._unsafe_view, aten.view, aten.transpose, aten.split, aten.slice, aten.cat]
# Source node to ATen node mapping:
#   chunk => split
#   linear => view_2
#   q_embed_1 => cat_3
#   q_pass => slice_5
#   qkv => permute_1
#   view => view_3
# Graph fragment:
#   %addmm : Tensor "f32[64, 1536][1536, 1]cuda:0" = PlaceHolder[target=addmm]
#   %view_2 : Tensor "f32[2, 32, 1536][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm, [2, 32, 1536]), kwargs = {})
#   %view_3 : Tensor "f32[2, 32, 8, 192][49152, 1536, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_2, [2, 32, -1, 192]), kwargs = {})
#   %permute_1 : Tensor "f32[2, 8, 32, 192][49152, 192, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_3, [0, 2, 1, 3]), kwargs = {})
#   %split : [num_users=3] = call_function[target=torch.ops.aten.split.Tensor](args = (%permute_1, 64, -1), kwargs = {})
#   %slice_5 : Tensor "f32[2, 8, 32, 48][49152, 192, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%getitem_2, 3, 16, 9223372036854775807), kwargs = {})
#   %cat_3 : Tensor "f32[2, 8, 32, 64][16384, 2048, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%add_5, %slice_5], -1), kwargs = {})
#   return %buf11
triton_poi_fused__unsafe_view_cat_slice_split_transpose_view_2 = async_compile.triton('triton_poi_fused__unsafe_view_cat_slice_split_transpose_view_2', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_cat_slice_split_transpose_view_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 294912}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_cat_slice_split_transpose_view_2(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 24576
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 48)
    x1 = ((xindex // 48) % 32)
    x2 = ((xindex // 1536) % 8)
    x3 = xindex // 12288
    x4 = xindex // 48
    tmp0 = tl.load(in_ptr0 + (16 + x0 + 192*x2 + 1536*x1 + 49152*x3), None)
    tl.store(out_ptr0 + (x0 + 64*x4), tmp0, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/5s/c5sfjpkzddwcgwosxzminmtgw57vkxj5ipxel6kgpk3punx5ery4.py
# Topologically Sorted Source Nodes: [linear, view, qkv, chunk, position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, k_rot, mul_5, x2_1, neg_1, x1_1, cat_2, mul_6, k_embed], Original ATen: [aten._unsafe_view, aten.view, aten.transpose, aten.split, aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.slice, aten.neg]
# Source node to ATen node mapping:
#   cat_2 => cat_2
#   chunk => split
#   cos_1 => cos
#   cos_3 => unsqueeze_12
#   emb => clone, expand_3, unsqueeze_11, view
#   float_1 => convert_element_type
#   freqs => mul
#   getitem_9 => unsqueeze_10
#   k_embed => add_6
#   k_rot => slice_6
#   linear => view_2
#   mul_5 => mul_7
#   mul_6 => mul_8
#   neg_1 => neg_1
#   position_ids => iota
#   position_ids_1 => unsqueeze
#   qkv => permute_1
#   sin_1 => sin
#   sin_3 => unsqueeze_13
#   view => view_3
#   x1_1 => slice_10
#   x2_1 => slice_11
# Graph fragment:
#   %addmm : Tensor "f32[64, 1536][1536, 1]cuda:0" = PlaceHolder[target=addmm]
#   %mul_8 : Tensor "f32[2, 8, 32, 16][4096, 16, 128, 1]cuda:0" = PlaceHolder[target=mul_8]
#   %view_2 : Tensor "f32[2, 32, 1536][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm, [2, 32, 1536]), kwargs = {})
#   %view_3 : Tensor "f32[2, 32, 8, 192][49152, 1536, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_2, [2, 32, -1, 192]), kwargs = {})
#   %permute_1 : Tensor "f32[2, 8, 32, 192][49152, 192, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_3, [0, 2, 1, 3]), kwargs = {})
#   %split : [num_users=3] = call_function[target=torch.ops.aten.split.Tensor](args = (%permute_1, 64, -1), kwargs = {})
#   %iota : Tensor "i64[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (32,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze : Tensor "i64[1, 32][32, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota, 0), kwargs = {})
#   %unsqueeze_10 : Tensor "i64[1, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, 2), kwargs = {})
#   %convert_element_type : Tensor "f32[1, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%unsqueeze_10, torch.float32), kwargs = {})
#   %mul : Tensor "f32[1, 32, 8][256, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type, %arg76_1), kwargs = {})
#   %unsqueeze_11 : Tensor "f32[1, 32, 1, 8][256, 8, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul, 2), kwargs = {})
#   %expand_3 : Tensor "f32[1, 32, 2, 8][256, 8, 0, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_11, [1, 32, 2, 8]), kwargs = {})
#   %clone : Tensor "f32[1, 32, 2, 8][512, 16, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_3,), kwargs = {memory_format: torch.contiguous_format})
#   %view : Tensor "f32[1, 32, 16][512, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%clone, [1, 32, 16]), kwargs = {})
#   %cos : Tensor "f32[1, 32, 16][512, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cos.default](args = (%view,), kwargs = {})
#   %unsqueeze_12 : Tensor "f32[1, 1, 32, 16][512, 512, 16, 1]cuda:0"[num_users=12] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cos, 1), kwargs = {})
#   %sin : Tensor "f32[1, 32, 16][512, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%view,), kwargs = {})
#   %unsqueeze_13 : Tensor "f32[1, 1, 32, 16][512, 512, 16, 1]cuda:0"[num_users=12] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sin, 1), kwargs = {})
#   %slice_6 : Tensor "f32[2, 8, 32, 16][49152, 192, 1536, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.slice.Tensor](args = (%getitem_3, 3, 0, 16), kwargs = {})
#   %mul_7 : Tensor "f32[2, 8, 32, 16][4096, 16, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_6, %unsqueeze_12), kwargs = {})
#   %slice_11 : Tensor "f32[2, 8, 32, 8][49152, 192, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_6, 3, 8, 9223372036854775807), kwargs = {})
#   %neg_1 : Tensor "f32[2, 8, 32, 8][2048, 8, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%slice_11,), kwargs = {})
#   %slice_10 : Tensor "f32[2, 8, 32, 8][49152, 192, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_6, 3, 0, 8), kwargs = {})
#   %cat_2 : Tensor "f32[2, 8, 32, 16][4096, 512, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%neg_1, %slice_10], -1), kwargs = {})
#   %mul_8 : Tensor "f32[2, 8, 32, 16][4096, 512, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cat_2, %unsqueeze_13), kwargs = {})
#   %add_6 : Tensor "f32[2, 8, 32, 16][4096, 16, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_7, %mul_8), kwargs = {})
#   return %mul_8,%add_6
triton_poi_fused__to_copy__unsafe_view_add_cat_mul_neg_slice_split_transpose_unsqueeze_view_3 = async_compile.triton('triton_poi_fused__to_copy__unsafe_view_add_cat_mul_neg_slice_split_transpose_unsqueeze_view_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__to_copy__unsafe_view_add_cat_mul_neg_slice_split_transpose_unsqueeze_view_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 163840}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy__unsafe_view_add_cat_mul_neg_slice_split_transpose_unsqueeze_view_3(in_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 8192
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 16)
    x4 = xindex // 16
    x5 = xindex
    x2 = ((xindex // 128) % 32)
    x1 = ((xindex // 16) % 8)
    x3 = xindex // 4096
    tmp52 = tl.load(in_ptr0 + (64 + x0 + 192*x4), None)
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 8, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (72 + 192*x4 + (x0)), tmp6, eviction_policy='evict_last', other=0.0)
    tmp8 = -tmp7
    tmp9 = tl.full(tmp8.shape, 0.0, tmp8.dtype)
    tmp10 = tl.where(tmp6, tmp8, tmp9)
    tmp11 = tmp0 >= tmp5
    tmp12 = tl.full([1], 16, tl.int64)
    tmp13 = tmp0 < tmp12
    tmp14 = tl.load(in_ptr0 + (64 + 192*x4 + ((-8) + x0)), tmp11, eviction_policy='evict_last', other=0.0)
    tmp15 = tl.where(tmp6, tmp10, tmp14)
    tmp16 = ((x5 % 8)).to(tl.int64)
    tmp17 = (tmp16).to(tl.int64)
    tmp18 = tl.full([1], 4, tl.int64)
    tmp19 = tmp17 < tmp18
    tmp20 = tl.full([1], 2, tl.int64)
    tmp21 = tmp17 < tmp20
    tmp22 = tl.full([1], 1, tl.int64)
    tmp23 = tmp17 < tmp22
    tmp24 = tl.full([1], 1.0, tl.float32)
    tmp25 = tl.full([1], 0.3162277638912201, tl.float32)
    tmp26 = tl.where(tmp23, tmp24, tmp25)
    tmp27 = tl.full([1], 3, tl.int64)
    tmp28 = tmp17 < tmp27
    tmp29 = tl.full([1], 0.10000000149011612, tl.float32)
    tmp30 = tl.full([1], 0.03162277862429619, tl.float32)
    tmp31 = tl.where(tmp28, tmp29, tmp30)
    tmp32 = tl.where(tmp21, tmp26, tmp31)
    tmp33 = tl.full([1], 6, tl.int64)
    tmp34 = tmp17 < tmp33
    tmp35 = tl.full([1], 5, tl.int64)
    tmp36 = tmp17 < tmp35
    tmp37 = tl.full([1], 0.009999999776482582, tl.float32)
    tmp38 = tl.full([1], 0.003162277862429619, tl.float32)
    tmp39 = tl.where(tmp36, tmp37, tmp38)
    tmp40 = tl.full([1], 7, tl.int64)
    tmp41 = tmp17 < tmp40
    tmp42 = tl.full([1], 0.0010000000474974513, tl.float32)
    tmp43 = tl.full([1], 0.0003162277862429619, tl.float32)
    tmp44 = tl.where(tmp41, tmp42, tmp43)
    tmp45 = tl.where(tmp34, tmp39, tmp44)
    tmp46 = tl.where(tmp19, tmp32, tmp45)
    tmp47 = (x2).to(tl.float32)
    tmp48 = (tmp47).to(tl.float32)
    tmp49 = tmp48 * tmp46
    tmp50 = tl_math.sin(tmp49)
    tmp51 = tmp15 * tmp50
    tmp53 = tl_math.cos(tmp49)
    tmp54 = tmp52 * tmp53
    tmp55 = tmp54 + tmp51
    tl.store(out_ptr1 + (x0 + 64*x2 + 2048*x1 + 16384*x3), tmp55, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/7e/c7ejz6zqmftx7kt3sn7koa52bokase2nxtsgk43djsdciovnkhgn.py
# Topologically Sorted Source Nodes: [linear, view, qkv, chunk, k_pass, k_embed_1], Original ATen: [aten._unsafe_view, aten.view, aten.transpose, aten.split, aten.slice, aten.cat]
# Source node to ATen node mapping:
#   chunk => split
#   k_embed_1 => cat_4
#   k_pass => slice_7
#   linear => view_2
#   qkv => permute_1
#   view => view_3
# Graph fragment:
#   %addmm : Tensor "f32[64, 1536][1536, 1]cuda:0" = PlaceHolder[target=addmm]
#   %view_2 : Tensor "f32[2, 32, 1536][49152, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm, [2, 32, 1536]), kwargs = {})
#   %view_3 : Tensor "f32[2, 32, 8, 192][49152, 1536, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_2, [2, 32, -1, 192]), kwargs = {})
#   %permute_1 : Tensor "f32[2, 8, 32, 192][49152, 192, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_3, [0, 2, 1, 3]), kwargs = {})
#   %split : [num_users=3] = call_function[target=torch.ops.aten.split.Tensor](args = (%permute_1, 64, -1), kwargs = {})
#   %slice_7 : Tensor "f32[2, 8, 32, 48][49152, 192, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%getitem_3, 3, 16, 9223372036854775807), kwargs = {})
#   %cat_4 : Tensor "f32[2, 8, 32, 64][16384, 2048, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%add_6, %slice_7], -1), kwargs = {})
#   return %buf15
triton_poi_fused__unsafe_view_cat_slice_split_transpose_view_4 = async_compile.triton('triton_poi_fused__unsafe_view_cat_slice_split_transpose_view_4', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_cat_slice_split_transpose_view_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 294912}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_cat_slice_split_transpose_view_4(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 24576
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 48)
    x1 = ((xindex // 48) % 32)
    x2 = ((xindex // 1536) % 8)
    x3 = xindex // 12288
    x4 = xindex // 48
    tmp0 = tl.load(in_ptr0 + (80 + x0 + 192*x2 + 1536*x1 + 49152*x3), None)
    tl.store(out_ptr0 + (x0 + 64*x4), tmp0, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/4c/c4crvkbwxhl7nxljvx3sixzd4hwtyimatj2v355kv2fu6x2h52ji.py
# Topologically Sorted Source Nodes: [position_ids, position_ids_1, position_ids_2, getitem, first_dummy_value], Original ATen: [aten.add, aten.unsqueeze, aten.expand, aten.slice, aten.sub]
# Source node to ATen node mapping:
#   first_dummy_value => sub
#   getitem => slice_1
#   position_ids => iota
#   position_ids_1 => unsqueeze
#   position_ids_2 => expand
# Graph fragment:
#   %iota : Tensor "i64[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (32,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze : Tensor "i64[1, 32][32, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota, 0), kwargs = {})
#   %expand : Tensor "i64[2, 32][0, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze, [2, -1]), kwargs = {})
#   %slice_1 : Tensor "i64[2, 1][0, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%expand, 1, 0, 1), kwargs = {})
#   %sub : Tensor "i64[2, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_1, 1), kwargs = {})
#   return %sub
triton_poi_fused_add_expand_slice_sub_unsqueeze_5 = async_compile.triton('triton_poi_fused_add_expand_slice_sub_unsqueeze_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2}, 
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*i64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_expand_slice_sub_unsqueeze_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_expand_slice_sub_unsqueeze_5(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.full([1], -1, tl.int64)
    tl.store(out_ptr0 + (33*x0), tmp0, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/hb/chb3g2udacocoakqz4h7fqfjtv6zot4zv2azmc53sohvehrjx7g6.py
# Topologically Sorted Source Nodes: [position_ids, position_ids_1, position_ids_2, getitem, first_dummy_value, position_diff], Original ATen: [aten.add, aten.unsqueeze, aten.expand, aten.slice, aten.sub, aten.cat]
# Source node to ATen node mapping:
#   first_dummy_value => sub
#   getitem => slice_1
#   position_diff => cat
#   position_ids => iota
#   position_ids_1 => unsqueeze
#   position_ids_2 => expand
# Graph fragment:
#   %iota : Tensor "i64[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (32,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze : Tensor "i64[1, 32][32, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota, 0), kwargs = {})
#   %expand : Tensor "i64[2, 32][0, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze, [2, -1]), kwargs = {})
#   %slice_1 : Tensor "i64[2, 1][0, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%expand, 1, 0, 1), kwargs = {})
#   %sub : Tensor "i64[2, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_1, 1), kwargs = {})
#   %cat : Tensor "i64[2, 33][33, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%sub, %expand], -1), kwargs = {})
#   return %buf18
triton_poi_fused_add_cat_expand_slice_sub_unsqueeze_6 = async_compile.triton('triton_poi_fused_add_cat_expand_slice_sub_unsqueeze_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*i64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cat_expand_slice_sub_unsqueeze_6', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1024}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_expand_slice_sub_unsqueeze_6(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 64
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 32)
    x1 = xindex // 32
    tmp0 = (x0).to(tl.int64)
    tmp1 = (tmp0).to(tl.int64)
    tl.store(out_ptr0 + (x0 + 33*x1), tmp1, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/cn/ccnqjsb6y2mr3py2jaoaowxqrnyakpzuqhjdy5e5mvvt54olhgf4.py
# Topologically Sorted Source Nodes: [position_diff, ne, packed_sequence_mask], Original ATen: [aten.slice, aten.sub, aten.ne, aten.cumsum]
# Source node to ATen node mapping:
#   ne => ne
#   packed_sequence_mask => cumsum
#   position_diff => slice_2, slice_3, sub_1
# Graph fragment:
#   %cat : Tensor "i64[2, 33][33, 1]cuda:0" = PlaceHolder[target=cat]
#   %slice_3 : Tensor "i64[2, 32][33, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat, -1, 1, 33), kwargs = {})
#   %slice_2 : Tensor "i64[2, 32][33, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat, -1, 0, 32), kwargs = {})
#   %sub_1 : Tensor "i64[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_3, %slice_2), kwargs = {})
#   %ne : Tensor "b8[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%sub_1, 1), kwargs = {})
#   %cumsum : Tensor "i64[2, 32][32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cumsum.default](args = (%ne, -1), kwargs = {})
#   return %cumsum
triton_per_fused_cumsum_ne_slice_sub_7 = async_compile.triton('triton_per_fused_cumsum_ne_slice_sub_7', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton.jit
def _triton_helper_fn_add0(arg0_0, arg1_0):
    tmp0 = arg0_0 + arg1_0
    return tmp0

@triton_heuristics.persistent_reduction(
    size_hints={'x': 2, 'r0_': 32},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'out_ptr0': '*i64', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_cumsum_ne_slice_sub_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 2048}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_cumsum_ne_slice_sub_7(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 2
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
    tmp0 = tl.load(in_ptr0 + (1 + r0_1 + 33*x0), xmask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_1 + 33*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tmp0 - tmp1
    tmp3 = tl.full([1, 1], 1, tl.int64)
    tmp4 = tmp2 != tmp3
    tmp5 = tmp4.to(tl.int64)
    tmp6 = tmp5.to(tl.int64)
    tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
    tmp8, = tl.associative_scan((tmp7,), 1, _triton_helper_fn_add0)
    tl.store(out_ptr0 + (r0_1 + 32*x0), tmp8, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/qw/cqwxi3txxe4yyyjklh5cfc3aj7tncgvij23a3c6aufnp7plrrndp.py
# Topologically Sorted Source Nodes: [position_ids, position_ids_1, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output], Original ATen: [aten.add, aten.unsqueeze, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where]
# Source node to ATen node mapping:
#   attention_mask => expand_2
#   attn_output => full_default_1, full_default_2, where
#   batch_arange => iota_1
#   batch_indices => unsqueeze_1, unsqueeze_2, unsqueeze_3
#   eq => eq
#   getitem_5 => index
#   getitem_6 => index_1
#   getitem_7 => index_2
#   getitem_8 => index_3
#   kv_indices => unsqueeze_9
#   le => le
#   position_ids => iota
#   position_ids_1 => unsqueeze
#   position_ids_2 => expand
#   q_indices => unsqueeze_5, unsqueeze_6
#   result => full_default
#   result_1 => bitwise_and
#   result_2 => bitwise_and_1
# Graph fragment:
#   %cumsum : Tensor "i64[2, 32][32, 1]cuda:0" = PlaceHolder[target=cumsum]
#   %iota : Tensor "i64[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (32,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze : Tensor "i64[1, 32][32, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota, 0), kwargs = {})
#   %full_default : Tensor "b8[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], True), kwargs = {dtype: torch.bool, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %expand : Tensor "i64[2, 32][0, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze, [2, -1]), kwargs = {})
#   %iota_1 : Tensor "i64[2][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (2,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze_1 : Tensor "i64[2, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_1, 1), kwargs = {})
#   %unsqueeze_2 : Tensor "i64[2, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_1, 2), kwargs = {})
#   %unsqueeze_3 : Tensor "i64[2, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_2, 3), kwargs = {})
#   %unsqueeze_5 : Tensor "i64[1, 1, 32][32, 32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, 1), kwargs = {})
#   %unsqueeze_9 : Tensor "i64[1, 1, 1, 32][32, 32, 32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_5, 2), kwargs = {})
#   %index_1 : Tensor "i64[2, 1, 1, 32][32, 32, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%expand, [%unsqueeze_3, %unsqueeze_9]), kwargs = {})
#   %unsqueeze_6 : Tensor "i64[1, 1, 32, 1][32, 32, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_5, 3), kwargs = {})
#   %index : Tensor "i64[2, 1, 32, 1][32, 32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%expand, [%unsqueeze_3, %unsqueeze_6]), kwargs = {})
#   %le : Tensor "b8[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%index_1, %index), kwargs = {})
#   %bitwise_and : Tensor "b8[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%full_default, %le), kwargs = {})
#   %index_2 : Tensor "i64[2, 1, 32, 1][32, 32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%cumsum, [%unsqueeze_3, %unsqueeze_6]), kwargs = {})
#   %index_3 : Tensor "i64[2, 1, 1, 32][32, 32, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%cumsum, [%unsqueeze_3, %unsqueeze_9]), kwargs = {})
#   %eq : Tensor "b8[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%index_2, %index_3), kwargs = {})
#   %bitwise_and_1 : Tensor "b8[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and, %eq), kwargs = {})
#   %expand_2 : Tensor "b8[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%bitwise_and_1, [2, -1, 32, 32]), kwargs = {})
#   %full_default_2 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %full_default_1 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -inf), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where : Tensor "f32[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%expand_2, %full_default_2, %full_default_1), kwargs = {})
#   return %where
triton_poi_fused_add_arange_bitwise_and_eq_expand_index_le_new_ones_scalar_tensor_unsqueeze_where_8 = async_compile.triton('triton_poi_fused_add_arange_bitwise_and_eq_expand_index_le_new_ones_scalar_tensor_unsqueeze_where_8', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2048}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_arange_bitwise_and_eq_expand_index_le_new_ones_scalar_tensor_unsqueeze_where_8', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 17408}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_arange_bitwise_and_eq_expand_index_le_new_ones_scalar_tensor_unsqueeze_where_8(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2048
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 32)
    x1 = ((xindex // 32) % 32)
    x3 = xindex // 32
    x2 = xindex // 1024
    x4 = xindex
    tmp7 = tl.load(in_ptr0 + (x3), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr0 + (x0 + 32*x2), xmask, eviction_policy='evict_last')
    tmp0 = (x0).to(tl.int64)
    tmp1 = (tmp0).to(tl.int64)
    tmp2 = (x1).to(tl.int64)
    tmp3 = (tmp2).to(tl.int64)
    tmp4 = tmp1 <= tmp3
    tmp5 = tl.full([1], True, tl.int1)
    tmp6 = tmp5 & tmp4
    tmp9 = tmp7 == tmp8
    tmp10 = tmp6 & tmp9
    tmp11 = tl.full([1], 0.0, tl.float32)
    tmp12 = tl.full([1], float("-inf"), tl.float32)
    tmp13 = tl.where(tmp10, tmp11, tmp12)
    tl.store(out_ptr0 + (x4), tmp13, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/fh/cfhebagelqfpm7rn3oj76gkjvmetylybzfyww3ezj6dqj7u5n4qm.py
# Topologically Sorted Source Nodes: [hidden_states_1, hidden_states_2], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
# Source node to ATen node mapping:
#   hidden_states_1 => add_tensor_17, view_9
#   hidden_states_2 => add_9, erf, mul_11, mul_12, mul_13
# Graph fragment:
#   %_frozen_param10 : Tensor "f32[2048][1]cuda:0" = PlaceHolder[target=_frozen_param10]
#   %mm_default_17 : Tensor "f32[64, 2048][2048, 1]cuda:0" = PlaceHolder[target=mm_default_17]
#   %add_tensor_17 : Tensor "f32[64, 2048][2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg10_1, %mm_default_17), kwargs = {})
#   %view_9 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_17, [2, 32, 2048]), kwargs = {})
#   %mul_11 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_9, 0.5), kwargs = {})
#   %mul_12 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_9, 0.7071067811865476), kwargs = {})
#   %erf : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_12,), kwargs = {})
#   %add_9 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf, 1), kwargs = {})
#   %mul_13 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_11, %add_9), kwargs = {})
#   return %mul_13
triton_poi_fused__unsafe_view_addmm_gelu_9 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_gelu_9', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_gelu_9', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1581056}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_gelu_9(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 131072
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 2048)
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


# kernel path: /workspace/work/survey/cache/bj/cbjdfcrwvsivdz3bmbyb26iojrgd646bynb7suvxgzu5pjtoe53w.py
# Topologically Sorted Source Nodes: [inputs_embeds, hidden_states_3, attn_output_4, add_5, hidden_states_4, layer_norm_2, layer_norm_3], Original ATen: [aten.embedding, aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   add_5 => add_10
#   attn_output_4 => add_tensor_15, view_7
#   hidden_states_3 => add_tensor_16, view_11
#   hidden_states_4 => add_11
#   inputs_embeds => embedding
#   layer_norm_2 => add_12, add_13, mul_14, mul_15, rsqrt_2, sub_4, var_mean_2
#   layer_norm_3 => add_17, mul_21
# Graph fragment:
#   %_frozen_param12 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param12]
#   %mm_default_16 : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=mm_default_16]
#   %_frozen_param6 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param6]
#   %mm_default_15 : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=mm_default_15]
#   %arg77_1 : Tensor "i64[2, 32][32, 1]cuda:0" = PlaceHolder[target=arg77_1]
#   %_frozen_param0 : Tensor "f32[50304, 512][512, 1]cuda:0" = PlaceHolder[target=_frozen_param0]
#   %add_11 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0" = PlaceHolder[target=add_11]
#   %getitem_12 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=getitem_12]
#   %buf34 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf34]
#   %_frozen_param13 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param13]
#   %_frozen_param14 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param14]
#   %_frozen_param19 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param19]
#   %_frozen_param20 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param20]
#   %embedding : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.embedding.default](args = (%arg0_1, %arg77_1), kwargs = {})
#   %add_tensor_16 : Tensor "f32[64, 512][512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg12_1, %mm_default_16), kwargs = {})
#   %view_11 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_16, [2, 32, 512]), kwargs = {})
#   %add_tensor_15 : Tensor "f32[64, 512][512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg6_1, %mm_default_15), kwargs = {})
#   %view_7 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_15, [2, 32, 512]), kwargs = {})
#   %add_10 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_11, %view_7), kwargs = {})
#   %add_11 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_10, %embedding), kwargs = {})
#   %var_mean_2 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_11, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_4 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_11, %getitem_12), kwargs = {})
#   %add_12 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_11, 1e-05), kwargs = {})
#   %rsqrt_2 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_12,), kwargs = {})
#   %mul_14 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_4, %rsqrt_2), kwargs = {})
#   %mul_15 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_14, %arg13_1), kwargs = {})
#   %add_13 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_15, %arg14_1), kwargs = {})
#   %mul_21 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_14, %arg19_1), kwargs = {})
#   %add_17 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_21, %arg20_1), kwargs = {})
#   return %add_11,%getitem_12,%buf34,%add_13,%add_17
triton_per_fused__unsafe_view_add_addmm_embedding_native_layer_norm_10 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_embedding_native_layer_norm_10', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*i64', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'out_ptr2': '*fp32', 'out_ptr3': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_embedding_native_layer_norm_10', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 9, 'num_store': 3, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 512, 'r0_': 1060864}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_embedding_native_layer_norm_10(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, out_ptr2, out_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp0 = tl.load(in_ptr0 + (r0_1), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_out_ptr0 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tl.load(in_ptr1 + (r0_1), None, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr2 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp7 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp33 = tl.load(in_ptr5 + (r0_1), None, eviction_policy='evict_last')
    tmp35 = tl.load(in_ptr6 + (r0_1), None, eviction_policy='evict_last')
    tmp37 = tl.load(in_ptr7 + (r0_1), None, eviction_policy='evict_last')
    tmp39 = tl.load(in_ptr8 + (r0_1), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp5 = tmp3 + tmp4
    tmp6 = tmp2 + tmp5
    tl.device_assert(((0 <= tmp7) & (tmp7 < 50304)) | ~(xmask), "index out of bounds: 0 <= tmp7 < 50304")
    tmp9 = tl.load(in_ptr4 + (r0_1 + 512*tmp7), xmask, eviction_policy='evict_first', other=0.0)
    tmp10 = tmp6 + tmp9
    tmp11 = tl.broadcast_to(tmp10, [XBLOCK, R0_BLOCK])
    tmp13 = tl.where(xmask, tmp11, 0)
    tmp14 = tl.broadcast_to(tmp11, [XBLOCK, R0_BLOCK])
    tmp16 = tl.where(xmask, tmp14, 0)
    tmp17 = tl.sum(tmp16, 1)[:, None].to(tl.float32)
    tmp18 = (tl.full([1, 1], 512, tl.int32)).to(tl.float32)
    tmp19 = (tmp17 / tmp18)
    tmp20 = tmp11 - tmp19
    tmp21 = tmp20 * tmp20
    tmp22 = tl.broadcast_to(tmp21, [XBLOCK, R0_BLOCK])
    tmp24 = tl.where(xmask, tmp22, 0)
    tmp25 = tl.sum(tmp24, 1)[:, None].to(tl.float32)
    tmp26 = tmp10 - tmp19
    tmp27 = tl.full([1, 1], 512.0, tl.float32)
    tmp28 = (tmp25 / tmp27)
    tmp29 = tl.full([1, 1], 1e-05, tl.float32)
    tmp30 = tmp28 + tmp29
    tmp31 = libdevice.rsqrt(tmp30)
    tmp32 = tmp26 * tmp31
    tmp34 = tmp32 * tmp33
    tmp36 = tmp34 + tmp35
    tmp38 = tmp32 * tmp37
    tmp40 = tmp38 + tmp39
    tl.store(in_out_ptr0 + (r0_1 + 512*x0), tmp10, xmask)
    tl.store(out_ptr2 + (r0_1 + 512*x0), tmp36, xmask)
    tl.store(out_ptr3 + (r0_1 + 512*x0), tmp40, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/7x/c7xe2rk6or6ez2ltxzqmvjnomj2lolo7hjufd6htkerp3uoqfezm.py
# Topologically Sorted Source Nodes: [hidden_states_7, attn_output_10, add_9, hidden_states_8, layer_norm_4, layer_norm_5], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   add_9 => add_19
#   attn_output_10 => add_tensor_12, view_18
#   hidden_states_7 => add_tensor_13, view_22
#   hidden_states_8 => add_20
#   layer_norm_4 => add_21, add_22, mul_25, mul_26, rsqrt_4, sub_6, var_mean_4
#   layer_norm_5 => add_26, mul_32
# Graph fragment:
#   %_frozen_param24 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param24]
#   %mm_default_13 : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=mm_default_13]
#   %_frozen_param18 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param18]
#   %mm_default_12 : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=mm_default_12]
#   %add_11 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0" = PlaceHolder[target=add_11]
#   %add_20 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0" = PlaceHolder[target=add_20]
#   %getitem_23 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=getitem_23]
#   %buf58 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf58]
#   %_frozen_param25 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param25]
#   %_frozen_param26 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param26]
#   %_frozen_param31 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param31]
#   %_frozen_param32 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param32]
#   %add_tensor_13 : Tensor "f32[64, 512][512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg24_1, %mm_default_13), kwargs = {})
#   %view_22 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_13, [2, 32, 512]), kwargs = {})
#   %add_tensor_12 : Tensor "f32[64, 512][512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg18_1, %mm_default_12), kwargs = {})
#   %view_18 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_12, [2, 32, 512]), kwargs = {})
#   %add_19 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_22, %view_18), kwargs = {})
#   %add_20 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_19, %add_11), kwargs = {})
#   %var_mean_4 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_20, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_6 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_20, %getitem_23), kwargs = {})
#   %add_21 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_22, 1e-05), kwargs = {})
#   %rsqrt_4 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_21,), kwargs = {})
#   %mul_25 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_6, %rsqrt_4), kwargs = {})
#   %mul_26 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_25, %arg25_1), kwargs = {})
#   %add_22 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_26, %arg26_1), kwargs = {})
#   %mul_32 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_25, %arg31_1), kwargs = {})
#   %add_26 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_32, %arg32_1), kwargs = {})
#   return %add_20,%getitem_23,%buf58,%add_22,%add_26
triton_per_fused__unsafe_view_add_addmm_native_layer_norm_11 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_native_layer_norm_11', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'out_ptr2': '*fp32', 'out_ptr3': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_native_layer_norm_11', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 9, 'num_store': 3, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 1191936}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_native_layer_norm_11(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, out_ptr2, out_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp0 = tl.load(in_ptr0 + (r0_1), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_out_ptr0 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tl.load(in_ptr1 + (r0_1), None, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr2 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp7 = tl.load(in_ptr3 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp31 = tl.load(in_ptr4 + (r0_1), None, eviction_policy='evict_last')
    tmp33 = tl.load(in_ptr5 + (r0_1), None, eviction_policy='evict_last')
    tmp35 = tl.load(in_ptr6 + (r0_1), None, eviction_policy='evict_last')
    tmp37 = tl.load(in_ptr7 + (r0_1), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp5 = tmp3 + tmp4
    tmp6 = tmp2 + tmp5
    tmp8 = tmp6 + tmp7
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
    tmp11 = tl.where(xmask, tmp9, 0)
    tmp12 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
    tmp14 = tl.where(xmask, tmp12, 0)
    tmp15 = tl.sum(tmp14, 1)[:, None].to(tl.float32)
    tmp16 = (tl.full([1, 1], 512, tl.int32)).to(tl.float32)
    tmp17 = (tmp15 / tmp16)
    tmp18 = tmp9 - tmp17
    tmp19 = tmp18 * tmp18
    tmp20 = tl.broadcast_to(tmp19, [XBLOCK, R0_BLOCK])
    tmp22 = tl.where(xmask, tmp20, 0)
    tmp23 = tl.sum(tmp22, 1)[:, None].to(tl.float32)
    tmp24 = tmp8 - tmp17
    tmp25 = tl.full([1, 1], 512.0, tl.float32)
    tmp26 = (tmp23 / tmp25)
    tmp27 = tl.full([1, 1], 1e-05, tl.float32)
    tmp28 = tmp26 + tmp27
    tmp29 = libdevice.rsqrt(tmp28)
    tmp30 = tmp24 * tmp29
    tmp32 = tmp30 * tmp31
    tmp34 = tmp32 + tmp33
    tmp36 = tmp30 * tmp35
    tmp38 = tmp36 + tmp37
    tl.store(in_out_ptr0 + (r0_1 + 512*x0), tmp8, xmask)
    tl.store(out_ptr2 + (r0_1 + 512*x0), tmp34, xmask)
    tl.store(out_ptr3 + (r0_1 + 512*x0), tmp38, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/br/cbrmmsvw33zacv2hdxpnquofl6wnivryvceh57trlggiqrsmt2gx.py
# Topologically Sorted Source Nodes: [hidden_states_23, attn_output_34, add_25, hidden_states_24, hidden_states_25], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   add_25 => add_55
#   attn_output_34 => add_tensor, view_62
#   hidden_states_23 => add_tensor_1, view_66
#   hidden_states_24 => add_56
#   hidden_states_25 => add_57, add_58, mul_69, mul_70, rsqrt_12, sub_14, var_mean_12
# Graph fragment:
#   %_frozen_param72 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param72]
#   %mm_default_1 : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=mm_default_1]
#   %_frozen_param66 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param66]
#   %mm_default : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=mm_default]
#   %add_47 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0" = PlaceHolder[target=add_47]
#   %add_56 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0" = PlaceHolder[target=add_56]
#   %getitem_67 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=getitem_67]
#   %buf154 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf154]
#   %_frozen_param73 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param73]
#   %_frozen_param74 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param74]
#   %add_tensor_1 : Tensor "f32[64, 512][512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg72_1, %mm_default_1), kwargs = {})
#   %view_66 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_1, [2, 32, 512]), kwargs = {})
#   %add_tensor : Tensor "f32[64, 512][512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg66_1, %mm_default), kwargs = {})
#   %view_62 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor, [2, 32, 512]), kwargs = {})
#   %add_55 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_66, %view_62), kwargs = {})
#   %add_56 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_55, %add_47), kwargs = {})
#   %var_mean_12 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_56, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_14 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_56, %getitem_67), kwargs = {})
#   %add_57 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_66, 1e-05), kwargs = {})
#   %rsqrt_12 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_57,), kwargs = {})
#   %mul_69 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_14, %rsqrt_12), kwargs = {})
#   %mul_70 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_69, %arg73_1), kwargs = {})
#   %add_58 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_70, %arg74_1), kwargs = {})
#   return %add_56,%getitem_67,%buf154,%add_58
triton_per_fused__unsafe_view_add_addmm_native_layer_norm_12 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_native_layer_norm_12', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_native_layer_norm_12', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 7, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 663552}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_native_layer_norm_12(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp0 = tl.load(in_ptr0 + (r0_1), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_out_ptr0 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tl.load(in_ptr1 + (r0_1), None, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr2 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp7 = tl.load(in_ptr3 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp31 = tl.load(in_ptr4 + (r0_1), None, eviction_policy='evict_last')
    tmp33 = tl.load(in_ptr5 + (r0_1), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp5 = tmp3 + tmp4
    tmp6 = tmp2 + tmp5
    tmp8 = tmp6 + tmp7
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
    tmp11 = tl.where(xmask, tmp9, 0)
    tmp12 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
    tmp14 = tl.where(xmask, tmp12, 0)
    tmp15 = tl.sum(tmp14, 1)[:, None].to(tl.float32)
    tmp16 = (tl.full([1, 1], 512, tl.int32)).to(tl.float32)
    tmp17 = (tmp15 / tmp16)
    tmp18 = tmp9 - tmp17
    tmp19 = tmp18 * tmp18
    tmp20 = tl.broadcast_to(tmp19, [XBLOCK, R0_BLOCK])
    tmp22 = tl.where(xmask, tmp20, 0)
    tmp23 = tl.sum(tmp22, 1)[:, None].to(tl.float32)
    tmp24 = tmp8 - tmp17
    tmp25 = tl.full([1, 1], 512.0, tl.float32)
    tmp26 = (tmp23 / tmp25)
    tmp27 = tl.full([1, 1], 1e-05, tl.float32)
    tmp28 = tmp26 + tmp27
    tmp29 = libdevice.rsqrt(tmp28)
    tmp30 = tmp24 * tmp29
    tmp32 = tmp30 * tmp31
    tmp34 = tmp32 + tmp33
    tl.store(in_out_ptr0 + (r0_1 + 512*x0), tmp34, xmask)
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
        arg77_1, = args
        args.clear()
        assert_size_stride(arg77_1, (2, 32), (32, 1), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg77_1 = copy_if_misaligned(arg77_1)
            buf3 = empty_strided_cuda((2, 32, 512), (16384, 512, 1), torch.float32)
            buf27 = empty_strided_cuda((2, 32, 512), (16384, 512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [inputs_embeds, layer_norm, layer_norm_1], Original ATen: [aten.embedding, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_embedding_native_layer_norm_0.run(arg77_1, _frozen_param0, _frozen_param1, _frozen_param2, _frozen_param7, _frozen_param8, buf3, buf27, 64, 512, stream=raw_stream0)
            buf4 = empty_strided_cuda((64, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [inputs_embeds, layer_norm, linear], Original ATen: [aten.embedding, aten.native_layer_norm, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param4, reinterpret_tensor(buf3, (64, 512), (512, 1), 0), _frozen_param77, alpha=1, beta=1, out=buf4)
            buf12 = reinterpret_tensor(buf3, (2, 8, 32, 64), (16384, 2048, 64, 1), 0); del buf3  # reuse
            buf10 = reinterpret_tensor(buf12, (2, 8, 32, 16), (16384, 2048, 64, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [linear, view, qkv, chunk, q_rot, position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, mul_3, x2, neg, x1, cat_1, sin_1, sin_3, mul_4, q_embed], Original ATen: [aten._unsafe_view, aten.view, aten.transpose, aten.split, aten.slice, aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy__unsafe_view_add_cat_mul_neg_slice_split_transpose_unsqueeze_view_1.run(buf4, buf10, 8192, stream=raw_stream0)
            buf11 = reinterpret_tensor(buf12, (2, 8, 32, 48), (16384, 2048, 64, 1), 16)  # alias
            # Topologically Sorted Source Nodes: [linear, view, qkv, chunk, q_pass, q_embed_1], Original ATen: [aten._unsafe_view, aten.view, aten.transpose, aten.split, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_slice_split_transpose_view_2.run(buf4, buf11, 24576, stream=raw_stream0)
            buf16 = empty_strided_cuda((2, 8, 32, 64), (16384, 2048, 64, 1), torch.float32)
            buf14 = reinterpret_tensor(buf16, (2, 8, 32, 16), (16384, 2048, 64, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [linear, view, qkv, chunk, position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, k_rot, mul_5, x2_1, neg_1, x1_1, cat_2, mul_6, k_embed], Original ATen: [aten._unsafe_view, aten.view, aten.transpose, aten.split, aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten.slice, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy__unsafe_view_add_cat_mul_neg_slice_split_transpose_unsqueeze_view_3.run(buf4, buf14, 8192, stream=raw_stream0)
            del buf10
            del buf11
            buf15 = reinterpret_tensor(buf16, (2, 8, 32, 48), (16384, 2048, 64, 1), 16)  # alias
            # Topologically Sorted Source Nodes: [linear, view, qkv, chunk, k_pass, k_embed_1], Original ATen: [aten._unsafe_view, aten.view, aten.transpose, aten.split, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_slice_split_transpose_view_4.run(buf4, buf15, 24576, stream=raw_stream0)
            buf19 = empty_strided_cuda((2, 33), (33, 1), torch.int64)
            buf17 = reinterpret_tensor(buf19, (2, 1), (33, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, position_ids_2, getitem, first_dummy_value], Original ATen: [aten.add, aten.unsqueeze, aten.expand, aten.slice, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_expand_slice_sub_unsqueeze_5.run(buf17, 2, stream=raw_stream0)
            del buf14
            del buf15
            buf18 = reinterpret_tensor(buf19, (2, 32), (33, 1), 1)  # alias
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, position_ids_2, getitem, first_dummy_value, position_diff], Original ATen: [aten.add, aten.unsqueeze, aten.expand, aten.slice, aten.sub, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_expand_slice_sub_unsqueeze_6.run(buf18, 64, stream=raw_stream0)
            buf20 = empty_strided_cuda((2, 32), (32, 1), torch.int64)
            # Topologically Sorted Source Nodes: [position_diff, ne, packed_sequence_mask], Original ATen: [aten.slice, aten.sub, aten.ne, aten.cumsum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_cumsum_ne_slice_sub_7.run(buf19, buf20, 2, 32, stream=raw_stream0)
            del buf17
            del buf18
            del buf19
            buf21 = empty_strided_cuda((2, 1, 32, 32), (1024, 1, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output], Original ATen: [aten.add, aten.unsqueeze, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_arange_bitwise_and_eq_expand_index_le_new_ones_scalar_tensor_unsqueeze_where_8.run(buf20, buf21, 2048, stream=raw_stream0)
            del buf20
            # Topologically Sorted Source Nodes: [linear, view, qkv, chunk, position_ids, position_ids_1, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output], Original ATen: [aten._unsafe_view, aten.view, aten.transpose, aten.split, aten.add, aten.unsqueeze, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
            buf22 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf12, buf16, reinterpret_tensor(buf4, (2, 8, 32, 64), (49152, 192, 1536, 1), 128), reinterpret_tensor(buf21, (2, 8, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            buf23 = buf22[0]
            assert_tensor_metadata(buf23, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf23, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf22
            buf28 = empty_strided_cuda((64, 2048), (2048, 1), torch.float32)
            # Topologically Sorted Source Nodes: [inputs_embeds, layer_norm, layer_norm_1, hidden_states_1], Original ATen: [aten.embedding, aten.native_layer_norm, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf27, (64, 512), (512, 1), 0), _frozen_param79, out=buf28)
            buf29 = reinterpret_tensor(buf28, (2, 32, 2048), (65536, 2048, 1), 0); del buf28  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_1, hidden_states_2], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_9.run(buf29, _frozen_param10, 131072, stream=raw_stream0)
            buf30 = reinterpret_tensor(buf27, (64, 512), (512, 1), 0); del buf27  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_1, hidden_states_2, hidden_states_3], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf29, (64, 2048), (2048, 1), 0), _frozen_param80, out=buf30)
            buf31 = reinterpret_tensor(buf16, (64, 512), (512, 1), 0); del buf16  # reuse
            # Topologically Sorted Source Nodes: [transpose_1, reshape_1, attn_output_4], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf23, (64, 512), (512, 1), 0), _frozen_param78, out=buf31)
            buf32 = reinterpret_tensor(buf30, (2, 32, 512), (16384, 512, 1), 0); del buf30  # reuse
            buf36 = reinterpret_tensor(buf23, (2, 32, 512), (16384, 512, 1), 0); del buf23  # reuse
            buf51 = reinterpret_tensor(buf12, (2, 32, 512), (16384, 512, 1), 0); del buf12  # reuse
            # Topologically Sorted Source Nodes: [inputs_embeds, hidden_states_3, attn_output_4, add_5, hidden_states_4, layer_norm_2, layer_norm_3], Original ATen: [aten.embedding, aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_embedding_native_layer_norm_10.run(buf32, _frozen_param12, _frozen_param6, buf31, arg77_1, _frozen_param0, _frozen_param13, _frozen_param14, _frozen_param19, _frozen_param20, buf36, buf51, 64, 512, stream=raw_stream0)
            del arg77_1
            buf37 = buf4; del buf4  # reuse
            # Topologically Sorted Source Nodes: [layer_norm_2, linear_4], Original ATen: [aten.native_layer_norm, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param16, reinterpret_tensor(buf36, (64, 512), (512, 1), 0), _frozen_param81, alpha=1, beta=1, out=buf37)
            buf41 = reinterpret_tensor(buf36, (2, 8, 32, 64), (16384, 2048, 64, 1), 0); del buf36  # reuse
            buf39 = reinterpret_tensor(buf41, (2, 8, 32, 16), (16384, 2048, 64, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, linear_4, view_1, qkv_1, chunk_1, q_rot_1, mul_7, x2_2, neg_2, x1_2, cat_5, mul_8, q_embed_2], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten._unsafe_view, aten.view, aten.transpose, aten.split, aten.slice, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy__unsafe_view_add_cat_mul_neg_slice_split_transpose_unsqueeze_view_1.run(buf37, buf39, 8192, stream=raw_stream0)
            buf40 = reinterpret_tensor(buf41, (2, 8, 32, 48), (16384, 2048, 64, 1), 16)  # alias
            # Topologically Sorted Source Nodes: [linear_4, view_1, qkv_1, chunk_1, q_pass_1, q_embed_3], Original ATen: [aten._unsafe_view, aten.view, aten.transpose, aten.split, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_slice_split_transpose_view_2.run(buf37, buf40, 24576, stream=raw_stream0)
            buf45 = reinterpret_tensor(buf31, (2, 8, 32, 64), (16384, 2048, 64, 1), 0); del buf31  # reuse
            buf43 = reinterpret_tensor(buf45, (2, 8, 32, 16), (16384, 2048, 64, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, linear_4, view_1, qkv_1, chunk_1, k_rot_1, mul_9, x2_3, neg_3, x1_3, cat_6, mul_10, k_embed_2], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten._unsafe_view, aten.view, aten.transpose, aten.split, aten.slice, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy__unsafe_view_add_cat_mul_neg_slice_split_transpose_unsqueeze_view_3.run(buf37, buf43, 8192, stream=raw_stream0)
            del buf39
            del buf40
            buf44 = reinterpret_tensor(buf45, (2, 8, 32, 48), (16384, 2048, 64, 1), 16)  # alias
            # Topologically Sorted Source Nodes: [linear_4, view_1, qkv_1, chunk_1, k_pass_1, k_embed_3], Original ATen: [aten._unsafe_view, aten.view, aten.transpose, aten.split, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_slice_split_transpose_view_4.run(buf37, buf44, 24576, stream=raw_stream0)
            del buf43
            del buf44
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_4, view_1, qkv_1, chunk_1, attn_output_6], Original ATen: [aten.add, aten.unsqueeze, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten._unsafe_view, aten.view, aten.transpose, aten.split, aten._scaled_dot_product_efficient_attention]
            buf46 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf41, buf45, reinterpret_tensor(buf37, (2, 8, 32, 64), (49152, 192, 1536, 1), 128), reinterpret_tensor(buf21, (2, 8, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            buf47 = buf46[0]
            assert_tensor_metadata(buf47, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf47, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf46
            buf52 = reinterpret_tensor(buf29, (64, 2048), (2048, 1), 0); del buf29  # reuse
            # Topologically Sorted Source Nodes: [layer_norm_2, layer_norm_3, hidden_states_5], Original ATen: [aten.native_layer_norm, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf51, (64, 512), (512, 1), 0), _frozen_param83, out=buf52)
            buf53 = reinterpret_tensor(buf52, (2, 32, 2048), (65536, 2048, 1), 0); del buf52  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_5, hidden_states_6], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_9.run(buf53, _frozen_param22, 131072, stream=raw_stream0)
            buf54 = reinterpret_tensor(buf51, (64, 512), (512, 1), 0); del buf51  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_5, hidden_states_6, hidden_states_7], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf53, (64, 2048), (2048, 1), 0), _frozen_param84, out=buf54)
            buf55 = reinterpret_tensor(buf45, (64, 512), (512, 1), 0); del buf45  # reuse
            # Topologically Sorted Source Nodes: [transpose_3, reshape_3, attn_output_10], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf47, (64, 512), (512, 1), 0), _frozen_param82, out=buf55)
            buf56 = reinterpret_tensor(buf54, (2, 32, 512), (16384, 512, 1), 0); del buf54  # reuse
            buf60 = reinterpret_tensor(buf47, (2, 32, 512), (16384, 512, 1), 0); del buf47  # reuse
            buf75 = reinterpret_tensor(buf41, (2, 32, 512), (16384, 512, 1), 0); del buf41  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_7, attn_output_10, add_9, hidden_states_8, layer_norm_4, layer_norm_5], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_11.run(buf56, _frozen_param24, _frozen_param18, buf55, buf32, _frozen_param25, _frozen_param26, _frozen_param31, _frozen_param32, buf60, buf75, 64, 512, stream=raw_stream0)
            del buf32
            buf61 = buf37; del buf37  # reuse
            # Topologically Sorted Source Nodes: [layer_norm_4, linear_8], Original ATen: [aten.native_layer_norm, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param28, reinterpret_tensor(buf60, (64, 512), (512, 1), 0), _frozen_param85, alpha=1, beta=1, out=buf61)
            buf65 = reinterpret_tensor(buf60, (2, 8, 32, 64), (16384, 2048, 64, 1), 0); del buf60  # reuse
            buf63 = reinterpret_tensor(buf65, (2, 8, 32, 16), (16384, 2048, 64, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, linear_8, view_2, qkv_2, chunk_2, q_rot_2, mul_11, x2_4, neg_4, x1_4, cat_9, mul_12, q_embed_4], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten._unsafe_view, aten.view, aten.transpose, aten.split, aten.slice, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy__unsafe_view_add_cat_mul_neg_slice_split_transpose_unsqueeze_view_1.run(buf61, buf63, 8192, stream=raw_stream0)
            buf64 = reinterpret_tensor(buf65, (2, 8, 32, 48), (16384, 2048, 64, 1), 16)  # alias
            # Topologically Sorted Source Nodes: [linear_8, view_2, qkv_2, chunk_2, q_pass_2, q_embed_5], Original ATen: [aten._unsafe_view, aten.view, aten.transpose, aten.split, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_slice_split_transpose_view_2.run(buf61, buf64, 24576, stream=raw_stream0)
            buf69 = reinterpret_tensor(buf55, (2, 8, 32, 64), (16384, 2048, 64, 1), 0); del buf55  # reuse
            buf67 = reinterpret_tensor(buf69, (2, 8, 32, 16), (16384, 2048, 64, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, linear_8, view_2, qkv_2, chunk_2, k_rot_2, mul_13, x2_5, neg_5, x1_5, cat_10, mul_14, k_embed_4], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten._unsafe_view, aten.view, aten.transpose, aten.split, aten.slice, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy__unsafe_view_add_cat_mul_neg_slice_split_transpose_unsqueeze_view_3.run(buf61, buf67, 8192, stream=raw_stream0)
            del buf63
            del buf64
            buf68 = reinterpret_tensor(buf69, (2, 8, 32, 48), (16384, 2048, 64, 1), 16)  # alias
            # Topologically Sorted Source Nodes: [linear_8, view_2, qkv_2, chunk_2, k_pass_2, k_embed_5], Original ATen: [aten._unsafe_view, aten.view, aten.transpose, aten.split, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_slice_split_transpose_view_4.run(buf61, buf68, 24576, stream=raw_stream0)
            del buf67
            del buf68
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_8, view_2, qkv_2, chunk_2, attn_output_12], Original ATen: [aten.add, aten.unsqueeze, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten._unsafe_view, aten.view, aten.transpose, aten.split, aten._scaled_dot_product_efficient_attention]
            buf70 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf65, buf69, reinterpret_tensor(buf61, (2, 8, 32, 64), (49152, 192, 1536, 1), 128), reinterpret_tensor(buf21, (2, 8, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            buf71 = buf70[0]
            assert_tensor_metadata(buf71, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf71, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf70
            buf76 = reinterpret_tensor(buf53, (64, 2048), (2048, 1), 0); del buf53  # reuse
            # Topologically Sorted Source Nodes: [layer_norm_4, layer_norm_5, hidden_states_9], Original ATen: [aten.native_layer_norm, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf75, (64, 512), (512, 1), 0), _frozen_param87, out=buf76)
            buf77 = reinterpret_tensor(buf76, (2, 32, 2048), (65536, 2048, 1), 0); del buf76  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_9, hidden_states_10], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_9.run(buf77, _frozen_param34, 131072, stream=raw_stream0)
            buf78 = reinterpret_tensor(buf75, (64, 512), (512, 1), 0); del buf75  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_9, hidden_states_10, hidden_states_11], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf77, (64, 2048), (2048, 1), 0), _frozen_param88, out=buf78)
            buf79 = reinterpret_tensor(buf69, (64, 512), (512, 1), 0); del buf69  # reuse
            # Topologically Sorted Source Nodes: [transpose_5, reshape_5, attn_output_16], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf71, (64, 512), (512, 1), 0), _frozen_param86, out=buf79)
            buf80 = reinterpret_tensor(buf78, (2, 32, 512), (16384, 512, 1), 0); del buf78  # reuse
            buf84 = reinterpret_tensor(buf71, (2, 32, 512), (16384, 512, 1), 0); del buf71  # reuse
            buf99 = reinterpret_tensor(buf65, (2, 32, 512), (16384, 512, 1), 0); del buf65  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_11, attn_output_16, add_13, hidden_states_12, layer_norm_6, layer_norm_7], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_11.run(buf80, _frozen_param36, _frozen_param30, buf79, buf56, _frozen_param37, _frozen_param38, _frozen_param43, _frozen_param44, buf84, buf99, 64, 512, stream=raw_stream0)
            del buf56
            buf85 = buf61; del buf61  # reuse
            # Topologically Sorted Source Nodes: [layer_norm_6, linear_12], Original ATen: [aten.native_layer_norm, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param40, reinterpret_tensor(buf84, (64, 512), (512, 1), 0), _frozen_param89, alpha=1, beta=1, out=buf85)
            buf89 = reinterpret_tensor(buf84, (2, 8, 32, 64), (16384, 2048, 64, 1), 0); del buf84  # reuse
            buf87 = reinterpret_tensor(buf89, (2, 8, 32, 16), (16384, 2048, 64, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, linear_12, view_3, qkv_3, chunk_3, q_rot_3, mul_15, x2_6, neg_6, x1_6, cat_13, mul_16, q_embed_6], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten._unsafe_view, aten.view, aten.transpose, aten.split, aten.slice, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy__unsafe_view_add_cat_mul_neg_slice_split_transpose_unsqueeze_view_1.run(buf85, buf87, 8192, stream=raw_stream0)
            buf88 = reinterpret_tensor(buf89, (2, 8, 32, 48), (16384, 2048, 64, 1), 16)  # alias
            # Topologically Sorted Source Nodes: [linear_12, view_3, qkv_3, chunk_3, q_pass_3, q_embed_7], Original ATen: [aten._unsafe_view, aten.view, aten.transpose, aten.split, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_slice_split_transpose_view_2.run(buf85, buf88, 24576, stream=raw_stream0)
            buf93 = reinterpret_tensor(buf79, (2, 8, 32, 64), (16384, 2048, 64, 1), 0); del buf79  # reuse
            buf91 = reinterpret_tensor(buf93, (2, 8, 32, 16), (16384, 2048, 64, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, linear_12, view_3, qkv_3, chunk_3, k_rot_3, mul_17, x2_7, neg_7, x1_7, cat_14, mul_18, k_embed_6], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten._unsafe_view, aten.view, aten.transpose, aten.split, aten.slice, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy__unsafe_view_add_cat_mul_neg_slice_split_transpose_unsqueeze_view_3.run(buf85, buf91, 8192, stream=raw_stream0)
            del buf87
            del buf88
            buf92 = reinterpret_tensor(buf93, (2, 8, 32, 48), (16384, 2048, 64, 1), 16)  # alias
            # Topologically Sorted Source Nodes: [linear_12, view_3, qkv_3, chunk_3, k_pass_3, k_embed_7], Original ATen: [aten._unsafe_view, aten.view, aten.transpose, aten.split, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_slice_split_transpose_view_4.run(buf85, buf92, 24576, stream=raw_stream0)
            del buf91
            del buf92
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_12, view_3, qkv_3, chunk_3, attn_output_18], Original ATen: [aten.add, aten.unsqueeze, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten._unsafe_view, aten.view, aten.transpose, aten.split, aten._scaled_dot_product_efficient_attention]
            buf94 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf89, buf93, reinterpret_tensor(buf85, (2, 8, 32, 64), (49152, 192, 1536, 1), 128), reinterpret_tensor(buf21, (2, 8, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            buf95 = buf94[0]
            assert_tensor_metadata(buf95, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf95, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf94
            buf100 = reinterpret_tensor(buf77, (64, 2048), (2048, 1), 0); del buf77  # reuse
            # Topologically Sorted Source Nodes: [layer_norm_6, layer_norm_7, hidden_states_13], Original ATen: [aten.native_layer_norm, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf99, (64, 512), (512, 1), 0), _frozen_param91, out=buf100)
            buf101 = reinterpret_tensor(buf100, (2, 32, 2048), (65536, 2048, 1), 0); del buf100  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_13, hidden_states_14], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_9.run(buf101, _frozen_param46, 131072, stream=raw_stream0)
            buf102 = reinterpret_tensor(buf99, (64, 512), (512, 1), 0); del buf99  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_13, hidden_states_14, hidden_states_15], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf101, (64, 2048), (2048, 1), 0), _frozen_param92, out=buf102)
            buf103 = reinterpret_tensor(buf93, (64, 512), (512, 1), 0); del buf93  # reuse
            # Topologically Sorted Source Nodes: [transpose_7, reshape_7, attn_output_22], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf95, (64, 512), (512, 1), 0), _frozen_param90, out=buf103)
            buf104 = reinterpret_tensor(buf102, (2, 32, 512), (16384, 512, 1), 0); del buf102  # reuse
            buf108 = reinterpret_tensor(buf95, (2, 32, 512), (16384, 512, 1), 0); del buf95  # reuse
            buf123 = reinterpret_tensor(buf89, (2, 32, 512), (16384, 512, 1), 0); del buf89  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_15, attn_output_22, add_17, hidden_states_16, layer_norm_8, layer_norm_9], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_11.run(buf104, _frozen_param48, _frozen_param42, buf103, buf80, _frozen_param49, _frozen_param50, _frozen_param55, _frozen_param56, buf108, buf123, 64, 512, stream=raw_stream0)
            del buf103
            buf109 = buf85; del buf85  # reuse
            # Topologically Sorted Source Nodes: [layer_norm_8, linear_16], Original ATen: [aten.native_layer_norm, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param52, reinterpret_tensor(buf108, (64, 512), (512, 1), 0), _frozen_param93, alpha=1, beta=1, out=buf109)
            buf113 = reinterpret_tensor(buf108, (2, 8, 32, 64), (16384, 2048, 64, 1), 0); del buf108  # reuse
            buf111 = reinterpret_tensor(buf113, (2, 8, 32, 16), (16384, 2048, 64, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, linear_16, view_4, qkv_4, chunk_4, q_rot_4, mul_19, x2_8, neg_8, x1_8, cat_17, mul_20, q_embed_8], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten._unsafe_view, aten.view, aten.transpose, aten.split, aten.slice, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy__unsafe_view_add_cat_mul_neg_slice_split_transpose_unsqueeze_view_1.run(buf109, buf111, 8192, stream=raw_stream0)
            buf112 = reinterpret_tensor(buf113, (2, 8, 32, 48), (16384, 2048, 64, 1), 16)  # alias
            # Topologically Sorted Source Nodes: [linear_16, view_4, qkv_4, chunk_4, q_pass_4, q_embed_9], Original ATen: [aten._unsafe_view, aten.view, aten.transpose, aten.split, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_slice_split_transpose_view_2.run(buf109, buf112, 24576, stream=raw_stream0)
            buf117 = reinterpret_tensor(buf80, (2, 8, 32, 64), (16384, 2048, 64, 1), 0); del buf80  # reuse
            buf115 = reinterpret_tensor(buf117, (2, 8, 32, 16), (16384, 2048, 64, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, linear_16, view_4, qkv_4, chunk_4, k_rot_4, mul_21, x2_9, neg_9, x1_9, cat_18, mul_22, k_embed_8], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten._unsafe_view, aten.view, aten.transpose, aten.split, aten.slice, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy__unsafe_view_add_cat_mul_neg_slice_split_transpose_unsqueeze_view_3.run(buf109, buf115, 8192, stream=raw_stream0)
            del buf111
            del buf112
            buf116 = reinterpret_tensor(buf117, (2, 8, 32, 48), (16384, 2048, 64, 1), 16)  # alias
            # Topologically Sorted Source Nodes: [linear_16, view_4, qkv_4, chunk_4, k_pass_4, k_embed_9], Original ATen: [aten._unsafe_view, aten.view, aten.transpose, aten.split, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_slice_split_transpose_view_4.run(buf109, buf116, 24576, stream=raw_stream0)
            del buf115
            del buf116
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_16, view_4, qkv_4, chunk_4, attn_output_24], Original ATen: [aten.add, aten.unsqueeze, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten._unsafe_view, aten.view, aten.transpose, aten.split, aten._scaled_dot_product_efficient_attention]
            buf118 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf113, buf117, reinterpret_tensor(buf109, (2, 8, 32, 64), (49152, 192, 1536, 1), 128), reinterpret_tensor(buf21, (2, 8, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            buf119 = buf118[0]
            assert_tensor_metadata(buf119, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf119, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf118
            buf124 = reinterpret_tensor(buf101, (64, 2048), (2048, 1), 0); del buf101  # reuse
            # Topologically Sorted Source Nodes: [layer_norm_8, layer_norm_9, hidden_states_17], Original ATen: [aten.native_layer_norm, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf123, (64, 512), (512, 1), 0), _frozen_param95, out=buf124)
            buf125 = reinterpret_tensor(buf124, (2, 32, 2048), (65536, 2048, 1), 0); del buf124  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_17, hidden_states_18], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_9.run(buf125, _frozen_param58, 131072, stream=raw_stream0)
            buf126 = reinterpret_tensor(buf123, (64, 512), (512, 1), 0); del buf123  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_17, hidden_states_18, hidden_states_19], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf125, (64, 2048), (2048, 1), 0), _frozen_param96, out=buf126)
            buf127 = reinterpret_tensor(buf117, (64, 512), (512, 1), 0); del buf117  # reuse
            # Topologically Sorted Source Nodes: [transpose_9, reshape_9, attn_output_28], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf119, (64, 512), (512, 1), 0), _frozen_param94, out=buf127)
            buf128 = reinterpret_tensor(buf126, (2, 32, 512), (16384, 512, 1), 0); del buf126  # reuse
            buf132 = reinterpret_tensor(buf119, (2, 32, 512), (16384, 512, 1), 0); del buf119  # reuse
            buf147 = reinterpret_tensor(buf113, (2, 32, 512), (16384, 512, 1), 0); del buf113  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_19, attn_output_28, add_21, hidden_states_20, layer_norm_10, layer_norm_11], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_11.run(buf128, _frozen_param60, _frozen_param54, buf127, buf104, _frozen_param61, _frozen_param62, _frozen_param67, _frozen_param68, buf132, buf147, 64, 512, stream=raw_stream0)
            del buf104
            buf133 = buf109; del buf109  # reuse
            # Topologically Sorted Source Nodes: [layer_norm_10, linear_20], Original ATen: [aten.native_layer_norm, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param64, reinterpret_tensor(buf132, (64, 512), (512, 1), 0), _frozen_param97, alpha=1, beta=1, out=buf133)
            buf137 = reinterpret_tensor(buf132, (2, 8, 32, 64), (16384, 2048, 64, 1), 0); del buf132  # reuse
            buf135 = reinterpret_tensor(buf137, (2, 8, 32, 16), (16384, 2048, 64, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, linear_20, view_5, qkv_5, chunk_5, q_rot_5, mul_23, x2_10, neg_10, x1_10, cat_21, mul_24, q_embed_10], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten._unsafe_view, aten.view, aten.transpose, aten.split, aten.slice, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy__unsafe_view_add_cat_mul_neg_slice_split_transpose_unsqueeze_view_1.run(buf133, buf135, 8192, stream=raw_stream0)
            buf136 = reinterpret_tensor(buf137, (2, 8, 32, 48), (16384, 2048, 64, 1), 16)  # alias
            # Topologically Sorted Source Nodes: [linear_20, view_5, qkv_5, chunk_5, q_pass_5, q_embed_11], Original ATen: [aten._unsafe_view, aten.view, aten.transpose, aten.split, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_slice_split_transpose_view_2.run(buf133, buf136, 24576, stream=raw_stream0)
            buf141 = reinterpret_tensor(buf127, (2, 8, 32, 64), (16384, 2048, 64, 1), 0); del buf127  # reuse
            buf139 = reinterpret_tensor(buf141, (2, 8, 32, 16), (16384, 2048, 64, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, getitem_9, float_1, freqs, emb, cos_1, cos_3, sin_1, sin_3, linear_20, view_5, qkv_5, chunk_5, k_rot_5, mul_25, x2_11, neg_11, x1_11, cat_22, mul_26, k_embed_10], Original ATen: [aten.add, aten.unsqueeze, aten._to_copy, aten.mul, aten.cat, aten._unsafe_view, aten.view, aten.transpose, aten.split, aten.slice, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy__unsafe_view_add_cat_mul_neg_slice_split_transpose_unsqueeze_view_3.run(buf133, buf139, 8192, stream=raw_stream0)
            del buf135
            del buf136
            buf140 = reinterpret_tensor(buf141, (2, 8, 32, 48), (16384, 2048, 64, 1), 16)  # alias
            # Topologically Sorted Source Nodes: [linear_20, view_5, qkv_5, chunk_5, k_pass_5, k_embed_11], Original ATen: [aten._unsafe_view, aten.view, aten.transpose, aten.split, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_slice_split_transpose_view_4.run(buf133, buf140, 24576, stream=raw_stream0)
            del buf139
            del buf140
            # Topologically Sorted Source Nodes: [position_ids, position_ids_1, result, position_ids_2, batch_arange, batch_indices, q_indices, kv_indices, getitem_6, getitem_5, le, result_1, getitem_7, getitem_8, eq, result_2, attention_mask, attn_output, linear_20, view_5, qkv_5, chunk_5, attn_output_30], Original ATen: [aten.add, aten.unsqueeze, aten.new_ones, aten.expand, aten.arange, aten.index, aten.le, aten.bitwise_and, aten.eq, aten.scalar_tensor, aten.where, aten._unsafe_view, aten.view, aten.transpose, aten.split, aten._scaled_dot_product_efficient_attention]
            buf142 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf137, buf141, reinterpret_tensor(buf133, (2, 8, 32, 64), (49152, 192, 1536, 1), 128), reinterpret_tensor(buf21, (2, 8, 32, 32), (1024, 0, 32, 1), 0), False, scale=0.125)
            del buf133
            del buf137
            del buf21
            buf143 = buf142[0]
            assert_tensor_metadata(buf143, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf143, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf142
            buf148 = reinterpret_tensor(buf125, (64, 2048), (2048, 1), 0); del buf125  # reuse
            # Topologically Sorted Source Nodes: [layer_norm_10, layer_norm_11, hidden_states_21], Original ATen: [aten.native_layer_norm, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf147, (64, 512), (512, 1), 0), _frozen_param99, out=buf148)
            buf149 = reinterpret_tensor(buf148, (2, 32, 2048), (65536, 2048, 1), 0); del buf148  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_21, hidden_states_22], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_9.run(buf149, _frozen_param70, 131072, stream=raw_stream0)
            buf150 = reinterpret_tensor(buf147, (64, 512), (512, 1), 0); del buf147  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_21, hidden_states_22, hidden_states_23], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf149, (64, 2048), (2048, 1), 0), _frozen_param100, out=buf150)
            del buf149
            buf151 = reinterpret_tensor(buf141, (64, 512), (512, 1), 0); del buf141  # reuse
            # Topologically Sorted Source Nodes: [transpose_11, reshape_11, attn_output_34], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf143, (64, 512), (512, 1), 0), _frozen_param98, out=buf151)
            del buf143
            buf152 = reinterpret_tensor(buf150, (2, 32, 512), (16384, 512, 1), 0); del buf150  # reuse
            buf156 = buf152; del buf152  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_23, attn_output_34, add_25, hidden_states_24, hidden_states_25], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_12.run(buf156, _frozen_param72, _frozen_param66, buf151, buf128, _frozen_param73, _frozen_param74, 64, 512, stream=raw_stream0)
            del buf128
            del buf151
            buf157 = empty_strided_cuda((64, 50304), (50304, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_25, logits], Original ATen: [aten.native_layer_norm, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf156, (64, 512), (512, 1), 0), _frozen_param101, out=buf157)
            del buf156
        return (reinterpret_tensor(buf157, (2, 32, 50304), (1609728, 50304, 1), 0), )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    global _frozen_param0
    _frozen_param0 = rand_strided((50304, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param1
    _frozen_param1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param2
    _frozen_param2 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param4
    _frozen_param4 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param6
    _frozen_param6 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param7
    _frozen_param7 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param8
    _frozen_param8 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param10
    _frozen_param10 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param12
    _frozen_param12 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param13
    _frozen_param13 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param14
    _frozen_param14 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param16
    _frozen_param16 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param18
    _frozen_param18 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param19
    _frozen_param19 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param20
    _frozen_param20 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param22
    _frozen_param22 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param24
    _frozen_param24 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param25
    _frozen_param25 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param26
    _frozen_param26 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param28
    _frozen_param28 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param30
    _frozen_param30 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param31
    _frozen_param31 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param32
    _frozen_param32 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param34
    _frozen_param34 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param36
    _frozen_param36 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param37
    _frozen_param37 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param38
    _frozen_param38 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param40
    _frozen_param40 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param42
    _frozen_param42 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param43
    _frozen_param43 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param44
    _frozen_param44 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param46
    _frozen_param46 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param48
    _frozen_param48 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param49
    _frozen_param49 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param50
    _frozen_param50 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param52
    _frozen_param52 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param54
    _frozen_param54 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param55
    _frozen_param55 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param56
    _frozen_param56 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param58
    _frozen_param58 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param60
    _frozen_param60 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param61
    _frozen_param61 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param62
    _frozen_param62 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param64
    _frozen_param64 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param66
    _frozen_param66 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param67
    _frozen_param67 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param68
    _frozen_param68 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param70
    _frozen_param70 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param72
    _frozen_param72 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param73
    _frozen_param73 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param74
    _frozen_param74 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param77
    _frozen_param77 = rand_strided((512, 1536), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param78
    _frozen_param78 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param79
    _frozen_param79 = rand_strided((512, 2048), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param80
    _frozen_param80 = rand_strided((2048, 512), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param81
    _frozen_param81 = rand_strided((512, 1536), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param82
    _frozen_param82 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param83
    _frozen_param83 = rand_strided((512, 2048), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param84
    _frozen_param84 = rand_strided((2048, 512), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param85
    _frozen_param85 = rand_strided((512, 1536), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param86
    _frozen_param86 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param87
    _frozen_param87 = rand_strided((512, 2048), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param88
    _frozen_param88 = rand_strided((2048, 512), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param89
    _frozen_param89 = rand_strided((512, 1536), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param90
    _frozen_param90 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param91
    _frozen_param91 = rand_strided((512, 2048), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param92
    _frozen_param92 = rand_strided((2048, 512), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param93
    _frozen_param93 = rand_strided((512, 1536), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param94
    _frozen_param94 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param95
    _frozen_param95 = rand_strided((512, 2048), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param96
    _frozen_param96 = rand_strided((2048, 512), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param97
    _frozen_param97 = rand_strided((512, 1536), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param98
    _frozen_param98 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param99
    _frozen_param99 = rand_strided((512, 2048), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param100
    _frozen_param100 = rand_strided((2048, 512), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param101
    _frozen_param101 = rand_strided((512, 50304), (1, 512), device='cuda:0', dtype=torch.float32)
    arg77_1 = rand_strided((2, 32), (32, 1), device='cuda:0', dtype=torch.int64)
    return [arg77_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))

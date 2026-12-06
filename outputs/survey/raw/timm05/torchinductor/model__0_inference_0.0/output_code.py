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
# Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
# Source node to ATen node mapping:
#   input_1 => convolution
# Graph fragment:
#   %arg2_1 : Tensor "f32[1, 3, 224, 224][150528, 50176, 224, 1]cuda:0" = PlaceHolder[target=arg2_1]
#   %convolution : Tensor "f32[1, 40, 56, 56][125440, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg2_1, %arg0_1, %arg1_1, [4, 4], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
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


# kernel path: /workspace/work/survey/cache/2u/c2upnqibibseaxkp2b7vq62ofsfg43hfdpjclx6t2amyplo7enpg.py
# Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
# Source node to ATen node mapping:
#   input_1 => convolution
# Graph fragment:
#   %arg0_1 : Tensor "f32[40, 3, 4, 4][48, 16, 4, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %convolution : Tensor "f32[1, 40, 56, 56][125440, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg2_1, %arg0_1, %arg1_1, [4, 4], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf1
triton_poi_fused_convolution_1 = async_compile.triton('triton_poi_fused_convolution_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 128, 'x': 16}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_convolution_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 15360, 'x': 7680}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_1(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 120
    xnumel = 16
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
    tmp0 = tl.load(in_ptr0 + (x2 + 16*y3), xmask & ymask)
    tl.store(out_ptr0 + (y0 + 3*x2 + 48*y1), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/zp/czpxjgijuhprgpdr4mejhydo54zweqs7zqltxidwi27eizcno7rk.py
# Topologically Sorted Source Nodes: [input_1, x, x_1], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
# Source node to ATen node mapping:
#   input_1 => convolution
#   x => permute
#   x_1 => add, add_1, clone, mul, mul_1, rsqrt, sub, var_mean
# Graph fragment:
#   %buf2 : Tensor "f32[1, 40, 56, 56][125440, 1, 2240, 40]cuda:0" = PlaceHolder[target=buf2]
#   %arg1_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg1_1]
#   %getitem_1 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 3136]cuda:0" = PlaceHolder[target=getitem_1]
#   %buf4 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 3136]cuda:0" = PlaceHolder[target=buf4]
#   %arg3_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg3_1]
#   %arg4_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg4_1]
#   %convolution : Tensor "f32[1, 40, 56, 56][125440, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg2_1, %arg0_1, %arg1_1, [4, 4], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %permute : Tensor "f32[1, 56, 56, 40][125440, 56, 1, 3136]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%convolution, [0, 2, 3, 1]), kwargs = {})
#   %clone : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%permute,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone, %getitem_1), kwargs = {})
#   %add : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-06), kwargs = {})
#   %rsqrt : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add,), kwargs = {})
#   %mul : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_1 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %arg3_1), kwargs = {})
#   %add_1 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %arg4_1), kwargs = {})
#   return %getitem_1,%buf4,%add_1
triton_per_fused_convolution_native_layer_norm_permute_2 = async_compile.triton('triton_per_fused_convolution_native_layer_norm_permute_2', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_convolution_native_layer_norm_permute_2', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 1505760}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_convolution_native_layer_norm_permute_2(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 3136
    r0_numel = 40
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
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 40*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp25 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp27 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp6 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
    tmp8 = tl.where(r0_mask & xmask, tmp6, 0)
    tmp9 = tl.sum(tmp8, 1)[:, None].to(tl.float32)
    tmp10 = (tl.full([1, 1], 40, tl.int32)).to(tl.float32)
    tmp11 = (tmp9 / tmp10)
    tmp12 = tmp3 - tmp11
    tmp13 = tmp12 * tmp12
    tmp14 = tl.broadcast_to(tmp13, [XBLOCK, R0_BLOCK])
    tmp16 = tl.where(r0_mask & xmask, tmp14, 0)
    tmp17 = tl.sum(tmp16, 1)[:, None].to(tl.float32)
    tmp18 = tmp2 - tmp11
    tmp19 = tl.full([1, 1], 40.0, tl.float32)
    tmp20 = (tmp17 / tmp19)
    tmp21 = tl.full([1, 1], 1e-06, tl.float32)
    tmp22 = tmp20 + tmp21
    tmp23 = libdevice.rsqrt(tmp22)
    tmp24 = tmp18 * tmp23
    tmp26 = tmp24 * tmp25
    tmp28 = tmp26 + tmp27
    tl.store(in_out_ptr0 + (r0_1 + 40*x0), tmp28, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/c3/cc3ukskdly3w6vopgf7uojkbulnugdpl6om3kvkapz6bgxkrhnqb.py
# Topologically Sorted Source Nodes: [input_1, x, x_1, x_2, x_3, x_4, x_5], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
# Source node to ATen node mapping:
#   input_1 => convolution
#   x => permute
#   x_1 => add, add_1, clone, mul, mul_1, rsqrt, sub, var_mean
#   x_2 => permute_1
#   x_3 => convolution_1
#   x_4 => permute_2
#   x_5 => add_2, add_3, mul_2, mul_3, rsqrt_1, sub_1, var_mean_1
# Graph fragment:
#   %buf7 : Tensor "f32[1, 40, 56, 56][125440, 3136, 56, 1]cuda:0" = PlaceHolder[target=buf7]
#   %arg6_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg6_1]
#   %getitem_3 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 3136]cuda:0" = PlaceHolder[target=getitem_3]
#   %buf9 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 3136]cuda:0" = PlaceHolder[target=buf9]
#   %arg7_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg7_1]
#   %arg8_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg8_1]
#   %convolution : Tensor "f32[1, 40, 56, 56][125440, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg2_1, %arg0_1, %arg1_1, [4, 4], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %permute : Tensor "f32[1, 56, 56, 40][125440, 56, 1, 3136]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%convolution, [0, 2, 3, 1]), kwargs = {})
#   %clone : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%permute,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone, %getitem_1), kwargs = {})
#   %add : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-06), kwargs = {})
#   %rsqrt : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add,), kwargs = {})
#   %mul : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_1 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %arg3_1), kwargs = {})
#   %add_1 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %arg4_1), kwargs = {})
#   %permute_1 : Tensor "f32[1, 40, 56, 56][125440, 1, 2240, 40]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%add_1, [0, 3, 1, 2]), kwargs = {})
#   %convolution_1 : Tensor "f32[1, 40, 56, 56][125440, 1, 2240, 40]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_1, %arg5_1, %arg6_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 40), kwargs = {})
#   %permute_2 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%convolution_1, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_1 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_2, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_1 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_2, %getitem_3), kwargs = {})
#   %add_2 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_2, 1e-06), kwargs = {})
#   %rsqrt_1 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_2,), kwargs = {})
#   %mul_2 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %rsqrt_1), kwargs = {})
#   %mul_3 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_2, %arg7_1), kwargs = {})
#   %add_3 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_3, %arg8_1), kwargs = {})
#   return %getitem_3,%buf9,%add_3
triton_per_fused_convolution_native_layer_norm_permute_3 = async_compile.triton('triton_per_fused_convolution_native_layer_norm_permute_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 4096, 'r0_': 64},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_convolution_native_layer_norm_permute_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 501760, 'r0_': 1004000}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_convolution_native_layer_norm_permute_3(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 3136
    r0_numel = 40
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
    tmp0 = tl.load(in_ptr0 + (x0 + 3136*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp25 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp27 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp6 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
    tmp8 = tl.where(r0_mask & xmask, tmp6, 0)
    tmp9 = tl.sum(tmp8, 1)[:, None].to(tl.float32)
    tmp10 = (tl.full([1, 1], 40, tl.int32)).to(tl.float32)
    tmp11 = (tmp9 / tmp10)
    tmp12 = tmp3 - tmp11
    tmp13 = tmp12 * tmp12
    tmp14 = tl.broadcast_to(tmp13, [XBLOCK, R0_BLOCK])
    tmp16 = tl.where(r0_mask & xmask, tmp14, 0)
    tmp17 = tl.sum(tmp16, 1)[:, None].to(tl.float32)
    tmp18 = tmp2 - tmp11
    tmp19 = tl.full([1, 1], 40.0, tl.float32)
    tmp20 = (tmp17 / tmp19)
    tmp21 = tl.full([1, 1], 1e-06, tl.float32)
    tmp22 = tmp20 + tmp21
    tmp23 = libdevice.rsqrt(tmp22)
    tmp24 = tmp18 * tmp23
    tmp26 = tmp24 * tmp25
    tmp28 = tmp26 + tmp27
    tl.store(out_ptr2 + (r0_1 + 40*x0), tmp28, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/mw/cmwy4pp22iqbdaguwbrz6cayjm7f4fsm7m35alo4foegsox7oo2d.py
# Topologically Sorted Source Nodes: [input_1, x, x_1, x_2, x_3, x_4, x_5, x_6, x_7, x_8], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu]
# Source node to ATen node mapping:
#   input_1 => convolution
#   x => permute
#   x_1 => add, add_1, clone, mul, mul_1, rsqrt, sub, var_mean
#   x_2 => permute_1
#   x_3 => convolution_1
#   x_4 => permute_2
#   x_5 => add_2, add_3, mul_2, mul_3, rsqrt_1, sub_1, var_mean_1
#   x_6 => permute_3
#   x_7 => convolution_2
#   x_8 => add_4, erf, mul_4, mul_5, mul_6
# Graph fragment:
#   %buf12 : Tensor "f32[1, 160, 56, 56][501760, 3136, 56, 1]cuda:0" = PlaceHolder[target=buf12]
#   %arg10_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg10_1]
#   %convolution : Tensor "f32[1, 40, 56, 56][125440, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg2_1, %arg0_1, %arg1_1, [4, 4], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %permute : Tensor "f32[1, 56, 56, 40][125440, 56, 1, 3136]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%convolution, [0, 2, 3, 1]), kwargs = {})
#   %clone : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%permute,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone, %getitem_1), kwargs = {})
#   %add : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-06), kwargs = {})
#   %rsqrt : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add,), kwargs = {})
#   %mul : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_1 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %arg3_1), kwargs = {})
#   %add_1 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %arg4_1), kwargs = {})
#   %permute_1 : Tensor "f32[1, 40, 56, 56][125440, 1, 2240, 40]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%add_1, [0, 3, 1, 2]), kwargs = {})
#   %convolution_1 : Tensor "f32[1, 40, 56, 56][125440, 1, 2240, 40]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_1, %arg5_1, %arg6_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 40), kwargs = {})
#   %permute_2 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%convolution_1, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_1 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_2, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_1 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_2, %getitem_3), kwargs = {})
#   %add_2 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_2, 1e-06), kwargs = {})
#   %rsqrt_1 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_2,), kwargs = {})
#   %mul_2 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %rsqrt_1), kwargs = {})
#   %mul_3 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_2, %arg7_1), kwargs = {})
#   %add_3 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_3, %arg8_1), kwargs = {})
#   %permute_3 : Tensor "f32[1, 40, 56, 56][125440, 1, 2240, 40]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_3, [0, 3, 1, 2]), kwargs = {})
#   %convolution_2 : Tensor "f32[1, 160, 56, 56][501760, 1, 8960, 160]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_3, %arg9_1, %arg10_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %mul_4 : Tensor "f32[1, 160, 56, 56][501760, 1, 8960, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_2, 0.5), kwargs = {})
#   %mul_5 : Tensor "f32[1, 160, 56, 56][501760, 1, 8960, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_2, 0.7071067811865476), kwargs = {})
#   %erf : Tensor "f32[1, 160, 56, 56][501760, 1, 8960, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_5,), kwargs = {})
#   %add_4 : Tensor "f32[1, 160, 56, 56][501760, 1, 8960, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf, 1), kwargs = {})
#   %mul_6 : Tensor "f32[1, 160, 56, 56][501760, 1, 8960, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_4, %add_4), kwargs = {})
#   return %mul_6
triton_poi_fused_convolution_gelu_native_layer_norm_permute_4 = async_compile.triton('triton_poi_fused_convolution_gelu_native_layer_norm_permute_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 256, 'x': 4096}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_convolution_gelu_native_layer_norm_permute_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 4014080, 'x': 2007680}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_gelu_native_layer_norm_permute_4(in_ptr0, in_ptr1, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 160
    xnumel = 3136
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (x1 + 3136*y0), xmask & ymask)
    tmp1 = tl.load(in_ptr1 + (y0), ymask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1, 1], 0.5, tl.float32)
    tmp4 = tmp2 * tmp3
    tmp5 = tl.full([1, 1], 0.7071067811865476, tl.float32)
    tmp6 = tmp2 * tmp5
    tmp7 = libdevice.erf(tmp6)
    tmp8 = tl.full([1, 1], 1.0, tl.float32)
    tmp9 = tmp7 + tmp8
    tmp10 = tmp4 * tmp9
    tl.store(out_ptr0 + (y0 + 160*x1), tmp10, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/v7/cv7kkhlaanz6hm5ywye3ybm7l3nfv3jqaya6bja4hxmsaaw55ngs.py
# Topologically Sorted Source Nodes: [input_1, x, x_1, x_2, x_3, x_4, x_5, x_6, x_7, x_8, x_10, reshape, x_12, x_13], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu, aten.view, aten.mul, aten.add]
# Source node to ATen node mapping:
#   input_1 => convolution
#   reshape => view
#   x => permute
#   x_1 => add, add_1, clone, mul, mul_1, rsqrt, sub, var_mean
#   x_10 => convolution_3
#   x_12 => mul_7
#   x_13 => add_5
#   x_2 => permute_1
#   x_3 => convolution_1
#   x_4 => permute_2
#   x_5 => add_2, add_3, mul_2, mul_3, rsqrt_1, sub_1, var_mean_1
#   x_6 => permute_3
#   x_7 => convolution_2
#   x_8 => add_4, erf, mul_4, mul_5, mul_6
# Graph fragment:
#   %buf14 : Tensor "f32[1, 40, 56, 56][125440, 1, 2240, 40]cuda:0" = PlaceHolder[target=buf14]
#   %arg12_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg12_1]
#   %arg13_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg13_1]
#   %add_1 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0" = PlaceHolder[target=add_1]
#   %convolution : Tensor "f32[1, 40, 56, 56][125440, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg2_1, %arg0_1, %arg1_1, [4, 4], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %permute : Tensor "f32[1, 56, 56, 40][125440, 56, 1, 3136]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%convolution, [0, 2, 3, 1]), kwargs = {})
#   %clone : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%permute,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone, %getitem_1), kwargs = {})
#   %add : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-06), kwargs = {})
#   %rsqrt : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add,), kwargs = {})
#   %mul : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_1 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %arg3_1), kwargs = {})
#   %add_1 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %arg4_1), kwargs = {})
#   %permute_1 : Tensor "f32[1, 40, 56, 56][125440, 1, 2240, 40]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%add_1, [0, 3, 1, 2]), kwargs = {})
#   %convolution_1 : Tensor "f32[1, 40, 56, 56][125440, 1, 2240, 40]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_1, %arg5_1, %arg6_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 40), kwargs = {})
#   %permute_2 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%convolution_1, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_1 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_2, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_1 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_2, %getitem_3), kwargs = {})
#   %add_2 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_2, 1e-06), kwargs = {})
#   %rsqrt_1 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_2,), kwargs = {})
#   %mul_2 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %rsqrt_1), kwargs = {})
#   %mul_3 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_2, %arg7_1), kwargs = {})
#   %add_3 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_3, %arg8_1), kwargs = {})
#   %permute_3 : Tensor "f32[1, 40, 56, 56][125440, 1, 2240, 40]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_3, [0, 3, 1, 2]), kwargs = {})
#   %convolution_2 : Tensor "f32[1, 160, 56, 56][501760, 1, 8960, 160]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_3, %arg9_1, %arg10_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %mul_4 : Tensor "f32[1, 160, 56, 56][501760, 1, 8960, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_2, 0.5), kwargs = {})
#   %mul_5 : Tensor "f32[1, 160, 56, 56][501760, 1, 8960, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_2, 0.7071067811865476), kwargs = {})
#   %erf : Tensor "f32[1, 160, 56, 56][501760, 1, 8960, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_5,), kwargs = {})
#   %add_4 : Tensor "f32[1, 160, 56, 56][501760, 1, 8960, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf, 1), kwargs = {})
#   %mul_6 : Tensor "f32[1, 160, 56, 56][501760, 1, 8960, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_4, %add_4), kwargs = {})
#   %convolution_3 : Tensor "f32[1, 40, 56, 56][125440, 1, 2240, 40]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_6, %arg11_1, %arg12_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %view : Tensor "f32[1, 40, 1, 1][40, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg13_1, [1, -1, 1, 1]), kwargs = {})
#   %mul_7 : Tensor "f32[1, 40, 56, 56][125440, 1, 2240, 40]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_3, %view), kwargs = {})
#   %add_5 : Tensor "f32[1, 40, 56, 56][125440, 1, 2240, 40]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_7, %permute_1), kwargs = {})
#   return %add_5
triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_5 = async_compile.triton('triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 131072}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_5', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2007360}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_5(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 125440
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 40)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr2 + (x2), xmask)
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 * tmp3
    tmp6 = tmp4 + tmp5
    tl.store(in_out_ptr0 + (x2), tmp6, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/r7/cr7kzrjli6w5le6bgxmwzjbpknvg2rjrfxmmrawit5746r4rrqb4.py
# Topologically Sorted Source Nodes: [x_14, x_15, x_16, x_17, x_18, x_19, x_21, reshape_1, x_23, x_24, x_25, x_26], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu, aten.view, aten.mul, aten.add]
# Source node to ATen node mapping:
#   reshape_1 => view_1
#   x_14 => convolution_4
#   x_15 => permute_4
#   x_16 => add_6, add_7, mul_8, mul_9, rsqrt_2, sub_2, var_mean_2
#   x_17 => permute_5
#   x_18 => convolution_5
#   x_19 => add_8, erf_1, mul_10, mul_11, mul_12
#   x_21 => convolution_6
#   x_23 => mul_13
#   x_24 => add_9
#   x_25 => permute_6
#   x_26 => add_10, add_11, mul_14, mul_15, rsqrt_3, sub_3, var_mean_3
# Graph fragment:
#   %buf23 : Tensor "f32[1, 40, 56, 56][125440, 1, 2240, 40]cuda:0" = PlaceHolder[target=buf23]
#   %arg21_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg21_1]
#   %arg22_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg22_1]
#   %add_5 : Tensor "f32[1, 40, 56, 56][125440, 1, 2240, 40]cuda:0" = PlaceHolder[target=add_5]
#   %getitem_7 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 3136]cuda:0" = PlaceHolder[target=getitem_7]
#   %buf25 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 3136]cuda:0" = PlaceHolder[target=buf25]
#   %arg23_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg23_1]
#   %arg24_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg24_1]
#   %convolution_4 : Tensor "f32[1, 40, 56, 56][125440, 1, 2240, 40]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_5, %arg14_1, %arg15_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 40), kwargs = {})
#   %permute_4 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%convolution_4, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_2 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_4, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_2 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_4, %getitem_5), kwargs = {})
#   %add_6 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_4, 1e-06), kwargs = {})
#   %rsqrt_2 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_6,), kwargs = {})
#   %mul_8 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_2, %rsqrt_2), kwargs = {})
#   %mul_9 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_8, %arg16_1), kwargs = {})
#   %add_7 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_9, %arg17_1), kwargs = {})
#   %permute_5 : Tensor "f32[1, 40, 56, 56][125440, 1, 2240, 40]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_7, [0, 3, 1, 2]), kwargs = {})
#   %convolution_5 : Tensor "f32[1, 160, 56, 56][501760, 1, 8960, 160]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_5, %arg18_1, %arg19_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %mul_10 : Tensor "f32[1, 160, 56, 56][501760, 1, 8960, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_5, 0.5), kwargs = {})
#   %mul_11 : Tensor "f32[1, 160, 56, 56][501760, 1, 8960, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_5, 0.7071067811865476), kwargs = {})
#   %erf_1 : Tensor "f32[1, 160, 56, 56][501760, 1, 8960, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_11,), kwargs = {})
#   %add_8 : Tensor "f32[1, 160, 56, 56][501760, 1, 8960, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_1, 1), kwargs = {})
#   %mul_12 : Tensor "f32[1, 160, 56, 56][501760, 1, 8960, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_10, %add_8), kwargs = {})
#   %convolution_6 : Tensor "f32[1, 40, 56, 56][125440, 1, 2240, 40]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_12, %arg20_1, %arg21_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %view_1 : Tensor "f32[1, 40, 1, 1][40, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg22_1, [1, -1, 1, 1]), kwargs = {})
#   %mul_13 : Tensor "f32[1, 40, 56, 56][125440, 1, 2240, 40]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_6, %view_1), kwargs = {})
#   %add_9 : Tensor "f32[1, 40, 56, 56][125440, 1, 2240, 40]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_13, %add_5), kwargs = {})
#   %permute_6 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%add_9, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_3 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_6, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_3 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_6, %getitem_7), kwargs = {})
#   %add_10 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_6, 1e-06), kwargs = {})
#   %rsqrt_3 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_10,), kwargs = {})
#   %mul_14 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_3, %rsqrt_3), kwargs = {})
#   %mul_15 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_14, %arg23_1), kwargs = {})
#   %add_11 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_15, %arg24_1), kwargs = {})
#   return %getitem_7,%buf25,%add_11
triton_per_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_6 = async_compile.triton('triton_per_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_6', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_6', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 2007680}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_6(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 3136
    r0_numel = 40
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
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 40*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp5 = tl.load(in_ptr2 + (r0_1 + 40*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp29 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp31 = tl.load(in_ptr4 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 * tmp3
    tmp6 = tmp4 + tmp5
    tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
    tmp9 = tl.where(r0_mask & xmask, tmp7, 0)
    tmp10 = tl.broadcast_to(tmp7, [XBLOCK, R0_BLOCK])
    tmp12 = tl.where(r0_mask & xmask, tmp10, 0)
    tmp13 = tl.sum(tmp12, 1)[:, None].to(tl.float32)
    tmp14 = (tl.full([1, 1], 40, tl.int32)).to(tl.float32)
    tmp15 = (tmp13 / tmp14)
    tmp16 = tmp7 - tmp15
    tmp17 = tmp16 * tmp16
    tmp18 = tl.broadcast_to(tmp17, [XBLOCK, R0_BLOCK])
    tmp20 = tl.where(r0_mask & xmask, tmp18, 0)
    tmp21 = tl.sum(tmp20, 1)[:, None].to(tl.float32)
    tmp22 = tmp6 - tmp15
    tmp23 = tl.full([1, 1], 40.0, tl.float32)
    tmp24 = (tmp21 / tmp23)
    tmp25 = tl.full([1, 1], 1e-06, tl.float32)
    tmp26 = tmp24 + tmp25
    tmp27 = libdevice.rsqrt(tmp26)
    tmp28 = tmp22 * tmp27
    tmp30 = tmp28 * tmp29
    tmp32 = tmp30 + tmp31
    tl.store(in_out_ptr0 + (r0_1 + 40*x0), tmp32, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/tb/ctbrufoe4uantfhzibfovjxjhcp4ul63pqag3koezkkntkkdgocb.py
# Topologically Sorted Source Nodes: [x_14, x_15, x_16, x_17, x_18, x_19, x_21, reshape_1, x_23, x_24, x_25, x_26, x_27, input_2], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu, aten.view, aten.mul, aten.add]
# Source node to ATen node mapping:
#   input_2 => convolution_7
#   reshape_1 => view_1
#   x_14 => convolution_4
#   x_15 => permute_4
#   x_16 => add_6, add_7, mul_8, mul_9, rsqrt_2, sub_2, var_mean_2
#   x_17 => permute_5
#   x_18 => convolution_5
#   x_19 => add_8, erf_1, mul_10, mul_11, mul_12
#   x_21 => convolution_6
#   x_23 => mul_13
#   x_24 => add_9
#   x_25 => permute_6
#   x_26 => add_10, add_11, mul_14, mul_15, rsqrt_3, sub_3, var_mean_3
#   x_27 => permute_7
# Graph fragment:
#   %arg25_1 : Tensor "f32[80, 40, 2, 2][160, 4, 2, 1]cuda:0" = PlaceHolder[target=arg25_1]
#   %convolution_4 : Tensor "f32[1, 40, 56, 56][125440, 1, 2240, 40]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_5, %arg14_1, %arg15_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 40), kwargs = {})
#   %permute_4 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%convolution_4, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_2 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_4, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_2 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_4, %getitem_5), kwargs = {})
#   %add_6 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_4, 1e-06), kwargs = {})
#   %rsqrt_2 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_6,), kwargs = {})
#   %mul_8 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_2, %rsqrt_2), kwargs = {})
#   %mul_9 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_8, %arg16_1), kwargs = {})
#   %add_7 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_9, %arg17_1), kwargs = {})
#   %permute_5 : Tensor "f32[1, 40, 56, 56][125440, 1, 2240, 40]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_7, [0, 3, 1, 2]), kwargs = {})
#   %convolution_5 : Tensor "f32[1, 160, 56, 56][501760, 1, 8960, 160]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_5, %arg18_1, %arg19_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %mul_10 : Tensor "f32[1, 160, 56, 56][501760, 1, 8960, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_5, 0.5), kwargs = {})
#   %mul_11 : Tensor "f32[1, 160, 56, 56][501760, 1, 8960, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_5, 0.7071067811865476), kwargs = {})
#   %erf_1 : Tensor "f32[1, 160, 56, 56][501760, 1, 8960, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_11,), kwargs = {})
#   %add_8 : Tensor "f32[1, 160, 56, 56][501760, 1, 8960, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_1, 1), kwargs = {})
#   %mul_12 : Tensor "f32[1, 160, 56, 56][501760, 1, 8960, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_10, %add_8), kwargs = {})
#   %convolution_6 : Tensor "f32[1, 40, 56, 56][125440, 1, 2240, 40]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_12, %arg20_1, %arg21_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %view_1 : Tensor "f32[1, 40, 1, 1][40, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg22_1, [1, -1, 1, 1]), kwargs = {})
#   %mul_13 : Tensor "f32[1, 40, 56, 56][125440, 1, 2240, 40]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_6, %view_1), kwargs = {})
#   %add_9 : Tensor "f32[1, 40, 56, 56][125440, 1, 2240, 40]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_13, %add_5), kwargs = {})
#   %permute_6 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%add_9, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_3 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_6, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_3 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_6, %getitem_7), kwargs = {})
#   %add_10 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_6, 1e-06), kwargs = {})
#   %rsqrt_3 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_10,), kwargs = {})
#   %mul_14 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_3, %rsqrt_3), kwargs = {})
#   %mul_15 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_14, %arg23_1), kwargs = {})
#   %add_11 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_15, %arg24_1), kwargs = {})
#   %permute_7 : Tensor "f32[1, 40, 56, 56][125440, 1, 2240, 40]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_11, [0, 3, 1, 2]), kwargs = {})
#   %convolution_7 : Tensor "f32[1, 80, 28, 28][62720, 1, 2240, 80]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_7, %arg25_1, %arg26_1, [2, 2], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf28
triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_7 = async_compile.triton('triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_7', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 4096, 'x': 4}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 102400, 'x': 25600}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_7(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 3200
    xnumel = 4
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = xindex
    y3 = yindex
    y0 = (yindex % 40)
    y1 = yindex // 40
    tmp0 = tl.load(in_ptr0 + (x2 + 4*y3), xmask & ymask)
    tl.store(out_ptr0 + (y0 + 40*x2 + 160*y1), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/iu/ciu5eqb2t5j7bov44blppxpvmaqiuqxkc5niecwe4thzsqjbyul3.py
# Topologically Sorted Source Nodes: [x_14, x_15, x_16, x_17, x_18, x_19, x_21, reshape_1, x_23, x_24, x_25, x_26, x_27, input_2], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu, aten.view, aten.mul, aten.add]
# Source node to ATen node mapping:
#   input_2 => convolution_7
#   reshape_1 => view_1
#   x_14 => convolution_4
#   x_15 => permute_4
#   x_16 => add_6, add_7, mul_8, mul_9, rsqrt_2, sub_2, var_mean_2
#   x_17 => permute_5
#   x_18 => convolution_5
#   x_19 => add_8, erf_1, mul_10, mul_11, mul_12
#   x_21 => convolution_6
#   x_23 => mul_13
#   x_24 => add_9
#   x_25 => permute_6
#   x_26 => add_10, add_11, mul_14, mul_15, rsqrt_3, sub_3, var_mean_3
#   x_27 => permute_7
# Graph fragment:
#   %buf29 : Tensor "f32[1, 80, 28, 28][62720, 1, 2240, 80]cuda:0" = PlaceHolder[target=buf29]
#   %arg26_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg26_1]
#   %convolution_4 : Tensor "f32[1, 40, 56, 56][125440, 1, 2240, 40]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_5, %arg14_1, %arg15_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 40), kwargs = {})
#   %permute_4 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%convolution_4, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_2 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_4, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_2 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_4, %getitem_5), kwargs = {})
#   %add_6 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_4, 1e-06), kwargs = {})
#   %rsqrt_2 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_6,), kwargs = {})
#   %mul_8 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_2, %rsqrt_2), kwargs = {})
#   %mul_9 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_8, %arg16_1), kwargs = {})
#   %add_7 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_9, %arg17_1), kwargs = {})
#   %permute_5 : Tensor "f32[1, 40, 56, 56][125440, 1, 2240, 40]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_7, [0, 3, 1, 2]), kwargs = {})
#   %convolution_5 : Tensor "f32[1, 160, 56, 56][501760, 1, 8960, 160]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_5, %arg18_1, %arg19_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %mul_10 : Tensor "f32[1, 160, 56, 56][501760, 1, 8960, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_5, 0.5), kwargs = {})
#   %mul_11 : Tensor "f32[1, 160, 56, 56][501760, 1, 8960, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_5, 0.7071067811865476), kwargs = {})
#   %erf_1 : Tensor "f32[1, 160, 56, 56][501760, 1, 8960, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_11,), kwargs = {})
#   %add_8 : Tensor "f32[1, 160, 56, 56][501760, 1, 8960, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_1, 1), kwargs = {})
#   %mul_12 : Tensor "f32[1, 160, 56, 56][501760, 1, 8960, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_10, %add_8), kwargs = {})
#   %convolution_6 : Tensor "f32[1, 40, 56, 56][125440, 1, 2240, 40]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_12, %arg20_1, %arg21_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %view_1 : Tensor "f32[1, 40, 1, 1][40, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg22_1, [1, -1, 1, 1]), kwargs = {})
#   %mul_13 : Tensor "f32[1, 40, 56, 56][125440, 1, 2240, 40]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_6, %view_1), kwargs = {})
#   %add_9 : Tensor "f32[1, 40, 56, 56][125440, 1, 2240, 40]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_13, %add_5), kwargs = {})
#   %permute_6 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%add_9, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_3 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_6, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_3 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_6, %getitem_7), kwargs = {})
#   %add_10 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_6, 1e-06), kwargs = {})
#   %rsqrt_3 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_10,), kwargs = {})
#   %mul_14 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_3, %rsqrt_3), kwargs = {})
#   %mul_15 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_14, %arg23_1), kwargs = {})
#   %add_11 : Tensor "f32[1, 56, 56, 40][125440, 2240, 40, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_15, %arg24_1), kwargs = {})
#   %permute_7 : Tensor "f32[1, 40, 56, 56][125440, 1, 2240, 40]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_11, [0, 3, 1, 2]), kwargs = {})
#   %convolution_7 : Tensor "f32[1, 80, 28, 28][62720, 1, 2240, 80]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_7, %arg25_1, %arg26_1, [2, 2], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %convolution_7
triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_8 = async_compile.triton('triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_8', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_8', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 752960}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_8(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 62720
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 80)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tl.store(in_out_ptr0 + (x2), tmp2, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ob/cobogyf7ywfx6zupttrsm3lymaf4cslfs44nin2wng2e7vguk6j2.py
# Topologically Sorted Source Nodes: [x_28, x_29, x_30], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
# Source node to ATen node mapping:
#   x_28 => convolution_8
#   x_29 => permute_8
#   x_30 => add_12, add_13, mul_16, mul_17, rsqrt_4, sub_4, var_mean_4
# Graph fragment:
#   %buf31 : Tensor "f32[1, 80, 28, 28][62720, 1, 2240, 80]cuda:0" = PlaceHolder[target=buf31]
#   %arg28_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg28_1]
#   %getitem_9 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 784]cuda:0" = PlaceHolder[target=getitem_9]
#   %buf33 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 784]cuda:0" = PlaceHolder[target=buf33]
#   %arg29_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg29_1]
#   %arg30_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg30_1]
#   %convolution_8 : Tensor "f32[1, 80, 28, 28][62720, 1, 2240, 80]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%convolution_7, %arg27_1, %arg28_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 80), kwargs = {})
#   %permute_8 : Tensor "f32[1, 28, 28, 80][62720, 2240, 80, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%convolution_8, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_4 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_8, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_4 : Tensor "f32[1, 28, 28, 80][62720, 2240, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_8, %getitem_9), kwargs = {})
#   %add_12 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_8, 1e-06), kwargs = {})
#   %rsqrt_4 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_12,), kwargs = {})
#   %mul_16 : Tensor "f32[1, 28, 28, 80][62720, 2240, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_4, %rsqrt_4), kwargs = {})
#   %mul_17 : Tensor "f32[1, 28, 28, 80][62720, 2240, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_16, %arg29_1), kwargs = {})
#   %add_13 : Tensor "f32[1, 28, 28, 80][62720, 2240, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_17, %arg30_1), kwargs = {})
#   return %getitem_9,%buf33,%add_13
triton_per_fused_convolution_native_layer_norm_permute_9 = async_compile.triton('triton_per_fused_convolution_native_layer_norm_permute_9', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 1024, 'r0_': 128},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_convolution_native_layer_norm_permute_9', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 753600}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_convolution_native_layer_norm_permute_9(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 784
    r0_numel = 80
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
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 80*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp25 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp27 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp6 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
    tmp8 = tl.where(r0_mask & xmask, tmp6, 0)
    tmp9 = tl.sum(tmp8, 1)[:, None].to(tl.float32)
    tmp10 = (tl.full([1, 1], 80, tl.int32)).to(tl.float32)
    tmp11 = (tmp9 / tmp10)
    tmp12 = tmp3 - tmp11
    tmp13 = tmp12 * tmp12
    tmp14 = tl.broadcast_to(tmp13, [XBLOCK, R0_BLOCK])
    tmp16 = tl.where(r0_mask & xmask, tmp14, 0)
    tmp17 = tl.sum(tmp16, 1)[:, None].to(tl.float32)
    tmp18 = tmp2 - tmp11
    tmp19 = tl.full([1, 1], 80.0, tl.float32)
    tmp20 = (tmp17 / tmp19)
    tmp21 = tl.full([1, 1], 1e-06, tl.float32)
    tmp22 = tmp20 + tmp21
    tmp23 = libdevice.rsqrt(tmp22)
    tmp24 = tmp18 * tmp23
    tmp26 = tmp24 * tmp25
    tmp28 = tmp26 + tmp27
    tl.store(in_out_ptr0 + (r0_1 + 80*x0), tmp28, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/bp/cbp7b3a2nrrc6gygqyewch2soejwgcwai6oteo3wrt7ekduafhce.py
# Topologically Sorted Source Nodes: [x_28, x_29, x_30, x_31, x_32, x_33], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu]
# Source node to ATen node mapping:
#   x_28 => convolution_8
#   x_29 => permute_8
#   x_30 => add_12, add_13, mul_16, mul_17, rsqrt_4, sub_4, var_mean_4
#   x_31 => permute_9
#   x_32 => convolution_9
#   x_33 => add_14, erf_2, mul_18, mul_19, mul_20
# Graph fragment:
#   %buf36 : Tensor "f32[1, 320, 28, 28][250880, 784, 28, 1]cuda:0" = PlaceHolder[target=buf36]
#   %arg32_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg32_1]
#   %convolution_8 : Tensor "f32[1, 80, 28, 28][62720, 1, 2240, 80]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%convolution_7, %arg27_1, %arg28_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 80), kwargs = {})
#   %permute_8 : Tensor "f32[1, 28, 28, 80][62720, 2240, 80, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%convolution_8, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_4 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_8, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_4 : Tensor "f32[1, 28, 28, 80][62720, 2240, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_8, %getitem_9), kwargs = {})
#   %add_12 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_8, 1e-06), kwargs = {})
#   %rsqrt_4 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_12,), kwargs = {})
#   %mul_16 : Tensor "f32[1, 28, 28, 80][62720, 2240, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_4, %rsqrt_4), kwargs = {})
#   %mul_17 : Tensor "f32[1, 28, 28, 80][62720, 2240, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_16, %arg29_1), kwargs = {})
#   %add_13 : Tensor "f32[1, 28, 28, 80][62720, 2240, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_17, %arg30_1), kwargs = {})
#   %permute_9 : Tensor "f32[1, 80, 28, 28][62720, 1, 2240, 80]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_13, [0, 3, 1, 2]), kwargs = {})
#   %convolution_9 : Tensor "f32[1, 320, 28, 28][250880, 1, 8960, 320]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_9, %arg31_1, %arg32_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %mul_18 : Tensor "f32[1, 320, 28, 28][250880, 1, 8960, 320]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_9, 0.5), kwargs = {})
#   %mul_19 : Tensor "f32[1, 320, 28, 28][250880, 1, 8960, 320]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_9, 0.7071067811865476), kwargs = {})
#   %erf_2 : Tensor "f32[1, 320, 28, 28][250880, 1, 8960, 320]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_19,), kwargs = {})
#   %add_14 : Tensor "f32[1, 320, 28, 28][250880, 1, 8960, 320]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_2, 1), kwargs = {})
#   %mul_20 : Tensor "f32[1, 320, 28, 28][250880, 1, 8960, 320]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_18, %add_14), kwargs = {})
#   return %mul_20
triton_poi_fused_convolution_gelu_native_layer_norm_permute_10 = async_compile.triton('triton_poi_fused_convolution_gelu_native_layer_norm_permute_10', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 512, 'x': 1024}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_convolution_gelu_native_layer_norm_permute_10', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 2007040, 'x': 1004800}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_gelu_native_layer_norm_permute_10(in_ptr0, in_ptr1, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 320
    xnumel = 784
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (x1 + 784*y0), xmask & ymask)
    tmp1 = tl.load(in_ptr1 + (y0), ymask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1, 1], 0.5, tl.float32)
    tmp4 = tmp2 * tmp3
    tmp5 = tl.full([1, 1], 0.7071067811865476, tl.float32)
    tmp6 = tmp2 * tmp5
    tmp7 = libdevice.erf(tmp6)
    tmp8 = tl.full([1, 1], 1.0, tl.float32)
    tmp9 = tmp7 + tmp8
    tmp10 = tmp4 * tmp9
    tl.store(out_ptr0 + (y0 + 320*x1), tmp10, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/4r/c4rgp7zebtnuaykvhpgwbknlb6rude5mzysahhrk4jn7ayexsyjj.py
# Topologically Sorted Source Nodes: [x_28, x_29, x_30, x_31, x_32, x_33, x_35, reshape_2, x_37, x_38], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu, aten.view, aten.mul, aten.add]
# Source node to ATen node mapping:
#   reshape_2 => view_2
#   x_28 => convolution_8
#   x_29 => permute_8
#   x_30 => add_12, add_13, mul_16, mul_17, rsqrt_4, sub_4, var_mean_4
#   x_31 => permute_9
#   x_32 => convolution_9
#   x_33 => add_14, erf_2, mul_18, mul_19, mul_20
#   x_35 => convolution_10
#   x_37 => mul_21
#   x_38 => add_15
# Graph fragment:
#   %buf38 : Tensor "f32[1, 80, 28, 28][62720, 1, 2240, 80]cuda:0" = PlaceHolder[target=buf38]
#   %arg34_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg34_1]
#   %arg35_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg35_1]
#   %convolution_7 : Tensor "f32[1, 80, 28, 28][62720, 1, 2240, 80]cuda:0" = PlaceHolder[target=convolution_7]
#   %convolution_8 : Tensor "f32[1, 80, 28, 28][62720, 1, 2240, 80]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%convolution_7, %arg27_1, %arg28_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 80), kwargs = {})
#   %permute_8 : Tensor "f32[1, 28, 28, 80][62720, 2240, 80, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%convolution_8, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_4 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_8, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_4 : Tensor "f32[1, 28, 28, 80][62720, 2240, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_8, %getitem_9), kwargs = {})
#   %add_12 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_8, 1e-06), kwargs = {})
#   %rsqrt_4 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_12,), kwargs = {})
#   %mul_16 : Tensor "f32[1, 28, 28, 80][62720, 2240, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_4, %rsqrt_4), kwargs = {})
#   %mul_17 : Tensor "f32[1, 28, 28, 80][62720, 2240, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_16, %arg29_1), kwargs = {})
#   %add_13 : Tensor "f32[1, 28, 28, 80][62720, 2240, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_17, %arg30_1), kwargs = {})
#   %permute_9 : Tensor "f32[1, 80, 28, 28][62720, 1, 2240, 80]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_13, [0, 3, 1, 2]), kwargs = {})
#   %convolution_9 : Tensor "f32[1, 320, 28, 28][250880, 1, 8960, 320]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_9, %arg31_1, %arg32_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %mul_18 : Tensor "f32[1, 320, 28, 28][250880, 1, 8960, 320]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_9, 0.5), kwargs = {})
#   %mul_19 : Tensor "f32[1, 320, 28, 28][250880, 1, 8960, 320]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_9, 0.7071067811865476), kwargs = {})
#   %erf_2 : Tensor "f32[1, 320, 28, 28][250880, 1, 8960, 320]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_19,), kwargs = {})
#   %add_14 : Tensor "f32[1, 320, 28, 28][250880, 1, 8960, 320]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_2, 1), kwargs = {})
#   %mul_20 : Tensor "f32[1, 320, 28, 28][250880, 1, 8960, 320]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_18, %add_14), kwargs = {})
#   %convolution_10 : Tensor "f32[1, 80, 28, 28][62720, 1, 2240, 80]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_20, %arg33_1, %arg34_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %view_2 : Tensor "f32[1, 80, 1, 1][80, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg35_1, [1, -1, 1, 1]), kwargs = {})
#   %mul_21 : Tensor "f32[1, 80, 28, 28][62720, 1, 2240, 80]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_10, %view_2), kwargs = {})
#   %add_15 : Tensor "f32[1, 80, 28, 28][62720, 1, 2240, 80]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_21, %convolution_7), kwargs = {})
#   return %add_15
triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_11 = async_compile.triton('triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_11', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_11', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1004160}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_11(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 62720
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 80)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr2 + (x2), xmask)
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 * tmp3
    tmp6 = tmp4 + tmp5
    tl.store(in_out_ptr0 + (x2), tmp6, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/zm/czmi233qbx3737xj5qhs53owupojccenfh6hr6qmeuuovlgl7jui.py
# Topologically Sorted Source Nodes: [x_39, x_40, x_41, x_42, x_43, x_44, x_46, reshape_3, x_48, x_49, x_50, x_51], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu, aten.view, aten.mul, aten.add]
# Source node to ATen node mapping:
#   reshape_3 => view_3
#   x_39 => convolution_11
#   x_40 => permute_10
#   x_41 => add_16, add_17, mul_22, mul_23, rsqrt_5, sub_5, var_mean_5
#   x_42 => permute_11
#   x_43 => convolution_12
#   x_44 => add_18, erf_3, mul_24, mul_25, mul_26
#   x_46 => convolution_13
#   x_48 => mul_27
#   x_49 => add_19
#   x_50 => permute_12
#   x_51 => add_20, add_21, mul_28, mul_29, rsqrt_6, sub_6, var_mean_6
# Graph fragment:
#   %buf47 : Tensor "f32[1, 80, 28, 28][62720, 1, 2240, 80]cuda:0" = PlaceHolder[target=buf47]
#   %arg43_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg43_1]
#   %arg44_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg44_1]
#   %add_15 : Tensor "f32[1, 80, 28, 28][62720, 1, 2240, 80]cuda:0" = PlaceHolder[target=add_15]
#   %getitem_13 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 784]cuda:0" = PlaceHolder[target=getitem_13]
#   %buf49 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 784]cuda:0" = PlaceHolder[target=buf49]
#   %arg45_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg45_1]
#   %arg46_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg46_1]
#   %convolution_11 : Tensor "f32[1, 80, 28, 28][62720, 1, 2240, 80]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_15, %arg36_1, %arg37_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 80), kwargs = {})
#   %permute_10 : Tensor "f32[1, 28, 28, 80][62720, 2240, 80, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%convolution_11, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_5 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_10, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_5 : Tensor "f32[1, 28, 28, 80][62720, 2240, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_10, %getitem_11), kwargs = {})
#   %add_16 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_10, 1e-06), kwargs = {})
#   %rsqrt_5 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_16,), kwargs = {})
#   %mul_22 : Tensor "f32[1, 28, 28, 80][62720, 2240, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_5, %rsqrt_5), kwargs = {})
#   %mul_23 : Tensor "f32[1, 28, 28, 80][62720, 2240, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_22, %arg38_1), kwargs = {})
#   %add_17 : Tensor "f32[1, 28, 28, 80][62720, 2240, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_23, %arg39_1), kwargs = {})
#   %permute_11 : Tensor "f32[1, 80, 28, 28][62720, 1, 2240, 80]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_17, [0, 3, 1, 2]), kwargs = {})
#   %convolution_12 : Tensor "f32[1, 320, 28, 28][250880, 1, 8960, 320]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_11, %arg40_1, %arg41_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %mul_24 : Tensor "f32[1, 320, 28, 28][250880, 1, 8960, 320]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_12, 0.5), kwargs = {})
#   %mul_25 : Tensor "f32[1, 320, 28, 28][250880, 1, 8960, 320]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_12, 0.7071067811865476), kwargs = {})
#   %erf_3 : Tensor "f32[1, 320, 28, 28][250880, 1, 8960, 320]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_25,), kwargs = {})
#   %add_18 : Tensor "f32[1, 320, 28, 28][250880, 1, 8960, 320]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_3, 1), kwargs = {})
#   %mul_26 : Tensor "f32[1, 320, 28, 28][250880, 1, 8960, 320]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_24, %add_18), kwargs = {})
#   %convolution_13 : Tensor "f32[1, 80, 28, 28][62720, 1, 2240, 80]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_26, %arg42_1, %arg43_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %view_3 : Tensor "f32[1, 80, 1, 1][80, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg44_1, [1, -1, 1, 1]), kwargs = {})
#   %mul_27 : Tensor "f32[1, 80, 28, 28][62720, 1, 2240, 80]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_13, %view_3), kwargs = {})
#   %add_19 : Tensor "f32[1, 80, 28, 28][62720, 1, 2240, 80]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_27, %add_15), kwargs = {})
#   %permute_12 : Tensor "f32[1, 28, 28, 80][62720, 2240, 80, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%add_19, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_6 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_12, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_6 : Tensor "f32[1, 28, 28, 80][62720, 2240, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_12, %getitem_13), kwargs = {})
#   %add_20 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_12, 1e-06), kwargs = {})
#   %rsqrt_6 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_20,), kwargs = {})
#   %mul_28 : Tensor "f32[1, 28, 28, 80][62720, 2240, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_6, %rsqrt_6), kwargs = {})
#   %mul_29 : Tensor "f32[1, 28, 28, 80][62720, 2240, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_28, %arg45_1), kwargs = {})
#   %add_21 : Tensor "f32[1, 28, 28, 80][62720, 2240, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_29, %arg46_1), kwargs = {})
#   return %getitem_13,%buf49,%add_21
triton_per_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_12 = async_compile.triton('triton_per_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_12', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 1024, 'r0_': 128},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_12', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 1004800}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_12(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 784
    r0_numel = 80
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
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 80*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp5 = tl.load(in_ptr2 + (r0_1 + 80*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp29 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp31 = tl.load(in_ptr4 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 * tmp3
    tmp6 = tmp4 + tmp5
    tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
    tmp9 = tl.where(r0_mask & xmask, tmp7, 0)
    tmp10 = tl.broadcast_to(tmp7, [XBLOCK, R0_BLOCK])
    tmp12 = tl.where(r0_mask & xmask, tmp10, 0)
    tmp13 = tl.sum(tmp12, 1)[:, None].to(tl.float32)
    tmp14 = (tl.full([1, 1], 80, tl.int32)).to(tl.float32)
    tmp15 = (tmp13 / tmp14)
    tmp16 = tmp7 - tmp15
    tmp17 = tmp16 * tmp16
    tmp18 = tl.broadcast_to(tmp17, [XBLOCK, R0_BLOCK])
    tmp20 = tl.where(r0_mask & xmask, tmp18, 0)
    tmp21 = tl.sum(tmp20, 1)[:, None].to(tl.float32)
    tmp22 = tmp6 - tmp15
    tmp23 = tl.full([1, 1], 80.0, tl.float32)
    tmp24 = (tmp21 / tmp23)
    tmp25 = tl.full([1, 1], 1e-06, tl.float32)
    tmp26 = tmp24 + tmp25
    tmp27 = libdevice.rsqrt(tmp26)
    tmp28 = tmp22 * tmp27
    tmp30 = tmp28 * tmp29
    tmp32 = tmp30 + tmp31
    tl.store(in_out_ptr0 + (r0_1 + 80*x0), tmp32, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/un/cunkyberku6422xkcugrrxhwiscs2rhjougrpnnk6rglccqveaez.py
# Topologically Sorted Source Nodes: [x_39, x_40, x_41, x_42, x_43, x_44, x_46, reshape_3, x_48, x_49, x_50, x_51, x_52, input_3], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu, aten.view, aten.mul, aten.add]
# Source node to ATen node mapping:
#   input_3 => convolution_14
#   reshape_3 => view_3
#   x_39 => convolution_11
#   x_40 => permute_10
#   x_41 => add_16, add_17, mul_22, mul_23, rsqrt_5, sub_5, var_mean_5
#   x_42 => permute_11
#   x_43 => convolution_12
#   x_44 => add_18, erf_3, mul_24, mul_25, mul_26
#   x_46 => convolution_13
#   x_48 => mul_27
#   x_49 => add_19
#   x_50 => permute_12
#   x_51 => add_20, add_21, mul_28, mul_29, rsqrt_6, sub_6, var_mean_6
#   x_52 => permute_13
# Graph fragment:
#   %arg47_1 : Tensor "f32[160, 80, 2, 2][320, 4, 2, 1]cuda:0" = PlaceHolder[target=arg47_1]
#   %convolution_11 : Tensor "f32[1, 80, 28, 28][62720, 1, 2240, 80]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_15, %arg36_1, %arg37_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 80), kwargs = {})
#   %permute_10 : Tensor "f32[1, 28, 28, 80][62720, 2240, 80, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%convolution_11, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_5 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_10, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_5 : Tensor "f32[1, 28, 28, 80][62720, 2240, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_10, %getitem_11), kwargs = {})
#   %add_16 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_10, 1e-06), kwargs = {})
#   %rsqrt_5 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_16,), kwargs = {})
#   %mul_22 : Tensor "f32[1, 28, 28, 80][62720, 2240, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_5, %rsqrt_5), kwargs = {})
#   %mul_23 : Tensor "f32[1, 28, 28, 80][62720, 2240, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_22, %arg38_1), kwargs = {})
#   %add_17 : Tensor "f32[1, 28, 28, 80][62720, 2240, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_23, %arg39_1), kwargs = {})
#   %permute_11 : Tensor "f32[1, 80, 28, 28][62720, 1, 2240, 80]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_17, [0, 3, 1, 2]), kwargs = {})
#   %convolution_12 : Tensor "f32[1, 320, 28, 28][250880, 1, 8960, 320]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_11, %arg40_1, %arg41_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %mul_24 : Tensor "f32[1, 320, 28, 28][250880, 1, 8960, 320]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_12, 0.5), kwargs = {})
#   %mul_25 : Tensor "f32[1, 320, 28, 28][250880, 1, 8960, 320]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_12, 0.7071067811865476), kwargs = {})
#   %erf_3 : Tensor "f32[1, 320, 28, 28][250880, 1, 8960, 320]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_25,), kwargs = {})
#   %add_18 : Tensor "f32[1, 320, 28, 28][250880, 1, 8960, 320]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_3, 1), kwargs = {})
#   %mul_26 : Tensor "f32[1, 320, 28, 28][250880, 1, 8960, 320]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_24, %add_18), kwargs = {})
#   %convolution_13 : Tensor "f32[1, 80, 28, 28][62720, 1, 2240, 80]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_26, %arg42_1, %arg43_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %view_3 : Tensor "f32[1, 80, 1, 1][80, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg44_1, [1, -1, 1, 1]), kwargs = {})
#   %mul_27 : Tensor "f32[1, 80, 28, 28][62720, 1, 2240, 80]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_13, %view_3), kwargs = {})
#   %add_19 : Tensor "f32[1, 80, 28, 28][62720, 1, 2240, 80]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_27, %add_15), kwargs = {})
#   %permute_12 : Tensor "f32[1, 28, 28, 80][62720, 2240, 80, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%add_19, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_6 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_12, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_6 : Tensor "f32[1, 28, 28, 80][62720, 2240, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_12, %getitem_13), kwargs = {})
#   %add_20 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_12, 1e-06), kwargs = {})
#   %rsqrt_6 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_20,), kwargs = {})
#   %mul_28 : Tensor "f32[1, 28, 28, 80][62720, 2240, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_6, %rsqrt_6), kwargs = {})
#   %mul_29 : Tensor "f32[1, 28, 28, 80][62720, 2240, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_28, %arg45_1), kwargs = {})
#   %add_21 : Tensor "f32[1, 28, 28, 80][62720, 2240, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_29, %arg46_1), kwargs = {})
#   %permute_13 : Tensor "f32[1, 80, 28, 28][62720, 1, 2240, 80]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_21, [0, 3, 1, 2]), kwargs = {})
#   %convolution_14 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_13, %arg47_1, %arg48_1, [2, 2], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf52
triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_13 = async_compile.triton('triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_13', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 16384, 'x': 4}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_13', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 409600, 'x': 102400}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_13(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 12800
    xnumel = 4
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = xindex
    y3 = yindex
    y0 = (yindex % 80)
    y1 = yindex // 80
    tmp0 = tl.load(in_ptr0 + (x2 + 4*y3), xmask & ymask)
    tl.store(out_ptr0 + (y0 + 80*x2 + 320*y1), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/dm/cdm2jy2fl3eusqcigbafo5szrcl7q6kift7ys4yokvwuid7xrqmw.py
# Topologically Sorted Source Nodes: [x_39, x_40, x_41, x_42, x_43, x_44, x_46, reshape_3, x_48, x_49, x_50, x_51, x_52, input_3], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu, aten.view, aten.mul, aten.add]
# Source node to ATen node mapping:
#   input_3 => convolution_14
#   reshape_3 => view_3
#   x_39 => convolution_11
#   x_40 => permute_10
#   x_41 => add_16, add_17, mul_22, mul_23, rsqrt_5, sub_5, var_mean_5
#   x_42 => permute_11
#   x_43 => convolution_12
#   x_44 => add_18, erf_3, mul_24, mul_25, mul_26
#   x_46 => convolution_13
#   x_48 => mul_27
#   x_49 => add_19
#   x_50 => permute_12
#   x_51 => add_20, add_21, mul_28, mul_29, rsqrt_6, sub_6, var_mean_6
#   x_52 => permute_13
# Graph fragment:
#   %buf53 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0" = PlaceHolder[target=buf53]
#   %arg48_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg48_1]
#   %convolution_11 : Tensor "f32[1, 80, 28, 28][62720, 1, 2240, 80]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_15, %arg36_1, %arg37_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 80), kwargs = {})
#   %permute_10 : Tensor "f32[1, 28, 28, 80][62720, 2240, 80, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%convolution_11, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_5 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_10, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_5 : Tensor "f32[1, 28, 28, 80][62720, 2240, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_10, %getitem_11), kwargs = {})
#   %add_16 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_10, 1e-06), kwargs = {})
#   %rsqrt_5 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_16,), kwargs = {})
#   %mul_22 : Tensor "f32[1, 28, 28, 80][62720, 2240, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_5, %rsqrt_5), kwargs = {})
#   %mul_23 : Tensor "f32[1, 28, 28, 80][62720, 2240, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_22, %arg38_1), kwargs = {})
#   %add_17 : Tensor "f32[1, 28, 28, 80][62720, 2240, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_23, %arg39_1), kwargs = {})
#   %permute_11 : Tensor "f32[1, 80, 28, 28][62720, 1, 2240, 80]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_17, [0, 3, 1, 2]), kwargs = {})
#   %convolution_12 : Tensor "f32[1, 320, 28, 28][250880, 1, 8960, 320]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_11, %arg40_1, %arg41_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %mul_24 : Tensor "f32[1, 320, 28, 28][250880, 1, 8960, 320]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_12, 0.5), kwargs = {})
#   %mul_25 : Tensor "f32[1, 320, 28, 28][250880, 1, 8960, 320]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_12, 0.7071067811865476), kwargs = {})
#   %erf_3 : Tensor "f32[1, 320, 28, 28][250880, 1, 8960, 320]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_25,), kwargs = {})
#   %add_18 : Tensor "f32[1, 320, 28, 28][250880, 1, 8960, 320]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_3, 1), kwargs = {})
#   %mul_26 : Tensor "f32[1, 320, 28, 28][250880, 1, 8960, 320]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_24, %add_18), kwargs = {})
#   %convolution_13 : Tensor "f32[1, 80, 28, 28][62720, 1, 2240, 80]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_26, %arg42_1, %arg43_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %view_3 : Tensor "f32[1, 80, 1, 1][80, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg44_1, [1, -1, 1, 1]), kwargs = {})
#   %mul_27 : Tensor "f32[1, 80, 28, 28][62720, 1, 2240, 80]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_13, %view_3), kwargs = {})
#   %add_19 : Tensor "f32[1, 80, 28, 28][62720, 1, 2240, 80]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_27, %add_15), kwargs = {})
#   %permute_12 : Tensor "f32[1, 28, 28, 80][62720, 2240, 80, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%add_19, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_6 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_12, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_6 : Tensor "f32[1, 28, 28, 80][62720, 2240, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_12, %getitem_13), kwargs = {})
#   %add_20 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_12, 1e-06), kwargs = {})
#   %rsqrt_6 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_20,), kwargs = {})
#   %mul_28 : Tensor "f32[1, 28, 28, 80][62720, 2240, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_6, %rsqrt_6), kwargs = {})
#   %mul_29 : Tensor "f32[1, 28, 28, 80][62720, 2240, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_28, %arg45_1), kwargs = {})
#   %add_21 : Tensor "f32[1, 28, 28, 80][62720, 2240, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_29, %arg46_1), kwargs = {})
#   %permute_13 : Tensor "f32[1, 80, 28, 28][62720, 1, 2240, 80]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_21, [0, 3, 1, 2]), kwargs = {})
#   %convolution_14 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_13, %arg47_1, %arg48_1, [2, 2], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %convolution_14
triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_14 = async_compile.triton('triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_14', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_14', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 376960}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_14(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 31360
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 160)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tl.store(in_out_ptr0 + (x2), tmp2, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ti/ctik756yn4gn4keohuzync4sqiiycuqubt63e5ykmhlnyqf3or43.py
# Topologically Sorted Source Nodes: [x_53, x_54, x_55], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
# Source node to ATen node mapping:
#   x_53 => convolution_15
#   x_54 => permute_14
#   x_55 => add_22, add_23, mul_30, mul_31, rsqrt_7, sub_7, var_mean_7
# Graph fragment:
#   %buf55 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0" = PlaceHolder[target=buf55]
#   %arg50_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg50_1]
#   %getitem_15 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 196]cuda:0" = PlaceHolder[target=getitem_15]
#   %buf57 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 196]cuda:0" = PlaceHolder[target=buf57]
#   %arg51_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg51_1]
#   %arg52_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg52_1]
#   %convolution_15 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%convolution_14, %arg49_1, %arg50_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 160), kwargs = {})
#   %permute_14 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%convolution_15, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_7 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_14, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_7 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_14, %getitem_15), kwargs = {})
#   %add_22 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_14, 1e-06), kwargs = {})
#   %rsqrt_7 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_22,), kwargs = {})
#   %mul_30 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_7, %rsqrt_7), kwargs = {})
#   %mul_31 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_30, %arg51_1), kwargs = {})
#   %add_23 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_31, %arg52_1), kwargs = {})
#   return %getitem_15,%buf57,%add_23
triton_per_fused_convolution_native_layer_norm_permute_15 = async_compile.triton('triton_per_fused_convolution_native_layer_norm_permute_15', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_convolution_native_layer_norm_permute_15', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 378240}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_convolution_native_layer_norm_permute_15(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 196
    r0_numel = 160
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
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 160*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp25 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp27 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp6 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
    tmp8 = tl.where(r0_mask & xmask, tmp6, 0)
    tmp9 = tl.sum(tmp8, 1)[:, None].to(tl.float32)
    tmp10 = (tl.full([1, 1], 160, tl.int32)).to(tl.float32)
    tmp11 = (tmp9 / tmp10)
    tmp12 = tmp3 - tmp11
    tmp13 = tmp12 * tmp12
    tmp14 = tl.broadcast_to(tmp13, [XBLOCK, R0_BLOCK])
    tmp16 = tl.where(r0_mask & xmask, tmp14, 0)
    tmp17 = tl.sum(tmp16, 1)[:, None].to(tl.float32)
    tmp18 = tmp2 - tmp11
    tmp19 = tl.full([1, 1], 160.0, tl.float32)
    tmp20 = (tmp17 / tmp19)
    tmp21 = tl.full([1, 1], 1e-06, tl.float32)
    tmp22 = tmp20 + tmp21
    tmp23 = libdevice.rsqrt(tmp22)
    tmp24 = tmp18 * tmp23
    tmp26 = tmp24 * tmp25
    tmp28 = tmp26 + tmp27
    tl.store(in_out_ptr0 + (r0_1 + 160*x0), tmp28, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/rg/crgjqfhs6kt4hv4uojng2qck7ui24gspqw7lvduzu5cofmj6jdt7.py
# Topologically Sorted Source Nodes: [x_53, x_54, x_55, x_56, x_57, x_58], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu]
# Source node to ATen node mapping:
#   x_53 => convolution_15
#   x_54 => permute_14
#   x_55 => add_22, add_23, mul_30, mul_31, rsqrt_7, sub_7, var_mean_7
#   x_56 => permute_15
#   x_57 => convolution_16
#   x_58 => add_24, erf_4, mul_32, mul_33, mul_34
# Graph fragment:
#   %buf60 : Tensor "f32[1, 640, 14, 14][125440, 196, 14, 1]cuda:0" = PlaceHolder[target=buf60]
#   %arg54_1 : Tensor "f32[640][1]cuda:0" = PlaceHolder[target=arg54_1]
#   %convolution_15 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%convolution_14, %arg49_1, %arg50_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 160), kwargs = {})
#   %permute_14 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%convolution_15, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_7 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_14, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_7 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_14, %getitem_15), kwargs = {})
#   %add_22 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_14, 1e-06), kwargs = {})
#   %rsqrt_7 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_22,), kwargs = {})
#   %mul_30 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_7, %rsqrt_7), kwargs = {})
#   %mul_31 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_30, %arg51_1), kwargs = {})
#   %add_23 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_31, %arg52_1), kwargs = {})
#   %permute_15 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_23, [0, 3, 1, 2]), kwargs = {})
#   %convolution_16 : Tensor "f32[1, 640, 14, 14][125440, 1, 8960, 640]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_15, %arg53_1, %arg54_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %mul_32 : Tensor "f32[1, 640, 14, 14][125440, 1, 8960, 640]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_16, 0.5), kwargs = {})
#   %mul_33 : Tensor "f32[1, 640, 14, 14][125440, 1, 8960, 640]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_16, 0.7071067811865476), kwargs = {})
#   %erf_4 : Tensor "f32[1, 640, 14, 14][125440, 1, 8960, 640]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_33,), kwargs = {})
#   %add_24 : Tensor "f32[1, 640, 14, 14][125440, 1, 8960, 640]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_4, 1), kwargs = {})
#   %mul_34 : Tensor "f32[1, 640, 14, 14][125440, 1, 8960, 640]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_32, %add_24), kwargs = {})
#   return %mul_34
triton_poi_fused_convolution_gelu_native_layer_norm_permute_16 = async_compile.triton('triton_poi_fused_convolution_gelu_native_layer_norm_permute_16', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 1024, 'x': 256}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_convolution_gelu_native_layer_norm_permute_16', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 1003520, 'x': 504320}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_gelu_native_layer_norm_permute_16(in_ptr0, in_ptr1, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 640
    xnumel = 196
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (x1 + 196*y0), xmask & ymask)
    tmp1 = tl.load(in_ptr1 + (y0), ymask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1, 1], 0.5, tl.float32)
    tmp4 = tmp2 * tmp3
    tmp5 = tl.full([1, 1], 0.7071067811865476, tl.float32)
    tmp6 = tmp2 * tmp5
    tmp7 = libdevice.erf(tmp6)
    tmp8 = tl.full([1, 1], 1.0, tl.float32)
    tmp9 = tmp7 + tmp8
    tmp10 = tmp4 * tmp9
    tl.store(out_ptr0 + (y0 + 640*x1), tmp10, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/qh/cqh63z5gmjktdpdzuz3wde54obilukk64scxwk33jxrzvvt7zxk6.py
# Topologically Sorted Source Nodes: [x_53, x_54, x_55, x_56, x_57, x_58, x_60, reshape_4, x_62, x_63], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu, aten.view, aten.mul, aten.add]
# Source node to ATen node mapping:
#   reshape_4 => view_4
#   x_53 => convolution_15
#   x_54 => permute_14
#   x_55 => add_22, add_23, mul_30, mul_31, rsqrt_7, sub_7, var_mean_7
#   x_56 => permute_15
#   x_57 => convolution_16
#   x_58 => add_24, erf_4, mul_32, mul_33, mul_34
#   x_60 => convolution_17
#   x_62 => mul_35
#   x_63 => add_25
# Graph fragment:
#   %buf62 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0" = PlaceHolder[target=buf62]
#   %arg56_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg56_1]
#   %arg57_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg57_1]
#   %convolution_14 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0" = PlaceHolder[target=convolution_14]
#   %convolution_15 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%convolution_14, %arg49_1, %arg50_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 160), kwargs = {})
#   %permute_14 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%convolution_15, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_7 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_14, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_7 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_14, %getitem_15), kwargs = {})
#   %add_22 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_14, 1e-06), kwargs = {})
#   %rsqrt_7 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_22,), kwargs = {})
#   %mul_30 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_7, %rsqrt_7), kwargs = {})
#   %mul_31 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_30, %arg51_1), kwargs = {})
#   %add_23 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_31, %arg52_1), kwargs = {})
#   %permute_15 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_23, [0, 3, 1, 2]), kwargs = {})
#   %convolution_16 : Tensor "f32[1, 640, 14, 14][125440, 1, 8960, 640]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_15, %arg53_1, %arg54_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %mul_32 : Tensor "f32[1, 640, 14, 14][125440, 1, 8960, 640]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_16, 0.5), kwargs = {})
#   %mul_33 : Tensor "f32[1, 640, 14, 14][125440, 1, 8960, 640]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_16, 0.7071067811865476), kwargs = {})
#   %erf_4 : Tensor "f32[1, 640, 14, 14][125440, 1, 8960, 640]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_33,), kwargs = {})
#   %add_24 : Tensor "f32[1, 640, 14, 14][125440, 1, 8960, 640]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_4, 1), kwargs = {})
#   %mul_34 : Tensor "f32[1, 640, 14, 14][125440, 1, 8960, 640]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_32, %add_24), kwargs = {})
#   %convolution_17 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_34, %arg55_1, %arg56_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %view_4 : Tensor "f32[1, 160, 1, 1][160, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg57_1, [1, -1, 1, 1]), kwargs = {})
#   %mul_35 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_17, %view_4), kwargs = {})
#   %add_25 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_35, %convolution_14), kwargs = {})
#   return %add_25
triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_17 = async_compile.triton('triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_17', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_17', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 503040}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_17(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 31360
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 160)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr2 + (x2), xmask)
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 * tmp3
    tmp6 = tmp4 + tmp5
    tl.store(in_out_ptr0 + (x2), tmp6, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/vc/cvcaxrd7ddwz2idqeafwxjjkelphpibodasztvnzvjshocqs766b.py
# Topologically Sorted Source Nodes: [x_108, x_109, x_110, x_111, x_112, x_113, x_115, reshape_9, x_117, x_118, x_119, x_120], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu, aten.view, aten.mul, aten.add]
# Source node to ATen node mapping:
#   reshape_9 => view_9
#   x_108 => convolution_30
#   x_109 => permute_24
#   x_110 => add_42, add_43, mul_60, mul_61, rsqrt_12, sub_12, var_mean_12
#   x_111 => permute_25
#   x_112 => convolution_31
#   x_113 => add_44, erf_9, mul_62, mul_63, mul_64
#   x_115 => convolution_32
#   x_117 => mul_65
#   x_118 => add_45
#   x_119 => permute_26
#   x_120 => add_46, add_47, mul_66, mul_67, rsqrt_13, sub_13, var_mean_13
# Graph fragment:
#   %buf107 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0" = PlaceHolder[target=buf107]
#   %arg101_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg101_1]
#   %arg102_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg102_1]
#   %add_41 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0" = PlaceHolder[target=add_41]
#   %getitem_27 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 196]cuda:0" = PlaceHolder[target=getitem_27]
#   %buf109 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 196]cuda:0" = PlaceHolder[target=buf109]
#   %arg103_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg103_1]
#   %arg104_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg104_1]
#   %convolution_30 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_41, %arg94_1, %arg95_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 160), kwargs = {})
#   %permute_24 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%convolution_30, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_12 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_24, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_12 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_24, %getitem_25), kwargs = {})
#   %add_42 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_24, 1e-06), kwargs = {})
#   %rsqrt_12 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_42,), kwargs = {})
#   %mul_60 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_12, %rsqrt_12), kwargs = {})
#   %mul_61 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_60, %arg96_1), kwargs = {})
#   %add_43 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_61, %arg97_1), kwargs = {})
#   %permute_25 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_43, [0, 3, 1, 2]), kwargs = {})
#   %convolution_31 : Tensor "f32[1, 640, 14, 14][125440, 1, 8960, 640]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_25, %arg98_1, %arg99_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %mul_62 : Tensor "f32[1, 640, 14, 14][125440, 1, 8960, 640]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_31, 0.5), kwargs = {})
#   %mul_63 : Tensor "f32[1, 640, 14, 14][125440, 1, 8960, 640]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_31, 0.7071067811865476), kwargs = {})
#   %erf_9 : Tensor "f32[1, 640, 14, 14][125440, 1, 8960, 640]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_63,), kwargs = {})
#   %add_44 : Tensor "f32[1, 640, 14, 14][125440, 1, 8960, 640]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_9, 1), kwargs = {})
#   %mul_64 : Tensor "f32[1, 640, 14, 14][125440, 1, 8960, 640]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_62, %add_44), kwargs = {})
#   %convolution_32 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_64, %arg100_1, %arg101_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %view_9 : Tensor "f32[1, 160, 1, 1][160, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg102_1, [1, -1, 1, 1]), kwargs = {})
#   %mul_65 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_32, %view_9), kwargs = {})
#   %add_45 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_65, %add_41), kwargs = {})
#   %permute_26 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%add_45, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_13 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_26, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_13 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_26, %getitem_27), kwargs = {})
#   %add_46 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_26, 1e-06), kwargs = {})
#   %rsqrt_13 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_46,), kwargs = {})
#   %mul_66 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_13, %rsqrt_13), kwargs = {})
#   %mul_67 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_66, %arg103_1), kwargs = {})
#   %add_47 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_67, %arg104_1), kwargs = {})
#   return %getitem_27,%buf109,%add_47
triton_per_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_18 = async_compile.triton('triton_per_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_18', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_18', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 504320}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_18(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 196
    r0_numel = 160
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
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 160*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp5 = tl.load(in_ptr2 + (r0_1 + 160*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp29 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp31 = tl.load(in_ptr4 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 * tmp3
    tmp6 = tmp4 + tmp5
    tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
    tmp9 = tl.where(r0_mask & xmask, tmp7, 0)
    tmp10 = tl.broadcast_to(tmp7, [XBLOCK, R0_BLOCK])
    tmp12 = tl.where(r0_mask & xmask, tmp10, 0)
    tmp13 = tl.sum(tmp12, 1)[:, None].to(tl.float32)
    tmp14 = (tl.full([1, 1], 160, tl.int32)).to(tl.float32)
    tmp15 = (tmp13 / tmp14)
    tmp16 = tmp7 - tmp15
    tmp17 = tmp16 * tmp16
    tmp18 = tl.broadcast_to(tmp17, [XBLOCK, R0_BLOCK])
    tmp20 = tl.where(r0_mask & xmask, tmp18, 0)
    tmp21 = tl.sum(tmp20, 1)[:, None].to(tl.float32)
    tmp22 = tmp6 - tmp15
    tmp23 = tl.full([1, 1], 160.0, tl.float32)
    tmp24 = (tmp21 / tmp23)
    tmp25 = tl.full([1, 1], 1e-06, tl.float32)
    tmp26 = tmp24 + tmp25
    tmp27 = libdevice.rsqrt(tmp26)
    tmp28 = tmp22 * tmp27
    tmp30 = tmp28 * tmp29
    tmp32 = tmp30 + tmp31
    tl.store(in_out_ptr0 + (r0_1 + 160*x0), tmp32, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/54/c54hczni34wmca2qungq5g5bsqd5ypgfa72urxhnnng6bitkszey.py
# Topologically Sorted Source Nodes: [x_108, x_109, x_110, x_111, x_112, x_113, x_115, reshape_9, x_117, x_118, x_119, x_120, x_121, input_4], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu, aten.view, aten.mul, aten.add]
# Source node to ATen node mapping:
#   input_4 => convolution_33
#   reshape_9 => view_9
#   x_108 => convolution_30
#   x_109 => permute_24
#   x_110 => add_42, add_43, mul_60, mul_61, rsqrt_12, sub_12, var_mean_12
#   x_111 => permute_25
#   x_112 => convolution_31
#   x_113 => add_44, erf_9, mul_62, mul_63, mul_64
#   x_115 => convolution_32
#   x_117 => mul_65
#   x_118 => add_45
#   x_119 => permute_26
#   x_120 => add_46, add_47, mul_66, mul_67, rsqrt_13, sub_13, var_mean_13
#   x_121 => permute_27
# Graph fragment:
#   %arg105_1 : Tensor "f32[320, 160, 2, 2][640, 4, 2, 1]cuda:0" = PlaceHolder[target=arg105_1]
#   %convolution_30 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_41, %arg94_1, %arg95_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 160), kwargs = {})
#   %permute_24 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%convolution_30, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_12 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_24, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_12 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_24, %getitem_25), kwargs = {})
#   %add_42 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_24, 1e-06), kwargs = {})
#   %rsqrt_12 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_42,), kwargs = {})
#   %mul_60 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_12, %rsqrt_12), kwargs = {})
#   %mul_61 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_60, %arg96_1), kwargs = {})
#   %add_43 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_61, %arg97_1), kwargs = {})
#   %permute_25 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_43, [0, 3, 1, 2]), kwargs = {})
#   %convolution_31 : Tensor "f32[1, 640, 14, 14][125440, 1, 8960, 640]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_25, %arg98_1, %arg99_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %mul_62 : Tensor "f32[1, 640, 14, 14][125440, 1, 8960, 640]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_31, 0.5), kwargs = {})
#   %mul_63 : Tensor "f32[1, 640, 14, 14][125440, 1, 8960, 640]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_31, 0.7071067811865476), kwargs = {})
#   %erf_9 : Tensor "f32[1, 640, 14, 14][125440, 1, 8960, 640]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_63,), kwargs = {})
#   %add_44 : Tensor "f32[1, 640, 14, 14][125440, 1, 8960, 640]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_9, 1), kwargs = {})
#   %mul_64 : Tensor "f32[1, 640, 14, 14][125440, 1, 8960, 640]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_62, %add_44), kwargs = {})
#   %convolution_32 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_64, %arg100_1, %arg101_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %view_9 : Tensor "f32[1, 160, 1, 1][160, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg102_1, [1, -1, 1, 1]), kwargs = {})
#   %mul_65 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_32, %view_9), kwargs = {})
#   %add_45 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_65, %add_41), kwargs = {})
#   %permute_26 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%add_45, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_13 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_26, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_13 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_26, %getitem_27), kwargs = {})
#   %add_46 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_26, 1e-06), kwargs = {})
#   %rsqrt_13 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_46,), kwargs = {})
#   %mul_66 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_13, %rsqrt_13), kwargs = {})
#   %mul_67 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_66, %arg103_1), kwargs = {})
#   %add_47 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_67, %arg104_1), kwargs = {})
#   %permute_27 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_47, [0, 3, 1, 2]), kwargs = {})
#   %convolution_33 : Tensor "f32[1, 320, 7, 7][15680, 1, 2240, 320]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_27, %arg105_1, %arg106_1, [2, 2], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf112
triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_19 = async_compile.triton('triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_19', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 65536, 'x': 4}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_19', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 1638400, 'x': 409600}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_19(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 51200
    xnumel = 4
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = tl.full([YBLOCK], True, tl.int1)[:, None]
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = xindex
    y3 = yindex
    y0 = (yindex % 160)
    y1 = yindex // 160
    tmp0 = tl.load(in_ptr0 + (x2 + 4*y3), xmask)
    tl.store(out_ptr0 + (y0 + 160*x2 + 640*y1), tmp0, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/k3/ck3lazuw5lt5gfwcsd4cxjb74xkothilv4kwf2pgwdswuyd7vmhj.py
# Topologically Sorted Source Nodes: [x_108, x_109, x_110, x_111, x_112, x_113, x_115, reshape_9, x_117, x_118, x_119, x_120, x_121, input_4], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu, aten.view, aten.mul, aten.add]
# Source node to ATen node mapping:
#   input_4 => convolution_33
#   reshape_9 => view_9
#   x_108 => convolution_30
#   x_109 => permute_24
#   x_110 => add_42, add_43, mul_60, mul_61, rsqrt_12, sub_12, var_mean_12
#   x_111 => permute_25
#   x_112 => convolution_31
#   x_113 => add_44, erf_9, mul_62, mul_63, mul_64
#   x_115 => convolution_32
#   x_117 => mul_65
#   x_118 => add_45
#   x_119 => permute_26
#   x_120 => add_46, add_47, mul_66, mul_67, rsqrt_13, sub_13, var_mean_13
#   x_121 => permute_27
# Graph fragment:
#   %buf113 : Tensor "f32[1, 320, 7, 7][15680, 1, 2240, 320]cuda:0" = PlaceHolder[target=buf113]
#   %arg106_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg106_1]
#   %convolution_30 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_41, %arg94_1, %arg95_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 160), kwargs = {})
#   %permute_24 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%convolution_30, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_12 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_24, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_12 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_24, %getitem_25), kwargs = {})
#   %add_42 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_24, 1e-06), kwargs = {})
#   %rsqrt_12 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_42,), kwargs = {})
#   %mul_60 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_12, %rsqrt_12), kwargs = {})
#   %mul_61 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_60, %arg96_1), kwargs = {})
#   %add_43 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_61, %arg97_1), kwargs = {})
#   %permute_25 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_43, [0, 3, 1, 2]), kwargs = {})
#   %convolution_31 : Tensor "f32[1, 640, 14, 14][125440, 1, 8960, 640]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_25, %arg98_1, %arg99_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %mul_62 : Tensor "f32[1, 640, 14, 14][125440, 1, 8960, 640]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_31, 0.5), kwargs = {})
#   %mul_63 : Tensor "f32[1, 640, 14, 14][125440, 1, 8960, 640]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_31, 0.7071067811865476), kwargs = {})
#   %erf_9 : Tensor "f32[1, 640, 14, 14][125440, 1, 8960, 640]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_63,), kwargs = {})
#   %add_44 : Tensor "f32[1, 640, 14, 14][125440, 1, 8960, 640]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_9, 1), kwargs = {})
#   %mul_64 : Tensor "f32[1, 640, 14, 14][125440, 1, 8960, 640]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_62, %add_44), kwargs = {})
#   %convolution_32 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_64, %arg100_1, %arg101_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %view_9 : Tensor "f32[1, 160, 1, 1][160, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg102_1, [1, -1, 1, 1]), kwargs = {})
#   %mul_65 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_32, %view_9), kwargs = {})
#   %add_45 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_65, %add_41), kwargs = {})
#   %permute_26 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%add_45, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_13 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_26, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_13 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_26, %getitem_27), kwargs = {})
#   %add_46 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_26, 1e-06), kwargs = {})
#   %rsqrt_13 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_46,), kwargs = {})
#   %mul_66 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_13, %rsqrt_13), kwargs = {})
#   %mul_67 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_66, %arg103_1), kwargs = {})
#   %add_47 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_67, %arg104_1), kwargs = {})
#   %permute_27 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_47, [0, 3, 1, 2]), kwargs = {})
#   %convolution_33 : Tensor "f32[1, 320, 7, 7][15680, 1, 2240, 320]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_27, %arg105_1, %arg106_1, [2, 2], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %convolution_33
triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_20 = async_compile.triton('triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_20', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_20', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 189440}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_20(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 15680
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 320)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tl.store(in_out_ptr0 + (x2), tmp2, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/33/c33xaq35fteoxf7avoj2rxxf4j7wl24dvd5iqxoi4gfjcxthz7jl.py
# Topologically Sorted Source Nodes: [x_122, x_123, x_124], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
# Source node to ATen node mapping:
#   x_122 => convolution_34
#   x_123 => permute_28
#   x_124 => add_48, add_49, mul_68, mul_69, rsqrt_14, sub_14, var_mean_14
# Graph fragment:
#   %buf115 : Tensor "f32[1, 320, 7, 7][15680, 1, 2240, 320]cuda:0" = PlaceHolder[target=buf115]
#   %arg108_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg108_1]
#   %getitem_29 : Tensor "f32[1, 7, 7, 1][49, 7, 1, 49]cuda:0" = PlaceHolder[target=getitem_29]
#   %buf117 : Tensor "f32[1, 7, 7, 1][49, 7, 1, 49]cuda:0" = PlaceHolder[target=buf117]
#   %arg109_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg109_1]
#   %arg110_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg110_1]
#   %convolution_34 : Tensor "f32[1, 320, 7, 7][15680, 1, 2240, 320]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%convolution_33, %arg107_1, %arg108_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 320), kwargs = {})
#   %permute_28 : Tensor "f32[1, 7, 7, 320][15680, 2240, 320, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%convolution_34, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_14 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_28, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_14 : Tensor "f32[1, 7, 7, 320][15680, 2240, 320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_28, %getitem_29), kwargs = {})
#   %add_48 : Tensor "f32[1, 7, 7, 1][49, 7, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_28, 1e-06), kwargs = {})
#   %rsqrt_14 : Tensor "f32[1, 7, 7, 1][49, 7, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_48,), kwargs = {})
#   %mul_68 : Tensor "f32[1, 7, 7, 320][15680, 2240, 320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_14, %rsqrt_14), kwargs = {})
#   %mul_69 : Tensor "f32[1, 7, 7, 320][15680, 2240, 320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_68, %arg109_1), kwargs = {})
#   %add_49 : Tensor "f32[1, 7, 7, 320][15680, 2240, 320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_69, %arg110_1), kwargs = {})
#   return %getitem_29,%buf117,%add_49
triton_per_fused_convolution_native_layer_norm_permute_21 = async_compile.triton('triton_per_fused_convolution_native_layer_norm_permute_21', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_convolution_native_layer_norm_permute_21', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 192000}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_convolution_native_layer_norm_permute_21(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 49
    r0_numel = 320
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
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 320*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp25 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp27 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp6 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
    tmp8 = tl.where(r0_mask & xmask, tmp6, 0)
    tmp9 = tl.sum(tmp8, 1)[:, None].to(tl.float32)
    tmp10 = (tl.full([1, 1], 320, tl.int32)).to(tl.float32)
    tmp11 = (tmp9 / tmp10)
    tmp12 = tmp3 - tmp11
    tmp13 = tmp12 * tmp12
    tmp14 = tl.broadcast_to(tmp13, [XBLOCK, R0_BLOCK])
    tmp16 = tl.where(r0_mask & xmask, tmp14, 0)
    tmp17 = tl.sum(tmp16, 1)[:, None].to(tl.float32)
    tmp18 = tmp2 - tmp11
    tmp19 = tl.full([1, 1], 320.0, tl.float32)
    tmp20 = (tmp17 / tmp19)
    tmp21 = tl.full([1, 1], 1e-06, tl.float32)
    tmp22 = tmp20 + tmp21
    tmp23 = libdevice.rsqrt(tmp22)
    tmp24 = tmp18 * tmp23
    tmp26 = tmp24 * tmp25
    tmp28 = tmp26 + tmp27
    tl.store(in_out_ptr0 + (r0_1 + 320*x0), tmp28, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/e5/ce5dealormqzwzv4wmbkbgqdr6llmzusyafaze5ahpr3jkcqctq4.py
# Topologically Sorted Source Nodes: [x_122, x_123, x_124, x_125, x_126, x_127], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu]
# Source node to ATen node mapping:
#   x_122 => convolution_34
#   x_123 => permute_28
#   x_124 => add_48, add_49, mul_68, mul_69, rsqrt_14, sub_14, var_mean_14
#   x_125 => permute_29
#   x_126 => convolution_35
#   x_127 => add_50, erf_10, mul_70, mul_71, mul_72
# Graph fragment:
#   %buf120 : Tensor "f32[1, 1280, 7, 7][62720, 49, 7, 1]cuda:0" = PlaceHolder[target=buf120]
#   %arg112_1 : Tensor "f32[1280][1]cuda:0" = PlaceHolder[target=arg112_1]
#   %convolution_34 : Tensor "f32[1, 320, 7, 7][15680, 1, 2240, 320]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%convolution_33, %arg107_1, %arg108_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 320), kwargs = {})
#   %permute_28 : Tensor "f32[1, 7, 7, 320][15680, 2240, 320, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%convolution_34, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_14 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_28, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_14 : Tensor "f32[1, 7, 7, 320][15680, 2240, 320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_28, %getitem_29), kwargs = {})
#   %add_48 : Tensor "f32[1, 7, 7, 1][49, 7, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_28, 1e-06), kwargs = {})
#   %rsqrt_14 : Tensor "f32[1, 7, 7, 1][49, 7, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_48,), kwargs = {})
#   %mul_68 : Tensor "f32[1, 7, 7, 320][15680, 2240, 320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_14, %rsqrt_14), kwargs = {})
#   %mul_69 : Tensor "f32[1, 7, 7, 320][15680, 2240, 320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_68, %arg109_1), kwargs = {})
#   %add_49 : Tensor "f32[1, 7, 7, 320][15680, 2240, 320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_69, %arg110_1), kwargs = {})
#   %permute_29 : Tensor "f32[1, 320, 7, 7][15680, 1, 2240, 320]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_49, [0, 3, 1, 2]), kwargs = {})
#   %convolution_35 : Tensor "f32[1, 1280, 7, 7][62720, 1, 8960, 1280]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_29, %arg111_1, %arg112_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %mul_70 : Tensor "f32[1, 1280, 7, 7][62720, 1, 8960, 1280]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_35, 0.5), kwargs = {})
#   %mul_71 : Tensor "f32[1, 1280, 7, 7][62720, 1, 8960, 1280]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_35, 0.7071067811865476), kwargs = {})
#   %erf_10 : Tensor "f32[1, 1280, 7, 7][62720, 1, 8960, 1280]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_71,), kwargs = {})
#   %add_50 : Tensor "f32[1, 1280, 7, 7][62720, 1, 8960, 1280]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_10, 1), kwargs = {})
#   %mul_72 : Tensor "f32[1, 1280, 7, 7][62720, 1, 8960, 1280]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_70, %add_50), kwargs = {})
#   return %mul_72
triton_poi_fused_convolution_gelu_native_layer_norm_permute_22 = async_compile.triton('triton_poi_fused_convolution_gelu_native_layer_norm_permute_22', '''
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
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_convolution_gelu_native_layer_norm_permute_22', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 501760, 'x': 256000}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_gelu_native_layer_norm_permute_22(in_ptr0, in_ptr1, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 1280
    xnumel = 49
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (x1 + 49*y0), xmask & ymask)
    tmp1 = tl.load(in_ptr1 + (y0), ymask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1, 1], 0.5, tl.float32)
    tmp4 = tmp2 * tmp3
    tmp5 = tl.full([1, 1], 0.7071067811865476, tl.float32)
    tmp6 = tmp2 * tmp5
    tmp7 = libdevice.erf(tmp6)
    tmp8 = tl.full([1, 1], 1.0, tl.float32)
    tmp9 = tmp7 + tmp8
    tmp10 = tmp4 * tmp9
    tl.store(out_ptr0 + (y0 + 1280*x1), tmp10, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/3p/c3px6blsqgv7nehkfnpptussjodntefs3yjzwucntgej3iqrn4ph.py
# Topologically Sorted Source Nodes: [x_122, x_123, x_124, x_125, x_126, x_127, x_129, reshape_10, x_131, x_132], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu, aten.view, aten.mul, aten.add]
# Source node to ATen node mapping:
#   reshape_10 => view_10
#   x_122 => convolution_34
#   x_123 => permute_28
#   x_124 => add_48, add_49, mul_68, mul_69, rsqrt_14, sub_14, var_mean_14
#   x_125 => permute_29
#   x_126 => convolution_35
#   x_127 => add_50, erf_10, mul_70, mul_71, mul_72
#   x_129 => convolution_36
#   x_131 => mul_73
#   x_132 => add_51
# Graph fragment:
#   %buf122 : Tensor "f32[1, 320, 7, 7][15680, 1, 2240, 320]cuda:0" = PlaceHolder[target=buf122]
#   %arg114_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg114_1]
#   %arg115_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg115_1]
#   %convolution_33 : Tensor "f32[1, 320, 7, 7][15680, 1, 2240, 320]cuda:0" = PlaceHolder[target=convolution_33]
#   %convolution_34 : Tensor "f32[1, 320, 7, 7][15680, 1, 2240, 320]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%convolution_33, %arg107_1, %arg108_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 320), kwargs = {})
#   %permute_28 : Tensor "f32[1, 7, 7, 320][15680, 2240, 320, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%convolution_34, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_14 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_28, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_14 : Tensor "f32[1, 7, 7, 320][15680, 2240, 320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_28, %getitem_29), kwargs = {})
#   %add_48 : Tensor "f32[1, 7, 7, 1][49, 7, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_28, 1e-06), kwargs = {})
#   %rsqrt_14 : Tensor "f32[1, 7, 7, 1][49, 7, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_48,), kwargs = {})
#   %mul_68 : Tensor "f32[1, 7, 7, 320][15680, 2240, 320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_14, %rsqrt_14), kwargs = {})
#   %mul_69 : Tensor "f32[1, 7, 7, 320][15680, 2240, 320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_68, %arg109_1), kwargs = {})
#   %add_49 : Tensor "f32[1, 7, 7, 320][15680, 2240, 320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_69, %arg110_1), kwargs = {})
#   %permute_29 : Tensor "f32[1, 320, 7, 7][15680, 1, 2240, 320]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_49, [0, 3, 1, 2]), kwargs = {})
#   %convolution_35 : Tensor "f32[1, 1280, 7, 7][62720, 1, 8960, 1280]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_29, %arg111_1, %arg112_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %mul_70 : Tensor "f32[1, 1280, 7, 7][62720, 1, 8960, 1280]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_35, 0.5), kwargs = {})
#   %mul_71 : Tensor "f32[1, 1280, 7, 7][62720, 1, 8960, 1280]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_35, 0.7071067811865476), kwargs = {})
#   %erf_10 : Tensor "f32[1, 1280, 7, 7][62720, 1, 8960, 1280]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_71,), kwargs = {})
#   %add_50 : Tensor "f32[1, 1280, 7, 7][62720, 1, 8960, 1280]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_10, 1), kwargs = {})
#   %mul_72 : Tensor "f32[1, 1280, 7, 7][62720, 1, 8960, 1280]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_70, %add_50), kwargs = {})
#   %convolution_36 : Tensor "f32[1, 320, 7, 7][15680, 1, 2240, 320]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_72, %arg113_1, %arg114_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %view_10 : Tensor "f32[1, 320, 1, 1][320, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg115_1, [1, -1, 1, 1]), kwargs = {})
#   %mul_73 : Tensor "f32[1, 320, 7, 7][15680, 1, 2240, 320]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_36, %view_10), kwargs = {})
#   %add_51 : Tensor "f32[1, 320, 7, 7][15680, 1, 2240, 320]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_73, %convolution_33), kwargs = {})
#   return %add_51
triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_23 = async_compile.triton('triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_23', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_23', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 253440}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_23(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 15680
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 320)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr2 + (x2), xmask)
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 * tmp3
    tmp6 = tmp4 + tmp5
    tl.store(in_out_ptr0 + (x2), tmp6, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/z6/cz6tx3sbt4n55xgjntqsb26rf62t7wrlz4pns54pcygmlhtmp3kn.py
# Topologically Sorted Source Nodes: [x_133, x_134, x_135, x_136, x_137, x_138, x_140, reshape_11, x_142, x_143, x_144], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu, aten.view, aten.mul, aten.add, aten.mean]
# Source node to ATen node mapping:
#   reshape_11 => view_11
#   x_133 => convolution_37
#   x_134 => permute_30
#   x_135 => add_52, add_53, mul_74, mul_75, rsqrt_15, sub_15, var_mean_15
#   x_136 => permute_31
#   x_137 => convolution_38
#   x_138 => add_54, erf_11, mul_76, mul_77, mul_78
#   x_140 => convolution_39
#   x_142 => mul_79
#   x_143 => add_55
#   x_144 => mean
# Graph fragment:
#   %buf131 : Tensor "f32[1, 320, 7, 7][15680, 1, 2240, 320]cuda:0" = PlaceHolder[target=buf131]
#   %arg123_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg123_1]
#   %arg124_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg124_1]
#   %add_51 : Tensor "f32[1, 320, 7, 7][15680, 1, 2240, 320]cuda:0" = PlaceHolder[target=add_51]
#   %buf132 : Tensor "f32[1, 320, 1, 1][320, 1, 320, 320]cuda:0" = PlaceHolder[target=buf132]
#   %convolution_37 : Tensor "f32[1, 320, 7, 7][15680, 1, 2240, 320]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_51, %arg116_1, %arg117_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 320), kwargs = {})
#   %permute_30 : Tensor "f32[1, 7, 7, 320][15680, 2240, 320, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%convolution_37, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_15 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_30, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_15 : Tensor "f32[1, 7, 7, 320][15680, 2240, 320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_30, %getitem_31), kwargs = {})
#   %add_52 : Tensor "f32[1, 7, 7, 1][49, 7, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_30, 1e-06), kwargs = {})
#   %rsqrt_15 : Tensor "f32[1, 7, 7, 1][49, 7, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_52,), kwargs = {})
#   %mul_74 : Tensor "f32[1, 7, 7, 320][15680, 2240, 320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_15, %rsqrt_15), kwargs = {})
#   %mul_75 : Tensor "f32[1, 7, 7, 320][15680, 2240, 320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_74, %arg118_1), kwargs = {})
#   %add_53 : Tensor "f32[1, 7, 7, 320][15680, 2240, 320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_75, %arg119_1), kwargs = {})
#   %permute_31 : Tensor "f32[1, 320, 7, 7][15680, 1, 2240, 320]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_53, [0, 3, 1, 2]), kwargs = {})
#   %convolution_38 : Tensor "f32[1, 1280, 7, 7][62720, 1, 8960, 1280]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_31, %arg120_1, %arg121_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %mul_76 : Tensor "f32[1, 1280, 7, 7][62720, 1, 8960, 1280]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_38, 0.5), kwargs = {})
#   %mul_77 : Tensor "f32[1, 1280, 7, 7][62720, 1, 8960, 1280]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_38, 0.7071067811865476), kwargs = {})
#   %erf_11 : Tensor "f32[1, 1280, 7, 7][62720, 1, 8960, 1280]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_77,), kwargs = {})
#   %add_54 : Tensor "f32[1, 1280, 7, 7][62720, 1, 8960, 1280]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_11, 1), kwargs = {})
#   %mul_78 : Tensor "f32[1, 1280, 7, 7][62720, 1, 8960, 1280]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_76, %add_54), kwargs = {})
#   %convolution_39 : Tensor "f32[1, 320, 7, 7][15680, 1, 2240, 320]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_78, %arg122_1, %arg123_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %view_11 : Tensor "f32[1, 320, 1, 1][320, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg124_1, [1, -1, 1, 1]), kwargs = {})
#   %mul_79 : Tensor "f32[1, 320, 7, 7][15680, 1, 2240, 320]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convolution_39, %view_11), kwargs = {})
#   %add_55 : Tensor "f32[1, 320, 7, 7][15680, 1, 2240, 320]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_79, %add_51), kwargs = {})
#   %mean : Tensor "f32[1, 320, 1, 1][320, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%add_55, [-1, -2], True), kwargs = {})
#   return %buf132,%mean
triton_per_fused_add_convolution_gelu_mean_mul_native_layer_norm_permute_view_24 = async_compile.triton('triton_per_fused_add_convolution_gelu_mean_mul_native_layer_norm_permute_view_24', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 512, 'r0_': 64},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_convolution_gelu_mean_mul_native_layer_norm_permute_view_24', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 130560, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_convolution_gelu_mean_mul_native_layer_norm_permute_view_24(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 320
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
    tmp0 = tl.load(in_ptr0 + (x0 + 320*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr3 + (x0 + 320*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 * tmp3
    tmp6 = tmp4 + tmp5
    tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
    tmp9 = tl.where(r0_mask & xmask, tmp7, 0)
    tmp10 = tl.sum(tmp9, 1)[:, None].to(tl.float32)
    tmp11 = tl.full([1, 1], 49.0, tl.float32)
    tmp12 = (tmp10 / tmp11)
    tl.store(in_out_ptr0 + (x0), tmp12, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/5u/c5uqboqvcvvdhaurwl457bxxjscwjstjlsrrhu27dmik5ac7h6rj.py
# Topologically Sorted Source Nodes: [x_144, x_145, x_146], Original ATen: [aten.as_strided, aten.permute, aten.native_layer_norm]
# Source node to ATen node mapping:
#   x_144 => as_strided
#   x_145 => permute_32
#   x_146 => add_56, add_57, mul_80, mul_81, rsqrt_16, sub_16, var_mean_16
# Graph fragment:
#   %mean : Tensor "f32[1, 320, 1, 1][320, 1, 1, 1]cuda:0" = PlaceHolder[target=mean]
#   %getitem_33 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0" = PlaceHolder[target=getitem_33]
#   %buf135 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0" = PlaceHolder[target=buf135]
#   %arg125_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg125_1]
#   %arg126_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg126_1]
#   %as_strided : Tensor "f32[1, 320, 1, 1][320, 1, 320, 320]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.as_strided.default](args = (%mean, [1, 320, 1, 1], [320, 1, 320, 320]), kwargs = {})
#   %permute_32 : Tensor "f32[1, 1, 1, 320][320, 320, 320, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%as_strided, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_16 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_32, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_16 : Tensor "f32[1, 1, 1, 320][320, 320, 320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_32, %getitem_33), kwargs = {})
#   %add_56 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_32, 1e-06), kwargs = {})
#   %rsqrt_16 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_56,), kwargs = {})
#   %mul_80 : Tensor "f32[1, 1, 1, 320][320, 320, 320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_16, %rsqrt_16), kwargs = {})
#   %mul_81 : Tensor "f32[1, 1, 1, 320][320, 320, 320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_80, %arg125_1), kwargs = {})
#   %add_57 : Tensor "f32[1, 1, 1, 320][320, 320, 320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_81, %arg126_1), kwargs = {})
#   return %getitem_33,%buf135,%add_57
triton_per_fused_as_strided_native_layer_norm_permute_25 = async_compile.triton('triton_per_fused_as_strided_native_layer_norm_permute_25', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 1, 'r0_': 512},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'xnumel': 'constexpr', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_as_strided_native_layer_norm_permute_25', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'r0_': 6400}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_as_strided_native_layer_norm_permute_25(in_out_ptr0, in_ptr0, in_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1
    r0_numel = 320
    R0_BLOCK: tl.constexpr = 512
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK], True, tl.int1)[:, None]
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = r0_index < r0_numel
    roffset = r0_offset
    rindex = r0_index
    r0_0 = r0_index
    tmp0 = tl.load(in_out_ptr0 + (r0_0), r0_mask, eviction_policy='evict_first', other=0.0)
    tmp23 = tl.load(in_ptr0 + (r0_0), r0_mask, eviction_policy='evict_first', other=0.0)
    tmp25 = tl.load(in_ptr1 + (r0_0), r0_mask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask, tmp1, 0)
    tmp4 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp6 = tl.where(r0_mask, tmp4, 0)
    tmp7 = tl.sum(tmp6, 1)[:, None].to(tl.float32)
    tmp8 = (tl.full([1, 1], 320, tl.int32)).to(tl.float32)
    tmp9 = (tmp7 / tmp8)
    tmp10 = tmp1 - tmp9
    tmp11 = tmp10 * tmp10
    tmp12 = tl.broadcast_to(tmp11, [XBLOCK, R0_BLOCK])
    tmp14 = tl.where(r0_mask, tmp12, 0)
    tmp15 = tl.sum(tmp14, 1)[:, None].to(tl.float32)
    tmp16 = tmp0 - tmp9
    tmp17 = tl.full([1, 1], 320.0, tl.float32)
    tmp18 = (tmp15 / tmp17)
    tmp19 = tl.full([1, 1], 1e-06, tl.float32)
    tmp20 = tmp18 + tmp19
    tmp21 = libdevice.rsqrt(tmp20)
    tmp22 = tmp16 * tmp21
    tmp24 = tmp22 * tmp23
    tmp26 = tmp24 + tmp25
    tl.store(in_out_ptr0 + (tl.broadcast_to(r0_0, [XBLOCK, R0_BLOCK])), tmp26, r0_mask)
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
        arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1 = args
        args.clear()
        assert_size_stride(arg2_1, (1, 3, 224, 224), (150528, 50176, 224, 1), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg2_1 = copy_if_misaligned(arg2_1)
            buf0 = empty_strided_cuda((1, 3, 224, 224), (150528, 1, 672, 3), torch.float32)
            # Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_0.run(arg2_1, buf0, 3, 50176, stream=raw_stream0)
            del arg2_1
            assert_size_stride(arg0_1, (40, 3, 4, 4), (48, 16, 4, 1), 'input')
            buf1 = empty_strided_cuda((40, 3, 4, 4), (48, 1, 12, 3), torch.float32)
            # Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_1.run(arg0_1, buf1, 120, 16, stream=raw_stream0)
            del arg0_1
            # Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
            buf2 = extern_kernels.convolution(buf0, buf1, stride=(4, 4), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf2, (1, 40, 56, 56), (125440, 1, 2240, 40), torch.float32, 'torch.ops.aten.convolution.default')
            del buf0
            del buf1
            assert_size_stride_grouped((arg1_1, arg3_1, arg4_1), ((40, ), (40, ), (40, )), ((1, ), (1, ), (1, )), 'input')
            buf6 = reinterpret_tensor(buf2, (1, 56, 56, 40), (125440, 2240, 40, 1), 0); del buf2  # reuse
            # Topologically Sorted Source Nodes: [input_1, x, x_1], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_2.run(buf6, arg1_1, arg3_1, arg4_1, 3136, 40, stream=raw_stream0)
            del arg1_1
            del arg3_1
            del arg4_1
            assert_size_stride(arg5_1, (40, 1, 7, 7), (49, 49, 7, 1), 'input')
            # Topologically Sorted Source Nodes: [input_1, x, x_1, x_2, x_3], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            buf7 = extern_kernels.convolution(reinterpret_tensor(buf6, (1, 40, 56, 56), (0, 1, 2240, 40), 0), arg5_1, stride=(1, 1), padding=(3, 3), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=40, bias=None)
            assert_tensor_metadata(buf7, (1, 40, 56, 56), (125440, 3136, 56, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg5_1
            assert_size_stride_grouped((arg6_1, arg7_1, arg8_1), ((40, ), (40, ), (40, )), ((1, ), (1, ), (1, )), 'input')
            buf11 = empty_strided_cuda((1, 56, 56, 40), (125440, 2240, 40, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_1, x, x_1, x_2, x_3, x_4, x_5], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_3.run(buf7, arg6_1, arg7_1, arg8_1, buf11, 3136, 40, stream=raw_stream0)
            del arg6_1
            del arg7_1
            del arg8_1
            del buf7
            assert_size_stride(arg9_1, (160, 40, 1, 1), (40, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_1, x, x_1, x_2, x_3, x_4, x_5, x_6, x_7], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            buf12 = extern_kernels.convolution(reinterpret_tensor(buf11, (1, 40, 56, 56), (0, 1, 2240, 40), 0), arg9_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf12, (1, 160, 56, 56), (501760, 3136, 56, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg9_1
            del buf11
            assert_size_stride(arg10_1, (160, ), (1, ), 'input')
            buf13 = empty_strided_cuda((1, 160, 56, 56), (501760, 1, 8960, 160), torch.float32)
            # Topologically Sorted Source Nodes: [input_1, x, x_1, x_2, x_3, x_4, x_5, x_6, x_7, x_8], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_gelu_native_layer_norm_permute_4.run(buf12, arg10_1, buf13, 160, 3136, stream=raw_stream0)
            del arg10_1
            del buf12
            assert_size_stride(arg11_1, (40, 160, 1, 1), (160, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_1, x, x_1, x_2, x_3, x_4, x_5, x_6, x_7, x_8, x_10], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu]
            buf14 = extern_kernels.convolution(buf13, arg11_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf14, (1, 40, 56, 56), (125440, 1, 2240, 40), torch.float32, 'torch.ops.aten.convolution.default')
            del arg11_1
            del buf13
            assert_size_stride_grouped((arg12_1, arg13_1), ((40, ), (40, )), ((1, ), (1, )), 'input')
            buf15 = buf14; del buf14  # reuse
            # Topologically Sorted Source Nodes: [input_1, x, x_1, x_2, x_3, x_4, x_5, x_6, x_7, x_8, x_10, reshape, x_12, x_13], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu, aten.view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_5.run(buf15, arg12_1, arg13_1, buf6, 125440, stream=raw_stream0)
            del arg12_1
            del arg13_1
            del buf6
            assert_size_stride(arg14_1, (40, 1, 7, 7), (49, 49, 7, 1), 'input')
            # Topologically Sorted Source Nodes: [x_14], Original ATen: [aten.convolution]
            buf16 = extern_kernels.convolution(buf15, arg14_1, stride=(1, 1), padding=(3, 3), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=40, bias=None)
            assert_tensor_metadata(buf16, (1, 40, 56, 56), (125440, 1, 2240, 40), torch.float32, 'torch.ops.aten.convolution.default')
            del arg14_1
            assert_size_stride_grouped((arg15_1, arg16_1, arg17_1), ((40, ), (40, ), (40, )), ((1, ), (1, ), (1, )), 'input')
            buf20 = reinterpret_tensor(buf16, (1, 56, 56, 40), (125440, 2240, 40, 1), 0); del buf16  # reuse
            # Topologically Sorted Source Nodes: [x_14, x_15, x_16], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_2.run(buf20, arg15_1, arg16_1, arg17_1, 3136, 40, stream=raw_stream0)
            del arg15_1
            del arg16_1
            del arg17_1
            assert_size_stride(arg18_1, (160, 40, 1, 1), (40, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_14, x_15, x_16, x_17, x_18], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            buf21 = extern_kernels.convolution(reinterpret_tensor(buf20, (1, 40, 56, 56), (0, 1, 2240, 40), 0), arg18_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf21, (1, 160, 56, 56), (501760, 3136, 56, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg18_1
            del buf20
            assert_size_stride(arg19_1, (160, ), (1, ), 'input')
            buf22 = empty_strided_cuda((1, 160, 56, 56), (501760, 1, 8960, 160), torch.float32)
            # Topologically Sorted Source Nodes: [x_14, x_15, x_16, x_17, x_18, x_19], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_gelu_native_layer_norm_permute_4.run(buf21, arg19_1, buf22, 160, 3136, stream=raw_stream0)
            del arg19_1
            del buf21
            assert_size_stride(arg20_1, (40, 160, 1, 1), (160, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_14, x_15, x_16, x_17, x_18, x_19, x_21], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu]
            buf23 = extern_kernels.convolution(buf22, arg20_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf23, (1, 40, 56, 56), (125440, 1, 2240, 40), torch.float32, 'torch.ops.aten.convolution.default')
            del arg20_1
            del buf22
            assert_size_stride_grouped((arg21_1, arg22_1, arg23_1, arg24_1), ((40, ), (40, ), (40, ), (40, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf27 = reinterpret_tensor(buf23, (1, 56, 56, 40), (125440, 2240, 40, 1), 0); del buf23  # reuse
            # Topologically Sorted Source Nodes: [x_14, x_15, x_16, x_17, x_18, x_19, x_21, reshape_1, x_23, x_24, x_25, x_26], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu, aten.view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_6.run(buf27, arg21_1, arg22_1, buf15, arg23_1, arg24_1, 3136, 40, stream=raw_stream0)
            del arg21_1
            del arg22_1
            del arg23_1
            del arg24_1
            del buf15
            assert_size_stride(arg25_1, (80, 40, 2, 2), (160, 4, 2, 1), 'input')
            buf28 = empty_strided_cuda((80, 40, 2, 2), (160, 1, 80, 40), torch.float32)
            # Topologically Sorted Source Nodes: [x_14, x_15, x_16, x_17, x_18, x_19, x_21, reshape_1, x_23, x_24, x_25, x_26, x_27, input_2], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu, aten.view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_7.run(arg25_1, buf28, 3200, 4, stream=raw_stream0)
            del arg25_1
            # Topologically Sorted Source Nodes: [x_14, x_15, x_16, x_17, x_18, x_19, x_21, reshape_1, x_23, x_24, x_25, x_26, x_27, input_2], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu, aten.view, aten.mul, aten.add]
            buf29 = extern_kernels.convolution(reinterpret_tensor(buf27, (1, 40, 56, 56), (0, 1, 2240, 40), 0), buf28, stride=(2, 2), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf29, (1, 80, 28, 28), (62720, 1, 2240, 80), torch.float32, 'torch.ops.aten.convolution.default')
            del buf28
            assert_size_stride(arg26_1, (80, ), (1, ), 'input')
            buf30 = buf29; del buf29  # reuse
            # Topologically Sorted Source Nodes: [x_14, x_15, x_16, x_17, x_18, x_19, x_21, reshape_1, x_23, x_24, x_25, x_26, x_27, input_2], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu, aten.view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_8.run(buf30, arg26_1, 62720, stream=raw_stream0)
            del arg26_1
            assert_size_stride(arg27_1, (80, 1, 7, 7), (49, 49, 7, 1), 'input')
            # Topologically Sorted Source Nodes: [x_28], Original ATen: [aten.convolution]
            buf31 = extern_kernels.convolution(buf30, arg27_1, stride=(1, 1), padding=(3, 3), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=80, bias=None)
            assert_tensor_metadata(buf31, (1, 80, 28, 28), (62720, 1, 2240, 80), torch.float32, 'torch.ops.aten.convolution.default')
            del arg27_1
            assert_size_stride_grouped((arg28_1, arg29_1, arg30_1), ((80, ), (80, ), (80, )), ((1, ), (1, ), (1, )), 'input')
            buf35 = reinterpret_tensor(buf31, (1, 28, 28, 80), (62720, 2240, 80, 1), 0); del buf31  # reuse
            # Topologically Sorted Source Nodes: [x_28, x_29, x_30], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_9.run(buf35, arg28_1, arg29_1, arg30_1, 784, 80, stream=raw_stream0)
            del arg28_1
            del arg29_1
            del arg30_1
            assert_size_stride(arg31_1, (320, 80, 1, 1), (80, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_28, x_29, x_30, x_31, x_32], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            buf36 = extern_kernels.convolution(reinterpret_tensor(buf35, (1, 80, 28, 28), (0, 1, 2240, 80), 0), arg31_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf36, (1, 320, 28, 28), (250880, 784, 28, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg31_1
            del buf35
            assert_size_stride(arg32_1, (320, ), (1, ), 'input')
            buf37 = empty_strided_cuda((1, 320, 28, 28), (250880, 1, 8960, 320), torch.float32)
            # Topologically Sorted Source Nodes: [x_28, x_29, x_30, x_31, x_32, x_33], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_gelu_native_layer_norm_permute_10.run(buf36, arg32_1, buf37, 320, 784, stream=raw_stream0)
            del arg32_1
            del buf36
            assert_size_stride(arg33_1, (80, 320, 1, 1), (320, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_28, x_29, x_30, x_31, x_32, x_33, x_35], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu]
            buf38 = extern_kernels.convolution(buf37, arg33_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf38, (1, 80, 28, 28), (62720, 1, 2240, 80), torch.float32, 'torch.ops.aten.convolution.default')
            del arg33_1
            assert_size_stride_grouped((arg34_1, arg35_1), ((80, ), (80, )), ((1, ), (1, )), 'input')
            buf39 = buf38; del buf38  # reuse
            # Topologically Sorted Source Nodes: [x_28, x_29, x_30, x_31, x_32, x_33, x_35, reshape_2, x_37, x_38], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu, aten.view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_11.run(buf39, arg34_1, arg35_1, buf30, 62720, stream=raw_stream0)
            del arg34_1
            del arg35_1
            del buf30
            assert_size_stride(arg36_1, (80, 1, 7, 7), (49, 49, 7, 1), 'input')
            # Topologically Sorted Source Nodes: [x_39], Original ATen: [aten.convolution]
            buf40 = extern_kernels.convolution(buf39, arg36_1, stride=(1, 1), padding=(3, 3), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=80, bias=None)
            assert_tensor_metadata(buf40, (1, 80, 28, 28), (62720, 1, 2240, 80), torch.float32, 'torch.ops.aten.convolution.default')
            del arg36_1
            assert_size_stride_grouped((arg37_1, arg38_1, arg39_1), ((80, ), (80, ), (80, )), ((1, ), (1, ), (1, )), 'input')
            buf44 = reinterpret_tensor(buf40, (1, 28, 28, 80), (62720, 2240, 80, 1), 0); del buf40  # reuse
            # Topologically Sorted Source Nodes: [x_39, x_40, x_41], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_9.run(buf44, arg37_1, arg38_1, arg39_1, 784, 80, stream=raw_stream0)
            del arg37_1
            del arg38_1
            del arg39_1
            assert_size_stride(arg40_1, (320, 80, 1, 1), (80, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_39, x_40, x_41, x_42, x_43], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            buf45 = extern_kernels.convolution(reinterpret_tensor(buf44, (1, 80, 28, 28), (0, 1, 2240, 80), 0), arg40_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf45, (1, 320, 28, 28), (250880, 784, 28, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg40_1
            del buf44
            assert_size_stride(arg41_1, (320, ), (1, ), 'input')
            buf46 = buf37; del buf37  # reuse
            # Topologically Sorted Source Nodes: [x_39, x_40, x_41, x_42, x_43, x_44], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_gelu_native_layer_norm_permute_10.run(buf45, arg41_1, buf46, 320, 784, stream=raw_stream0)
            del arg41_1
            del buf45
            assert_size_stride(arg42_1, (80, 320, 1, 1), (320, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_39, x_40, x_41, x_42, x_43, x_44, x_46], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu]
            buf47 = extern_kernels.convolution(buf46, arg42_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf47, (1, 80, 28, 28), (62720, 1, 2240, 80), torch.float32, 'torch.ops.aten.convolution.default')
            del arg42_1
            del buf46
            assert_size_stride_grouped((arg43_1, arg44_1, arg45_1, arg46_1), ((80, ), (80, ), (80, ), (80, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf51 = reinterpret_tensor(buf47, (1, 28, 28, 80), (62720, 2240, 80, 1), 0); del buf47  # reuse
            # Topologically Sorted Source Nodes: [x_39, x_40, x_41, x_42, x_43, x_44, x_46, reshape_3, x_48, x_49, x_50, x_51], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu, aten.view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_12.run(buf51, arg43_1, arg44_1, buf39, arg45_1, arg46_1, 784, 80, stream=raw_stream0)
            del arg43_1
            del arg44_1
            del arg45_1
            del arg46_1
            del buf39
            assert_size_stride(arg47_1, (160, 80, 2, 2), (320, 4, 2, 1), 'input')
            buf52 = empty_strided_cuda((160, 80, 2, 2), (320, 1, 160, 80), torch.float32)
            # Topologically Sorted Source Nodes: [x_39, x_40, x_41, x_42, x_43, x_44, x_46, reshape_3, x_48, x_49, x_50, x_51, x_52, input_3], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu, aten.view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_13.run(arg47_1, buf52, 12800, 4, stream=raw_stream0)
            del arg47_1
            # Topologically Sorted Source Nodes: [x_39, x_40, x_41, x_42, x_43, x_44, x_46, reshape_3, x_48, x_49, x_50, x_51, x_52, input_3], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu, aten.view, aten.mul, aten.add]
            buf53 = extern_kernels.convolution(reinterpret_tensor(buf51, (1, 80, 28, 28), (0, 1, 2240, 80), 0), buf52, stride=(2, 2), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf53, (1, 160, 14, 14), (31360, 1, 2240, 160), torch.float32, 'torch.ops.aten.convolution.default')
            del buf52
            assert_size_stride(arg48_1, (160, ), (1, ), 'input')
            buf54 = buf53; del buf53  # reuse
            # Topologically Sorted Source Nodes: [x_39, x_40, x_41, x_42, x_43, x_44, x_46, reshape_3, x_48, x_49, x_50, x_51, x_52, input_3], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu, aten.view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_14.run(buf54, arg48_1, 31360, stream=raw_stream0)
            del arg48_1
            assert_size_stride(arg49_1, (160, 1, 7, 7), (49, 49, 7, 1), 'input')
            # Topologically Sorted Source Nodes: [x_53], Original ATen: [aten.convolution]
            buf55 = extern_kernels.convolution(buf54, arg49_1, stride=(1, 1), padding=(3, 3), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=160, bias=None)
            assert_tensor_metadata(buf55, (1, 160, 14, 14), (31360, 1, 2240, 160), torch.float32, 'torch.ops.aten.convolution.default')
            del arg49_1
            assert_size_stride_grouped((arg50_1, arg51_1, arg52_1), ((160, ), (160, ), (160, )), ((1, ), (1, ), (1, )), 'input')
            buf59 = reinterpret_tensor(buf55, (1, 14, 14, 160), (31360, 2240, 160, 1), 0); del buf55  # reuse
            # Topologically Sorted Source Nodes: [x_53, x_54, x_55], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_15.run(buf59, arg50_1, arg51_1, arg52_1, 196, 160, stream=raw_stream0)
            del arg50_1
            del arg51_1
            del arg52_1
            assert_size_stride(arg53_1, (640, 160, 1, 1), (160, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_53, x_54, x_55, x_56, x_57], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            buf60 = extern_kernels.convolution(reinterpret_tensor(buf59, (1, 160, 14, 14), (0, 1, 2240, 160), 0), arg53_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf60, (1, 640, 14, 14), (125440, 196, 14, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg53_1
            del buf59
            assert_size_stride(arg54_1, (640, ), (1, ), 'input')
            buf61 = reinterpret_tensor(buf27, (1, 640, 14, 14), (125440, 1, 8960, 640), 0); del buf27  # reuse
            # Topologically Sorted Source Nodes: [x_53, x_54, x_55, x_56, x_57, x_58], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_gelu_native_layer_norm_permute_16.run(buf60, arg54_1, buf61, 640, 196, stream=raw_stream0)
            del arg54_1
            del buf60
            assert_size_stride(arg55_1, (160, 640, 1, 1), (640, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_53, x_54, x_55, x_56, x_57, x_58, x_60], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu]
            buf62 = extern_kernels.convolution(buf61, arg55_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf62, (1, 160, 14, 14), (31360, 1, 2240, 160), torch.float32, 'torch.ops.aten.convolution.default')
            del arg55_1
            assert_size_stride_grouped((arg56_1, arg57_1), ((160, ), (160, )), ((1, ), (1, )), 'input')
            buf63 = buf62; del buf62  # reuse
            # Topologically Sorted Source Nodes: [x_53, x_54, x_55, x_56, x_57, x_58, x_60, reshape_4, x_62, x_63], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu, aten.view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_17.run(buf63, arg56_1, arg57_1, buf54, 31360, stream=raw_stream0)
            del arg56_1
            del arg57_1
            del buf54
            assert_size_stride(arg58_1, (160, 1, 7, 7), (49, 49, 7, 1), 'input')
            # Topologically Sorted Source Nodes: [x_64], Original ATen: [aten.convolution]
            buf64 = extern_kernels.convolution(buf63, arg58_1, stride=(1, 1), padding=(3, 3), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=160, bias=None)
            assert_tensor_metadata(buf64, (1, 160, 14, 14), (31360, 1, 2240, 160), torch.float32, 'torch.ops.aten.convolution.default')
            del arg58_1
            assert_size_stride_grouped((arg59_1, arg60_1, arg61_1), ((160, ), (160, ), (160, )), ((1, ), (1, ), (1, )), 'input')
            buf68 = reinterpret_tensor(buf64, (1, 14, 14, 160), (31360, 2240, 160, 1), 0); del buf64  # reuse
            # Topologically Sorted Source Nodes: [x_64, x_65, x_66], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_15.run(buf68, arg59_1, arg60_1, arg61_1, 196, 160, stream=raw_stream0)
            del arg59_1
            del arg60_1
            del arg61_1
            assert_size_stride(arg62_1, (640, 160, 1, 1), (160, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_64, x_65, x_66, x_67, x_68], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            buf69 = extern_kernels.convolution(reinterpret_tensor(buf68, (1, 160, 14, 14), (0, 1, 2240, 160), 0), arg62_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf69, (1, 640, 14, 14), (125440, 196, 14, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg62_1
            del buf68
            assert_size_stride(arg63_1, (640, ), (1, ), 'input')
            buf70 = buf61; del buf61  # reuse
            # Topologically Sorted Source Nodes: [x_64, x_65, x_66, x_67, x_68, x_69], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_gelu_native_layer_norm_permute_16.run(buf69, arg63_1, buf70, 640, 196, stream=raw_stream0)
            del arg63_1
            del buf69
            assert_size_stride(arg64_1, (160, 640, 1, 1), (640, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_64, x_65, x_66, x_67, x_68, x_69, x_71], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu]
            buf71 = extern_kernels.convolution(buf70, arg64_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf71, (1, 160, 14, 14), (31360, 1, 2240, 160), torch.float32, 'torch.ops.aten.convolution.default')
            del arg64_1
            assert_size_stride_grouped((arg65_1, arg66_1), ((160, ), (160, )), ((1, ), (1, )), 'input')
            buf72 = buf71; del buf71  # reuse
            # Topologically Sorted Source Nodes: [x_64, x_65, x_66, x_67, x_68, x_69, x_71, reshape_5, x_73, x_74], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu, aten.view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_17.run(buf72, arg65_1, arg66_1, buf63, 31360, stream=raw_stream0)
            del arg65_1
            del arg66_1
            del buf63
            assert_size_stride(arg67_1, (160, 1, 7, 7), (49, 49, 7, 1), 'input')
            # Topologically Sorted Source Nodes: [x_75], Original ATen: [aten.convolution]
            buf73 = extern_kernels.convolution(buf72, arg67_1, stride=(1, 1), padding=(3, 3), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=160, bias=None)
            assert_tensor_metadata(buf73, (1, 160, 14, 14), (31360, 1, 2240, 160), torch.float32, 'torch.ops.aten.convolution.default')
            del arg67_1
            assert_size_stride_grouped((arg68_1, arg69_1, arg70_1), ((160, ), (160, ), (160, )), ((1, ), (1, ), (1, )), 'input')
            buf77 = reinterpret_tensor(buf73, (1, 14, 14, 160), (31360, 2240, 160, 1), 0); del buf73  # reuse
            # Topologically Sorted Source Nodes: [x_75, x_76, x_77], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_15.run(buf77, arg68_1, arg69_1, arg70_1, 196, 160, stream=raw_stream0)
            del arg68_1
            del arg69_1
            del arg70_1
            assert_size_stride(arg71_1, (640, 160, 1, 1), (160, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_75, x_76, x_77, x_78, x_79], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            buf78 = extern_kernels.convolution(reinterpret_tensor(buf77, (1, 160, 14, 14), (0, 1, 2240, 160), 0), arg71_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf78, (1, 640, 14, 14), (125440, 196, 14, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg71_1
            del buf77
            assert_size_stride(arg72_1, (640, ), (1, ), 'input')
            buf79 = buf70; del buf70  # reuse
            # Topologically Sorted Source Nodes: [x_75, x_76, x_77, x_78, x_79, x_80], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_gelu_native_layer_norm_permute_16.run(buf78, arg72_1, buf79, 640, 196, stream=raw_stream0)
            del arg72_1
            del buf78
            assert_size_stride(arg73_1, (160, 640, 1, 1), (640, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_75, x_76, x_77, x_78, x_79, x_80, x_82], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu]
            buf80 = extern_kernels.convolution(buf79, arg73_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf80, (1, 160, 14, 14), (31360, 1, 2240, 160), torch.float32, 'torch.ops.aten.convolution.default')
            del arg73_1
            assert_size_stride_grouped((arg74_1, arg75_1), ((160, ), (160, )), ((1, ), (1, )), 'input')
            buf81 = buf80; del buf80  # reuse
            # Topologically Sorted Source Nodes: [x_75, x_76, x_77, x_78, x_79, x_80, x_82, reshape_6, x_84, x_85], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu, aten.view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_17.run(buf81, arg74_1, arg75_1, buf72, 31360, stream=raw_stream0)
            del arg74_1
            del arg75_1
            del buf72
            assert_size_stride(arg76_1, (160, 1, 7, 7), (49, 49, 7, 1), 'input')
            # Topologically Sorted Source Nodes: [x_86], Original ATen: [aten.convolution]
            buf82 = extern_kernels.convolution(buf81, arg76_1, stride=(1, 1), padding=(3, 3), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=160, bias=None)
            assert_tensor_metadata(buf82, (1, 160, 14, 14), (31360, 1, 2240, 160), torch.float32, 'torch.ops.aten.convolution.default')
            del arg76_1
            assert_size_stride_grouped((arg77_1, arg78_1, arg79_1), ((160, ), (160, ), (160, )), ((1, ), (1, ), (1, )), 'input')
            buf86 = reinterpret_tensor(buf82, (1, 14, 14, 160), (31360, 2240, 160, 1), 0); del buf82  # reuse
            # Topologically Sorted Source Nodes: [x_86, x_87, x_88], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_15.run(buf86, arg77_1, arg78_1, arg79_1, 196, 160, stream=raw_stream0)
            del arg77_1
            del arg78_1
            del arg79_1
            assert_size_stride(arg80_1, (640, 160, 1, 1), (160, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_86, x_87, x_88, x_89, x_90], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            buf87 = extern_kernels.convolution(reinterpret_tensor(buf86, (1, 160, 14, 14), (0, 1, 2240, 160), 0), arg80_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf87, (1, 640, 14, 14), (125440, 196, 14, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg80_1
            del buf86
            assert_size_stride(arg81_1, (640, ), (1, ), 'input')
            buf88 = buf79; del buf79  # reuse
            # Topologically Sorted Source Nodes: [x_86, x_87, x_88, x_89, x_90, x_91], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_gelu_native_layer_norm_permute_16.run(buf87, arg81_1, buf88, 640, 196, stream=raw_stream0)
            del arg81_1
            del buf87
            assert_size_stride(arg82_1, (160, 640, 1, 1), (640, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_86, x_87, x_88, x_89, x_90, x_91, x_93], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu]
            buf89 = extern_kernels.convolution(buf88, arg82_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf89, (1, 160, 14, 14), (31360, 1, 2240, 160), torch.float32, 'torch.ops.aten.convolution.default')
            del arg82_1
            assert_size_stride_grouped((arg83_1, arg84_1), ((160, ), (160, )), ((1, ), (1, )), 'input')
            buf90 = buf89; del buf89  # reuse
            # Topologically Sorted Source Nodes: [x_86, x_87, x_88, x_89, x_90, x_91, x_93, reshape_7, x_95, x_96], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu, aten.view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_17.run(buf90, arg83_1, arg84_1, buf81, 31360, stream=raw_stream0)
            del arg83_1
            del arg84_1
            del buf81
            assert_size_stride(arg85_1, (160, 1, 7, 7), (49, 49, 7, 1), 'input')
            # Topologically Sorted Source Nodes: [x_97], Original ATen: [aten.convolution]
            buf91 = extern_kernels.convolution(buf90, arg85_1, stride=(1, 1), padding=(3, 3), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=160, bias=None)
            assert_tensor_metadata(buf91, (1, 160, 14, 14), (31360, 1, 2240, 160), torch.float32, 'torch.ops.aten.convolution.default')
            del arg85_1
            assert_size_stride_grouped((arg86_1, arg87_1, arg88_1), ((160, ), (160, ), (160, )), ((1, ), (1, ), (1, )), 'input')
            buf95 = reinterpret_tensor(buf91, (1, 14, 14, 160), (31360, 2240, 160, 1), 0); del buf91  # reuse
            # Topologically Sorted Source Nodes: [x_97, x_98, x_99], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_15.run(buf95, arg86_1, arg87_1, arg88_1, 196, 160, stream=raw_stream0)
            del arg86_1
            del arg87_1
            del arg88_1
            assert_size_stride(arg89_1, (640, 160, 1, 1), (160, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_97, x_98, x_99, x_100, x_101], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            buf96 = extern_kernels.convolution(reinterpret_tensor(buf95, (1, 160, 14, 14), (0, 1, 2240, 160), 0), arg89_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf96, (1, 640, 14, 14), (125440, 196, 14, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg89_1
            del buf95
            assert_size_stride(arg90_1, (640, ), (1, ), 'input')
            buf97 = buf88; del buf88  # reuse
            # Topologically Sorted Source Nodes: [x_97, x_98, x_99, x_100, x_101, x_102], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_gelu_native_layer_norm_permute_16.run(buf96, arg90_1, buf97, 640, 196, stream=raw_stream0)
            del arg90_1
            del buf96
            assert_size_stride(arg91_1, (160, 640, 1, 1), (640, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_97, x_98, x_99, x_100, x_101, x_102, x_104], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu]
            buf98 = extern_kernels.convolution(buf97, arg91_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf98, (1, 160, 14, 14), (31360, 1, 2240, 160), torch.float32, 'torch.ops.aten.convolution.default')
            del arg91_1
            assert_size_stride_grouped((arg92_1, arg93_1), ((160, ), (160, )), ((1, ), (1, )), 'input')
            buf99 = buf98; del buf98  # reuse
            # Topologically Sorted Source Nodes: [x_97, x_98, x_99, x_100, x_101, x_102, x_104, reshape_8, x_106, x_107], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu, aten.view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_17.run(buf99, arg92_1, arg93_1, buf90, 31360, stream=raw_stream0)
            del arg92_1
            del arg93_1
            del buf90
            assert_size_stride(arg94_1, (160, 1, 7, 7), (49, 49, 7, 1), 'input')
            # Topologically Sorted Source Nodes: [x_108], Original ATen: [aten.convolution]
            buf100 = extern_kernels.convolution(buf99, arg94_1, stride=(1, 1), padding=(3, 3), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=160, bias=None)
            assert_tensor_metadata(buf100, (1, 160, 14, 14), (31360, 1, 2240, 160), torch.float32, 'torch.ops.aten.convolution.default')
            del arg94_1
            assert_size_stride_grouped((arg95_1, arg96_1, arg97_1), ((160, ), (160, ), (160, )), ((1, ), (1, ), (1, )), 'input')
            buf104 = reinterpret_tensor(buf100, (1, 14, 14, 160), (31360, 2240, 160, 1), 0); del buf100  # reuse
            # Topologically Sorted Source Nodes: [x_108, x_109, x_110], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_15.run(buf104, arg95_1, arg96_1, arg97_1, 196, 160, stream=raw_stream0)
            del arg95_1
            del arg96_1
            del arg97_1
            assert_size_stride(arg98_1, (640, 160, 1, 1), (160, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_108, x_109, x_110, x_111, x_112], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            buf105 = extern_kernels.convolution(reinterpret_tensor(buf104, (1, 160, 14, 14), (0, 1, 2240, 160), 0), arg98_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf105, (1, 640, 14, 14), (125440, 196, 14, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg98_1
            del buf104
            assert_size_stride(arg99_1, (640, ), (1, ), 'input')
            buf106 = buf97; del buf97  # reuse
            # Topologically Sorted Source Nodes: [x_108, x_109, x_110, x_111, x_112, x_113], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_gelu_native_layer_norm_permute_16.run(buf105, arg99_1, buf106, 640, 196, stream=raw_stream0)
            del arg99_1
            del buf105
            assert_size_stride(arg100_1, (160, 640, 1, 1), (640, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_108, x_109, x_110, x_111, x_112, x_113, x_115], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu]
            buf107 = extern_kernels.convolution(buf106, arg100_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf107, (1, 160, 14, 14), (31360, 1, 2240, 160), torch.float32, 'torch.ops.aten.convolution.default')
            del arg100_1
            del buf106
            assert_size_stride_grouped((arg101_1, arg102_1, arg103_1, arg104_1), ((160, ), (160, ), (160, ), (160, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf111 = reinterpret_tensor(buf107, (1, 14, 14, 160), (31360, 2240, 160, 1), 0); del buf107  # reuse
            # Topologically Sorted Source Nodes: [x_108, x_109, x_110, x_111, x_112, x_113, x_115, reshape_9, x_117, x_118, x_119, x_120], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu, aten.view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_18.run(buf111, arg101_1, arg102_1, buf99, arg103_1, arg104_1, 196, 160, stream=raw_stream0)
            del arg101_1
            del arg102_1
            del arg103_1
            del arg104_1
            del buf99
            assert_size_stride(arg105_1, (320, 160, 2, 2), (640, 4, 2, 1), 'input')
            buf112 = empty_strided_cuda((320, 160, 2, 2), (640, 1, 320, 160), torch.float32)
            # Topologically Sorted Source Nodes: [x_108, x_109, x_110, x_111, x_112, x_113, x_115, reshape_9, x_117, x_118, x_119, x_120, x_121, input_4], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu, aten.view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_19.run(arg105_1, buf112, 51200, 4, stream=raw_stream0)
            del arg105_1
            # Topologically Sorted Source Nodes: [x_108, x_109, x_110, x_111, x_112, x_113, x_115, reshape_9, x_117, x_118, x_119, x_120, x_121, input_4], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu, aten.view, aten.mul, aten.add]
            buf113 = extern_kernels.convolution(reinterpret_tensor(buf111, (1, 160, 14, 14), (0, 1, 2240, 160), 0), buf112, stride=(2, 2), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf113, (1, 320, 7, 7), (15680, 1, 2240, 320), torch.float32, 'torch.ops.aten.convolution.default')
            del buf111
            del buf112
            assert_size_stride(arg106_1, (320, ), (1, ), 'input')
            buf114 = buf113; del buf113  # reuse
            # Topologically Sorted Source Nodes: [x_108, x_109, x_110, x_111, x_112, x_113, x_115, reshape_9, x_117, x_118, x_119, x_120, x_121, input_4], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu, aten.view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_20.run(buf114, arg106_1, 15680, stream=raw_stream0)
            del arg106_1
            assert_size_stride(arg107_1, (320, 1, 7, 7), (49, 49, 7, 1), 'input')
            # Topologically Sorted Source Nodes: [x_122], Original ATen: [aten.convolution]
            buf115 = extern_kernels.convolution(buf114, arg107_1, stride=(1, 1), padding=(3, 3), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=320, bias=None)
            assert_tensor_metadata(buf115, (1, 320, 7, 7), (15680, 1, 2240, 320), torch.float32, 'torch.ops.aten.convolution.default')
            del arg107_1
            assert_size_stride_grouped((arg108_1, arg109_1, arg110_1), ((320, ), (320, ), (320, )), ((1, ), (1, ), (1, )), 'input')
            buf119 = reinterpret_tensor(buf115, (1, 7, 7, 320), (15680, 2240, 320, 1), 0); del buf115  # reuse
            # Topologically Sorted Source Nodes: [x_122, x_123, x_124], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_21.run(buf119, arg108_1, arg109_1, arg110_1, 49, 320, stream=raw_stream0)
            del arg108_1
            del arg109_1
            del arg110_1
            assert_size_stride(arg111_1, (1280, 320, 1, 1), (320, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_122, x_123, x_124, x_125, x_126], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            buf120 = extern_kernels.convolution(reinterpret_tensor(buf119, (1, 320, 7, 7), (0, 1, 2240, 320), 0), arg111_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf120, (1, 1280, 7, 7), (62720, 49, 7, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg111_1
            del buf119
            assert_size_stride(arg112_1, (1280, ), (1, ), 'input')
            buf121 = reinterpret_tensor(buf51, (1, 1280, 7, 7), (62720, 1, 8960, 1280), 0); del buf51  # reuse
            # Topologically Sorted Source Nodes: [x_122, x_123, x_124, x_125, x_126, x_127], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_gelu_native_layer_norm_permute_22.run(buf120, arg112_1, buf121, 1280, 49, stream=raw_stream0)
            del arg112_1
            del buf120
            assert_size_stride(arg113_1, (320, 1280, 1, 1), (1280, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_122, x_123, x_124, x_125, x_126, x_127, x_129], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu]
            buf122 = extern_kernels.convolution(buf121, arg113_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf122, (1, 320, 7, 7), (15680, 1, 2240, 320), torch.float32, 'torch.ops.aten.convolution.default')
            del arg113_1
            assert_size_stride_grouped((arg114_1, arg115_1), ((320, ), (320, )), ((1, ), (1, )), 'input')
            buf123 = buf122; del buf122  # reuse
            # Topologically Sorted Source Nodes: [x_122, x_123, x_124, x_125, x_126, x_127, x_129, reshape_10, x_131, x_132], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu, aten.view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_convolution_gelu_mul_native_layer_norm_permute_view_23.run(buf123, arg114_1, arg115_1, buf114, 15680, stream=raw_stream0)
            del arg114_1
            del arg115_1
            del buf114
            assert_size_stride(arg116_1, (320, 1, 7, 7), (49, 49, 7, 1), 'input')
            # Topologically Sorted Source Nodes: [x_133], Original ATen: [aten.convolution]
            buf124 = extern_kernels.convolution(buf123, arg116_1, stride=(1, 1), padding=(3, 3), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=320, bias=None)
            assert_tensor_metadata(buf124, (1, 320, 7, 7), (15680, 1, 2240, 320), torch.float32, 'torch.ops.aten.convolution.default')
            del arg116_1
            assert_size_stride_grouped((arg117_1, arg118_1, arg119_1), ((320, ), (320, ), (320, )), ((1, ), (1, ), (1, )), 'input')
            buf128 = reinterpret_tensor(buf124, (1, 7, 7, 320), (15680, 2240, 320, 1), 0); del buf124  # reuse
            # Topologically Sorted Source Nodes: [x_133, x_134, x_135], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_21.run(buf128, arg117_1, arg118_1, arg119_1, 49, 320, stream=raw_stream0)
            del arg117_1
            del arg118_1
            del arg119_1
            assert_size_stride(arg120_1, (1280, 320, 1, 1), (320, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_133, x_134, x_135, x_136, x_137], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            buf129 = extern_kernels.convolution(reinterpret_tensor(buf128, (1, 320, 7, 7), (0, 1, 2240, 320), 0), arg120_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf129, (1, 1280, 7, 7), (62720, 49, 7, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg120_1
            del buf128
            assert_size_stride(arg121_1, (1280, ), (1, ), 'input')
            buf130 = buf121; del buf121  # reuse
            # Topologically Sorted Source Nodes: [x_133, x_134, x_135, x_136, x_137, x_138], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_gelu_native_layer_norm_permute_22.run(buf129, arg121_1, buf130, 1280, 49, stream=raw_stream0)
            del arg121_1
            del buf129
            assert_size_stride(arg122_1, (320, 1280, 1, 1), (1280, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_133, x_134, x_135, x_136, x_137, x_138, x_140], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu]
            buf131 = extern_kernels.convolution(buf130, arg122_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf131, (1, 320, 7, 7), (15680, 1, 2240, 320), torch.float32, 'torch.ops.aten.convolution.default')
            del arg122_1
            del buf130
            assert_size_stride_grouped((arg123_1, arg124_1), ((320, ), (320, )), ((1, ), (1, )), 'input')
            buf132 = empty_strided_cuda((1, 320, 1, 1), (320, 1, 320, 320), torch.float32)
            buf133 = reinterpret_tensor(buf132, (1, 320, 1, 1), (320, 1, 1, 1), 0); del buf132  # reuse
            # Topologically Sorted Source Nodes: [x_133, x_134, x_135, x_136, x_137, x_138, x_140, reshape_11, x_142, x_143, x_144], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.gelu, aten.view, aten.mul, aten.add, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_convolution_gelu_mean_mul_native_layer_norm_permute_view_24.run(buf133, buf131, arg123_1, arg124_1, buf123, 320, 49, stream=raw_stream0)
            del arg123_1
            del arg124_1
            del buf123
            del buf131
            assert_size_stride_grouped((arg125_1, arg126_1), ((320, ), (320, )), ((1, ), (1, )), 'input')
            buf137 = reinterpret_tensor(buf133, (1, 1, 1, 320), (320, 1, 320, 1), 0); del buf133  # reuse
            # Topologically Sorted Source Nodes: [x_144, x_145, x_146], Original ATen: [aten.as_strided, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_as_strided_native_layer_norm_permute_25.run(buf137, arg125_1, arg126_1, 1, 320, stream=raw_stream0)
            del arg125_1
            del arg126_1
            assert_size_stride_grouped((arg128_1, arg127_1), ((1000, ), (1000, 320)), ((1, ), (320, 1)), 'input')
            buf138 = empty_strided_cuda((1, 1000), (1000, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_144, x_145, x_146, x_147, x_148, x_150], Original ATen: [aten.as_strided, aten.permute, aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg128_1, reinterpret_tensor(buf137, (1, 320), (0, 1), 0), reinterpret_tensor(arg127_1, (320, 1000), (1, 320), 0), alpha=1, beta=1, out=buf138)
            del arg127_1
            del arg128_1
            del buf137
        return (buf138, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((40, 3, 4, 4), (48, 16, 4, 1), device='cuda:0', dtype=torch.float32)
    arg1_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg2_1 = rand_strided((1, 3, 224, 224), (150528, 50176, 224, 1), device='cuda:0', dtype=torch.float32)
    arg3_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg4_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg5_1 = rand_strided((40, 1, 7, 7), (49, 49, 7, 1), device='cuda:0', dtype=torch.float32)
    arg6_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg7_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg8_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg9_1 = rand_strided((160, 40, 1, 1), (40, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg10_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg11_1 = rand_strided((40, 160, 1, 1), (160, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg12_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg13_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg14_1 = rand_strided((40, 1, 7, 7), (49, 49, 7, 1), device='cuda:0', dtype=torch.float32)
    arg15_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg16_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg17_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg18_1 = rand_strided((160, 40, 1, 1), (40, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg19_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg20_1 = rand_strided((40, 160, 1, 1), (160, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg21_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg22_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg23_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg24_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg25_1 = rand_strided((80, 40, 2, 2), (160, 4, 2, 1), device='cuda:0', dtype=torch.float32)
    arg26_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg27_1 = rand_strided((80, 1, 7, 7), (49, 49, 7, 1), device='cuda:0', dtype=torch.float32)
    arg28_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg29_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg30_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg31_1 = rand_strided((320, 80, 1, 1), (80, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg32_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg33_1 = rand_strided((80, 320, 1, 1), (320, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg34_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg35_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg36_1 = rand_strided((80, 1, 7, 7), (49, 49, 7, 1), device='cuda:0', dtype=torch.float32)
    arg37_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg38_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg39_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg40_1 = rand_strided((320, 80, 1, 1), (80, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg41_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg42_1 = rand_strided((80, 320, 1, 1), (320, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg43_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg44_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg45_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg46_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg47_1 = rand_strided((160, 80, 2, 2), (320, 4, 2, 1), device='cuda:0', dtype=torch.float32)
    arg48_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg49_1 = rand_strided((160, 1, 7, 7), (49, 49, 7, 1), device='cuda:0', dtype=torch.float32)
    arg50_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg51_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg52_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg53_1 = rand_strided((640, 160, 1, 1), (160, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg54_1 = rand_strided((640, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg55_1 = rand_strided((160, 640, 1, 1), (640, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg56_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg57_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg58_1 = rand_strided((160, 1, 7, 7), (49, 49, 7, 1), device='cuda:0', dtype=torch.float32)
    arg59_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg60_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg61_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg62_1 = rand_strided((640, 160, 1, 1), (160, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg63_1 = rand_strided((640, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg64_1 = rand_strided((160, 640, 1, 1), (640, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg65_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg66_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg67_1 = rand_strided((160, 1, 7, 7), (49, 49, 7, 1), device='cuda:0', dtype=torch.float32)
    arg68_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg69_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg70_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg71_1 = rand_strided((640, 160, 1, 1), (160, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg72_1 = rand_strided((640, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg73_1 = rand_strided((160, 640, 1, 1), (640, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg74_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg75_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg76_1 = rand_strided((160, 1, 7, 7), (49, 49, 7, 1), device='cuda:0', dtype=torch.float32)
    arg77_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg78_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg79_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg80_1 = rand_strided((640, 160, 1, 1), (160, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg81_1 = rand_strided((640, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg82_1 = rand_strided((160, 640, 1, 1), (640, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg83_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg84_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg85_1 = rand_strided((160, 1, 7, 7), (49, 49, 7, 1), device='cuda:0', dtype=torch.float32)
    arg86_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg87_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg88_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg89_1 = rand_strided((640, 160, 1, 1), (160, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg90_1 = rand_strided((640, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg91_1 = rand_strided((160, 640, 1, 1), (640, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg92_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg93_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg94_1 = rand_strided((160, 1, 7, 7), (49, 49, 7, 1), device='cuda:0', dtype=torch.float32)
    arg95_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg96_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg97_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg98_1 = rand_strided((640, 160, 1, 1), (160, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg99_1 = rand_strided((640, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg100_1 = rand_strided((160, 640, 1, 1), (640, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg101_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg102_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg103_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg104_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg105_1 = rand_strided((320, 160, 2, 2), (640, 4, 2, 1), device='cuda:0', dtype=torch.float32)
    arg106_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg107_1 = rand_strided((320, 1, 7, 7), (49, 49, 7, 1), device='cuda:0', dtype=torch.float32)
    arg108_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg109_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg110_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg111_1 = rand_strided((1280, 320, 1, 1), (320, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg112_1 = rand_strided((1280, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg113_1 = rand_strided((320, 1280, 1, 1), (1280, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg114_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg115_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg116_1 = rand_strided((320, 1, 7, 7), (49, 49, 7, 1), device='cuda:0', dtype=torch.float32)
    arg117_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg118_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg119_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg120_1 = rand_strided((1280, 320, 1, 1), (320, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg121_1 = rand_strided((1280, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg122_1 = rand_strided((320, 1280, 1, 1), (1280, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg123_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg124_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg125_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg126_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg127_1 = rand_strided((1000, 320), (320, 1), device='cuda:0', dtype=torch.float32)
    arg128_1 = rand_strided((1000, ), (1, ), device='cuda:0', dtype=torch.float32)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))

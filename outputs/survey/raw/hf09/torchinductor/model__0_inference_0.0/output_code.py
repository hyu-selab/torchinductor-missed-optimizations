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
_frozen_param0 = None  # device(type='cuda', index=0) torch.float32 (58101, 512) (512, 1) 72d9ff7aba70
_frozen_param1 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (512, 1) 72d9ff60f0b0
_frozen_param9 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9f2294590
_frozen_param10 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9f2294e30
_frozen_param11 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9f2294cb0
_frozen_param13 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 72d9f2294770
_frozen_param15 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9f2297a10
_frozen_param16 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9f2294170
_frozen_param17 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9f2297f50
_frozen_param25 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9f22951f0
_frozen_param26 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9f2295bb0
_frozen_param27 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9f2295a30
_frozen_param29 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 72d9f2294fb0
_frozen_param31 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72da1334c470
_frozen_param32 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff7aa510
_frozen_param33 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72da0335dcd0
_frozen_param41 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff7aa570
_frozen_param42 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff7aa8d0
_frozen_param43 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff7aa630
_frozen_param45 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 72d9f2295d30
_frozen_param47 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff7aa930
_frozen_param48 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff7aab10
_frozen_param49 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff7aa9f0
_frozen_param57 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72da134fffb0
_frozen_param58 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff7aae70
_frozen_param59 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff7aabd0
_frozen_param61 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 72d9ff7aa870
_frozen_param63 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff7aaed0
_frozen_param64 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff7ab110
_frozen_param65 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff7aaf90
_frozen_param73 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff7ab170
_frozen_param74 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff7ab4d0
_frozen_param75 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff7ab230
_frozen_param77 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 72d9ff7aae10
_frozen_param79 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff7ab530
_frozen_param80 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff7ab710
_frozen_param81 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff7ab5f0
_frozen_param89 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff7ab770
_frozen_param90 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff7abad0
_frozen_param91 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff7ab830
_frozen_param93 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 72d9ff7ab470
_frozen_param95 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff7abb30
_frozen_param96 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff7abd10
_frozen_param97 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff7abbf0
_frozen_param98 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (512, 1) 72d9f2314dd0
_frozen_param106 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff7abdd0
_frozen_param107 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60c170
_frozen_param108 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff7abe90
_frozen_param110 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60c3b0
_frozen_param116 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60c1d0
_frozen_param117 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60c4d0
_frozen_param118 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff598b90
_frozen_param120 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 72d9ff60c290
_frozen_param122 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60c530
_frozen_param123 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60c710
_frozen_param124 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60c5f0
_frozen_param132 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60c770
_frozen_param133 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60cad0
_frozen_param134 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60c830
_frozen_param136 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60cd70
_frozen_param142 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60cb30
_frozen_param143 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60ce30
_frozen_param144 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60c470
_frozen_param146 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 72d9ff60cbf0
_frozen_param148 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60ce90
_frozen_param149 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60d070
_frozen_param150 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60cf50
_frozen_param158 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60d0d0
_frozen_param159 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60d430
_frozen_param160 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60d190
_frozen_param162 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60d6d0
_frozen_param168 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60d490
_frozen_param169 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60d7f0
_frozen_param170 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72da1345a9f0
_frozen_param172 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 72d9ff60d550
_frozen_param174 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60d850
_frozen_param175 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60da30
_frozen_param176 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60d910
_frozen_param184 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60da90
_frozen_param185 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60ddf0
_frozen_param186 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60db50
_frozen_param188 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60e030
_frozen_param194 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60de50
_frozen_param195 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60e150
_frozen_param196 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60d790
_frozen_param198 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 72d9ff60df10
_frozen_param200 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60e1b0
_frozen_param201 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60e390
_frozen_param202 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60e270
_frozen_param210 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60e3f0
_frozen_param211 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60e750
_frozen_param212 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60e4b0
_frozen_param214 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60e9f0
_frozen_param220 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60e7b0
_frozen_param221 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60eb10
_frozen_param222 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60e0f0
_frozen_param224 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 72d9ff60e870
_frozen_param226 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60eb70
_frozen_param227 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60ed50
_frozen_param228 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60ec30
_frozen_param236 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60edb0
_frozen_param237 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60f110
_frozen_param238 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60ee70
_frozen_param240 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60f3b0
_frozen_param246 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60f170
_frozen_param247 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60f4d0
_frozen_param248 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60eab0
_frozen_param250 = None  # device(type='cuda', index=0) torch.float32 (2048,) (1,) 72d9ff60f230
_frozen_param252 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60f530
_frozen_param253 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60f710
_frozen_param254 = None  # device(type='cuda', index=0) torch.float32 (512,) (1,) 72d9ff60f5f0
_frozen_param351 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 72d7880c83d0
_frozen_param352 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 72d782c79a50
_frozen_param258 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 72d78283a8d0
_frozen_param259 = None  # device(type='cuda', index=0) torch.float32 (512, 2048) (1, 512) 72d78b0f5150
_frozen_param260 = None  # device(type='cuda', index=0) torch.float32 (2048, 512) (1, 2048) 72d782874dd0
_frozen_param353 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 72d7828751d0
_frozen_param354 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 72d781b62c50
_frozen_param264 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 72d782875750
_frozen_param265 = None  # device(type='cuda', index=0) torch.float32 (512, 2048) (1, 512) 72d7828749d0
_frozen_param266 = None  # device(type='cuda', index=0) torch.float32 (2048, 512) (1, 2048) 72d782874ed0
_frozen_param355 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 72d781b9b9d0
_frozen_param356 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 72d781b63750
_frozen_param270 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 72d782875450
_frozen_param271 = None  # device(type='cuda', index=0) torch.float32 (512, 2048) (1, 512) 72d782875650
_frozen_param272 = None  # device(type='cuda', index=0) torch.float32 (2048, 512) (1, 2048) 72d7828752d0
_frozen_param357 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 72d781b62d50
_frozen_param358 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 72d781aab850
_frozen_param276 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 72d782875dd0
_frozen_param277 = None  # device(type='cuda', index=0) torch.float32 (512, 2048) (1, 512) 72d782875ed0
_frozen_param278 = None  # device(type='cuda', index=0) torch.float32 (2048, 512) (1, 2048) 72d782875fd0
_frozen_param359 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 72d78283bb50
_frozen_param360 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 72d781aa9850
_frozen_param282 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 72d782876050
_frozen_param283 = None  # device(type='cuda', index=0) torch.float32 (512, 2048) (1, 512) 72d7828761d0
_frozen_param284 = None  # device(type='cuda', index=0) torch.float32 (2048, 512) (1, 2048) 72d7828762d0
_frozen_param361 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 72d781aa9750
_frozen_param362 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 72d781aabc50
_frozen_param288 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 72d782876350
_frozen_param289 = None  # device(type='cuda', index=0) torch.float32 (512, 2048) (1, 512) 72d7828764d0
_frozen_param290 = None  # device(type='cuda', index=0) torch.float32 (2048, 512) (1, 2048) 72d7828765d0
_frozen_param363 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 72d781aabbd0
_frozen_param364 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 72d781aabdd0
_frozen_param294 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 72d782876550
_frozen_param295 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 72d7828767d0
_frozen_param365 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 72d781aabcd0
_frozen_param298 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 72d782876850
_frozen_param299 = None  # device(type='cuda', index=0) torch.float32 (512, 2048) (1, 512) 72d7828769d0
_frozen_param300 = None  # device(type='cuda', index=0) torch.float32 (2048, 512) (1, 2048) 72d782876ad0
_frozen_param366 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 72d781aabe50
_frozen_param367 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 72d781aabed0
_frozen_param304 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 72d782876b50
_frozen_param305 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 72d782876cd0
_frozen_param368 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 72d781aabf50
_frozen_param308 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 72d782876d50
_frozen_param309 = None  # device(type='cuda', index=0) torch.float32 (512, 2048) (1, 512) 72d782876ed0
_frozen_param310 = None  # device(type='cuda', index=0) torch.float32 (2048, 512) (1, 2048) 72d782876fd0
_frozen_param369 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 72d781ae0050
_frozen_param370 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 72d781ae00d0
_frozen_param314 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 72d782877050
_frozen_param315 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 72d7828771d0
_frozen_param371 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 72d781ae0150
_frozen_param318 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 72d782877250
_frozen_param319 = None  # device(type='cuda', index=0) torch.float32 (512, 2048) (1, 512) 72d7828773d0
_frozen_param320 = None  # device(type='cuda', index=0) torch.float32 (2048, 512) (1, 2048) 72d7828774d0
_frozen_param372 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 72d781ae01d0
_frozen_param373 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 72d781ae0250
_frozen_param324 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 72d782877550
_frozen_param325 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 72d7828776d0
_frozen_param374 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 72d781ae02d0
_frozen_param328 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 72d782877750
_frozen_param329 = None  # device(type='cuda', index=0) torch.float32 (512, 2048) (1, 512) 72d7828778d0
_frozen_param330 = None  # device(type='cuda', index=0) torch.float32 (2048, 512) (1, 2048) 72d7828779d0
_frozen_param375 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 72d781ae0350
_frozen_param376 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 72d781ae03d0
_frozen_param334 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 72d782877a50
_frozen_param335 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 72d782877bd0
_frozen_param377 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 72d781ae0450
_frozen_param378 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 72d781ae04d0
_frozen_param338 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 72d782877c50
_frozen_param339 = None  # device(type='cuda', index=0) torch.float32 (512, 2048) (1, 512) 72d782877dd0
_frozen_param340 = None  # device(type='cuda', index=0) torch.float32 (2048, 512) (1, 2048) 72d782877ed0
_frozen_param379 = None  # device(type='cuda', index=0) torch.float32 (1536,) (1,) 72d781ae0550
_frozen_param380 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 72d781ae05d0
_frozen_param344 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 72d782877f50
_frozen_param345 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 72d782668150
_frozen_param381 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 72d781ae0650
_frozen_param382 = None  # device(type='cuda', index=0) torch.float32 (512, 1536) (1536, 1) 72d781ae06d0
_frozen_param348 = None  # device(type='cuda', index=0) torch.float32 (512, 512) (1, 512) 72d7826681d0
_frozen_param349 = None  # device(type='cuda', index=0) torch.float32 (512, 2048) (1, 512) 72d782668350
_frozen_param350 = None  # device(type='cuda', index=0) torch.float32 (2048, 512) (1, 2048) 72d782668450


# kernel path: /workspace/work/survey/cache/za/czax2op22fdqqsphduexekrlx6gpoylanvd5thvu4qvrmcgigykm.py
# Topologically Sorted Source Nodes: [embedding, inputs_embeds, position_ids, embed_pos, hidden_states], Original ATen: [aten.embedding, aten.mul, aten.arange, aten.add]
# Source node to ATen node mapping:
#   embed_pos => embedding_1
#   embedding => embedding
#   hidden_states => add
#   inputs_embeds => mul
#   position_ids => iota
# Graph fragment:
#   %arg255_1 : Tensor "i64[2, 32][32, 1]cuda:0" = PlaceHolder[target=arg255_1]
#   %_frozen_param0 : Tensor "f32[58101, 512][512, 1]cuda:0" = PlaceHolder[target=_frozen_param0]
#   %_frozen_param1 : Tensor "f32[512, 512][512, 1]cuda:0" = PlaceHolder[target=_frozen_param1]
#   %embedding : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%arg0_1, %arg255_1, 58100), kwargs = {})
#   %mul : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%embedding, 22.627416997969522), kwargs = {})
#   %iota : Tensor "i64[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (32,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %embedding_1 : Tensor "f32[32, 512][512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%arg1_1, %iota), kwargs = {})
#   %add : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul, %embedding_1), kwargs = {})
#   return %add
triton_poi_fused_add_arange_embedding_mul_0 = async_compile.triton('triton_poi_fused_add_arange_embedding_mul_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_arange_embedding_mul_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 328192}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_arange_embedding_mul_0(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 32768
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x3 = xindex // 512
    x0 = (xindex % 512)
    x4 = (xindex % 16384)
    x5 = xindex
    tmp0 = tl.load(in_ptr0 + (x3), None, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr2 + (x4), None, eviction_policy='evict_last')
    tl.device_assert((0 <= tmp0) & (tmp0 < 58101), "index out of bounds: 0 <= tmp0 < 58101")
    tmp2 = tl.load(in_ptr1 + (x0 + 512*tmp0), None)
    tmp3 = tl.full([1], 22.627416997969522, tl.float32)
    tmp4 = tmp2 * tmp3
    tmp6 = tmp4 + tmp5
    tl.store(out_ptr0 + (x5), tmp6, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/h2/ch2eaqyiv3byykpgesci7fslt34npbmwlimqmdyv22ogisppgt4p.py
# Topologically Sorted Source Nodes: [attn_output_4, hidden_states_3, hidden_states_4], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   attn_output_4 => add_tensor_41, view_12
#   hidden_states_3 => add_1
#   hidden_states_4 => add_2, add_3, mul_1, mul_2, rsqrt, sub, var_mean
# Graph fragment:
#   %add : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0" = PlaceHolder[target=add]
#   %_frozen_param9 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param9]
#   %mm_default_41 : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=mm_default_41]
#   %getitem_5 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=getitem_5]
#   %buf9 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf9]
#   %_frozen_param10 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param10]
#   %_frozen_param11 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param11]
#   %add_tensor_41 : Tensor "f32[64, 512][512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg9_1, %mm_default_41), kwargs = {})
#   %view_12 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_41, [2, 32, 512]), kwargs = {})
#   %add_1 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add, %view_12), kwargs = {})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_1, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_1, %getitem_5), kwargs = {})
#   %add_2 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_4, 1e-05), kwargs = {})
#   %rsqrt : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_2,), kwargs = {})
#   %mul_1 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_2 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_1, %arg10_1), kwargs = {})
#   %add_3 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_2, %arg11_1), kwargs = {})
#   return %getitem_5,%buf9,%add_3
triton_per_fused__unsafe_view_add_addmm_native_layer_norm_1 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_native_layer_norm_1', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_native_layer_norm_1', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 530432}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_native_layer_norm_1(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp1 = tl.load(in_ptr0 + (r0_1), None, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr1 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp27 = tl.load(in_ptr2 + (r0_1), None, eviction_policy='evict_last')
    tmp29 = tl.load(in_ptr3 + (r0_1), None, eviction_policy='evict_last')
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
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
    tmp23 = tl.full([1, 1], 1e-05, tl.float32)
    tmp24 = tmp22 + tmp23
    tmp25 = libdevice.rsqrt(tmp24)
    tmp26 = tmp20 * tmp25
    tmp28 = tmp26 * tmp27
    tmp30 = tmp28 + tmp29
    tl.store(in_out_ptr0 + (r0_1 + 512*x0), tmp30, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/3x/c3xeyxwslj2peubqyyjnw34by73p5lwshp54pcnl4rcrvcyhux5y.py
# Topologically Sorted Source Nodes: [linear_4, hidden_states_5], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu]
# Source node to ATen node mapping:
#   hidden_states_5 => add_4, div, exp, neg
#   linear_4 => add_tensor_40, view_14
# Graph fragment:
#   %_frozen_param13 : Tensor "f32[2048][1]cuda:0" = PlaceHolder[target=_frozen_param13]
#   %mm_default_40 : Tensor "f32[64, 2048][2048, 1]cuda:0" = PlaceHolder[target=mm_default_40]
#   %add_tensor_40 : Tensor "f32[64, 2048][2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg13_1, %mm_default_40), kwargs = {})
#   %view_14 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_40, [2, 32, 2048]), kwargs = {})
#   %neg : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%view_14,), kwargs = {})
#   %exp : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg,), kwargs = {})
#   %add_4 : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp, 1), kwargs = {})
#   %div : Tensor "f32[2, 32, 2048][65536, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%view_14, %add_4), kwargs = {})
#   return %div
triton_poi_fused__unsafe_view_addmm_silu_2 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_silu_2', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_silu_2', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1581056}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_silu_2(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 131072
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 2048)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_out_ptr0 + (x2), None)
    tmp2 = tmp0 + tmp1
    tmp3 = -tmp2
    tmp4 = libdevice.exp(tmp3)
    tmp5 = tl.full([1], 1.0, tl.float32)
    tmp6 = tmp4 + tmp5
    tmp7 = (tmp2 / tmp6)
    tl.store(in_out_ptr0 + (x2), tmp7, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/cq/ccqcawzxljr3av7nyy3vuu62n4j56rtecvzao7vvpsici6xsv276.py
# Topologically Sorted Source Nodes: [getitem, inputs_embeds_1, inputs_embeds_2, position_ids_1, position_ids_2, hidden_states_56], Original ATen: [aten.slice, aten.embedding, aten.mul, aten.add]
# Source node to ATen node mapping:
#   getitem => slice_1
#   hidden_states_56 => add_44
#   inputs_embeds_1 => embedding_2
#   inputs_embeds_2 => mul_25
#   position_ids_1 => iota_1
#   position_ids_2 => embedding_3
# Graph fragment:
#   %arg255_1 : Tensor "i64[2, 32][32, 1]cuda:0" = PlaceHolder[target=arg255_1]
#   %_frozen_param0 : Tensor "f32[58101, 512][512, 1]cuda:0" = PlaceHolder[target=_frozen_param0]
#   %_frozen_param98 : Tensor "f32[512, 512][512, 1]cuda:0" = PlaceHolder[target=_frozen_param98]
#   %slice_1 : Tensor "i64[2, 16][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg255_1, 1, 0, 16), kwargs = {})
#   %embedding_2 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%arg0_1, %slice_1, 58100), kwargs = {})
#   %mul_25 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%embedding_2, 22.627416997969522), kwargs = {})
#   %iota_1 : Tensor "i64[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (16,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %embedding_3 : Tensor "f32[16, 512][512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%arg98_1, %iota_1), kwargs = {})
#   %add_44 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_25, %embedding_3), kwargs = {})
#   return %add_44
triton_poi_fused_add_embedding_mul_slice_3 = async_compile.triton('triton_poi_fused_add_embedding_mul_slice_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_embedding_mul_slice_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 164096}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_embedding_mul_slice_3(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 16384
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x1 = ((xindex // 512) % 16)
    x2 = xindex // 8192
    x0 = (xindex % 512)
    x4 = (xindex % 8192)
    x5 = xindex
    tmp0 = tl.load(in_ptr0 + (x1 + 32*x2), None, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr2 + (x4), None, eviction_policy='evict_last')
    tl.device_assert((0 <= tmp0) & (tmp0 < 58101), "index out of bounds: 0 <= tmp0 < 58101")
    tmp2 = tl.load(in_ptr1 + (x0 + 512*tmp0), None)
    tmp3 = tl.full([1], 22.627416997969522, tl.float32)
    tmp4 = tmp2 * tmp3
    tmp6 = tmp4 + tmp5
    tl.store(out_ptr0 + (x5), tmp6, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/d2/cd2lkiq2ompzuginggigo4mqwlkbfhge3ropocfhzhktyrhsgeg5.py
# Topologically Sorted Source Nodes: [attn_output_34, hidden_states_59, hidden_states_60], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   attn_output_34 => add_tensor_23, view_114
#   hidden_states_59 => add_45
#   hidden_states_60 => add_46, add_47, mul_26, mul_27, rsqrt_12, sub_12, var_mean_12
# Graph fragment:
#   %add_44 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0" = PlaceHolder[target=add_44]
#   %_frozen_param106 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param106]
#   %mm_default_23 : Tensor "f32[32, 512][512, 1]cuda:0" = PlaceHolder[target=mm_default_23]
#   %getitem_53 : Tensor "f32[2, 16, 1][16, 1, 32]cuda:0" = PlaceHolder[target=getitem_53]
#   %buf117 : Tensor "f32[2, 16, 1][16, 1, 32]cuda:0" = PlaceHolder[target=buf117]
#   %_frozen_param107 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param107]
#   %_frozen_param108 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=_frozen_param108]
#   %add_tensor_23 : Tensor "f32[32, 512][512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg106_1, %mm_default_23), kwargs = {})
#   %view_114 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_23, [2, 16, 512]), kwargs = {})
#   %add_45 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_44, %view_114), kwargs = {})
#   %var_mean_12 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_45, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_12 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_45, %getitem_53), kwargs = {})
#   %add_46 : Tensor "f32[2, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_52, 1e-05), kwargs = {})
#   %rsqrt_12 : Tensor "f32[2, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_46,), kwargs = {})
#   %mul_26 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_12, %rsqrt_12), kwargs = {})
#   %mul_27 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_26, %arg107_1), kwargs = {})
#   %add_47 : Tensor "f32[2, 16, 512][8192, 512, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_27, %arg108_1), kwargs = {})
#   return %getitem_53,%buf117,%add_47
triton_per_fused__unsafe_view_add_addmm_native_layer_norm_4 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_native_layer_norm_4', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_native_layer_norm_4', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 268288}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_native_layer_norm_4(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp1 = tl.load(in_ptr0 + (r0_1), None, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr1 + (r0_1 + 512*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp27 = tl.load(in_ptr2 + (r0_1), None, eviction_policy='evict_last')
    tmp29 = tl.load(in_ptr3 + (r0_1), None, eviction_policy='evict_last')
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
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
    tmp23 = tl.full([1, 1], 1e-05, tl.float32)
    tmp24 = tmp22 + tmp23
    tmp25 = libdevice.rsqrt(tmp24)
    tmp26 = tmp20 * tmp25
    tmp28 = tmp26 * tmp27
    tmp30 = tmp28 + tmp29
    tl.store(in_out_ptr0 + (r0_1 + 512*x0), tmp30, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/pe/cpewa6zeuzsfbrv5fjohbacqltvcstemc6tvf27t56hzdmpoucns.py
# Topologically Sorted Source Nodes: [linear_44, hidden_states_64], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu]
# Source node to ATen node mapping:
#   hidden_states_64 => add_51, div_6, exp_6, neg_6
#   linear_44 => add_tensor_21, view_129
# Graph fragment:
#   %_frozen_param120 : Tensor "f32[2048][1]cuda:0" = PlaceHolder[target=_frozen_param120]
#   %mm_default_21 : Tensor "f32[32, 2048][2048, 1]cuda:0" = PlaceHolder[target=mm_default_21]
#   %add_tensor_21 : Tensor "f32[32, 2048][2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg120_1, %mm_default_21), kwargs = {})
#   %view_129 : Tensor "f32[2, 16, 2048][32768, 2048, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_21, [2, 16, 2048]), kwargs = {})
#   %neg_6 : Tensor "f32[2, 16, 2048][32768, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%view_129,), kwargs = {})
#   %exp_6 : Tensor "f32[2, 16, 2048][32768, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_6,), kwargs = {})
#   %add_51 : Tensor "f32[2, 16, 2048][32768, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_6, 1), kwargs = {})
#   %div_6 : Tensor "f32[2, 16, 2048][32768, 2048, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%view_129, %add_51), kwargs = {})
#   return %div_6
triton_poi_fused__unsafe_view_addmm_silu_5 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_silu_5', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_silu_5', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 794624}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_silu_5(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 65536
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 2048)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_out_ptr0 + (x2), None)
    tmp2 = tmp0 + tmp1
    tmp3 = -tmp2
    tmp4 = libdevice.exp(tmp3)
    tmp5 = tl.full([1], 1.0, tl.float32)
    tmp6 = tmp4 + tmp5
    tmp7 = (tmp2 / tmp6)
    tl.store(in_out_ptr0 + (x2), tmp7, None)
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
        arg255_1, = args
        args.clear()
        assert_size_stride(arg255_1, (2, 32), (32, 1), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg255_1 = copy_if_misaligned(arg255_1)
            buf0 = empty_strided_cuda((2, 32, 512), (16384, 512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [embedding, inputs_embeds, position_ids, embed_pos, hidden_states], Original ATen: [aten.embedding, aten.mul, aten.arange, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_arange_embedding_mul_0.run(arg255_1, _frozen_param0, _frozen_param1, buf0, 32768, stream=raw_stream0)
            buf1 = empty_strided_cuda((64, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [embedding, inputs_embeds, position_ids, embed_pos, hidden_states, linear], Original ATen: [aten.embedding, aten.mul, aten.arange, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param351, reinterpret_tensor(buf0, (64, 512), (512, 1), 0), _frozen_param352, alpha=1, beta=1, out=buf1)
            # Topologically Sorted Source Nodes: [linear, view, query_states, key_states, view_1, key_states_1, value_states, view_2, value_states_1, attn_output], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf2 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf1, (2, 8, 32, 64), (49152, 64, 1536, 1), 512), reinterpret_tensor(buf1, (2, 8, 32, 64), (49152, 64, 1536, 1), 1024), reinterpret_tensor(buf1, (2, 8, 32, 64), (49152, 64, 1536, 1), 0), None, False, scale=0.125)
            buf3 = buf2[0]
            assert_tensor_metadata(buf3, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf3, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf2
            buf7 = empty_strided_cuda((64, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_3, reshape_1, attn_output_4], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf3, (64, 512), (512, 1), 0), _frozen_param258, out=buf7)
            del buf3
            buf11 = buf0; del buf0  # reuse
            # Topologically Sorted Source Nodes: [attn_output_4, hidden_states_3, hidden_states_4], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_1.run(buf11, _frozen_param9, buf7, _frozen_param10, _frozen_param11, 64, 512, stream=raw_stream0)
            buf12 = empty_strided_cuda((64, 2048), (2048, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_4], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf11, (64, 512), (512, 1), 0), _frozen_param259, out=buf12)
            buf13 = reinterpret_tensor(buf12, (2, 32, 2048), (65536, 2048, 1), 0); del buf12  # reuse
            # Topologically Sorted Source Nodes: [linear_4, hidden_states_5], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_silu_2.run(buf13, _frozen_param13, 131072, stream=raw_stream0)
            buf14 = buf7; del buf7  # reuse
            # Topologically Sorted Source Nodes: [linear_4, hidden_states_5, hidden_states_7], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf13, (64, 2048), (2048, 1), 0), _frozen_param260, out=buf14)
            buf18 = buf11; del buf11  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_7, hidden_states_9, hidden_states_10], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_1.run(buf18, _frozen_param15, buf14, _frozen_param16, _frozen_param17, 64, 512, stream=raw_stream0)
            buf19 = buf1; del buf1  # reuse
            # Topologically Sorted Source Nodes: [linear_6], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param353, reinterpret_tensor(buf18, (64, 512), (512, 1), 0), _frozen_param354, alpha=1, beta=1, out=buf19)
            # Topologically Sorted Source Nodes: [linear_6, view_3, query_states_1, key_states_2, view_4, key_states_3, value_states_2, view_5, value_states_3, attn_output_5], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf20 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf19, (2, 8, 32, 64), (49152, 64, 1536, 1), 512), reinterpret_tensor(buf19, (2, 8, 32, 64), (49152, 64, 1536, 1), 1024), reinterpret_tensor(buf19, (2, 8, 32, 64), (49152, 64, 1536, 1), 0), None, False, scale=0.125)
            buf21 = buf20[0]
            assert_tensor_metadata(buf21, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf21, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf20
            buf25 = buf14; del buf14  # reuse
            # Topologically Sorted Source Nodes: [transpose_7, reshape_3, attn_output_9], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf21, (64, 512), (512, 1), 0), _frozen_param264, out=buf25)
            del buf21
            buf29 = buf18; del buf18  # reuse
            # Topologically Sorted Source Nodes: [attn_output_9, hidden_states_12, hidden_states_13], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_1.run(buf29, _frozen_param25, buf25, _frozen_param26, _frozen_param27, 64, 512, stream=raw_stream0)
            buf30 = reinterpret_tensor(buf13, (64, 2048), (2048, 1), 0); del buf13  # reuse
            # Topologically Sorted Source Nodes: [linear_10], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf29, (64, 512), (512, 1), 0), _frozen_param265, out=buf30)
            buf31 = reinterpret_tensor(buf30, (2, 32, 2048), (65536, 2048, 1), 0); del buf30  # reuse
            # Topologically Sorted Source Nodes: [linear_10, hidden_states_14], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_silu_2.run(buf31, _frozen_param29, 131072, stream=raw_stream0)
            buf32 = buf25; del buf25  # reuse
            # Topologically Sorted Source Nodes: [linear_10, hidden_states_14, hidden_states_16], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf31, (64, 2048), (2048, 1), 0), _frozen_param266, out=buf32)
            buf36 = buf29; del buf29  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_16, hidden_states_18, hidden_states_19], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_1.run(buf36, _frozen_param31, buf32, _frozen_param32, _frozen_param33, 64, 512, stream=raw_stream0)
            buf37 = buf19; del buf19  # reuse
            # Topologically Sorted Source Nodes: [linear_12], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param355, reinterpret_tensor(buf36, (64, 512), (512, 1), 0), _frozen_param356, alpha=1, beta=1, out=buf37)
            # Topologically Sorted Source Nodes: [linear_12, view_6, query_states_2, key_states_4, view_7, key_states_5, value_states_4, view_8, value_states_5, attn_output_10], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf38 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf37, (2, 8, 32, 64), (49152, 64, 1536, 1), 512), reinterpret_tensor(buf37, (2, 8, 32, 64), (49152, 64, 1536, 1), 1024), reinterpret_tensor(buf37, (2, 8, 32, 64), (49152, 64, 1536, 1), 0), None, False, scale=0.125)
            buf39 = buf38[0]
            assert_tensor_metadata(buf39, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf39, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf38
            buf43 = buf32; del buf32  # reuse
            # Topologically Sorted Source Nodes: [transpose_11, reshape_5, attn_output_14], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf39, (64, 512), (512, 1), 0), _frozen_param270, out=buf43)
            del buf39
            buf47 = buf36; del buf36  # reuse
            # Topologically Sorted Source Nodes: [attn_output_14, hidden_states_21, hidden_states_22], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_1.run(buf47, _frozen_param41, buf43, _frozen_param42, _frozen_param43, 64, 512, stream=raw_stream0)
            buf48 = reinterpret_tensor(buf31, (64, 2048), (2048, 1), 0); del buf31  # reuse
            # Topologically Sorted Source Nodes: [linear_16], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf47, (64, 512), (512, 1), 0), _frozen_param271, out=buf48)
            buf49 = reinterpret_tensor(buf48, (2, 32, 2048), (65536, 2048, 1), 0); del buf48  # reuse
            # Topologically Sorted Source Nodes: [linear_16, hidden_states_23], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_silu_2.run(buf49, _frozen_param45, 131072, stream=raw_stream0)
            buf50 = buf43; del buf43  # reuse
            # Topologically Sorted Source Nodes: [linear_16, hidden_states_23, hidden_states_25], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf49, (64, 2048), (2048, 1), 0), _frozen_param272, out=buf50)
            buf54 = buf47; del buf47  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_25, hidden_states_27, hidden_states_28], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_1.run(buf54, _frozen_param47, buf50, _frozen_param48, _frozen_param49, 64, 512, stream=raw_stream0)
            buf55 = buf37; del buf37  # reuse
            # Topologically Sorted Source Nodes: [linear_18], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param357, reinterpret_tensor(buf54, (64, 512), (512, 1), 0), _frozen_param358, alpha=1, beta=1, out=buf55)
            # Topologically Sorted Source Nodes: [linear_18, view_9, query_states_3, key_states_6, view_10, key_states_7, value_states_6, view_11, value_states_7, attn_output_15], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf56 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf55, (2, 8, 32, 64), (49152, 64, 1536, 1), 512), reinterpret_tensor(buf55, (2, 8, 32, 64), (49152, 64, 1536, 1), 1024), reinterpret_tensor(buf55, (2, 8, 32, 64), (49152, 64, 1536, 1), 0), None, False, scale=0.125)
            buf57 = buf56[0]
            assert_tensor_metadata(buf57, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf57, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf56
            buf61 = buf50; del buf50  # reuse
            # Topologically Sorted Source Nodes: [transpose_15, reshape_7, attn_output_19], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf57, (64, 512), (512, 1), 0), _frozen_param276, out=buf61)
            del buf57
            buf65 = buf54; del buf54  # reuse
            # Topologically Sorted Source Nodes: [attn_output_19, hidden_states_30, hidden_states_31], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_1.run(buf65, _frozen_param57, buf61, _frozen_param58, _frozen_param59, 64, 512, stream=raw_stream0)
            buf66 = reinterpret_tensor(buf49, (64, 2048), (2048, 1), 0); del buf49  # reuse
            # Topologically Sorted Source Nodes: [linear_22], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf65, (64, 512), (512, 1), 0), _frozen_param277, out=buf66)
            buf67 = reinterpret_tensor(buf66, (2, 32, 2048), (65536, 2048, 1), 0); del buf66  # reuse
            # Topologically Sorted Source Nodes: [linear_22, hidden_states_32], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_silu_2.run(buf67, _frozen_param61, 131072, stream=raw_stream0)
            buf68 = buf61; del buf61  # reuse
            # Topologically Sorted Source Nodes: [linear_22, hidden_states_32, hidden_states_34], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf67, (64, 2048), (2048, 1), 0), _frozen_param278, out=buf68)
            buf72 = buf65; del buf65  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_34, hidden_states_36, hidden_states_37], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_1.run(buf72, _frozen_param63, buf68, _frozen_param64, _frozen_param65, 64, 512, stream=raw_stream0)
            buf73 = buf55; del buf55  # reuse
            # Topologically Sorted Source Nodes: [linear_24], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param359, reinterpret_tensor(buf72, (64, 512), (512, 1), 0), _frozen_param360, alpha=1, beta=1, out=buf73)
            # Topologically Sorted Source Nodes: [linear_24, view_12, query_states_4, key_states_8, view_13, key_states_9, value_states_8, view_14, value_states_9, attn_output_20], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf74 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf73, (2, 8, 32, 64), (49152, 64, 1536, 1), 512), reinterpret_tensor(buf73, (2, 8, 32, 64), (49152, 64, 1536, 1), 1024), reinterpret_tensor(buf73, (2, 8, 32, 64), (49152, 64, 1536, 1), 0), None, False, scale=0.125)
            buf75 = buf74[0]
            assert_tensor_metadata(buf75, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf75, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf74
            buf79 = buf68; del buf68  # reuse
            # Topologically Sorted Source Nodes: [transpose_19, reshape_9, attn_output_24], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf75, (64, 512), (512, 1), 0), _frozen_param282, out=buf79)
            del buf75
            buf83 = buf72; del buf72  # reuse
            # Topologically Sorted Source Nodes: [attn_output_24, hidden_states_39, hidden_states_40], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_1.run(buf83, _frozen_param73, buf79, _frozen_param74, _frozen_param75, 64, 512, stream=raw_stream0)
            buf84 = reinterpret_tensor(buf67, (64, 2048), (2048, 1), 0); del buf67  # reuse
            # Topologically Sorted Source Nodes: [linear_28], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf83, (64, 512), (512, 1), 0), _frozen_param283, out=buf84)
            buf85 = reinterpret_tensor(buf84, (2, 32, 2048), (65536, 2048, 1), 0); del buf84  # reuse
            # Topologically Sorted Source Nodes: [linear_28, hidden_states_41], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_silu_2.run(buf85, _frozen_param77, 131072, stream=raw_stream0)
            buf86 = buf79; del buf79  # reuse
            # Topologically Sorted Source Nodes: [linear_28, hidden_states_41, hidden_states_43], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf85, (64, 2048), (2048, 1), 0), _frozen_param284, out=buf86)
            buf90 = buf83; del buf83  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_43, hidden_states_45, hidden_states_46], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_1.run(buf90, _frozen_param79, buf86, _frozen_param80, _frozen_param81, 64, 512, stream=raw_stream0)
            buf91 = buf73; del buf73  # reuse
            # Topologically Sorted Source Nodes: [linear_30], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param361, reinterpret_tensor(buf90, (64, 512), (512, 1), 0), _frozen_param362, alpha=1, beta=1, out=buf91)
            # Topologically Sorted Source Nodes: [linear_30, view_15, query_states_5, key_states_10, view_16, key_states_11, value_states_10, view_17, value_states_11, attn_output_25], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf92 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf91, (2, 8, 32, 64), (49152, 64, 1536, 1), 512), reinterpret_tensor(buf91, (2, 8, 32, 64), (49152, 64, 1536, 1), 1024), reinterpret_tensor(buf91, (2, 8, 32, 64), (49152, 64, 1536, 1), 0), None, False, scale=0.125)
            buf93 = buf92[0]
            assert_tensor_metadata(buf93, (2, 8, 32, 64), (16384, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf93, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf92
            buf97 = buf86; del buf86  # reuse
            # Topologically Sorted Source Nodes: [transpose_23, reshape_11, attn_output_29], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf93, (64, 512), (512, 1), 0), _frozen_param288, out=buf97)
            del buf93
            buf101 = buf90; del buf90  # reuse
            # Topologically Sorted Source Nodes: [attn_output_29, hidden_states_48, hidden_states_49], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_1.run(buf101, _frozen_param89, buf97, _frozen_param90, _frozen_param91, 64, 512, stream=raw_stream0)
            buf102 = reinterpret_tensor(buf85, (64, 2048), (2048, 1), 0); del buf85  # reuse
            # Topologically Sorted Source Nodes: [linear_34], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf101, (64, 512), (512, 1), 0), _frozen_param289, out=buf102)
            buf103 = reinterpret_tensor(buf102, (2, 32, 2048), (65536, 2048, 1), 0); del buf102  # reuse
            # Topologically Sorted Source Nodes: [linear_34, hidden_states_50], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_silu_2.run(buf103, _frozen_param93, 131072, stream=raw_stream0)
            buf104 = buf97; del buf97  # reuse
            # Topologically Sorted Source Nodes: [linear_34, hidden_states_50, hidden_states_52], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf103, (64, 2048), (2048, 1), 0), _frozen_param290, out=buf104)
            del buf103
            buf119 = buf101; del buf101  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_52, hidden_states_54, hidden_states_55], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_1.run(buf119, _frozen_param95, buf104, _frozen_param96, _frozen_param97, 64, 512, stream=raw_stream0)
            del buf104
            buf108 = empty_strided_cuda((2, 16, 512), (8192, 512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [getitem, inputs_embeds_1, inputs_embeds_2, position_ids_1, position_ids_2, hidden_states_56], Original ATen: [aten.slice, aten.embedding, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_embedding_mul_slice_3.run(arg255_1, _frozen_param0, _frozen_param98, buf108, 16384, stream=raw_stream0)
            del arg255_1
            buf109 = empty_strided_cuda((32, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [getitem, inputs_embeds_1, inputs_embeds_2, position_ids_1, position_ids_2, hidden_states_56, linear_36], Original ATen: [aten.slice, aten.embedding, aten.mul, aten.add, aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param363, reinterpret_tensor(buf108, (32, 512), (512, 1), 0), _frozen_param364, alpha=1, beta=1, out=buf109)
            # Topologically Sorted Source Nodes: [linear_36, view_18, query_states_6, key_states_12, view_19, key_states_13, value_states_12, view_20, value_states_13, attn_output_30], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf110 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf109, (2, 8, 16, 64), (24576, 64, 1536, 1), 512), reinterpret_tensor(buf109, (2, 8, 16, 64), (24576, 64, 1536, 1), 1024), reinterpret_tensor(buf109, (2, 8, 16, 64), (24576, 64, 1536, 1), 0), None, False, 0.0, True, scale=0.125)
            del buf109
            buf111 = buf110[0]
            assert_tensor_metadata(buf111, (2, 8, 16, 64), (8192, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf111, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf110
            buf115 = empty_strided_cuda((32, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_27, reshape_13, attn_output_34], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf111, (32, 512), (512, 1), 0), _frozen_param294, out=buf115)
            del buf111
            buf124 = buf108; del buf108  # reuse
            # Topologically Sorted Source Nodes: [attn_output_34, hidden_states_59, hidden_states_60], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_4.run(buf124, _frozen_param106, buf115, _frozen_param107, _frozen_param108, 32, 512, stream=raw_stream0)
            buf120 = buf91; del buf91  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_52, hidden_states_54, hidden_states_55, key_states_14], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view]
            extern_kernels.addmm(_frozen_param374, reinterpret_tensor(buf119, (64, 512), (512, 1), 0), _frozen_param377, alpha=1, beta=1, out=buf120)
            buf121 = empty_strided_cuda((64, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_52, hidden_states_54, hidden_states_55, key_states_14], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view]
            extern_kernels.addmm(_frozen_param371, reinterpret_tensor(buf119, (64, 512), (512, 1), 0), _frozen_param378, alpha=1, beta=1, out=buf121)
            buf122 = empty_strided_cuda((64, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_52, hidden_states_54, hidden_states_55, key_states_14], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view]
            extern_kernels.addmm(_frozen_param368, reinterpret_tensor(buf119, (64, 512), (512, 1), 0), _frozen_param381, alpha=1, beta=1, out=buf122)
            buf123 = empty_strided_cuda((64, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_52, hidden_states_54, hidden_states_55, key_states_14], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view]
            extern_kernels.addmm(_frozen_param365, reinterpret_tensor(buf119, (64, 512), (512, 1), 0), _frozen_param382, alpha=1, beta=1, out=buf123)
            del buf119
            buf125 = buf115; del buf115  # reuse
            # Topologically Sorted Source Nodes: [linear_40], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param110, reinterpret_tensor(buf124, (32, 512), (512, 1), 0), _frozen_param295, alpha=1, beta=1, out=buf125)
            # Topologically Sorted Source Nodes: [linear_40, view_21, query_states_7, key_states_14, view_22, key_states_15, value_states_14, view_23, value_states_15, attn_output_35], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf126 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf125, (2, 8, 16, 64), (8192, 64, 512, 1), 0), reinterpret_tensor(buf123, (2, 8, 32, 64), (49152, 64, 1536, 1), 512), reinterpret_tensor(buf123, (2, 8, 32, 64), (49152, 64, 1536, 1), 1024), None, False, scale=0.125)
            buf127 = buf126[0]
            assert_tensor_metadata(buf127, (2, 8, 16, 64), (8192, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf127, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf126
            buf131 = buf125; del buf125  # reuse
            # Topologically Sorted Source Nodes: [transpose_31, reshape_15, attn_output_39], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf127, (32, 512), (512, 1), 0), _frozen_param298, out=buf131)
            del buf127
            buf135 = buf124; del buf124  # reuse
            # Topologically Sorted Source Nodes: [attn_output_39, hidden_states_62, hidden_states_63], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_4.run(buf135, _frozen_param116, buf131, _frozen_param117, _frozen_param118, 32, 512, stream=raw_stream0)
            del buf131
            buf136 = empty_strided_cuda((32, 2048), (2048, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_44], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf135, (32, 512), (512, 1), 0), _frozen_param299, out=buf136)
            buf137 = reinterpret_tensor(buf136, (2, 16, 2048), (32768, 2048, 1), 0); del buf136  # reuse
            # Topologically Sorted Source Nodes: [linear_44, hidden_states_64], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_silu_5.run(buf137, _frozen_param120, 65536, stream=raw_stream0)
            buf138 = empty_strided_cuda((32, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_44, hidden_states_64, hidden_states_66], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf137, (32, 2048), (2048, 1), 0), _frozen_param300, out=buf138)
            del buf137
            buf142 = buf135; del buf135  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_66, hidden_states_68, hidden_states_69], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_4.run(buf142, _frozen_param122, buf138, _frozen_param123, _frozen_param124, 32, 512, stream=raw_stream0)
            buf143 = empty_strided_cuda((32, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_46], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param366, reinterpret_tensor(buf142, (32, 512), (512, 1), 0), _frozen_param367, alpha=1, beta=1, out=buf143)
            # Topologically Sorted Source Nodes: [linear_46, view_24, query_states_8, key_states_16, view_25, key_states_17, value_states_16, view_26, value_states_17, attn_output_40], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf144 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf143, (2, 8, 16, 64), (24576, 64, 1536, 1), 512), reinterpret_tensor(buf143, (2, 8, 16, 64), (24576, 64, 1536, 1), 1024), reinterpret_tensor(buf143, (2, 8, 16, 64), (24576, 64, 1536, 1), 0), None, False, 0.0, True, scale=0.125)
            del buf143
            buf145 = buf144[0]
            assert_tensor_metadata(buf145, (2, 8, 16, 64), (8192, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf145, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf144
            buf149 = buf138; del buf138  # reuse
            # Topologically Sorted Source Nodes: [transpose_35, reshape_17, attn_output_44], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf145, (32, 512), (512, 1), 0), _frozen_param304, out=buf149)
            del buf145
            buf153 = buf142; del buf142  # reuse
            # Topologically Sorted Source Nodes: [attn_output_44, hidden_states_71, hidden_states_72], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_4.run(buf153, _frozen_param132, buf149, _frozen_param133, _frozen_param134, 32, 512, stream=raw_stream0)
            buf154 = buf149; del buf149  # reuse
            # Topologically Sorted Source Nodes: [linear_50], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param136, reinterpret_tensor(buf153, (32, 512), (512, 1), 0), _frozen_param305, alpha=1, beta=1, out=buf154)
            # Topologically Sorted Source Nodes: [linear_50, view_27, query_states_9, key_states_18, view_28, key_states_19, value_states_18, view_29, value_states_19, attn_output_45], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf155 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf154, (2, 8, 16, 64), (8192, 64, 512, 1), 0), reinterpret_tensor(buf122, (2, 8, 32, 64), (49152, 64, 1536, 1), 512), reinterpret_tensor(buf122, (2, 8, 32, 64), (49152, 64, 1536, 1), 1024), None, False, scale=0.125)
            buf156 = buf155[0]
            assert_tensor_metadata(buf156, (2, 8, 16, 64), (8192, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf156, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf155
            buf160 = buf154; del buf154  # reuse
            # Topologically Sorted Source Nodes: [transpose_39, reshape_19, attn_output_49], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf156, (32, 512), (512, 1), 0), _frozen_param308, out=buf160)
            del buf156
            buf164 = buf153; del buf153  # reuse
            # Topologically Sorted Source Nodes: [attn_output_49, hidden_states_74, hidden_states_75], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_4.run(buf164, _frozen_param142, buf160, _frozen_param143, _frozen_param144, 32, 512, stream=raw_stream0)
            del buf160
            buf165 = empty_strided_cuda((32, 2048), (2048, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_54], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf164, (32, 512), (512, 1), 0), _frozen_param309, out=buf165)
            buf166 = reinterpret_tensor(buf165, (2, 16, 2048), (32768, 2048, 1), 0); del buf165  # reuse
            # Topologically Sorted Source Nodes: [linear_54, hidden_states_76], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_silu_5.run(buf166, _frozen_param146, 65536, stream=raw_stream0)
            buf167 = empty_strided_cuda((32, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_54, hidden_states_76, hidden_states_78], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf166, (32, 2048), (2048, 1), 0), _frozen_param310, out=buf167)
            del buf166
            buf171 = buf164; del buf164  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_78, hidden_states_80, hidden_states_81], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_4.run(buf171, _frozen_param148, buf167, _frozen_param149, _frozen_param150, 32, 512, stream=raw_stream0)
            buf172 = empty_strided_cuda((32, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_56], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param369, reinterpret_tensor(buf171, (32, 512), (512, 1), 0), _frozen_param370, alpha=1, beta=1, out=buf172)
            # Topologically Sorted Source Nodes: [linear_56, view_30, query_states_10, key_states_20, view_31, key_states_21, value_states_20, view_32, value_states_21, attn_output_50], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf173 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf172, (2, 8, 16, 64), (24576, 64, 1536, 1), 512), reinterpret_tensor(buf172, (2, 8, 16, 64), (24576, 64, 1536, 1), 1024), reinterpret_tensor(buf172, (2, 8, 16, 64), (24576, 64, 1536, 1), 0), None, False, 0.0, True, scale=0.125)
            del buf172
            buf174 = buf173[0]
            assert_tensor_metadata(buf174, (2, 8, 16, 64), (8192, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf174, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf173
            buf178 = buf167; del buf167  # reuse
            # Topologically Sorted Source Nodes: [transpose_43, reshape_21, attn_output_54], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf174, (32, 512), (512, 1), 0), _frozen_param314, out=buf178)
            del buf174
            buf182 = buf171; del buf171  # reuse
            # Topologically Sorted Source Nodes: [attn_output_54, hidden_states_83, hidden_states_84], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_4.run(buf182, _frozen_param158, buf178, _frozen_param159, _frozen_param160, 32, 512, stream=raw_stream0)
            buf183 = buf178; del buf178  # reuse
            # Topologically Sorted Source Nodes: [linear_60], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param162, reinterpret_tensor(buf182, (32, 512), (512, 1), 0), _frozen_param315, alpha=1, beta=1, out=buf183)
            # Topologically Sorted Source Nodes: [linear_60, view_33, query_states_11, key_states_22, view_34, key_states_23, value_states_22, view_35, value_states_23, attn_output_55], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf184 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf183, (2, 8, 16, 64), (8192, 64, 512, 1), 0), reinterpret_tensor(buf121, (2, 8, 32, 64), (49152, 64, 1536, 1), 512), reinterpret_tensor(buf121, (2, 8, 32, 64), (49152, 64, 1536, 1), 1024), None, False, scale=0.125)
            buf185 = buf184[0]
            assert_tensor_metadata(buf185, (2, 8, 16, 64), (8192, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf185, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf184
            buf189 = buf183; del buf183  # reuse
            # Topologically Sorted Source Nodes: [transpose_47, reshape_23, attn_output_59], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf185, (32, 512), (512, 1), 0), _frozen_param318, out=buf189)
            del buf185
            buf193 = buf182; del buf182  # reuse
            # Topologically Sorted Source Nodes: [attn_output_59, hidden_states_86, hidden_states_87], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_4.run(buf193, _frozen_param168, buf189, _frozen_param169, _frozen_param170, 32, 512, stream=raw_stream0)
            del buf189
            buf194 = empty_strided_cuda((32, 2048), (2048, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_64], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf193, (32, 512), (512, 1), 0), _frozen_param319, out=buf194)
            buf195 = reinterpret_tensor(buf194, (2, 16, 2048), (32768, 2048, 1), 0); del buf194  # reuse
            # Topologically Sorted Source Nodes: [linear_64, hidden_states_88], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_silu_5.run(buf195, _frozen_param172, 65536, stream=raw_stream0)
            buf196 = empty_strided_cuda((32, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_64, hidden_states_88, hidden_states_90], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf195, (32, 2048), (2048, 1), 0), _frozen_param320, out=buf196)
            del buf195
            buf200 = buf193; del buf193  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_90, hidden_states_92, hidden_states_93], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_4.run(buf200, _frozen_param174, buf196, _frozen_param175, _frozen_param176, 32, 512, stream=raw_stream0)
            buf201 = empty_strided_cuda((32, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_66], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param372, reinterpret_tensor(buf200, (32, 512), (512, 1), 0), _frozen_param373, alpha=1, beta=1, out=buf201)
            # Topologically Sorted Source Nodes: [linear_66, view_36, query_states_12, key_states_24, view_37, key_states_25, value_states_24, view_38, value_states_25, attn_output_60], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf202 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf201, (2, 8, 16, 64), (24576, 64, 1536, 1), 512), reinterpret_tensor(buf201, (2, 8, 16, 64), (24576, 64, 1536, 1), 1024), reinterpret_tensor(buf201, (2, 8, 16, 64), (24576, 64, 1536, 1), 0), None, False, 0.0, True, scale=0.125)
            del buf201
            buf203 = buf202[0]
            assert_tensor_metadata(buf203, (2, 8, 16, 64), (8192, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf203, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf202
            buf207 = buf196; del buf196  # reuse
            # Topologically Sorted Source Nodes: [transpose_51, reshape_25, attn_output_64], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf203, (32, 512), (512, 1), 0), _frozen_param324, out=buf207)
            del buf203
            buf211 = buf200; del buf200  # reuse
            # Topologically Sorted Source Nodes: [attn_output_64, hidden_states_95, hidden_states_96], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_4.run(buf211, _frozen_param184, buf207, _frozen_param185, _frozen_param186, 32, 512, stream=raw_stream0)
            buf212 = buf207; del buf207  # reuse
            # Topologically Sorted Source Nodes: [linear_70], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param188, reinterpret_tensor(buf211, (32, 512), (512, 1), 0), _frozen_param325, alpha=1, beta=1, out=buf212)
            # Topologically Sorted Source Nodes: [linear_70, view_39, query_states_13, key_states_26, view_40, key_states_27, value_states_26, view_41, value_states_27, attn_output_65], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf213 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf212, (2, 8, 16, 64), (8192, 64, 512, 1), 0), reinterpret_tensor(buf120, (2, 8, 32, 64), (49152, 64, 1536, 1), 512), reinterpret_tensor(buf120, (2, 8, 32, 64), (49152, 64, 1536, 1), 1024), None, False, scale=0.125)
            buf214 = buf213[0]
            assert_tensor_metadata(buf214, (2, 8, 16, 64), (8192, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf214, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf213
            buf218 = buf212; del buf212  # reuse
            # Topologically Sorted Source Nodes: [transpose_55, reshape_27, attn_output_69], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf214, (32, 512), (512, 1), 0), _frozen_param328, out=buf218)
            del buf214
            buf222 = buf211; del buf211  # reuse
            # Topologically Sorted Source Nodes: [attn_output_69, hidden_states_98, hidden_states_99], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_4.run(buf222, _frozen_param194, buf218, _frozen_param195, _frozen_param196, 32, 512, stream=raw_stream0)
            del buf218
            buf223 = empty_strided_cuda((32, 2048), (2048, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_74], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf222, (32, 512), (512, 1), 0), _frozen_param329, out=buf223)
            buf224 = reinterpret_tensor(buf223, (2, 16, 2048), (32768, 2048, 1), 0); del buf223  # reuse
            # Topologically Sorted Source Nodes: [linear_74, hidden_states_100], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_silu_5.run(buf224, _frozen_param198, 65536, stream=raw_stream0)
            buf225 = empty_strided_cuda((32, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_74, hidden_states_100, hidden_states_102], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf224, (32, 2048), (2048, 1), 0), _frozen_param330, out=buf225)
            del buf224
            buf229 = buf222; del buf222  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_102, hidden_states_104, hidden_states_105], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_4.run(buf229, _frozen_param200, buf225, _frozen_param201, _frozen_param202, 32, 512, stream=raw_stream0)
            buf230 = empty_strided_cuda((32, 1536), (1536, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_76], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param375, reinterpret_tensor(buf229, (32, 512), (512, 1), 0), _frozen_param376, alpha=1, beta=1, out=buf230)
            # Topologically Sorted Source Nodes: [linear_76, view_42, query_states_14, key_states_28, view_43, key_states_29, value_states_28, view_44, value_states_29, attn_output_70], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf231 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf230, (2, 8, 16, 64), (24576, 64, 1536, 1), 512), reinterpret_tensor(buf230, (2, 8, 16, 64), (24576, 64, 1536, 1), 1024), reinterpret_tensor(buf230, (2, 8, 16, 64), (24576, 64, 1536, 1), 0), None, False, 0.0, True, scale=0.125)
            buf232 = buf231[0]
            assert_tensor_metadata(buf232, (2, 8, 16, 64), (8192, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf232, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf231
            buf236 = buf225; del buf225  # reuse
            # Topologically Sorted Source Nodes: [transpose_59, reshape_29, attn_output_74], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf232, (32, 512), (512, 1), 0), _frozen_param334, out=buf236)
            del buf232
            buf240 = buf229; del buf229  # reuse
            # Topologically Sorted Source Nodes: [attn_output_74, hidden_states_107, hidden_states_108], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_4.run(buf240, _frozen_param210, buf236, _frozen_param211, _frozen_param212, 32, 512, stream=raw_stream0)
            buf241 = buf236; del buf236  # reuse
            # Topologically Sorted Source Nodes: [linear_80], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param214, reinterpret_tensor(buf240, (32, 512), (512, 1), 0), _frozen_param335, alpha=1, beta=1, out=buf241)
            # Topologically Sorted Source Nodes: [linear_80, view_45, query_states_15, key_states_30, view_46, key_states_31, value_states_30, view_47, value_states_31, attn_output_75], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf242 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf241, (2, 8, 16, 64), (8192, 64, 512, 1), 0), reinterpret_tensor(buf120, (2, 8, 32, 64), (49152, 64, 1536, 1), 0), reinterpret_tensor(buf121, (2, 8, 32, 64), (49152, 64, 1536, 1), 0), None, False, scale=0.125)
            del buf120
            del buf121
            buf243 = buf242[0]
            assert_tensor_metadata(buf243, (2, 8, 16, 64), (8192, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf243, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf242
            buf247 = buf241; del buf241  # reuse
            # Topologically Sorted Source Nodes: [transpose_63, reshape_31, attn_output_79], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf243, (32, 512), (512, 1), 0), _frozen_param338, out=buf247)
            del buf243
            buf251 = buf240; del buf240  # reuse
            # Topologically Sorted Source Nodes: [attn_output_79, hidden_states_110, hidden_states_111], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_4.run(buf251, _frozen_param220, buf247, _frozen_param221, _frozen_param222, 32, 512, stream=raw_stream0)
            buf252 = empty_strided_cuda((32, 2048), (2048, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_84], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf251, (32, 512), (512, 1), 0), _frozen_param339, out=buf252)
            buf253 = reinterpret_tensor(buf252, (2, 16, 2048), (32768, 2048, 1), 0); del buf252  # reuse
            # Topologically Sorted Source Nodes: [linear_84, hidden_states_112], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_silu_5.run(buf253, _frozen_param224, 65536, stream=raw_stream0)
            buf254 = buf247; del buf247  # reuse
            # Topologically Sorted Source Nodes: [linear_84, hidden_states_112, hidden_states_114], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf253, (32, 2048), (2048, 1), 0), _frozen_param340, out=buf254)
            buf258 = buf251; del buf251  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_114, hidden_states_116, hidden_states_117], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_4.run(buf258, _frozen_param226, buf254, _frozen_param227, _frozen_param228, 32, 512, stream=raw_stream0)
            buf259 = buf230; del buf230  # reuse
            # Topologically Sorted Source Nodes: [linear_86], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param379, reinterpret_tensor(buf258, (32, 512), (512, 1), 0), _frozen_param380, alpha=1, beta=1, out=buf259)
            # Topologically Sorted Source Nodes: [linear_86, view_48, query_states_16, key_states_32, view_49, key_states_33, value_states_32, view_50, value_states_33, attn_output_80], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf260 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf259, (2, 8, 16, 64), (24576, 64, 1536, 1), 512), reinterpret_tensor(buf259, (2, 8, 16, 64), (24576, 64, 1536, 1), 1024), reinterpret_tensor(buf259, (2, 8, 16, 64), (24576, 64, 1536, 1), 0), None, False, 0.0, True, scale=0.125)
            del buf259
            buf261 = buf260[0]
            assert_tensor_metadata(buf261, (2, 8, 16, 64), (8192, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf261, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf260
            buf265 = buf254; del buf254  # reuse
            # Topologically Sorted Source Nodes: [transpose_67, reshape_33, attn_output_84], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf261, (32, 512), (512, 1), 0), _frozen_param344, out=buf265)
            del buf261
            buf269 = buf258; del buf258  # reuse
            # Topologically Sorted Source Nodes: [attn_output_84, hidden_states_119, hidden_states_120], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_4.run(buf269, _frozen_param236, buf265, _frozen_param237, _frozen_param238, 32, 512, stream=raw_stream0)
            buf270 = buf265; del buf265  # reuse
            # Topologically Sorted Source Nodes: [linear_90], Original ATen: [aten.view, aten.addmm]
            extern_kernels.addmm(_frozen_param240, reinterpret_tensor(buf269, (32, 512), (512, 1), 0), _frozen_param345, alpha=1, beta=1, out=buf270)
            # Topologically Sorted Source Nodes: [linear_90, view_51, query_states_17, key_states_34, view_52, key_states_35, value_states_34, view_53, value_states_35, attn_output_85], Original ATen: [aten.split_with_sizes, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf271 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf270, (2, 8, 16, 64), (8192, 64, 512, 1), 0), reinterpret_tensor(buf122, (2, 8, 32, 64), (49152, 64, 1536, 1), 0), reinterpret_tensor(buf123, (2, 8, 32, 64), (49152, 64, 1536, 1), 0), None, False, scale=0.125)
            del buf122
            del buf123
            buf272 = buf271[0]
            assert_tensor_metadata(buf272, (2, 8, 16, 64), (8192, 64, 512, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf272, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf271
            buf276 = buf270; del buf270  # reuse
            # Topologically Sorted Source Nodes: [transpose_71, reshape_35, attn_output_89], Original ATen: [aten.transpose, aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf272, (32, 512), (512, 1), 0), _frozen_param348, out=buf276)
            del buf272
            buf280 = buf269; del buf269  # reuse
            # Topologically Sorted Source Nodes: [attn_output_89, hidden_states_122, hidden_states_123], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_4.run(buf280, _frozen_param246, buf276, _frozen_param247, _frozen_param248, 32, 512, stream=raw_stream0)
            buf281 = reinterpret_tensor(buf253, (32, 2048), (2048, 1), 0); del buf253  # reuse
            # Topologically Sorted Source Nodes: [linear_94], Original ATen: [aten.view, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf280, (32, 512), (512, 1), 0), _frozen_param349, out=buf281)
            buf282 = reinterpret_tensor(buf281, (2, 16, 2048), (32768, 2048, 1), 0); del buf281  # reuse
            # Topologically Sorted Source Nodes: [linear_94, hidden_states_124], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_silu_5.run(buf282, _frozen_param250, 65536, stream=raw_stream0)
            buf283 = buf276; del buf276  # reuse
            # Topologically Sorted Source Nodes: [linear_94, hidden_states_124, hidden_states_126], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu, aten.view]
            extern_kernels.mm(reinterpret_tensor(buf282, (32, 2048), (2048, 1), 0), _frozen_param350, out=buf283)
            del buf282
            buf287 = buf280; del buf280  # reuse
            # Topologically Sorted Source Nodes: [hidden_states_126, hidden_states_128, hidden_states_129], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_4.run(buf287, _frozen_param252, buf283, _frozen_param253, _frozen_param254, 32, 512, stream=raw_stream0)
            del buf283
        return (buf287, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    global _frozen_param0
    _frozen_param0 = rand_strided((58101, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param1
    _frozen_param1 = rand_strided((512, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param9
    _frozen_param9 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param10
    _frozen_param10 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param11
    _frozen_param11 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param13
    _frozen_param13 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param15
    _frozen_param15 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param16
    _frozen_param16 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param17
    _frozen_param17 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param25
    _frozen_param25 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param26
    _frozen_param26 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param27
    _frozen_param27 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param29
    _frozen_param29 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param31
    _frozen_param31 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param32
    _frozen_param32 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param33
    _frozen_param33 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param41
    _frozen_param41 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param42
    _frozen_param42 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param43
    _frozen_param43 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param45
    _frozen_param45 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param47
    _frozen_param47 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param48
    _frozen_param48 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param49
    _frozen_param49 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param57
    _frozen_param57 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param58
    _frozen_param58 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param59
    _frozen_param59 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param61
    _frozen_param61 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param63
    _frozen_param63 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param64
    _frozen_param64 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param65
    _frozen_param65 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param73
    _frozen_param73 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param74
    _frozen_param74 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param75
    _frozen_param75 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param77
    _frozen_param77 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param79
    _frozen_param79 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param80
    _frozen_param80 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param81
    _frozen_param81 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param89
    _frozen_param89 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param90
    _frozen_param90 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param91
    _frozen_param91 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param93
    _frozen_param93 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param95
    _frozen_param95 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param96
    _frozen_param96 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param97
    _frozen_param97 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param98
    _frozen_param98 = rand_strided((512, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param106
    _frozen_param106 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param107
    _frozen_param107 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param108
    _frozen_param108 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param110
    _frozen_param110 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param116
    _frozen_param116 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param117
    _frozen_param117 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param118
    _frozen_param118 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param120
    _frozen_param120 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param122
    _frozen_param122 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param123
    _frozen_param123 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param124
    _frozen_param124 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param132
    _frozen_param132 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param133
    _frozen_param133 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param134
    _frozen_param134 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param136
    _frozen_param136 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param142
    _frozen_param142 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param143
    _frozen_param143 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param144
    _frozen_param144 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param146
    _frozen_param146 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param148
    _frozen_param148 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param149
    _frozen_param149 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param150
    _frozen_param150 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param158
    _frozen_param158 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param159
    _frozen_param159 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param160
    _frozen_param160 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param162
    _frozen_param162 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param168
    _frozen_param168 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param169
    _frozen_param169 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param170
    _frozen_param170 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param172
    _frozen_param172 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param174
    _frozen_param174 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param175
    _frozen_param175 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param176
    _frozen_param176 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param184
    _frozen_param184 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param185
    _frozen_param185 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param186
    _frozen_param186 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param188
    _frozen_param188 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param194
    _frozen_param194 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param195
    _frozen_param195 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param196
    _frozen_param196 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param198
    _frozen_param198 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param200
    _frozen_param200 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param201
    _frozen_param201 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param202
    _frozen_param202 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param210
    _frozen_param210 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param211
    _frozen_param211 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param212
    _frozen_param212 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param214
    _frozen_param214 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param220
    _frozen_param220 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param221
    _frozen_param221 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param222
    _frozen_param222 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param224
    _frozen_param224 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param226
    _frozen_param226 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param227
    _frozen_param227 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param228
    _frozen_param228 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param236
    _frozen_param236 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param237
    _frozen_param237 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param238
    _frozen_param238 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param240
    _frozen_param240 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param246
    _frozen_param246 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param247
    _frozen_param247 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param248
    _frozen_param248 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param250
    _frozen_param250 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param252
    _frozen_param252 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param253
    _frozen_param253 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param254
    _frozen_param254 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param351
    _frozen_param351 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param352
    _frozen_param352 = rand_strided((512, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param258
    _frozen_param258 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param259
    _frozen_param259 = rand_strided((512, 2048), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param260
    _frozen_param260 = rand_strided((2048, 512), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param353
    _frozen_param353 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param354
    _frozen_param354 = rand_strided((512, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param264
    _frozen_param264 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param265
    _frozen_param265 = rand_strided((512, 2048), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param266
    _frozen_param266 = rand_strided((2048, 512), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param355
    _frozen_param355 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param356
    _frozen_param356 = rand_strided((512, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param270
    _frozen_param270 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param271
    _frozen_param271 = rand_strided((512, 2048), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param272
    _frozen_param272 = rand_strided((2048, 512), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param357
    _frozen_param357 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param358
    _frozen_param358 = rand_strided((512, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param276
    _frozen_param276 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param277
    _frozen_param277 = rand_strided((512, 2048), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param278
    _frozen_param278 = rand_strided((2048, 512), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param359
    _frozen_param359 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param360
    _frozen_param360 = rand_strided((512, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param282
    _frozen_param282 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param283
    _frozen_param283 = rand_strided((512, 2048), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param284
    _frozen_param284 = rand_strided((2048, 512), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param361
    _frozen_param361 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param362
    _frozen_param362 = rand_strided((512, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param288
    _frozen_param288 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param289
    _frozen_param289 = rand_strided((512, 2048), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param290
    _frozen_param290 = rand_strided((2048, 512), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param363
    _frozen_param363 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param364
    _frozen_param364 = rand_strided((512, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param294
    _frozen_param294 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param295
    _frozen_param295 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param365
    _frozen_param365 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param298
    _frozen_param298 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param299
    _frozen_param299 = rand_strided((512, 2048), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param300
    _frozen_param300 = rand_strided((2048, 512), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param366
    _frozen_param366 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param367
    _frozen_param367 = rand_strided((512, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param304
    _frozen_param304 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param305
    _frozen_param305 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param368
    _frozen_param368 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param308
    _frozen_param308 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param309
    _frozen_param309 = rand_strided((512, 2048), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param310
    _frozen_param310 = rand_strided((2048, 512), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param369
    _frozen_param369 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param370
    _frozen_param370 = rand_strided((512, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param314
    _frozen_param314 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param315
    _frozen_param315 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param371
    _frozen_param371 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param318
    _frozen_param318 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param319
    _frozen_param319 = rand_strided((512, 2048), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param320
    _frozen_param320 = rand_strided((2048, 512), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param372
    _frozen_param372 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param373
    _frozen_param373 = rand_strided((512, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param324
    _frozen_param324 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param325
    _frozen_param325 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param374
    _frozen_param374 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param328
    _frozen_param328 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param329
    _frozen_param329 = rand_strided((512, 2048), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param330
    _frozen_param330 = rand_strided((2048, 512), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param375
    _frozen_param375 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param376
    _frozen_param376 = rand_strided((512, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param334
    _frozen_param334 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param335
    _frozen_param335 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param377
    _frozen_param377 = rand_strided((512, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param378
    _frozen_param378 = rand_strided((512, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param338
    _frozen_param338 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param339
    _frozen_param339 = rand_strided((512, 2048), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param340
    _frozen_param340 = rand_strided((2048, 512), (1, 2048), device='cuda:0', dtype=torch.float32)
    global _frozen_param379
    _frozen_param379 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    global _frozen_param380
    _frozen_param380 = rand_strided((512, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param344
    _frozen_param344 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param345
    _frozen_param345 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param381
    _frozen_param381 = rand_strided((512, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param382
    _frozen_param382 = rand_strided((512, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    global _frozen_param348
    _frozen_param348 = rand_strided((512, 512), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param349
    _frozen_param349 = rand_strided((512, 2048), (1, 512), device='cuda:0', dtype=torch.float32)
    global _frozen_param350
    _frozen_param350 = rand_strided((2048, 512), (1, 2048), device='cuda:0', dtype=torch.float32)
    arg255_1 = rand_strided((2, 32), (32, 1), device='cuda:0', dtype=torch.int64)
    return [arg255_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))


import os
os.environ['TORCHINDUCTOR_CACHE_DIR'] = '/workspace/work/survey/cache'
os.environ['TRITON_CACHE_DIR'] = '/workspace/work/survey/triton'
os.environ['TORCHINDUCTOR_COMPILE_THREADS'] = '3'
os.environ['TORCH_HOME'] = '/workspace/work/survey/torch'
os.environ.pop('TORCHDYNAMO_REPRO_AFTER', None)
os.environ.pop('TORCHDYNAMO_REPRO_LEVEL', None)

import torch
from torch import tensor, device
import torch.fx as fx
from torch._dynamo.testing import rand_strided
import math
from math import inf
import torch._inductor.inductor_prims



import torch._dynamo.config
import torch._inductor.config
import torch._functorch.config
import torch.fx.experimental._config

torch._inductor.config.fx_graph_cache = False
torch._inductor.config.fx_graph_remote_cache = False
torch._inductor.config.max_autotune = False
torch._inductor.config.freezing = False
torch._inductor.config.triton.cudagraphs = False
torch._inductor.config.trace.enabled = False
torch._inductor.config.trace.save_real_tensors = False
torch._inductor.config.trace.debug_dir = '/workspace/outputs/survey/train/tv00/Bc'
torch._inductor.config.deterministic = False
torch._functorch.config.functionalize_rng_ops = False
torch._functorch.config.enable_autograd_cache = False
torch._functorch.config.enable_remote_autograd_cache = False
torch._functorch.config.fake_tensor_allow_unsafe_data_ptr_access = True
torch._functorch.config.unlift_effect_tokens = False
torch._functorch.config.selective_decompose = False




isolate_fails_code_str = None





if "__compile_source__" in globals():
    import inspect as __after_aot_inspect
    import linecache as __after_aot_linecache
    __after_aot_filename = __after_aot_inspect.currentframe().f_code.co_filename
    __after_aot_linecache.cache[__after_aot_filename] = (
        len(__compile_source__),
        None,
        __compile_source__.splitlines(True),
        __after_aot_filename,
    )
# torch version: 2.15.0+cu132
# torch cuda version: 13.2
# torch git version: d0f2af8b66b20da4baa50644c0cd3f887a2eae2e


# CUDA Info: 
# nvcc: NVIDIA (R) Cuda compiler driver 
# Copyright (c) 2005-2025 NVIDIA Corporation 
# Built on Wed_Jul_16_07:30:01_PM_PDT_2025 
# Cuda compilation tools, release 13.0, V13.0.48 
# Build cuda_13.0.r13.0/compiler.36260728_0 

# GPU Hardware Info: 
# NVIDIA RTX PRO 4500 Blackwell : 1 

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.reset_table()

from torch.nn import *
class Repro(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()



    def forward(self, primals_1, primals_2, primals_6, primals_7, primals_8, primals_12, primals_14, primals_18, primals_20, primals_24, primals_26, primals_30, primals_32, primals_36, primals_38, primals_42, primals_44, primals_48, primals_50, primals_54, primals_56, primals_60, primals_62, primals_66, primals_67, primals_68, primals_70, primals_72, primals_76, primals_78, primals_82, primals_84, primals_88, primals_89, primals_90, primals_92, primals_94, primals_98, primals_100, primals_104, primals_106, primals_110, primals_111, primals_112, primals_114, primals_116, primals_120, primals_122, primals_126, primals_127, primals_128, primals_132, primals_133, primals_134, primals_138, primals_140, primals_144, primals_145, primals_146, primals_150, primals_151, primals_152, primals_156, primals_158, primals_162, primals_163, primals_164, primals_168, primals_169, primals_170, primals_174, primals_176, primals_180, primals_181, primals_182, primals_186, primals_187, primals_188, primals_192, primals_194, primals_198, primals_199, primals_200, primals_204, primals_205, primals_206, primals_208, primals_210, primals_214, primals_216, primals_220, primals_221, primals_222, primals_226, primals_227, primals_228, primals_230, primals_232, primals_236, primals_238, primals_242, primals_243, primals_244, primals_248, primals_249, primals_250, primals_252, primals_254, primals_258, primals_260, primals_264, primals_265, primals_266, primals_270, primals_271, primals_272, primals_274, primals_276, primals_280, primals_282, primals_286, primals_287, primals_288, primals_292, primals_293, primals_294, primals_296, primals_298, primals_302, primals_304, primals_308, primals_309, primals_310, primals_312, convolution, getitem_1, rsqrt, div, convolution_1, squeeze_4, relu, convolution_2, squeeze_7, add_16, convolution_3, squeeze_10, relu_1, convolution_4, squeeze_13, relu_2, convolution_5, squeeze_16, add_31, convolution_6, squeeze_19, relu_3, convolution_7, squeeze_22, relu_4, convolution_8, squeeze_25, add_47, convolution_9, squeeze_28, relu_5, convolution_10, getitem_21, rsqrt_10, unsqueeze_44, relu_7, unsqueeze_49, mul_80, convolution_11, squeeze_34, add_65, convolution_12, squeeze_37, relu_8, convolution_13, getitem_27, rsqrt_13, unsqueeze_62, relu_10, unsqueeze_67, mul_104, convolution_14, squeeze_43, add_84, convolution_15, squeeze_46, relu_11, convolution_16, getitem_33, rsqrt_16, unsqueeze_80, relu_13, unsqueeze_85, mul_128, convolution_17, squeeze_52, add_103, convolution_18, getitem_37, rsqrt_18, div_4, convolution_19, getitem_39, rsqrt_19, div_5, convolution_20, squeeze_61, add_120, convolution_21, getitem_43, rsqrt_21, div_6, convolution_22, getitem_45, rsqrt_22, div_7, convolution_23, squeeze_70, add_138, convolution_24, getitem_49, rsqrt_24, div_8, convolution_25, getitem_51, rsqrt_25, div_9, convolution_26, squeeze_79, add_156, convolution_27, getitem_55, rsqrt_27, div_10, convolution_28, getitem_57, rsqrt_28, div_11, convolution_29, squeeze_88, add_174, convolution_30, getitem_61, rsqrt_30, div_12, convolution_31, getitem_63, rsqrt_31, unsqueeze_146, relu_14, unsqueeze_151, mul_246, convolution_32, squeeze_97, add_194, convolution_33, getitem_67, rsqrt_33, div_15, convolution_34, getitem_69, rsqrt_34, unsqueeze_164, relu_15, unsqueeze_169, mul_272, convolution_35, squeeze_106, add_215, convolution_36, getitem_73, rsqrt_36, div_18, convolution_37, getitem_75, rsqrt_37, unsqueeze_182, relu_16, unsqueeze_187, mul_298, convolution_38, squeeze_115, add_235, convolution_39, getitem_79, rsqrt_39, div_21, convolution_40, getitem_81, rsqrt_40, unsqueeze_200, relu_17, unsqueeze_205, mul_324, convolution_41, squeeze_124, add_256, convolution_42, getitem_85, rsqrt_42, div_24, convolution_43, getitem_87, rsqrt_43, unsqueeze_218, relu_18, unsqueeze_223, mul_350, convolution_44, squeeze_133, add_277, convolution_45, getitem_91, rsqrt_45, view_32, addmm, lt, mul_367, unsqueeze_246, unsqueeze_284, unsqueeze_322, unsqueeze_360, unsqueeze_398, unsqueeze_436, unsqueeze_472, unsqueeze_508, unsqueeze_544, unsqueeze_580, unsqueeze_606, unsqueeze_618, unsqueeze_644, unsqueeze_656, unsqueeze_682, unsqueeze_694, unsqueeze_706, unsqueeze_718, unsqueeze_730, unsqueeze_742, unsqueeze_754, unsqueeze_766, unsqueeze_778, tangents_1):
        permute_1 = torch.ops.aten.permute.default(primals_312, [1, 0]);  primals_312 = None
        permute_2 = torch.ops.aten.permute.default(permute_1, [1, 0]);  permute_1 = None
        mm = torch.ops.aten.mm.default(tangents_1, permute_2);  permute_2 = None
        permute_3 = torch.ops.aten.permute.default(tangents_1, [1, 0])
        mm_1 = torch.ops.aten.mm.default(permute_3, mul_367);  permute_3 = mul_367 = None
        sum_17 = torch.ops.aten.sum.dim_IntList(tangents_1, [0], True);  tangents_1 = None
        view_33 = torch.ops.aten.view.default(sum_17, [1000]);  sum_17 = None
        convert_element_type = torch.ops.prims.convert_element_type.default(lt, torch.float32);  lt = None
        div_29 = torch.ops.aten.div.Scalar(convert_element_type, 0.8);  convert_element_type = None
        mul_368 = torch.ops.aten.mul.Tensor(mm, div_29);  mm = div_29 = None
        le = torch.ops.aten.le.Scalar(addmm, -3)
        lt_1 = torch.ops.aten.lt.Scalar(addmm, 3)
        div_30 = torch.ops.aten.div.Tensor(addmm, 3);  addmm = None
        add_285 = torch.ops.aten.add.Tensor(div_30, 0.5);  div_30 = None
        mul_369 = torch.ops.aten.mul.Tensor(mul_368, add_285);  add_285 = None
        where = torch.ops.aten.where.self(lt_1, mul_369, mul_368);  lt_1 = mul_369 = mul_368 = None
        full_default = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_1 = torch.ops.aten.where.self(le, full_default, where);  le = where = None
        permute = torch.ops.aten.permute.default(primals_310, [1, 0]);  primals_310 = None
        permute_6 = torch.ops.aten.permute.default(permute, [1, 0]);  permute = None
        mm_2 = torch.ops.aten.mm.default(where_1, permute_6);  permute_6 = None
        permute_7 = torch.ops.aten.permute.default(where_1, [1, 0])
        mm_3 = torch.ops.aten.mm.default(permute_7, view_32);  permute_7 = view_32 = None
        sum_18 = torch.ops.aten.sum.dim_IntList(where_1, [0], True);  where_1 = None
        view_34 = torch.ops.aten.view.default(sum_18, [1280]);  sum_18 = None
        view_35 = torch.ops.aten.view.default(mm_2, [2, 960, 1, 1]);  mm_2 = None
        expand = torch.ops.aten.expand.default(view_35, [2, 960, 7, 7]);  view_35 = None
        div_31 = torch.ops.aten.div.Scalar(expand, 49);  expand = None
        sub_45 = torch.ops.aten.sub.Tensor(convolution_45, getitem_91)
        mul_358 = torch.ops.aten.mul.Tensor(sub_45, rsqrt_45);  sub_45 = None
        unsqueeze_228 = torch.ops.aten.unsqueeze.default(primals_308, -1)
        unsqueeze_229 = torch.ops.aten.unsqueeze.default(unsqueeze_228, -1);  unsqueeze_228 = None
        mul_364 = torch.ops.aten.mul.Tensor(mul_358, unsqueeze_229);  mul_358 = unsqueeze_229 = None
        unsqueeze_230 = torch.ops.aten.unsqueeze.default(primals_309, -1);  primals_309 = None
        unsqueeze_231 = torch.ops.aten.unsqueeze.default(unsqueeze_230, -1);  unsqueeze_230 = None
        add_282 = torch.ops.aten.add.Tensor(mul_364, unsqueeze_231);  mul_364 = unsqueeze_231 = None
        le_1 = torch.ops.aten.le.Scalar(add_282, -3)
        lt_2 = torch.ops.aten.lt.Scalar(add_282, 3)
        div_32 = torch.ops.aten.div.Tensor(add_282, 3);  add_282 = None
        add_286 = torch.ops.aten.add.Tensor(div_32, 0.5);  div_32 = None
        mul_370 = torch.ops.aten.mul.Tensor(div_31, add_286);  add_286 = None
        where_2 = torch.ops.aten.where.self(lt_2, mul_370, div_31);  lt_2 = mul_370 = div_31 = None
        where_3 = torch.ops.aten.where.self(le_1, full_default, where_2);  le_1 = where_2 = None
        squeeze_135 = torch.ops.aten.squeeze.dims(getitem_91, [0, 2, 3]);  getitem_91 = None
        unsqueeze_232 = torch.ops.aten.unsqueeze.default(squeeze_135, 0);  squeeze_135 = None
        unsqueeze_233 = torch.ops.aten.unsqueeze.default(unsqueeze_232, 2);  unsqueeze_232 = None
        unsqueeze_234 = torch.ops.aten.unsqueeze.default(unsqueeze_233, 3);  unsqueeze_233 = None
        sum_19 = torch.ops.aten.sum.dim_IntList(where_3, [0, 2, 3])
        sub_46 = torch.ops.aten.sub.Tensor(convolution_45, unsqueeze_234);  convolution_45 = unsqueeze_234 = None
        mul_371 = torch.ops.aten.mul.Tensor(where_3, sub_46)
        sum_20 = torch.ops.aten.sum.dim_IntList(mul_371, [0, 2, 3]);  mul_371 = None
        mul_372 = torch.ops.aten.mul.Tensor(sum_19, 0.01020408163265306)
        unsqueeze_235 = torch.ops.aten.unsqueeze.default(mul_372, 0);  mul_372 = None
        unsqueeze_236 = torch.ops.aten.unsqueeze.default(unsqueeze_235, 2);  unsqueeze_235 = None
        unsqueeze_237 = torch.ops.aten.unsqueeze.default(unsqueeze_236, 3);  unsqueeze_236 = None
        mul_373 = torch.ops.aten.mul.Tensor(sum_20, 0.01020408163265306)
        squeeze_136 = torch.ops.aten.squeeze.dims(rsqrt_45, [0, 2, 3]);  rsqrt_45 = None
        mul_374 = torch.ops.aten.mul.Tensor(squeeze_136, squeeze_136)
        mul_375 = torch.ops.aten.mul.Tensor(mul_373, mul_374);  mul_373 = mul_374 = None
        unsqueeze_238 = torch.ops.aten.unsqueeze.default(mul_375, 0);  mul_375 = None
        unsqueeze_239 = torch.ops.aten.unsqueeze.default(unsqueeze_238, 2);  unsqueeze_238 = None
        unsqueeze_240 = torch.ops.aten.unsqueeze.default(unsqueeze_239, 3);  unsqueeze_239 = None
        mul_376 = torch.ops.aten.mul.Tensor(squeeze_136, primals_308);  primals_308 = None
        unsqueeze_241 = torch.ops.aten.unsqueeze.default(mul_376, 0);  mul_376 = None
        unsqueeze_242 = torch.ops.aten.unsqueeze.default(unsqueeze_241, 2);  unsqueeze_241 = None
        unsqueeze_243 = torch.ops.aten.unsqueeze.default(unsqueeze_242, 3);  unsqueeze_242 = None
        mul_377 = torch.ops.aten.mul.Tensor(sub_46, unsqueeze_240);  sub_46 = unsqueeze_240 = None
        sub_48 = torch.ops.aten.sub.Tensor(where_3, mul_377);  where_3 = mul_377 = None
        sub_49 = torch.ops.aten.sub.Tensor(sub_48, unsqueeze_237);  sub_48 = unsqueeze_237 = None
        mul_378 = torch.ops.aten.mul.Tensor(sub_49, unsqueeze_243);  sub_49 = unsqueeze_243 = None
        mul_379 = torch.ops.aten.mul.Tensor(sum_20, squeeze_136);  sum_20 = squeeze_136 = None
        convolution_backward = torch.ops.aten.convolution_backward.default(mul_378, add_277, primals_304, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_378 = add_277 = primals_304 = None
        getitem_92 = convolution_backward[0]
        getitem_93 = convolution_backward[1];  convolution_backward = None
        sum_21 = torch.ops.aten.sum.dim_IntList(getitem_92, [0, 2, 3])
        sub_50 = torch.ops.aten.sub.Tensor(convolution_44, unsqueeze_246);  convolution_44 = unsqueeze_246 = None
        mul_380 = torch.ops.aten.mul.Tensor(getitem_92, sub_50)
        sum_22 = torch.ops.aten.sum.dim_IntList(mul_380, [0, 2, 3]);  mul_380 = None
        mul_381 = torch.ops.aten.mul.Tensor(sum_21, 0.01020408163265306)
        unsqueeze_247 = torch.ops.aten.unsqueeze.default(mul_381, 0);  mul_381 = None
        unsqueeze_248 = torch.ops.aten.unsqueeze.default(unsqueeze_247, 2);  unsqueeze_247 = None
        unsqueeze_249 = torch.ops.aten.unsqueeze.default(unsqueeze_248, 3);  unsqueeze_248 = None
        mul_382 = torch.ops.aten.mul.Tensor(sum_22, 0.01020408163265306)
        mul_383 = torch.ops.aten.mul.Tensor(squeeze_133, squeeze_133)
        mul_384 = torch.ops.aten.mul.Tensor(mul_382, mul_383);  mul_382 = mul_383 = None
        unsqueeze_250 = torch.ops.aten.unsqueeze.default(mul_384, 0);  mul_384 = None
        unsqueeze_251 = torch.ops.aten.unsqueeze.default(unsqueeze_250, 2);  unsqueeze_250 = None
        unsqueeze_252 = torch.ops.aten.unsqueeze.default(unsqueeze_251, 3);  unsqueeze_251 = None
        mul_385 = torch.ops.aten.mul.Tensor(squeeze_133, primals_302);  primals_302 = None
        unsqueeze_253 = torch.ops.aten.unsqueeze.default(mul_385, 0);  mul_385 = None
        unsqueeze_254 = torch.ops.aten.unsqueeze.default(unsqueeze_253, 2);  unsqueeze_253 = None
        unsqueeze_255 = torch.ops.aten.unsqueeze.default(unsqueeze_254, 3);  unsqueeze_254 = None
        mul_386 = torch.ops.aten.mul.Tensor(sub_50, unsqueeze_252);  sub_50 = unsqueeze_252 = None
        sub_52 = torch.ops.aten.sub.Tensor(getitem_92, mul_386);  mul_386 = None
        sub_53 = torch.ops.aten.sub.Tensor(sub_52, unsqueeze_249);  sub_52 = unsqueeze_249 = None
        mul_387 = torch.ops.aten.mul.Tensor(sub_53, unsqueeze_255);  sub_53 = unsqueeze_255 = None
        mul_388 = torch.ops.aten.mul.Tensor(sum_22, squeeze_133);  sum_22 = squeeze_133 = None
        convolution_backward_1 = torch.ops.aten.convolution_backward.default(mul_387, mul_350, primals_298, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_387 = mul_350 = primals_298 = None
        getitem_95 = convolution_backward_1[0]
        getitem_96 = convolution_backward_1[1];  convolution_backward_1 = None
        add_271 = torch.ops.aten.add.Tensor(unsqueeze_223, 3)
        clamp_min_26 = torch.ops.aten.clamp_min.default(add_271, 0);  add_271 = None
        clamp_max_26 = torch.ops.aten.clamp_max.default(clamp_min_26, 6);  clamp_min_26 = None
        div_26 = torch.ops.aten.div.Tensor(clamp_max_26, 6);  clamp_max_26 = None
        mul_389 = torch.ops.aten.mul.Tensor(getitem_95, div_26);  div_26 = None
        sub_43 = torch.ops.aten.sub.Tensor(convolution_43, getitem_87)
        mul_340 = torch.ops.aten.mul.Tensor(sub_43, rsqrt_43);  sub_43 = None
        unsqueeze_214 = torch.ops.aten.unsqueeze.default(primals_292, -1)
        unsqueeze_215 = torch.ops.aten.unsqueeze.default(unsqueeze_214, -1);  unsqueeze_214 = None
        mul_346 = torch.ops.aten.mul.Tensor(mul_340, unsqueeze_215);  mul_340 = unsqueeze_215 = None
        unsqueeze_216 = torch.ops.aten.unsqueeze.default(primals_293, -1);  primals_293 = None
        unsqueeze_217 = torch.ops.aten.unsqueeze.default(unsqueeze_216, -1);  unsqueeze_216 = None
        add_267 = torch.ops.aten.add.Tensor(mul_346, unsqueeze_217);  mul_346 = unsqueeze_217 = None
        add_268 = torch.ops.aten.add.Tensor(add_267, 3)
        clamp_min_25 = torch.ops.aten.clamp_min.default(add_268, 0);  add_268 = None
        clamp_max_25 = torch.ops.aten.clamp_max.default(clamp_min_25, 6);  clamp_min_25 = None
        mul_347 = torch.ops.aten.mul.Tensor(add_267, clamp_max_25);  clamp_max_25 = None
        div_25 = torch.ops.aten.div.Tensor(mul_347, 6);  mul_347 = None
        mul_390 = torch.ops.aten.mul.Tensor(getitem_95, div_25);  getitem_95 = div_25 = None
        sum_23 = torch.ops.aten.sum.dim_IntList(mul_390, [2, 3], True);  mul_390 = None
        gt = torch.ops.aten.gt.Scalar(unsqueeze_223, -3.0)
        lt_3 = torch.ops.aten.lt.Scalar(unsqueeze_223, 3.0);  unsqueeze_223 = None
        bitwise_and = torch.ops.aten.bitwise_and.Tensor(gt, lt_3);  gt = lt_3 = None
        mul_391 = torch.ops.aten.mul.Tensor(sum_23, 0.16666666666666666);  sum_23 = None
        where_4 = torch.ops.aten.where.self(bitwise_and, mul_391, full_default);  bitwise_and = mul_391 = None
        squeeze_138 = torch.ops.aten.squeeze.dim(where_4, 3);  where_4 = None
        squeeze_139 = torch.ops.aten.squeeze.dim(squeeze_138, 2);  squeeze_138 = None
        sum_24 = torch.ops.aten.sum.dim_IntList(squeeze_139, [0], True)
        view_36 = torch.ops.aten.view.default(sum_24, [960]);  sum_24 = None
        unsqueeze_256 = torch.ops.aten.unsqueeze.default(squeeze_139, -1);  squeeze_139 = None
        expand_1 = torch.ops.aten.expand.default(unsqueeze_256, [2, 960, 240]);  unsqueeze_256 = None
        view_30 = torch.ops.aten.view.default(relu_18, [2, 240])
        unsqueeze_221 = torch.ops.aten.unsqueeze.default(view_30, 1);  view_30 = None
        mul_392 = torch.ops.aten.mul.Tensor(expand_1, unsqueeze_221);  unsqueeze_221 = None
        view_31 = torch.ops.aten.view.default(primals_296, [960, 240]);  primals_296 = None
        mul_393 = torch.ops.aten.mul.Tensor(expand_1, view_31);  expand_1 = view_31 = None
        sum_25 = torch.ops.aten.sum.dim_IntList(mul_393, [1], True);  mul_393 = None
        sum_26 = torch.ops.aten.sum.dim_IntList(mul_392, [0], True);  mul_392 = None
        view_37 = torch.ops.aten.view.default(sum_26, [960, 240]);  sum_26 = None
        view_38 = torch.ops.aten.view.default(view_37, [960, 240, 1, 1]);  view_37 = None
        squeeze_140 = torch.ops.aten.squeeze.dim(sum_25, 1);  sum_25 = None
        view_39 = torch.ops.aten.view.default(squeeze_140, [2, 240, 1, 1]);  squeeze_140 = None
        le_2 = torch.ops.aten.le.Scalar(relu_18, 0);  relu_18 = None
        where_5 = torch.ops.aten.where.self(le_2, full_default, view_39);  le_2 = view_39 = None
        squeeze_141 = torch.ops.aten.squeeze.dim(where_5, 3);  where_5 = None
        squeeze_142 = torch.ops.aten.squeeze.dim(squeeze_141, 2);  squeeze_141 = None
        sum_27 = torch.ops.aten.sum.dim_IntList(squeeze_142, [0], True)
        view_40 = torch.ops.aten.view.default(sum_27, [240]);  sum_27 = None
        unsqueeze_257 = torch.ops.aten.unsqueeze.default(squeeze_142, -1);  squeeze_142 = None
        expand_2 = torch.ops.aten.expand.default(unsqueeze_257, [2, 240, 960]);  unsqueeze_257 = None
        mul_394 = torch.ops.aten.mul.Tensor(expand_2, unsqueeze_218);  unsqueeze_218 = None
        view_29 = torch.ops.aten.view.default(primals_294, [240, 960]);  primals_294 = None
        mul_395 = torch.ops.aten.mul.Tensor(expand_2, view_29);  expand_2 = view_29 = None
        sum_28 = torch.ops.aten.sum.dim_IntList(mul_395, [1], True);  mul_395 = None
        sum_29 = torch.ops.aten.sum.dim_IntList(mul_394, [0], True);  mul_394 = None
        view_41 = torch.ops.aten.view.default(sum_29, [240, 960]);  sum_29 = None
        view_42 = torch.ops.aten.view.default(view_41, [240, 960, 1, 1]);  view_41 = None
        squeeze_143 = torch.ops.aten.squeeze.dim(sum_28, 1);  sum_28 = None
        view_43 = torch.ops.aten.view.default(squeeze_143, [2, 960, 1, 1]);  squeeze_143 = None
        expand_3 = torch.ops.aten.expand.default(view_43, [2, 960, 7, 7]);  view_43 = None
        div_33 = torch.ops.aten.div.Scalar(expand_3, 49);  expand_3 = None
        add_287 = torch.ops.aten.add.Tensor(mul_389, div_33);  mul_389 = div_33 = None
        le_3 = torch.ops.aten.le.Scalar(add_267, -3)
        lt_4 = torch.ops.aten.lt.Scalar(add_267, 3)
        div_34 = torch.ops.aten.div.Tensor(add_267, 3);  add_267 = None
        add_288 = torch.ops.aten.add.Tensor(div_34, 0.5);  div_34 = None
        mul_396 = torch.ops.aten.mul.Tensor(add_287, add_288);  add_288 = None
        where_6 = torch.ops.aten.where.self(lt_4, mul_396, add_287);  lt_4 = mul_396 = add_287 = None
        where_7 = torch.ops.aten.where.self(le_3, full_default, where_6);  le_3 = where_6 = None
        squeeze_129 = torch.ops.aten.squeeze.dims(getitem_87, [0, 2, 3]);  getitem_87 = None
        unsqueeze_258 = torch.ops.aten.unsqueeze.default(squeeze_129, 0);  squeeze_129 = None
        unsqueeze_259 = torch.ops.aten.unsqueeze.default(unsqueeze_258, 2);  unsqueeze_258 = None
        unsqueeze_260 = torch.ops.aten.unsqueeze.default(unsqueeze_259, 3);  unsqueeze_259 = None
        sum_30 = torch.ops.aten.sum.dim_IntList(where_7, [0, 2, 3])
        sub_54 = torch.ops.aten.sub.Tensor(convolution_43, unsqueeze_260);  convolution_43 = unsqueeze_260 = None
        mul_397 = torch.ops.aten.mul.Tensor(where_7, sub_54)
        sum_31 = torch.ops.aten.sum.dim_IntList(mul_397, [0, 2, 3]);  mul_397 = None
        mul_398 = torch.ops.aten.mul.Tensor(sum_30, 0.01020408163265306)
        unsqueeze_261 = torch.ops.aten.unsqueeze.default(mul_398, 0);  mul_398 = None
        unsqueeze_262 = torch.ops.aten.unsqueeze.default(unsqueeze_261, 2);  unsqueeze_261 = None
        unsqueeze_263 = torch.ops.aten.unsqueeze.default(unsqueeze_262, 3);  unsqueeze_262 = None
        mul_399 = torch.ops.aten.mul.Tensor(sum_31, 0.01020408163265306)
        squeeze_130 = torch.ops.aten.squeeze.dims(rsqrt_43, [0, 2, 3]);  rsqrt_43 = None
        mul_400 = torch.ops.aten.mul.Tensor(squeeze_130, squeeze_130)
        mul_401 = torch.ops.aten.mul.Tensor(mul_399, mul_400);  mul_399 = mul_400 = None
        unsqueeze_264 = torch.ops.aten.unsqueeze.default(mul_401, 0);  mul_401 = None
        unsqueeze_265 = torch.ops.aten.unsqueeze.default(unsqueeze_264, 2);  unsqueeze_264 = None
        unsqueeze_266 = torch.ops.aten.unsqueeze.default(unsqueeze_265, 3);  unsqueeze_265 = None
        mul_402 = torch.ops.aten.mul.Tensor(squeeze_130, primals_292);  primals_292 = None
        unsqueeze_267 = torch.ops.aten.unsqueeze.default(mul_402, 0);  mul_402 = None
        unsqueeze_268 = torch.ops.aten.unsqueeze.default(unsqueeze_267, 2);  unsqueeze_267 = None
        unsqueeze_269 = torch.ops.aten.unsqueeze.default(unsqueeze_268, 3);  unsqueeze_268 = None
        mul_403 = torch.ops.aten.mul.Tensor(sub_54, unsqueeze_266);  sub_54 = unsqueeze_266 = None
        sub_56 = torch.ops.aten.sub.Tensor(where_7, mul_403);  where_7 = mul_403 = None
        sub_57 = torch.ops.aten.sub.Tensor(sub_56, unsqueeze_263);  sub_56 = unsqueeze_263 = None
        mul_404 = torch.ops.aten.mul.Tensor(sub_57, unsqueeze_269);  sub_57 = unsqueeze_269 = None
        mul_405 = torch.ops.aten.mul.Tensor(sum_31, squeeze_130);  sum_31 = squeeze_130 = None
        convolution_backward_2 = torch.ops.aten.convolution_backward.default(mul_404, div_24, primals_288, [0], [1, 1], [2, 2], [1, 1], False, [0, 0], 960, [True, True, False]);  mul_404 = div_24 = primals_288 = None
        getitem_98 = convolution_backward_2[0]
        getitem_99 = convolution_backward_2[1];  convolution_backward_2 = None
        sub_42 = torch.ops.aten.sub.Tensor(convolution_42, getitem_85)
        mul_332 = torch.ops.aten.mul.Tensor(sub_42, rsqrt_42);  sub_42 = None
        unsqueeze_210 = torch.ops.aten.unsqueeze.default(primals_286, -1)
        unsqueeze_211 = torch.ops.aten.unsqueeze.default(unsqueeze_210, -1);  unsqueeze_210 = None
        mul_338 = torch.ops.aten.mul.Tensor(mul_332, unsqueeze_211);  mul_332 = unsqueeze_211 = None
        unsqueeze_212 = torch.ops.aten.unsqueeze.default(primals_287, -1);  primals_287 = None
        unsqueeze_213 = torch.ops.aten.unsqueeze.default(unsqueeze_212, -1);  unsqueeze_212 = None
        add_261 = torch.ops.aten.add.Tensor(mul_338, unsqueeze_213);  mul_338 = unsqueeze_213 = None
        le_4 = torch.ops.aten.le.Scalar(add_261, -3)
        lt_5 = torch.ops.aten.lt.Scalar(add_261, 3)
        div_35 = torch.ops.aten.div.Tensor(add_261, 3);  add_261 = None
        add_289 = torch.ops.aten.add.Tensor(div_35, 0.5);  div_35 = None
        mul_406 = torch.ops.aten.mul.Tensor(getitem_98, add_289);  add_289 = None
        where_8 = torch.ops.aten.where.self(lt_5, mul_406, getitem_98);  lt_5 = mul_406 = getitem_98 = None
        where_9 = torch.ops.aten.where.self(le_4, full_default, where_8);  le_4 = where_8 = None
        squeeze_126 = torch.ops.aten.squeeze.dims(getitem_85, [0, 2, 3]);  getitem_85 = None
        unsqueeze_270 = torch.ops.aten.unsqueeze.default(squeeze_126, 0);  squeeze_126 = None
        unsqueeze_271 = torch.ops.aten.unsqueeze.default(unsqueeze_270, 2);  unsqueeze_270 = None
        unsqueeze_272 = torch.ops.aten.unsqueeze.default(unsqueeze_271, 3);  unsqueeze_271 = None
        sum_32 = torch.ops.aten.sum.dim_IntList(where_9, [0, 2, 3])
        sub_58 = torch.ops.aten.sub.Tensor(convolution_42, unsqueeze_272);  convolution_42 = unsqueeze_272 = None
        mul_407 = torch.ops.aten.mul.Tensor(where_9, sub_58)
        sum_33 = torch.ops.aten.sum.dim_IntList(mul_407, [0, 2, 3]);  mul_407 = None
        mul_408 = torch.ops.aten.mul.Tensor(sum_32, 0.01020408163265306)
        unsqueeze_273 = torch.ops.aten.unsqueeze.default(mul_408, 0);  mul_408 = None
        unsqueeze_274 = torch.ops.aten.unsqueeze.default(unsqueeze_273, 2);  unsqueeze_273 = None
        unsqueeze_275 = torch.ops.aten.unsqueeze.default(unsqueeze_274, 3);  unsqueeze_274 = None
        mul_409 = torch.ops.aten.mul.Tensor(sum_33, 0.01020408163265306)
        squeeze_127 = torch.ops.aten.squeeze.dims(rsqrt_42, [0, 2, 3]);  rsqrt_42 = None
        mul_410 = torch.ops.aten.mul.Tensor(squeeze_127, squeeze_127)
        mul_411 = torch.ops.aten.mul.Tensor(mul_409, mul_410);  mul_409 = mul_410 = None
        unsqueeze_276 = torch.ops.aten.unsqueeze.default(mul_411, 0);  mul_411 = None
        unsqueeze_277 = torch.ops.aten.unsqueeze.default(unsqueeze_276, 2);  unsqueeze_276 = None
        unsqueeze_278 = torch.ops.aten.unsqueeze.default(unsqueeze_277, 3);  unsqueeze_277 = None
        mul_412 = torch.ops.aten.mul.Tensor(squeeze_127, primals_286);  primals_286 = None
        unsqueeze_279 = torch.ops.aten.unsqueeze.default(mul_412, 0);  mul_412 = None
        unsqueeze_280 = torch.ops.aten.unsqueeze.default(unsqueeze_279, 2);  unsqueeze_279 = None
        unsqueeze_281 = torch.ops.aten.unsqueeze.default(unsqueeze_280, 3);  unsqueeze_280 = None
        mul_413 = torch.ops.aten.mul.Tensor(sub_58, unsqueeze_278);  sub_58 = unsqueeze_278 = None
        sub_60 = torch.ops.aten.sub.Tensor(where_9, mul_413);  where_9 = mul_413 = None
        sub_61 = torch.ops.aten.sub.Tensor(sub_60, unsqueeze_275);  sub_60 = unsqueeze_275 = None
        mul_414 = torch.ops.aten.mul.Tensor(sub_61, unsqueeze_281);  sub_61 = unsqueeze_281 = None
        mul_415 = torch.ops.aten.mul.Tensor(sum_33, squeeze_127);  sum_33 = squeeze_127 = None
        convolution_backward_3 = torch.ops.aten.convolution_backward.default(mul_414, add_256, primals_282, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_414 = add_256 = primals_282 = None
        getitem_101 = convolution_backward_3[0]
        getitem_102 = convolution_backward_3[1];  convolution_backward_3 = None
        add_290 = torch.ops.aten.add.Tensor(getitem_92, getitem_101);  getitem_92 = getitem_101 = None
        sum_34 = torch.ops.aten.sum.dim_IntList(add_290, [0, 2, 3])
        sub_62 = torch.ops.aten.sub.Tensor(convolution_41, unsqueeze_284);  convolution_41 = unsqueeze_284 = None
        mul_416 = torch.ops.aten.mul.Tensor(add_290, sub_62)
        sum_35 = torch.ops.aten.sum.dim_IntList(mul_416, [0, 2, 3]);  mul_416 = None
        mul_417 = torch.ops.aten.mul.Tensor(sum_34, 0.01020408163265306)
        unsqueeze_285 = torch.ops.aten.unsqueeze.default(mul_417, 0);  mul_417 = None
        unsqueeze_286 = torch.ops.aten.unsqueeze.default(unsqueeze_285, 2);  unsqueeze_285 = None
        unsqueeze_287 = torch.ops.aten.unsqueeze.default(unsqueeze_286, 3);  unsqueeze_286 = None
        mul_418 = torch.ops.aten.mul.Tensor(sum_35, 0.01020408163265306)
        mul_419 = torch.ops.aten.mul.Tensor(squeeze_124, squeeze_124)
        mul_420 = torch.ops.aten.mul.Tensor(mul_418, mul_419);  mul_418 = mul_419 = None
        unsqueeze_288 = torch.ops.aten.unsqueeze.default(mul_420, 0);  mul_420 = None
        unsqueeze_289 = torch.ops.aten.unsqueeze.default(unsqueeze_288, 2);  unsqueeze_288 = None
        unsqueeze_290 = torch.ops.aten.unsqueeze.default(unsqueeze_289, 3);  unsqueeze_289 = None
        mul_421 = torch.ops.aten.mul.Tensor(squeeze_124, primals_280);  primals_280 = None
        unsqueeze_291 = torch.ops.aten.unsqueeze.default(mul_421, 0);  mul_421 = None
        unsqueeze_292 = torch.ops.aten.unsqueeze.default(unsqueeze_291, 2);  unsqueeze_291 = None
        unsqueeze_293 = torch.ops.aten.unsqueeze.default(unsqueeze_292, 3);  unsqueeze_292 = None
        mul_422 = torch.ops.aten.mul.Tensor(sub_62, unsqueeze_290);  sub_62 = unsqueeze_290 = None
        sub_64 = torch.ops.aten.sub.Tensor(add_290, mul_422);  mul_422 = None
        sub_65 = torch.ops.aten.sub.Tensor(sub_64, unsqueeze_287);  sub_64 = unsqueeze_287 = None
        mul_423 = torch.ops.aten.mul.Tensor(sub_65, unsqueeze_293);  sub_65 = unsqueeze_293 = None
        mul_424 = torch.ops.aten.mul.Tensor(sum_35, squeeze_124);  sum_35 = squeeze_124 = None
        convolution_backward_4 = torch.ops.aten.convolution_backward.default(mul_423, mul_324, primals_276, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_423 = mul_324 = primals_276 = None
        getitem_104 = convolution_backward_4[0]
        getitem_105 = convolution_backward_4[1];  convolution_backward_4 = None
        add_250 = torch.ops.aten.add.Tensor(unsqueeze_205, 3)
        clamp_min_23 = torch.ops.aten.clamp_min.default(add_250, 0);  add_250 = None
        clamp_max_23 = torch.ops.aten.clamp_max.default(clamp_min_23, 6);  clamp_min_23 = None
        div_23 = torch.ops.aten.div.Tensor(clamp_max_23, 6);  clamp_max_23 = None
        mul_425 = torch.ops.aten.mul.Tensor(getitem_104, div_23);  div_23 = None
        sub_40 = torch.ops.aten.sub.Tensor(convolution_40, getitem_81)
        mul_314 = torch.ops.aten.mul.Tensor(sub_40, rsqrt_40);  sub_40 = None
        unsqueeze_196 = torch.ops.aten.unsqueeze.default(primals_270, -1)
        unsqueeze_197 = torch.ops.aten.unsqueeze.default(unsqueeze_196, -1);  unsqueeze_196 = None
        mul_320 = torch.ops.aten.mul.Tensor(mul_314, unsqueeze_197);  mul_314 = unsqueeze_197 = None
        unsqueeze_198 = torch.ops.aten.unsqueeze.default(primals_271, -1);  primals_271 = None
        unsqueeze_199 = torch.ops.aten.unsqueeze.default(unsqueeze_198, -1);  unsqueeze_198 = None
        add_246 = torch.ops.aten.add.Tensor(mul_320, unsqueeze_199);  mul_320 = unsqueeze_199 = None
        add_247 = torch.ops.aten.add.Tensor(add_246, 3)
        clamp_min_22 = torch.ops.aten.clamp_min.default(add_247, 0);  add_247 = None
        clamp_max_22 = torch.ops.aten.clamp_max.default(clamp_min_22, 6);  clamp_min_22 = None
        mul_321 = torch.ops.aten.mul.Tensor(add_246, clamp_max_22);  clamp_max_22 = None
        div_22 = torch.ops.aten.div.Tensor(mul_321, 6);  mul_321 = None
        mul_426 = torch.ops.aten.mul.Tensor(getitem_104, div_22);  getitem_104 = div_22 = None
        sum_36 = torch.ops.aten.sum.dim_IntList(mul_426, [2, 3], True);  mul_426 = None
        gt_1 = torch.ops.aten.gt.Scalar(unsqueeze_205, -3.0)
        lt_6 = torch.ops.aten.lt.Scalar(unsqueeze_205, 3.0);  unsqueeze_205 = None
        bitwise_and_1 = torch.ops.aten.bitwise_and.Tensor(gt_1, lt_6);  gt_1 = lt_6 = None
        mul_427 = torch.ops.aten.mul.Tensor(sum_36, 0.16666666666666666);  sum_36 = None
        where_10 = torch.ops.aten.where.self(bitwise_and_1, mul_427, full_default);  bitwise_and_1 = mul_427 = None
        squeeze_144 = torch.ops.aten.squeeze.dim(where_10, 3);  where_10 = None
        squeeze_145 = torch.ops.aten.squeeze.dim(squeeze_144, 2);  squeeze_144 = None
        sum_37 = torch.ops.aten.sum.dim_IntList(squeeze_145, [0], True)
        view_44 = torch.ops.aten.view.default(sum_37, [960]);  sum_37 = None
        unsqueeze_294 = torch.ops.aten.unsqueeze.default(squeeze_145, -1);  squeeze_145 = None
        expand_4 = torch.ops.aten.expand.default(unsqueeze_294, [2, 960, 240]);  unsqueeze_294 = None
        view_26 = torch.ops.aten.view.default(relu_17, [2, 240])
        unsqueeze_203 = torch.ops.aten.unsqueeze.default(view_26, 1);  view_26 = None
        mul_428 = torch.ops.aten.mul.Tensor(expand_4, unsqueeze_203);  unsqueeze_203 = None
        view_27 = torch.ops.aten.view.default(primals_274, [960, 240]);  primals_274 = None
        mul_429 = torch.ops.aten.mul.Tensor(expand_4, view_27);  expand_4 = view_27 = None
        sum_38 = torch.ops.aten.sum.dim_IntList(mul_429, [1], True);  mul_429 = None
        sum_39 = torch.ops.aten.sum.dim_IntList(mul_428, [0], True);  mul_428 = None
        view_45 = torch.ops.aten.view.default(sum_39, [960, 240]);  sum_39 = None
        view_46 = torch.ops.aten.view.default(view_45, [960, 240, 1, 1]);  view_45 = None
        squeeze_146 = torch.ops.aten.squeeze.dim(sum_38, 1);  sum_38 = None
        view_47 = torch.ops.aten.view.default(squeeze_146, [2, 240, 1, 1]);  squeeze_146 = None
        le_5 = torch.ops.aten.le.Scalar(relu_17, 0);  relu_17 = None
        where_11 = torch.ops.aten.where.self(le_5, full_default, view_47);  le_5 = view_47 = None
        squeeze_147 = torch.ops.aten.squeeze.dim(where_11, 3);  where_11 = None
        squeeze_148 = torch.ops.aten.squeeze.dim(squeeze_147, 2);  squeeze_147 = None
        sum_40 = torch.ops.aten.sum.dim_IntList(squeeze_148, [0], True)
        view_48 = torch.ops.aten.view.default(sum_40, [240]);  sum_40 = None
        unsqueeze_295 = torch.ops.aten.unsqueeze.default(squeeze_148, -1);  squeeze_148 = None
        expand_5 = torch.ops.aten.expand.default(unsqueeze_295, [2, 240, 960]);  unsqueeze_295 = None
        mul_430 = torch.ops.aten.mul.Tensor(expand_5, unsqueeze_200);  unsqueeze_200 = None
        view_25 = torch.ops.aten.view.default(primals_272, [240, 960]);  primals_272 = None
        mul_431 = torch.ops.aten.mul.Tensor(expand_5, view_25);  expand_5 = view_25 = None
        sum_41 = torch.ops.aten.sum.dim_IntList(mul_431, [1], True);  mul_431 = None
        sum_42 = torch.ops.aten.sum.dim_IntList(mul_430, [0], True);  mul_430 = None
        view_49 = torch.ops.aten.view.default(sum_42, [240, 960]);  sum_42 = None
        view_50 = torch.ops.aten.view.default(view_49, [240, 960, 1, 1]);  view_49 = None
        squeeze_149 = torch.ops.aten.squeeze.dim(sum_41, 1);  sum_41 = None
        view_51 = torch.ops.aten.view.default(squeeze_149, [2, 960, 1, 1]);  squeeze_149 = None
        expand_6 = torch.ops.aten.expand.default(view_51, [2, 960, 7, 7]);  view_51 = None
        div_36 = torch.ops.aten.div.Scalar(expand_6, 49);  expand_6 = None
        add_291 = torch.ops.aten.add.Tensor(mul_425, div_36);  mul_425 = div_36 = None
        le_6 = torch.ops.aten.le.Scalar(add_246, -3)
        lt_7 = torch.ops.aten.lt.Scalar(add_246, 3)
        div_37 = torch.ops.aten.div.Tensor(add_246, 3);  add_246 = None
        add_292 = torch.ops.aten.add.Tensor(div_37, 0.5);  div_37 = None
        mul_432 = torch.ops.aten.mul.Tensor(add_291, add_292);  add_292 = None
        where_12 = torch.ops.aten.where.self(lt_7, mul_432, add_291);  lt_7 = mul_432 = add_291 = None
        where_13 = torch.ops.aten.where.self(le_6, full_default, where_12);  le_6 = where_12 = None
        squeeze_120 = torch.ops.aten.squeeze.dims(getitem_81, [0, 2, 3]);  getitem_81 = None
        unsqueeze_296 = torch.ops.aten.unsqueeze.default(squeeze_120, 0);  squeeze_120 = None
        unsqueeze_297 = torch.ops.aten.unsqueeze.default(unsqueeze_296, 2);  unsqueeze_296 = None
        unsqueeze_298 = torch.ops.aten.unsqueeze.default(unsqueeze_297, 3);  unsqueeze_297 = None
        sum_43 = torch.ops.aten.sum.dim_IntList(where_13, [0, 2, 3])
        sub_66 = torch.ops.aten.sub.Tensor(convolution_40, unsqueeze_298);  convolution_40 = unsqueeze_298 = None
        mul_433 = torch.ops.aten.mul.Tensor(where_13, sub_66)
        sum_44 = torch.ops.aten.sum.dim_IntList(mul_433, [0, 2, 3]);  mul_433 = None
        mul_434 = torch.ops.aten.mul.Tensor(sum_43, 0.01020408163265306)
        unsqueeze_299 = torch.ops.aten.unsqueeze.default(mul_434, 0);  mul_434 = None
        unsqueeze_300 = torch.ops.aten.unsqueeze.default(unsqueeze_299, 2);  unsqueeze_299 = None
        unsqueeze_301 = torch.ops.aten.unsqueeze.default(unsqueeze_300, 3);  unsqueeze_300 = None
        mul_435 = torch.ops.aten.mul.Tensor(sum_44, 0.01020408163265306)
        squeeze_121 = torch.ops.aten.squeeze.dims(rsqrt_40, [0, 2, 3]);  rsqrt_40 = None
        mul_436 = torch.ops.aten.mul.Tensor(squeeze_121, squeeze_121)
        mul_437 = torch.ops.aten.mul.Tensor(mul_435, mul_436);  mul_435 = mul_436 = None
        unsqueeze_302 = torch.ops.aten.unsqueeze.default(mul_437, 0);  mul_437 = None
        unsqueeze_303 = torch.ops.aten.unsqueeze.default(unsqueeze_302, 2);  unsqueeze_302 = None
        unsqueeze_304 = torch.ops.aten.unsqueeze.default(unsqueeze_303, 3);  unsqueeze_303 = None
        mul_438 = torch.ops.aten.mul.Tensor(squeeze_121, primals_270);  primals_270 = None
        unsqueeze_305 = torch.ops.aten.unsqueeze.default(mul_438, 0);  mul_438 = None
        unsqueeze_306 = torch.ops.aten.unsqueeze.default(unsqueeze_305, 2);  unsqueeze_305 = None
        unsqueeze_307 = torch.ops.aten.unsqueeze.default(unsqueeze_306, 3);  unsqueeze_306 = None
        mul_439 = torch.ops.aten.mul.Tensor(sub_66, unsqueeze_304);  sub_66 = unsqueeze_304 = None
        sub_68 = torch.ops.aten.sub.Tensor(where_13, mul_439);  where_13 = mul_439 = None
        sub_69 = torch.ops.aten.sub.Tensor(sub_68, unsqueeze_301);  sub_68 = unsqueeze_301 = None
        mul_440 = torch.ops.aten.mul.Tensor(sub_69, unsqueeze_307);  sub_69 = unsqueeze_307 = None
        mul_441 = torch.ops.aten.mul.Tensor(sum_44, squeeze_121);  sum_44 = squeeze_121 = None
        convolution_backward_5 = torch.ops.aten.convolution_backward.default(mul_440, div_21, primals_266, [0], [1, 1], [2, 2], [1, 1], False, [0, 0], 960, [True, True, False]);  mul_440 = div_21 = primals_266 = None
        getitem_107 = convolution_backward_5[0]
        getitem_108 = convolution_backward_5[1];  convolution_backward_5 = None
        sub_39 = torch.ops.aten.sub.Tensor(convolution_39, getitem_79)
        mul_306 = torch.ops.aten.mul.Tensor(sub_39, rsqrt_39);  sub_39 = None
        unsqueeze_192 = torch.ops.aten.unsqueeze.default(primals_264, -1)
        unsqueeze_193 = torch.ops.aten.unsqueeze.default(unsqueeze_192, -1);  unsqueeze_192 = None
        mul_312 = torch.ops.aten.mul.Tensor(mul_306, unsqueeze_193);  mul_306 = unsqueeze_193 = None
        unsqueeze_194 = torch.ops.aten.unsqueeze.default(primals_265, -1);  primals_265 = None
        unsqueeze_195 = torch.ops.aten.unsqueeze.default(unsqueeze_194, -1);  unsqueeze_194 = None
        add_240 = torch.ops.aten.add.Tensor(mul_312, unsqueeze_195);  mul_312 = unsqueeze_195 = None
        le_7 = torch.ops.aten.le.Scalar(add_240, -3)
        lt_8 = torch.ops.aten.lt.Scalar(add_240, 3)
        div_38 = torch.ops.aten.div.Tensor(add_240, 3);  add_240 = None
        add_293 = torch.ops.aten.add.Tensor(div_38, 0.5);  div_38 = None
        mul_442 = torch.ops.aten.mul.Tensor(getitem_107, add_293);  add_293 = None
        where_14 = torch.ops.aten.where.self(lt_8, mul_442, getitem_107);  lt_8 = mul_442 = getitem_107 = None
        where_15 = torch.ops.aten.where.self(le_7, full_default, where_14);  le_7 = where_14 = None
        squeeze_117 = torch.ops.aten.squeeze.dims(getitem_79, [0, 2, 3]);  getitem_79 = None
        unsqueeze_308 = torch.ops.aten.unsqueeze.default(squeeze_117, 0);  squeeze_117 = None
        unsqueeze_309 = torch.ops.aten.unsqueeze.default(unsqueeze_308, 2);  unsqueeze_308 = None
        unsqueeze_310 = torch.ops.aten.unsqueeze.default(unsqueeze_309, 3);  unsqueeze_309 = None
        sum_45 = torch.ops.aten.sum.dim_IntList(where_15, [0, 2, 3])
        sub_70 = torch.ops.aten.sub.Tensor(convolution_39, unsqueeze_310);  convolution_39 = unsqueeze_310 = None
        mul_443 = torch.ops.aten.mul.Tensor(where_15, sub_70)
        sum_46 = torch.ops.aten.sum.dim_IntList(mul_443, [0, 2, 3]);  mul_443 = None
        mul_444 = torch.ops.aten.mul.Tensor(sum_45, 0.01020408163265306)
        unsqueeze_311 = torch.ops.aten.unsqueeze.default(mul_444, 0);  mul_444 = None
        unsqueeze_312 = torch.ops.aten.unsqueeze.default(unsqueeze_311, 2);  unsqueeze_311 = None
        unsqueeze_313 = torch.ops.aten.unsqueeze.default(unsqueeze_312, 3);  unsqueeze_312 = None
        mul_445 = torch.ops.aten.mul.Tensor(sum_46, 0.01020408163265306)
        squeeze_118 = torch.ops.aten.squeeze.dims(rsqrt_39, [0, 2, 3]);  rsqrt_39 = None
        mul_446 = torch.ops.aten.mul.Tensor(squeeze_118, squeeze_118)
        mul_447 = torch.ops.aten.mul.Tensor(mul_445, mul_446);  mul_445 = mul_446 = None
        unsqueeze_314 = torch.ops.aten.unsqueeze.default(mul_447, 0);  mul_447 = None
        unsqueeze_315 = torch.ops.aten.unsqueeze.default(unsqueeze_314, 2);  unsqueeze_314 = None
        unsqueeze_316 = torch.ops.aten.unsqueeze.default(unsqueeze_315, 3);  unsqueeze_315 = None
        mul_448 = torch.ops.aten.mul.Tensor(squeeze_118, primals_264);  primals_264 = None
        unsqueeze_317 = torch.ops.aten.unsqueeze.default(mul_448, 0);  mul_448 = None
        unsqueeze_318 = torch.ops.aten.unsqueeze.default(unsqueeze_317, 2);  unsqueeze_317 = None
        unsqueeze_319 = torch.ops.aten.unsqueeze.default(unsqueeze_318, 3);  unsqueeze_318 = None
        mul_449 = torch.ops.aten.mul.Tensor(sub_70, unsqueeze_316);  sub_70 = unsqueeze_316 = None
        sub_72 = torch.ops.aten.sub.Tensor(where_15, mul_449);  where_15 = mul_449 = None
        sub_73 = torch.ops.aten.sub.Tensor(sub_72, unsqueeze_313);  sub_72 = unsqueeze_313 = None
        mul_450 = torch.ops.aten.mul.Tensor(sub_73, unsqueeze_319);  sub_73 = unsqueeze_319 = None
        mul_451 = torch.ops.aten.mul.Tensor(sum_46, squeeze_118);  sum_46 = squeeze_118 = None
        convolution_backward_6 = torch.ops.aten.convolution_backward.default(mul_450, add_235, primals_260, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_450 = add_235 = primals_260 = None
        getitem_110 = convolution_backward_6[0]
        getitem_111 = convolution_backward_6[1];  convolution_backward_6 = None
        add_294 = torch.ops.aten.add.Tensor(add_290, getitem_110);  add_290 = getitem_110 = None
        sum_47 = torch.ops.aten.sum.dim_IntList(add_294, [0, 2, 3])
        sub_74 = torch.ops.aten.sub.Tensor(convolution_38, unsqueeze_322);  convolution_38 = unsqueeze_322 = None
        mul_452 = torch.ops.aten.mul.Tensor(add_294, sub_74)
        sum_48 = torch.ops.aten.sum.dim_IntList(mul_452, [0, 2, 3]);  mul_452 = None
        mul_453 = torch.ops.aten.mul.Tensor(sum_47, 0.01020408163265306)
        unsqueeze_323 = torch.ops.aten.unsqueeze.default(mul_453, 0);  mul_453 = None
        unsqueeze_324 = torch.ops.aten.unsqueeze.default(unsqueeze_323, 2);  unsqueeze_323 = None
        unsqueeze_325 = torch.ops.aten.unsqueeze.default(unsqueeze_324, 3);  unsqueeze_324 = None
        mul_454 = torch.ops.aten.mul.Tensor(sum_48, 0.01020408163265306)
        mul_455 = torch.ops.aten.mul.Tensor(squeeze_115, squeeze_115)
        mul_456 = torch.ops.aten.mul.Tensor(mul_454, mul_455);  mul_454 = mul_455 = None
        unsqueeze_326 = torch.ops.aten.unsqueeze.default(mul_456, 0);  mul_456 = None
        unsqueeze_327 = torch.ops.aten.unsqueeze.default(unsqueeze_326, 2);  unsqueeze_326 = None
        unsqueeze_328 = torch.ops.aten.unsqueeze.default(unsqueeze_327, 3);  unsqueeze_327 = None
        mul_457 = torch.ops.aten.mul.Tensor(squeeze_115, primals_258);  primals_258 = None
        unsqueeze_329 = torch.ops.aten.unsqueeze.default(mul_457, 0);  mul_457 = None
        unsqueeze_330 = torch.ops.aten.unsqueeze.default(unsqueeze_329, 2);  unsqueeze_329 = None
        unsqueeze_331 = torch.ops.aten.unsqueeze.default(unsqueeze_330, 3);  unsqueeze_330 = None
        mul_458 = torch.ops.aten.mul.Tensor(sub_74, unsqueeze_328);  sub_74 = unsqueeze_328 = None
        sub_76 = torch.ops.aten.sub.Tensor(add_294, mul_458);  add_294 = mul_458 = None
        sub_77 = torch.ops.aten.sub.Tensor(sub_76, unsqueeze_325);  sub_76 = unsqueeze_325 = None
        mul_459 = torch.ops.aten.mul.Tensor(sub_77, unsqueeze_331);  sub_77 = unsqueeze_331 = None
        mul_460 = torch.ops.aten.mul.Tensor(sum_48, squeeze_115);  sum_48 = squeeze_115 = None
        convolution_backward_7 = torch.ops.aten.convolution_backward.default(mul_459, mul_298, primals_254, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_459 = mul_298 = primals_254 = None
        getitem_113 = convolution_backward_7[0]
        getitem_114 = convolution_backward_7[1];  convolution_backward_7 = None
        add_230 = torch.ops.aten.add.Tensor(unsqueeze_187, 3)
        clamp_min_20 = torch.ops.aten.clamp_min.default(add_230, 0);  add_230 = None
        clamp_max_20 = torch.ops.aten.clamp_max.default(clamp_min_20, 6);  clamp_min_20 = None
        div_20 = torch.ops.aten.div.Tensor(clamp_max_20, 6);  clamp_max_20 = None
        mul_461 = torch.ops.aten.mul.Tensor(getitem_113, div_20);  div_20 = None
        sub_37 = torch.ops.aten.sub.Tensor(convolution_37, getitem_75)
        mul_288 = torch.ops.aten.mul.Tensor(sub_37, rsqrt_37);  sub_37 = None
        unsqueeze_178 = torch.ops.aten.unsqueeze.default(primals_248, -1)
        unsqueeze_179 = torch.ops.aten.unsqueeze.default(unsqueeze_178, -1);  unsqueeze_178 = None
        mul_294 = torch.ops.aten.mul.Tensor(mul_288, unsqueeze_179);  mul_288 = unsqueeze_179 = None
        unsqueeze_180 = torch.ops.aten.unsqueeze.default(primals_249, -1);  primals_249 = None
        unsqueeze_181 = torch.ops.aten.unsqueeze.default(unsqueeze_180, -1);  unsqueeze_180 = None
        add_226 = torch.ops.aten.add.Tensor(mul_294, unsqueeze_181);  mul_294 = unsqueeze_181 = None
        add_227 = torch.ops.aten.add.Tensor(add_226, 3)
        clamp_min_19 = torch.ops.aten.clamp_min.default(add_227, 0);  add_227 = None
        clamp_max_19 = torch.ops.aten.clamp_max.default(clamp_min_19, 6);  clamp_min_19 = None
        mul_295 = torch.ops.aten.mul.Tensor(add_226, clamp_max_19);  clamp_max_19 = None
        div_19 = torch.ops.aten.div.Tensor(mul_295, 6);  mul_295 = None
        mul_462 = torch.ops.aten.mul.Tensor(getitem_113, div_19);  getitem_113 = div_19 = None
        sum_49 = torch.ops.aten.sum.dim_IntList(mul_462, [2, 3], True);  mul_462 = None
        gt_2 = torch.ops.aten.gt.Scalar(unsqueeze_187, -3.0)
        lt_9 = torch.ops.aten.lt.Scalar(unsqueeze_187, 3.0);  unsqueeze_187 = None
        bitwise_and_2 = torch.ops.aten.bitwise_and.Tensor(gt_2, lt_9);  gt_2 = lt_9 = None
        mul_463 = torch.ops.aten.mul.Tensor(sum_49, 0.16666666666666666);  sum_49 = None
        where_16 = torch.ops.aten.where.self(bitwise_and_2, mul_463, full_default);  bitwise_and_2 = mul_463 = None
        squeeze_150 = torch.ops.aten.squeeze.dim(where_16, 3);  where_16 = None
        squeeze_151 = torch.ops.aten.squeeze.dim(squeeze_150, 2);  squeeze_150 = None
        sum_50 = torch.ops.aten.sum.dim_IntList(squeeze_151, [0], True)
        view_52 = torch.ops.aten.view.default(sum_50, [672]);  sum_50 = None
        unsqueeze_332 = torch.ops.aten.unsqueeze.default(squeeze_151, -1);  squeeze_151 = None
        expand_7 = torch.ops.aten.expand.default(unsqueeze_332, [2, 672, 168]);  unsqueeze_332 = None
        view_22 = torch.ops.aten.view.default(relu_16, [2, 168])
        unsqueeze_185 = torch.ops.aten.unsqueeze.default(view_22, 1);  view_22 = None
        mul_464 = torch.ops.aten.mul.Tensor(expand_7, unsqueeze_185);  unsqueeze_185 = None
        view_23 = torch.ops.aten.view.default(primals_252, [672, 168]);  primals_252 = None
        mul_465 = torch.ops.aten.mul.Tensor(expand_7, view_23);  expand_7 = view_23 = None
        sum_51 = torch.ops.aten.sum.dim_IntList(mul_465, [1], True);  mul_465 = None
        sum_52 = torch.ops.aten.sum.dim_IntList(mul_464, [0], True);  mul_464 = None
        view_53 = torch.ops.aten.view.default(sum_52, [672, 168]);  sum_52 = None
        view_54 = torch.ops.aten.view.default(view_53, [672, 168, 1, 1]);  view_53 = None
        squeeze_152 = torch.ops.aten.squeeze.dim(sum_51, 1);  sum_51 = None
        view_55 = torch.ops.aten.view.default(squeeze_152, [2, 168, 1, 1]);  squeeze_152 = None
        le_8 = torch.ops.aten.le.Scalar(relu_16, 0);  relu_16 = None
        where_17 = torch.ops.aten.where.self(le_8, full_default, view_55);  le_8 = view_55 = None
        squeeze_153 = torch.ops.aten.squeeze.dim(where_17, 3);  where_17 = None
        squeeze_154 = torch.ops.aten.squeeze.dim(squeeze_153, 2);  squeeze_153 = None
        sum_53 = torch.ops.aten.sum.dim_IntList(squeeze_154, [0], True)
        view_56 = torch.ops.aten.view.default(sum_53, [168]);  sum_53 = None
        unsqueeze_333 = torch.ops.aten.unsqueeze.default(squeeze_154, -1);  squeeze_154 = None
        expand_8 = torch.ops.aten.expand.default(unsqueeze_333, [2, 168, 672]);  unsqueeze_333 = None
        mul_466 = torch.ops.aten.mul.Tensor(expand_8, unsqueeze_182);  unsqueeze_182 = None
        view_21 = torch.ops.aten.view.default(primals_250, [168, 672]);  primals_250 = None
        mul_467 = torch.ops.aten.mul.Tensor(expand_8, view_21);  expand_8 = view_21 = None
        sum_54 = torch.ops.aten.sum.dim_IntList(mul_467, [1], True);  mul_467 = None
        sum_55 = torch.ops.aten.sum.dim_IntList(mul_466, [0], True);  mul_466 = None
        view_57 = torch.ops.aten.view.default(sum_55, [168, 672]);  sum_55 = None
        view_58 = torch.ops.aten.view.default(view_57, [168, 672, 1, 1]);  view_57 = None
        squeeze_155 = torch.ops.aten.squeeze.dim(sum_54, 1);  sum_54 = None
        view_59 = torch.ops.aten.view.default(squeeze_155, [2, 672, 1, 1]);  squeeze_155 = None
        expand_9 = torch.ops.aten.expand.default(view_59, [2, 672, 7, 7]);  view_59 = None
        div_39 = torch.ops.aten.div.Scalar(expand_9, 49);  expand_9 = None
        add_295 = torch.ops.aten.add.Tensor(mul_461, div_39);  mul_461 = div_39 = None
        le_9 = torch.ops.aten.le.Scalar(add_226, -3)
        lt_10 = torch.ops.aten.lt.Scalar(add_226, 3)
        div_40 = torch.ops.aten.div.Tensor(add_226, 3);  add_226 = None
        add_296 = torch.ops.aten.add.Tensor(div_40, 0.5);  div_40 = None
        mul_468 = torch.ops.aten.mul.Tensor(add_295, add_296);  add_296 = None
        where_18 = torch.ops.aten.where.self(lt_10, mul_468, add_295);  lt_10 = mul_468 = add_295 = None
        where_19 = torch.ops.aten.where.self(le_9, full_default, where_18);  le_9 = where_18 = None
        squeeze_111 = torch.ops.aten.squeeze.dims(getitem_75, [0, 2, 3]);  getitem_75 = None
        unsqueeze_334 = torch.ops.aten.unsqueeze.default(squeeze_111, 0);  squeeze_111 = None
        unsqueeze_335 = torch.ops.aten.unsqueeze.default(unsqueeze_334, 2);  unsqueeze_334 = None
        unsqueeze_336 = torch.ops.aten.unsqueeze.default(unsqueeze_335, 3);  unsqueeze_335 = None
        sum_56 = torch.ops.aten.sum.dim_IntList(where_19, [0, 2, 3])
        sub_78 = torch.ops.aten.sub.Tensor(convolution_37, unsqueeze_336);  convolution_37 = unsqueeze_336 = None
        mul_469 = torch.ops.aten.mul.Tensor(where_19, sub_78)
        sum_57 = torch.ops.aten.sum.dim_IntList(mul_469, [0, 2, 3]);  mul_469 = None
        mul_470 = torch.ops.aten.mul.Tensor(sum_56, 0.01020408163265306)
        unsqueeze_337 = torch.ops.aten.unsqueeze.default(mul_470, 0);  mul_470 = None
        unsqueeze_338 = torch.ops.aten.unsqueeze.default(unsqueeze_337, 2);  unsqueeze_337 = None
        unsqueeze_339 = torch.ops.aten.unsqueeze.default(unsqueeze_338, 3);  unsqueeze_338 = None
        mul_471 = torch.ops.aten.mul.Tensor(sum_57, 0.01020408163265306)
        squeeze_112 = torch.ops.aten.squeeze.dims(rsqrt_37, [0, 2, 3]);  rsqrt_37 = None
        mul_472 = torch.ops.aten.mul.Tensor(squeeze_112, squeeze_112)
        mul_473 = torch.ops.aten.mul.Tensor(mul_471, mul_472);  mul_471 = mul_472 = None
        unsqueeze_340 = torch.ops.aten.unsqueeze.default(mul_473, 0);  mul_473 = None
        unsqueeze_341 = torch.ops.aten.unsqueeze.default(unsqueeze_340, 2);  unsqueeze_340 = None
        unsqueeze_342 = torch.ops.aten.unsqueeze.default(unsqueeze_341, 3);  unsqueeze_341 = None
        mul_474 = torch.ops.aten.mul.Tensor(squeeze_112, primals_248);  primals_248 = None
        unsqueeze_343 = torch.ops.aten.unsqueeze.default(mul_474, 0);  mul_474 = None
        unsqueeze_344 = torch.ops.aten.unsqueeze.default(unsqueeze_343, 2);  unsqueeze_343 = None
        unsqueeze_345 = torch.ops.aten.unsqueeze.default(unsqueeze_344, 3);  unsqueeze_344 = None
        mul_475 = torch.ops.aten.mul.Tensor(sub_78, unsqueeze_342);  sub_78 = unsqueeze_342 = None
        sub_80 = torch.ops.aten.sub.Tensor(where_19, mul_475);  where_19 = mul_475 = None
        sub_81 = torch.ops.aten.sub.Tensor(sub_80, unsqueeze_339);  sub_80 = unsqueeze_339 = None
        mul_476 = torch.ops.aten.mul.Tensor(sub_81, unsqueeze_345);  sub_81 = unsqueeze_345 = None
        mul_477 = torch.ops.aten.mul.Tensor(sum_57, squeeze_112);  sum_57 = squeeze_112 = None
        convolution_backward_8 = torch.ops.aten.convolution_backward.default(mul_476, div_18, primals_244, [0], [2, 2], [2, 2], [1, 1], False, [0, 0], 672, [True, True, False]);  mul_476 = div_18 = primals_244 = None
        getitem_116 = convolution_backward_8[0]
        getitem_117 = convolution_backward_8[1];  convolution_backward_8 = None
        sub_36 = torch.ops.aten.sub.Tensor(convolution_36, getitem_73)
        mul_280 = torch.ops.aten.mul.Tensor(sub_36, rsqrt_36);  sub_36 = None
        unsqueeze_174 = torch.ops.aten.unsqueeze.default(primals_242, -1)
        unsqueeze_175 = torch.ops.aten.unsqueeze.default(unsqueeze_174, -1);  unsqueeze_174 = None
        mul_286 = torch.ops.aten.mul.Tensor(mul_280, unsqueeze_175);  mul_280 = unsqueeze_175 = None
        unsqueeze_176 = torch.ops.aten.unsqueeze.default(primals_243, -1);  primals_243 = None
        unsqueeze_177 = torch.ops.aten.unsqueeze.default(unsqueeze_176, -1);  unsqueeze_176 = None
        add_220 = torch.ops.aten.add.Tensor(mul_286, unsqueeze_177);  mul_286 = unsqueeze_177 = None
        le_10 = torch.ops.aten.le.Scalar(add_220, -3)
        lt_11 = torch.ops.aten.lt.Scalar(add_220, 3)
        div_41 = torch.ops.aten.div.Tensor(add_220, 3);  add_220 = None
        add_297 = torch.ops.aten.add.Tensor(div_41, 0.5);  div_41 = None
        mul_478 = torch.ops.aten.mul.Tensor(getitem_116, add_297);  add_297 = None
        where_20 = torch.ops.aten.where.self(lt_11, mul_478, getitem_116);  lt_11 = mul_478 = getitem_116 = None
        where_21 = torch.ops.aten.where.self(le_10, full_default, where_20);  le_10 = where_20 = None
        squeeze_108 = torch.ops.aten.squeeze.dims(getitem_73, [0, 2, 3]);  getitem_73 = None
        unsqueeze_346 = torch.ops.aten.unsqueeze.default(squeeze_108, 0);  squeeze_108 = None
        unsqueeze_347 = torch.ops.aten.unsqueeze.default(unsqueeze_346, 2);  unsqueeze_346 = None
        unsqueeze_348 = torch.ops.aten.unsqueeze.default(unsqueeze_347, 3);  unsqueeze_347 = None
        sum_58 = torch.ops.aten.sum.dim_IntList(where_21, [0, 2, 3])
        sub_82 = torch.ops.aten.sub.Tensor(convolution_36, unsqueeze_348);  convolution_36 = unsqueeze_348 = None
        mul_479 = torch.ops.aten.mul.Tensor(where_21, sub_82)
        sum_59 = torch.ops.aten.sum.dim_IntList(mul_479, [0, 2, 3]);  mul_479 = None
        mul_480 = torch.ops.aten.mul.Tensor(sum_58, 0.002551020408163265)
        unsqueeze_349 = torch.ops.aten.unsqueeze.default(mul_480, 0);  mul_480 = None
        unsqueeze_350 = torch.ops.aten.unsqueeze.default(unsqueeze_349, 2);  unsqueeze_349 = None
        unsqueeze_351 = torch.ops.aten.unsqueeze.default(unsqueeze_350, 3);  unsqueeze_350 = None
        mul_481 = torch.ops.aten.mul.Tensor(sum_59, 0.002551020408163265)
        squeeze_109 = torch.ops.aten.squeeze.dims(rsqrt_36, [0, 2, 3]);  rsqrt_36 = None
        mul_482 = torch.ops.aten.mul.Tensor(squeeze_109, squeeze_109)
        mul_483 = torch.ops.aten.mul.Tensor(mul_481, mul_482);  mul_481 = mul_482 = None
        unsqueeze_352 = torch.ops.aten.unsqueeze.default(mul_483, 0);  mul_483 = None
        unsqueeze_353 = torch.ops.aten.unsqueeze.default(unsqueeze_352, 2);  unsqueeze_352 = None
        unsqueeze_354 = torch.ops.aten.unsqueeze.default(unsqueeze_353, 3);  unsqueeze_353 = None
        mul_484 = torch.ops.aten.mul.Tensor(squeeze_109, primals_242);  primals_242 = None
        unsqueeze_355 = torch.ops.aten.unsqueeze.default(mul_484, 0);  mul_484 = None
        unsqueeze_356 = torch.ops.aten.unsqueeze.default(unsqueeze_355, 2);  unsqueeze_355 = None
        unsqueeze_357 = torch.ops.aten.unsqueeze.default(unsqueeze_356, 3);  unsqueeze_356 = None
        mul_485 = torch.ops.aten.mul.Tensor(sub_82, unsqueeze_354);  sub_82 = unsqueeze_354 = None
        sub_84 = torch.ops.aten.sub.Tensor(where_21, mul_485);  where_21 = mul_485 = None
        sub_85 = torch.ops.aten.sub.Tensor(sub_84, unsqueeze_351);  sub_84 = unsqueeze_351 = None
        mul_486 = torch.ops.aten.mul.Tensor(sub_85, unsqueeze_357);  sub_85 = unsqueeze_357 = None
        mul_487 = torch.ops.aten.mul.Tensor(sum_59, squeeze_109);  sum_59 = squeeze_109 = None
        convolution_backward_9 = torch.ops.aten.convolution_backward.default(mul_486, add_215, primals_238, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_486 = add_215 = primals_238 = None
        getitem_119 = convolution_backward_9[0]
        getitem_120 = convolution_backward_9[1];  convolution_backward_9 = None
        sum_60 = torch.ops.aten.sum.dim_IntList(getitem_119, [0, 2, 3])
        sub_86 = torch.ops.aten.sub.Tensor(convolution_35, unsqueeze_360);  convolution_35 = unsqueeze_360 = None
        mul_488 = torch.ops.aten.mul.Tensor(getitem_119, sub_86)
        sum_61 = torch.ops.aten.sum.dim_IntList(mul_488, [0, 2, 3]);  mul_488 = None
        mul_489 = torch.ops.aten.mul.Tensor(sum_60, 0.002551020408163265)
        unsqueeze_361 = torch.ops.aten.unsqueeze.default(mul_489, 0);  mul_489 = None
        unsqueeze_362 = torch.ops.aten.unsqueeze.default(unsqueeze_361, 2);  unsqueeze_361 = None
        unsqueeze_363 = torch.ops.aten.unsqueeze.default(unsqueeze_362, 3);  unsqueeze_362 = None
        mul_490 = torch.ops.aten.mul.Tensor(sum_61, 0.002551020408163265)
        mul_491 = torch.ops.aten.mul.Tensor(squeeze_106, squeeze_106)
        mul_492 = torch.ops.aten.mul.Tensor(mul_490, mul_491);  mul_490 = mul_491 = None
        unsqueeze_364 = torch.ops.aten.unsqueeze.default(mul_492, 0);  mul_492 = None
        unsqueeze_365 = torch.ops.aten.unsqueeze.default(unsqueeze_364, 2);  unsqueeze_364 = None
        unsqueeze_366 = torch.ops.aten.unsqueeze.default(unsqueeze_365, 3);  unsqueeze_365 = None
        mul_493 = torch.ops.aten.mul.Tensor(squeeze_106, primals_236);  primals_236 = None
        unsqueeze_367 = torch.ops.aten.unsqueeze.default(mul_493, 0);  mul_493 = None
        unsqueeze_368 = torch.ops.aten.unsqueeze.default(unsqueeze_367, 2);  unsqueeze_367 = None
        unsqueeze_369 = torch.ops.aten.unsqueeze.default(unsqueeze_368, 3);  unsqueeze_368 = None
        mul_494 = torch.ops.aten.mul.Tensor(sub_86, unsqueeze_366);  sub_86 = unsqueeze_366 = None
        sub_88 = torch.ops.aten.sub.Tensor(getitem_119, mul_494);  mul_494 = None
        sub_89 = torch.ops.aten.sub.Tensor(sub_88, unsqueeze_363);  sub_88 = unsqueeze_363 = None
        mul_495 = torch.ops.aten.mul.Tensor(sub_89, unsqueeze_369);  sub_89 = unsqueeze_369 = None
        mul_496 = torch.ops.aten.mul.Tensor(sum_61, squeeze_106);  sum_61 = squeeze_106 = None
        convolution_backward_10 = torch.ops.aten.convolution_backward.default(mul_495, mul_272, primals_232, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_495 = mul_272 = primals_232 = None
        getitem_122 = convolution_backward_10[0]
        getitem_123 = convolution_backward_10[1];  convolution_backward_10 = None
        add_209 = torch.ops.aten.add.Tensor(unsqueeze_169, 3)
        clamp_min_17 = torch.ops.aten.clamp_min.default(add_209, 0);  add_209 = None
        clamp_max_17 = torch.ops.aten.clamp_max.default(clamp_min_17, 6);  clamp_min_17 = None
        div_17 = torch.ops.aten.div.Tensor(clamp_max_17, 6);  clamp_max_17 = None
        mul_497 = torch.ops.aten.mul.Tensor(getitem_122, div_17);  div_17 = None
        sub_34 = torch.ops.aten.sub.Tensor(convolution_34, getitem_69)
        mul_262 = torch.ops.aten.mul.Tensor(sub_34, rsqrt_34);  sub_34 = None
        unsqueeze_160 = torch.ops.aten.unsqueeze.default(primals_226, -1)
        unsqueeze_161 = torch.ops.aten.unsqueeze.default(unsqueeze_160, -1);  unsqueeze_160 = None
        mul_268 = torch.ops.aten.mul.Tensor(mul_262, unsqueeze_161);  mul_262 = unsqueeze_161 = None
        unsqueeze_162 = torch.ops.aten.unsqueeze.default(primals_227, -1);  primals_227 = None
        unsqueeze_163 = torch.ops.aten.unsqueeze.default(unsqueeze_162, -1);  unsqueeze_162 = None
        add_205 = torch.ops.aten.add.Tensor(mul_268, unsqueeze_163);  mul_268 = unsqueeze_163 = None
        add_206 = torch.ops.aten.add.Tensor(add_205, 3)
        clamp_min_16 = torch.ops.aten.clamp_min.default(add_206, 0);  add_206 = None
        clamp_max_16 = torch.ops.aten.clamp_max.default(clamp_min_16, 6);  clamp_min_16 = None
        mul_269 = torch.ops.aten.mul.Tensor(add_205, clamp_max_16);  clamp_max_16 = None
        div_16 = torch.ops.aten.div.Tensor(mul_269, 6);  mul_269 = None
        mul_498 = torch.ops.aten.mul.Tensor(getitem_122, div_16);  getitem_122 = div_16 = None
        sum_62 = torch.ops.aten.sum.dim_IntList(mul_498, [2, 3], True);  mul_498 = None
        gt_3 = torch.ops.aten.gt.Scalar(unsqueeze_169, -3.0)
        lt_12 = torch.ops.aten.lt.Scalar(unsqueeze_169, 3.0);  unsqueeze_169 = None
        bitwise_and_3 = torch.ops.aten.bitwise_and.Tensor(gt_3, lt_12);  gt_3 = lt_12 = None
        mul_499 = torch.ops.aten.mul.Tensor(sum_62, 0.16666666666666666);  sum_62 = None
        where_22 = torch.ops.aten.where.self(bitwise_and_3, mul_499, full_default);  bitwise_and_3 = mul_499 = None
        squeeze_156 = torch.ops.aten.squeeze.dim(where_22, 3);  where_22 = None
        squeeze_157 = torch.ops.aten.squeeze.dim(squeeze_156, 2);  squeeze_156 = None
        sum_63 = torch.ops.aten.sum.dim_IntList(squeeze_157, [0], True)
        view_60 = torch.ops.aten.view.default(sum_63, [672]);  sum_63 = None
        unsqueeze_370 = torch.ops.aten.unsqueeze.default(squeeze_157, -1);  squeeze_157 = None
        expand_10 = torch.ops.aten.expand.default(unsqueeze_370, [2, 672, 168]);  unsqueeze_370 = None
        view_18 = torch.ops.aten.view.default(relu_15, [2, 168])
        unsqueeze_167 = torch.ops.aten.unsqueeze.default(view_18, 1);  view_18 = None
        mul_500 = torch.ops.aten.mul.Tensor(expand_10, unsqueeze_167);  unsqueeze_167 = None
        view_19 = torch.ops.aten.view.default(primals_230, [672, 168]);  primals_230 = None
        mul_501 = torch.ops.aten.mul.Tensor(expand_10, view_19);  expand_10 = view_19 = None
        sum_64 = torch.ops.aten.sum.dim_IntList(mul_501, [1], True);  mul_501 = None
        sum_65 = torch.ops.aten.sum.dim_IntList(mul_500, [0], True);  mul_500 = None
        view_61 = torch.ops.aten.view.default(sum_65, [672, 168]);  sum_65 = None
        view_62 = torch.ops.aten.view.default(view_61, [672, 168, 1, 1]);  view_61 = None
        squeeze_158 = torch.ops.aten.squeeze.dim(sum_64, 1);  sum_64 = None
        view_63 = torch.ops.aten.view.default(squeeze_158, [2, 168, 1, 1]);  squeeze_158 = None
        le_11 = torch.ops.aten.le.Scalar(relu_15, 0);  relu_15 = None
        where_23 = torch.ops.aten.where.self(le_11, full_default, view_63);  le_11 = view_63 = None
        squeeze_159 = torch.ops.aten.squeeze.dim(where_23, 3);  where_23 = None
        squeeze_160 = torch.ops.aten.squeeze.dim(squeeze_159, 2);  squeeze_159 = None
        sum_66 = torch.ops.aten.sum.dim_IntList(squeeze_160, [0], True)
        view_64 = torch.ops.aten.view.default(sum_66, [168]);  sum_66 = None
        unsqueeze_371 = torch.ops.aten.unsqueeze.default(squeeze_160, -1);  squeeze_160 = None
        expand_11 = torch.ops.aten.expand.default(unsqueeze_371, [2, 168, 672]);  unsqueeze_371 = None
        mul_502 = torch.ops.aten.mul.Tensor(expand_11, unsqueeze_164);  unsqueeze_164 = None
        view_17 = torch.ops.aten.view.default(primals_228, [168, 672]);  primals_228 = None
        mul_503 = torch.ops.aten.mul.Tensor(expand_11, view_17);  expand_11 = view_17 = None
        sum_67 = torch.ops.aten.sum.dim_IntList(mul_503, [1], True);  mul_503 = None
        sum_68 = torch.ops.aten.sum.dim_IntList(mul_502, [0], True);  mul_502 = None
        view_65 = torch.ops.aten.view.default(sum_68, [168, 672]);  sum_68 = None
        view_66 = torch.ops.aten.view.default(view_65, [168, 672, 1, 1]);  view_65 = None
        squeeze_161 = torch.ops.aten.squeeze.dim(sum_67, 1);  sum_67 = None
        view_67 = torch.ops.aten.view.default(squeeze_161, [2, 672, 1, 1]);  squeeze_161 = None
        expand_12 = torch.ops.aten.expand.default(view_67, [2, 672, 14, 14]);  view_67 = None
        div_42 = torch.ops.aten.div.Scalar(expand_12, 196);  expand_12 = None
        add_298 = torch.ops.aten.add.Tensor(mul_497, div_42);  mul_497 = div_42 = None
        le_12 = torch.ops.aten.le.Scalar(add_205, -3)
        lt_13 = torch.ops.aten.lt.Scalar(add_205, 3)
        div_43 = torch.ops.aten.div.Tensor(add_205, 3);  add_205 = None
        add_299 = torch.ops.aten.add.Tensor(div_43, 0.5);  div_43 = None
        mul_504 = torch.ops.aten.mul.Tensor(add_298, add_299);  add_299 = None
        where_24 = torch.ops.aten.where.self(lt_13, mul_504, add_298);  lt_13 = mul_504 = add_298 = None
        where_25 = torch.ops.aten.where.self(le_12, full_default, where_24);  le_12 = where_24 = None
        squeeze_102 = torch.ops.aten.squeeze.dims(getitem_69, [0, 2, 3]);  getitem_69 = None
        unsqueeze_372 = torch.ops.aten.unsqueeze.default(squeeze_102, 0);  squeeze_102 = None
        unsqueeze_373 = torch.ops.aten.unsqueeze.default(unsqueeze_372, 2);  unsqueeze_372 = None
        unsqueeze_374 = torch.ops.aten.unsqueeze.default(unsqueeze_373, 3);  unsqueeze_373 = None
        sum_69 = torch.ops.aten.sum.dim_IntList(where_25, [0, 2, 3])
        sub_90 = torch.ops.aten.sub.Tensor(convolution_34, unsqueeze_374);  convolution_34 = unsqueeze_374 = None
        mul_505 = torch.ops.aten.mul.Tensor(where_25, sub_90)
        sum_70 = torch.ops.aten.sum.dim_IntList(mul_505, [0, 2, 3]);  mul_505 = None
        mul_506 = torch.ops.aten.mul.Tensor(sum_69, 0.002551020408163265)
        unsqueeze_375 = torch.ops.aten.unsqueeze.default(mul_506, 0);  mul_506 = None
        unsqueeze_376 = torch.ops.aten.unsqueeze.default(unsqueeze_375, 2);  unsqueeze_375 = None
        unsqueeze_377 = torch.ops.aten.unsqueeze.default(unsqueeze_376, 3);  unsqueeze_376 = None
        mul_507 = torch.ops.aten.mul.Tensor(sum_70, 0.002551020408163265)
        squeeze_103 = torch.ops.aten.squeeze.dims(rsqrt_34, [0, 2, 3]);  rsqrt_34 = None
        mul_508 = torch.ops.aten.mul.Tensor(squeeze_103, squeeze_103)
        mul_509 = torch.ops.aten.mul.Tensor(mul_507, mul_508);  mul_507 = mul_508 = None
        unsqueeze_378 = torch.ops.aten.unsqueeze.default(mul_509, 0);  mul_509 = None
        unsqueeze_379 = torch.ops.aten.unsqueeze.default(unsqueeze_378, 2);  unsqueeze_378 = None
        unsqueeze_380 = torch.ops.aten.unsqueeze.default(unsqueeze_379, 3);  unsqueeze_379 = None
        mul_510 = torch.ops.aten.mul.Tensor(squeeze_103, primals_226);  primals_226 = None
        unsqueeze_381 = torch.ops.aten.unsqueeze.default(mul_510, 0);  mul_510 = None
        unsqueeze_382 = torch.ops.aten.unsqueeze.default(unsqueeze_381, 2);  unsqueeze_381 = None
        unsqueeze_383 = torch.ops.aten.unsqueeze.default(unsqueeze_382, 3);  unsqueeze_382 = None
        mul_511 = torch.ops.aten.mul.Tensor(sub_90, unsqueeze_380);  sub_90 = unsqueeze_380 = None
        sub_92 = torch.ops.aten.sub.Tensor(where_25, mul_511);  where_25 = mul_511 = None
        sub_93 = torch.ops.aten.sub.Tensor(sub_92, unsqueeze_377);  sub_92 = unsqueeze_377 = None
        mul_512 = torch.ops.aten.mul.Tensor(sub_93, unsqueeze_383);  sub_93 = unsqueeze_383 = None
        mul_513 = torch.ops.aten.mul.Tensor(sum_70, squeeze_103);  sum_70 = squeeze_103 = None
        convolution_backward_11 = torch.ops.aten.convolution_backward.default(mul_512, div_15, primals_222, [0], [1, 1], [1, 1], [1, 1], False, [0, 0], 672, [True, True, False]);  mul_512 = div_15 = primals_222 = None
        getitem_125 = convolution_backward_11[0]
        getitem_126 = convolution_backward_11[1];  convolution_backward_11 = None
        sub_33 = torch.ops.aten.sub.Tensor(convolution_33, getitem_67)
        mul_254 = torch.ops.aten.mul.Tensor(sub_33, rsqrt_33);  sub_33 = None
        unsqueeze_156 = torch.ops.aten.unsqueeze.default(primals_220, -1)
        unsqueeze_157 = torch.ops.aten.unsqueeze.default(unsqueeze_156, -1);  unsqueeze_156 = None
        mul_260 = torch.ops.aten.mul.Tensor(mul_254, unsqueeze_157);  mul_254 = unsqueeze_157 = None
        unsqueeze_158 = torch.ops.aten.unsqueeze.default(primals_221, -1);  primals_221 = None
        unsqueeze_159 = torch.ops.aten.unsqueeze.default(unsqueeze_158, -1);  unsqueeze_158 = None
        add_199 = torch.ops.aten.add.Tensor(mul_260, unsqueeze_159);  mul_260 = unsqueeze_159 = None
        le_13 = torch.ops.aten.le.Scalar(add_199, -3)
        lt_14 = torch.ops.aten.lt.Scalar(add_199, 3)
        div_44 = torch.ops.aten.div.Tensor(add_199, 3);  add_199 = None
        add_300 = torch.ops.aten.add.Tensor(div_44, 0.5);  div_44 = None
        mul_514 = torch.ops.aten.mul.Tensor(getitem_125, add_300);  add_300 = None
        where_26 = torch.ops.aten.where.self(lt_14, mul_514, getitem_125);  lt_14 = mul_514 = getitem_125 = None
        where_27 = torch.ops.aten.where.self(le_13, full_default, where_26);  le_13 = where_26 = None
        squeeze_99 = torch.ops.aten.squeeze.dims(getitem_67, [0, 2, 3]);  getitem_67 = None
        unsqueeze_384 = torch.ops.aten.unsqueeze.default(squeeze_99, 0);  squeeze_99 = None
        unsqueeze_385 = torch.ops.aten.unsqueeze.default(unsqueeze_384, 2);  unsqueeze_384 = None
        unsqueeze_386 = torch.ops.aten.unsqueeze.default(unsqueeze_385, 3);  unsqueeze_385 = None
        sum_71 = torch.ops.aten.sum.dim_IntList(where_27, [0, 2, 3])
        sub_94 = torch.ops.aten.sub.Tensor(convolution_33, unsqueeze_386);  convolution_33 = unsqueeze_386 = None
        mul_515 = torch.ops.aten.mul.Tensor(where_27, sub_94)
        sum_72 = torch.ops.aten.sum.dim_IntList(mul_515, [0, 2, 3]);  mul_515 = None
        mul_516 = torch.ops.aten.mul.Tensor(sum_71, 0.002551020408163265)
        unsqueeze_387 = torch.ops.aten.unsqueeze.default(mul_516, 0);  mul_516 = None
        unsqueeze_388 = torch.ops.aten.unsqueeze.default(unsqueeze_387, 2);  unsqueeze_387 = None
        unsqueeze_389 = torch.ops.aten.unsqueeze.default(unsqueeze_388, 3);  unsqueeze_388 = None
        mul_517 = torch.ops.aten.mul.Tensor(sum_72, 0.002551020408163265)
        squeeze_100 = torch.ops.aten.squeeze.dims(rsqrt_33, [0, 2, 3]);  rsqrt_33 = None
        mul_518 = torch.ops.aten.mul.Tensor(squeeze_100, squeeze_100)
        mul_519 = torch.ops.aten.mul.Tensor(mul_517, mul_518);  mul_517 = mul_518 = None
        unsqueeze_390 = torch.ops.aten.unsqueeze.default(mul_519, 0);  mul_519 = None
        unsqueeze_391 = torch.ops.aten.unsqueeze.default(unsqueeze_390, 2);  unsqueeze_390 = None
        unsqueeze_392 = torch.ops.aten.unsqueeze.default(unsqueeze_391, 3);  unsqueeze_391 = None
        mul_520 = torch.ops.aten.mul.Tensor(squeeze_100, primals_220);  primals_220 = None
        unsqueeze_393 = torch.ops.aten.unsqueeze.default(mul_520, 0);  mul_520 = None
        unsqueeze_394 = torch.ops.aten.unsqueeze.default(unsqueeze_393, 2);  unsqueeze_393 = None
        unsqueeze_395 = torch.ops.aten.unsqueeze.default(unsqueeze_394, 3);  unsqueeze_394 = None
        mul_521 = torch.ops.aten.mul.Tensor(sub_94, unsqueeze_392);  sub_94 = unsqueeze_392 = None
        sub_96 = torch.ops.aten.sub.Tensor(where_27, mul_521);  where_27 = mul_521 = None
        sub_97 = torch.ops.aten.sub.Tensor(sub_96, unsqueeze_389);  sub_96 = unsqueeze_389 = None
        mul_522 = torch.ops.aten.mul.Tensor(sub_97, unsqueeze_395);  sub_97 = unsqueeze_395 = None
        mul_523 = torch.ops.aten.mul.Tensor(sum_72, squeeze_100);  sum_72 = squeeze_100 = None
        convolution_backward_12 = torch.ops.aten.convolution_backward.default(mul_522, add_194, primals_216, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_522 = add_194 = primals_216 = None
        getitem_128 = convolution_backward_12[0]
        getitem_129 = convolution_backward_12[1];  convolution_backward_12 = None
        add_301 = torch.ops.aten.add.Tensor(getitem_119, getitem_128);  getitem_119 = getitem_128 = None
        sum_73 = torch.ops.aten.sum.dim_IntList(add_301, [0, 2, 3])
        sub_98 = torch.ops.aten.sub.Tensor(convolution_32, unsqueeze_398);  convolution_32 = unsqueeze_398 = None
        mul_524 = torch.ops.aten.mul.Tensor(add_301, sub_98)
        sum_74 = torch.ops.aten.sum.dim_IntList(mul_524, [0, 2, 3]);  mul_524 = None
        mul_525 = torch.ops.aten.mul.Tensor(sum_73, 0.002551020408163265)
        unsqueeze_399 = torch.ops.aten.unsqueeze.default(mul_525, 0);  mul_525 = None
        unsqueeze_400 = torch.ops.aten.unsqueeze.default(unsqueeze_399, 2);  unsqueeze_399 = None
        unsqueeze_401 = torch.ops.aten.unsqueeze.default(unsqueeze_400, 3);  unsqueeze_400 = None
        mul_526 = torch.ops.aten.mul.Tensor(sum_74, 0.002551020408163265)
        mul_527 = torch.ops.aten.mul.Tensor(squeeze_97, squeeze_97)
        mul_528 = torch.ops.aten.mul.Tensor(mul_526, mul_527);  mul_526 = mul_527 = None
        unsqueeze_402 = torch.ops.aten.unsqueeze.default(mul_528, 0);  mul_528 = None
        unsqueeze_403 = torch.ops.aten.unsqueeze.default(unsqueeze_402, 2);  unsqueeze_402 = None
        unsqueeze_404 = torch.ops.aten.unsqueeze.default(unsqueeze_403, 3);  unsqueeze_403 = None
        mul_529 = torch.ops.aten.mul.Tensor(squeeze_97, primals_214);  primals_214 = None
        unsqueeze_405 = torch.ops.aten.unsqueeze.default(mul_529, 0);  mul_529 = None
        unsqueeze_406 = torch.ops.aten.unsqueeze.default(unsqueeze_405, 2);  unsqueeze_405 = None
        unsqueeze_407 = torch.ops.aten.unsqueeze.default(unsqueeze_406, 3);  unsqueeze_406 = None
        mul_530 = torch.ops.aten.mul.Tensor(sub_98, unsqueeze_404);  sub_98 = unsqueeze_404 = None
        sub_100 = torch.ops.aten.sub.Tensor(add_301, mul_530);  add_301 = mul_530 = None
        sub_101 = torch.ops.aten.sub.Tensor(sub_100, unsqueeze_401);  sub_100 = unsqueeze_401 = None
        mul_531 = torch.ops.aten.mul.Tensor(sub_101, unsqueeze_407);  sub_101 = unsqueeze_407 = None
        mul_532 = torch.ops.aten.mul.Tensor(sum_74, squeeze_97);  sum_74 = squeeze_97 = None
        convolution_backward_13 = torch.ops.aten.convolution_backward.default(mul_531, mul_246, primals_210, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_531 = mul_246 = primals_210 = None
        getitem_131 = convolution_backward_13[0]
        getitem_132 = convolution_backward_13[1];  convolution_backward_13 = None
        add_189 = torch.ops.aten.add.Tensor(unsqueeze_151, 3)
        clamp_min_14 = torch.ops.aten.clamp_min.default(add_189, 0);  add_189 = None
        clamp_max_14 = torch.ops.aten.clamp_max.default(clamp_min_14, 6);  clamp_min_14 = None
        div_14 = torch.ops.aten.div.Tensor(clamp_max_14, 6);  clamp_max_14 = None
        mul_533 = torch.ops.aten.mul.Tensor(getitem_131, div_14);  div_14 = None
        sub_31 = torch.ops.aten.sub.Tensor(convolution_31, getitem_63)
        mul_236 = torch.ops.aten.mul.Tensor(sub_31, rsqrt_31);  sub_31 = None
        unsqueeze_142 = torch.ops.aten.unsqueeze.default(primals_204, -1)
        unsqueeze_143 = torch.ops.aten.unsqueeze.default(unsqueeze_142, -1);  unsqueeze_142 = None
        mul_242 = torch.ops.aten.mul.Tensor(mul_236, unsqueeze_143);  mul_236 = unsqueeze_143 = None
        unsqueeze_144 = torch.ops.aten.unsqueeze.default(primals_205, -1);  primals_205 = None
        unsqueeze_145 = torch.ops.aten.unsqueeze.default(unsqueeze_144, -1);  unsqueeze_144 = None
        add_185 = torch.ops.aten.add.Tensor(mul_242, unsqueeze_145);  mul_242 = unsqueeze_145 = None
        add_186 = torch.ops.aten.add.Tensor(add_185, 3)
        clamp_min_13 = torch.ops.aten.clamp_min.default(add_186, 0);  add_186 = None
        clamp_max_13 = torch.ops.aten.clamp_max.default(clamp_min_13, 6);  clamp_min_13 = None
        mul_243 = torch.ops.aten.mul.Tensor(add_185, clamp_max_13);  clamp_max_13 = None
        div_13 = torch.ops.aten.div.Tensor(mul_243, 6);  mul_243 = None
        mul_534 = torch.ops.aten.mul.Tensor(getitem_131, div_13);  getitem_131 = div_13 = None
        sum_75 = torch.ops.aten.sum.dim_IntList(mul_534, [2, 3], True);  mul_534 = None
        gt_4 = torch.ops.aten.gt.Scalar(unsqueeze_151, -3.0)
        lt_15 = torch.ops.aten.lt.Scalar(unsqueeze_151, 3.0);  unsqueeze_151 = None
        bitwise_and_4 = torch.ops.aten.bitwise_and.Tensor(gt_4, lt_15);  gt_4 = lt_15 = None
        mul_535 = torch.ops.aten.mul.Tensor(sum_75, 0.16666666666666666);  sum_75 = None
        where_28 = torch.ops.aten.where.self(bitwise_and_4, mul_535, full_default);  bitwise_and_4 = mul_535 = None
        squeeze_162 = torch.ops.aten.squeeze.dim(where_28, 3);  where_28 = None
        squeeze_163 = torch.ops.aten.squeeze.dim(squeeze_162, 2);  squeeze_162 = None
        sum_76 = torch.ops.aten.sum.dim_IntList(squeeze_163, [0], True)
        view_68 = torch.ops.aten.view.default(sum_76, [480]);  sum_76 = None
        unsqueeze_408 = torch.ops.aten.unsqueeze.default(squeeze_163, -1);  squeeze_163 = None
        expand_13 = torch.ops.aten.expand.default(unsqueeze_408, [2, 480, 120]);  unsqueeze_408 = None
        view_14 = torch.ops.aten.view.default(relu_14, [2, 120])
        unsqueeze_149 = torch.ops.aten.unsqueeze.default(view_14, 1);  view_14 = None
        mul_536 = torch.ops.aten.mul.Tensor(expand_13, unsqueeze_149);  unsqueeze_149 = None
        view_15 = torch.ops.aten.view.default(primals_208, [480, 120]);  primals_208 = None
        mul_537 = torch.ops.aten.mul.Tensor(expand_13, view_15);  expand_13 = view_15 = None
        sum_77 = torch.ops.aten.sum.dim_IntList(mul_537, [1], True);  mul_537 = None
        sum_78 = torch.ops.aten.sum.dim_IntList(mul_536, [0], True);  mul_536 = None
        view_69 = torch.ops.aten.view.default(sum_78, [480, 120]);  sum_78 = None
        view_70 = torch.ops.aten.view.default(view_69, [480, 120, 1, 1]);  view_69 = None
        squeeze_164 = torch.ops.aten.squeeze.dim(sum_77, 1);  sum_77 = None
        view_71 = torch.ops.aten.view.default(squeeze_164, [2, 120, 1, 1]);  squeeze_164 = None
        le_14 = torch.ops.aten.le.Scalar(relu_14, 0);  relu_14 = None
        where_29 = torch.ops.aten.where.self(le_14, full_default, view_71);  le_14 = view_71 = None
        squeeze_165 = torch.ops.aten.squeeze.dim(where_29, 3);  where_29 = None
        squeeze_166 = torch.ops.aten.squeeze.dim(squeeze_165, 2);  squeeze_165 = None
        sum_79 = torch.ops.aten.sum.dim_IntList(squeeze_166, [0], True)
        view_72 = torch.ops.aten.view.default(sum_79, [120]);  sum_79 = None
        unsqueeze_409 = torch.ops.aten.unsqueeze.default(squeeze_166, -1);  squeeze_166 = None
        expand_14 = torch.ops.aten.expand.default(unsqueeze_409, [2, 120, 480]);  unsqueeze_409 = None
        mul_538 = torch.ops.aten.mul.Tensor(expand_14, unsqueeze_146);  unsqueeze_146 = None
        view_13 = torch.ops.aten.view.default(primals_206, [120, 480]);  primals_206 = None
        mul_539 = torch.ops.aten.mul.Tensor(expand_14, view_13);  expand_14 = view_13 = None
        sum_80 = torch.ops.aten.sum.dim_IntList(mul_539, [1], True);  mul_539 = None
        sum_81 = torch.ops.aten.sum.dim_IntList(mul_538, [0], True);  mul_538 = None
        view_73 = torch.ops.aten.view.default(sum_81, [120, 480]);  sum_81 = None
        view_74 = torch.ops.aten.view.default(view_73, [120, 480, 1, 1]);  view_73 = None
        squeeze_167 = torch.ops.aten.squeeze.dim(sum_80, 1);  sum_80 = None
        view_75 = torch.ops.aten.view.default(squeeze_167, [2, 480, 1, 1]);  squeeze_167 = None
        expand_15 = torch.ops.aten.expand.default(view_75, [2, 480, 14, 14]);  view_75 = None
        div_45 = torch.ops.aten.div.Scalar(expand_15, 196);  expand_15 = None
        add_302 = torch.ops.aten.add.Tensor(mul_533, div_45);  mul_533 = div_45 = None
        le_15 = torch.ops.aten.le.Scalar(add_185, -3)
        lt_16 = torch.ops.aten.lt.Scalar(add_185, 3)
        div_46 = torch.ops.aten.div.Tensor(add_185, 3);  add_185 = None
        add_303 = torch.ops.aten.add.Tensor(div_46, 0.5);  div_46 = None
        mul_540 = torch.ops.aten.mul.Tensor(add_302, add_303);  add_303 = None
        where_30 = torch.ops.aten.where.self(lt_16, mul_540, add_302);  lt_16 = mul_540 = add_302 = None
        where_31 = torch.ops.aten.where.self(le_15, full_default, where_30);  le_15 = where_30 = None
        squeeze_93 = torch.ops.aten.squeeze.dims(getitem_63, [0, 2, 3]);  getitem_63 = None
        unsqueeze_410 = torch.ops.aten.unsqueeze.default(squeeze_93, 0);  squeeze_93 = None
        unsqueeze_411 = torch.ops.aten.unsqueeze.default(unsqueeze_410, 2);  unsqueeze_410 = None
        unsqueeze_412 = torch.ops.aten.unsqueeze.default(unsqueeze_411, 3);  unsqueeze_411 = None
        sum_82 = torch.ops.aten.sum.dim_IntList(where_31, [0, 2, 3])
        sub_102 = torch.ops.aten.sub.Tensor(convolution_31, unsqueeze_412);  convolution_31 = unsqueeze_412 = None
        mul_541 = torch.ops.aten.mul.Tensor(where_31, sub_102)
        sum_83 = torch.ops.aten.sum.dim_IntList(mul_541, [0, 2, 3]);  mul_541 = None
        mul_542 = torch.ops.aten.mul.Tensor(sum_82, 0.002551020408163265)
        unsqueeze_413 = torch.ops.aten.unsqueeze.default(mul_542, 0);  mul_542 = None
        unsqueeze_414 = torch.ops.aten.unsqueeze.default(unsqueeze_413, 2);  unsqueeze_413 = None
        unsqueeze_415 = torch.ops.aten.unsqueeze.default(unsqueeze_414, 3);  unsqueeze_414 = None
        mul_543 = torch.ops.aten.mul.Tensor(sum_83, 0.002551020408163265)
        squeeze_94 = torch.ops.aten.squeeze.dims(rsqrt_31, [0, 2, 3]);  rsqrt_31 = None
        mul_544 = torch.ops.aten.mul.Tensor(squeeze_94, squeeze_94)
        mul_545 = torch.ops.aten.mul.Tensor(mul_543, mul_544);  mul_543 = mul_544 = None
        unsqueeze_416 = torch.ops.aten.unsqueeze.default(mul_545, 0);  mul_545 = None
        unsqueeze_417 = torch.ops.aten.unsqueeze.default(unsqueeze_416, 2);  unsqueeze_416 = None
        unsqueeze_418 = torch.ops.aten.unsqueeze.default(unsqueeze_417, 3);  unsqueeze_417 = None
        mul_546 = torch.ops.aten.mul.Tensor(squeeze_94, primals_204);  primals_204 = None
        unsqueeze_419 = torch.ops.aten.unsqueeze.default(mul_546, 0);  mul_546 = None
        unsqueeze_420 = torch.ops.aten.unsqueeze.default(unsqueeze_419, 2);  unsqueeze_419 = None
        unsqueeze_421 = torch.ops.aten.unsqueeze.default(unsqueeze_420, 3);  unsqueeze_420 = None
        mul_547 = torch.ops.aten.mul.Tensor(sub_102, unsqueeze_418);  sub_102 = unsqueeze_418 = None
        sub_104 = torch.ops.aten.sub.Tensor(where_31, mul_547);  where_31 = mul_547 = None
        sub_105 = torch.ops.aten.sub.Tensor(sub_104, unsqueeze_415);  sub_104 = unsqueeze_415 = None
        mul_548 = torch.ops.aten.mul.Tensor(sub_105, unsqueeze_421);  sub_105 = unsqueeze_421 = None
        mul_549 = torch.ops.aten.mul.Tensor(sum_83, squeeze_94);  sum_83 = squeeze_94 = None
        convolution_backward_14 = torch.ops.aten.convolution_backward.default(mul_548, div_12, primals_200, [0], [1, 1], [1, 1], [1, 1], False, [0, 0], 480, [True, True, False]);  mul_548 = div_12 = primals_200 = None
        getitem_134 = convolution_backward_14[0]
        getitem_135 = convolution_backward_14[1];  convolution_backward_14 = None
        sub_30 = torch.ops.aten.sub.Tensor(convolution_30, getitem_61)
        mul_228 = torch.ops.aten.mul.Tensor(sub_30, rsqrt_30);  sub_30 = None
        unsqueeze_138 = torch.ops.aten.unsqueeze.default(primals_198, -1)
        unsqueeze_139 = torch.ops.aten.unsqueeze.default(unsqueeze_138, -1);  unsqueeze_138 = None
        mul_234 = torch.ops.aten.mul.Tensor(mul_228, unsqueeze_139);  mul_228 = unsqueeze_139 = None
        unsqueeze_140 = torch.ops.aten.unsqueeze.default(primals_199, -1);  primals_199 = None
        unsqueeze_141 = torch.ops.aten.unsqueeze.default(unsqueeze_140, -1);  unsqueeze_140 = None
        add_179 = torch.ops.aten.add.Tensor(mul_234, unsqueeze_141);  mul_234 = unsqueeze_141 = None
        le_16 = torch.ops.aten.le.Scalar(add_179, -3)
        lt_17 = torch.ops.aten.lt.Scalar(add_179, 3)
        div_47 = torch.ops.aten.div.Tensor(add_179, 3);  add_179 = None
        add_304 = torch.ops.aten.add.Tensor(div_47, 0.5);  div_47 = None
        mul_550 = torch.ops.aten.mul.Tensor(getitem_134, add_304);  add_304 = None
        where_32 = torch.ops.aten.where.self(lt_17, mul_550, getitem_134);  lt_17 = mul_550 = getitem_134 = None
        where_33 = torch.ops.aten.where.self(le_16, full_default, where_32);  le_16 = where_32 = None
        squeeze_90 = torch.ops.aten.squeeze.dims(getitem_61, [0, 2, 3]);  getitem_61 = None
        unsqueeze_422 = torch.ops.aten.unsqueeze.default(squeeze_90, 0);  squeeze_90 = None
        unsqueeze_423 = torch.ops.aten.unsqueeze.default(unsqueeze_422, 2);  unsqueeze_422 = None
        unsqueeze_424 = torch.ops.aten.unsqueeze.default(unsqueeze_423, 3);  unsqueeze_423 = None
        sum_84 = torch.ops.aten.sum.dim_IntList(where_33, [0, 2, 3])
        sub_106 = torch.ops.aten.sub.Tensor(convolution_30, unsqueeze_424);  convolution_30 = unsqueeze_424 = None
        mul_551 = torch.ops.aten.mul.Tensor(where_33, sub_106)
        sum_85 = torch.ops.aten.sum.dim_IntList(mul_551, [0, 2, 3]);  mul_551 = None
        mul_552 = torch.ops.aten.mul.Tensor(sum_84, 0.002551020408163265)
        unsqueeze_425 = torch.ops.aten.unsqueeze.default(mul_552, 0);  mul_552 = None
        unsqueeze_426 = torch.ops.aten.unsqueeze.default(unsqueeze_425, 2);  unsqueeze_425 = None
        unsqueeze_427 = torch.ops.aten.unsqueeze.default(unsqueeze_426, 3);  unsqueeze_426 = None
        mul_553 = torch.ops.aten.mul.Tensor(sum_85, 0.002551020408163265)
        squeeze_91 = torch.ops.aten.squeeze.dims(rsqrt_30, [0, 2, 3]);  rsqrt_30 = None
        mul_554 = torch.ops.aten.mul.Tensor(squeeze_91, squeeze_91)
        mul_555 = torch.ops.aten.mul.Tensor(mul_553, mul_554);  mul_553 = mul_554 = None
        unsqueeze_428 = torch.ops.aten.unsqueeze.default(mul_555, 0);  mul_555 = None
        unsqueeze_429 = torch.ops.aten.unsqueeze.default(unsqueeze_428, 2);  unsqueeze_428 = None
        unsqueeze_430 = torch.ops.aten.unsqueeze.default(unsqueeze_429, 3);  unsqueeze_429 = None
        mul_556 = torch.ops.aten.mul.Tensor(squeeze_91, primals_198);  primals_198 = None
        unsqueeze_431 = torch.ops.aten.unsqueeze.default(mul_556, 0);  mul_556 = None
        unsqueeze_432 = torch.ops.aten.unsqueeze.default(unsqueeze_431, 2);  unsqueeze_431 = None
        unsqueeze_433 = torch.ops.aten.unsqueeze.default(unsqueeze_432, 3);  unsqueeze_432 = None
        mul_557 = torch.ops.aten.mul.Tensor(sub_106, unsqueeze_430);  sub_106 = unsqueeze_430 = None
        sub_108 = torch.ops.aten.sub.Tensor(where_33, mul_557);  where_33 = mul_557 = None
        sub_109 = torch.ops.aten.sub.Tensor(sub_108, unsqueeze_427);  sub_108 = unsqueeze_427 = None
        mul_558 = torch.ops.aten.mul.Tensor(sub_109, unsqueeze_433);  sub_109 = unsqueeze_433 = None
        mul_559 = torch.ops.aten.mul.Tensor(sum_85, squeeze_91);  sum_85 = squeeze_91 = None
        convolution_backward_15 = torch.ops.aten.convolution_backward.default(mul_558, add_174, primals_194, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_558 = add_174 = primals_194 = None
        getitem_137 = convolution_backward_15[0]
        getitem_138 = convolution_backward_15[1];  convolution_backward_15 = None
        sum_86 = torch.ops.aten.sum.dim_IntList(getitem_137, [0, 2, 3])
        sub_110 = torch.ops.aten.sub.Tensor(convolution_29, unsqueeze_436);  convolution_29 = unsqueeze_436 = None
        mul_560 = torch.ops.aten.mul.Tensor(getitem_137, sub_110)
        sum_87 = torch.ops.aten.sum.dim_IntList(mul_560, [0, 2, 3]);  mul_560 = None
        mul_561 = torch.ops.aten.mul.Tensor(sum_86, 0.002551020408163265)
        unsqueeze_437 = torch.ops.aten.unsqueeze.default(mul_561, 0);  mul_561 = None
        unsqueeze_438 = torch.ops.aten.unsqueeze.default(unsqueeze_437, 2);  unsqueeze_437 = None
        unsqueeze_439 = torch.ops.aten.unsqueeze.default(unsqueeze_438, 3);  unsqueeze_438 = None
        mul_562 = torch.ops.aten.mul.Tensor(sum_87, 0.002551020408163265)
        mul_563 = torch.ops.aten.mul.Tensor(squeeze_88, squeeze_88)
        mul_564 = torch.ops.aten.mul.Tensor(mul_562, mul_563);  mul_562 = mul_563 = None
        unsqueeze_440 = torch.ops.aten.unsqueeze.default(mul_564, 0);  mul_564 = None
        unsqueeze_441 = torch.ops.aten.unsqueeze.default(unsqueeze_440, 2);  unsqueeze_440 = None
        unsqueeze_442 = torch.ops.aten.unsqueeze.default(unsqueeze_441, 3);  unsqueeze_441 = None
        mul_565 = torch.ops.aten.mul.Tensor(squeeze_88, primals_192);  primals_192 = None
        unsqueeze_443 = torch.ops.aten.unsqueeze.default(mul_565, 0);  mul_565 = None
        unsqueeze_444 = torch.ops.aten.unsqueeze.default(unsqueeze_443, 2);  unsqueeze_443 = None
        unsqueeze_445 = torch.ops.aten.unsqueeze.default(unsqueeze_444, 3);  unsqueeze_444 = None
        mul_566 = torch.ops.aten.mul.Tensor(sub_110, unsqueeze_442);  sub_110 = unsqueeze_442 = None
        sub_112 = torch.ops.aten.sub.Tensor(getitem_137, mul_566);  mul_566 = None
        sub_113 = torch.ops.aten.sub.Tensor(sub_112, unsqueeze_439);  sub_112 = unsqueeze_439 = None
        mul_567 = torch.ops.aten.mul.Tensor(sub_113, unsqueeze_445);  sub_113 = unsqueeze_445 = None
        mul_568 = torch.ops.aten.mul.Tensor(sum_87, squeeze_88);  sum_87 = squeeze_88 = None
        convolution_backward_16 = torch.ops.aten.convolution_backward.default(mul_567, div_11, primals_188, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_567 = div_11 = primals_188 = None
        getitem_140 = convolution_backward_16[0]
        getitem_141 = convolution_backward_16[1];  convolution_backward_16 = None
        sub_28 = torch.ops.aten.sub.Tensor(convolution_28, getitem_57)
        mul_213 = torch.ops.aten.mul.Tensor(sub_28, rsqrt_28);  sub_28 = None
        unsqueeze_130 = torch.ops.aten.unsqueeze.default(primals_186, -1)
        unsqueeze_131 = torch.ops.aten.unsqueeze.default(unsqueeze_130, -1);  unsqueeze_130 = None
        mul_219 = torch.ops.aten.mul.Tensor(mul_213, unsqueeze_131);  mul_213 = unsqueeze_131 = None
        unsqueeze_132 = torch.ops.aten.unsqueeze.default(primals_187, -1);  primals_187 = None
        unsqueeze_133 = torch.ops.aten.unsqueeze.default(unsqueeze_132, -1);  unsqueeze_132 = None
        add_167 = torch.ops.aten.add.Tensor(mul_219, unsqueeze_133);  mul_219 = unsqueeze_133 = None
        le_17 = torch.ops.aten.le.Scalar(add_167, -3)
        lt_18 = torch.ops.aten.lt.Scalar(add_167, 3)
        div_48 = torch.ops.aten.div.Tensor(add_167, 3);  add_167 = None
        add_305 = torch.ops.aten.add.Tensor(div_48, 0.5);  div_48 = None
        mul_569 = torch.ops.aten.mul.Tensor(getitem_140, add_305);  add_305 = None
        where_34 = torch.ops.aten.where.self(lt_18, mul_569, getitem_140);  lt_18 = mul_569 = getitem_140 = None
        where_35 = torch.ops.aten.where.self(le_17, full_default, where_34);  le_17 = where_34 = None
        squeeze_84 = torch.ops.aten.squeeze.dims(getitem_57, [0, 2, 3]);  getitem_57 = None
        unsqueeze_446 = torch.ops.aten.unsqueeze.default(squeeze_84, 0);  squeeze_84 = None
        unsqueeze_447 = torch.ops.aten.unsqueeze.default(unsqueeze_446, 2);  unsqueeze_446 = None
        unsqueeze_448 = torch.ops.aten.unsqueeze.default(unsqueeze_447, 3);  unsqueeze_447 = None
        sum_88 = torch.ops.aten.sum.dim_IntList(where_35, [0, 2, 3])
        sub_114 = torch.ops.aten.sub.Tensor(convolution_28, unsqueeze_448);  convolution_28 = unsqueeze_448 = None
        mul_570 = torch.ops.aten.mul.Tensor(where_35, sub_114)
        sum_89 = torch.ops.aten.sum.dim_IntList(mul_570, [0, 2, 3]);  mul_570 = None
        mul_571 = torch.ops.aten.mul.Tensor(sum_88, 0.002551020408163265)
        unsqueeze_449 = torch.ops.aten.unsqueeze.default(mul_571, 0);  mul_571 = None
        unsqueeze_450 = torch.ops.aten.unsqueeze.default(unsqueeze_449, 2);  unsqueeze_449 = None
        unsqueeze_451 = torch.ops.aten.unsqueeze.default(unsqueeze_450, 3);  unsqueeze_450 = None
        mul_572 = torch.ops.aten.mul.Tensor(sum_89, 0.002551020408163265)
        squeeze_85 = torch.ops.aten.squeeze.dims(rsqrt_28, [0, 2, 3]);  rsqrt_28 = None
        mul_573 = torch.ops.aten.mul.Tensor(squeeze_85, squeeze_85)
        mul_574 = torch.ops.aten.mul.Tensor(mul_572, mul_573);  mul_572 = mul_573 = None
        unsqueeze_452 = torch.ops.aten.unsqueeze.default(mul_574, 0);  mul_574 = None
        unsqueeze_453 = torch.ops.aten.unsqueeze.default(unsqueeze_452, 2);  unsqueeze_452 = None
        unsqueeze_454 = torch.ops.aten.unsqueeze.default(unsqueeze_453, 3);  unsqueeze_453 = None
        mul_575 = torch.ops.aten.mul.Tensor(squeeze_85, primals_186);  primals_186 = None
        unsqueeze_455 = torch.ops.aten.unsqueeze.default(mul_575, 0);  mul_575 = None
        unsqueeze_456 = torch.ops.aten.unsqueeze.default(unsqueeze_455, 2);  unsqueeze_455 = None
        unsqueeze_457 = torch.ops.aten.unsqueeze.default(unsqueeze_456, 3);  unsqueeze_456 = None
        mul_576 = torch.ops.aten.mul.Tensor(sub_114, unsqueeze_454);  sub_114 = unsqueeze_454 = None
        sub_116 = torch.ops.aten.sub.Tensor(where_35, mul_576);  where_35 = mul_576 = None
        sub_117 = torch.ops.aten.sub.Tensor(sub_116, unsqueeze_451);  sub_116 = unsqueeze_451 = None
        mul_577 = torch.ops.aten.mul.Tensor(sub_117, unsqueeze_457);  sub_117 = unsqueeze_457 = None
        mul_578 = torch.ops.aten.mul.Tensor(sum_89, squeeze_85);  sum_89 = squeeze_85 = None
        convolution_backward_17 = torch.ops.aten.convolution_backward.default(mul_577, div_10, primals_182, [0], [1, 1], [1, 1], [1, 1], False, [0, 0], 184, [True, True, False]);  mul_577 = div_10 = primals_182 = None
        getitem_143 = convolution_backward_17[0]
        getitem_144 = convolution_backward_17[1];  convolution_backward_17 = None
        sub_27 = torch.ops.aten.sub.Tensor(convolution_27, getitem_55)
        mul_205 = torch.ops.aten.mul.Tensor(sub_27, rsqrt_27);  sub_27 = None
        unsqueeze_126 = torch.ops.aten.unsqueeze.default(primals_180, -1)
        unsqueeze_127 = torch.ops.aten.unsqueeze.default(unsqueeze_126, -1);  unsqueeze_126 = None
        mul_211 = torch.ops.aten.mul.Tensor(mul_205, unsqueeze_127);  mul_205 = unsqueeze_127 = None
        unsqueeze_128 = torch.ops.aten.unsqueeze.default(primals_181, -1);  primals_181 = None
        unsqueeze_129 = torch.ops.aten.unsqueeze.default(unsqueeze_128, -1);  unsqueeze_128 = None
        add_161 = torch.ops.aten.add.Tensor(mul_211, unsqueeze_129);  mul_211 = unsqueeze_129 = None
        le_18 = torch.ops.aten.le.Scalar(add_161, -3)
        lt_19 = torch.ops.aten.lt.Scalar(add_161, 3)
        div_49 = torch.ops.aten.div.Tensor(add_161, 3);  add_161 = None
        add_306 = torch.ops.aten.add.Tensor(div_49, 0.5);  div_49 = None
        mul_579 = torch.ops.aten.mul.Tensor(getitem_143, add_306);  add_306 = None
        where_36 = torch.ops.aten.where.self(lt_19, mul_579, getitem_143);  lt_19 = mul_579 = getitem_143 = None
        where_37 = torch.ops.aten.where.self(le_18, full_default, where_36);  le_18 = where_36 = None
        squeeze_81 = torch.ops.aten.squeeze.dims(getitem_55, [0, 2, 3]);  getitem_55 = None
        unsqueeze_458 = torch.ops.aten.unsqueeze.default(squeeze_81, 0);  squeeze_81 = None
        unsqueeze_459 = torch.ops.aten.unsqueeze.default(unsqueeze_458, 2);  unsqueeze_458 = None
        unsqueeze_460 = torch.ops.aten.unsqueeze.default(unsqueeze_459, 3);  unsqueeze_459 = None
        sum_90 = torch.ops.aten.sum.dim_IntList(where_37, [0, 2, 3])
        sub_118 = torch.ops.aten.sub.Tensor(convolution_27, unsqueeze_460);  convolution_27 = unsqueeze_460 = None
        mul_580 = torch.ops.aten.mul.Tensor(where_37, sub_118)
        sum_91 = torch.ops.aten.sum.dim_IntList(mul_580, [0, 2, 3]);  mul_580 = None
        mul_581 = torch.ops.aten.mul.Tensor(sum_90, 0.002551020408163265)
        unsqueeze_461 = torch.ops.aten.unsqueeze.default(mul_581, 0);  mul_581 = None
        unsqueeze_462 = torch.ops.aten.unsqueeze.default(unsqueeze_461, 2);  unsqueeze_461 = None
        unsqueeze_463 = torch.ops.aten.unsqueeze.default(unsqueeze_462, 3);  unsqueeze_462 = None
        mul_582 = torch.ops.aten.mul.Tensor(sum_91, 0.002551020408163265)
        squeeze_82 = torch.ops.aten.squeeze.dims(rsqrt_27, [0, 2, 3]);  rsqrt_27 = None
        mul_583 = torch.ops.aten.mul.Tensor(squeeze_82, squeeze_82)
        mul_584 = torch.ops.aten.mul.Tensor(mul_582, mul_583);  mul_582 = mul_583 = None
        unsqueeze_464 = torch.ops.aten.unsqueeze.default(mul_584, 0);  mul_584 = None
        unsqueeze_465 = torch.ops.aten.unsqueeze.default(unsqueeze_464, 2);  unsqueeze_464 = None
        unsqueeze_466 = torch.ops.aten.unsqueeze.default(unsqueeze_465, 3);  unsqueeze_465 = None
        mul_585 = torch.ops.aten.mul.Tensor(squeeze_82, primals_180);  primals_180 = None
        unsqueeze_467 = torch.ops.aten.unsqueeze.default(mul_585, 0);  mul_585 = None
        unsqueeze_468 = torch.ops.aten.unsqueeze.default(unsqueeze_467, 2);  unsqueeze_467 = None
        unsqueeze_469 = torch.ops.aten.unsqueeze.default(unsqueeze_468, 3);  unsqueeze_468 = None
        mul_586 = torch.ops.aten.mul.Tensor(sub_118, unsqueeze_466);  sub_118 = unsqueeze_466 = None
        sub_120 = torch.ops.aten.sub.Tensor(where_37, mul_586);  where_37 = mul_586 = None
        sub_121 = torch.ops.aten.sub.Tensor(sub_120, unsqueeze_463);  sub_120 = unsqueeze_463 = None
        mul_587 = torch.ops.aten.mul.Tensor(sub_121, unsqueeze_469);  sub_121 = unsqueeze_469 = None
        mul_588 = torch.ops.aten.mul.Tensor(sum_91, squeeze_82);  sum_91 = squeeze_82 = None
        convolution_backward_18 = torch.ops.aten.convolution_backward.default(mul_587, add_156, primals_176, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_587 = add_156 = primals_176 = None
        getitem_146 = convolution_backward_18[0]
        getitem_147 = convolution_backward_18[1];  convolution_backward_18 = None
        add_307 = torch.ops.aten.add.Tensor(getitem_137, getitem_146);  getitem_137 = getitem_146 = None
        sum_92 = torch.ops.aten.sum.dim_IntList(add_307, [0, 2, 3])
        sub_122 = torch.ops.aten.sub.Tensor(convolution_26, unsqueeze_472);  convolution_26 = unsqueeze_472 = None
        mul_589 = torch.ops.aten.mul.Tensor(add_307, sub_122)
        sum_93 = torch.ops.aten.sum.dim_IntList(mul_589, [0, 2, 3]);  mul_589 = None
        mul_590 = torch.ops.aten.mul.Tensor(sum_92, 0.002551020408163265)
        unsqueeze_473 = torch.ops.aten.unsqueeze.default(mul_590, 0);  mul_590 = None
        unsqueeze_474 = torch.ops.aten.unsqueeze.default(unsqueeze_473, 2);  unsqueeze_473 = None
        unsqueeze_475 = torch.ops.aten.unsqueeze.default(unsqueeze_474, 3);  unsqueeze_474 = None
        mul_591 = torch.ops.aten.mul.Tensor(sum_93, 0.002551020408163265)
        mul_592 = torch.ops.aten.mul.Tensor(squeeze_79, squeeze_79)
        mul_593 = torch.ops.aten.mul.Tensor(mul_591, mul_592);  mul_591 = mul_592 = None
        unsqueeze_476 = torch.ops.aten.unsqueeze.default(mul_593, 0);  mul_593 = None
        unsqueeze_477 = torch.ops.aten.unsqueeze.default(unsqueeze_476, 2);  unsqueeze_476 = None
        unsqueeze_478 = torch.ops.aten.unsqueeze.default(unsqueeze_477, 3);  unsqueeze_477 = None
        mul_594 = torch.ops.aten.mul.Tensor(squeeze_79, primals_174);  primals_174 = None
        unsqueeze_479 = torch.ops.aten.unsqueeze.default(mul_594, 0);  mul_594 = None
        unsqueeze_480 = torch.ops.aten.unsqueeze.default(unsqueeze_479, 2);  unsqueeze_479 = None
        unsqueeze_481 = torch.ops.aten.unsqueeze.default(unsqueeze_480, 3);  unsqueeze_480 = None
        mul_595 = torch.ops.aten.mul.Tensor(sub_122, unsqueeze_478);  sub_122 = unsqueeze_478 = None
        sub_124 = torch.ops.aten.sub.Tensor(add_307, mul_595);  mul_595 = None
        sub_125 = torch.ops.aten.sub.Tensor(sub_124, unsqueeze_475);  sub_124 = unsqueeze_475 = None
        mul_596 = torch.ops.aten.mul.Tensor(sub_125, unsqueeze_481);  sub_125 = unsqueeze_481 = None
        mul_597 = torch.ops.aten.mul.Tensor(sum_93, squeeze_79);  sum_93 = squeeze_79 = None
        convolution_backward_19 = torch.ops.aten.convolution_backward.default(mul_596, div_9, primals_170, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_596 = div_9 = primals_170 = None
        getitem_149 = convolution_backward_19[0]
        getitem_150 = convolution_backward_19[1];  convolution_backward_19 = None
        sub_25 = torch.ops.aten.sub.Tensor(convolution_25, getitem_51)
        mul_190 = torch.ops.aten.mul.Tensor(sub_25, rsqrt_25);  sub_25 = None
        unsqueeze_118 = torch.ops.aten.unsqueeze.default(primals_168, -1)
        unsqueeze_119 = torch.ops.aten.unsqueeze.default(unsqueeze_118, -1);  unsqueeze_118 = None
        mul_196 = torch.ops.aten.mul.Tensor(mul_190, unsqueeze_119);  mul_190 = unsqueeze_119 = None
        unsqueeze_120 = torch.ops.aten.unsqueeze.default(primals_169, -1);  primals_169 = None
        unsqueeze_121 = torch.ops.aten.unsqueeze.default(unsqueeze_120, -1);  unsqueeze_120 = None
        add_149 = torch.ops.aten.add.Tensor(mul_196, unsqueeze_121);  mul_196 = unsqueeze_121 = None
        le_19 = torch.ops.aten.le.Scalar(add_149, -3)
        lt_20 = torch.ops.aten.lt.Scalar(add_149, 3)
        div_50 = torch.ops.aten.div.Tensor(add_149, 3);  add_149 = None
        add_308 = torch.ops.aten.add.Tensor(div_50, 0.5);  div_50 = None
        mul_598 = torch.ops.aten.mul.Tensor(getitem_149, add_308);  add_308 = None
        where_38 = torch.ops.aten.where.self(lt_20, mul_598, getitem_149);  lt_20 = mul_598 = getitem_149 = None
        where_39 = torch.ops.aten.where.self(le_19, full_default, where_38);  le_19 = where_38 = None
        squeeze_75 = torch.ops.aten.squeeze.dims(getitem_51, [0, 2, 3]);  getitem_51 = None
        unsqueeze_482 = torch.ops.aten.unsqueeze.default(squeeze_75, 0);  squeeze_75 = None
        unsqueeze_483 = torch.ops.aten.unsqueeze.default(unsqueeze_482, 2);  unsqueeze_482 = None
        unsqueeze_484 = torch.ops.aten.unsqueeze.default(unsqueeze_483, 3);  unsqueeze_483 = None
        sum_94 = torch.ops.aten.sum.dim_IntList(where_39, [0, 2, 3])
        sub_126 = torch.ops.aten.sub.Tensor(convolution_25, unsqueeze_484);  convolution_25 = unsqueeze_484 = None
        mul_599 = torch.ops.aten.mul.Tensor(where_39, sub_126)
        sum_95 = torch.ops.aten.sum.dim_IntList(mul_599, [0, 2, 3]);  mul_599 = None
        mul_600 = torch.ops.aten.mul.Tensor(sum_94, 0.002551020408163265)
        unsqueeze_485 = torch.ops.aten.unsqueeze.default(mul_600, 0);  mul_600 = None
        unsqueeze_486 = torch.ops.aten.unsqueeze.default(unsqueeze_485, 2);  unsqueeze_485 = None
        unsqueeze_487 = torch.ops.aten.unsqueeze.default(unsqueeze_486, 3);  unsqueeze_486 = None
        mul_601 = torch.ops.aten.mul.Tensor(sum_95, 0.002551020408163265)
        squeeze_76 = torch.ops.aten.squeeze.dims(rsqrt_25, [0, 2, 3]);  rsqrt_25 = None
        mul_602 = torch.ops.aten.mul.Tensor(squeeze_76, squeeze_76)
        mul_603 = torch.ops.aten.mul.Tensor(mul_601, mul_602);  mul_601 = mul_602 = None
        unsqueeze_488 = torch.ops.aten.unsqueeze.default(mul_603, 0);  mul_603 = None
        unsqueeze_489 = torch.ops.aten.unsqueeze.default(unsqueeze_488, 2);  unsqueeze_488 = None
        unsqueeze_490 = torch.ops.aten.unsqueeze.default(unsqueeze_489, 3);  unsqueeze_489 = None
        mul_604 = torch.ops.aten.mul.Tensor(squeeze_76, primals_168);  primals_168 = None
        unsqueeze_491 = torch.ops.aten.unsqueeze.default(mul_604, 0);  mul_604 = None
        unsqueeze_492 = torch.ops.aten.unsqueeze.default(unsqueeze_491, 2);  unsqueeze_491 = None
        unsqueeze_493 = torch.ops.aten.unsqueeze.default(unsqueeze_492, 3);  unsqueeze_492 = None
        mul_605 = torch.ops.aten.mul.Tensor(sub_126, unsqueeze_490);  sub_126 = unsqueeze_490 = None
        sub_128 = torch.ops.aten.sub.Tensor(where_39, mul_605);  where_39 = mul_605 = None
        sub_129 = torch.ops.aten.sub.Tensor(sub_128, unsqueeze_487);  sub_128 = unsqueeze_487 = None
        mul_606 = torch.ops.aten.mul.Tensor(sub_129, unsqueeze_493);  sub_129 = unsqueeze_493 = None
        mul_607 = torch.ops.aten.mul.Tensor(sum_95, squeeze_76);  sum_95 = squeeze_76 = None
        convolution_backward_20 = torch.ops.aten.convolution_backward.default(mul_606, div_8, primals_164, [0], [1, 1], [1, 1], [1, 1], False, [0, 0], 184, [True, True, False]);  mul_606 = div_8 = primals_164 = None
        getitem_152 = convolution_backward_20[0]
        getitem_153 = convolution_backward_20[1];  convolution_backward_20 = None
        sub_24 = torch.ops.aten.sub.Tensor(convolution_24, getitem_49)
        mul_182 = torch.ops.aten.mul.Tensor(sub_24, rsqrt_24);  sub_24 = None
        unsqueeze_114 = torch.ops.aten.unsqueeze.default(primals_162, -1)
        unsqueeze_115 = torch.ops.aten.unsqueeze.default(unsqueeze_114, -1);  unsqueeze_114 = None
        mul_188 = torch.ops.aten.mul.Tensor(mul_182, unsqueeze_115);  mul_182 = unsqueeze_115 = None
        unsqueeze_116 = torch.ops.aten.unsqueeze.default(primals_163, -1);  primals_163 = None
        unsqueeze_117 = torch.ops.aten.unsqueeze.default(unsqueeze_116, -1);  unsqueeze_116 = None
        add_143 = torch.ops.aten.add.Tensor(mul_188, unsqueeze_117);  mul_188 = unsqueeze_117 = None
        le_20 = torch.ops.aten.le.Scalar(add_143, -3)
        lt_21 = torch.ops.aten.lt.Scalar(add_143, 3)
        div_51 = torch.ops.aten.div.Tensor(add_143, 3);  add_143 = None
        add_309 = torch.ops.aten.add.Tensor(div_51, 0.5);  div_51 = None
        mul_608 = torch.ops.aten.mul.Tensor(getitem_152, add_309);  add_309 = None
        where_40 = torch.ops.aten.where.self(lt_21, mul_608, getitem_152);  lt_21 = mul_608 = getitem_152 = None
        where_41 = torch.ops.aten.where.self(le_20, full_default, where_40);  le_20 = where_40 = None
        squeeze_72 = torch.ops.aten.squeeze.dims(getitem_49, [0, 2, 3]);  getitem_49 = None
        unsqueeze_494 = torch.ops.aten.unsqueeze.default(squeeze_72, 0);  squeeze_72 = None
        unsqueeze_495 = torch.ops.aten.unsqueeze.default(unsqueeze_494, 2);  unsqueeze_494 = None
        unsqueeze_496 = torch.ops.aten.unsqueeze.default(unsqueeze_495, 3);  unsqueeze_495 = None
        sum_96 = torch.ops.aten.sum.dim_IntList(where_41, [0, 2, 3])
        sub_130 = torch.ops.aten.sub.Tensor(convolution_24, unsqueeze_496);  convolution_24 = unsqueeze_496 = None
        mul_609 = torch.ops.aten.mul.Tensor(where_41, sub_130)
        sum_97 = torch.ops.aten.sum.dim_IntList(mul_609, [0, 2, 3]);  mul_609 = None
        mul_610 = torch.ops.aten.mul.Tensor(sum_96, 0.002551020408163265)
        unsqueeze_497 = torch.ops.aten.unsqueeze.default(mul_610, 0);  mul_610 = None
        unsqueeze_498 = torch.ops.aten.unsqueeze.default(unsqueeze_497, 2);  unsqueeze_497 = None
        unsqueeze_499 = torch.ops.aten.unsqueeze.default(unsqueeze_498, 3);  unsqueeze_498 = None
        mul_611 = torch.ops.aten.mul.Tensor(sum_97, 0.002551020408163265)
        squeeze_73 = torch.ops.aten.squeeze.dims(rsqrt_24, [0, 2, 3]);  rsqrt_24 = None
        mul_612 = torch.ops.aten.mul.Tensor(squeeze_73, squeeze_73)
        mul_613 = torch.ops.aten.mul.Tensor(mul_611, mul_612);  mul_611 = mul_612 = None
        unsqueeze_500 = torch.ops.aten.unsqueeze.default(mul_613, 0);  mul_613 = None
        unsqueeze_501 = torch.ops.aten.unsqueeze.default(unsqueeze_500, 2);  unsqueeze_500 = None
        unsqueeze_502 = torch.ops.aten.unsqueeze.default(unsqueeze_501, 3);  unsqueeze_501 = None
        mul_614 = torch.ops.aten.mul.Tensor(squeeze_73, primals_162);  primals_162 = None
        unsqueeze_503 = torch.ops.aten.unsqueeze.default(mul_614, 0);  mul_614 = None
        unsqueeze_504 = torch.ops.aten.unsqueeze.default(unsqueeze_503, 2);  unsqueeze_503 = None
        unsqueeze_505 = torch.ops.aten.unsqueeze.default(unsqueeze_504, 3);  unsqueeze_504 = None
        mul_615 = torch.ops.aten.mul.Tensor(sub_130, unsqueeze_502);  sub_130 = unsqueeze_502 = None
        sub_132 = torch.ops.aten.sub.Tensor(where_41, mul_615);  where_41 = mul_615 = None
        sub_133 = torch.ops.aten.sub.Tensor(sub_132, unsqueeze_499);  sub_132 = unsqueeze_499 = None
        mul_616 = torch.ops.aten.mul.Tensor(sub_133, unsqueeze_505);  sub_133 = unsqueeze_505 = None
        mul_617 = torch.ops.aten.mul.Tensor(sum_97, squeeze_73);  sum_97 = squeeze_73 = None
        convolution_backward_21 = torch.ops.aten.convolution_backward.default(mul_616, add_138, primals_158, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_616 = add_138 = primals_158 = None
        getitem_155 = convolution_backward_21[0]
        getitem_156 = convolution_backward_21[1];  convolution_backward_21 = None
        add_310 = torch.ops.aten.add.Tensor(add_307, getitem_155);  add_307 = getitem_155 = None
        sum_98 = torch.ops.aten.sum.dim_IntList(add_310, [0, 2, 3])
        sub_134 = torch.ops.aten.sub.Tensor(convolution_23, unsqueeze_508);  convolution_23 = unsqueeze_508 = None
        mul_618 = torch.ops.aten.mul.Tensor(add_310, sub_134)
        sum_99 = torch.ops.aten.sum.dim_IntList(mul_618, [0, 2, 3]);  mul_618 = None
        mul_619 = torch.ops.aten.mul.Tensor(sum_98, 0.002551020408163265)
        unsqueeze_509 = torch.ops.aten.unsqueeze.default(mul_619, 0);  mul_619 = None
        unsqueeze_510 = torch.ops.aten.unsqueeze.default(unsqueeze_509, 2);  unsqueeze_509 = None
        unsqueeze_511 = torch.ops.aten.unsqueeze.default(unsqueeze_510, 3);  unsqueeze_510 = None
        mul_620 = torch.ops.aten.mul.Tensor(sum_99, 0.002551020408163265)
        mul_621 = torch.ops.aten.mul.Tensor(squeeze_70, squeeze_70)
        mul_622 = torch.ops.aten.mul.Tensor(mul_620, mul_621);  mul_620 = mul_621 = None
        unsqueeze_512 = torch.ops.aten.unsqueeze.default(mul_622, 0);  mul_622 = None
        unsqueeze_513 = torch.ops.aten.unsqueeze.default(unsqueeze_512, 2);  unsqueeze_512 = None
        unsqueeze_514 = torch.ops.aten.unsqueeze.default(unsqueeze_513, 3);  unsqueeze_513 = None
        mul_623 = torch.ops.aten.mul.Tensor(squeeze_70, primals_156);  primals_156 = None
        unsqueeze_515 = torch.ops.aten.unsqueeze.default(mul_623, 0);  mul_623 = None
        unsqueeze_516 = torch.ops.aten.unsqueeze.default(unsqueeze_515, 2);  unsqueeze_515 = None
        unsqueeze_517 = torch.ops.aten.unsqueeze.default(unsqueeze_516, 3);  unsqueeze_516 = None
        mul_624 = torch.ops.aten.mul.Tensor(sub_134, unsqueeze_514);  sub_134 = unsqueeze_514 = None
        sub_136 = torch.ops.aten.sub.Tensor(add_310, mul_624);  mul_624 = None
        sub_137 = torch.ops.aten.sub.Tensor(sub_136, unsqueeze_511);  sub_136 = unsqueeze_511 = None
        mul_625 = torch.ops.aten.mul.Tensor(sub_137, unsqueeze_517);  sub_137 = unsqueeze_517 = None
        mul_626 = torch.ops.aten.mul.Tensor(sum_99, squeeze_70);  sum_99 = squeeze_70 = None
        convolution_backward_22 = torch.ops.aten.convolution_backward.default(mul_625, div_7, primals_152, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_625 = div_7 = primals_152 = None
        getitem_158 = convolution_backward_22[0]
        getitem_159 = convolution_backward_22[1];  convolution_backward_22 = None
        sub_22 = torch.ops.aten.sub.Tensor(convolution_22, getitem_45)
        mul_167 = torch.ops.aten.mul.Tensor(sub_22, rsqrt_22);  sub_22 = None
        unsqueeze_106 = torch.ops.aten.unsqueeze.default(primals_150, -1)
        unsqueeze_107 = torch.ops.aten.unsqueeze.default(unsqueeze_106, -1);  unsqueeze_106 = None
        mul_173 = torch.ops.aten.mul.Tensor(mul_167, unsqueeze_107);  mul_167 = unsqueeze_107 = None
        unsqueeze_108 = torch.ops.aten.unsqueeze.default(primals_151, -1);  primals_151 = None
        unsqueeze_109 = torch.ops.aten.unsqueeze.default(unsqueeze_108, -1);  unsqueeze_108 = None
        add_131 = torch.ops.aten.add.Tensor(mul_173, unsqueeze_109);  mul_173 = unsqueeze_109 = None
        le_21 = torch.ops.aten.le.Scalar(add_131, -3)
        lt_22 = torch.ops.aten.lt.Scalar(add_131, 3)
        div_52 = torch.ops.aten.div.Tensor(add_131, 3);  add_131 = None
        add_311 = torch.ops.aten.add.Tensor(div_52, 0.5);  div_52 = None
        mul_627 = torch.ops.aten.mul.Tensor(getitem_158, add_311);  add_311 = None
        where_42 = torch.ops.aten.where.self(lt_22, mul_627, getitem_158);  lt_22 = mul_627 = getitem_158 = None
        where_43 = torch.ops.aten.where.self(le_21, full_default, where_42);  le_21 = where_42 = None
        squeeze_66 = torch.ops.aten.squeeze.dims(getitem_45, [0, 2, 3]);  getitem_45 = None
        unsqueeze_518 = torch.ops.aten.unsqueeze.default(squeeze_66, 0);  squeeze_66 = None
        unsqueeze_519 = torch.ops.aten.unsqueeze.default(unsqueeze_518, 2);  unsqueeze_518 = None
        unsqueeze_520 = torch.ops.aten.unsqueeze.default(unsqueeze_519, 3);  unsqueeze_519 = None
        sum_100 = torch.ops.aten.sum.dim_IntList(where_43, [0, 2, 3])
        sub_138 = torch.ops.aten.sub.Tensor(convolution_22, unsqueeze_520);  convolution_22 = unsqueeze_520 = None
        mul_628 = torch.ops.aten.mul.Tensor(where_43, sub_138)
        sum_101 = torch.ops.aten.sum.dim_IntList(mul_628, [0, 2, 3]);  mul_628 = None
        mul_629 = torch.ops.aten.mul.Tensor(sum_100, 0.002551020408163265)
        unsqueeze_521 = torch.ops.aten.unsqueeze.default(mul_629, 0);  mul_629 = None
        unsqueeze_522 = torch.ops.aten.unsqueeze.default(unsqueeze_521, 2);  unsqueeze_521 = None
        unsqueeze_523 = torch.ops.aten.unsqueeze.default(unsqueeze_522, 3);  unsqueeze_522 = None
        mul_630 = torch.ops.aten.mul.Tensor(sum_101, 0.002551020408163265)
        squeeze_67 = torch.ops.aten.squeeze.dims(rsqrt_22, [0, 2, 3]);  rsqrt_22 = None
        mul_631 = torch.ops.aten.mul.Tensor(squeeze_67, squeeze_67)
        mul_632 = torch.ops.aten.mul.Tensor(mul_630, mul_631);  mul_630 = mul_631 = None
        unsqueeze_524 = torch.ops.aten.unsqueeze.default(mul_632, 0);  mul_632 = None
        unsqueeze_525 = torch.ops.aten.unsqueeze.default(unsqueeze_524, 2);  unsqueeze_524 = None
        unsqueeze_526 = torch.ops.aten.unsqueeze.default(unsqueeze_525, 3);  unsqueeze_525 = None
        mul_633 = torch.ops.aten.mul.Tensor(squeeze_67, primals_150);  primals_150 = None
        unsqueeze_527 = torch.ops.aten.unsqueeze.default(mul_633, 0);  mul_633 = None
        unsqueeze_528 = torch.ops.aten.unsqueeze.default(unsqueeze_527, 2);  unsqueeze_527 = None
        unsqueeze_529 = torch.ops.aten.unsqueeze.default(unsqueeze_528, 3);  unsqueeze_528 = None
        mul_634 = torch.ops.aten.mul.Tensor(sub_138, unsqueeze_526);  sub_138 = unsqueeze_526 = None
        sub_140 = torch.ops.aten.sub.Tensor(where_43, mul_634);  where_43 = mul_634 = None
        sub_141 = torch.ops.aten.sub.Tensor(sub_140, unsqueeze_523);  sub_140 = unsqueeze_523 = None
        mul_635 = torch.ops.aten.mul.Tensor(sub_141, unsqueeze_529);  sub_141 = unsqueeze_529 = None
        mul_636 = torch.ops.aten.mul.Tensor(sum_101, squeeze_67);  sum_101 = squeeze_67 = None
        convolution_backward_23 = torch.ops.aten.convolution_backward.default(mul_635, div_6, primals_146, [0], [1, 1], [1, 1], [1, 1], False, [0, 0], 200, [True, True, False]);  mul_635 = div_6 = primals_146 = None
        getitem_161 = convolution_backward_23[0]
        getitem_162 = convolution_backward_23[1];  convolution_backward_23 = None
        sub_21 = torch.ops.aten.sub.Tensor(convolution_21, getitem_43)
        mul_159 = torch.ops.aten.mul.Tensor(sub_21, rsqrt_21);  sub_21 = None
        unsqueeze_102 = torch.ops.aten.unsqueeze.default(primals_144, -1)
        unsqueeze_103 = torch.ops.aten.unsqueeze.default(unsqueeze_102, -1);  unsqueeze_102 = None
        mul_165 = torch.ops.aten.mul.Tensor(mul_159, unsqueeze_103);  mul_159 = unsqueeze_103 = None
        unsqueeze_104 = torch.ops.aten.unsqueeze.default(primals_145, -1);  primals_145 = None
        unsqueeze_105 = torch.ops.aten.unsqueeze.default(unsqueeze_104, -1);  unsqueeze_104 = None
        add_125 = torch.ops.aten.add.Tensor(mul_165, unsqueeze_105);  mul_165 = unsqueeze_105 = None
        le_22 = torch.ops.aten.le.Scalar(add_125, -3)
        lt_23 = torch.ops.aten.lt.Scalar(add_125, 3)
        div_53 = torch.ops.aten.div.Tensor(add_125, 3);  add_125 = None
        add_312 = torch.ops.aten.add.Tensor(div_53, 0.5);  div_53 = None
        mul_637 = torch.ops.aten.mul.Tensor(getitem_161, add_312);  add_312 = None
        where_44 = torch.ops.aten.where.self(lt_23, mul_637, getitem_161);  lt_23 = mul_637 = getitem_161 = None
        where_45 = torch.ops.aten.where.self(le_22, full_default, where_44);  le_22 = where_44 = None
        squeeze_63 = torch.ops.aten.squeeze.dims(getitem_43, [0, 2, 3]);  getitem_43 = None
        unsqueeze_530 = torch.ops.aten.unsqueeze.default(squeeze_63, 0);  squeeze_63 = None
        unsqueeze_531 = torch.ops.aten.unsqueeze.default(unsqueeze_530, 2);  unsqueeze_530 = None
        unsqueeze_532 = torch.ops.aten.unsqueeze.default(unsqueeze_531, 3);  unsqueeze_531 = None
        sum_102 = torch.ops.aten.sum.dim_IntList(where_45, [0, 2, 3])
        sub_142 = torch.ops.aten.sub.Tensor(convolution_21, unsqueeze_532);  convolution_21 = unsqueeze_532 = None
        mul_638 = torch.ops.aten.mul.Tensor(where_45, sub_142)
        sum_103 = torch.ops.aten.sum.dim_IntList(mul_638, [0, 2, 3]);  mul_638 = None
        mul_639 = torch.ops.aten.mul.Tensor(sum_102, 0.002551020408163265)
        unsqueeze_533 = torch.ops.aten.unsqueeze.default(mul_639, 0);  mul_639 = None
        unsqueeze_534 = torch.ops.aten.unsqueeze.default(unsqueeze_533, 2);  unsqueeze_533 = None
        unsqueeze_535 = torch.ops.aten.unsqueeze.default(unsqueeze_534, 3);  unsqueeze_534 = None
        mul_640 = torch.ops.aten.mul.Tensor(sum_103, 0.002551020408163265)
        squeeze_64 = torch.ops.aten.squeeze.dims(rsqrt_21, [0, 2, 3]);  rsqrt_21 = None
        mul_641 = torch.ops.aten.mul.Tensor(squeeze_64, squeeze_64)
        mul_642 = torch.ops.aten.mul.Tensor(mul_640, mul_641);  mul_640 = mul_641 = None
        unsqueeze_536 = torch.ops.aten.unsqueeze.default(mul_642, 0);  mul_642 = None
        unsqueeze_537 = torch.ops.aten.unsqueeze.default(unsqueeze_536, 2);  unsqueeze_536 = None
        unsqueeze_538 = torch.ops.aten.unsqueeze.default(unsqueeze_537, 3);  unsqueeze_537 = None
        mul_643 = torch.ops.aten.mul.Tensor(squeeze_64, primals_144);  primals_144 = None
        unsqueeze_539 = torch.ops.aten.unsqueeze.default(mul_643, 0);  mul_643 = None
        unsqueeze_540 = torch.ops.aten.unsqueeze.default(unsqueeze_539, 2);  unsqueeze_539 = None
        unsqueeze_541 = torch.ops.aten.unsqueeze.default(unsqueeze_540, 3);  unsqueeze_540 = None
        mul_644 = torch.ops.aten.mul.Tensor(sub_142, unsqueeze_538);  sub_142 = unsqueeze_538 = None
        sub_144 = torch.ops.aten.sub.Tensor(where_45, mul_644);  where_45 = mul_644 = None
        sub_145 = torch.ops.aten.sub.Tensor(sub_144, unsqueeze_535);  sub_144 = unsqueeze_535 = None
        mul_645 = torch.ops.aten.mul.Tensor(sub_145, unsqueeze_541);  sub_145 = unsqueeze_541 = None
        mul_646 = torch.ops.aten.mul.Tensor(sum_103, squeeze_64);  sum_103 = squeeze_64 = None
        convolution_backward_24 = torch.ops.aten.convolution_backward.default(mul_645, add_120, primals_140, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_645 = add_120 = primals_140 = None
        getitem_164 = convolution_backward_24[0]
        getitem_165 = convolution_backward_24[1];  convolution_backward_24 = None
        add_313 = torch.ops.aten.add.Tensor(add_310, getitem_164);  add_310 = getitem_164 = None
        sum_104 = torch.ops.aten.sum.dim_IntList(add_313, [0, 2, 3])
        sub_146 = torch.ops.aten.sub.Tensor(convolution_20, unsqueeze_544);  convolution_20 = unsqueeze_544 = None
        mul_647 = torch.ops.aten.mul.Tensor(add_313, sub_146)
        sum_105 = torch.ops.aten.sum.dim_IntList(mul_647, [0, 2, 3]);  mul_647 = None
        mul_648 = torch.ops.aten.mul.Tensor(sum_104, 0.002551020408163265)
        unsqueeze_545 = torch.ops.aten.unsqueeze.default(mul_648, 0);  mul_648 = None
        unsqueeze_546 = torch.ops.aten.unsqueeze.default(unsqueeze_545, 2);  unsqueeze_545 = None
        unsqueeze_547 = torch.ops.aten.unsqueeze.default(unsqueeze_546, 3);  unsqueeze_546 = None
        mul_649 = torch.ops.aten.mul.Tensor(sum_105, 0.002551020408163265)
        mul_650 = torch.ops.aten.mul.Tensor(squeeze_61, squeeze_61)
        mul_651 = torch.ops.aten.mul.Tensor(mul_649, mul_650);  mul_649 = mul_650 = None
        unsqueeze_548 = torch.ops.aten.unsqueeze.default(mul_651, 0);  mul_651 = None
        unsqueeze_549 = torch.ops.aten.unsqueeze.default(unsqueeze_548, 2);  unsqueeze_548 = None
        unsqueeze_550 = torch.ops.aten.unsqueeze.default(unsqueeze_549, 3);  unsqueeze_549 = None
        mul_652 = torch.ops.aten.mul.Tensor(squeeze_61, primals_138);  primals_138 = None
        unsqueeze_551 = torch.ops.aten.unsqueeze.default(mul_652, 0);  mul_652 = None
        unsqueeze_552 = torch.ops.aten.unsqueeze.default(unsqueeze_551, 2);  unsqueeze_551 = None
        unsqueeze_553 = torch.ops.aten.unsqueeze.default(unsqueeze_552, 3);  unsqueeze_552 = None
        mul_653 = torch.ops.aten.mul.Tensor(sub_146, unsqueeze_550);  sub_146 = unsqueeze_550 = None
        sub_148 = torch.ops.aten.sub.Tensor(add_313, mul_653);  add_313 = mul_653 = None
        sub_149 = torch.ops.aten.sub.Tensor(sub_148, unsqueeze_547);  sub_148 = unsqueeze_547 = None
        mul_654 = torch.ops.aten.mul.Tensor(sub_149, unsqueeze_553);  sub_149 = unsqueeze_553 = None
        mul_655 = torch.ops.aten.mul.Tensor(sum_105, squeeze_61);  sum_105 = squeeze_61 = None
        convolution_backward_25 = torch.ops.aten.convolution_backward.default(mul_654, div_5, primals_134, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_654 = div_5 = primals_134 = None
        getitem_167 = convolution_backward_25[0]
        getitem_168 = convolution_backward_25[1];  convolution_backward_25 = None
        sub_19 = torch.ops.aten.sub.Tensor(convolution_19, getitem_39)
        mul_144 = torch.ops.aten.mul.Tensor(sub_19, rsqrt_19);  sub_19 = None
        unsqueeze_94 = torch.ops.aten.unsqueeze.default(primals_132, -1)
        unsqueeze_95 = torch.ops.aten.unsqueeze.default(unsqueeze_94, -1);  unsqueeze_94 = None
        mul_150 = torch.ops.aten.mul.Tensor(mul_144, unsqueeze_95);  mul_144 = unsqueeze_95 = None
        unsqueeze_96 = torch.ops.aten.unsqueeze.default(primals_133, -1);  primals_133 = None
        unsqueeze_97 = torch.ops.aten.unsqueeze.default(unsqueeze_96, -1);  unsqueeze_96 = None
        add_114 = torch.ops.aten.add.Tensor(mul_150, unsqueeze_97);  mul_150 = unsqueeze_97 = None
        le_23 = torch.ops.aten.le.Scalar(add_114, -3)
        lt_24 = torch.ops.aten.lt.Scalar(add_114, 3)
        div_54 = torch.ops.aten.div.Tensor(add_114, 3);  add_114 = None
        add_314 = torch.ops.aten.add.Tensor(div_54, 0.5);  div_54 = None
        mul_656 = torch.ops.aten.mul.Tensor(getitem_167, add_314);  add_314 = None
        where_46 = torch.ops.aten.where.self(lt_24, mul_656, getitem_167);  lt_24 = mul_656 = getitem_167 = None
        where_47 = torch.ops.aten.where.self(le_23, full_default, where_46);  le_23 = where_46 = None
        squeeze_57 = torch.ops.aten.squeeze.dims(getitem_39, [0, 2, 3]);  getitem_39 = None
        unsqueeze_554 = torch.ops.aten.unsqueeze.default(squeeze_57, 0);  squeeze_57 = None
        unsqueeze_555 = torch.ops.aten.unsqueeze.default(unsqueeze_554, 2);  unsqueeze_554 = None
        unsqueeze_556 = torch.ops.aten.unsqueeze.default(unsqueeze_555, 3);  unsqueeze_555 = None
        sum_106 = torch.ops.aten.sum.dim_IntList(where_47, [0, 2, 3])
        sub_150 = torch.ops.aten.sub.Tensor(convolution_19, unsqueeze_556);  convolution_19 = unsqueeze_556 = None
        mul_657 = torch.ops.aten.mul.Tensor(where_47, sub_150)
        sum_107 = torch.ops.aten.sum.dim_IntList(mul_657, [0, 2, 3]);  mul_657 = None
        mul_658 = torch.ops.aten.mul.Tensor(sum_106, 0.002551020408163265)
        unsqueeze_557 = torch.ops.aten.unsqueeze.default(mul_658, 0);  mul_658 = None
        unsqueeze_558 = torch.ops.aten.unsqueeze.default(unsqueeze_557, 2);  unsqueeze_557 = None
        unsqueeze_559 = torch.ops.aten.unsqueeze.default(unsqueeze_558, 3);  unsqueeze_558 = None
        mul_659 = torch.ops.aten.mul.Tensor(sum_107, 0.002551020408163265)
        squeeze_58 = torch.ops.aten.squeeze.dims(rsqrt_19, [0, 2, 3]);  rsqrt_19 = None
        mul_660 = torch.ops.aten.mul.Tensor(squeeze_58, squeeze_58)
        mul_661 = torch.ops.aten.mul.Tensor(mul_659, mul_660);  mul_659 = mul_660 = None
        unsqueeze_560 = torch.ops.aten.unsqueeze.default(mul_661, 0);  mul_661 = None
        unsqueeze_561 = torch.ops.aten.unsqueeze.default(unsqueeze_560, 2);  unsqueeze_560 = None
        unsqueeze_562 = torch.ops.aten.unsqueeze.default(unsqueeze_561, 3);  unsqueeze_561 = None
        mul_662 = torch.ops.aten.mul.Tensor(squeeze_58, primals_132);  primals_132 = None
        unsqueeze_563 = torch.ops.aten.unsqueeze.default(mul_662, 0);  mul_662 = None
        unsqueeze_564 = torch.ops.aten.unsqueeze.default(unsqueeze_563, 2);  unsqueeze_563 = None
        unsqueeze_565 = torch.ops.aten.unsqueeze.default(unsqueeze_564, 3);  unsqueeze_564 = None
        mul_663 = torch.ops.aten.mul.Tensor(sub_150, unsqueeze_562);  sub_150 = unsqueeze_562 = None
        sub_152 = torch.ops.aten.sub.Tensor(where_47, mul_663);  where_47 = mul_663 = None
        sub_153 = torch.ops.aten.sub.Tensor(sub_152, unsqueeze_559);  sub_152 = unsqueeze_559 = None
        mul_664 = torch.ops.aten.mul.Tensor(sub_153, unsqueeze_565);  sub_153 = unsqueeze_565 = None
        mul_665 = torch.ops.aten.mul.Tensor(sum_107, squeeze_58);  sum_107 = squeeze_58 = None
        convolution_backward_26 = torch.ops.aten.convolution_backward.default(mul_664, div_4, primals_128, [0], [2, 2], [1, 1], [1, 1], False, [0, 0], 240, [True, True, False]);  mul_664 = div_4 = primals_128 = None
        getitem_170 = convolution_backward_26[0]
        getitem_171 = convolution_backward_26[1];  convolution_backward_26 = None
        sub_18 = torch.ops.aten.sub.Tensor(convolution_18, getitem_37)
        mul_136 = torch.ops.aten.mul.Tensor(sub_18, rsqrt_18);  sub_18 = None
        unsqueeze_90 = torch.ops.aten.unsqueeze.default(primals_126, -1)
        unsqueeze_91 = torch.ops.aten.unsqueeze.default(unsqueeze_90, -1);  unsqueeze_90 = None
        mul_142 = torch.ops.aten.mul.Tensor(mul_136, unsqueeze_91);  mul_136 = unsqueeze_91 = None
        unsqueeze_92 = torch.ops.aten.unsqueeze.default(primals_127, -1);  primals_127 = None
        unsqueeze_93 = torch.ops.aten.unsqueeze.default(unsqueeze_92, -1);  unsqueeze_92 = None
        add_108 = torch.ops.aten.add.Tensor(mul_142, unsqueeze_93);  mul_142 = unsqueeze_93 = None
        le_24 = torch.ops.aten.le.Scalar(add_108, -3)
        lt_25 = torch.ops.aten.lt.Scalar(add_108, 3)
        div_55 = torch.ops.aten.div.Tensor(add_108, 3);  add_108 = None
        add_315 = torch.ops.aten.add.Tensor(div_55, 0.5);  div_55 = None
        mul_666 = torch.ops.aten.mul.Tensor(getitem_170, add_315);  add_315 = None
        where_48 = torch.ops.aten.where.self(lt_25, mul_666, getitem_170);  lt_25 = mul_666 = getitem_170 = None
        where_49 = torch.ops.aten.where.self(le_24, full_default, where_48);  le_24 = where_48 = None
        squeeze_54 = torch.ops.aten.squeeze.dims(getitem_37, [0, 2, 3]);  getitem_37 = None
        unsqueeze_566 = torch.ops.aten.unsqueeze.default(squeeze_54, 0);  squeeze_54 = None
        unsqueeze_567 = torch.ops.aten.unsqueeze.default(unsqueeze_566, 2);  unsqueeze_566 = None
        unsqueeze_568 = torch.ops.aten.unsqueeze.default(unsqueeze_567, 3);  unsqueeze_567 = None
        sum_108 = torch.ops.aten.sum.dim_IntList(where_49, [0, 2, 3])
        sub_154 = torch.ops.aten.sub.Tensor(convolution_18, unsqueeze_568);  convolution_18 = unsqueeze_568 = None
        mul_667 = torch.ops.aten.mul.Tensor(where_49, sub_154)
        sum_109 = torch.ops.aten.sum.dim_IntList(mul_667, [0, 2, 3]);  mul_667 = None
        mul_668 = torch.ops.aten.mul.Tensor(sum_108, 0.0006377551020408163)
        unsqueeze_569 = torch.ops.aten.unsqueeze.default(mul_668, 0);  mul_668 = None
        unsqueeze_570 = torch.ops.aten.unsqueeze.default(unsqueeze_569, 2);  unsqueeze_569 = None
        unsqueeze_571 = torch.ops.aten.unsqueeze.default(unsqueeze_570, 3);  unsqueeze_570 = None
        mul_669 = torch.ops.aten.mul.Tensor(sum_109, 0.0006377551020408163)
        squeeze_55 = torch.ops.aten.squeeze.dims(rsqrt_18, [0, 2, 3]);  rsqrt_18 = None
        mul_670 = torch.ops.aten.mul.Tensor(squeeze_55, squeeze_55)
        mul_671 = torch.ops.aten.mul.Tensor(mul_669, mul_670);  mul_669 = mul_670 = None
        unsqueeze_572 = torch.ops.aten.unsqueeze.default(mul_671, 0);  mul_671 = None
        unsqueeze_573 = torch.ops.aten.unsqueeze.default(unsqueeze_572, 2);  unsqueeze_572 = None
        unsqueeze_574 = torch.ops.aten.unsqueeze.default(unsqueeze_573, 3);  unsqueeze_573 = None
        mul_672 = torch.ops.aten.mul.Tensor(squeeze_55, primals_126);  primals_126 = None
        unsqueeze_575 = torch.ops.aten.unsqueeze.default(mul_672, 0);  mul_672 = None
        unsqueeze_576 = torch.ops.aten.unsqueeze.default(unsqueeze_575, 2);  unsqueeze_575 = None
        unsqueeze_577 = torch.ops.aten.unsqueeze.default(unsqueeze_576, 3);  unsqueeze_576 = None
        mul_673 = torch.ops.aten.mul.Tensor(sub_154, unsqueeze_574);  sub_154 = unsqueeze_574 = None
        sub_156 = torch.ops.aten.sub.Tensor(where_49, mul_673);  where_49 = mul_673 = None
        sub_157 = torch.ops.aten.sub.Tensor(sub_156, unsqueeze_571);  sub_156 = unsqueeze_571 = None
        mul_674 = torch.ops.aten.mul.Tensor(sub_157, unsqueeze_577);  sub_157 = unsqueeze_577 = None
        mul_675 = torch.ops.aten.mul.Tensor(sum_109, squeeze_55);  sum_109 = squeeze_55 = None
        convolution_backward_27 = torch.ops.aten.convolution_backward.default(mul_674, add_103, primals_122, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_674 = add_103 = primals_122 = None
        getitem_173 = convolution_backward_27[0]
        getitem_174 = convolution_backward_27[1];  convolution_backward_27 = None
        sum_110 = torch.ops.aten.sum.dim_IntList(getitem_173, [0, 2, 3])
        sub_158 = torch.ops.aten.sub.Tensor(convolution_17, unsqueeze_580);  convolution_17 = unsqueeze_580 = None
        mul_676 = torch.ops.aten.mul.Tensor(getitem_173, sub_158)
        sum_111 = torch.ops.aten.sum.dim_IntList(mul_676, [0, 2, 3]);  mul_676 = None
        mul_677 = torch.ops.aten.mul.Tensor(sum_110, 0.0006377551020408163)
        unsqueeze_581 = torch.ops.aten.unsqueeze.default(mul_677, 0);  mul_677 = None
        unsqueeze_582 = torch.ops.aten.unsqueeze.default(unsqueeze_581, 2);  unsqueeze_581 = None
        unsqueeze_583 = torch.ops.aten.unsqueeze.default(unsqueeze_582, 3);  unsqueeze_582 = None
        mul_678 = torch.ops.aten.mul.Tensor(sum_111, 0.0006377551020408163)
        mul_679 = torch.ops.aten.mul.Tensor(squeeze_52, squeeze_52)
        mul_680 = torch.ops.aten.mul.Tensor(mul_678, mul_679);  mul_678 = mul_679 = None
        unsqueeze_584 = torch.ops.aten.unsqueeze.default(mul_680, 0);  mul_680 = None
        unsqueeze_585 = torch.ops.aten.unsqueeze.default(unsqueeze_584, 2);  unsqueeze_584 = None
        unsqueeze_586 = torch.ops.aten.unsqueeze.default(unsqueeze_585, 3);  unsqueeze_585 = None
        mul_681 = torch.ops.aten.mul.Tensor(squeeze_52, primals_120);  primals_120 = None
        unsqueeze_587 = torch.ops.aten.unsqueeze.default(mul_681, 0);  mul_681 = None
        unsqueeze_588 = torch.ops.aten.unsqueeze.default(unsqueeze_587, 2);  unsqueeze_587 = None
        unsqueeze_589 = torch.ops.aten.unsqueeze.default(unsqueeze_588, 3);  unsqueeze_588 = None
        mul_682 = torch.ops.aten.mul.Tensor(sub_158, unsqueeze_586);  sub_158 = unsqueeze_586 = None
        sub_160 = torch.ops.aten.sub.Tensor(getitem_173, mul_682);  mul_682 = None
        sub_161 = torch.ops.aten.sub.Tensor(sub_160, unsqueeze_583);  sub_160 = unsqueeze_583 = None
        mul_683 = torch.ops.aten.mul.Tensor(sub_161, unsqueeze_589);  sub_161 = unsqueeze_589 = None
        mul_684 = torch.ops.aten.mul.Tensor(sum_111, squeeze_52);  sum_111 = squeeze_52 = None
        convolution_backward_28 = torch.ops.aten.convolution_backward.default(mul_683, mul_128, primals_116, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_683 = mul_128 = primals_116 = None
        getitem_176 = convolution_backward_28[0]
        getitem_177 = convolution_backward_28[1];  convolution_backward_28 = None
        add_97 = torch.ops.aten.add.Tensor(unsqueeze_85, 3)
        clamp_min_3 = torch.ops.aten.clamp_min.default(add_97, 0);  add_97 = None
        clamp_max_3 = torch.ops.aten.clamp_max.default(clamp_min_3, 6);  clamp_min_3 = None
        div_3 = torch.ops.aten.div.Tensor(clamp_max_3, 6);  clamp_max_3 = None
        mul_685 = torch.ops.aten.mul.Tensor(getitem_176, div_3);  div_3 = None
        sub_16 = torch.ops.aten.sub.Tensor(convolution_16, getitem_33)
        mul_119 = torch.ops.aten.mul.Tensor(sub_16, rsqrt_16);  sub_16 = None
        unsqueeze_76 = torch.ops.aten.unsqueeze.default(primals_110, -1)
        unsqueeze_77 = torch.ops.aten.unsqueeze.default(unsqueeze_76, -1);  unsqueeze_76 = None
        mul_125 = torch.ops.aten.mul.Tensor(mul_119, unsqueeze_77);  mul_119 = unsqueeze_77 = None
        unsqueeze_78 = torch.ops.aten.unsqueeze.default(primals_111, -1);  primals_111 = None
        unsqueeze_79 = torch.ops.aten.unsqueeze.default(unsqueeze_78, -1);  unsqueeze_78 = None
        add_94 = torch.ops.aten.add.Tensor(mul_125, unsqueeze_79);  mul_125 = unsqueeze_79 = None
        relu_12 = torch.ops.aten.relu.default(add_94);  add_94 = None
        mul_686 = torch.ops.aten.mul.Tensor(getitem_176, relu_12);  getitem_176 = None
        sum_112 = torch.ops.aten.sum.dim_IntList(mul_686, [2, 3], True);  mul_686 = None
        gt_5 = torch.ops.aten.gt.Scalar(unsqueeze_85, -3.0)
        lt_26 = torch.ops.aten.lt.Scalar(unsqueeze_85, 3.0);  unsqueeze_85 = None
        bitwise_and_5 = torch.ops.aten.bitwise_and.Tensor(gt_5, lt_26);  gt_5 = lt_26 = None
        mul_687 = torch.ops.aten.mul.Tensor(sum_112, 0.16666666666666666);  sum_112 = None
        where_50 = torch.ops.aten.where.self(bitwise_and_5, mul_687, full_default);  bitwise_and_5 = mul_687 = None
        squeeze_168 = torch.ops.aten.squeeze.dim(where_50, 3);  where_50 = None
        squeeze_169 = torch.ops.aten.squeeze.dim(squeeze_168, 2);  squeeze_168 = None
        sum_113 = torch.ops.aten.sum.dim_IntList(squeeze_169, [0], True)
        view_76 = torch.ops.aten.view.default(sum_113, [120]);  sum_113 = None
        unsqueeze_590 = torch.ops.aten.unsqueeze.default(squeeze_169, -1);  squeeze_169 = None
        expand_16 = torch.ops.aten.expand.default(unsqueeze_590, [2, 120, 32]);  unsqueeze_590 = None
        view_10 = torch.ops.aten.view.default(relu_13, [2, 32])
        unsqueeze_83 = torch.ops.aten.unsqueeze.default(view_10, 1);  view_10 = None
        mul_688 = torch.ops.aten.mul.Tensor(expand_16, unsqueeze_83);  unsqueeze_83 = None
        view_11 = torch.ops.aten.view.default(primals_114, [120, 32]);  primals_114 = None
        mul_689 = torch.ops.aten.mul.Tensor(expand_16, view_11);  expand_16 = view_11 = None
        sum_114 = torch.ops.aten.sum.dim_IntList(mul_689, [1], True);  mul_689 = None
        sum_115 = torch.ops.aten.sum.dim_IntList(mul_688, [0], True);  mul_688 = None
        view_77 = torch.ops.aten.view.default(sum_115, [120, 32]);  sum_115 = None
        view_78 = torch.ops.aten.view.default(view_77, [120, 32, 1, 1]);  view_77 = None
        squeeze_170 = torch.ops.aten.squeeze.dim(sum_114, 1);  sum_114 = None
        view_79 = torch.ops.aten.view.default(squeeze_170, [2, 32, 1, 1]);  squeeze_170 = None
        le_25 = torch.ops.aten.le.Scalar(relu_13, 0);  relu_13 = None
        where_51 = torch.ops.aten.where.self(le_25, full_default, view_79);  le_25 = view_79 = None
        squeeze_171 = torch.ops.aten.squeeze.dim(where_51, 3);  where_51 = None
        squeeze_172 = torch.ops.aten.squeeze.dim(squeeze_171, 2);  squeeze_171 = None
        sum_116 = torch.ops.aten.sum.dim_IntList(squeeze_172, [0], True)
        view_80 = torch.ops.aten.view.default(sum_116, [32]);  sum_116 = None
        unsqueeze_591 = torch.ops.aten.unsqueeze.default(squeeze_172, -1);  squeeze_172 = None
        expand_17 = torch.ops.aten.expand.default(unsqueeze_591, [2, 32, 120]);  unsqueeze_591 = None
        mul_690 = torch.ops.aten.mul.Tensor(expand_17, unsqueeze_80);  unsqueeze_80 = None
        view_9 = torch.ops.aten.view.default(primals_112, [32, 120]);  primals_112 = None
        mul_691 = torch.ops.aten.mul.Tensor(expand_17, view_9);  expand_17 = view_9 = None
        sum_117 = torch.ops.aten.sum.dim_IntList(mul_691, [1], True);  mul_691 = None
        sum_118 = torch.ops.aten.sum.dim_IntList(mul_690, [0], True);  mul_690 = None
        view_81 = torch.ops.aten.view.default(sum_118, [32, 120]);  sum_118 = None
        view_82 = torch.ops.aten.view.default(view_81, [32, 120, 1, 1]);  view_81 = None
        squeeze_173 = torch.ops.aten.squeeze.dim(sum_117, 1);  sum_117 = None
        view_83 = torch.ops.aten.view.default(squeeze_173, [2, 120, 1, 1]);  squeeze_173 = None
        expand_18 = torch.ops.aten.expand.default(view_83, [2, 120, 28, 28]);  view_83 = None
        div_56 = torch.ops.aten.div.Scalar(expand_18, 784);  expand_18 = None
        add_316 = torch.ops.aten.add.Tensor(mul_685, div_56);  mul_685 = div_56 = None
        le_26 = torch.ops.aten.le.Scalar(relu_12, 0);  relu_12 = None
        where_52 = torch.ops.aten.where.self(le_26, full_default, add_316);  le_26 = add_316 = None
        squeeze_48 = torch.ops.aten.squeeze.dims(getitem_33, [0, 2, 3]);  getitem_33 = None
        unsqueeze_592 = torch.ops.aten.unsqueeze.default(squeeze_48, 0);  squeeze_48 = None
        unsqueeze_593 = torch.ops.aten.unsqueeze.default(unsqueeze_592, 2);  unsqueeze_592 = None
        unsqueeze_594 = torch.ops.aten.unsqueeze.default(unsqueeze_593, 3);  unsqueeze_593 = None
        sum_119 = torch.ops.aten.sum.dim_IntList(where_52, [0, 2, 3])
        sub_162 = torch.ops.aten.sub.Tensor(convolution_16, unsqueeze_594);  convolution_16 = unsqueeze_594 = None
        mul_692 = torch.ops.aten.mul.Tensor(where_52, sub_162)
        sum_120 = torch.ops.aten.sum.dim_IntList(mul_692, [0, 2, 3]);  mul_692 = None
        mul_693 = torch.ops.aten.mul.Tensor(sum_119, 0.0006377551020408163)
        unsqueeze_595 = torch.ops.aten.unsqueeze.default(mul_693, 0);  mul_693 = None
        unsqueeze_596 = torch.ops.aten.unsqueeze.default(unsqueeze_595, 2);  unsqueeze_595 = None
        unsqueeze_597 = torch.ops.aten.unsqueeze.default(unsqueeze_596, 3);  unsqueeze_596 = None
        mul_694 = torch.ops.aten.mul.Tensor(sum_120, 0.0006377551020408163)
        squeeze_49 = torch.ops.aten.squeeze.dims(rsqrt_16, [0, 2, 3]);  rsqrt_16 = None
        mul_695 = torch.ops.aten.mul.Tensor(squeeze_49, squeeze_49)
        mul_696 = torch.ops.aten.mul.Tensor(mul_694, mul_695);  mul_694 = mul_695 = None
        unsqueeze_598 = torch.ops.aten.unsqueeze.default(mul_696, 0);  mul_696 = None
        unsqueeze_599 = torch.ops.aten.unsqueeze.default(unsqueeze_598, 2);  unsqueeze_598 = None
        unsqueeze_600 = torch.ops.aten.unsqueeze.default(unsqueeze_599, 3);  unsqueeze_599 = None
        mul_697 = torch.ops.aten.mul.Tensor(squeeze_49, primals_110);  primals_110 = None
        unsqueeze_601 = torch.ops.aten.unsqueeze.default(mul_697, 0);  mul_697 = None
        unsqueeze_602 = torch.ops.aten.unsqueeze.default(unsqueeze_601, 2);  unsqueeze_601 = None
        unsqueeze_603 = torch.ops.aten.unsqueeze.default(unsqueeze_602, 3);  unsqueeze_602 = None
        mul_698 = torch.ops.aten.mul.Tensor(sub_162, unsqueeze_600);  sub_162 = unsqueeze_600 = None
        sub_164 = torch.ops.aten.sub.Tensor(where_52, mul_698);  where_52 = mul_698 = None
        sub_165 = torch.ops.aten.sub.Tensor(sub_164, unsqueeze_597);  sub_164 = unsqueeze_597 = None
        mul_699 = torch.ops.aten.mul.Tensor(sub_165, unsqueeze_603);  sub_165 = unsqueeze_603 = None
        mul_700 = torch.ops.aten.mul.Tensor(sum_120, squeeze_49);  sum_120 = squeeze_49 = None
        convolution_backward_29 = torch.ops.aten.convolution_backward.default(mul_699, relu_11, primals_106, [0], [1, 1], [2, 2], [1, 1], False, [0, 0], 120, [True, True, False]);  mul_699 = primals_106 = None
        getitem_179 = convolution_backward_29[0]
        getitem_180 = convolution_backward_29[1];  convolution_backward_29 = None
        le_27 = torch.ops.aten.le.Scalar(relu_11, 0);  relu_11 = None
        where_53 = torch.ops.aten.where.self(le_27, full_default, getitem_179);  le_27 = getitem_179 = None
        sum_121 = torch.ops.aten.sum.dim_IntList(where_53, [0, 2, 3])
        sub_166 = torch.ops.aten.sub.Tensor(convolution_15, unsqueeze_606);  convolution_15 = unsqueeze_606 = None
        mul_701 = torch.ops.aten.mul.Tensor(where_53, sub_166)
        sum_122 = torch.ops.aten.sum.dim_IntList(mul_701, [0, 2, 3]);  mul_701 = None
        mul_702 = torch.ops.aten.mul.Tensor(sum_121, 0.0006377551020408163)
        unsqueeze_607 = torch.ops.aten.unsqueeze.default(mul_702, 0);  mul_702 = None
        unsqueeze_608 = torch.ops.aten.unsqueeze.default(unsqueeze_607, 2);  unsqueeze_607 = None
        unsqueeze_609 = torch.ops.aten.unsqueeze.default(unsqueeze_608, 3);  unsqueeze_608 = None
        mul_703 = torch.ops.aten.mul.Tensor(sum_122, 0.0006377551020408163)
        mul_704 = torch.ops.aten.mul.Tensor(squeeze_46, squeeze_46)
        mul_705 = torch.ops.aten.mul.Tensor(mul_703, mul_704);  mul_703 = mul_704 = None
        unsqueeze_610 = torch.ops.aten.unsqueeze.default(mul_705, 0);  mul_705 = None
        unsqueeze_611 = torch.ops.aten.unsqueeze.default(unsqueeze_610, 2);  unsqueeze_610 = None
        unsqueeze_612 = torch.ops.aten.unsqueeze.default(unsqueeze_611, 3);  unsqueeze_611 = None
        mul_706 = torch.ops.aten.mul.Tensor(squeeze_46, primals_104);  primals_104 = None
        unsqueeze_613 = torch.ops.aten.unsqueeze.default(mul_706, 0);  mul_706 = None
        unsqueeze_614 = torch.ops.aten.unsqueeze.default(unsqueeze_613, 2);  unsqueeze_613 = None
        unsqueeze_615 = torch.ops.aten.unsqueeze.default(unsqueeze_614, 3);  unsqueeze_614 = None
        mul_707 = torch.ops.aten.mul.Tensor(sub_166, unsqueeze_612);  sub_166 = unsqueeze_612 = None
        sub_168 = torch.ops.aten.sub.Tensor(where_53, mul_707);  where_53 = mul_707 = None
        sub_169 = torch.ops.aten.sub.Tensor(sub_168, unsqueeze_609);  sub_168 = unsqueeze_609 = None
        mul_708 = torch.ops.aten.mul.Tensor(sub_169, unsqueeze_615);  sub_169 = unsqueeze_615 = None
        mul_709 = torch.ops.aten.mul.Tensor(sum_122, squeeze_46);  sum_122 = squeeze_46 = None
        convolution_backward_30 = torch.ops.aten.convolution_backward.default(mul_708, add_84, primals_100, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_708 = add_84 = primals_100 = None
        getitem_182 = convolution_backward_30[0]
        getitem_183 = convolution_backward_30[1];  convolution_backward_30 = None
        add_317 = torch.ops.aten.add.Tensor(getitem_173, getitem_182);  getitem_173 = getitem_182 = None
        sum_123 = torch.ops.aten.sum.dim_IntList(add_317, [0, 2, 3])
        sub_170 = torch.ops.aten.sub.Tensor(convolution_14, unsqueeze_618);  convolution_14 = unsqueeze_618 = None
        mul_710 = torch.ops.aten.mul.Tensor(add_317, sub_170)
        sum_124 = torch.ops.aten.sum.dim_IntList(mul_710, [0, 2, 3]);  mul_710 = None
        mul_711 = torch.ops.aten.mul.Tensor(sum_123, 0.0006377551020408163)
        unsqueeze_619 = torch.ops.aten.unsqueeze.default(mul_711, 0);  mul_711 = None
        unsqueeze_620 = torch.ops.aten.unsqueeze.default(unsqueeze_619, 2);  unsqueeze_619 = None
        unsqueeze_621 = torch.ops.aten.unsqueeze.default(unsqueeze_620, 3);  unsqueeze_620 = None
        mul_712 = torch.ops.aten.mul.Tensor(sum_124, 0.0006377551020408163)
        mul_713 = torch.ops.aten.mul.Tensor(squeeze_43, squeeze_43)
        mul_714 = torch.ops.aten.mul.Tensor(mul_712, mul_713);  mul_712 = mul_713 = None
        unsqueeze_622 = torch.ops.aten.unsqueeze.default(mul_714, 0);  mul_714 = None
        unsqueeze_623 = torch.ops.aten.unsqueeze.default(unsqueeze_622, 2);  unsqueeze_622 = None
        unsqueeze_624 = torch.ops.aten.unsqueeze.default(unsqueeze_623, 3);  unsqueeze_623 = None
        mul_715 = torch.ops.aten.mul.Tensor(squeeze_43, primals_98);  primals_98 = None
        unsqueeze_625 = torch.ops.aten.unsqueeze.default(mul_715, 0);  mul_715 = None
        unsqueeze_626 = torch.ops.aten.unsqueeze.default(unsqueeze_625, 2);  unsqueeze_625 = None
        unsqueeze_627 = torch.ops.aten.unsqueeze.default(unsqueeze_626, 3);  unsqueeze_626 = None
        mul_716 = torch.ops.aten.mul.Tensor(sub_170, unsqueeze_624);  sub_170 = unsqueeze_624 = None
        sub_172 = torch.ops.aten.sub.Tensor(add_317, mul_716);  mul_716 = None
        sub_173 = torch.ops.aten.sub.Tensor(sub_172, unsqueeze_621);  sub_172 = unsqueeze_621 = None
        mul_717 = torch.ops.aten.mul.Tensor(sub_173, unsqueeze_627);  sub_173 = unsqueeze_627 = None
        mul_718 = torch.ops.aten.mul.Tensor(sum_124, squeeze_43);  sum_124 = squeeze_43 = None
        convolution_backward_31 = torch.ops.aten.convolution_backward.default(mul_717, mul_104, primals_94, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_717 = mul_104 = primals_94 = None
        getitem_185 = convolution_backward_31[0]
        getitem_186 = convolution_backward_31[1];  convolution_backward_31 = None
        add_78 = torch.ops.aten.add.Tensor(unsqueeze_67, 3)
        clamp_min_2 = torch.ops.aten.clamp_min.default(add_78, 0);  add_78 = None
        clamp_max_2 = torch.ops.aten.clamp_max.default(clamp_min_2, 6);  clamp_min_2 = None
        div_2 = torch.ops.aten.div.Tensor(clamp_max_2, 6);  clamp_max_2 = None
        mul_719 = torch.ops.aten.mul.Tensor(getitem_185, div_2);  div_2 = None
        sub_13 = torch.ops.aten.sub.Tensor(convolution_13, getitem_27)
        mul_95 = torch.ops.aten.mul.Tensor(sub_13, rsqrt_13);  sub_13 = None
        unsqueeze_58 = torch.ops.aten.unsqueeze.default(primals_88, -1)
        unsqueeze_59 = torch.ops.aten.unsqueeze.default(unsqueeze_58, -1);  unsqueeze_58 = None
        mul_101 = torch.ops.aten.mul.Tensor(mul_95, unsqueeze_59);  mul_95 = unsqueeze_59 = None
        unsqueeze_60 = torch.ops.aten.unsqueeze.default(primals_89, -1);  primals_89 = None
        unsqueeze_61 = torch.ops.aten.unsqueeze.default(unsqueeze_60, -1);  unsqueeze_60 = None
        add_75 = torch.ops.aten.add.Tensor(mul_101, unsqueeze_61);  mul_101 = unsqueeze_61 = None
        relu_9 = torch.ops.aten.relu.default(add_75);  add_75 = None
        mul_720 = torch.ops.aten.mul.Tensor(getitem_185, relu_9);  getitem_185 = None
        sum_125 = torch.ops.aten.sum.dim_IntList(mul_720, [2, 3], True);  mul_720 = None
        gt_6 = torch.ops.aten.gt.Scalar(unsqueeze_67, -3.0)
        lt_27 = torch.ops.aten.lt.Scalar(unsqueeze_67, 3.0);  unsqueeze_67 = None
        bitwise_and_6 = torch.ops.aten.bitwise_and.Tensor(gt_6, lt_27);  gt_6 = lt_27 = None
        mul_721 = torch.ops.aten.mul.Tensor(sum_125, 0.16666666666666666);  sum_125 = None
        where_54 = torch.ops.aten.where.self(bitwise_and_6, mul_721, full_default);  bitwise_and_6 = mul_721 = None
        squeeze_174 = torch.ops.aten.squeeze.dim(where_54, 3);  where_54 = None
        squeeze_175 = torch.ops.aten.squeeze.dim(squeeze_174, 2);  squeeze_174 = None
        sum_126 = torch.ops.aten.sum.dim_IntList(squeeze_175, [0], True)
        view_84 = torch.ops.aten.view.default(sum_126, [120]);  sum_126 = None
        unsqueeze_628 = torch.ops.aten.unsqueeze.default(squeeze_175, -1);  squeeze_175 = None
        expand_19 = torch.ops.aten.expand.default(unsqueeze_628, [2, 120, 32]);  unsqueeze_628 = None
        view_6 = torch.ops.aten.view.default(relu_10, [2, 32])
        unsqueeze_65 = torch.ops.aten.unsqueeze.default(view_6, 1);  view_6 = None
        mul_722 = torch.ops.aten.mul.Tensor(expand_19, unsqueeze_65);  unsqueeze_65 = None
        view_7 = torch.ops.aten.view.default(primals_92, [120, 32]);  primals_92 = None
        mul_723 = torch.ops.aten.mul.Tensor(expand_19, view_7);  expand_19 = view_7 = None
        sum_127 = torch.ops.aten.sum.dim_IntList(mul_723, [1], True);  mul_723 = None
        sum_128 = torch.ops.aten.sum.dim_IntList(mul_722, [0], True);  mul_722 = None
        view_85 = torch.ops.aten.view.default(sum_128, [120, 32]);  sum_128 = None
        view_86 = torch.ops.aten.view.default(view_85, [120, 32, 1, 1]);  view_85 = None
        squeeze_176 = torch.ops.aten.squeeze.dim(sum_127, 1);  sum_127 = None
        view_87 = torch.ops.aten.view.default(squeeze_176, [2, 32, 1, 1]);  squeeze_176 = None
        le_28 = torch.ops.aten.le.Scalar(relu_10, 0);  relu_10 = None
        where_55 = torch.ops.aten.where.self(le_28, full_default, view_87);  le_28 = view_87 = None
        squeeze_177 = torch.ops.aten.squeeze.dim(where_55, 3);  where_55 = None
        squeeze_178 = torch.ops.aten.squeeze.dim(squeeze_177, 2);  squeeze_177 = None
        sum_129 = torch.ops.aten.sum.dim_IntList(squeeze_178, [0], True)
        view_88 = torch.ops.aten.view.default(sum_129, [32]);  sum_129 = None
        unsqueeze_629 = torch.ops.aten.unsqueeze.default(squeeze_178, -1);  squeeze_178 = None
        expand_20 = torch.ops.aten.expand.default(unsqueeze_629, [2, 32, 120]);  unsqueeze_629 = None
        mul_724 = torch.ops.aten.mul.Tensor(expand_20, unsqueeze_62);  unsqueeze_62 = None
        view_5 = torch.ops.aten.view.default(primals_90, [32, 120]);  primals_90 = None
        mul_725 = torch.ops.aten.mul.Tensor(expand_20, view_5);  expand_20 = view_5 = None
        sum_130 = torch.ops.aten.sum.dim_IntList(mul_725, [1], True);  mul_725 = None
        sum_131 = torch.ops.aten.sum.dim_IntList(mul_724, [0], True);  mul_724 = None
        view_89 = torch.ops.aten.view.default(sum_131, [32, 120]);  sum_131 = None
        view_90 = torch.ops.aten.view.default(view_89, [32, 120, 1, 1]);  view_89 = None
        squeeze_179 = torch.ops.aten.squeeze.dim(sum_130, 1);  sum_130 = None
        view_91 = torch.ops.aten.view.default(squeeze_179, [2, 120, 1, 1]);  squeeze_179 = None
        expand_21 = torch.ops.aten.expand.default(view_91, [2, 120, 28, 28]);  view_91 = None
        div_57 = torch.ops.aten.div.Scalar(expand_21, 784);  expand_21 = None
        add_318 = torch.ops.aten.add.Tensor(mul_719, div_57);  mul_719 = div_57 = None
        le_29 = torch.ops.aten.le.Scalar(relu_9, 0);  relu_9 = None
        where_56 = torch.ops.aten.where.self(le_29, full_default, add_318);  le_29 = add_318 = None
        squeeze_39 = torch.ops.aten.squeeze.dims(getitem_27, [0, 2, 3]);  getitem_27 = None
        unsqueeze_630 = torch.ops.aten.unsqueeze.default(squeeze_39, 0);  squeeze_39 = None
        unsqueeze_631 = torch.ops.aten.unsqueeze.default(unsqueeze_630, 2);  unsqueeze_630 = None
        unsqueeze_632 = torch.ops.aten.unsqueeze.default(unsqueeze_631, 3);  unsqueeze_631 = None
        sum_132 = torch.ops.aten.sum.dim_IntList(where_56, [0, 2, 3])
        sub_174 = torch.ops.aten.sub.Tensor(convolution_13, unsqueeze_632);  convolution_13 = unsqueeze_632 = None
        mul_726 = torch.ops.aten.mul.Tensor(where_56, sub_174)
        sum_133 = torch.ops.aten.sum.dim_IntList(mul_726, [0, 2, 3]);  mul_726 = None
        mul_727 = torch.ops.aten.mul.Tensor(sum_132, 0.0006377551020408163)
        unsqueeze_633 = torch.ops.aten.unsqueeze.default(mul_727, 0);  mul_727 = None
        unsqueeze_634 = torch.ops.aten.unsqueeze.default(unsqueeze_633, 2);  unsqueeze_633 = None
        unsqueeze_635 = torch.ops.aten.unsqueeze.default(unsqueeze_634, 3);  unsqueeze_634 = None
        mul_728 = torch.ops.aten.mul.Tensor(sum_133, 0.0006377551020408163)
        squeeze_40 = torch.ops.aten.squeeze.dims(rsqrt_13, [0, 2, 3]);  rsqrt_13 = None
        mul_729 = torch.ops.aten.mul.Tensor(squeeze_40, squeeze_40)
        mul_730 = torch.ops.aten.mul.Tensor(mul_728, mul_729);  mul_728 = mul_729 = None
        unsqueeze_636 = torch.ops.aten.unsqueeze.default(mul_730, 0);  mul_730 = None
        unsqueeze_637 = torch.ops.aten.unsqueeze.default(unsqueeze_636, 2);  unsqueeze_636 = None
        unsqueeze_638 = torch.ops.aten.unsqueeze.default(unsqueeze_637, 3);  unsqueeze_637 = None
        mul_731 = torch.ops.aten.mul.Tensor(squeeze_40, primals_88);  primals_88 = None
        unsqueeze_639 = torch.ops.aten.unsqueeze.default(mul_731, 0);  mul_731 = None
        unsqueeze_640 = torch.ops.aten.unsqueeze.default(unsqueeze_639, 2);  unsqueeze_639 = None
        unsqueeze_641 = torch.ops.aten.unsqueeze.default(unsqueeze_640, 3);  unsqueeze_640 = None
        mul_732 = torch.ops.aten.mul.Tensor(sub_174, unsqueeze_638);  sub_174 = unsqueeze_638 = None
        sub_176 = torch.ops.aten.sub.Tensor(where_56, mul_732);  where_56 = mul_732 = None
        sub_177 = torch.ops.aten.sub.Tensor(sub_176, unsqueeze_635);  sub_176 = unsqueeze_635 = None
        mul_733 = torch.ops.aten.mul.Tensor(sub_177, unsqueeze_641);  sub_177 = unsqueeze_641 = None
        mul_734 = torch.ops.aten.mul.Tensor(sum_133, squeeze_40);  sum_133 = squeeze_40 = None
        convolution_backward_32 = torch.ops.aten.convolution_backward.default(mul_733, relu_8, primals_84, [0], [1, 1], [2, 2], [1, 1], False, [0, 0], 120, [True, True, False]);  mul_733 = primals_84 = None
        getitem_188 = convolution_backward_32[0]
        getitem_189 = convolution_backward_32[1];  convolution_backward_32 = None
        le_30 = torch.ops.aten.le.Scalar(relu_8, 0);  relu_8 = None
        where_57 = torch.ops.aten.where.self(le_30, full_default, getitem_188);  le_30 = getitem_188 = None
        sum_134 = torch.ops.aten.sum.dim_IntList(where_57, [0, 2, 3])
        sub_178 = torch.ops.aten.sub.Tensor(convolution_12, unsqueeze_644);  convolution_12 = unsqueeze_644 = None
        mul_735 = torch.ops.aten.mul.Tensor(where_57, sub_178)
        sum_135 = torch.ops.aten.sum.dim_IntList(mul_735, [0, 2, 3]);  mul_735 = None
        mul_736 = torch.ops.aten.mul.Tensor(sum_134, 0.0006377551020408163)
        unsqueeze_645 = torch.ops.aten.unsqueeze.default(mul_736, 0);  mul_736 = None
        unsqueeze_646 = torch.ops.aten.unsqueeze.default(unsqueeze_645, 2);  unsqueeze_645 = None
        unsqueeze_647 = torch.ops.aten.unsqueeze.default(unsqueeze_646, 3);  unsqueeze_646 = None
        mul_737 = torch.ops.aten.mul.Tensor(sum_135, 0.0006377551020408163)
        mul_738 = torch.ops.aten.mul.Tensor(squeeze_37, squeeze_37)
        mul_739 = torch.ops.aten.mul.Tensor(mul_737, mul_738);  mul_737 = mul_738 = None
        unsqueeze_648 = torch.ops.aten.unsqueeze.default(mul_739, 0);  mul_739 = None
        unsqueeze_649 = torch.ops.aten.unsqueeze.default(unsqueeze_648, 2);  unsqueeze_648 = None
        unsqueeze_650 = torch.ops.aten.unsqueeze.default(unsqueeze_649, 3);  unsqueeze_649 = None
        mul_740 = torch.ops.aten.mul.Tensor(squeeze_37, primals_82);  primals_82 = None
        unsqueeze_651 = torch.ops.aten.unsqueeze.default(mul_740, 0);  mul_740 = None
        unsqueeze_652 = torch.ops.aten.unsqueeze.default(unsqueeze_651, 2);  unsqueeze_651 = None
        unsqueeze_653 = torch.ops.aten.unsqueeze.default(unsqueeze_652, 3);  unsqueeze_652 = None
        mul_741 = torch.ops.aten.mul.Tensor(sub_178, unsqueeze_650);  sub_178 = unsqueeze_650 = None
        sub_180 = torch.ops.aten.sub.Tensor(where_57, mul_741);  where_57 = mul_741 = None
        sub_181 = torch.ops.aten.sub.Tensor(sub_180, unsqueeze_647);  sub_180 = unsqueeze_647 = None
        mul_742 = torch.ops.aten.mul.Tensor(sub_181, unsqueeze_653);  sub_181 = unsqueeze_653 = None
        mul_743 = torch.ops.aten.mul.Tensor(sum_135, squeeze_37);  sum_135 = squeeze_37 = None
        convolution_backward_33 = torch.ops.aten.convolution_backward.default(mul_742, add_65, primals_78, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_742 = add_65 = primals_78 = None
        getitem_191 = convolution_backward_33[0]
        getitem_192 = convolution_backward_33[1];  convolution_backward_33 = None
        add_319 = torch.ops.aten.add.Tensor(add_317, getitem_191);  add_317 = getitem_191 = None
        sum_136 = torch.ops.aten.sum.dim_IntList(add_319, [0, 2, 3])
        sub_182 = torch.ops.aten.sub.Tensor(convolution_11, unsqueeze_656);  convolution_11 = unsqueeze_656 = None
        mul_744 = torch.ops.aten.mul.Tensor(add_319, sub_182)
        sum_137 = torch.ops.aten.sum.dim_IntList(mul_744, [0, 2, 3]);  mul_744 = None
        mul_745 = torch.ops.aten.mul.Tensor(sum_136, 0.0006377551020408163)
        unsqueeze_657 = torch.ops.aten.unsqueeze.default(mul_745, 0);  mul_745 = None
        unsqueeze_658 = torch.ops.aten.unsqueeze.default(unsqueeze_657, 2);  unsqueeze_657 = None
        unsqueeze_659 = torch.ops.aten.unsqueeze.default(unsqueeze_658, 3);  unsqueeze_658 = None
        mul_746 = torch.ops.aten.mul.Tensor(sum_137, 0.0006377551020408163)
        mul_747 = torch.ops.aten.mul.Tensor(squeeze_34, squeeze_34)
        mul_748 = torch.ops.aten.mul.Tensor(mul_746, mul_747);  mul_746 = mul_747 = None
        unsqueeze_660 = torch.ops.aten.unsqueeze.default(mul_748, 0);  mul_748 = None
        unsqueeze_661 = torch.ops.aten.unsqueeze.default(unsqueeze_660, 2);  unsqueeze_660 = None
        unsqueeze_662 = torch.ops.aten.unsqueeze.default(unsqueeze_661, 3);  unsqueeze_661 = None
        mul_749 = torch.ops.aten.mul.Tensor(squeeze_34, primals_76);  primals_76 = None
        unsqueeze_663 = torch.ops.aten.unsqueeze.default(mul_749, 0);  mul_749 = None
        unsqueeze_664 = torch.ops.aten.unsqueeze.default(unsqueeze_663, 2);  unsqueeze_663 = None
        unsqueeze_665 = torch.ops.aten.unsqueeze.default(unsqueeze_664, 3);  unsqueeze_664 = None
        mul_750 = torch.ops.aten.mul.Tensor(sub_182, unsqueeze_662);  sub_182 = unsqueeze_662 = None
        sub_184 = torch.ops.aten.sub.Tensor(add_319, mul_750);  add_319 = mul_750 = None
        sub_185 = torch.ops.aten.sub.Tensor(sub_184, unsqueeze_659);  sub_184 = unsqueeze_659 = None
        mul_751 = torch.ops.aten.mul.Tensor(sub_185, unsqueeze_665);  sub_185 = unsqueeze_665 = None
        mul_752 = torch.ops.aten.mul.Tensor(sum_137, squeeze_34);  sum_137 = squeeze_34 = None
        convolution_backward_34 = torch.ops.aten.convolution_backward.default(mul_751, mul_80, primals_72, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_751 = mul_80 = primals_72 = None
        getitem_194 = convolution_backward_34[0]
        getitem_195 = convolution_backward_34[1];  convolution_backward_34 = None
        add_60 = torch.ops.aten.add.Tensor(unsqueeze_49, 3)
        clamp_min_1 = torch.ops.aten.clamp_min.default(add_60, 0);  add_60 = None
        clamp_max_1 = torch.ops.aten.clamp_max.default(clamp_min_1, 6);  clamp_min_1 = None
        div_1 = torch.ops.aten.div.Tensor(clamp_max_1, 6);  clamp_max_1 = None
        mul_753 = torch.ops.aten.mul.Tensor(getitem_194, div_1);  div_1 = None
        sub_10 = torch.ops.aten.sub.Tensor(convolution_10, getitem_21)
        mul_71 = torch.ops.aten.mul.Tensor(sub_10, rsqrt_10);  sub_10 = None
        unsqueeze_40 = torch.ops.aten.unsqueeze.default(primals_66, -1)
        unsqueeze_41 = torch.ops.aten.unsqueeze.default(unsqueeze_40, -1);  unsqueeze_40 = None
        mul_77 = torch.ops.aten.mul.Tensor(mul_71, unsqueeze_41);  mul_71 = unsqueeze_41 = None
        unsqueeze_42 = torch.ops.aten.unsqueeze.default(primals_67, -1);  primals_67 = None
        unsqueeze_43 = torch.ops.aten.unsqueeze.default(unsqueeze_42, -1);  unsqueeze_42 = None
        add_57 = torch.ops.aten.add.Tensor(mul_77, unsqueeze_43);  mul_77 = unsqueeze_43 = None
        relu_6 = torch.ops.aten.relu.default(add_57);  add_57 = None
        mul_754 = torch.ops.aten.mul.Tensor(getitem_194, relu_6);  getitem_194 = None
        sum_138 = torch.ops.aten.sum.dim_IntList(mul_754, [2, 3], True);  mul_754 = None
        gt_7 = torch.ops.aten.gt.Scalar(unsqueeze_49, -3.0)
        lt_28 = torch.ops.aten.lt.Scalar(unsqueeze_49, 3.0);  unsqueeze_49 = None
        bitwise_and_7 = torch.ops.aten.bitwise_and.Tensor(gt_7, lt_28);  gt_7 = lt_28 = None
        mul_755 = torch.ops.aten.mul.Tensor(sum_138, 0.16666666666666666);  sum_138 = None
        where_58 = torch.ops.aten.where.self(bitwise_and_7, mul_755, full_default);  bitwise_and_7 = mul_755 = None
        squeeze_180 = torch.ops.aten.squeeze.dim(where_58, 3);  where_58 = None
        squeeze_181 = torch.ops.aten.squeeze.dim(squeeze_180, 2);  squeeze_180 = None
        sum_139 = torch.ops.aten.sum.dim_IntList(squeeze_181, [0], True)
        view_92 = torch.ops.aten.view.default(sum_139, [72]);  sum_139 = None
        unsqueeze_666 = torch.ops.aten.unsqueeze.default(squeeze_181, -1);  squeeze_181 = None
        expand_22 = torch.ops.aten.expand.default(unsqueeze_666, [2, 72, 24]);  unsqueeze_666 = None
        view_2 = torch.ops.aten.view.default(relu_7, [2, 24])
        unsqueeze_47 = torch.ops.aten.unsqueeze.default(view_2, 1);  view_2 = None
        mul_756 = torch.ops.aten.mul.Tensor(expand_22, unsqueeze_47);  unsqueeze_47 = None
        view_3 = torch.ops.aten.view.default(primals_70, [72, 24]);  primals_70 = None
        mul_757 = torch.ops.aten.mul.Tensor(expand_22, view_3);  expand_22 = view_3 = None
        sum_140 = torch.ops.aten.sum.dim_IntList(mul_757, [1], True);  mul_757 = None
        sum_141 = torch.ops.aten.sum.dim_IntList(mul_756, [0], True);  mul_756 = None
        view_93 = torch.ops.aten.view.default(sum_141, [72, 24]);  sum_141 = None
        view_94 = torch.ops.aten.view.default(view_93, [72, 24, 1, 1]);  view_93 = None
        squeeze_182 = torch.ops.aten.squeeze.dim(sum_140, 1);  sum_140 = None
        view_95 = torch.ops.aten.view.default(squeeze_182, [2, 24, 1, 1]);  squeeze_182 = None
        le_31 = torch.ops.aten.le.Scalar(relu_7, 0);  relu_7 = None
        where_59 = torch.ops.aten.where.self(le_31, full_default, view_95);  le_31 = view_95 = None
        squeeze_183 = torch.ops.aten.squeeze.dim(where_59, 3);  where_59 = None
        squeeze_184 = torch.ops.aten.squeeze.dim(squeeze_183, 2);  squeeze_183 = None
        sum_142 = torch.ops.aten.sum.dim_IntList(squeeze_184, [0], True)
        view_96 = torch.ops.aten.view.default(sum_142, [24]);  sum_142 = None
        unsqueeze_667 = torch.ops.aten.unsqueeze.default(squeeze_184, -1);  squeeze_184 = None
        expand_23 = torch.ops.aten.expand.default(unsqueeze_667, [2, 24, 72]);  unsqueeze_667 = None
        mul_758 = torch.ops.aten.mul.Tensor(expand_23, unsqueeze_44);  unsqueeze_44 = None
        view_1 = torch.ops.aten.view.default(primals_68, [24, 72]);  primals_68 = None
        mul_759 = torch.ops.aten.mul.Tensor(expand_23, view_1);  expand_23 = view_1 = None
        sum_143 = torch.ops.aten.sum.dim_IntList(mul_759, [1], True);  mul_759 = None
        sum_144 = torch.ops.aten.sum.dim_IntList(mul_758, [0], True);  mul_758 = None
        view_97 = torch.ops.aten.view.default(sum_144, [24, 72]);  sum_144 = None
        view_98 = torch.ops.aten.view.default(view_97, [24, 72, 1, 1]);  view_97 = None
        squeeze_185 = torch.ops.aten.squeeze.dim(sum_143, 1);  sum_143 = None
        view_99 = torch.ops.aten.view.default(squeeze_185, [2, 72, 1, 1]);  squeeze_185 = None
        expand_24 = torch.ops.aten.expand.default(view_99, [2, 72, 28, 28]);  view_99 = None
        div_58 = torch.ops.aten.div.Scalar(expand_24, 784);  expand_24 = None
        add_320 = torch.ops.aten.add.Tensor(mul_753, div_58);  mul_753 = div_58 = None
        le_32 = torch.ops.aten.le.Scalar(relu_6, 0);  relu_6 = None
        where_60 = torch.ops.aten.where.self(le_32, full_default, add_320);  le_32 = add_320 = None
        squeeze_30 = torch.ops.aten.squeeze.dims(getitem_21, [0, 2, 3]);  getitem_21 = None
        unsqueeze_668 = torch.ops.aten.unsqueeze.default(squeeze_30, 0);  squeeze_30 = None
        unsqueeze_669 = torch.ops.aten.unsqueeze.default(unsqueeze_668, 2);  unsqueeze_668 = None
        unsqueeze_670 = torch.ops.aten.unsqueeze.default(unsqueeze_669, 3);  unsqueeze_669 = None
        sum_145 = torch.ops.aten.sum.dim_IntList(where_60, [0, 2, 3])
        sub_186 = torch.ops.aten.sub.Tensor(convolution_10, unsqueeze_670);  convolution_10 = unsqueeze_670 = None
        mul_760 = torch.ops.aten.mul.Tensor(where_60, sub_186)
        sum_146 = torch.ops.aten.sum.dim_IntList(mul_760, [0, 2, 3]);  mul_760 = None
        mul_761 = torch.ops.aten.mul.Tensor(sum_145, 0.0006377551020408163)
        unsqueeze_671 = torch.ops.aten.unsqueeze.default(mul_761, 0);  mul_761 = None
        unsqueeze_672 = torch.ops.aten.unsqueeze.default(unsqueeze_671, 2);  unsqueeze_671 = None
        unsqueeze_673 = torch.ops.aten.unsqueeze.default(unsqueeze_672, 3);  unsqueeze_672 = None
        mul_762 = torch.ops.aten.mul.Tensor(sum_146, 0.0006377551020408163)
        squeeze_31 = torch.ops.aten.squeeze.dims(rsqrt_10, [0, 2, 3]);  rsqrt_10 = None
        mul_763 = torch.ops.aten.mul.Tensor(squeeze_31, squeeze_31)
        mul_764 = torch.ops.aten.mul.Tensor(mul_762, mul_763);  mul_762 = mul_763 = None
        unsqueeze_674 = torch.ops.aten.unsqueeze.default(mul_764, 0);  mul_764 = None
        unsqueeze_675 = torch.ops.aten.unsqueeze.default(unsqueeze_674, 2);  unsqueeze_674 = None
        unsqueeze_676 = torch.ops.aten.unsqueeze.default(unsqueeze_675, 3);  unsqueeze_675 = None
        mul_765 = torch.ops.aten.mul.Tensor(squeeze_31, primals_66);  primals_66 = None
        unsqueeze_677 = torch.ops.aten.unsqueeze.default(mul_765, 0);  mul_765 = None
        unsqueeze_678 = torch.ops.aten.unsqueeze.default(unsqueeze_677, 2);  unsqueeze_677 = None
        unsqueeze_679 = torch.ops.aten.unsqueeze.default(unsqueeze_678, 3);  unsqueeze_678 = None
        mul_766 = torch.ops.aten.mul.Tensor(sub_186, unsqueeze_676);  sub_186 = unsqueeze_676 = None
        sub_188 = torch.ops.aten.sub.Tensor(where_60, mul_766);  where_60 = mul_766 = None
        sub_189 = torch.ops.aten.sub.Tensor(sub_188, unsqueeze_673);  sub_188 = unsqueeze_673 = None
        mul_767 = torch.ops.aten.mul.Tensor(sub_189, unsqueeze_679);  sub_189 = unsqueeze_679 = None
        mul_768 = torch.ops.aten.mul.Tensor(sum_146, squeeze_31);  sum_146 = squeeze_31 = None
        convolution_backward_35 = torch.ops.aten.convolution_backward.default(mul_767, relu_5, primals_62, [0], [2, 2], [2, 2], [1, 1], False, [0, 0], 72, [True, True, False]);  mul_767 = primals_62 = None
        getitem_197 = convolution_backward_35[0]
        getitem_198 = convolution_backward_35[1];  convolution_backward_35 = None
        le_33 = torch.ops.aten.le.Scalar(relu_5, 0);  relu_5 = None
        where_61 = torch.ops.aten.where.self(le_33, full_default, getitem_197);  le_33 = getitem_197 = None
        sum_147 = torch.ops.aten.sum.dim_IntList(where_61, [0, 2, 3])
        sub_190 = torch.ops.aten.sub.Tensor(convolution_9, unsqueeze_682);  convolution_9 = unsqueeze_682 = None
        mul_769 = torch.ops.aten.mul.Tensor(where_61, sub_190)
        sum_148 = torch.ops.aten.sum.dim_IntList(mul_769, [0, 2, 3]);  mul_769 = None
        mul_770 = torch.ops.aten.mul.Tensor(sum_147, 0.00015943877551020407)
        unsqueeze_683 = torch.ops.aten.unsqueeze.default(mul_770, 0);  mul_770 = None
        unsqueeze_684 = torch.ops.aten.unsqueeze.default(unsqueeze_683, 2);  unsqueeze_683 = None
        unsqueeze_685 = torch.ops.aten.unsqueeze.default(unsqueeze_684, 3);  unsqueeze_684 = None
        mul_771 = torch.ops.aten.mul.Tensor(sum_148, 0.00015943877551020407)
        mul_772 = torch.ops.aten.mul.Tensor(squeeze_28, squeeze_28)
        mul_773 = torch.ops.aten.mul.Tensor(mul_771, mul_772);  mul_771 = mul_772 = None
        unsqueeze_686 = torch.ops.aten.unsqueeze.default(mul_773, 0);  mul_773 = None
        unsqueeze_687 = torch.ops.aten.unsqueeze.default(unsqueeze_686, 2);  unsqueeze_686 = None
        unsqueeze_688 = torch.ops.aten.unsqueeze.default(unsqueeze_687, 3);  unsqueeze_687 = None
        mul_774 = torch.ops.aten.mul.Tensor(squeeze_28, primals_60);  primals_60 = None
        unsqueeze_689 = torch.ops.aten.unsqueeze.default(mul_774, 0);  mul_774 = None
        unsqueeze_690 = torch.ops.aten.unsqueeze.default(unsqueeze_689, 2);  unsqueeze_689 = None
        unsqueeze_691 = torch.ops.aten.unsqueeze.default(unsqueeze_690, 3);  unsqueeze_690 = None
        mul_775 = torch.ops.aten.mul.Tensor(sub_190, unsqueeze_688);  sub_190 = unsqueeze_688 = None
        sub_192 = torch.ops.aten.sub.Tensor(where_61, mul_775);  where_61 = mul_775 = None
        sub_193 = torch.ops.aten.sub.Tensor(sub_192, unsqueeze_685);  sub_192 = unsqueeze_685 = None
        mul_776 = torch.ops.aten.mul.Tensor(sub_193, unsqueeze_691);  sub_193 = unsqueeze_691 = None
        mul_777 = torch.ops.aten.mul.Tensor(sum_148, squeeze_28);  sum_148 = squeeze_28 = None
        convolution_backward_36 = torch.ops.aten.convolution_backward.default(mul_776, add_47, primals_56, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_776 = add_47 = primals_56 = None
        getitem_200 = convolution_backward_36[0]
        getitem_201 = convolution_backward_36[1];  convolution_backward_36 = None
        sum_149 = torch.ops.aten.sum.dim_IntList(getitem_200, [0, 2, 3])
        sub_194 = torch.ops.aten.sub.Tensor(convolution_8, unsqueeze_694);  convolution_8 = unsqueeze_694 = None
        mul_778 = torch.ops.aten.mul.Tensor(getitem_200, sub_194)
        sum_150 = torch.ops.aten.sum.dim_IntList(mul_778, [0, 2, 3]);  mul_778 = None
        mul_779 = torch.ops.aten.mul.Tensor(sum_149, 0.00015943877551020407)
        unsqueeze_695 = torch.ops.aten.unsqueeze.default(mul_779, 0);  mul_779 = None
        unsqueeze_696 = torch.ops.aten.unsqueeze.default(unsqueeze_695, 2);  unsqueeze_695 = None
        unsqueeze_697 = torch.ops.aten.unsqueeze.default(unsqueeze_696, 3);  unsqueeze_696 = None
        mul_780 = torch.ops.aten.mul.Tensor(sum_150, 0.00015943877551020407)
        mul_781 = torch.ops.aten.mul.Tensor(squeeze_25, squeeze_25)
        mul_782 = torch.ops.aten.mul.Tensor(mul_780, mul_781);  mul_780 = mul_781 = None
        unsqueeze_698 = torch.ops.aten.unsqueeze.default(mul_782, 0);  mul_782 = None
        unsqueeze_699 = torch.ops.aten.unsqueeze.default(unsqueeze_698, 2);  unsqueeze_698 = None
        unsqueeze_700 = torch.ops.aten.unsqueeze.default(unsqueeze_699, 3);  unsqueeze_699 = None
        mul_783 = torch.ops.aten.mul.Tensor(squeeze_25, primals_54);  primals_54 = None
        unsqueeze_701 = torch.ops.aten.unsqueeze.default(mul_783, 0);  mul_783 = None
        unsqueeze_702 = torch.ops.aten.unsqueeze.default(unsqueeze_701, 2);  unsqueeze_701 = None
        unsqueeze_703 = torch.ops.aten.unsqueeze.default(unsqueeze_702, 3);  unsqueeze_702 = None
        mul_784 = torch.ops.aten.mul.Tensor(sub_194, unsqueeze_700);  sub_194 = unsqueeze_700 = None
        sub_196 = torch.ops.aten.sub.Tensor(getitem_200, mul_784);  mul_784 = None
        sub_197 = torch.ops.aten.sub.Tensor(sub_196, unsqueeze_697);  sub_196 = unsqueeze_697 = None
        mul_785 = torch.ops.aten.mul.Tensor(sub_197, unsqueeze_703);  sub_197 = unsqueeze_703 = None
        mul_786 = torch.ops.aten.mul.Tensor(sum_150, squeeze_25);  sum_150 = squeeze_25 = None
        convolution_backward_37 = torch.ops.aten.convolution_backward.default(mul_785, relu_4, primals_50, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_785 = primals_50 = None
        getitem_203 = convolution_backward_37[0]
        getitem_204 = convolution_backward_37[1];  convolution_backward_37 = None
        le_34 = torch.ops.aten.le.Scalar(relu_4, 0);  relu_4 = None
        where_62 = torch.ops.aten.where.self(le_34, full_default, getitem_203);  le_34 = getitem_203 = None
        sum_151 = torch.ops.aten.sum.dim_IntList(where_62, [0, 2, 3])
        sub_198 = torch.ops.aten.sub.Tensor(convolution_7, unsqueeze_706);  convolution_7 = unsqueeze_706 = None
        mul_787 = torch.ops.aten.mul.Tensor(where_62, sub_198)
        sum_152 = torch.ops.aten.sum.dim_IntList(mul_787, [0, 2, 3]);  mul_787 = None
        mul_788 = torch.ops.aten.mul.Tensor(sum_151, 0.00015943877551020407)
        unsqueeze_707 = torch.ops.aten.unsqueeze.default(mul_788, 0);  mul_788 = None
        unsqueeze_708 = torch.ops.aten.unsqueeze.default(unsqueeze_707, 2);  unsqueeze_707 = None
        unsqueeze_709 = torch.ops.aten.unsqueeze.default(unsqueeze_708, 3);  unsqueeze_708 = None
        mul_789 = torch.ops.aten.mul.Tensor(sum_152, 0.00015943877551020407)
        mul_790 = torch.ops.aten.mul.Tensor(squeeze_22, squeeze_22)
        mul_791 = torch.ops.aten.mul.Tensor(mul_789, mul_790);  mul_789 = mul_790 = None
        unsqueeze_710 = torch.ops.aten.unsqueeze.default(mul_791, 0);  mul_791 = None
        unsqueeze_711 = torch.ops.aten.unsqueeze.default(unsqueeze_710, 2);  unsqueeze_710 = None
        unsqueeze_712 = torch.ops.aten.unsqueeze.default(unsqueeze_711, 3);  unsqueeze_711 = None
        mul_792 = torch.ops.aten.mul.Tensor(squeeze_22, primals_48);  primals_48 = None
        unsqueeze_713 = torch.ops.aten.unsqueeze.default(mul_792, 0);  mul_792 = None
        unsqueeze_714 = torch.ops.aten.unsqueeze.default(unsqueeze_713, 2);  unsqueeze_713 = None
        unsqueeze_715 = torch.ops.aten.unsqueeze.default(unsqueeze_714, 3);  unsqueeze_714 = None
        mul_793 = torch.ops.aten.mul.Tensor(sub_198, unsqueeze_712);  sub_198 = unsqueeze_712 = None
        sub_200 = torch.ops.aten.sub.Tensor(where_62, mul_793);  where_62 = mul_793 = None
        sub_201 = torch.ops.aten.sub.Tensor(sub_200, unsqueeze_709);  sub_200 = unsqueeze_709 = None
        mul_794 = torch.ops.aten.mul.Tensor(sub_201, unsqueeze_715);  sub_201 = unsqueeze_715 = None
        mul_795 = torch.ops.aten.mul.Tensor(sum_152, squeeze_22);  sum_152 = squeeze_22 = None
        convolution_backward_38 = torch.ops.aten.convolution_backward.default(mul_794, relu_3, primals_44, [0], [1, 1], [1, 1], [1, 1], False, [0, 0], 72, [True, True, False]);  mul_794 = primals_44 = None
        getitem_206 = convolution_backward_38[0]
        getitem_207 = convolution_backward_38[1];  convolution_backward_38 = None
        le_35 = torch.ops.aten.le.Scalar(relu_3, 0);  relu_3 = None
        where_63 = torch.ops.aten.where.self(le_35, full_default, getitem_206);  le_35 = getitem_206 = None
        sum_153 = torch.ops.aten.sum.dim_IntList(where_63, [0, 2, 3])
        sub_202 = torch.ops.aten.sub.Tensor(convolution_6, unsqueeze_718);  convolution_6 = unsqueeze_718 = None
        mul_796 = torch.ops.aten.mul.Tensor(where_63, sub_202)
        sum_154 = torch.ops.aten.sum.dim_IntList(mul_796, [0, 2, 3]);  mul_796 = None
        mul_797 = torch.ops.aten.mul.Tensor(sum_153, 0.00015943877551020407)
        unsqueeze_719 = torch.ops.aten.unsqueeze.default(mul_797, 0);  mul_797 = None
        unsqueeze_720 = torch.ops.aten.unsqueeze.default(unsqueeze_719, 2);  unsqueeze_719 = None
        unsqueeze_721 = torch.ops.aten.unsqueeze.default(unsqueeze_720, 3);  unsqueeze_720 = None
        mul_798 = torch.ops.aten.mul.Tensor(sum_154, 0.00015943877551020407)
        mul_799 = torch.ops.aten.mul.Tensor(squeeze_19, squeeze_19)
        mul_800 = torch.ops.aten.mul.Tensor(mul_798, mul_799);  mul_798 = mul_799 = None
        unsqueeze_722 = torch.ops.aten.unsqueeze.default(mul_800, 0);  mul_800 = None
        unsqueeze_723 = torch.ops.aten.unsqueeze.default(unsqueeze_722, 2);  unsqueeze_722 = None
        unsqueeze_724 = torch.ops.aten.unsqueeze.default(unsqueeze_723, 3);  unsqueeze_723 = None
        mul_801 = torch.ops.aten.mul.Tensor(squeeze_19, primals_42);  primals_42 = None
        unsqueeze_725 = torch.ops.aten.unsqueeze.default(mul_801, 0);  mul_801 = None
        unsqueeze_726 = torch.ops.aten.unsqueeze.default(unsqueeze_725, 2);  unsqueeze_725 = None
        unsqueeze_727 = torch.ops.aten.unsqueeze.default(unsqueeze_726, 3);  unsqueeze_726 = None
        mul_802 = torch.ops.aten.mul.Tensor(sub_202, unsqueeze_724);  sub_202 = unsqueeze_724 = None
        sub_204 = torch.ops.aten.sub.Tensor(where_63, mul_802);  where_63 = mul_802 = None
        sub_205 = torch.ops.aten.sub.Tensor(sub_204, unsqueeze_721);  sub_204 = unsqueeze_721 = None
        mul_803 = torch.ops.aten.mul.Tensor(sub_205, unsqueeze_727);  sub_205 = unsqueeze_727 = None
        mul_804 = torch.ops.aten.mul.Tensor(sum_154, squeeze_19);  sum_154 = squeeze_19 = None
        convolution_backward_39 = torch.ops.aten.convolution_backward.default(mul_803, add_31, primals_38, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_803 = add_31 = primals_38 = None
        getitem_209 = convolution_backward_39[0]
        getitem_210 = convolution_backward_39[1];  convolution_backward_39 = None
        add_321 = torch.ops.aten.add.Tensor(getitem_200, getitem_209);  getitem_200 = getitem_209 = None
        sum_155 = torch.ops.aten.sum.dim_IntList(add_321, [0, 2, 3])
        sub_206 = torch.ops.aten.sub.Tensor(convolution_5, unsqueeze_730);  convolution_5 = unsqueeze_730 = None
        mul_805 = torch.ops.aten.mul.Tensor(add_321, sub_206)
        sum_156 = torch.ops.aten.sum.dim_IntList(mul_805, [0, 2, 3]);  mul_805 = None
        mul_806 = torch.ops.aten.mul.Tensor(sum_155, 0.00015943877551020407)
        unsqueeze_731 = torch.ops.aten.unsqueeze.default(mul_806, 0);  mul_806 = None
        unsqueeze_732 = torch.ops.aten.unsqueeze.default(unsqueeze_731, 2);  unsqueeze_731 = None
        unsqueeze_733 = torch.ops.aten.unsqueeze.default(unsqueeze_732, 3);  unsqueeze_732 = None
        mul_807 = torch.ops.aten.mul.Tensor(sum_156, 0.00015943877551020407)
        mul_808 = torch.ops.aten.mul.Tensor(squeeze_16, squeeze_16)
        mul_809 = torch.ops.aten.mul.Tensor(mul_807, mul_808);  mul_807 = mul_808 = None
        unsqueeze_734 = torch.ops.aten.unsqueeze.default(mul_809, 0);  mul_809 = None
        unsqueeze_735 = torch.ops.aten.unsqueeze.default(unsqueeze_734, 2);  unsqueeze_734 = None
        unsqueeze_736 = torch.ops.aten.unsqueeze.default(unsqueeze_735, 3);  unsqueeze_735 = None
        mul_810 = torch.ops.aten.mul.Tensor(squeeze_16, primals_36);  primals_36 = None
        unsqueeze_737 = torch.ops.aten.unsqueeze.default(mul_810, 0);  mul_810 = None
        unsqueeze_738 = torch.ops.aten.unsqueeze.default(unsqueeze_737, 2);  unsqueeze_737 = None
        unsqueeze_739 = torch.ops.aten.unsqueeze.default(unsqueeze_738, 3);  unsqueeze_738 = None
        mul_811 = torch.ops.aten.mul.Tensor(sub_206, unsqueeze_736);  sub_206 = unsqueeze_736 = None
        sub_208 = torch.ops.aten.sub.Tensor(add_321, mul_811);  add_321 = mul_811 = None
        sub_209 = torch.ops.aten.sub.Tensor(sub_208, unsqueeze_733);  sub_208 = unsqueeze_733 = None
        mul_812 = torch.ops.aten.mul.Tensor(sub_209, unsqueeze_739);  sub_209 = unsqueeze_739 = None
        mul_813 = torch.ops.aten.mul.Tensor(sum_156, squeeze_16);  sum_156 = squeeze_16 = None
        convolution_backward_40 = torch.ops.aten.convolution_backward.default(mul_812, relu_2, primals_32, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_812 = primals_32 = None
        getitem_212 = convolution_backward_40[0]
        getitem_213 = convolution_backward_40[1];  convolution_backward_40 = None
        le_36 = torch.ops.aten.le.Scalar(relu_2, 0);  relu_2 = None
        where_64 = torch.ops.aten.where.self(le_36, full_default, getitem_212);  le_36 = getitem_212 = None
        sum_157 = torch.ops.aten.sum.dim_IntList(where_64, [0, 2, 3])
        sub_210 = torch.ops.aten.sub.Tensor(convolution_4, unsqueeze_742);  convolution_4 = unsqueeze_742 = None
        mul_814 = torch.ops.aten.mul.Tensor(where_64, sub_210)
        sum_158 = torch.ops.aten.sum.dim_IntList(mul_814, [0, 2, 3]);  mul_814 = None
        mul_815 = torch.ops.aten.mul.Tensor(sum_157, 0.00015943877551020407)
        unsqueeze_743 = torch.ops.aten.unsqueeze.default(mul_815, 0);  mul_815 = None
        unsqueeze_744 = torch.ops.aten.unsqueeze.default(unsqueeze_743, 2);  unsqueeze_743 = None
        unsqueeze_745 = torch.ops.aten.unsqueeze.default(unsqueeze_744, 3);  unsqueeze_744 = None
        mul_816 = torch.ops.aten.mul.Tensor(sum_158, 0.00015943877551020407)
        mul_817 = torch.ops.aten.mul.Tensor(squeeze_13, squeeze_13)
        mul_818 = torch.ops.aten.mul.Tensor(mul_816, mul_817);  mul_816 = mul_817 = None
        unsqueeze_746 = torch.ops.aten.unsqueeze.default(mul_818, 0);  mul_818 = None
        unsqueeze_747 = torch.ops.aten.unsqueeze.default(unsqueeze_746, 2);  unsqueeze_746 = None
        unsqueeze_748 = torch.ops.aten.unsqueeze.default(unsqueeze_747, 3);  unsqueeze_747 = None
        mul_819 = torch.ops.aten.mul.Tensor(squeeze_13, primals_30);  primals_30 = None
        unsqueeze_749 = torch.ops.aten.unsqueeze.default(mul_819, 0);  mul_819 = None
        unsqueeze_750 = torch.ops.aten.unsqueeze.default(unsqueeze_749, 2);  unsqueeze_749 = None
        unsqueeze_751 = torch.ops.aten.unsqueeze.default(unsqueeze_750, 3);  unsqueeze_750 = None
        mul_820 = torch.ops.aten.mul.Tensor(sub_210, unsqueeze_748);  sub_210 = unsqueeze_748 = None
        sub_212 = torch.ops.aten.sub.Tensor(where_64, mul_820);  where_64 = mul_820 = None
        sub_213 = torch.ops.aten.sub.Tensor(sub_212, unsqueeze_745);  sub_212 = unsqueeze_745 = None
        mul_821 = torch.ops.aten.mul.Tensor(sub_213, unsqueeze_751);  sub_213 = unsqueeze_751 = None
        mul_822 = torch.ops.aten.mul.Tensor(sum_158, squeeze_13);  sum_158 = squeeze_13 = None
        convolution_backward_41 = torch.ops.aten.convolution_backward.default(mul_821, relu_1, primals_26, [0], [2, 2], [1, 1], [1, 1], False, [0, 0], 64, [True, True, False]);  mul_821 = primals_26 = None
        getitem_215 = convolution_backward_41[0]
        getitem_216 = convolution_backward_41[1];  convolution_backward_41 = None
        le_37 = torch.ops.aten.le.Scalar(relu_1, 0);  relu_1 = None
        where_65 = torch.ops.aten.where.self(le_37, full_default, getitem_215);  le_37 = getitem_215 = None
        sum_159 = torch.ops.aten.sum.dim_IntList(where_65, [0, 2, 3])
        sub_214 = torch.ops.aten.sub.Tensor(convolution_3, unsqueeze_754);  convolution_3 = unsqueeze_754 = None
        mul_823 = torch.ops.aten.mul.Tensor(where_65, sub_214)
        sum_160 = torch.ops.aten.sum.dim_IntList(mul_823, [0, 2, 3]);  mul_823 = None
        mul_824 = torch.ops.aten.mul.Tensor(sum_159, 3.985969387755102e-05)
        unsqueeze_755 = torch.ops.aten.unsqueeze.default(mul_824, 0);  mul_824 = None
        unsqueeze_756 = torch.ops.aten.unsqueeze.default(unsqueeze_755, 2);  unsqueeze_755 = None
        unsqueeze_757 = torch.ops.aten.unsqueeze.default(unsqueeze_756, 3);  unsqueeze_756 = None
        mul_825 = torch.ops.aten.mul.Tensor(sum_160, 3.985969387755102e-05)
        mul_826 = torch.ops.aten.mul.Tensor(squeeze_10, squeeze_10)
        mul_827 = torch.ops.aten.mul.Tensor(mul_825, mul_826);  mul_825 = mul_826 = None
        unsqueeze_758 = torch.ops.aten.unsqueeze.default(mul_827, 0);  mul_827 = None
        unsqueeze_759 = torch.ops.aten.unsqueeze.default(unsqueeze_758, 2);  unsqueeze_758 = None
        unsqueeze_760 = torch.ops.aten.unsqueeze.default(unsqueeze_759, 3);  unsqueeze_759 = None
        mul_828 = torch.ops.aten.mul.Tensor(squeeze_10, primals_24);  primals_24 = None
        unsqueeze_761 = torch.ops.aten.unsqueeze.default(mul_828, 0);  mul_828 = None
        unsqueeze_762 = torch.ops.aten.unsqueeze.default(unsqueeze_761, 2);  unsqueeze_761 = None
        unsqueeze_763 = torch.ops.aten.unsqueeze.default(unsqueeze_762, 3);  unsqueeze_762 = None
        mul_829 = torch.ops.aten.mul.Tensor(sub_214, unsqueeze_760);  sub_214 = unsqueeze_760 = None
        sub_216 = torch.ops.aten.sub.Tensor(where_65, mul_829);  where_65 = mul_829 = None
        sub_217 = torch.ops.aten.sub.Tensor(sub_216, unsqueeze_757);  sub_216 = unsqueeze_757 = None
        mul_830 = torch.ops.aten.mul.Tensor(sub_217, unsqueeze_763);  sub_217 = unsqueeze_763 = None
        mul_831 = torch.ops.aten.mul.Tensor(sum_160, squeeze_10);  sum_160 = squeeze_10 = None
        convolution_backward_42 = torch.ops.aten.convolution_backward.default(mul_830, add_16, primals_20, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_830 = add_16 = primals_20 = None
        getitem_218 = convolution_backward_42[0]
        getitem_219 = convolution_backward_42[1];  convolution_backward_42 = None
        sum_161 = torch.ops.aten.sum.dim_IntList(getitem_218, [0, 2, 3])
        sub_218 = torch.ops.aten.sub.Tensor(convolution_2, unsqueeze_766);  convolution_2 = unsqueeze_766 = None
        mul_832 = torch.ops.aten.mul.Tensor(getitem_218, sub_218)
        sum_162 = torch.ops.aten.sum.dim_IntList(mul_832, [0, 2, 3]);  mul_832 = None
        mul_833 = torch.ops.aten.mul.Tensor(sum_161, 3.985969387755102e-05)
        unsqueeze_767 = torch.ops.aten.unsqueeze.default(mul_833, 0);  mul_833 = None
        unsqueeze_768 = torch.ops.aten.unsqueeze.default(unsqueeze_767, 2);  unsqueeze_767 = None
        unsqueeze_769 = torch.ops.aten.unsqueeze.default(unsqueeze_768, 3);  unsqueeze_768 = None
        mul_834 = torch.ops.aten.mul.Tensor(sum_162, 3.985969387755102e-05)
        mul_835 = torch.ops.aten.mul.Tensor(squeeze_7, squeeze_7)
        mul_836 = torch.ops.aten.mul.Tensor(mul_834, mul_835);  mul_834 = mul_835 = None
        unsqueeze_770 = torch.ops.aten.unsqueeze.default(mul_836, 0);  mul_836 = None
        unsqueeze_771 = torch.ops.aten.unsqueeze.default(unsqueeze_770, 2);  unsqueeze_770 = None
        unsqueeze_772 = torch.ops.aten.unsqueeze.default(unsqueeze_771, 3);  unsqueeze_771 = None
        mul_837 = torch.ops.aten.mul.Tensor(squeeze_7, primals_18);  primals_18 = None
        unsqueeze_773 = torch.ops.aten.unsqueeze.default(mul_837, 0);  mul_837 = None
        unsqueeze_774 = torch.ops.aten.unsqueeze.default(unsqueeze_773, 2);  unsqueeze_773 = None
        unsqueeze_775 = torch.ops.aten.unsqueeze.default(unsqueeze_774, 3);  unsqueeze_774 = None
        mul_838 = torch.ops.aten.mul.Tensor(sub_218, unsqueeze_772);  sub_218 = unsqueeze_772 = None
        sub_220 = torch.ops.aten.sub.Tensor(getitem_218, mul_838);  mul_838 = None
        sub_221 = torch.ops.aten.sub.Tensor(sub_220, unsqueeze_769);  sub_220 = unsqueeze_769 = None
        mul_839 = torch.ops.aten.mul.Tensor(sub_221, unsqueeze_775);  sub_221 = unsqueeze_775 = None
        mul_840 = torch.ops.aten.mul.Tensor(sum_162, squeeze_7);  sum_162 = squeeze_7 = None
        convolution_backward_43 = torch.ops.aten.convolution_backward.default(mul_839, relu, primals_14, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_839 = primals_14 = None
        getitem_221 = convolution_backward_43[0]
        getitem_222 = convolution_backward_43[1];  convolution_backward_43 = None
        le_38 = torch.ops.aten.le.Scalar(relu, 0);  relu = None
        where_66 = torch.ops.aten.where.self(le_38, full_default, getitem_221);  le_38 = getitem_221 = None
        sum_163 = torch.ops.aten.sum.dim_IntList(where_66, [0, 2, 3])
        sub_222 = torch.ops.aten.sub.Tensor(convolution_1, unsqueeze_778);  convolution_1 = unsqueeze_778 = None
        mul_841 = torch.ops.aten.mul.Tensor(where_66, sub_222)
        sum_164 = torch.ops.aten.sum.dim_IntList(mul_841, [0, 2, 3]);  mul_841 = None
        mul_842 = torch.ops.aten.mul.Tensor(sum_163, 3.985969387755102e-05)
        unsqueeze_779 = torch.ops.aten.unsqueeze.default(mul_842, 0);  mul_842 = None
        unsqueeze_780 = torch.ops.aten.unsqueeze.default(unsqueeze_779, 2);  unsqueeze_779 = None
        unsqueeze_781 = torch.ops.aten.unsqueeze.default(unsqueeze_780, 3);  unsqueeze_780 = None
        mul_843 = torch.ops.aten.mul.Tensor(sum_164, 3.985969387755102e-05)
        mul_844 = torch.ops.aten.mul.Tensor(squeeze_4, squeeze_4)
        mul_845 = torch.ops.aten.mul.Tensor(mul_843, mul_844);  mul_843 = mul_844 = None
        unsqueeze_782 = torch.ops.aten.unsqueeze.default(mul_845, 0);  mul_845 = None
        unsqueeze_783 = torch.ops.aten.unsqueeze.default(unsqueeze_782, 2);  unsqueeze_782 = None
        unsqueeze_784 = torch.ops.aten.unsqueeze.default(unsqueeze_783, 3);  unsqueeze_783 = None
        mul_846 = torch.ops.aten.mul.Tensor(squeeze_4, primals_12);  primals_12 = None
        unsqueeze_785 = torch.ops.aten.unsqueeze.default(mul_846, 0);  mul_846 = None
        unsqueeze_786 = torch.ops.aten.unsqueeze.default(unsqueeze_785, 2);  unsqueeze_785 = None
        unsqueeze_787 = torch.ops.aten.unsqueeze.default(unsqueeze_786, 3);  unsqueeze_786 = None
        mul_847 = torch.ops.aten.mul.Tensor(sub_222, unsqueeze_784);  sub_222 = unsqueeze_784 = None
        sub_224 = torch.ops.aten.sub.Tensor(where_66, mul_847);  where_66 = mul_847 = None
        sub_225 = torch.ops.aten.sub.Tensor(sub_224, unsqueeze_781);  sub_224 = unsqueeze_781 = None
        mul_848 = torch.ops.aten.mul.Tensor(sub_225, unsqueeze_787);  sub_225 = unsqueeze_787 = None
        mul_849 = torch.ops.aten.mul.Tensor(sum_164, squeeze_4);  sum_164 = squeeze_4 = None
        convolution_backward_44 = torch.ops.aten.convolution_backward.default(mul_848, div, primals_8, [0], [1, 1], [1, 1], [1, 1], False, [0, 0], 16, [True, True, False]);  mul_848 = div = primals_8 = None
        getitem_224 = convolution_backward_44[0]
        getitem_225 = convolution_backward_44[1];  convolution_backward_44 = None
        add_322 = torch.ops.aten.add.Tensor(getitem_218, getitem_224);  getitem_218 = getitem_224 = None
        sub = torch.ops.aten.sub.Tensor(convolution, getitem_1)
        mul = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = None
        unsqueeze = torch.ops.aten.unsqueeze.default(primals_6, -1)
        unsqueeze_1 = torch.ops.aten.unsqueeze.default(unsqueeze, -1);  unsqueeze = None
        mul_6 = torch.ops.aten.mul.Tensor(mul, unsqueeze_1);  mul = unsqueeze_1 = None
        unsqueeze_2 = torch.ops.aten.unsqueeze.default(primals_7, -1);  primals_7 = None
        unsqueeze_3 = torch.ops.aten.unsqueeze.default(unsqueeze_2, -1);  unsqueeze_2 = None
        add_4 = torch.ops.aten.add.Tensor(mul_6, unsqueeze_3);  mul_6 = unsqueeze_3 = None
        le_39 = torch.ops.aten.le.Scalar(add_4, -3)
        lt_29 = torch.ops.aten.lt.Scalar(add_4, 3)
        div_59 = torch.ops.aten.div.Tensor(add_4, 3);  add_4 = None
        add_323 = torch.ops.aten.add.Tensor(div_59, 0.5);  div_59 = None
        mul_850 = torch.ops.aten.mul.Tensor(add_322, add_323);  add_323 = None
        where_67 = torch.ops.aten.where.self(lt_29, mul_850, add_322);  lt_29 = mul_850 = add_322 = None
        where_68 = torch.ops.aten.where.self(le_39, full_default, where_67);  le_39 = full_default = where_67 = None
        squeeze = torch.ops.aten.squeeze.dims(getitem_1, [0, 2, 3]);  getitem_1 = None
        unsqueeze_788 = torch.ops.aten.unsqueeze.default(squeeze, 0);  squeeze = None
        unsqueeze_789 = torch.ops.aten.unsqueeze.default(unsqueeze_788, 2);  unsqueeze_788 = None
        unsqueeze_790 = torch.ops.aten.unsqueeze.default(unsqueeze_789, 3);  unsqueeze_789 = None
        sum_165 = torch.ops.aten.sum.dim_IntList(where_68, [0, 2, 3])
        sub_226 = torch.ops.aten.sub.Tensor(convolution, unsqueeze_790);  convolution = unsqueeze_790 = None
        mul_851 = torch.ops.aten.mul.Tensor(where_68, sub_226)
        sum_166 = torch.ops.aten.sum.dim_IntList(mul_851, [0, 2, 3]);  mul_851 = None
        mul_852 = torch.ops.aten.mul.Tensor(sum_165, 3.985969387755102e-05)
        unsqueeze_791 = torch.ops.aten.unsqueeze.default(mul_852, 0);  mul_852 = None
        unsqueeze_792 = torch.ops.aten.unsqueeze.default(unsqueeze_791, 2);  unsqueeze_791 = None
        unsqueeze_793 = torch.ops.aten.unsqueeze.default(unsqueeze_792, 3);  unsqueeze_792 = None
        mul_853 = torch.ops.aten.mul.Tensor(sum_166, 3.985969387755102e-05)
        squeeze_1 = torch.ops.aten.squeeze.dims(rsqrt, [0, 2, 3]);  rsqrt = None
        mul_854 = torch.ops.aten.mul.Tensor(squeeze_1, squeeze_1)
        mul_855 = torch.ops.aten.mul.Tensor(mul_853, mul_854);  mul_853 = mul_854 = None
        unsqueeze_794 = torch.ops.aten.unsqueeze.default(mul_855, 0);  mul_855 = None
        unsqueeze_795 = torch.ops.aten.unsqueeze.default(unsqueeze_794, 2);  unsqueeze_794 = None
        unsqueeze_796 = torch.ops.aten.unsqueeze.default(unsqueeze_795, 3);  unsqueeze_795 = None
        mul_856 = torch.ops.aten.mul.Tensor(squeeze_1, primals_6);  primals_6 = None
        unsqueeze_797 = torch.ops.aten.unsqueeze.default(mul_856, 0);  mul_856 = None
        unsqueeze_798 = torch.ops.aten.unsqueeze.default(unsqueeze_797, 2);  unsqueeze_797 = None
        unsqueeze_799 = torch.ops.aten.unsqueeze.default(unsqueeze_798, 3);  unsqueeze_798 = None
        mul_857 = torch.ops.aten.mul.Tensor(sub_226, unsqueeze_796);  sub_226 = unsqueeze_796 = None
        sub_228 = torch.ops.aten.sub.Tensor(where_68, mul_857);  where_68 = mul_857 = None
        sub_229 = torch.ops.aten.sub.Tensor(sub_228, unsqueeze_793);  sub_228 = unsqueeze_793 = None
        mul_858 = torch.ops.aten.mul.Tensor(sub_229, unsqueeze_799);  sub_229 = unsqueeze_799 = None
        mul_859 = torch.ops.aten.mul.Tensor(sum_166, squeeze_1);  sum_166 = squeeze_1 = None
        convolution_backward_45 = torch.ops.aten.convolution_backward.default(mul_858, primals_2, primals_1, [0], [2, 2], [1, 1], [1, 1], False, [0, 0], 1, [False, True, False]);  mul_858 = primals_2 = primals_1 = None
        getitem_228 = convolution_backward_45[1];  convolution_backward_45 = None
        return (getitem_228, None, None, None, None, mul_859, sum_165, getitem_225, None, None, None, mul_849, sum_163, getitem_222, None, None, None, mul_840, sum_161, getitem_219, None, None, None, mul_831, sum_159, getitem_216, None, None, None, mul_822, sum_157, getitem_213, None, None, None, mul_813, sum_155, getitem_210, None, None, None, mul_804, sum_153, getitem_207, None, None, None, mul_795, sum_151, getitem_204, None, None, None, mul_786, sum_149, getitem_201, None, None, None, mul_777, sum_147, getitem_198, None, None, None, mul_768, sum_145, view_98, view_96, view_94, view_92, getitem_195, None, None, None, mul_752, sum_136, getitem_192, None, None, None, mul_743, sum_134, getitem_189, None, None, None, mul_734, sum_132, view_90, view_88, view_86, view_84, getitem_186, None, None, None, mul_718, sum_123, getitem_183, None, None, None, mul_709, sum_121, getitem_180, None, None, None, mul_700, sum_119, view_82, view_80, view_78, view_76, getitem_177, None, None, None, mul_684, sum_110, getitem_174, None, None, None, mul_675, sum_108, getitem_171, None, None, None, mul_665, sum_106, getitem_168, None, None, None, mul_655, sum_104, getitem_165, None, None, None, mul_646, sum_102, getitem_162, None, None, None, mul_636, sum_100, getitem_159, None, None, None, mul_626, sum_98, getitem_156, None, None, None, mul_617, sum_96, getitem_153, None, None, None, mul_607, sum_94, getitem_150, None, None, None, mul_597, sum_92, getitem_147, None, None, None, mul_588, sum_90, getitem_144, None, None, None, mul_578, sum_88, getitem_141, None, None, None, mul_568, sum_86, getitem_138, None, None, None, mul_559, sum_84, getitem_135, None, None, None, mul_549, sum_82, view_74, view_72, view_70, view_68, getitem_132, None, None, None, mul_532, sum_73, getitem_129, None, None, None, mul_523, sum_71, getitem_126, None, None, None, mul_513, sum_69, view_66, view_64, view_62, view_60, getitem_123, None, None, None, mul_496, sum_60, getitem_120, None, None, None, mul_487, sum_58, getitem_117, None, None, None, mul_477, sum_56, view_58, view_56, view_54, view_52, getitem_114, None, None, None, mul_460, sum_47, getitem_111, None, None, None, mul_451, sum_45, getitem_108, None, None, None, mul_441, sum_43, view_50, view_48, view_46, view_44, getitem_105, None, None, None, mul_424, sum_34, getitem_102, None, None, None, mul_415, sum_32, getitem_99, None, None, None, mul_405, sum_30, view_42, view_40, view_38, view_36, getitem_96, None, None, None, mul_388, sum_21, getitem_93, None, None, None, mul_379, sum_19, mm_3, view_34, mm_1, view_33)

def load_args(reader):
    buf0 = reader.storage(None, 1728, device=device(type='cuda', index=0))
    reader.tensor(buf0, (16, 3, 3, 3), (27, 1, 9, 3), is_leaf=True)  # primals_1
    buf1 = reader.storage(None, 1204224, device=device(type='cuda', index=0))
    reader.tensor(buf1, (2, 3, 224, 224), (150528, 1, 672, 3), is_leaf=True)  # primals_2
    buf2 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf2, (16,), is_leaf=True)  # primals_6
    buf3 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf3, (16,), is_leaf=True)  # primals_7
    buf4 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf4, (16, 1, 3, 3), is_leaf=True)  # primals_8
    buf5 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf5, (16,), is_leaf=True)  # primals_12
    buf6 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf6, (16, 16, 1, 1), is_leaf=True)  # primals_14
    buf7 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf7, (16,), is_leaf=True)  # primals_18
    buf8 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf8, (64, 16, 1, 1), is_leaf=True)  # primals_20
    buf9 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf9, (64,), is_leaf=True)  # primals_24
    buf10 = reader.storage(None, 2304, device=device(type='cuda', index=0))
    reader.tensor(buf10, (64, 1, 3, 3), is_leaf=True)  # primals_26
    buf11 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf11, (64,), is_leaf=True)  # primals_30
    buf12 = reader.storage(None, 6144, device=device(type='cuda', index=0))
    reader.tensor(buf12, (24, 64, 1, 1), is_leaf=True)  # primals_32
    buf13 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf13, (24,), is_leaf=True)  # primals_36
    buf14 = reader.storage(None, 6912, device=device(type='cuda', index=0))
    reader.tensor(buf14, (72, 24, 1, 1), is_leaf=True)  # primals_38
    buf15 = reader.storage(None, 288, device=device(type='cuda', index=0))
    reader.tensor(buf15, (72,), is_leaf=True)  # primals_42
    buf16 = reader.storage(None, 2592, device=device(type='cuda', index=0))
    reader.tensor(buf16, (72, 1, 3, 3), is_leaf=True)  # primals_44
    buf17 = reader.storage(None, 288, device=device(type='cuda', index=0))
    reader.tensor(buf17, (72,), is_leaf=True)  # primals_48
    buf18 = reader.storage(None, 6912, device=device(type='cuda', index=0))
    reader.tensor(buf18, (24, 72, 1, 1), is_leaf=True)  # primals_50
    buf19 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf19, (24,), is_leaf=True)  # primals_54
    buf20 = reader.storage(None, 6912, device=device(type='cuda', index=0))
    reader.tensor(buf20, (72, 24, 1, 1), is_leaf=True)  # primals_56
    buf21 = reader.storage(None, 288, device=device(type='cuda', index=0))
    reader.tensor(buf21, (72,), is_leaf=True)  # primals_60
    buf22 = reader.storage(None, 7200, device=device(type='cuda', index=0))
    reader.tensor(buf22, (72, 1, 5, 5), is_leaf=True)  # primals_62
    buf23 = reader.storage(None, 288, device=device(type='cuda', index=0))
    reader.tensor(buf23, (72,), is_leaf=True)  # primals_66
    buf24 = reader.storage(None, 288, device=device(type='cuda', index=0))
    reader.tensor(buf24, (72,), is_leaf=True)  # primals_67
    buf25 = reader.storage(None, 6912, device=device(type='cuda', index=0))
    reader.tensor(buf25, (24, 72, 1, 1), is_leaf=True)  # primals_68
    buf26 = reader.storage(None, 6912, device=device(type='cuda', index=0))
    reader.tensor(buf26, (72, 24, 1, 1), is_leaf=True)  # primals_70
    buf27 = reader.storage(None, 11520, device=device(type='cuda', index=0))
    reader.tensor(buf27, (40, 72, 1, 1), is_leaf=True)  # primals_72
    buf28 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf28, (40,), is_leaf=True)  # primals_76
    buf29 = reader.storage(None, 19200, device=device(type='cuda', index=0))
    reader.tensor(buf29, (120, 40, 1, 1), is_leaf=True)  # primals_78
    buf30 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf30, (120,), is_leaf=True)  # primals_82
    buf31 = reader.storage(None, 12000, device=device(type='cuda', index=0))
    reader.tensor(buf31, (120, 1, 5, 5), is_leaf=True)  # primals_84
    buf32 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf32, (120,), is_leaf=True)  # primals_88
    buf33 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf33, (120,), is_leaf=True)  # primals_89
    buf34 = reader.storage(None, 15360, device=device(type='cuda', index=0))
    reader.tensor(buf34, (32, 120, 1, 1), is_leaf=True)  # primals_90
    buf35 = reader.storage(None, 15360, device=device(type='cuda', index=0))
    reader.tensor(buf35, (120, 32, 1, 1), is_leaf=True)  # primals_92
    buf36 = reader.storage(None, 19200, device=device(type='cuda', index=0))
    reader.tensor(buf36, (40, 120, 1, 1), is_leaf=True)  # primals_94
    buf37 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf37, (40,), is_leaf=True)  # primals_98
    buf38 = reader.storage(None, 19200, device=device(type='cuda', index=0))
    reader.tensor(buf38, (120, 40, 1, 1), is_leaf=True)  # primals_100
    buf39 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf39, (120,), is_leaf=True)  # primals_104
    buf40 = reader.storage(None, 12000, device=device(type='cuda', index=0))
    reader.tensor(buf40, (120, 1, 5, 5), is_leaf=True)  # primals_106
    buf41 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf41, (120,), is_leaf=True)  # primals_110
    buf42 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf42, (120,), is_leaf=True)  # primals_111
    buf43 = reader.storage(None, 15360, device=device(type='cuda', index=0))
    reader.tensor(buf43, (32, 120, 1, 1), is_leaf=True)  # primals_112
    buf44 = reader.storage(None, 15360, device=device(type='cuda', index=0))
    reader.tensor(buf44, (120, 32, 1, 1), is_leaf=True)  # primals_114
    buf45 = reader.storage(None, 19200, device=device(type='cuda', index=0))
    reader.tensor(buf45, (40, 120, 1, 1), is_leaf=True)  # primals_116
    buf46 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf46, (40,), is_leaf=True)  # primals_120
    buf47 = reader.storage(None, 38400, device=device(type='cuda', index=0))
    reader.tensor(buf47, (240, 40, 1, 1), is_leaf=True)  # primals_122
    buf48 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf48, (240,), is_leaf=True)  # primals_126
    buf49 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf49, (240,), is_leaf=True)  # primals_127
    buf50 = reader.storage(None, 8640, device=device(type='cuda', index=0))
    reader.tensor(buf50, (240, 1, 3, 3), is_leaf=True)  # primals_128
    buf51 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf51, (240,), is_leaf=True)  # primals_132
    buf52 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf52, (240,), is_leaf=True)  # primals_133
    buf53 = reader.storage(None, 76800, device=device(type='cuda', index=0))
    reader.tensor(buf53, (80, 240, 1, 1), is_leaf=True)  # primals_134
    buf54 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf54, (80,), is_leaf=True)  # primals_138
    buf55 = reader.storage(None, 64000, device=device(type='cuda', index=0))
    reader.tensor(buf55, (200, 80, 1, 1), is_leaf=True)  # primals_140
    buf56 = reader.storage(None, 800, device=device(type='cuda', index=0))
    reader.tensor(buf56, (200,), is_leaf=True)  # primals_144
    buf57 = reader.storage(None, 800, device=device(type='cuda', index=0))
    reader.tensor(buf57, (200,), is_leaf=True)  # primals_145
    buf58 = reader.storage(None, 7200, device=device(type='cuda', index=0))
    reader.tensor(buf58, (200, 1, 3, 3), is_leaf=True)  # primals_146
    buf59 = reader.storage(None, 800, device=device(type='cuda', index=0))
    reader.tensor(buf59, (200,), is_leaf=True)  # primals_150
    buf60 = reader.storage(None, 800, device=device(type='cuda', index=0))
    reader.tensor(buf60, (200,), is_leaf=True)  # primals_151
    buf61 = reader.storage(None, 64000, device=device(type='cuda', index=0))
    reader.tensor(buf61, (80, 200, 1, 1), is_leaf=True)  # primals_152
    buf62 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf62, (80,), is_leaf=True)  # primals_156
    buf63 = reader.storage(None, 58880, device=device(type='cuda', index=0))
    reader.tensor(buf63, (184, 80, 1, 1), is_leaf=True)  # primals_158
    buf64 = reader.storage(None, 736, device=device(type='cuda', index=0))
    reader.tensor(buf64, (184,), is_leaf=True)  # primals_162
    buf65 = reader.storage(None, 736, device=device(type='cuda', index=0))
    reader.tensor(buf65, (184,), is_leaf=True)  # primals_163
    buf66 = reader.storage(None, 6624, device=device(type='cuda', index=0))
    reader.tensor(buf66, (184, 1, 3, 3), is_leaf=True)  # primals_164
    buf67 = reader.storage(None, 736, device=device(type='cuda', index=0))
    reader.tensor(buf67, (184,), is_leaf=True)  # primals_168
    buf68 = reader.storage(None, 736, device=device(type='cuda', index=0))
    reader.tensor(buf68, (184,), is_leaf=True)  # primals_169
    buf69 = reader.storage(None, 58880, device=device(type='cuda', index=0))
    reader.tensor(buf69, (80, 184, 1, 1), is_leaf=True)  # primals_170
    buf70 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf70, (80,), is_leaf=True)  # primals_174
    buf71 = reader.storage(None, 58880, device=device(type='cuda', index=0))
    reader.tensor(buf71, (184, 80, 1, 1), is_leaf=True)  # primals_176
    buf72 = reader.storage(None, 736, device=device(type='cuda', index=0))
    reader.tensor(buf72, (184,), is_leaf=True)  # primals_180
    buf73 = reader.storage(None, 736, device=device(type='cuda', index=0))
    reader.tensor(buf73, (184,), is_leaf=True)  # primals_181
    buf74 = reader.storage(None, 6624, device=device(type='cuda', index=0))
    reader.tensor(buf74, (184, 1, 3, 3), is_leaf=True)  # primals_182
    buf75 = reader.storage(None, 736, device=device(type='cuda', index=0))
    reader.tensor(buf75, (184,), is_leaf=True)  # primals_186
    buf76 = reader.storage(None, 736, device=device(type='cuda', index=0))
    reader.tensor(buf76, (184,), is_leaf=True)  # primals_187
    buf77 = reader.storage(None, 58880, device=device(type='cuda', index=0))
    reader.tensor(buf77, (80, 184, 1, 1), is_leaf=True)  # primals_188
    buf78 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf78, (80,), is_leaf=True)  # primals_192
    buf79 = reader.storage(None, 153600, device=device(type='cuda', index=0))
    reader.tensor(buf79, (480, 80, 1, 1), is_leaf=True)  # primals_194
    buf80 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf80, (480,), is_leaf=True)  # primals_198
    buf81 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf81, (480,), is_leaf=True)  # primals_199
    buf82 = reader.storage(None, 17280, device=device(type='cuda', index=0))
    reader.tensor(buf82, (480, 1, 3, 3), is_leaf=True)  # primals_200
    buf83 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf83, (480,), is_leaf=True)  # primals_204
    buf84 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf84, (480,), is_leaf=True)  # primals_205
    buf85 = reader.storage(None, 230400, device=device(type='cuda', index=0))
    reader.tensor(buf85, (120, 480, 1, 1), is_leaf=True)  # primals_206
    buf86 = reader.storage(None, 230400, device=device(type='cuda', index=0))
    reader.tensor(buf86, (480, 120, 1, 1), is_leaf=True)  # primals_208
    buf87 = reader.storage(None, 215040, device=device(type='cuda', index=0))
    reader.tensor(buf87, (112, 480, 1, 1), is_leaf=True)  # primals_210
    buf88 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf88, (112,), is_leaf=True)  # primals_214
    buf89 = reader.storage(None, 301056, device=device(type='cuda', index=0))
    reader.tensor(buf89, (672, 112, 1, 1), is_leaf=True)  # primals_216
    buf90 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf90, (672,), is_leaf=True)  # primals_220
    buf91 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf91, (672,), is_leaf=True)  # primals_221
    buf92 = reader.storage(None, 24192, device=device(type='cuda', index=0))
    reader.tensor(buf92, (672, 1, 3, 3), is_leaf=True)  # primals_222
    buf93 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf93, (672,), is_leaf=True)  # primals_226
    buf94 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf94, (672,), is_leaf=True)  # primals_227
    buf95 = reader.storage(None, 451584, device=device(type='cuda', index=0))
    reader.tensor(buf95, (168, 672, 1, 1), is_leaf=True)  # primals_228
    buf96 = reader.storage(None, 451584, device=device(type='cuda', index=0))
    reader.tensor(buf96, (672, 168, 1, 1), is_leaf=True)  # primals_230
    buf97 = reader.storage(None, 301056, device=device(type='cuda', index=0))
    reader.tensor(buf97, (112, 672, 1, 1), is_leaf=True)  # primals_232
    buf98 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf98, (112,), is_leaf=True)  # primals_236
    buf99 = reader.storage(None, 301056, device=device(type='cuda', index=0))
    reader.tensor(buf99, (672, 112, 1, 1), is_leaf=True)  # primals_238
    buf100 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf100, (672,), is_leaf=True)  # primals_242
    buf101 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf101, (672,), is_leaf=True)  # primals_243
    buf102 = reader.storage(None, 67200, device=device(type='cuda', index=0))
    reader.tensor(buf102, (672, 1, 5, 5), is_leaf=True)  # primals_244
    buf103 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf103, (672,), is_leaf=True)  # primals_248
    buf104 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf104, (672,), is_leaf=True)  # primals_249
    buf105 = reader.storage(None, 451584, device=device(type='cuda', index=0))
    reader.tensor(buf105, (168, 672, 1, 1), is_leaf=True)  # primals_250
    buf106 = reader.storage(None, 451584, device=device(type='cuda', index=0))
    reader.tensor(buf106, (672, 168, 1, 1), is_leaf=True)  # primals_252
    buf107 = reader.storage(None, 430080, device=device(type='cuda', index=0))
    reader.tensor(buf107, (160, 672, 1, 1), is_leaf=True)  # primals_254
    buf108 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf108, (160,), is_leaf=True)  # primals_258
    buf109 = reader.storage(None, 614400, device=device(type='cuda', index=0))
    reader.tensor(buf109, (960, 160, 1, 1), is_leaf=True)  # primals_260
    buf110 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf110, (960,), is_leaf=True)  # primals_264
    buf111 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf111, (960,), is_leaf=True)  # primals_265
    buf112 = reader.storage(None, 96000, device=device(type='cuda', index=0))
    reader.tensor(buf112, (960, 1, 5, 5), is_leaf=True)  # primals_266
    buf113 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf113, (960,), is_leaf=True)  # primals_270
    buf114 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf114, (960,), is_leaf=True)  # primals_271
    buf115 = reader.storage(None, 921600, device=device(type='cuda', index=0))
    reader.tensor(buf115, (240, 960, 1, 1), is_leaf=True)  # primals_272
    buf116 = reader.storage(None, 921600, device=device(type='cuda', index=0))
    reader.tensor(buf116, (960, 240, 1, 1), is_leaf=True)  # primals_274
    buf117 = reader.storage(None, 614400, device=device(type='cuda', index=0))
    reader.tensor(buf117, (160, 960, 1, 1), is_leaf=True)  # primals_276
    buf118 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf118, (160,), is_leaf=True)  # primals_280
    buf119 = reader.storage(None, 614400, device=device(type='cuda', index=0))
    reader.tensor(buf119, (960, 160, 1, 1), is_leaf=True)  # primals_282
    buf120 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf120, (960,), is_leaf=True)  # primals_286
    buf121 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf121, (960,), is_leaf=True)  # primals_287
    buf122 = reader.storage(None, 96000, device=device(type='cuda', index=0))
    reader.tensor(buf122, (960, 1, 5, 5), is_leaf=True)  # primals_288
    buf123 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf123, (960,), is_leaf=True)  # primals_292
    buf124 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf124, (960,), is_leaf=True)  # primals_293
    buf125 = reader.storage(None, 921600, device=device(type='cuda', index=0))
    reader.tensor(buf125, (240, 960, 1, 1), is_leaf=True)  # primals_294
    buf126 = reader.storage(None, 921600, device=device(type='cuda', index=0))
    reader.tensor(buf126, (960, 240, 1, 1), is_leaf=True)  # primals_296
    buf127 = reader.storage(None, 614400, device=device(type='cuda', index=0))
    reader.tensor(buf127, (160, 960, 1, 1), is_leaf=True)  # primals_298
    buf128 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf128, (160,), is_leaf=True)  # primals_302
    buf129 = reader.storage(None, 614400, device=device(type='cuda', index=0))
    reader.tensor(buf129, (960, 160, 1, 1), is_leaf=True)  # primals_304
    buf130 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf130, (960,), is_leaf=True)  # primals_308
    buf131 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf131, (960,), is_leaf=True)  # primals_309
    buf132 = reader.storage(None, 4915200, device=device(type='cuda', index=0))
    reader.tensor(buf132, (1280, 960), is_leaf=True)  # primals_310
    buf133 = reader.storage(None, 5120000, device=device(type='cuda', index=0))
    reader.tensor(buf133, (1000, 1280), is_leaf=True)  # primals_312
    buf134 = reader.storage(None, 1605632, device=device(type='cuda', index=0))
    reader.tensor(buf134, (2, 16, 112, 112), (200704, 1, 1792, 16), is_leaf=True)  # convolution
    buf135 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf135, (1, 16, 1, 1), (16, 1, 16, 16), is_leaf=True)  # getitem_1
    buf136 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf136, (1, 16, 1, 1), (16, 1, 16, 16), is_leaf=True)  # rsqrt
    buf137 = reader.storage(None, 1605632, device=device(type='cuda', index=0))
    reader.tensor(buf137, (2, 16, 112, 112), (200704, 1, 1792, 16), is_leaf=True)  # div
    buf138 = reader.storage(None, 1605632, device=device(type='cuda', index=0))
    reader.tensor(buf138, (2, 16, 112, 112), (200704, 1, 1792, 16), is_leaf=True)  # convolution_1
    buf139 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf139, (16,), is_leaf=True)  # squeeze_4
    buf140 = reader.storage(None, 1605632, device=device(type='cuda', index=0))
    reader.tensor(buf140, (2, 16, 112, 112), (200704, 1, 1792, 16), is_leaf=True)  # relu
    buf141 = reader.storage(None, 1605632, device=device(type='cuda', index=0))
    reader.tensor(buf141, (2, 16, 112, 112), (200704, 1, 1792, 16), is_leaf=True)  # convolution_2
    buf142 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf142, (16,), is_leaf=True)  # squeeze_7
    buf143 = reader.storage(None, 1605632, device=device(type='cuda', index=0))
    reader.tensor(buf143, (2, 16, 112, 112), (200704, 1, 1792, 16), is_leaf=True)  # add_16
    buf144 = reader.storage(None, 6422528, device=device(type='cuda', index=0))
    reader.tensor(buf144, (2, 64, 112, 112), (802816, 1, 7168, 64), is_leaf=True)  # convolution_3
    buf145 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf145, (64,), is_leaf=True)  # squeeze_10
    buf146 = reader.storage(None, 6422528, device=device(type='cuda', index=0))
    reader.tensor(buf146, (2, 64, 112, 112), (802816, 1, 7168, 64), is_leaf=True)  # relu_1
    buf147 = reader.storage(None, 1605632, device=device(type='cuda', index=0))
    reader.tensor(buf147, (2, 64, 56, 56), (200704, 1, 3584, 64), is_leaf=True)  # convolution_4
    buf148 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf148, (64,), is_leaf=True)  # squeeze_13
    buf149 = reader.storage(None, 1605632, device=device(type='cuda', index=0))
    reader.tensor(buf149, (2, 64, 56, 56), (200704, 1, 3584, 64), is_leaf=True)  # relu_2
    buf150 = reader.storage(None, 602112, device=device(type='cuda', index=0))
    reader.tensor(buf150, (2, 24, 56, 56), (75264, 1, 1344, 24), is_leaf=True)  # convolution_5
    buf151 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf151, (24,), is_leaf=True)  # squeeze_16
    buf152 = reader.storage(None, 602112, device=device(type='cuda', index=0))
    reader.tensor(buf152, (2, 24, 56, 56), (75264, 1, 1344, 24), is_leaf=True)  # add_31
    buf153 = reader.storage(None, 1806336, device=device(type='cuda', index=0))
    reader.tensor(buf153, (2, 72, 56, 56), (225792, 1, 4032, 72), is_leaf=True)  # convolution_6
    buf154 = reader.storage(None, 288, device=device(type='cuda', index=0))
    reader.tensor(buf154, (72,), is_leaf=True)  # squeeze_19
    buf155 = reader.storage(None, 1806336, device=device(type='cuda', index=0))
    reader.tensor(buf155, (2, 72, 56, 56), (225792, 1, 4032, 72), is_leaf=True)  # relu_3
    buf156 = reader.storage(None, 1806336, device=device(type='cuda', index=0))
    reader.tensor(buf156, (2, 72, 56, 56), (225792, 1, 4032, 72), is_leaf=True)  # convolution_7
    buf157 = reader.storage(None, 288, device=device(type='cuda', index=0))
    reader.tensor(buf157, (72,), is_leaf=True)  # squeeze_22
    buf158 = reader.storage(None, 1806336, device=device(type='cuda', index=0))
    reader.tensor(buf158, (2, 72, 56, 56), (225792, 1, 4032, 72), is_leaf=True)  # relu_4
    buf159 = reader.storage(None, 602112, device=device(type='cuda', index=0))
    reader.tensor(buf159, (2, 24, 56, 56), (75264, 1, 1344, 24), is_leaf=True)  # convolution_8
    buf160 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf160, (24,), is_leaf=True)  # squeeze_25
    buf161 = reader.storage(None, 602112, device=device(type='cuda', index=0))
    reader.tensor(buf161, (2, 24, 56, 56), (75264, 1, 1344, 24), is_leaf=True)  # add_47
    buf162 = reader.storage(None, 1806336, device=device(type='cuda', index=0))
    reader.tensor(buf162, (2, 72, 56, 56), (225792, 1, 4032, 72), is_leaf=True)  # convolution_9
    buf163 = reader.storage(None, 288, device=device(type='cuda', index=0))
    reader.tensor(buf163, (72,), is_leaf=True)  # squeeze_28
    buf164 = reader.storage(None, 1806336, device=device(type='cuda', index=0))
    reader.tensor(buf164, (2, 72, 56, 56), (225792, 1, 4032, 72), is_leaf=True)  # relu_5
    buf165 = reader.storage(None, 451584, device=device(type='cuda', index=0))
    reader.tensor(buf165, (2, 72, 28, 28), (56448, 1, 2016, 72), is_leaf=True)  # convolution_10
    buf166 = reader.storage(None, 288, device=device(type='cuda', index=0))
    reader.tensor(buf166, (1, 72, 1, 1), (72, 1, 72, 72), is_leaf=True)  # getitem_21
    buf167 = reader.storage(None, 288, device=device(type='cuda', index=0))
    reader.tensor(buf167, (1, 72, 1, 1), (72, 1, 72, 72), is_leaf=True)  # rsqrt_10
    buf168 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf168, (2, 1, 72), is_leaf=True)  # unsqueeze_44
    buf169 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf169, (2, 24, 1, 1), (24, 1, 24, 24), is_leaf=True)  # relu_7
    buf170 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf170, (2, 72, 1, 1), is_leaf=True)  # unsqueeze_49
    buf171 = reader.storage(None, 451584, device=device(type='cuda', index=0))
    reader.tensor(buf171, (2, 72, 28, 28), (56448, 1, 2016, 72), is_leaf=True)  # mul_80
    buf172 = reader.storage(None, 250880, device=device(type='cuda', index=0))
    reader.tensor(buf172, (2, 40, 28, 28), (31360, 1, 1120, 40), is_leaf=True)  # convolution_11
    buf173 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf173, (40,), is_leaf=True)  # squeeze_34
    buf174 = reader.storage(None, 250880, device=device(type='cuda', index=0))
    reader.tensor(buf174, (2, 40, 28, 28), (31360, 1, 1120, 40), is_leaf=True)  # add_65
    buf175 = reader.storage(None, 752640, device=device(type='cuda', index=0))
    reader.tensor(buf175, (2, 120, 28, 28), (94080, 1, 3360, 120), is_leaf=True)  # convolution_12
    buf176 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf176, (120,), is_leaf=True)  # squeeze_37
    buf177 = reader.storage(None, 752640, device=device(type='cuda', index=0))
    reader.tensor(buf177, (2, 120, 28, 28), (94080, 1, 3360, 120), is_leaf=True)  # relu_8
    buf178 = reader.storage(None, 752640, device=device(type='cuda', index=0))
    reader.tensor(buf178, (2, 120, 28, 28), (94080, 1, 3360, 120), is_leaf=True)  # convolution_13
    buf179 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf179, (1, 120, 1, 1), (120, 1, 120, 120), is_leaf=True)  # getitem_27
    buf180 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf180, (1, 120, 1, 1), (120, 1, 120, 120), is_leaf=True)  # rsqrt_13
    buf181 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf181, (2, 1, 120), is_leaf=True)  # unsqueeze_62
    buf182 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf182, (2, 32, 1, 1), (32, 1, 32, 32), is_leaf=True)  # relu_10
    buf183 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf183, (2, 120, 1, 1), is_leaf=True)  # unsqueeze_67
    buf184 = reader.storage(None, 752640, device=device(type='cuda', index=0))
    reader.tensor(buf184, (2, 120, 28, 28), (94080, 1, 3360, 120), is_leaf=True)  # mul_104
    buf185 = reader.storage(None, 250880, device=device(type='cuda', index=0))
    reader.tensor(buf185, (2, 40, 28, 28), (31360, 1, 1120, 40), is_leaf=True)  # convolution_14
    buf186 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf186, (40,), is_leaf=True)  # squeeze_43
    buf187 = reader.storage(None, 250880, device=device(type='cuda', index=0))
    reader.tensor(buf187, (2, 40, 28, 28), (31360, 1, 1120, 40), is_leaf=True)  # add_84
    buf188 = reader.storage(None, 752640, device=device(type='cuda', index=0))
    reader.tensor(buf188, (2, 120, 28, 28), (94080, 1, 3360, 120), is_leaf=True)  # convolution_15
    buf189 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf189, (120,), is_leaf=True)  # squeeze_46
    buf190 = reader.storage(None, 752640, device=device(type='cuda', index=0))
    reader.tensor(buf190, (2, 120, 28, 28), (94080, 1, 3360, 120), is_leaf=True)  # relu_11
    buf191 = reader.storage(None, 752640, device=device(type='cuda', index=0))
    reader.tensor(buf191, (2, 120, 28, 28), (94080, 1, 3360, 120), is_leaf=True)  # convolution_16
    buf192 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf192, (1, 120, 1, 1), (120, 1, 120, 120), is_leaf=True)  # getitem_33
    buf193 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf193, (1, 120, 1, 1), (120, 1, 120, 120), is_leaf=True)  # rsqrt_16
    buf194 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf194, (2, 1, 120), is_leaf=True)  # unsqueeze_80
    buf195 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf195, (2, 32, 1, 1), (32, 1, 32, 32), is_leaf=True)  # relu_13
    buf196 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf196, (2, 120, 1, 1), is_leaf=True)  # unsqueeze_85
    buf197 = reader.storage(None, 752640, device=device(type='cuda', index=0))
    reader.tensor(buf197, (2, 120, 28, 28), (94080, 1, 3360, 120), is_leaf=True)  # mul_128
    buf198 = reader.storage(None, 250880, device=device(type='cuda', index=0))
    reader.tensor(buf198, (2, 40, 28, 28), (31360, 1, 1120, 40), is_leaf=True)  # convolution_17
    buf199 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf199, (40,), is_leaf=True)  # squeeze_52
    buf200 = reader.storage(None, 250880, device=device(type='cuda', index=0))
    reader.tensor(buf200, (2, 40, 28, 28), (31360, 1, 1120, 40), is_leaf=True)  # add_103
    buf201 = reader.storage(None, 1505280, device=device(type='cuda', index=0))
    reader.tensor(buf201, (2, 240, 28, 28), (188160, 1, 6720, 240), is_leaf=True)  # convolution_18
    buf202 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf202, (1, 240, 1, 1), (240, 1, 240, 240), is_leaf=True)  # getitem_37
    buf203 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf203, (1, 240, 1, 1), (240, 1, 240, 240), is_leaf=True)  # rsqrt_18
    buf204 = reader.storage(None, 1505280, device=device(type='cuda', index=0))
    reader.tensor(buf204, (2, 240, 28, 28), (188160, 1, 6720, 240), is_leaf=True)  # div_4
    buf205 = reader.storage(None, 376320, device=device(type='cuda', index=0))
    reader.tensor(buf205, (2, 240, 14, 14), (47040, 1, 3360, 240), is_leaf=True)  # convolution_19
    buf206 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf206, (1, 240, 1, 1), (240, 1, 240, 240), is_leaf=True)  # getitem_39
    buf207 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf207, (1, 240, 1, 1), (240, 1, 240, 240), is_leaf=True)  # rsqrt_19
    buf208 = reader.storage(None, 376320, device=device(type='cuda', index=0))
    reader.tensor(buf208, (2, 240, 14, 14), (47040, 1, 3360, 240), is_leaf=True)  # div_5
    buf209 = reader.storage(None, 125440, device=device(type='cuda', index=0))
    reader.tensor(buf209, (2, 80, 14, 14), (15680, 1, 1120, 80), is_leaf=True)  # convolution_20
    buf210 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf210, (80,), is_leaf=True)  # squeeze_61
    buf211 = reader.storage(None, 125440, device=device(type='cuda', index=0))
    reader.tensor(buf211, (2, 80, 14, 14), (15680, 1, 1120, 80), is_leaf=True)  # add_120
    buf212 = reader.storage(None, 313600, device=device(type='cuda', index=0))
    reader.tensor(buf212, (2, 200, 14, 14), (39200, 1, 2800, 200), is_leaf=True)  # convolution_21
    buf213 = reader.storage(None, 800, device=device(type='cuda', index=0))
    reader.tensor(buf213, (1, 200, 1, 1), (200, 1, 200, 200), is_leaf=True)  # getitem_43
    buf214 = reader.storage(None, 800, device=device(type='cuda', index=0))
    reader.tensor(buf214, (1, 200, 1, 1), (200, 1, 200, 200), is_leaf=True)  # rsqrt_21
    buf215 = reader.storage(None, 313600, device=device(type='cuda', index=0))
    reader.tensor(buf215, (2, 200, 14, 14), (39200, 1, 2800, 200), is_leaf=True)  # div_6
    buf216 = reader.storage(None, 313600, device=device(type='cuda', index=0))
    reader.tensor(buf216, (2, 200, 14, 14), (39200, 1, 2800, 200), is_leaf=True)  # convolution_22
    buf217 = reader.storage(None, 800, device=device(type='cuda', index=0))
    reader.tensor(buf217, (1, 200, 1, 1), (200, 1, 200, 200), is_leaf=True)  # getitem_45
    buf218 = reader.storage(None, 800, device=device(type='cuda', index=0))
    reader.tensor(buf218, (1, 200, 1, 1), (200, 1, 200, 200), is_leaf=True)  # rsqrt_22
    buf219 = reader.storage(None, 313600, device=device(type='cuda', index=0))
    reader.tensor(buf219, (2, 200, 14, 14), (39200, 1, 2800, 200), is_leaf=True)  # div_7
    buf220 = reader.storage(None, 125440, device=device(type='cuda', index=0))
    reader.tensor(buf220, (2, 80, 14, 14), (15680, 1, 1120, 80), is_leaf=True)  # convolution_23
    buf221 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf221, (80,), is_leaf=True)  # squeeze_70
    buf222 = reader.storage(None, 125440, device=device(type='cuda', index=0))
    reader.tensor(buf222, (2, 80, 14, 14), (15680, 1, 1120, 80), is_leaf=True)  # add_138
    buf223 = reader.storage(None, 288512, device=device(type='cuda', index=0))
    reader.tensor(buf223, (2, 184, 14, 14), (36064, 1, 2576, 184), is_leaf=True)  # convolution_24
    buf224 = reader.storage(None, 736, device=device(type='cuda', index=0))
    reader.tensor(buf224, (1, 184, 1, 1), (184, 1, 184, 184), is_leaf=True)  # getitem_49
    buf225 = reader.storage(None, 736, device=device(type='cuda', index=0))
    reader.tensor(buf225, (1, 184, 1, 1), (184, 1, 184, 184), is_leaf=True)  # rsqrt_24
    buf226 = reader.storage(None, 288512, device=device(type='cuda', index=0))
    reader.tensor(buf226, (2, 184, 14, 14), (36064, 1, 2576, 184), is_leaf=True)  # div_8
    buf227 = reader.storage(None, 288512, device=device(type='cuda', index=0))
    reader.tensor(buf227, (2, 184, 14, 14), (36064, 1, 2576, 184), is_leaf=True)  # convolution_25
    buf228 = reader.storage(None, 736, device=device(type='cuda', index=0))
    reader.tensor(buf228, (1, 184, 1, 1), (184, 1, 184, 184), is_leaf=True)  # getitem_51
    buf229 = reader.storage(None, 736, device=device(type='cuda', index=0))
    reader.tensor(buf229, (1, 184, 1, 1), (184, 1, 184, 184), is_leaf=True)  # rsqrt_25
    buf230 = reader.storage(None, 288512, device=device(type='cuda', index=0))
    reader.tensor(buf230, (2, 184, 14, 14), (36064, 1, 2576, 184), is_leaf=True)  # div_9
    buf231 = reader.storage(None, 125440, device=device(type='cuda', index=0))
    reader.tensor(buf231, (2, 80, 14, 14), (15680, 1, 1120, 80), is_leaf=True)  # convolution_26
    buf232 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf232, (80,), is_leaf=True)  # squeeze_79
    buf233 = reader.storage(None, 125440, device=device(type='cuda', index=0))
    reader.tensor(buf233, (2, 80, 14, 14), (15680, 1, 1120, 80), is_leaf=True)  # add_156
    buf234 = reader.storage(None, 288512, device=device(type='cuda', index=0))
    reader.tensor(buf234, (2, 184, 14, 14), (36064, 1, 2576, 184), is_leaf=True)  # convolution_27
    buf235 = reader.storage(None, 736, device=device(type='cuda', index=0))
    reader.tensor(buf235, (1, 184, 1, 1), (184, 1, 184, 184), is_leaf=True)  # getitem_55
    buf236 = reader.storage(None, 736, device=device(type='cuda', index=0))
    reader.tensor(buf236, (1, 184, 1, 1), (184, 1, 184, 184), is_leaf=True)  # rsqrt_27
    buf237 = reader.storage(None, 288512, device=device(type='cuda', index=0))
    reader.tensor(buf237, (2, 184, 14, 14), (36064, 1, 2576, 184), is_leaf=True)  # div_10
    buf238 = reader.storage(None, 288512, device=device(type='cuda', index=0))
    reader.tensor(buf238, (2, 184, 14, 14), (36064, 1, 2576, 184), is_leaf=True)  # convolution_28
    buf239 = reader.storage(None, 736, device=device(type='cuda', index=0))
    reader.tensor(buf239, (1, 184, 1, 1), (184, 1, 184, 184), is_leaf=True)  # getitem_57
    buf240 = reader.storage(None, 736, device=device(type='cuda', index=0))
    reader.tensor(buf240, (1, 184, 1, 1), (184, 1, 184, 184), is_leaf=True)  # rsqrt_28
    buf241 = reader.storage(None, 288512, device=device(type='cuda', index=0))
    reader.tensor(buf241, (2, 184, 14, 14), (36064, 1, 2576, 184), is_leaf=True)  # div_11
    buf242 = reader.storage(None, 125440, device=device(type='cuda', index=0))
    reader.tensor(buf242, (2, 80, 14, 14), (15680, 1, 1120, 80), is_leaf=True)  # convolution_29
    buf243 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf243, (80,), is_leaf=True)  # squeeze_88
    buf244 = reader.storage(None, 125440, device=device(type='cuda', index=0))
    reader.tensor(buf244, (2, 80, 14, 14), (15680, 1, 1120, 80), is_leaf=True)  # add_174
    buf245 = reader.storage(None, 752640, device=device(type='cuda', index=0))
    reader.tensor(buf245, (2, 480, 14, 14), (94080, 1, 6720, 480), is_leaf=True)  # convolution_30
    buf246 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf246, (1, 480, 1, 1), (480, 1, 480, 480), is_leaf=True)  # getitem_61
    buf247 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf247, (1, 480, 1, 1), (480, 1, 480, 480), is_leaf=True)  # rsqrt_30
    buf248 = reader.storage(None, 752640, device=device(type='cuda', index=0))
    reader.tensor(buf248, (2, 480, 14, 14), (94080, 1, 6720, 480), is_leaf=True)  # div_12
    buf249 = reader.storage(None, 752640, device=device(type='cuda', index=0))
    reader.tensor(buf249, (2, 480, 14, 14), (94080, 1, 6720, 480), is_leaf=True)  # convolution_31
    buf250 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf250, (1, 480, 1, 1), (480, 1, 480, 480), is_leaf=True)  # getitem_63
    buf251 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf251, (1, 480, 1, 1), (480, 1, 480, 480), is_leaf=True)  # rsqrt_31
    buf252 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf252, (2, 1, 480), is_leaf=True)  # unsqueeze_146
    buf253 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf253, (2, 120, 1, 1), (120, 1, 120, 120), is_leaf=True)  # relu_14
    buf254 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf254, (2, 480, 1, 1), is_leaf=True)  # unsqueeze_151
    buf255 = reader.storage(None, 752640, device=device(type='cuda', index=0))
    reader.tensor(buf255, (2, 480, 14, 14), (94080, 1, 6720, 480), is_leaf=True)  # mul_246
    buf256 = reader.storage(None, 175616, device=device(type='cuda', index=0))
    reader.tensor(buf256, (2, 112, 14, 14), (21952, 1, 1568, 112), is_leaf=True)  # convolution_32
    buf257 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf257, (112,), is_leaf=True)  # squeeze_97
    buf258 = reader.storage(None, 175616, device=device(type='cuda', index=0))
    reader.tensor(buf258, (2, 112, 14, 14), (21952, 1, 1568, 112), is_leaf=True)  # add_194
    buf259 = reader.storage(None, 1053696, device=device(type='cuda', index=0))
    reader.tensor(buf259, (2, 672, 14, 14), (131712, 1, 9408, 672), is_leaf=True)  # convolution_33
    buf260 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf260, (1, 672, 1, 1), (672, 1, 672, 672), is_leaf=True)  # getitem_67
    buf261 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf261, (1, 672, 1, 1), (672, 1, 672, 672), is_leaf=True)  # rsqrt_33
    buf262 = reader.storage(None, 1053696, device=device(type='cuda', index=0))
    reader.tensor(buf262, (2, 672, 14, 14), (131712, 1, 9408, 672), is_leaf=True)  # div_15
    buf263 = reader.storage(None, 1053696, device=device(type='cuda', index=0))
    reader.tensor(buf263, (2, 672, 14, 14), (131712, 1, 9408, 672), is_leaf=True)  # convolution_34
    buf264 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf264, (1, 672, 1, 1), (672, 1, 672, 672), is_leaf=True)  # getitem_69
    buf265 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf265, (1, 672, 1, 1), (672, 1, 672, 672), is_leaf=True)  # rsqrt_34
    buf266 = reader.storage(None, 5376, device=device(type='cuda', index=0))
    reader.tensor(buf266, (2, 1, 672), is_leaf=True)  # unsqueeze_164
    buf267 = reader.storage(None, 1344, device=device(type='cuda', index=0))
    reader.tensor(buf267, (2, 168, 1, 1), (168, 1, 168, 168), is_leaf=True)  # relu_15
    buf268 = reader.storage(None, 5376, device=device(type='cuda', index=0))
    reader.tensor(buf268, (2, 672, 1, 1), is_leaf=True)  # unsqueeze_169
    buf269 = reader.storage(None, 1053696, device=device(type='cuda', index=0))
    reader.tensor(buf269, (2, 672, 14, 14), (131712, 1, 9408, 672), is_leaf=True)  # mul_272
    buf270 = reader.storage(None, 175616, device=device(type='cuda', index=0))
    reader.tensor(buf270, (2, 112, 14, 14), (21952, 1, 1568, 112), is_leaf=True)  # convolution_35
    buf271 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf271, (112,), is_leaf=True)  # squeeze_106
    buf272 = reader.storage(None, 175616, device=device(type='cuda', index=0))
    reader.tensor(buf272, (2, 112, 14, 14), (21952, 1, 1568, 112), is_leaf=True)  # add_215
    buf273 = reader.storage(None, 1053696, device=device(type='cuda', index=0))
    reader.tensor(buf273, (2, 672, 14, 14), (131712, 1, 9408, 672), is_leaf=True)  # convolution_36
    buf274 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf274, (1, 672, 1, 1), (672, 1, 672, 672), is_leaf=True)  # getitem_73
    buf275 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf275, (1, 672, 1, 1), (672, 1, 672, 672), is_leaf=True)  # rsqrt_36
    buf276 = reader.storage(None, 1053696, device=device(type='cuda', index=0))
    reader.tensor(buf276, (2, 672, 14, 14), (131712, 1, 9408, 672), is_leaf=True)  # div_18
    buf277 = reader.storage(None, 263424, device=device(type='cuda', index=0))
    reader.tensor(buf277, (2, 672, 7, 7), (32928, 1, 4704, 672), is_leaf=True)  # convolution_37
    buf278 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf278, (1, 672, 1, 1), (672, 1, 672, 672), is_leaf=True)  # getitem_75
    buf279 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf279, (1, 672, 1, 1), (672, 1, 672, 672), is_leaf=True)  # rsqrt_37
    buf280 = reader.storage(None, 5376, device=device(type='cuda', index=0))
    reader.tensor(buf280, (2, 1, 672), is_leaf=True)  # unsqueeze_182
    buf281 = reader.storage(None, 1344, device=device(type='cuda', index=0))
    reader.tensor(buf281, (2, 168, 1, 1), (168, 1, 168, 168), is_leaf=True)  # relu_16
    buf282 = reader.storage(None, 5376, device=device(type='cuda', index=0))
    reader.tensor(buf282, (2, 672, 1, 1), is_leaf=True)  # unsqueeze_187
    buf283 = reader.storage(None, 263424, device=device(type='cuda', index=0))
    reader.tensor(buf283, (2, 672, 7, 7), (32928, 1, 4704, 672), is_leaf=True)  # mul_298
    buf284 = reader.storage(None, 62720, device=device(type='cuda', index=0))
    reader.tensor(buf284, (2, 160, 7, 7), (7840, 1, 1120, 160), is_leaf=True)  # convolution_38
    buf285 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf285, (160,), is_leaf=True)  # squeeze_115
    buf286 = reader.storage(None, 62720, device=device(type='cuda', index=0))
    reader.tensor(buf286, (2, 160, 7, 7), (7840, 1, 1120, 160), is_leaf=True)  # add_235
    buf287 = reader.storage(None, 376320, device=device(type='cuda', index=0))
    reader.tensor(buf287, (2, 960, 7, 7), (47040, 1, 6720, 960), is_leaf=True)  # convolution_39
    buf288 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf288, (1, 960, 1, 1), (960, 1, 960, 960), is_leaf=True)  # getitem_79
    buf289 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf289, (1, 960, 1, 1), (960, 1, 960, 960), is_leaf=True)  # rsqrt_39
    buf290 = reader.storage(None, 376320, device=device(type='cuda', index=0))
    reader.tensor(buf290, (2, 960, 7, 7), (47040, 1, 6720, 960), is_leaf=True)  # div_21
    buf291 = reader.storage(None, 376320, device=device(type='cuda', index=0))
    reader.tensor(buf291, (2, 960, 7, 7), (47040, 1, 6720, 960), is_leaf=True)  # convolution_40
    buf292 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf292, (1, 960, 1, 1), (960, 1, 960, 960), is_leaf=True)  # getitem_81
    buf293 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf293, (1, 960, 1, 1), (960, 1, 960, 960), is_leaf=True)  # rsqrt_40
    buf294 = reader.storage(None, 7680, device=device(type='cuda', index=0))
    reader.tensor(buf294, (2, 1, 960), is_leaf=True)  # unsqueeze_200
    buf295 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf295, (2, 240, 1, 1), (240, 1, 240, 240), is_leaf=True)  # relu_17
    buf296 = reader.storage(None, 7680, device=device(type='cuda', index=0))
    reader.tensor(buf296, (2, 960, 1, 1), is_leaf=True)  # unsqueeze_205
    buf297 = reader.storage(None, 376320, device=device(type='cuda', index=0))
    reader.tensor(buf297, (2, 960, 7, 7), (47040, 1, 6720, 960), is_leaf=True)  # mul_324
    buf298 = reader.storage(None, 62720, device=device(type='cuda', index=0))
    reader.tensor(buf298, (2, 160, 7, 7), (7840, 1, 1120, 160), is_leaf=True)  # convolution_41
    buf299 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf299, (160,), is_leaf=True)  # squeeze_124
    buf300 = reader.storage(None, 62720, device=device(type='cuda', index=0))
    reader.tensor(buf300, (2, 160, 7, 7), (7840, 1, 1120, 160), is_leaf=True)  # add_256
    buf301 = reader.storage(None, 376320, device=device(type='cuda', index=0))
    reader.tensor(buf301, (2, 960, 7, 7), (47040, 1, 6720, 960), is_leaf=True)  # convolution_42
    buf302 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf302, (1, 960, 1, 1), (960, 1, 960, 960), is_leaf=True)  # getitem_85
    buf303 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf303, (1, 960, 1, 1), (960, 1, 960, 960), is_leaf=True)  # rsqrt_42
    buf304 = reader.storage(None, 376320, device=device(type='cuda', index=0))
    reader.tensor(buf304, (2, 960, 7, 7), (47040, 1, 6720, 960), is_leaf=True)  # div_24
    buf305 = reader.storage(None, 376320, device=device(type='cuda', index=0))
    reader.tensor(buf305, (2, 960, 7, 7), (47040, 1, 6720, 960), is_leaf=True)  # convolution_43
    buf306 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf306, (1, 960, 1, 1), (960, 1, 960, 960), is_leaf=True)  # getitem_87
    buf307 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf307, (1, 960, 1, 1), (960, 1, 960, 960), is_leaf=True)  # rsqrt_43
    buf308 = reader.storage(None, 7680, device=device(type='cuda', index=0))
    reader.tensor(buf308, (2, 1, 960), is_leaf=True)  # unsqueeze_218
    buf309 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf309, (2, 240, 1, 1), (240, 1, 240, 240), is_leaf=True)  # relu_18
    buf310 = reader.storage(None, 7680, device=device(type='cuda', index=0))
    reader.tensor(buf310, (2, 960, 1, 1), is_leaf=True)  # unsqueeze_223
    buf311 = reader.storage(None, 376320, device=device(type='cuda', index=0))
    reader.tensor(buf311, (2, 960, 7, 7), (47040, 1, 6720, 960), is_leaf=True)  # mul_350
    buf312 = reader.storage(None, 62720, device=device(type='cuda', index=0))
    reader.tensor(buf312, (2, 160, 7, 7), (7840, 1, 1120, 160), is_leaf=True)  # convolution_44
    buf313 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf313, (160,), is_leaf=True)  # squeeze_133
    buf314 = reader.storage(None, 62720, device=device(type='cuda', index=0))
    reader.tensor(buf314, (2, 160, 7, 7), (7840, 1, 1120, 160), is_leaf=True)  # add_277
    buf315 = reader.storage(None, 376320, device=device(type='cuda', index=0))
    reader.tensor(buf315, (2, 960, 7, 7), (47040, 1, 6720, 960), is_leaf=True)  # convolution_45
    buf316 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf316, (1, 960, 1, 1), is_leaf=True)  # getitem_91
    buf317 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf317, (1, 960, 1, 1), is_leaf=True)  # rsqrt_45
    buf318 = reader.storage(None, 7680, device=device(type='cuda', index=0))
    reader.tensor(buf318, (2, 960), is_leaf=True)  # view_32
    buf319 = reader.storage(None, 10240, device=device(type='cuda', index=0))
    reader.tensor(buf319, (2, 1280), is_leaf=True)  # addmm
    buf320 = reader.storage(None, 2560, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf320, (2, 1280), dtype=torch.bool, is_leaf=True)  # lt
    buf321 = reader.storage(None, 10240, device=device(type='cuda', index=0))
    reader.tensor(buf321, (2, 1280), is_leaf=True)  # mul_367
    buf322 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf322, (1, 160, 1, 1), is_leaf=True)  # unsqueeze_246
    buf323 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf323, (1, 160, 1, 1), is_leaf=True)  # unsqueeze_284
    buf324 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf324, (1, 160, 1, 1), is_leaf=True)  # unsqueeze_322
    buf325 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf325, (1, 112, 1, 1), is_leaf=True)  # unsqueeze_360
    buf326 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf326, (1, 112, 1, 1), is_leaf=True)  # unsqueeze_398
    buf327 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf327, (1, 80, 1, 1), is_leaf=True)  # unsqueeze_436
    buf328 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf328, (1, 80, 1, 1), is_leaf=True)  # unsqueeze_472
    buf329 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf329, (1, 80, 1, 1), is_leaf=True)  # unsqueeze_508
    buf330 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf330, (1, 80, 1, 1), is_leaf=True)  # unsqueeze_544
    buf331 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf331, (1, 40, 1, 1), is_leaf=True)  # unsqueeze_580
    buf332 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf332, (1, 120, 1, 1), is_leaf=True)  # unsqueeze_606
    buf333 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf333, (1, 40, 1, 1), is_leaf=True)  # unsqueeze_618
    buf334 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf334, (1, 120, 1, 1), is_leaf=True)  # unsqueeze_644
    buf335 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf335, (1, 40, 1, 1), is_leaf=True)  # unsqueeze_656
    buf336 = reader.storage(None, 288, device=device(type='cuda', index=0))
    reader.tensor(buf336, (1, 72, 1, 1), is_leaf=True)  # unsqueeze_682
    buf337 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf337, (1, 24, 1, 1), is_leaf=True)  # unsqueeze_694
    buf338 = reader.storage(None, 288, device=device(type='cuda', index=0))
    reader.tensor(buf338, (1, 72, 1, 1), is_leaf=True)  # unsqueeze_706
    buf339 = reader.storage(None, 288, device=device(type='cuda', index=0))
    reader.tensor(buf339, (1, 72, 1, 1), is_leaf=True)  # unsqueeze_718
    buf340 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf340, (1, 24, 1, 1), is_leaf=True)  # unsqueeze_730
    buf341 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf341, (1, 64, 1, 1), is_leaf=True)  # unsqueeze_742
    buf342 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf342, (1, 64, 1, 1), is_leaf=True)  # unsqueeze_754
    buf343 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf343, (1, 16, 1, 1), is_leaf=True)  # unsqueeze_766
    buf344 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf344, (1, 16, 1, 1), is_leaf=True)  # unsqueeze_778
    buf345 = reader.storage(None, 8000, device=device(type='cuda', index=0))
    reader.tensor(buf345, (2, 1000), is_leaf=True)  # tangents_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None, is_inference=False)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None, is_inference=False)
        # mod(*args)
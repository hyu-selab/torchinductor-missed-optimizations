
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
torch._inductor.config.trace.debug_dir = '/workspace/outputs/survey/train/tv00/Ac'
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



    def forward(self, primals_1, primals_2, primals_6, primals_7, primals_8, primals_12, primals_14, primals_18, primals_20, primals_24, primals_26, primals_30, primals_32, primals_36, primals_38, primals_42, primals_44, primals_48, primals_50, primals_54, primals_56, primals_60, primals_62, primals_66, primals_67, primals_68, primals_70, primals_72, primals_76, primals_78, primals_82, primals_84, primals_88, primals_89, primals_90, primals_92, primals_94, primals_98, primals_100, primals_104, primals_106, primals_110, primals_111, primals_112, primals_114, primals_116, primals_120, primals_122, primals_126, primals_127, primals_128, primals_132, primals_133, primals_134, primals_138, primals_140, primals_144, primals_145, primals_146, primals_150, primals_151, primals_152, primals_156, primals_158, primals_162, primals_163, primals_164, primals_168, primals_169, primals_170, primals_174, primals_176, primals_180, primals_181, primals_182, primals_186, primals_187, primals_188, primals_192, primals_194, primals_198, primals_199, primals_200, primals_204, primals_205, primals_206, primals_208, primals_210, primals_214, primals_216, primals_220, primals_221, primals_222, primals_226, primals_227, primals_228, primals_230, primals_232, primals_236, primals_238, primals_242, primals_243, primals_244, primals_248, primals_249, primals_250, primals_252, primals_254, primals_258, primals_260, primals_264, primals_265, primals_266, primals_270, primals_271, primals_272, primals_274, primals_276, primals_280, primals_282, primals_286, primals_287, primals_288, primals_292, primals_293, primals_294, primals_296, primals_298, primals_302, primals_304, primals_308, primals_309, primals_310, primals_312, convolution, getitem_1, rsqrt, div, convolution_1, squeeze_4, relu, convolution_2, squeeze_7, add_16, convolution_3, squeeze_10, relu_1, convolution_4, squeeze_13, relu_2, convolution_5, squeeze_16, add_31, convolution_6, squeeze_19, relu_3, convolution_7, squeeze_22, relu_4, convolution_8, squeeze_25, add_47, convolution_9, squeeze_28, relu_5, convolution_10, getitem_21, rsqrt_10, mean, relu_7, convolution_12, mul_78, convolution_13, squeeze_34, add_63, convolution_14, squeeze_37, relu_8, convolution_15, getitem_27, rsqrt_13, mean_1, relu_10, convolution_17, mul_100, convolution_18, squeeze_43, add_80, convolution_19, squeeze_46, relu_11, convolution_20, getitem_33, rsqrt_16, mean_2, relu_13, convolution_22, mul_122, convolution_23, squeeze_52, add_97, convolution_24, getitem_37, rsqrt_18, div_4, convolution_25, getitem_39, rsqrt_19, div_5, convolution_26, squeeze_61, add_114, convolution_27, getitem_43, rsqrt_21, div_6, convolution_28, getitem_45, rsqrt_22, div_7, convolution_29, squeeze_70, add_132, convolution_30, getitem_49, rsqrt_24, div_8, convolution_31, getitem_51, rsqrt_25, div_9, convolution_32, squeeze_79, add_150, convolution_33, getitem_55, rsqrt_27, div_10, convolution_34, getitem_57, rsqrt_28, div_11, convolution_35, squeeze_88, add_168, convolution_36, getitem_61, rsqrt_30, div_12, convolution_37, getitem_63, rsqrt_31, mean_3, relu_14, convolution_39, mul_238, convolution_40, squeeze_97, add_186, convolution_41, getitem_67, rsqrt_33, div_15, convolution_42, getitem_69, rsqrt_34, mean_4, relu_15, convolution_44, mul_262, convolution_45, squeeze_106, add_205, convolution_46, getitem_73, rsqrt_36, div_18, convolution_47, getitem_75, rsqrt_37, mean_5, relu_16, convolution_49, mul_286, convolution_50, squeeze_115, add_223, convolution_51, getitem_79, rsqrt_39, div_21, convolution_52, getitem_81, rsqrt_40, mean_6, relu_17, convolution_54, mul_310, convolution_55, squeeze_124, add_242, convolution_56, getitem_85, rsqrt_42, div_24, convolution_57, getitem_87, rsqrt_43, mean_7, relu_18, convolution_59, mul_334, convolution_60, squeeze_133, add_261, convolution_61, getitem_91, rsqrt_45, view, addmm, lt, mul_351, unsqueeze_198, unsqueeze_234, unsqueeze_270, unsqueeze_306, unsqueeze_342, unsqueeze_378, unsqueeze_414, unsqueeze_450, unsqueeze_486, unsqueeze_522, unsqueeze_546, unsqueeze_558, unsqueeze_582, unsqueeze_594, unsqueeze_618, unsqueeze_630, unsqueeze_642, unsqueeze_654, unsqueeze_666, unsqueeze_678, unsqueeze_690, unsqueeze_702, unsqueeze_714, tangents_1):
        permute_1 = torch.ops.aten.permute.default(primals_312, [1, 0]);  primals_312 = None
        permute_2 = torch.ops.aten.permute.default(permute_1, [1, 0]);  permute_1 = None
        mm = torch.ops.aten.mm.default(tangents_1, permute_2);  permute_2 = None
        permute_3 = torch.ops.aten.permute.default(tangents_1, [1, 0])
        mm_1 = torch.ops.aten.mm.default(permute_3, mul_351);  permute_3 = mul_351 = None
        sum_1 = torch.ops.aten.sum.dim_IntList(tangents_1, [0], True);  tangents_1 = None
        view_1 = torch.ops.aten.view.default(sum_1, [1000]);  sum_1 = None
        convert_element_type = torch.ops.prims.convert_element_type.default(lt, torch.float32);  lt = None
        div_29 = torch.ops.aten.div.Scalar(convert_element_type, 0.8);  convert_element_type = None
        mul_352 = torch.ops.aten.mul.Tensor(mm, div_29);  mm = div_29 = None
        le = torch.ops.aten.le.Scalar(addmm, -3)
        lt_1 = torch.ops.aten.lt.Scalar(addmm, 3)
        div_30 = torch.ops.aten.div.Tensor(addmm, 3);  addmm = None
        add_269 = torch.ops.aten.add.Tensor(div_30, 0.5);  div_30 = None
        mul_353 = torch.ops.aten.mul.Tensor(mul_352, add_269);  add_269 = None
        where = torch.ops.aten.where.self(lt_1, mul_353, mul_352);  lt_1 = mul_353 = mul_352 = None
        full_default = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_1 = torch.ops.aten.where.self(le, full_default, where);  le = where = None
        permute = torch.ops.aten.permute.default(primals_310, [1, 0]);  primals_310 = None
        permute_6 = torch.ops.aten.permute.default(permute, [1, 0]);  permute = None
        mm_2 = torch.ops.aten.mm.default(where_1, permute_6);  permute_6 = None
        permute_7 = torch.ops.aten.permute.default(where_1, [1, 0])
        mm_3 = torch.ops.aten.mm.default(permute_7, view);  permute_7 = view = None
        sum_2 = torch.ops.aten.sum.dim_IntList(where_1, [0], True);  where_1 = None
        view_2 = torch.ops.aten.view.default(sum_2, [1280]);  sum_2 = None
        view_3 = torch.ops.aten.view.default(mm_2, [2, 960, 1, 1]);  mm_2 = None
        expand = torch.ops.aten.expand.default(view_3, [2, 960, 7, 7]);  view_3 = None
        div_31 = torch.ops.aten.div.Scalar(expand, 49);  expand = None
        sub_45 = torch.ops.aten.sub.Tensor(convolution_61, getitem_91)
        mul_342 = torch.ops.aten.mul.Tensor(sub_45, rsqrt_45);  sub_45 = None
        unsqueeze_180 = torch.ops.aten.unsqueeze.default(primals_308, -1)
        unsqueeze_181 = torch.ops.aten.unsqueeze.default(unsqueeze_180, -1);  unsqueeze_180 = None
        mul_348 = torch.ops.aten.mul.Tensor(mul_342, unsqueeze_181);  mul_342 = unsqueeze_181 = None
        unsqueeze_182 = torch.ops.aten.unsqueeze.default(primals_309, -1);  primals_309 = None
        unsqueeze_183 = torch.ops.aten.unsqueeze.default(unsqueeze_182, -1);  unsqueeze_182 = None
        add_266 = torch.ops.aten.add.Tensor(mul_348, unsqueeze_183);  mul_348 = unsqueeze_183 = None
        le_1 = torch.ops.aten.le.Scalar(add_266, -3)
        lt_2 = torch.ops.aten.lt.Scalar(add_266, 3)
        div_32 = torch.ops.aten.div.Tensor(add_266, 3);  add_266 = None
        add_270 = torch.ops.aten.add.Tensor(div_32, 0.5);  div_32 = None
        mul_354 = torch.ops.aten.mul.Tensor(div_31, add_270);  add_270 = None
        where_2 = torch.ops.aten.where.self(lt_2, mul_354, div_31);  lt_2 = mul_354 = div_31 = None
        where_3 = torch.ops.aten.where.self(le_1, full_default, where_2);  le_1 = where_2 = None
        squeeze_135 = torch.ops.aten.squeeze.dims(getitem_91, [0, 2, 3]);  getitem_91 = None
        unsqueeze_184 = torch.ops.aten.unsqueeze.default(squeeze_135, 0);  squeeze_135 = None
        unsqueeze_185 = torch.ops.aten.unsqueeze.default(unsqueeze_184, 2);  unsqueeze_184 = None
        unsqueeze_186 = torch.ops.aten.unsqueeze.default(unsqueeze_185, 3);  unsqueeze_185 = None
        sum_3 = torch.ops.aten.sum.dim_IntList(where_3, [0, 2, 3])
        sub_46 = torch.ops.aten.sub.Tensor(convolution_61, unsqueeze_186);  convolution_61 = unsqueeze_186 = None
        mul_355 = torch.ops.aten.mul.Tensor(where_3, sub_46)
        sum_4 = torch.ops.aten.sum.dim_IntList(mul_355, [0, 2, 3]);  mul_355 = None
        mul_356 = torch.ops.aten.mul.Tensor(sum_3, 0.01020408163265306)
        unsqueeze_187 = torch.ops.aten.unsqueeze.default(mul_356, 0);  mul_356 = None
        unsqueeze_188 = torch.ops.aten.unsqueeze.default(unsqueeze_187, 2);  unsqueeze_187 = None
        unsqueeze_189 = torch.ops.aten.unsqueeze.default(unsqueeze_188, 3);  unsqueeze_188 = None
        mul_357 = torch.ops.aten.mul.Tensor(sum_4, 0.01020408163265306)
        squeeze_136 = torch.ops.aten.squeeze.dims(rsqrt_45, [0, 2, 3]);  rsqrt_45 = None
        mul_358 = torch.ops.aten.mul.Tensor(squeeze_136, squeeze_136)
        mul_359 = torch.ops.aten.mul.Tensor(mul_357, mul_358);  mul_357 = mul_358 = None
        unsqueeze_190 = torch.ops.aten.unsqueeze.default(mul_359, 0);  mul_359 = None
        unsqueeze_191 = torch.ops.aten.unsqueeze.default(unsqueeze_190, 2);  unsqueeze_190 = None
        unsqueeze_192 = torch.ops.aten.unsqueeze.default(unsqueeze_191, 3);  unsqueeze_191 = None
        mul_360 = torch.ops.aten.mul.Tensor(squeeze_136, primals_308);  primals_308 = None
        unsqueeze_193 = torch.ops.aten.unsqueeze.default(mul_360, 0);  mul_360 = None
        unsqueeze_194 = torch.ops.aten.unsqueeze.default(unsqueeze_193, 2);  unsqueeze_193 = None
        unsqueeze_195 = torch.ops.aten.unsqueeze.default(unsqueeze_194, 3);  unsqueeze_194 = None
        mul_361 = torch.ops.aten.mul.Tensor(sub_46, unsqueeze_192);  sub_46 = unsqueeze_192 = None
        sub_48 = torch.ops.aten.sub.Tensor(where_3, mul_361);  where_3 = mul_361 = None
        sub_49 = torch.ops.aten.sub.Tensor(sub_48, unsqueeze_189);  sub_48 = unsqueeze_189 = None
        mul_362 = torch.ops.aten.mul.Tensor(sub_49, unsqueeze_195);  sub_49 = unsqueeze_195 = None
        mul_363 = torch.ops.aten.mul.Tensor(sum_4, squeeze_136);  sum_4 = squeeze_136 = None
        convolution_backward = torch.ops.aten.convolution_backward.default(mul_362, add_261, primals_304, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_362 = add_261 = primals_304 = None
        getitem_92 = convolution_backward[0]
        getitem_93 = convolution_backward[1];  convolution_backward = None
        sum_5 = torch.ops.aten.sum.dim_IntList(getitem_92, [0, 2, 3])
        sub_50 = torch.ops.aten.sub.Tensor(convolution_60, unsqueeze_198);  convolution_60 = unsqueeze_198 = None
        mul_364 = torch.ops.aten.mul.Tensor(getitem_92, sub_50)
        sum_6 = torch.ops.aten.sum.dim_IntList(mul_364, [0, 2, 3]);  mul_364 = None
        mul_365 = torch.ops.aten.mul.Tensor(sum_5, 0.01020408163265306)
        unsqueeze_199 = torch.ops.aten.unsqueeze.default(mul_365, 0);  mul_365 = None
        unsqueeze_200 = torch.ops.aten.unsqueeze.default(unsqueeze_199, 2);  unsqueeze_199 = None
        unsqueeze_201 = torch.ops.aten.unsqueeze.default(unsqueeze_200, 3);  unsqueeze_200 = None
        mul_366 = torch.ops.aten.mul.Tensor(sum_6, 0.01020408163265306)
        mul_367 = torch.ops.aten.mul.Tensor(squeeze_133, squeeze_133)
        mul_368 = torch.ops.aten.mul.Tensor(mul_366, mul_367);  mul_366 = mul_367 = None
        unsqueeze_202 = torch.ops.aten.unsqueeze.default(mul_368, 0);  mul_368 = None
        unsqueeze_203 = torch.ops.aten.unsqueeze.default(unsqueeze_202, 2);  unsqueeze_202 = None
        unsqueeze_204 = torch.ops.aten.unsqueeze.default(unsqueeze_203, 3);  unsqueeze_203 = None
        mul_369 = torch.ops.aten.mul.Tensor(squeeze_133, primals_302);  primals_302 = None
        unsqueeze_205 = torch.ops.aten.unsqueeze.default(mul_369, 0);  mul_369 = None
        unsqueeze_206 = torch.ops.aten.unsqueeze.default(unsqueeze_205, 2);  unsqueeze_205 = None
        unsqueeze_207 = torch.ops.aten.unsqueeze.default(unsqueeze_206, 3);  unsqueeze_206 = None
        mul_370 = torch.ops.aten.mul.Tensor(sub_50, unsqueeze_204);  sub_50 = unsqueeze_204 = None
        sub_52 = torch.ops.aten.sub.Tensor(getitem_92, mul_370);  mul_370 = None
        sub_53 = torch.ops.aten.sub.Tensor(sub_52, unsqueeze_201);  sub_52 = unsqueeze_201 = None
        mul_371 = torch.ops.aten.mul.Tensor(sub_53, unsqueeze_207);  sub_53 = unsqueeze_207 = None
        mul_372 = torch.ops.aten.mul.Tensor(sum_6, squeeze_133);  sum_6 = squeeze_133 = None
        convolution_backward_1 = torch.ops.aten.convolution_backward.default(mul_371, mul_334, primals_298, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_371 = mul_334 = primals_298 = None
        getitem_95 = convolution_backward_1[0]
        getitem_96 = convolution_backward_1[1];  convolution_backward_1 = None
        add_255 = torch.ops.aten.add.Tensor(convolution_59, 3)
        clamp_min_26 = torch.ops.aten.clamp_min.default(add_255, 0);  add_255 = None
        clamp_max_26 = torch.ops.aten.clamp_max.default(clamp_min_26, 6);  clamp_min_26 = None
        div_26 = torch.ops.aten.div.Tensor(clamp_max_26, 6);  clamp_max_26 = None
        mul_373 = torch.ops.aten.mul.Tensor(getitem_95, div_26);  div_26 = None
        sub_43 = torch.ops.aten.sub.Tensor(convolution_57, getitem_87)
        mul_326 = torch.ops.aten.mul.Tensor(sub_43, rsqrt_43);  sub_43 = None
        unsqueeze_172 = torch.ops.aten.unsqueeze.default(primals_292, -1)
        unsqueeze_173 = torch.ops.aten.unsqueeze.default(unsqueeze_172, -1);  unsqueeze_172 = None
        mul_332 = torch.ops.aten.mul.Tensor(mul_326, unsqueeze_173);  mul_326 = unsqueeze_173 = None
        unsqueeze_174 = torch.ops.aten.unsqueeze.default(primals_293, -1);  primals_293 = None
        unsqueeze_175 = torch.ops.aten.unsqueeze.default(unsqueeze_174, -1);  unsqueeze_174 = None
        add_253 = torch.ops.aten.add.Tensor(mul_332, unsqueeze_175);  mul_332 = unsqueeze_175 = None
        add_254 = torch.ops.aten.add.Tensor(add_253, 3)
        clamp_min_25 = torch.ops.aten.clamp_min.default(add_254, 0);  add_254 = None
        clamp_max_25 = torch.ops.aten.clamp_max.default(clamp_min_25, 6);  clamp_min_25 = None
        mul_333 = torch.ops.aten.mul.Tensor(add_253, clamp_max_25);  clamp_max_25 = None
        div_25 = torch.ops.aten.div.Tensor(mul_333, 6);  mul_333 = None
        mul_374 = torch.ops.aten.mul.Tensor(getitem_95, div_25);  getitem_95 = div_25 = None
        sum_7 = torch.ops.aten.sum.dim_IntList(mul_374, [2, 3], True);  mul_374 = None
        gt = torch.ops.aten.gt.Scalar(convolution_59, -3.0)
        lt_3 = torch.ops.aten.lt.Scalar(convolution_59, 3.0);  convolution_59 = None
        bitwise_and = torch.ops.aten.bitwise_and.Tensor(gt, lt_3);  gt = lt_3 = None
        mul_375 = torch.ops.aten.mul.Tensor(sum_7, 0.16666666666666666);  sum_7 = None
        where_4 = torch.ops.aten.where.self(bitwise_and, mul_375, full_default);  bitwise_and = mul_375 = None
        sum_8 = torch.ops.aten.sum.dim_IntList(where_4, [0, 2, 3])
        convolution_backward_2 = torch.ops.aten.convolution_backward.default(where_4, relu_18, primals_296, [960], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  where_4 = primals_296 = None
        getitem_98 = convolution_backward_2[0]
        getitem_99 = convolution_backward_2[1];  convolution_backward_2 = None
        le_2 = torch.ops.aten.le.Scalar(relu_18, 0);  relu_18 = None
        where_5 = torch.ops.aten.where.self(le_2, full_default, getitem_98);  le_2 = getitem_98 = None
        sum_9 = torch.ops.aten.sum.dim_IntList(where_5, [0, 2, 3])
        convolution_backward_3 = torch.ops.aten.convolution_backward.default(where_5, mean_7, primals_294, [240], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  where_5 = mean_7 = primals_294 = None
        getitem_101 = convolution_backward_3[0]
        getitem_102 = convolution_backward_3[1];  convolution_backward_3 = None
        expand_1 = torch.ops.aten.expand.default(getitem_101, [2, 960, 7, 7]);  getitem_101 = None
        div_33 = torch.ops.aten.div.Scalar(expand_1, 49);  expand_1 = None
        add_271 = torch.ops.aten.add.Tensor(mul_373, div_33);  mul_373 = div_33 = None
        le_3 = torch.ops.aten.le.Scalar(add_253, -3)
        lt_4 = torch.ops.aten.lt.Scalar(add_253, 3)
        div_34 = torch.ops.aten.div.Tensor(add_253, 3);  add_253 = None
        add_272 = torch.ops.aten.add.Tensor(div_34, 0.5);  div_34 = None
        mul_376 = torch.ops.aten.mul.Tensor(add_271, add_272);  add_272 = None
        where_6 = torch.ops.aten.where.self(lt_4, mul_376, add_271);  lt_4 = mul_376 = add_271 = None
        where_7 = torch.ops.aten.where.self(le_3, full_default, where_6);  le_3 = where_6 = None
        squeeze_129 = torch.ops.aten.squeeze.dims(getitem_87, [0, 2, 3]);  getitem_87 = None
        unsqueeze_208 = torch.ops.aten.unsqueeze.default(squeeze_129, 0);  squeeze_129 = None
        unsqueeze_209 = torch.ops.aten.unsqueeze.default(unsqueeze_208, 2);  unsqueeze_208 = None
        unsqueeze_210 = torch.ops.aten.unsqueeze.default(unsqueeze_209, 3);  unsqueeze_209 = None
        sum_10 = torch.ops.aten.sum.dim_IntList(where_7, [0, 2, 3])
        sub_54 = torch.ops.aten.sub.Tensor(convolution_57, unsqueeze_210);  convolution_57 = unsqueeze_210 = None
        mul_377 = torch.ops.aten.mul.Tensor(where_7, sub_54)
        sum_11 = torch.ops.aten.sum.dim_IntList(mul_377, [0, 2, 3]);  mul_377 = None
        mul_378 = torch.ops.aten.mul.Tensor(sum_10, 0.01020408163265306)
        unsqueeze_211 = torch.ops.aten.unsqueeze.default(mul_378, 0);  mul_378 = None
        unsqueeze_212 = torch.ops.aten.unsqueeze.default(unsqueeze_211, 2);  unsqueeze_211 = None
        unsqueeze_213 = torch.ops.aten.unsqueeze.default(unsqueeze_212, 3);  unsqueeze_212 = None
        mul_379 = torch.ops.aten.mul.Tensor(sum_11, 0.01020408163265306)
        squeeze_130 = torch.ops.aten.squeeze.dims(rsqrt_43, [0, 2, 3]);  rsqrt_43 = None
        mul_380 = torch.ops.aten.mul.Tensor(squeeze_130, squeeze_130)
        mul_381 = torch.ops.aten.mul.Tensor(mul_379, mul_380);  mul_379 = mul_380 = None
        unsqueeze_214 = torch.ops.aten.unsqueeze.default(mul_381, 0);  mul_381 = None
        unsqueeze_215 = torch.ops.aten.unsqueeze.default(unsqueeze_214, 2);  unsqueeze_214 = None
        unsqueeze_216 = torch.ops.aten.unsqueeze.default(unsqueeze_215, 3);  unsqueeze_215 = None
        mul_382 = torch.ops.aten.mul.Tensor(squeeze_130, primals_292);  primals_292 = None
        unsqueeze_217 = torch.ops.aten.unsqueeze.default(mul_382, 0);  mul_382 = None
        unsqueeze_218 = torch.ops.aten.unsqueeze.default(unsqueeze_217, 2);  unsqueeze_217 = None
        unsqueeze_219 = torch.ops.aten.unsqueeze.default(unsqueeze_218, 3);  unsqueeze_218 = None
        mul_383 = torch.ops.aten.mul.Tensor(sub_54, unsqueeze_216);  sub_54 = unsqueeze_216 = None
        sub_56 = torch.ops.aten.sub.Tensor(where_7, mul_383);  where_7 = mul_383 = None
        sub_57 = torch.ops.aten.sub.Tensor(sub_56, unsqueeze_213);  sub_56 = unsqueeze_213 = None
        mul_384 = torch.ops.aten.mul.Tensor(sub_57, unsqueeze_219);  sub_57 = unsqueeze_219 = None
        mul_385 = torch.ops.aten.mul.Tensor(sum_11, squeeze_130);  sum_11 = squeeze_130 = None
        convolution_backward_4 = torch.ops.aten.convolution_backward.default(mul_384, div_24, primals_288, [0], [1, 1], [2, 2], [1, 1], False, [0, 0], 960, [True, True, False]);  mul_384 = div_24 = primals_288 = None
        getitem_104 = convolution_backward_4[0]
        getitem_105 = convolution_backward_4[1];  convolution_backward_4 = None
        sub_42 = torch.ops.aten.sub.Tensor(convolution_56, getitem_85)
        mul_318 = torch.ops.aten.mul.Tensor(sub_42, rsqrt_42);  sub_42 = None
        unsqueeze_168 = torch.ops.aten.unsqueeze.default(primals_286, -1)
        unsqueeze_169 = torch.ops.aten.unsqueeze.default(unsqueeze_168, -1);  unsqueeze_168 = None
        mul_324 = torch.ops.aten.mul.Tensor(mul_318, unsqueeze_169);  mul_318 = unsqueeze_169 = None
        unsqueeze_170 = torch.ops.aten.unsqueeze.default(primals_287, -1);  primals_287 = None
        unsqueeze_171 = torch.ops.aten.unsqueeze.default(unsqueeze_170, -1);  unsqueeze_170 = None
        add_247 = torch.ops.aten.add.Tensor(mul_324, unsqueeze_171);  mul_324 = unsqueeze_171 = None
        le_4 = torch.ops.aten.le.Scalar(add_247, -3)
        lt_5 = torch.ops.aten.lt.Scalar(add_247, 3)
        div_35 = torch.ops.aten.div.Tensor(add_247, 3);  add_247 = None
        add_273 = torch.ops.aten.add.Tensor(div_35, 0.5);  div_35 = None
        mul_386 = torch.ops.aten.mul.Tensor(getitem_104, add_273);  add_273 = None
        where_8 = torch.ops.aten.where.self(lt_5, mul_386, getitem_104);  lt_5 = mul_386 = getitem_104 = None
        where_9 = torch.ops.aten.where.self(le_4, full_default, where_8);  le_4 = where_8 = None
        squeeze_126 = torch.ops.aten.squeeze.dims(getitem_85, [0, 2, 3]);  getitem_85 = None
        unsqueeze_220 = torch.ops.aten.unsqueeze.default(squeeze_126, 0);  squeeze_126 = None
        unsqueeze_221 = torch.ops.aten.unsqueeze.default(unsqueeze_220, 2);  unsqueeze_220 = None
        unsqueeze_222 = torch.ops.aten.unsqueeze.default(unsqueeze_221, 3);  unsqueeze_221 = None
        sum_12 = torch.ops.aten.sum.dim_IntList(where_9, [0, 2, 3])
        sub_58 = torch.ops.aten.sub.Tensor(convolution_56, unsqueeze_222);  convolution_56 = unsqueeze_222 = None
        mul_387 = torch.ops.aten.mul.Tensor(where_9, sub_58)
        sum_13 = torch.ops.aten.sum.dim_IntList(mul_387, [0, 2, 3]);  mul_387 = None
        mul_388 = torch.ops.aten.mul.Tensor(sum_12, 0.01020408163265306)
        unsqueeze_223 = torch.ops.aten.unsqueeze.default(mul_388, 0);  mul_388 = None
        unsqueeze_224 = torch.ops.aten.unsqueeze.default(unsqueeze_223, 2);  unsqueeze_223 = None
        unsqueeze_225 = torch.ops.aten.unsqueeze.default(unsqueeze_224, 3);  unsqueeze_224 = None
        mul_389 = torch.ops.aten.mul.Tensor(sum_13, 0.01020408163265306)
        squeeze_127 = torch.ops.aten.squeeze.dims(rsqrt_42, [0, 2, 3]);  rsqrt_42 = None
        mul_390 = torch.ops.aten.mul.Tensor(squeeze_127, squeeze_127)
        mul_391 = torch.ops.aten.mul.Tensor(mul_389, mul_390);  mul_389 = mul_390 = None
        unsqueeze_226 = torch.ops.aten.unsqueeze.default(mul_391, 0);  mul_391 = None
        unsqueeze_227 = torch.ops.aten.unsqueeze.default(unsqueeze_226, 2);  unsqueeze_226 = None
        unsqueeze_228 = torch.ops.aten.unsqueeze.default(unsqueeze_227, 3);  unsqueeze_227 = None
        mul_392 = torch.ops.aten.mul.Tensor(squeeze_127, primals_286);  primals_286 = None
        unsqueeze_229 = torch.ops.aten.unsqueeze.default(mul_392, 0);  mul_392 = None
        unsqueeze_230 = torch.ops.aten.unsqueeze.default(unsqueeze_229, 2);  unsqueeze_229 = None
        unsqueeze_231 = torch.ops.aten.unsqueeze.default(unsqueeze_230, 3);  unsqueeze_230 = None
        mul_393 = torch.ops.aten.mul.Tensor(sub_58, unsqueeze_228);  sub_58 = unsqueeze_228 = None
        sub_60 = torch.ops.aten.sub.Tensor(where_9, mul_393);  where_9 = mul_393 = None
        sub_61 = torch.ops.aten.sub.Tensor(sub_60, unsqueeze_225);  sub_60 = unsqueeze_225 = None
        mul_394 = torch.ops.aten.mul.Tensor(sub_61, unsqueeze_231);  sub_61 = unsqueeze_231 = None
        mul_395 = torch.ops.aten.mul.Tensor(sum_13, squeeze_127);  sum_13 = squeeze_127 = None
        convolution_backward_5 = torch.ops.aten.convolution_backward.default(mul_394, add_242, primals_282, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_394 = add_242 = primals_282 = None
        getitem_107 = convolution_backward_5[0]
        getitem_108 = convolution_backward_5[1];  convolution_backward_5 = None
        add_274 = torch.ops.aten.add.Tensor(getitem_92, getitem_107);  getitem_92 = getitem_107 = None
        sum_14 = torch.ops.aten.sum.dim_IntList(add_274, [0, 2, 3])
        sub_62 = torch.ops.aten.sub.Tensor(convolution_55, unsqueeze_234);  convolution_55 = unsqueeze_234 = None
        mul_396 = torch.ops.aten.mul.Tensor(add_274, sub_62)
        sum_15 = torch.ops.aten.sum.dim_IntList(mul_396, [0, 2, 3]);  mul_396 = None
        mul_397 = torch.ops.aten.mul.Tensor(sum_14, 0.01020408163265306)
        unsqueeze_235 = torch.ops.aten.unsqueeze.default(mul_397, 0);  mul_397 = None
        unsqueeze_236 = torch.ops.aten.unsqueeze.default(unsqueeze_235, 2);  unsqueeze_235 = None
        unsqueeze_237 = torch.ops.aten.unsqueeze.default(unsqueeze_236, 3);  unsqueeze_236 = None
        mul_398 = torch.ops.aten.mul.Tensor(sum_15, 0.01020408163265306)
        mul_399 = torch.ops.aten.mul.Tensor(squeeze_124, squeeze_124)
        mul_400 = torch.ops.aten.mul.Tensor(mul_398, mul_399);  mul_398 = mul_399 = None
        unsqueeze_238 = torch.ops.aten.unsqueeze.default(mul_400, 0);  mul_400 = None
        unsqueeze_239 = torch.ops.aten.unsqueeze.default(unsqueeze_238, 2);  unsqueeze_238 = None
        unsqueeze_240 = torch.ops.aten.unsqueeze.default(unsqueeze_239, 3);  unsqueeze_239 = None
        mul_401 = torch.ops.aten.mul.Tensor(squeeze_124, primals_280);  primals_280 = None
        unsqueeze_241 = torch.ops.aten.unsqueeze.default(mul_401, 0);  mul_401 = None
        unsqueeze_242 = torch.ops.aten.unsqueeze.default(unsqueeze_241, 2);  unsqueeze_241 = None
        unsqueeze_243 = torch.ops.aten.unsqueeze.default(unsqueeze_242, 3);  unsqueeze_242 = None
        mul_402 = torch.ops.aten.mul.Tensor(sub_62, unsqueeze_240);  sub_62 = unsqueeze_240 = None
        sub_64 = torch.ops.aten.sub.Tensor(add_274, mul_402);  mul_402 = None
        sub_65 = torch.ops.aten.sub.Tensor(sub_64, unsqueeze_237);  sub_64 = unsqueeze_237 = None
        mul_403 = torch.ops.aten.mul.Tensor(sub_65, unsqueeze_243);  sub_65 = unsqueeze_243 = None
        mul_404 = torch.ops.aten.mul.Tensor(sum_15, squeeze_124);  sum_15 = squeeze_124 = None
        convolution_backward_6 = torch.ops.aten.convolution_backward.default(mul_403, mul_310, primals_276, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_403 = mul_310 = primals_276 = None
        getitem_110 = convolution_backward_6[0]
        getitem_111 = convolution_backward_6[1];  convolution_backward_6 = None
        add_236 = torch.ops.aten.add.Tensor(convolution_54, 3)
        clamp_min_23 = torch.ops.aten.clamp_min.default(add_236, 0);  add_236 = None
        clamp_max_23 = torch.ops.aten.clamp_max.default(clamp_min_23, 6);  clamp_min_23 = None
        div_23 = torch.ops.aten.div.Tensor(clamp_max_23, 6);  clamp_max_23 = None
        mul_405 = torch.ops.aten.mul.Tensor(getitem_110, div_23);  div_23 = None
        sub_40 = torch.ops.aten.sub.Tensor(convolution_52, getitem_81)
        mul_302 = torch.ops.aten.mul.Tensor(sub_40, rsqrt_40);  sub_40 = None
        unsqueeze_160 = torch.ops.aten.unsqueeze.default(primals_270, -1)
        unsqueeze_161 = torch.ops.aten.unsqueeze.default(unsqueeze_160, -1);  unsqueeze_160 = None
        mul_308 = torch.ops.aten.mul.Tensor(mul_302, unsqueeze_161);  mul_302 = unsqueeze_161 = None
        unsqueeze_162 = torch.ops.aten.unsqueeze.default(primals_271, -1);  primals_271 = None
        unsqueeze_163 = torch.ops.aten.unsqueeze.default(unsqueeze_162, -1);  unsqueeze_162 = None
        add_234 = torch.ops.aten.add.Tensor(mul_308, unsqueeze_163);  mul_308 = unsqueeze_163 = None
        add_235 = torch.ops.aten.add.Tensor(add_234, 3)
        clamp_min_22 = torch.ops.aten.clamp_min.default(add_235, 0);  add_235 = None
        clamp_max_22 = torch.ops.aten.clamp_max.default(clamp_min_22, 6);  clamp_min_22 = None
        mul_309 = torch.ops.aten.mul.Tensor(add_234, clamp_max_22);  clamp_max_22 = None
        div_22 = torch.ops.aten.div.Tensor(mul_309, 6);  mul_309 = None
        mul_406 = torch.ops.aten.mul.Tensor(getitem_110, div_22);  getitem_110 = div_22 = None
        sum_16 = torch.ops.aten.sum.dim_IntList(mul_406, [2, 3], True);  mul_406 = None
        gt_1 = torch.ops.aten.gt.Scalar(convolution_54, -3.0)
        lt_6 = torch.ops.aten.lt.Scalar(convolution_54, 3.0);  convolution_54 = None
        bitwise_and_1 = torch.ops.aten.bitwise_and.Tensor(gt_1, lt_6);  gt_1 = lt_6 = None
        mul_407 = torch.ops.aten.mul.Tensor(sum_16, 0.16666666666666666);  sum_16 = None
        where_10 = torch.ops.aten.where.self(bitwise_and_1, mul_407, full_default);  bitwise_and_1 = mul_407 = None
        sum_17 = torch.ops.aten.sum.dim_IntList(where_10, [0, 2, 3])
        convolution_backward_7 = torch.ops.aten.convolution_backward.default(where_10, relu_17, primals_274, [960], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  where_10 = primals_274 = None
        getitem_113 = convolution_backward_7[0]
        getitem_114 = convolution_backward_7[1];  convolution_backward_7 = None
        le_5 = torch.ops.aten.le.Scalar(relu_17, 0);  relu_17 = None
        where_11 = torch.ops.aten.where.self(le_5, full_default, getitem_113);  le_5 = getitem_113 = None
        sum_18 = torch.ops.aten.sum.dim_IntList(where_11, [0, 2, 3])
        convolution_backward_8 = torch.ops.aten.convolution_backward.default(where_11, mean_6, primals_272, [240], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  where_11 = mean_6 = primals_272 = None
        getitem_116 = convolution_backward_8[0]
        getitem_117 = convolution_backward_8[1];  convolution_backward_8 = None
        expand_2 = torch.ops.aten.expand.default(getitem_116, [2, 960, 7, 7]);  getitem_116 = None
        div_36 = torch.ops.aten.div.Scalar(expand_2, 49);  expand_2 = None
        add_275 = torch.ops.aten.add.Tensor(mul_405, div_36);  mul_405 = div_36 = None
        le_6 = torch.ops.aten.le.Scalar(add_234, -3)
        lt_7 = torch.ops.aten.lt.Scalar(add_234, 3)
        div_37 = torch.ops.aten.div.Tensor(add_234, 3);  add_234 = None
        add_276 = torch.ops.aten.add.Tensor(div_37, 0.5);  div_37 = None
        mul_408 = torch.ops.aten.mul.Tensor(add_275, add_276);  add_276 = None
        where_12 = torch.ops.aten.where.self(lt_7, mul_408, add_275);  lt_7 = mul_408 = add_275 = None
        where_13 = torch.ops.aten.where.self(le_6, full_default, where_12);  le_6 = where_12 = None
        squeeze_120 = torch.ops.aten.squeeze.dims(getitem_81, [0, 2, 3]);  getitem_81 = None
        unsqueeze_244 = torch.ops.aten.unsqueeze.default(squeeze_120, 0);  squeeze_120 = None
        unsqueeze_245 = torch.ops.aten.unsqueeze.default(unsqueeze_244, 2);  unsqueeze_244 = None
        unsqueeze_246 = torch.ops.aten.unsqueeze.default(unsqueeze_245, 3);  unsqueeze_245 = None
        sum_19 = torch.ops.aten.sum.dim_IntList(where_13, [0, 2, 3])
        sub_66 = torch.ops.aten.sub.Tensor(convolution_52, unsqueeze_246);  convolution_52 = unsqueeze_246 = None
        mul_409 = torch.ops.aten.mul.Tensor(where_13, sub_66)
        sum_20 = torch.ops.aten.sum.dim_IntList(mul_409, [0, 2, 3]);  mul_409 = None
        mul_410 = torch.ops.aten.mul.Tensor(sum_19, 0.01020408163265306)
        unsqueeze_247 = torch.ops.aten.unsqueeze.default(mul_410, 0);  mul_410 = None
        unsqueeze_248 = torch.ops.aten.unsqueeze.default(unsqueeze_247, 2);  unsqueeze_247 = None
        unsqueeze_249 = torch.ops.aten.unsqueeze.default(unsqueeze_248, 3);  unsqueeze_248 = None
        mul_411 = torch.ops.aten.mul.Tensor(sum_20, 0.01020408163265306)
        squeeze_121 = torch.ops.aten.squeeze.dims(rsqrt_40, [0, 2, 3]);  rsqrt_40 = None
        mul_412 = torch.ops.aten.mul.Tensor(squeeze_121, squeeze_121)
        mul_413 = torch.ops.aten.mul.Tensor(mul_411, mul_412);  mul_411 = mul_412 = None
        unsqueeze_250 = torch.ops.aten.unsqueeze.default(mul_413, 0);  mul_413 = None
        unsqueeze_251 = torch.ops.aten.unsqueeze.default(unsqueeze_250, 2);  unsqueeze_250 = None
        unsqueeze_252 = torch.ops.aten.unsqueeze.default(unsqueeze_251, 3);  unsqueeze_251 = None
        mul_414 = torch.ops.aten.mul.Tensor(squeeze_121, primals_270);  primals_270 = None
        unsqueeze_253 = torch.ops.aten.unsqueeze.default(mul_414, 0);  mul_414 = None
        unsqueeze_254 = torch.ops.aten.unsqueeze.default(unsqueeze_253, 2);  unsqueeze_253 = None
        unsqueeze_255 = torch.ops.aten.unsqueeze.default(unsqueeze_254, 3);  unsqueeze_254 = None
        mul_415 = torch.ops.aten.mul.Tensor(sub_66, unsqueeze_252);  sub_66 = unsqueeze_252 = None
        sub_68 = torch.ops.aten.sub.Tensor(where_13, mul_415);  where_13 = mul_415 = None
        sub_69 = torch.ops.aten.sub.Tensor(sub_68, unsqueeze_249);  sub_68 = unsqueeze_249 = None
        mul_416 = torch.ops.aten.mul.Tensor(sub_69, unsqueeze_255);  sub_69 = unsqueeze_255 = None
        mul_417 = torch.ops.aten.mul.Tensor(sum_20, squeeze_121);  sum_20 = squeeze_121 = None
        convolution_backward_9 = torch.ops.aten.convolution_backward.default(mul_416, div_21, primals_266, [0], [1, 1], [2, 2], [1, 1], False, [0, 0], 960, [True, True, False]);  mul_416 = div_21 = primals_266 = None
        getitem_119 = convolution_backward_9[0]
        getitem_120 = convolution_backward_9[1];  convolution_backward_9 = None
        sub_39 = torch.ops.aten.sub.Tensor(convolution_51, getitem_79)
        mul_294 = torch.ops.aten.mul.Tensor(sub_39, rsqrt_39);  sub_39 = None
        unsqueeze_156 = torch.ops.aten.unsqueeze.default(primals_264, -1)
        unsqueeze_157 = torch.ops.aten.unsqueeze.default(unsqueeze_156, -1);  unsqueeze_156 = None
        mul_300 = torch.ops.aten.mul.Tensor(mul_294, unsqueeze_157);  mul_294 = unsqueeze_157 = None
        unsqueeze_158 = torch.ops.aten.unsqueeze.default(primals_265, -1);  primals_265 = None
        unsqueeze_159 = torch.ops.aten.unsqueeze.default(unsqueeze_158, -1);  unsqueeze_158 = None
        add_228 = torch.ops.aten.add.Tensor(mul_300, unsqueeze_159);  mul_300 = unsqueeze_159 = None
        le_7 = torch.ops.aten.le.Scalar(add_228, -3)
        lt_8 = torch.ops.aten.lt.Scalar(add_228, 3)
        div_38 = torch.ops.aten.div.Tensor(add_228, 3);  add_228 = None
        add_277 = torch.ops.aten.add.Tensor(div_38, 0.5);  div_38 = None
        mul_418 = torch.ops.aten.mul.Tensor(getitem_119, add_277);  add_277 = None
        where_14 = torch.ops.aten.where.self(lt_8, mul_418, getitem_119);  lt_8 = mul_418 = getitem_119 = None
        where_15 = torch.ops.aten.where.self(le_7, full_default, where_14);  le_7 = where_14 = None
        squeeze_117 = torch.ops.aten.squeeze.dims(getitem_79, [0, 2, 3]);  getitem_79 = None
        unsqueeze_256 = torch.ops.aten.unsqueeze.default(squeeze_117, 0);  squeeze_117 = None
        unsqueeze_257 = torch.ops.aten.unsqueeze.default(unsqueeze_256, 2);  unsqueeze_256 = None
        unsqueeze_258 = torch.ops.aten.unsqueeze.default(unsqueeze_257, 3);  unsqueeze_257 = None
        sum_21 = torch.ops.aten.sum.dim_IntList(where_15, [0, 2, 3])
        sub_70 = torch.ops.aten.sub.Tensor(convolution_51, unsqueeze_258);  convolution_51 = unsqueeze_258 = None
        mul_419 = torch.ops.aten.mul.Tensor(where_15, sub_70)
        sum_22 = torch.ops.aten.sum.dim_IntList(mul_419, [0, 2, 3]);  mul_419 = None
        mul_420 = torch.ops.aten.mul.Tensor(sum_21, 0.01020408163265306)
        unsqueeze_259 = torch.ops.aten.unsqueeze.default(mul_420, 0);  mul_420 = None
        unsqueeze_260 = torch.ops.aten.unsqueeze.default(unsqueeze_259, 2);  unsqueeze_259 = None
        unsqueeze_261 = torch.ops.aten.unsqueeze.default(unsqueeze_260, 3);  unsqueeze_260 = None
        mul_421 = torch.ops.aten.mul.Tensor(sum_22, 0.01020408163265306)
        squeeze_118 = torch.ops.aten.squeeze.dims(rsqrt_39, [0, 2, 3]);  rsqrt_39 = None
        mul_422 = torch.ops.aten.mul.Tensor(squeeze_118, squeeze_118)
        mul_423 = torch.ops.aten.mul.Tensor(mul_421, mul_422);  mul_421 = mul_422 = None
        unsqueeze_262 = torch.ops.aten.unsqueeze.default(mul_423, 0);  mul_423 = None
        unsqueeze_263 = torch.ops.aten.unsqueeze.default(unsqueeze_262, 2);  unsqueeze_262 = None
        unsqueeze_264 = torch.ops.aten.unsqueeze.default(unsqueeze_263, 3);  unsqueeze_263 = None
        mul_424 = torch.ops.aten.mul.Tensor(squeeze_118, primals_264);  primals_264 = None
        unsqueeze_265 = torch.ops.aten.unsqueeze.default(mul_424, 0);  mul_424 = None
        unsqueeze_266 = torch.ops.aten.unsqueeze.default(unsqueeze_265, 2);  unsqueeze_265 = None
        unsqueeze_267 = torch.ops.aten.unsqueeze.default(unsqueeze_266, 3);  unsqueeze_266 = None
        mul_425 = torch.ops.aten.mul.Tensor(sub_70, unsqueeze_264);  sub_70 = unsqueeze_264 = None
        sub_72 = torch.ops.aten.sub.Tensor(where_15, mul_425);  where_15 = mul_425 = None
        sub_73 = torch.ops.aten.sub.Tensor(sub_72, unsqueeze_261);  sub_72 = unsqueeze_261 = None
        mul_426 = torch.ops.aten.mul.Tensor(sub_73, unsqueeze_267);  sub_73 = unsqueeze_267 = None
        mul_427 = torch.ops.aten.mul.Tensor(sum_22, squeeze_118);  sum_22 = squeeze_118 = None
        convolution_backward_10 = torch.ops.aten.convolution_backward.default(mul_426, add_223, primals_260, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_426 = add_223 = primals_260 = None
        getitem_122 = convolution_backward_10[0]
        getitem_123 = convolution_backward_10[1];  convolution_backward_10 = None
        add_278 = torch.ops.aten.add.Tensor(add_274, getitem_122);  add_274 = getitem_122 = None
        sum_23 = torch.ops.aten.sum.dim_IntList(add_278, [0, 2, 3])
        sub_74 = torch.ops.aten.sub.Tensor(convolution_50, unsqueeze_270);  convolution_50 = unsqueeze_270 = None
        mul_428 = torch.ops.aten.mul.Tensor(add_278, sub_74)
        sum_24 = torch.ops.aten.sum.dim_IntList(mul_428, [0, 2, 3]);  mul_428 = None
        mul_429 = torch.ops.aten.mul.Tensor(sum_23, 0.01020408163265306)
        unsqueeze_271 = torch.ops.aten.unsqueeze.default(mul_429, 0);  mul_429 = None
        unsqueeze_272 = torch.ops.aten.unsqueeze.default(unsqueeze_271, 2);  unsqueeze_271 = None
        unsqueeze_273 = torch.ops.aten.unsqueeze.default(unsqueeze_272, 3);  unsqueeze_272 = None
        mul_430 = torch.ops.aten.mul.Tensor(sum_24, 0.01020408163265306)
        mul_431 = torch.ops.aten.mul.Tensor(squeeze_115, squeeze_115)
        mul_432 = torch.ops.aten.mul.Tensor(mul_430, mul_431);  mul_430 = mul_431 = None
        unsqueeze_274 = torch.ops.aten.unsqueeze.default(mul_432, 0);  mul_432 = None
        unsqueeze_275 = torch.ops.aten.unsqueeze.default(unsqueeze_274, 2);  unsqueeze_274 = None
        unsqueeze_276 = torch.ops.aten.unsqueeze.default(unsqueeze_275, 3);  unsqueeze_275 = None
        mul_433 = torch.ops.aten.mul.Tensor(squeeze_115, primals_258);  primals_258 = None
        unsqueeze_277 = torch.ops.aten.unsqueeze.default(mul_433, 0);  mul_433 = None
        unsqueeze_278 = torch.ops.aten.unsqueeze.default(unsqueeze_277, 2);  unsqueeze_277 = None
        unsqueeze_279 = torch.ops.aten.unsqueeze.default(unsqueeze_278, 3);  unsqueeze_278 = None
        mul_434 = torch.ops.aten.mul.Tensor(sub_74, unsqueeze_276);  sub_74 = unsqueeze_276 = None
        sub_76 = torch.ops.aten.sub.Tensor(add_278, mul_434);  add_278 = mul_434 = None
        sub_77 = torch.ops.aten.sub.Tensor(sub_76, unsqueeze_273);  sub_76 = unsqueeze_273 = None
        mul_435 = torch.ops.aten.mul.Tensor(sub_77, unsqueeze_279);  sub_77 = unsqueeze_279 = None
        mul_436 = torch.ops.aten.mul.Tensor(sum_24, squeeze_115);  sum_24 = squeeze_115 = None
        convolution_backward_11 = torch.ops.aten.convolution_backward.default(mul_435, mul_286, primals_254, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_435 = mul_286 = primals_254 = None
        getitem_125 = convolution_backward_11[0]
        getitem_126 = convolution_backward_11[1];  convolution_backward_11 = None
        add_218 = torch.ops.aten.add.Tensor(convolution_49, 3)
        clamp_min_20 = torch.ops.aten.clamp_min.default(add_218, 0);  add_218 = None
        clamp_max_20 = torch.ops.aten.clamp_max.default(clamp_min_20, 6);  clamp_min_20 = None
        div_20 = torch.ops.aten.div.Tensor(clamp_max_20, 6);  clamp_max_20 = None
        mul_437 = torch.ops.aten.mul.Tensor(getitem_125, div_20);  div_20 = None
        sub_37 = torch.ops.aten.sub.Tensor(convolution_47, getitem_75)
        mul_278 = torch.ops.aten.mul.Tensor(sub_37, rsqrt_37);  sub_37 = None
        unsqueeze_148 = torch.ops.aten.unsqueeze.default(primals_248, -1)
        unsqueeze_149 = torch.ops.aten.unsqueeze.default(unsqueeze_148, -1);  unsqueeze_148 = None
        mul_284 = torch.ops.aten.mul.Tensor(mul_278, unsqueeze_149);  mul_278 = unsqueeze_149 = None
        unsqueeze_150 = torch.ops.aten.unsqueeze.default(primals_249, -1);  primals_249 = None
        unsqueeze_151 = torch.ops.aten.unsqueeze.default(unsqueeze_150, -1);  unsqueeze_150 = None
        add_216 = torch.ops.aten.add.Tensor(mul_284, unsqueeze_151);  mul_284 = unsqueeze_151 = None
        add_217 = torch.ops.aten.add.Tensor(add_216, 3)
        clamp_min_19 = torch.ops.aten.clamp_min.default(add_217, 0);  add_217 = None
        clamp_max_19 = torch.ops.aten.clamp_max.default(clamp_min_19, 6);  clamp_min_19 = None
        mul_285 = torch.ops.aten.mul.Tensor(add_216, clamp_max_19);  clamp_max_19 = None
        div_19 = torch.ops.aten.div.Tensor(mul_285, 6);  mul_285 = None
        mul_438 = torch.ops.aten.mul.Tensor(getitem_125, div_19);  getitem_125 = div_19 = None
        sum_25 = torch.ops.aten.sum.dim_IntList(mul_438, [2, 3], True);  mul_438 = None
        gt_2 = torch.ops.aten.gt.Scalar(convolution_49, -3.0)
        lt_9 = torch.ops.aten.lt.Scalar(convolution_49, 3.0);  convolution_49 = None
        bitwise_and_2 = torch.ops.aten.bitwise_and.Tensor(gt_2, lt_9);  gt_2 = lt_9 = None
        mul_439 = torch.ops.aten.mul.Tensor(sum_25, 0.16666666666666666);  sum_25 = None
        where_16 = torch.ops.aten.where.self(bitwise_and_2, mul_439, full_default);  bitwise_and_2 = mul_439 = None
        sum_26 = torch.ops.aten.sum.dim_IntList(where_16, [0, 2, 3])
        convolution_backward_12 = torch.ops.aten.convolution_backward.default(where_16, relu_16, primals_252, [672], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  where_16 = primals_252 = None
        getitem_128 = convolution_backward_12[0]
        getitem_129 = convolution_backward_12[1];  convolution_backward_12 = None
        le_8 = torch.ops.aten.le.Scalar(relu_16, 0);  relu_16 = None
        where_17 = torch.ops.aten.where.self(le_8, full_default, getitem_128);  le_8 = getitem_128 = None
        sum_27 = torch.ops.aten.sum.dim_IntList(where_17, [0, 2, 3])
        convolution_backward_13 = torch.ops.aten.convolution_backward.default(where_17, mean_5, primals_250, [168], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  where_17 = mean_5 = primals_250 = None
        getitem_131 = convolution_backward_13[0]
        getitem_132 = convolution_backward_13[1];  convolution_backward_13 = None
        expand_3 = torch.ops.aten.expand.default(getitem_131, [2, 672, 7, 7]);  getitem_131 = None
        div_39 = torch.ops.aten.div.Scalar(expand_3, 49);  expand_3 = None
        add_279 = torch.ops.aten.add.Tensor(mul_437, div_39);  mul_437 = div_39 = None
        le_9 = torch.ops.aten.le.Scalar(add_216, -3)
        lt_10 = torch.ops.aten.lt.Scalar(add_216, 3)
        div_40 = torch.ops.aten.div.Tensor(add_216, 3);  add_216 = None
        add_280 = torch.ops.aten.add.Tensor(div_40, 0.5);  div_40 = None
        mul_440 = torch.ops.aten.mul.Tensor(add_279, add_280);  add_280 = None
        where_18 = torch.ops.aten.where.self(lt_10, mul_440, add_279);  lt_10 = mul_440 = add_279 = None
        where_19 = torch.ops.aten.where.self(le_9, full_default, where_18);  le_9 = where_18 = None
        squeeze_111 = torch.ops.aten.squeeze.dims(getitem_75, [0, 2, 3]);  getitem_75 = None
        unsqueeze_280 = torch.ops.aten.unsqueeze.default(squeeze_111, 0);  squeeze_111 = None
        unsqueeze_281 = torch.ops.aten.unsqueeze.default(unsqueeze_280, 2);  unsqueeze_280 = None
        unsqueeze_282 = torch.ops.aten.unsqueeze.default(unsqueeze_281, 3);  unsqueeze_281 = None
        sum_28 = torch.ops.aten.sum.dim_IntList(where_19, [0, 2, 3])
        sub_78 = torch.ops.aten.sub.Tensor(convolution_47, unsqueeze_282);  convolution_47 = unsqueeze_282 = None
        mul_441 = torch.ops.aten.mul.Tensor(where_19, sub_78)
        sum_29 = torch.ops.aten.sum.dim_IntList(mul_441, [0, 2, 3]);  mul_441 = None
        mul_442 = torch.ops.aten.mul.Tensor(sum_28, 0.01020408163265306)
        unsqueeze_283 = torch.ops.aten.unsqueeze.default(mul_442, 0);  mul_442 = None
        unsqueeze_284 = torch.ops.aten.unsqueeze.default(unsqueeze_283, 2);  unsqueeze_283 = None
        unsqueeze_285 = torch.ops.aten.unsqueeze.default(unsqueeze_284, 3);  unsqueeze_284 = None
        mul_443 = torch.ops.aten.mul.Tensor(sum_29, 0.01020408163265306)
        squeeze_112 = torch.ops.aten.squeeze.dims(rsqrt_37, [0, 2, 3]);  rsqrt_37 = None
        mul_444 = torch.ops.aten.mul.Tensor(squeeze_112, squeeze_112)
        mul_445 = torch.ops.aten.mul.Tensor(mul_443, mul_444);  mul_443 = mul_444 = None
        unsqueeze_286 = torch.ops.aten.unsqueeze.default(mul_445, 0);  mul_445 = None
        unsqueeze_287 = torch.ops.aten.unsqueeze.default(unsqueeze_286, 2);  unsqueeze_286 = None
        unsqueeze_288 = torch.ops.aten.unsqueeze.default(unsqueeze_287, 3);  unsqueeze_287 = None
        mul_446 = torch.ops.aten.mul.Tensor(squeeze_112, primals_248);  primals_248 = None
        unsqueeze_289 = torch.ops.aten.unsqueeze.default(mul_446, 0);  mul_446 = None
        unsqueeze_290 = torch.ops.aten.unsqueeze.default(unsqueeze_289, 2);  unsqueeze_289 = None
        unsqueeze_291 = torch.ops.aten.unsqueeze.default(unsqueeze_290, 3);  unsqueeze_290 = None
        mul_447 = torch.ops.aten.mul.Tensor(sub_78, unsqueeze_288);  sub_78 = unsqueeze_288 = None
        sub_80 = torch.ops.aten.sub.Tensor(where_19, mul_447);  where_19 = mul_447 = None
        sub_81 = torch.ops.aten.sub.Tensor(sub_80, unsqueeze_285);  sub_80 = unsqueeze_285 = None
        mul_448 = torch.ops.aten.mul.Tensor(sub_81, unsqueeze_291);  sub_81 = unsqueeze_291 = None
        mul_449 = torch.ops.aten.mul.Tensor(sum_29, squeeze_112);  sum_29 = squeeze_112 = None
        convolution_backward_14 = torch.ops.aten.convolution_backward.default(mul_448, div_18, primals_244, [0], [2, 2], [2, 2], [1, 1], False, [0, 0], 672, [True, True, False]);  mul_448 = div_18 = primals_244 = None
        getitem_134 = convolution_backward_14[0]
        getitem_135 = convolution_backward_14[1];  convolution_backward_14 = None
        sub_36 = torch.ops.aten.sub.Tensor(convolution_46, getitem_73)
        mul_270 = torch.ops.aten.mul.Tensor(sub_36, rsqrt_36);  sub_36 = None
        unsqueeze_144 = torch.ops.aten.unsqueeze.default(primals_242, -1)
        unsqueeze_145 = torch.ops.aten.unsqueeze.default(unsqueeze_144, -1);  unsqueeze_144 = None
        mul_276 = torch.ops.aten.mul.Tensor(mul_270, unsqueeze_145);  mul_270 = unsqueeze_145 = None
        unsqueeze_146 = torch.ops.aten.unsqueeze.default(primals_243, -1);  primals_243 = None
        unsqueeze_147 = torch.ops.aten.unsqueeze.default(unsqueeze_146, -1);  unsqueeze_146 = None
        add_210 = torch.ops.aten.add.Tensor(mul_276, unsqueeze_147);  mul_276 = unsqueeze_147 = None
        le_10 = torch.ops.aten.le.Scalar(add_210, -3)
        lt_11 = torch.ops.aten.lt.Scalar(add_210, 3)
        div_41 = torch.ops.aten.div.Tensor(add_210, 3);  add_210 = None
        add_281 = torch.ops.aten.add.Tensor(div_41, 0.5);  div_41 = None
        mul_450 = torch.ops.aten.mul.Tensor(getitem_134, add_281);  add_281 = None
        where_20 = torch.ops.aten.where.self(lt_11, mul_450, getitem_134);  lt_11 = mul_450 = getitem_134 = None
        where_21 = torch.ops.aten.where.self(le_10, full_default, where_20);  le_10 = where_20 = None
        squeeze_108 = torch.ops.aten.squeeze.dims(getitem_73, [0, 2, 3]);  getitem_73 = None
        unsqueeze_292 = torch.ops.aten.unsqueeze.default(squeeze_108, 0);  squeeze_108 = None
        unsqueeze_293 = torch.ops.aten.unsqueeze.default(unsqueeze_292, 2);  unsqueeze_292 = None
        unsqueeze_294 = torch.ops.aten.unsqueeze.default(unsqueeze_293, 3);  unsqueeze_293 = None
        sum_30 = torch.ops.aten.sum.dim_IntList(where_21, [0, 2, 3])
        sub_82 = torch.ops.aten.sub.Tensor(convolution_46, unsqueeze_294);  convolution_46 = unsqueeze_294 = None
        mul_451 = torch.ops.aten.mul.Tensor(where_21, sub_82)
        sum_31 = torch.ops.aten.sum.dim_IntList(mul_451, [0, 2, 3]);  mul_451 = None
        mul_452 = torch.ops.aten.mul.Tensor(sum_30, 0.002551020408163265)
        unsqueeze_295 = torch.ops.aten.unsqueeze.default(mul_452, 0);  mul_452 = None
        unsqueeze_296 = torch.ops.aten.unsqueeze.default(unsqueeze_295, 2);  unsqueeze_295 = None
        unsqueeze_297 = torch.ops.aten.unsqueeze.default(unsqueeze_296, 3);  unsqueeze_296 = None
        mul_453 = torch.ops.aten.mul.Tensor(sum_31, 0.002551020408163265)
        squeeze_109 = torch.ops.aten.squeeze.dims(rsqrt_36, [0, 2, 3]);  rsqrt_36 = None
        mul_454 = torch.ops.aten.mul.Tensor(squeeze_109, squeeze_109)
        mul_455 = torch.ops.aten.mul.Tensor(mul_453, mul_454);  mul_453 = mul_454 = None
        unsqueeze_298 = torch.ops.aten.unsqueeze.default(mul_455, 0);  mul_455 = None
        unsqueeze_299 = torch.ops.aten.unsqueeze.default(unsqueeze_298, 2);  unsqueeze_298 = None
        unsqueeze_300 = torch.ops.aten.unsqueeze.default(unsqueeze_299, 3);  unsqueeze_299 = None
        mul_456 = torch.ops.aten.mul.Tensor(squeeze_109, primals_242);  primals_242 = None
        unsqueeze_301 = torch.ops.aten.unsqueeze.default(mul_456, 0);  mul_456 = None
        unsqueeze_302 = torch.ops.aten.unsqueeze.default(unsqueeze_301, 2);  unsqueeze_301 = None
        unsqueeze_303 = torch.ops.aten.unsqueeze.default(unsqueeze_302, 3);  unsqueeze_302 = None
        mul_457 = torch.ops.aten.mul.Tensor(sub_82, unsqueeze_300);  sub_82 = unsqueeze_300 = None
        sub_84 = torch.ops.aten.sub.Tensor(where_21, mul_457);  where_21 = mul_457 = None
        sub_85 = torch.ops.aten.sub.Tensor(sub_84, unsqueeze_297);  sub_84 = unsqueeze_297 = None
        mul_458 = torch.ops.aten.mul.Tensor(sub_85, unsqueeze_303);  sub_85 = unsqueeze_303 = None
        mul_459 = torch.ops.aten.mul.Tensor(sum_31, squeeze_109);  sum_31 = squeeze_109 = None
        convolution_backward_15 = torch.ops.aten.convolution_backward.default(mul_458, add_205, primals_238, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_458 = add_205 = primals_238 = None
        getitem_137 = convolution_backward_15[0]
        getitem_138 = convolution_backward_15[1];  convolution_backward_15 = None
        sum_32 = torch.ops.aten.sum.dim_IntList(getitem_137, [0, 2, 3])
        sub_86 = torch.ops.aten.sub.Tensor(convolution_45, unsqueeze_306);  convolution_45 = unsqueeze_306 = None
        mul_460 = torch.ops.aten.mul.Tensor(getitem_137, sub_86)
        sum_33 = torch.ops.aten.sum.dim_IntList(mul_460, [0, 2, 3]);  mul_460 = None
        mul_461 = torch.ops.aten.mul.Tensor(sum_32, 0.002551020408163265)
        unsqueeze_307 = torch.ops.aten.unsqueeze.default(mul_461, 0);  mul_461 = None
        unsqueeze_308 = torch.ops.aten.unsqueeze.default(unsqueeze_307, 2);  unsqueeze_307 = None
        unsqueeze_309 = torch.ops.aten.unsqueeze.default(unsqueeze_308, 3);  unsqueeze_308 = None
        mul_462 = torch.ops.aten.mul.Tensor(sum_33, 0.002551020408163265)
        mul_463 = torch.ops.aten.mul.Tensor(squeeze_106, squeeze_106)
        mul_464 = torch.ops.aten.mul.Tensor(mul_462, mul_463);  mul_462 = mul_463 = None
        unsqueeze_310 = torch.ops.aten.unsqueeze.default(mul_464, 0);  mul_464 = None
        unsqueeze_311 = torch.ops.aten.unsqueeze.default(unsqueeze_310, 2);  unsqueeze_310 = None
        unsqueeze_312 = torch.ops.aten.unsqueeze.default(unsqueeze_311, 3);  unsqueeze_311 = None
        mul_465 = torch.ops.aten.mul.Tensor(squeeze_106, primals_236);  primals_236 = None
        unsqueeze_313 = torch.ops.aten.unsqueeze.default(mul_465, 0);  mul_465 = None
        unsqueeze_314 = torch.ops.aten.unsqueeze.default(unsqueeze_313, 2);  unsqueeze_313 = None
        unsqueeze_315 = torch.ops.aten.unsqueeze.default(unsqueeze_314, 3);  unsqueeze_314 = None
        mul_466 = torch.ops.aten.mul.Tensor(sub_86, unsqueeze_312);  sub_86 = unsqueeze_312 = None
        sub_88 = torch.ops.aten.sub.Tensor(getitem_137, mul_466);  mul_466 = None
        sub_89 = torch.ops.aten.sub.Tensor(sub_88, unsqueeze_309);  sub_88 = unsqueeze_309 = None
        mul_467 = torch.ops.aten.mul.Tensor(sub_89, unsqueeze_315);  sub_89 = unsqueeze_315 = None
        mul_468 = torch.ops.aten.mul.Tensor(sum_33, squeeze_106);  sum_33 = squeeze_106 = None
        convolution_backward_16 = torch.ops.aten.convolution_backward.default(mul_467, mul_262, primals_232, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_467 = mul_262 = primals_232 = None
        getitem_140 = convolution_backward_16[0]
        getitem_141 = convolution_backward_16[1];  convolution_backward_16 = None
        add_199 = torch.ops.aten.add.Tensor(convolution_44, 3)
        clamp_min_17 = torch.ops.aten.clamp_min.default(add_199, 0);  add_199 = None
        clamp_max_17 = torch.ops.aten.clamp_max.default(clamp_min_17, 6);  clamp_min_17 = None
        div_17 = torch.ops.aten.div.Tensor(clamp_max_17, 6);  clamp_max_17 = None
        mul_469 = torch.ops.aten.mul.Tensor(getitem_140, div_17);  div_17 = None
        sub_34 = torch.ops.aten.sub.Tensor(convolution_42, getitem_69)
        mul_254 = torch.ops.aten.mul.Tensor(sub_34, rsqrt_34);  sub_34 = None
        unsqueeze_136 = torch.ops.aten.unsqueeze.default(primals_226, -1)
        unsqueeze_137 = torch.ops.aten.unsqueeze.default(unsqueeze_136, -1);  unsqueeze_136 = None
        mul_260 = torch.ops.aten.mul.Tensor(mul_254, unsqueeze_137);  mul_254 = unsqueeze_137 = None
        unsqueeze_138 = torch.ops.aten.unsqueeze.default(primals_227, -1);  primals_227 = None
        unsqueeze_139 = torch.ops.aten.unsqueeze.default(unsqueeze_138, -1);  unsqueeze_138 = None
        add_197 = torch.ops.aten.add.Tensor(mul_260, unsqueeze_139);  mul_260 = unsqueeze_139 = None
        add_198 = torch.ops.aten.add.Tensor(add_197, 3)
        clamp_min_16 = torch.ops.aten.clamp_min.default(add_198, 0);  add_198 = None
        clamp_max_16 = torch.ops.aten.clamp_max.default(clamp_min_16, 6);  clamp_min_16 = None
        mul_261 = torch.ops.aten.mul.Tensor(add_197, clamp_max_16);  clamp_max_16 = None
        div_16 = torch.ops.aten.div.Tensor(mul_261, 6);  mul_261 = None
        mul_470 = torch.ops.aten.mul.Tensor(getitem_140, div_16);  getitem_140 = div_16 = None
        sum_34 = torch.ops.aten.sum.dim_IntList(mul_470, [2, 3], True);  mul_470 = None
        gt_3 = torch.ops.aten.gt.Scalar(convolution_44, -3.0)
        lt_12 = torch.ops.aten.lt.Scalar(convolution_44, 3.0);  convolution_44 = None
        bitwise_and_3 = torch.ops.aten.bitwise_and.Tensor(gt_3, lt_12);  gt_3 = lt_12 = None
        mul_471 = torch.ops.aten.mul.Tensor(sum_34, 0.16666666666666666);  sum_34 = None
        where_22 = torch.ops.aten.where.self(bitwise_and_3, mul_471, full_default);  bitwise_and_3 = mul_471 = None
        sum_35 = torch.ops.aten.sum.dim_IntList(where_22, [0, 2, 3])
        convolution_backward_17 = torch.ops.aten.convolution_backward.default(where_22, relu_15, primals_230, [672], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  where_22 = primals_230 = None
        getitem_143 = convolution_backward_17[0]
        getitem_144 = convolution_backward_17[1];  convolution_backward_17 = None
        le_11 = torch.ops.aten.le.Scalar(relu_15, 0);  relu_15 = None
        where_23 = torch.ops.aten.where.self(le_11, full_default, getitem_143);  le_11 = getitem_143 = None
        sum_36 = torch.ops.aten.sum.dim_IntList(where_23, [0, 2, 3])
        convolution_backward_18 = torch.ops.aten.convolution_backward.default(where_23, mean_4, primals_228, [168], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  where_23 = mean_4 = primals_228 = None
        getitem_146 = convolution_backward_18[0]
        getitem_147 = convolution_backward_18[1];  convolution_backward_18 = None
        expand_4 = torch.ops.aten.expand.default(getitem_146, [2, 672, 14, 14]);  getitem_146 = None
        div_42 = torch.ops.aten.div.Scalar(expand_4, 196);  expand_4 = None
        add_282 = torch.ops.aten.add.Tensor(mul_469, div_42);  mul_469 = div_42 = None
        le_12 = torch.ops.aten.le.Scalar(add_197, -3)
        lt_13 = torch.ops.aten.lt.Scalar(add_197, 3)
        div_43 = torch.ops.aten.div.Tensor(add_197, 3);  add_197 = None
        add_283 = torch.ops.aten.add.Tensor(div_43, 0.5);  div_43 = None
        mul_472 = torch.ops.aten.mul.Tensor(add_282, add_283);  add_283 = None
        where_24 = torch.ops.aten.where.self(lt_13, mul_472, add_282);  lt_13 = mul_472 = add_282 = None
        where_25 = torch.ops.aten.where.self(le_12, full_default, where_24);  le_12 = where_24 = None
        squeeze_102 = torch.ops.aten.squeeze.dims(getitem_69, [0, 2, 3]);  getitem_69 = None
        unsqueeze_316 = torch.ops.aten.unsqueeze.default(squeeze_102, 0);  squeeze_102 = None
        unsqueeze_317 = torch.ops.aten.unsqueeze.default(unsqueeze_316, 2);  unsqueeze_316 = None
        unsqueeze_318 = torch.ops.aten.unsqueeze.default(unsqueeze_317, 3);  unsqueeze_317 = None
        sum_37 = torch.ops.aten.sum.dim_IntList(where_25, [0, 2, 3])
        sub_90 = torch.ops.aten.sub.Tensor(convolution_42, unsqueeze_318);  convolution_42 = unsqueeze_318 = None
        mul_473 = torch.ops.aten.mul.Tensor(where_25, sub_90)
        sum_38 = torch.ops.aten.sum.dim_IntList(mul_473, [0, 2, 3]);  mul_473 = None
        mul_474 = torch.ops.aten.mul.Tensor(sum_37, 0.002551020408163265)
        unsqueeze_319 = torch.ops.aten.unsqueeze.default(mul_474, 0);  mul_474 = None
        unsqueeze_320 = torch.ops.aten.unsqueeze.default(unsqueeze_319, 2);  unsqueeze_319 = None
        unsqueeze_321 = torch.ops.aten.unsqueeze.default(unsqueeze_320, 3);  unsqueeze_320 = None
        mul_475 = torch.ops.aten.mul.Tensor(sum_38, 0.002551020408163265)
        squeeze_103 = torch.ops.aten.squeeze.dims(rsqrt_34, [0, 2, 3]);  rsqrt_34 = None
        mul_476 = torch.ops.aten.mul.Tensor(squeeze_103, squeeze_103)
        mul_477 = torch.ops.aten.mul.Tensor(mul_475, mul_476);  mul_475 = mul_476 = None
        unsqueeze_322 = torch.ops.aten.unsqueeze.default(mul_477, 0);  mul_477 = None
        unsqueeze_323 = torch.ops.aten.unsqueeze.default(unsqueeze_322, 2);  unsqueeze_322 = None
        unsqueeze_324 = torch.ops.aten.unsqueeze.default(unsqueeze_323, 3);  unsqueeze_323 = None
        mul_478 = torch.ops.aten.mul.Tensor(squeeze_103, primals_226);  primals_226 = None
        unsqueeze_325 = torch.ops.aten.unsqueeze.default(mul_478, 0);  mul_478 = None
        unsqueeze_326 = torch.ops.aten.unsqueeze.default(unsqueeze_325, 2);  unsqueeze_325 = None
        unsqueeze_327 = torch.ops.aten.unsqueeze.default(unsqueeze_326, 3);  unsqueeze_326 = None
        mul_479 = torch.ops.aten.mul.Tensor(sub_90, unsqueeze_324);  sub_90 = unsqueeze_324 = None
        sub_92 = torch.ops.aten.sub.Tensor(where_25, mul_479);  where_25 = mul_479 = None
        sub_93 = torch.ops.aten.sub.Tensor(sub_92, unsqueeze_321);  sub_92 = unsqueeze_321 = None
        mul_480 = torch.ops.aten.mul.Tensor(sub_93, unsqueeze_327);  sub_93 = unsqueeze_327 = None
        mul_481 = torch.ops.aten.mul.Tensor(sum_38, squeeze_103);  sum_38 = squeeze_103 = None
        convolution_backward_19 = torch.ops.aten.convolution_backward.default(mul_480, div_15, primals_222, [0], [1, 1], [1, 1], [1, 1], False, [0, 0], 672, [True, True, False]);  mul_480 = div_15 = primals_222 = None
        getitem_149 = convolution_backward_19[0]
        getitem_150 = convolution_backward_19[1];  convolution_backward_19 = None
        sub_33 = torch.ops.aten.sub.Tensor(convolution_41, getitem_67)
        mul_246 = torch.ops.aten.mul.Tensor(sub_33, rsqrt_33);  sub_33 = None
        unsqueeze_132 = torch.ops.aten.unsqueeze.default(primals_220, -1)
        unsqueeze_133 = torch.ops.aten.unsqueeze.default(unsqueeze_132, -1);  unsqueeze_132 = None
        mul_252 = torch.ops.aten.mul.Tensor(mul_246, unsqueeze_133);  mul_246 = unsqueeze_133 = None
        unsqueeze_134 = torch.ops.aten.unsqueeze.default(primals_221, -1);  primals_221 = None
        unsqueeze_135 = torch.ops.aten.unsqueeze.default(unsqueeze_134, -1);  unsqueeze_134 = None
        add_191 = torch.ops.aten.add.Tensor(mul_252, unsqueeze_135);  mul_252 = unsqueeze_135 = None
        le_13 = torch.ops.aten.le.Scalar(add_191, -3)
        lt_14 = torch.ops.aten.lt.Scalar(add_191, 3)
        div_44 = torch.ops.aten.div.Tensor(add_191, 3);  add_191 = None
        add_284 = torch.ops.aten.add.Tensor(div_44, 0.5);  div_44 = None
        mul_482 = torch.ops.aten.mul.Tensor(getitem_149, add_284);  add_284 = None
        where_26 = torch.ops.aten.where.self(lt_14, mul_482, getitem_149);  lt_14 = mul_482 = getitem_149 = None
        where_27 = torch.ops.aten.where.self(le_13, full_default, where_26);  le_13 = where_26 = None
        squeeze_99 = torch.ops.aten.squeeze.dims(getitem_67, [0, 2, 3]);  getitem_67 = None
        unsqueeze_328 = torch.ops.aten.unsqueeze.default(squeeze_99, 0);  squeeze_99 = None
        unsqueeze_329 = torch.ops.aten.unsqueeze.default(unsqueeze_328, 2);  unsqueeze_328 = None
        unsqueeze_330 = torch.ops.aten.unsqueeze.default(unsqueeze_329, 3);  unsqueeze_329 = None
        sum_39 = torch.ops.aten.sum.dim_IntList(where_27, [0, 2, 3])
        sub_94 = torch.ops.aten.sub.Tensor(convolution_41, unsqueeze_330);  convolution_41 = unsqueeze_330 = None
        mul_483 = torch.ops.aten.mul.Tensor(where_27, sub_94)
        sum_40 = torch.ops.aten.sum.dim_IntList(mul_483, [0, 2, 3]);  mul_483 = None
        mul_484 = torch.ops.aten.mul.Tensor(sum_39, 0.002551020408163265)
        unsqueeze_331 = torch.ops.aten.unsqueeze.default(mul_484, 0);  mul_484 = None
        unsqueeze_332 = torch.ops.aten.unsqueeze.default(unsqueeze_331, 2);  unsqueeze_331 = None
        unsqueeze_333 = torch.ops.aten.unsqueeze.default(unsqueeze_332, 3);  unsqueeze_332 = None
        mul_485 = torch.ops.aten.mul.Tensor(sum_40, 0.002551020408163265)
        squeeze_100 = torch.ops.aten.squeeze.dims(rsqrt_33, [0, 2, 3]);  rsqrt_33 = None
        mul_486 = torch.ops.aten.mul.Tensor(squeeze_100, squeeze_100)
        mul_487 = torch.ops.aten.mul.Tensor(mul_485, mul_486);  mul_485 = mul_486 = None
        unsqueeze_334 = torch.ops.aten.unsqueeze.default(mul_487, 0);  mul_487 = None
        unsqueeze_335 = torch.ops.aten.unsqueeze.default(unsqueeze_334, 2);  unsqueeze_334 = None
        unsqueeze_336 = torch.ops.aten.unsqueeze.default(unsqueeze_335, 3);  unsqueeze_335 = None
        mul_488 = torch.ops.aten.mul.Tensor(squeeze_100, primals_220);  primals_220 = None
        unsqueeze_337 = torch.ops.aten.unsqueeze.default(mul_488, 0);  mul_488 = None
        unsqueeze_338 = torch.ops.aten.unsqueeze.default(unsqueeze_337, 2);  unsqueeze_337 = None
        unsqueeze_339 = torch.ops.aten.unsqueeze.default(unsqueeze_338, 3);  unsqueeze_338 = None
        mul_489 = torch.ops.aten.mul.Tensor(sub_94, unsqueeze_336);  sub_94 = unsqueeze_336 = None
        sub_96 = torch.ops.aten.sub.Tensor(where_27, mul_489);  where_27 = mul_489 = None
        sub_97 = torch.ops.aten.sub.Tensor(sub_96, unsqueeze_333);  sub_96 = unsqueeze_333 = None
        mul_490 = torch.ops.aten.mul.Tensor(sub_97, unsqueeze_339);  sub_97 = unsqueeze_339 = None
        mul_491 = torch.ops.aten.mul.Tensor(sum_40, squeeze_100);  sum_40 = squeeze_100 = None
        convolution_backward_20 = torch.ops.aten.convolution_backward.default(mul_490, add_186, primals_216, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_490 = add_186 = primals_216 = None
        getitem_152 = convolution_backward_20[0]
        getitem_153 = convolution_backward_20[1];  convolution_backward_20 = None
        add_285 = torch.ops.aten.add.Tensor(getitem_137, getitem_152);  getitem_137 = getitem_152 = None
        sum_41 = torch.ops.aten.sum.dim_IntList(add_285, [0, 2, 3])
        sub_98 = torch.ops.aten.sub.Tensor(convolution_40, unsqueeze_342);  convolution_40 = unsqueeze_342 = None
        mul_492 = torch.ops.aten.mul.Tensor(add_285, sub_98)
        sum_42 = torch.ops.aten.sum.dim_IntList(mul_492, [0, 2, 3]);  mul_492 = None
        mul_493 = torch.ops.aten.mul.Tensor(sum_41, 0.002551020408163265)
        unsqueeze_343 = torch.ops.aten.unsqueeze.default(mul_493, 0);  mul_493 = None
        unsqueeze_344 = torch.ops.aten.unsqueeze.default(unsqueeze_343, 2);  unsqueeze_343 = None
        unsqueeze_345 = torch.ops.aten.unsqueeze.default(unsqueeze_344, 3);  unsqueeze_344 = None
        mul_494 = torch.ops.aten.mul.Tensor(sum_42, 0.002551020408163265)
        mul_495 = torch.ops.aten.mul.Tensor(squeeze_97, squeeze_97)
        mul_496 = torch.ops.aten.mul.Tensor(mul_494, mul_495);  mul_494 = mul_495 = None
        unsqueeze_346 = torch.ops.aten.unsqueeze.default(mul_496, 0);  mul_496 = None
        unsqueeze_347 = torch.ops.aten.unsqueeze.default(unsqueeze_346, 2);  unsqueeze_346 = None
        unsqueeze_348 = torch.ops.aten.unsqueeze.default(unsqueeze_347, 3);  unsqueeze_347 = None
        mul_497 = torch.ops.aten.mul.Tensor(squeeze_97, primals_214);  primals_214 = None
        unsqueeze_349 = torch.ops.aten.unsqueeze.default(mul_497, 0);  mul_497 = None
        unsqueeze_350 = torch.ops.aten.unsqueeze.default(unsqueeze_349, 2);  unsqueeze_349 = None
        unsqueeze_351 = torch.ops.aten.unsqueeze.default(unsqueeze_350, 3);  unsqueeze_350 = None
        mul_498 = torch.ops.aten.mul.Tensor(sub_98, unsqueeze_348);  sub_98 = unsqueeze_348 = None
        sub_100 = torch.ops.aten.sub.Tensor(add_285, mul_498);  add_285 = mul_498 = None
        sub_101 = torch.ops.aten.sub.Tensor(sub_100, unsqueeze_345);  sub_100 = unsqueeze_345 = None
        mul_499 = torch.ops.aten.mul.Tensor(sub_101, unsqueeze_351);  sub_101 = unsqueeze_351 = None
        mul_500 = torch.ops.aten.mul.Tensor(sum_42, squeeze_97);  sum_42 = squeeze_97 = None
        convolution_backward_21 = torch.ops.aten.convolution_backward.default(mul_499, mul_238, primals_210, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_499 = mul_238 = primals_210 = None
        getitem_155 = convolution_backward_21[0]
        getitem_156 = convolution_backward_21[1];  convolution_backward_21 = None
        add_181 = torch.ops.aten.add.Tensor(convolution_39, 3)
        clamp_min_14 = torch.ops.aten.clamp_min.default(add_181, 0);  add_181 = None
        clamp_max_14 = torch.ops.aten.clamp_max.default(clamp_min_14, 6);  clamp_min_14 = None
        div_14 = torch.ops.aten.div.Tensor(clamp_max_14, 6);  clamp_max_14 = None
        mul_501 = torch.ops.aten.mul.Tensor(getitem_155, div_14);  div_14 = None
        sub_31 = torch.ops.aten.sub.Tensor(convolution_37, getitem_63)
        mul_230 = torch.ops.aten.mul.Tensor(sub_31, rsqrt_31);  sub_31 = None
        unsqueeze_124 = torch.ops.aten.unsqueeze.default(primals_204, -1)
        unsqueeze_125 = torch.ops.aten.unsqueeze.default(unsqueeze_124, -1);  unsqueeze_124 = None
        mul_236 = torch.ops.aten.mul.Tensor(mul_230, unsqueeze_125);  mul_230 = unsqueeze_125 = None
        unsqueeze_126 = torch.ops.aten.unsqueeze.default(primals_205, -1);  primals_205 = None
        unsqueeze_127 = torch.ops.aten.unsqueeze.default(unsqueeze_126, -1);  unsqueeze_126 = None
        add_179 = torch.ops.aten.add.Tensor(mul_236, unsqueeze_127);  mul_236 = unsqueeze_127 = None
        add_180 = torch.ops.aten.add.Tensor(add_179, 3)
        clamp_min_13 = torch.ops.aten.clamp_min.default(add_180, 0);  add_180 = None
        clamp_max_13 = torch.ops.aten.clamp_max.default(clamp_min_13, 6);  clamp_min_13 = None
        mul_237 = torch.ops.aten.mul.Tensor(add_179, clamp_max_13);  clamp_max_13 = None
        div_13 = torch.ops.aten.div.Tensor(mul_237, 6);  mul_237 = None
        mul_502 = torch.ops.aten.mul.Tensor(getitem_155, div_13);  getitem_155 = div_13 = None
        sum_43 = torch.ops.aten.sum.dim_IntList(mul_502, [2, 3], True);  mul_502 = None
        gt_4 = torch.ops.aten.gt.Scalar(convolution_39, -3.0)
        lt_15 = torch.ops.aten.lt.Scalar(convolution_39, 3.0);  convolution_39 = None
        bitwise_and_4 = torch.ops.aten.bitwise_and.Tensor(gt_4, lt_15);  gt_4 = lt_15 = None
        mul_503 = torch.ops.aten.mul.Tensor(sum_43, 0.16666666666666666);  sum_43 = None
        where_28 = torch.ops.aten.where.self(bitwise_and_4, mul_503, full_default);  bitwise_and_4 = mul_503 = None
        sum_44 = torch.ops.aten.sum.dim_IntList(where_28, [0, 2, 3])
        convolution_backward_22 = torch.ops.aten.convolution_backward.default(where_28, relu_14, primals_208, [480], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  where_28 = primals_208 = None
        getitem_158 = convolution_backward_22[0]
        getitem_159 = convolution_backward_22[1];  convolution_backward_22 = None
        le_14 = torch.ops.aten.le.Scalar(relu_14, 0);  relu_14 = None
        where_29 = torch.ops.aten.where.self(le_14, full_default, getitem_158);  le_14 = getitem_158 = None
        sum_45 = torch.ops.aten.sum.dim_IntList(where_29, [0, 2, 3])
        convolution_backward_23 = torch.ops.aten.convolution_backward.default(where_29, mean_3, primals_206, [120], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  where_29 = mean_3 = primals_206 = None
        getitem_161 = convolution_backward_23[0]
        getitem_162 = convolution_backward_23[1];  convolution_backward_23 = None
        expand_5 = torch.ops.aten.expand.default(getitem_161, [2, 480, 14, 14]);  getitem_161 = None
        div_45 = torch.ops.aten.div.Scalar(expand_5, 196);  expand_5 = None
        add_286 = torch.ops.aten.add.Tensor(mul_501, div_45);  mul_501 = div_45 = None
        le_15 = torch.ops.aten.le.Scalar(add_179, -3)
        lt_16 = torch.ops.aten.lt.Scalar(add_179, 3)
        div_46 = torch.ops.aten.div.Tensor(add_179, 3);  add_179 = None
        add_287 = torch.ops.aten.add.Tensor(div_46, 0.5);  div_46 = None
        mul_504 = torch.ops.aten.mul.Tensor(add_286, add_287);  add_287 = None
        where_30 = torch.ops.aten.where.self(lt_16, mul_504, add_286);  lt_16 = mul_504 = add_286 = None
        where_31 = torch.ops.aten.where.self(le_15, full_default, where_30);  le_15 = where_30 = None
        squeeze_93 = torch.ops.aten.squeeze.dims(getitem_63, [0, 2, 3]);  getitem_63 = None
        unsqueeze_352 = torch.ops.aten.unsqueeze.default(squeeze_93, 0);  squeeze_93 = None
        unsqueeze_353 = torch.ops.aten.unsqueeze.default(unsqueeze_352, 2);  unsqueeze_352 = None
        unsqueeze_354 = torch.ops.aten.unsqueeze.default(unsqueeze_353, 3);  unsqueeze_353 = None
        sum_46 = torch.ops.aten.sum.dim_IntList(where_31, [0, 2, 3])
        sub_102 = torch.ops.aten.sub.Tensor(convolution_37, unsqueeze_354);  convolution_37 = unsqueeze_354 = None
        mul_505 = torch.ops.aten.mul.Tensor(where_31, sub_102)
        sum_47 = torch.ops.aten.sum.dim_IntList(mul_505, [0, 2, 3]);  mul_505 = None
        mul_506 = torch.ops.aten.mul.Tensor(sum_46, 0.002551020408163265)
        unsqueeze_355 = torch.ops.aten.unsqueeze.default(mul_506, 0);  mul_506 = None
        unsqueeze_356 = torch.ops.aten.unsqueeze.default(unsqueeze_355, 2);  unsqueeze_355 = None
        unsqueeze_357 = torch.ops.aten.unsqueeze.default(unsqueeze_356, 3);  unsqueeze_356 = None
        mul_507 = torch.ops.aten.mul.Tensor(sum_47, 0.002551020408163265)
        squeeze_94 = torch.ops.aten.squeeze.dims(rsqrt_31, [0, 2, 3]);  rsqrt_31 = None
        mul_508 = torch.ops.aten.mul.Tensor(squeeze_94, squeeze_94)
        mul_509 = torch.ops.aten.mul.Tensor(mul_507, mul_508);  mul_507 = mul_508 = None
        unsqueeze_358 = torch.ops.aten.unsqueeze.default(mul_509, 0);  mul_509 = None
        unsqueeze_359 = torch.ops.aten.unsqueeze.default(unsqueeze_358, 2);  unsqueeze_358 = None
        unsqueeze_360 = torch.ops.aten.unsqueeze.default(unsqueeze_359, 3);  unsqueeze_359 = None
        mul_510 = torch.ops.aten.mul.Tensor(squeeze_94, primals_204);  primals_204 = None
        unsqueeze_361 = torch.ops.aten.unsqueeze.default(mul_510, 0);  mul_510 = None
        unsqueeze_362 = torch.ops.aten.unsqueeze.default(unsqueeze_361, 2);  unsqueeze_361 = None
        unsqueeze_363 = torch.ops.aten.unsqueeze.default(unsqueeze_362, 3);  unsqueeze_362 = None
        mul_511 = torch.ops.aten.mul.Tensor(sub_102, unsqueeze_360);  sub_102 = unsqueeze_360 = None
        sub_104 = torch.ops.aten.sub.Tensor(where_31, mul_511);  where_31 = mul_511 = None
        sub_105 = torch.ops.aten.sub.Tensor(sub_104, unsqueeze_357);  sub_104 = unsqueeze_357 = None
        mul_512 = torch.ops.aten.mul.Tensor(sub_105, unsqueeze_363);  sub_105 = unsqueeze_363 = None
        mul_513 = torch.ops.aten.mul.Tensor(sum_47, squeeze_94);  sum_47 = squeeze_94 = None
        convolution_backward_24 = torch.ops.aten.convolution_backward.default(mul_512, div_12, primals_200, [0], [1, 1], [1, 1], [1, 1], False, [0, 0], 480, [True, True, False]);  mul_512 = div_12 = primals_200 = None
        getitem_164 = convolution_backward_24[0]
        getitem_165 = convolution_backward_24[1];  convolution_backward_24 = None
        sub_30 = torch.ops.aten.sub.Tensor(convolution_36, getitem_61)
        mul_222 = torch.ops.aten.mul.Tensor(sub_30, rsqrt_30);  sub_30 = None
        unsqueeze_120 = torch.ops.aten.unsqueeze.default(primals_198, -1)
        unsqueeze_121 = torch.ops.aten.unsqueeze.default(unsqueeze_120, -1);  unsqueeze_120 = None
        mul_228 = torch.ops.aten.mul.Tensor(mul_222, unsqueeze_121);  mul_222 = unsqueeze_121 = None
        unsqueeze_122 = torch.ops.aten.unsqueeze.default(primals_199, -1);  primals_199 = None
        unsqueeze_123 = torch.ops.aten.unsqueeze.default(unsqueeze_122, -1);  unsqueeze_122 = None
        add_173 = torch.ops.aten.add.Tensor(mul_228, unsqueeze_123);  mul_228 = unsqueeze_123 = None
        le_16 = torch.ops.aten.le.Scalar(add_173, -3)
        lt_17 = torch.ops.aten.lt.Scalar(add_173, 3)
        div_47 = torch.ops.aten.div.Tensor(add_173, 3);  add_173 = None
        add_288 = torch.ops.aten.add.Tensor(div_47, 0.5);  div_47 = None
        mul_514 = torch.ops.aten.mul.Tensor(getitem_164, add_288);  add_288 = None
        where_32 = torch.ops.aten.where.self(lt_17, mul_514, getitem_164);  lt_17 = mul_514 = getitem_164 = None
        where_33 = torch.ops.aten.where.self(le_16, full_default, where_32);  le_16 = where_32 = None
        squeeze_90 = torch.ops.aten.squeeze.dims(getitem_61, [0, 2, 3]);  getitem_61 = None
        unsqueeze_364 = torch.ops.aten.unsqueeze.default(squeeze_90, 0);  squeeze_90 = None
        unsqueeze_365 = torch.ops.aten.unsqueeze.default(unsqueeze_364, 2);  unsqueeze_364 = None
        unsqueeze_366 = torch.ops.aten.unsqueeze.default(unsqueeze_365, 3);  unsqueeze_365 = None
        sum_48 = torch.ops.aten.sum.dim_IntList(where_33, [0, 2, 3])
        sub_106 = torch.ops.aten.sub.Tensor(convolution_36, unsqueeze_366);  convolution_36 = unsqueeze_366 = None
        mul_515 = torch.ops.aten.mul.Tensor(where_33, sub_106)
        sum_49 = torch.ops.aten.sum.dim_IntList(mul_515, [0, 2, 3]);  mul_515 = None
        mul_516 = torch.ops.aten.mul.Tensor(sum_48, 0.002551020408163265)
        unsqueeze_367 = torch.ops.aten.unsqueeze.default(mul_516, 0);  mul_516 = None
        unsqueeze_368 = torch.ops.aten.unsqueeze.default(unsqueeze_367, 2);  unsqueeze_367 = None
        unsqueeze_369 = torch.ops.aten.unsqueeze.default(unsqueeze_368, 3);  unsqueeze_368 = None
        mul_517 = torch.ops.aten.mul.Tensor(sum_49, 0.002551020408163265)
        squeeze_91 = torch.ops.aten.squeeze.dims(rsqrt_30, [0, 2, 3]);  rsqrt_30 = None
        mul_518 = torch.ops.aten.mul.Tensor(squeeze_91, squeeze_91)
        mul_519 = torch.ops.aten.mul.Tensor(mul_517, mul_518);  mul_517 = mul_518 = None
        unsqueeze_370 = torch.ops.aten.unsqueeze.default(mul_519, 0);  mul_519 = None
        unsqueeze_371 = torch.ops.aten.unsqueeze.default(unsqueeze_370, 2);  unsqueeze_370 = None
        unsqueeze_372 = torch.ops.aten.unsqueeze.default(unsqueeze_371, 3);  unsqueeze_371 = None
        mul_520 = torch.ops.aten.mul.Tensor(squeeze_91, primals_198);  primals_198 = None
        unsqueeze_373 = torch.ops.aten.unsqueeze.default(mul_520, 0);  mul_520 = None
        unsqueeze_374 = torch.ops.aten.unsqueeze.default(unsqueeze_373, 2);  unsqueeze_373 = None
        unsqueeze_375 = torch.ops.aten.unsqueeze.default(unsqueeze_374, 3);  unsqueeze_374 = None
        mul_521 = torch.ops.aten.mul.Tensor(sub_106, unsqueeze_372);  sub_106 = unsqueeze_372 = None
        sub_108 = torch.ops.aten.sub.Tensor(where_33, mul_521);  where_33 = mul_521 = None
        sub_109 = torch.ops.aten.sub.Tensor(sub_108, unsqueeze_369);  sub_108 = unsqueeze_369 = None
        mul_522 = torch.ops.aten.mul.Tensor(sub_109, unsqueeze_375);  sub_109 = unsqueeze_375 = None
        mul_523 = torch.ops.aten.mul.Tensor(sum_49, squeeze_91);  sum_49 = squeeze_91 = None
        convolution_backward_25 = torch.ops.aten.convolution_backward.default(mul_522, add_168, primals_194, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_522 = add_168 = primals_194 = None
        getitem_167 = convolution_backward_25[0]
        getitem_168 = convolution_backward_25[1];  convolution_backward_25 = None
        sum_50 = torch.ops.aten.sum.dim_IntList(getitem_167, [0, 2, 3])
        sub_110 = torch.ops.aten.sub.Tensor(convolution_35, unsqueeze_378);  convolution_35 = unsqueeze_378 = None
        mul_524 = torch.ops.aten.mul.Tensor(getitem_167, sub_110)
        sum_51 = torch.ops.aten.sum.dim_IntList(mul_524, [0, 2, 3]);  mul_524 = None
        mul_525 = torch.ops.aten.mul.Tensor(sum_50, 0.002551020408163265)
        unsqueeze_379 = torch.ops.aten.unsqueeze.default(mul_525, 0);  mul_525 = None
        unsqueeze_380 = torch.ops.aten.unsqueeze.default(unsqueeze_379, 2);  unsqueeze_379 = None
        unsqueeze_381 = torch.ops.aten.unsqueeze.default(unsqueeze_380, 3);  unsqueeze_380 = None
        mul_526 = torch.ops.aten.mul.Tensor(sum_51, 0.002551020408163265)
        mul_527 = torch.ops.aten.mul.Tensor(squeeze_88, squeeze_88)
        mul_528 = torch.ops.aten.mul.Tensor(mul_526, mul_527);  mul_526 = mul_527 = None
        unsqueeze_382 = torch.ops.aten.unsqueeze.default(mul_528, 0);  mul_528 = None
        unsqueeze_383 = torch.ops.aten.unsqueeze.default(unsqueeze_382, 2);  unsqueeze_382 = None
        unsqueeze_384 = torch.ops.aten.unsqueeze.default(unsqueeze_383, 3);  unsqueeze_383 = None
        mul_529 = torch.ops.aten.mul.Tensor(squeeze_88, primals_192);  primals_192 = None
        unsqueeze_385 = torch.ops.aten.unsqueeze.default(mul_529, 0);  mul_529 = None
        unsqueeze_386 = torch.ops.aten.unsqueeze.default(unsqueeze_385, 2);  unsqueeze_385 = None
        unsqueeze_387 = torch.ops.aten.unsqueeze.default(unsqueeze_386, 3);  unsqueeze_386 = None
        mul_530 = torch.ops.aten.mul.Tensor(sub_110, unsqueeze_384);  sub_110 = unsqueeze_384 = None
        sub_112 = torch.ops.aten.sub.Tensor(getitem_167, mul_530);  mul_530 = None
        sub_113 = torch.ops.aten.sub.Tensor(sub_112, unsqueeze_381);  sub_112 = unsqueeze_381 = None
        mul_531 = torch.ops.aten.mul.Tensor(sub_113, unsqueeze_387);  sub_113 = unsqueeze_387 = None
        mul_532 = torch.ops.aten.mul.Tensor(sum_51, squeeze_88);  sum_51 = squeeze_88 = None
        convolution_backward_26 = torch.ops.aten.convolution_backward.default(mul_531, div_11, primals_188, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_531 = div_11 = primals_188 = None
        getitem_170 = convolution_backward_26[0]
        getitem_171 = convolution_backward_26[1];  convolution_backward_26 = None
        sub_28 = torch.ops.aten.sub.Tensor(convolution_34, getitem_57)
        mul_207 = torch.ops.aten.mul.Tensor(sub_28, rsqrt_28);  sub_28 = None
        unsqueeze_112 = torch.ops.aten.unsqueeze.default(primals_186, -1)
        unsqueeze_113 = torch.ops.aten.unsqueeze.default(unsqueeze_112, -1);  unsqueeze_112 = None
        mul_213 = torch.ops.aten.mul.Tensor(mul_207, unsqueeze_113);  mul_207 = unsqueeze_113 = None
        unsqueeze_114 = torch.ops.aten.unsqueeze.default(primals_187, -1);  primals_187 = None
        unsqueeze_115 = torch.ops.aten.unsqueeze.default(unsqueeze_114, -1);  unsqueeze_114 = None
        add_161 = torch.ops.aten.add.Tensor(mul_213, unsqueeze_115);  mul_213 = unsqueeze_115 = None
        le_17 = torch.ops.aten.le.Scalar(add_161, -3)
        lt_18 = torch.ops.aten.lt.Scalar(add_161, 3)
        div_48 = torch.ops.aten.div.Tensor(add_161, 3);  add_161 = None
        add_289 = torch.ops.aten.add.Tensor(div_48, 0.5);  div_48 = None
        mul_533 = torch.ops.aten.mul.Tensor(getitem_170, add_289);  add_289 = None
        where_34 = torch.ops.aten.where.self(lt_18, mul_533, getitem_170);  lt_18 = mul_533 = getitem_170 = None
        where_35 = torch.ops.aten.where.self(le_17, full_default, where_34);  le_17 = where_34 = None
        squeeze_84 = torch.ops.aten.squeeze.dims(getitem_57, [0, 2, 3]);  getitem_57 = None
        unsqueeze_388 = torch.ops.aten.unsqueeze.default(squeeze_84, 0);  squeeze_84 = None
        unsqueeze_389 = torch.ops.aten.unsqueeze.default(unsqueeze_388, 2);  unsqueeze_388 = None
        unsqueeze_390 = torch.ops.aten.unsqueeze.default(unsqueeze_389, 3);  unsqueeze_389 = None
        sum_52 = torch.ops.aten.sum.dim_IntList(where_35, [0, 2, 3])
        sub_114 = torch.ops.aten.sub.Tensor(convolution_34, unsqueeze_390);  convolution_34 = unsqueeze_390 = None
        mul_534 = torch.ops.aten.mul.Tensor(where_35, sub_114)
        sum_53 = torch.ops.aten.sum.dim_IntList(mul_534, [0, 2, 3]);  mul_534 = None
        mul_535 = torch.ops.aten.mul.Tensor(sum_52, 0.002551020408163265)
        unsqueeze_391 = torch.ops.aten.unsqueeze.default(mul_535, 0);  mul_535 = None
        unsqueeze_392 = torch.ops.aten.unsqueeze.default(unsqueeze_391, 2);  unsqueeze_391 = None
        unsqueeze_393 = torch.ops.aten.unsqueeze.default(unsqueeze_392, 3);  unsqueeze_392 = None
        mul_536 = torch.ops.aten.mul.Tensor(sum_53, 0.002551020408163265)
        squeeze_85 = torch.ops.aten.squeeze.dims(rsqrt_28, [0, 2, 3]);  rsqrt_28 = None
        mul_537 = torch.ops.aten.mul.Tensor(squeeze_85, squeeze_85)
        mul_538 = torch.ops.aten.mul.Tensor(mul_536, mul_537);  mul_536 = mul_537 = None
        unsqueeze_394 = torch.ops.aten.unsqueeze.default(mul_538, 0);  mul_538 = None
        unsqueeze_395 = torch.ops.aten.unsqueeze.default(unsqueeze_394, 2);  unsqueeze_394 = None
        unsqueeze_396 = torch.ops.aten.unsqueeze.default(unsqueeze_395, 3);  unsqueeze_395 = None
        mul_539 = torch.ops.aten.mul.Tensor(squeeze_85, primals_186);  primals_186 = None
        unsqueeze_397 = torch.ops.aten.unsqueeze.default(mul_539, 0);  mul_539 = None
        unsqueeze_398 = torch.ops.aten.unsqueeze.default(unsqueeze_397, 2);  unsqueeze_397 = None
        unsqueeze_399 = torch.ops.aten.unsqueeze.default(unsqueeze_398, 3);  unsqueeze_398 = None
        mul_540 = torch.ops.aten.mul.Tensor(sub_114, unsqueeze_396);  sub_114 = unsqueeze_396 = None
        sub_116 = torch.ops.aten.sub.Tensor(where_35, mul_540);  where_35 = mul_540 = None
        sub_117 = torch.ops.aten.sub.Tensor(sub_116, unsqueeze_393);  sub_116 = unsqueeze_393 = None
        mul_541 = torch.ops.aten.mul.Tensor(sub_117, unsqueeze_399);  sub_117 = unsqueeze_399 = None
        mul_542 = torch.ops.aten.mul.Tensor(sum_53, squeeze_85);  sum_53 = squeeze_85 = None
        convolution_backward_27 = torch.ops.aten.convolution_backward.default(mul_541, div_10, primals_182, [0], [1, 1], [1, 1], [1, 1], False, [0, 0], 184, [True, True, False]);  mul_541 = div_10 = primals_182 = None
        getitem_173 = convolution_backward_27[0]
        getitem_174 = convolution_backward_27[1];  convolution_backward_27 = None
        sub_27 = torch.ops.aten.sub.Tensor(convolution_33, getitem_55)
        mul_199 = torch.ops.aten.mul.Tensor(sub_27, rsqrt_27);  sub_27 = None
        unsqueeze_108 = torch.ops.aten.unsqueeze.default(primals_180, -1)
        unsqueeze_109 = torch.ops.aten.unsqueeze.default(unsqueeze_108, -1);  unsqueeze_108 = None
        mul_205 = torch.ops.aten.mul.Tensor(mul_199, unsqueeze_109);  mul_199 = unsqueeze_109 = None
        unsqueeze_110 = torch.ops.aten.unsqueeze.default(primals_181, -1);  primals_181 = None
        unsqueeze_111 = torch.ops.aten.unsqueeze.default(unsqueeze_110, -1);  unsqueeze_110 = None
        add_155 = torch.ops.aten.add.Tensor(mul_205, unsqueeze_111);  mul_205 = unsqueeze_111 = None
        le_18 = torch.ops.aten.le.Scalar(add_155, -3)
        lt_19 = torch.ops.aten.lt.Scalar(add_155, 3)
        div_49 = torch.ops.aten.div.Tensor(add_155, 3);  add_155 = None
        add_290 = torch.ops.aten.add.Tensor(div_49, 0.5);  div_49 = None
        mul_543 = torch.ops.aten.mul.Tensor(getitem_173, add_290);  add_290 = None
        where_36 = torch.ops.aten.where.self(lt_19, mul_543, getitem_173);  lt_19 = mul_543 = getitem_173 = None
        where_37 = torch.ops.aten.where.self(le_18, full_default, where_36);  le_18 = where_36 = None
        squeeze_81 = torch.ops.aten.squeeze.dims(getitem_55, [0, 2, 3]);  getitem_55 = None
        unsqueeze_400 = torch.ops.aten.unsqueeze.default(squeeze_81, 0);  squeeze_81 = None
        unsqueeze_401 = torch.ops.aten.unsqueeze.default(unsqueeze_400, 2);  unsqueeze_400 = None
        unsqueeze_402 = torch.ops.aten.unsqueeze.default(unsqueeze_401, 3);  unsqueeze_401 = None
        sum_54 = torch.ops.aten.sum.dim_IntList(where_37, [0, 2, 3])
        sub_118 = torch.ops.aten.sub.Tensor(convolution_33, unsqueeze_402);  convolution_33 = unsqueeze_402 = None
        mul_544 = torch.ops.aten.mul.Tensor(where_37, sub_118)
        sum_55 = torch.ops.aten.sum.dim_IntList(mul_544, [0, 2, 3]);  mul_544 = None
        mul_545 = torch.ops.aten.mul.Tensor(sum_54, 0.002551020408163265)
        unsqueeze_403 = torch.ops.aten.unsqueeze.default(mul_545, 0);  mul_545 = None
        unsqueeze_404 = torch.ops.aten.unsqueeze.default(unsqueeze_403, 2);  unsqueeze_403 = None
        unsqueeze_405 = torch.ops.aten.unsqueeze.default(unsqueeze_404, 3);  unsqueeze_404 = None
        mul_546 = torch.ops.aten.mul.Tensor(sum_55, 0.002551020408163265)
        squeeze_82 = torch.ops.aten.squeeze.dims(rsqrt_27, [0, 2, 3]);  rsqrt_27 = None
        mul_547 = torch.ops.aten.mul.Tensor(squeeze_82, squeeze_82)
        mul_548 = torch.ops.aten.mul.Tensor(mul_546, mul_547);  mul_546 = mul_547 = None
        unsqueeze_406 = torch.ops.aten.unsqueeze.default(mul_548, 0);  mul_548 = None
        unsqueeze_407 = torch.ops.aten.unsqueeze.default(unsqueeze_406, 2);  unsqueeze_406 = None
        unsqueeze_408 = torch.ops.aten.unsqueeze.default(unsqueeze_407, 3);  unsqueeze_407 = None
        mul_549 = torch.ops.aten.mul.Tensor(squeeze_82, primals_180);  primals_180 = None
        unsqueeze_409 = torch.ops.aten.unsqueeze.default(mul_549, 0);  mul_549 = None
        unsqueeze_410 = torch.ops.aten.unsqueeze.default(unsqueeze_409, 2);  unsqueeze_409 = None
        unsqueeze_411 = torch.ops.aten.unsqueeze.default(unsqueeze_410, 3);  unsqueeze_410 = None
        mul_550 = torch.ops.aten.mul.Tensor(sub_118, unsqueeze_408);  sub_118 = unsqueeze_408 = None
        sub_120 = torch.ops.aten.sub.Tensor(where_37, mul_550);  where_37 = mul_550 = None
        sub_121 = torch.ops.aten.sub.Tensor(sub_120, unsqueeze_405);  sub_120 = unsqueeze_405 = None
        mul_551 = torch.ops.aten.mul.Tensor(sub_121, unsqueeze_411);  sub_121 = unsqueeze_411 = None
        mul_552 = torch.ops.aten.mul.Tensor(sum_55, squeeze_82);  sum_55 = squeeze_82 = None
        convolution_backward_28 = torch.ops.aten.convolution_backward.default(mul_551, add_150, primals_176, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_551 = add_150 = primals_176 = None
        getitem_176 = convolution_backward_28[0]
        getitem_177 = convolution_backward_28[1];  convolution_backward_28 = None
        add_291 = torch.ops.aten.add.Tensor(getitem_167, getitem_176);  getitem_167 = getitem_176 = None
        sum_56 = torch.ops.aten.sum.dim_IntList(add_291, [0, 2, 3])
        sub_122 = torch.ops.aten.sub.Tensor(convolution_32, unsqueeze_414);  convolution_32 = unsqueeze_414 = None
        mul_553 = torch.ops.aten.mul.Tensor(add_291, sub_122)
        sum_57 = torch.ops.aten.sum.dim_IntList(mul_553, [0, 2, 3]);  mul_553 = None
        mul_554 = torch.ops.aten.mul.Tensor(sum_56, 0.002551020408163265)
        unsqueeze_415 = torch.ops.aten.unsqueeze.default(mul_554, 0);  mul_554 = None
        unsqueeze_416 = torch.ops.aten.unsqueeze.default(unsqueeze_415, 2);  unsqueeze_415 = None
        unsqueeze_417 = torch.ops.aten.unsqueeze.default(unsqueeze_416, 3);  unsqueeze_416 = None
        mul_555 = torch.ops.aten.mul.Tensor(sum_57, 0.002551020408163265)
        mul_556 = torch.ops.aten.mul.Tensor(squeeze_79, squeeze_79)
        mul_557 = torch.ops.aten.mul.Tensor(mul_555, mul_556);  mul_555 = mul_556 = None
        unsqueeze_418 = torch.ops.aten.unsqueeze.default(mul_557, 0);  mul_557 = None
        unsqueeze_419 = torch.ops.aten.unsqueeze.default(unsqueeze_418, 2);  unsqueeze_418 = None
        unsqueeze_420 = torch.ops.aten.unsqueeze.default(unsqueeze_419, 3);  unsqueeze_419 = None
        mul_558 = torch.ops.aten.mul.Tensor(squeeze_79, primals_174);  primals_174 = None
        unsqueeze_421 = torch.ops.aten.unsqueeze.default(mul_558, 0);  mul_558 = None
        unsqueeze_422 = torch.ops.aten.unsqueeze.default(unsqueeze_421, 2);  unsqueeze_421 = None
        unsqueeze_423 = torch.ops.aten.unsqueeze.default(unsqueeze_422, 3);  unsqueeze_422 = None
        mul_559 = torch.ops.aten.mul.Tensor(sub_122, unsqueeze_420);  sub_122 = unsqueeze_420 = None
        sub_124 = torch.ops.aten.sub.Tensor(add_291, mul_559);  mul_559 = None
        sub_125 = torch.ops.aten.sub.Tensor(sub_124, unsqueeze_417);  sub_124 = unsqueeze_417 = None
        mul_560 = torch.ops.aten.mul.Tensor(sub_125, unsqueeze_423);  sub_125 = unsqueeze_423 = None
        mul_561 = torch.ops.aten.mul.Tensor(sum_57, squeeze_79);  sum_57 = squeeze_79 = None
        convolution_backward_29 = torch.ops.aten.convolution_backward.default(mul_560, div_9, primals_170, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_560 = div_9 = primals_170 = None
        getitem_179 = convolution_backward_29[0]
        getitem_180 = convolution_backward_29[1];  convolution_backward_29 = None
        sub_25 = torch.ops.aten.sub.Tensor(convolution_31, getitem_51)
        mul_184 = torch.ops.aten.mul.Tensor(sub_25, rsqrt_25);  sub_25 = None
        unsqueeze_100 = torch.ops.aten.unsqueeze.default(primals_168, -1)
        unsqueeze_101 = torch.ops.aten.unsqueeze.default(unsqueeze_100, -1);  unsqueeze_100 = None
        mul_190 = torch.ops.aten.mul.Tensor(mul_184, unsqueeze_101);  mul_184 = unsqueeze_101 = None
        unsqueeze_102 = torch.ops.aten.unsqueeze.default(primals_169, -1);  primals_169 = None
        unsqueeze_103 = torch.ops.aten.unsqueeze.default(unsqueeze_102, -1);  unsqueeze_102 = None
        add_143 = torch.ops.aten.add.Tensor(mul_190, unsqueeze_103);  mul_190 = unsqueeze_103 = None
        le_19 = torch.ops.aten.le.Scalar(add_143, -3)
        lt_20 = torch.ops.aten.lt.Scalar(add_143, 3)
        div_50 = torch.ops.aten.div.Tensor(add_143, 3);  add_143 = None
        add_292 = torch.ops.aten.add.Tensor(div_50, 0.5);  div_50 = None
        mul_562 = torch.ops.aten.mul.Tensor(getitem_179, add_292);  add_292 = None
        where_38 = torch.ops.aten.where.self(lt_20, mul_562, getitem_179);  lt_20 = mul_562 = getitem_179 = None
        where_39 = torch.ops.aten.where.self(le_19, full_default, where_38);  le_19 = where_38 = None
        squeeze_75 = torch.ops.aten.squeeze.dims(getitem_51, [0, 2, 3]);  getitem_51 = None
        unsqueeze_424 = torch.ops.aten.unsqueeze.default(squeeze_75, 0);  squeeze_75 = None
        unsqueeze_425 = torch.ops.aten.unsqueeze.default(unsqueeze_424, 2);  unsqueeze_424 = None
        unsqueeze_426 = torch.ops.aten.unsqueeze.default(unsqueeze_425, 3);  unsqueeze_425 = None
        sum_58 = torch.ops.aten.sum.dim_IntList(where_39, [0, 2, 3])
        sub_126 = torch.ops.aten.sub.Tensor(convolution_31, unsqueeze_426);  convolution_31 = unsqueeze_426 = None
        mul_563 = torch.ops.aten.mul.Tensor(where_39, sub_126)
        sum_59 = torch.ops.aten.sum.dim_IntList(mul_563, [0, 2, 3]);  mul_563 = None
        mul_564 = torch.ops.aten.mul.Tensor(sum_58, 0.002551020408163265)
        unsqueeze_427 = torch.ops.aten.unsqueeze.default(mul_564, 0);  mul_564 = None
        unsqueeze_428 = torch.ops.aten.unsqueeze.default(unsqueeze_427, 2);  unsqueeze_427 = None
        unsqueeze_429 = torch.ops.aten.unsqueeze.default(unsqueeze_428, 3);  unsqueeze_428 = None
        mul_565 = torch.ops.aten.mul.Tensor(sum_59, 0.002551020408163265)
        squeeze_76 = torch.ops.aten.squeeze.dims(rsqrt_25, [0, 2, 3]);  rsqrt_25 = None
        mul_566 = torch.ops.aten.mul.Tensor(squeeze_76, squeeze_76)
        mul_567 = torch.ops.aten.mul.Tensor(mul_565, mul_566);  mul_565 = mul_566 = None
        unsqueeze_430 = torch.ops.aten.unsqueeze.default(mul_567, 0);  mul_567 = None
        unsqueeze_431 = torch.ops.aten.unsqueeze.default(unsqueeze_430, 2);  unsqueeze_430 = None
        unsqueeze_432 = torch.ops.aten.unsqueeze.default(unsqueeze_431, 3);  unsqueeze_431 = None
        mul_568 = torch.ops.aten.mul.Tensor(squeeze_76, primals_168);  primals_168 = None
        unsqueeze_433 = torch.ops.aten.unsqueeze.default(mul_568, 0);  mul_568 = None
        unsqueeze_434 = torch.ops.aten.unsqueeze.default(unsqueeze_433, 2);  unsqueeze_433 = None
        unsqueeze_435 = torch.ops.aten.unsqueeze.default(unsqueeze_434, 3);  unsqueeze_434 = None
        mul_569 = torch.ops.aten.mul.Tensor(sub_126, unsqueeze_432);  sub_126 = unsqueeze_432 = None
        sub_128 = torch.ops.aten.sub.Tensor(where_39, mul_569);  where_39 = mul_569 = None
        sub_129 = torch.ops.aten.sub.Tensor(sub_128, unsqueeze_429);  sub_128 = unsqueeze_429 = None
        mul_570 = torch.ops.aten.mul.Tensor(sub_129, unsqueeze_435);  sub_129 = unsqueeze_435 = None
        mul_571 = torch.ops.aten.mul.Tensor(sum_59, squeeze_76);  sum_59 = squeeze_76 = None
        convolution_backward_30 = torch.ops.aten.convolution_backward.default(mul_570, div_8, primals_164, [0], [1, 1], [1, 1], [1, 1], False, [0, 0], 184, [True, True, False]);  mul_570 = div_8 = primals_164 = None
        getitem_182 = convolution_backward_30[0]
        getitem_183 = convolution_backward_30[1];  convolution_backward_30 = None
        sub_24 = torch.ops.aten.sub.Tensor(convolution_30, getitem_49)
        mul_176 = torch.ops.aten.mul.Tensor(sub_24, rsqrt_24);  sub_24 = None
        unsqueeze_96 = torch.ops.aten.unsqueeze.default(primals_162, -1)
        unsqueeze_97 = torch.ops.aten.unsqueeze.default(unsqueeze_96, -1);  unsqueeze_96 = None
        mul_182 = torch.ops.aten.mul.Tensor(mul_176, unsqueeze_97);  mul_176 = unsqueeze_97 = None
        unsqueeze_98 = torch.ops.aten.unsqueeze.default(primals_163, -1);  primals_163 = None
        unsqueeze_99 = torch.ops.aten.unsqueeze.default(unsqueeze_98, -1);  unsqueeze_98 = None
        add_137 = torch.ops.aten.add.Tensor(mul_182, unsqueeze_99);  mul_182 = unsqueeze_99 = None
        le_20 = torch.ops.aten.le.Scalar(add_137, -3)
        lt_21 = torch.ops.aten.lt.Scalar(add_137, 3)
        div_51 = torch.ops.aten.div.Tensor(add_137, 3);  add_137 = None
        add_293 = torch.ops.aten.add.Tensor(div_51, 0.5);  div_51 = None
        mul_572 = torch.ops.aten.mul.Tensor(getitem_182, add_293);  add_293 = None
        where_40 = torch.ops.aten.where.self(lt_21, mul_572, getitem_182);  lt_21 = mul_572 = getitem_182 = None
        where_41 = torch.ops.aten.where.self(le_20, full_default, where_40);  le_20 = where_40 = None
        squeeze_72 = torch.ops.aten.squeeze.dims(getitem_49, [0, 2, 3]);  getitem_49 = None
        unsqueeze_436 = torch.ops.aten.unsqueeze.default(squeeze_72, 0);  squeeze_72 = None
        unsqueeze_437 = torch.ops.aten.unsqueeze.default(unsqueeze_436, 2);  unsqueeze_436 = None
        unsqueeze_438 = torch.ops.aten.unsqueeze.default(unsqueeze_437, 3);  unsqueeze_437 = None
        sum_60 = torch.ops.aten.sum.dim_IntList(where_41, [0, 2, 3])
        sub_130 = torch.ops.aten.sub.Tensor(convolution_30, unsqueeze_438);  convolution_30 = unsqueeze_438 = None
        mul_573 = torch.ops.aten.mul.Tensor(where_41, sub_130)
        sum_61 = torch.ops.aten.sum.dim_IntList(mul_573, [0, 2, 3]);  mul_573 = None
        mul_574 = torch.ops.aten.mul.Tensor(sum_60, 0.002551020408163265)
        unsqueeze_439 = torch.ops.aten.unsqueeze.default(mul_574, 0);  mul_574 = None
        unsqueeze_440 = torch.ops.aten.unsqueeze.default(unsqueeze_439, 2);  unsqueeze_439 = None
        unsqueeze_441 = torch.ops.aten.unsqueeze.default(unsqueeze_440, 3);  unsqueeze_440 = None
        mul_575 = torch.ops.aten.mul.Tensor(sum_61, 0.002551020408163265)
        squeeze_73 = torch.ops.aten.squeeze.dims(rsqrt_24, [0, 2, 3]);  rsqrt_24 = None
        mul_576 = torch.ops.aten.mul.Tensor(squeeze_73, squeeze_73)
        mul_577 = torch.ops.aten.mul.Tensor(mul_575, mul_576);  mul_575 = mul_576 = None
        unsqueeze_442 = torch.ops.aten.unsqueeze.default(mul_577, 0);  mul_577 = None
        unsqueeze_443 = torch.ops.aten.unsqueeze.default(unsqueeze_442, 2);  unsqueeze_442 = None
        unsqueeze_444 = torch.ops.aten.unsqueeze.default(unsqueeze_443, 3);  unsqueeze_443 = None
        mul_578 = torch.ops.aten.mul.Tensor(squeeze_73, primals_162);  primals_162 = None
        unsqueeze_445 = torch.ops.aten.unsqueeze.default(mul_578, 0);  mul_578 = None
        unsqueeze_446 = torch.ops.aten.unsqueeze.default(unsqueeze_445, 2);  unsqueeze_445 = None
        unsqueeze_447 = torch.ops.aten.unsqueeze.default(unsqueeze_446, 3);  unsqueeze_446 = None
        mul_579 = torch.ops.aten.mul.Tensor(sub_130, unsqueeze_444);  sub_130 = unsqueeze_444 = None
        sub_132 = torch.ops.aten.sub.Tensor(where_41, mul_579);  where_41 = mul_579 = None
        sub_133 = torch.ops.aten.sub.Tensor(sub_132, unsqueeze_441);  sub_132 = unsqueeze_441 = None
        mul_580 = torch.ops.aten.mul.Tensor(sub_133, unsqueeze_447);  sub_133 = unsqueeze_447 = None
        mul_581 = torch.ops.aten.mul.Tensor(sum_61, squeeze_73);  sum_61 = squeeze_73 = None
        convolution_backward_31 = torch.ops.aten.convolution_backward.default(mul_580, add_132, primals_158, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_580 = add_132 = primals_158 = None
        getitem_185 = convolution_backward_31[0]
        getitem_186 = convolution_backward_31[1];  convolution_backward_31 = None
        add_294 = torch.ops.aten.add.Tensor(add_291, getitem_185);  add_291 = getitem_185 = None
        sum_62 = torch.ops.aten.sum.dim_IntList(add_294, [0, 2, 3])
        sub_134 = torch.ops.aten.sub.Tensor(convolution_29, unsqueeze_450);  convolution_29 = unsqueeze_450 = None
        mul_582 = torch.ops.aten.mul.Tensor(add_294, sub_134)
        sum_63 = torch.ops.aten.sum.dim_IntList(mul_582, [0, 2, 3]);  mul_582 = None
        mul_583 = torch.ops.aten.mul.Tensor(sum_62, 0.002551020408163265)
        unsqueeze_451 = torch.ops.aten.unsqueeze.default(mul_583, 0);  mul_583 = None
        unsqueeze_452 = torch.ops.aten.unsqueeze.default(unsqueeze_451, 2);  unsqueeze_451 = None
        unsqueeze_453 = torch.ops.aten.unsqueeze.default(unsqueeze_452, 3);  unsqueeze_452 = None
        mul_584 = torch.ops.aten.mul.Tensor(sum_63, 0.002551020408163265)
        mul_585 = torch.ops.aten.mul.Tensor(squeeze_70, squeeze_70)
        mul_586 = torch.ops.aten.mul.Tensor(mul_584, mul_585);  mul_584 = mul_585 = None
        unsqueeze_454 = torch.ops.aten.unsqueeze.default(mul_586, 0);  mul_586 = None
        unsqueeze_455 = torch.ops.aten.unsqueeze.default(unsqueeze_454, 2);  unsqueeze_454 = None
        unsqueeze_456 = torch.ops.aten.unsqueeze.default(unsqueeze_455, 3);  unsqueeze_455 = None
        mul_587 = torch.ops.aten.mul.Tensor(squeeze_70, primals_156);  primals_156 = None
        unsqueeze_457 = torch.ops.aten.unsqueeze.default(mul_587, 0);  mul_587 = None
        unsqueeze_458 = torch.ops.aten.unsqueeze.default(unsqueeze_457, 2);  unsqueeze_457 = None
        unsqueeze_459 = torch.ops.aten.unsqueeze.default(unsqueeze_458, 3);  unsqueeze_458 = None
        mul_588 = torch.ops.aten.mul.Tensor(sub_134, unsqueeze_456);  sub_134 = unsqueeze_456 = None
        sub_136 = torch.ops.aten.sub.Tensor(add_294, mul_588);  mul_588 = None
        sub_137 = torch.ops.aten.sub.Tensor(sub_136, unsqueeze_453);  sub_136 = unsqueeze_453 = None
        mul_589 = torch.ops.aten.mul.Tensor(sub_137, unsqueeze_459);  sub_137 = unsqueeze_459 = None
        mul_590 = torch.ops.aten.mul.Tensor(sum_63, squeeze_70);  sum_63 = squeeze_70 = None
        convolution_backward_32 = torch.ops.aten.convolution_backward.default(mul_589, div_7, primals_152, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_589 = div_7 = primals_152 = None
        getitem_188 = convolution_backward_32[0]
        getitem_189 = convolution_backward_32[1];  convolution_backward_32 = None
        sub_22 = torch.ops.aten.sub.Tensor(convolution_28, getitem_45)
        mul_161 = torch.ops.aten.mul.Tensor(sub_22, rsqrt_22);  sub_22 = None
        unsqueeze_88 = torch.ops.aten.unsqueeze.default(primals_150, -1)
        unsqueeze_89 = torch.ops.aten.unsqueeze.default(unsqueeze_88, -1);  unsqueeze_88 = None
        mul_167 = torch.ops.aten.mul.Tensor(mul_161, unsqueeze_89);  mul_161 = unsqueeze_89 = None
        unsqueeze_90 = torch.ops.aten.unsqueeze.default(primals_151, -1);  primals_151 = None
        unsqueeze_91 = torch.ops.aten.unsqueeze.default(unsqueeze_90, -1);  unsqueeze_90 = None
        add_125 = torch.ops.aten.add.Tensor(mul_167, unsqueeze_91);  mul_167 = unsqueeze_91 = None
        le_21 = torch.ops.aten.le.Scalar(add_125, -3)
        lt_22 = torch.ops.aten.lt.Scalar(add_125, 3)
        div_52 = torch.ops.aten.div.Tensor(add_125, 3);  add_125 = None
        add_295 = torch.ops.aten.add.Tensor(div_52, 0.5);  div_52 = None
        mul_591 = torch.ops.aten.mul.Tensor(getitem_188, add_295);  add_295 = None
        where_42 = torch.ops.aten.where.self(lt_22, mul_591, getitem_188);  lt_22 = mul_591 = getitem_188 = None
        where_43 = torch.ops.aten.where.self(le_21, full_default, where_42);  le_21 = where_42 = None
        squeeze_66 = torch.ops.aten.squeeze.dims(getitem_45, [0, 2, 3]);  getitem_45 = None
        unsqueeze_460 = torch.ops.aten.unsqueeze.default(squeeze_66, 0);  squeeze_66 = None
        unsqueeze_461 = torch.ops.aten.unsqueeze.default(unsqueeze_460, 2);  unsqueeze_460 = None
        unsqueeze_462 = torch.ops.aten.unsqueeze.default(unsqueeze_461, 3);  unsqueeze_461 = None
        sum_64 = torch.ops.aten.sum.dim_IntList(where_43, [0, 2, 3])
        sub_138 = torch.ops.aten.sub.Tensor(convolution_28, unsqueeze_462);  convolution_28 = unsqueeze_462 = None
        mul_592 = torch.ops.aten.mul.Tensor(where_43, sub_138)
        sum_65 = torch.ops.aten.sum.dim_IntList(mul_592, [0, 2, 3]);  mul_592 = None
        mul_593 = torch.ops.aten.mul.Tensor(sum_64, 0.002551020408163265)
        unsqueeze_463 = torch.ops.aten.unsqueeze.default(mul_593, 0);  mul_593 = None
        unsqueeze_464 = torch.ops.aten.unsqueeze.default(unsqueeze_463, 2);  unsqueeze_463 = None
        unsqueeze_465 = torch.ops.aten.unsqueeze.default(unsqueeze_464, 3);  unsqueeze_464 = None
        mul_594 = torch.ops.aten.mul.Tensor(sum_65, 0.002551020408163265)
        squeeze_67 = torch.ops.aten.squeeze.dims(rsqrt_22, [0, 2, 3]);  rsqrt_22 = None
        mul_595 = torch.ops.aten.mul.Tensor(squeeze_67, squeeze_67)
        mul_596 = torch.ops.aten.mul.Tensor(mul_594, mul_595);  mul_594 = mul_595 = None
        unsqueeze_466 = torch.ops.aten.unsqueeze.default(mul_596, 0);  mul_596 = None
        unsqueeze_467 = torch.ops.aten.unsqueeze.default(unsqueeze_466, 2);  unsqueeze_466 = None
        unsqueeze_468 = torch.ops.aten.unsqueeze.default(unsqueeze_467, 3);  unsqueeze_467 = None
        mul_597 = torch.ops.aten.mul.Tensor(squeeze_67, primals_150);  primals_150 = None
        unsqueeze_469 = torch.ops.aten.unsqueeze.default(mul_597, 0);  mul_597 = None
        unsqueeze_470 = torch.ops.aten.unsqueeze.default(unsqueeze_469, 2);  unsqueeze_469 = None
        unsqueeze_471 = torch.ops.aten.unsqueeze.default(unsqueeze_470, 3);  unsqueeze_470 = None
        mul_598 = torch.ops.aten.mul.Tensor(sub_138, unsqueeze_468);  sub_138 = unsqueeze_468 = None
        sub_140 = torch.ops.aten.sub.Tensor(where_43, mul_598);  where_43 = mul_598 = None
        sub_141 = torch.ops.aten.sub.Tensor(sub_140, unsqueeze_465);  sub_140 = unsqueeze_465 = None
        mul_599 = torch.ops.aten.mul.Tensor(sub_141, unsqueeze_471);  sub_141 = unsqueeze_471 = None
        mul_600 = torch.ops.aten.mul.Tensor(sum_65, squeeze_67);  sum_65 = squeeze_67 = None
        convolution_backward_33 = torch.ops.aten.convolution_backward.default(mul_599, div_6, primals_146, [0], [1, 1], [1, 1], [1, 1], False, [0, 0], 200, [True, True, False]);  mul_599 = div_6 = primals_146 = None
        getitem_191 = convolution_backward_33[0]
        getitem_192 = convolution_backward_33[1];  convolution_backward_33 = None
        sub_21 = torch.ops.aten.sub.Tensor(convolution_27, getitem_43)
        mul_153 = torch.ops.aten.mul.Tensor(sub_21, rsqrt_21);  sub_21 = None
        unsqueeze_84 = torch.ops.aten.unsqueeze.default(primals_144, -1)
        unsqueeze_85 = torch.ops.aten.unsqueeze.default(unsqueeze_84, -1);  unsqueeze_84 = None
        mul_159 = torch.ops.aten.mul.Tensor(mul_153, unsqueeze_85);  mul_153 = unsqueeze_85 = None
        unsqueeze_86 = torch.ops.aten.unsqueeze.default(primals_145, -1);  primals_145 = None
        unsqueeze_87 = torch.ops.aten.unsqueeze.default(unsqueeze_86, -1);  unsqueeze_86 = None
        add_119 = torch.ops.aten.add.Tensor(mul_159, unsqueeze_87);  mul_159 = unsqueeze_87 = None
        le_22 = torch.ops.aten.le.Scalar(add_119, -3)
        lt_23 = torch.ops.aten.lt.Scalar(add_119, 3)
        div_53 = torch.ops.aten.div.Tensor(add_119, 3);  add_119 = None
        add_296 = torch.ops.aten.add.Tensor(div_53, 0.5);  div_53 = None
        mul_601 = torch.ops.aten.mul.Tensor(getitem_191, add_296);  add_296 = None
        where_44 = torch.ops.aten.where.self(lt_23, mul_601, getitem_191);  lt_23 = mul_601 = getitem_191 = None
        where_45 = torch.ops.aten.where.self(le_22, full_default, where_44);  le_22 = where_44 = None
        squeeze_63 = torch.ops.aten.squeeze.dims(getitem_43, [0, 2, 3]);  getitem_43 = None
        unsqueeze_472 = torch.ops.aten.unsqueeze.default(squeeze_63, 0);  squeeze_63 = None
        unsqueeze_473 = torch.ops.aten.unsqueeze.default(unsqueeze_472, 2);  unsqueeze_472 = None
        unsqueeze_474 = torch.ops.aten.unsqueeze.default(unsqueeze_473, 3);  unsqueeze_473 = None
        sum_66 = torch.ops.aten.sum.dim_IntList(where_45, [0, 2, 3])
        sub_142 = torch.ops.aten.sub.Tensor(convolution_27, unsqueeze_474);  convolution_27 = unsqueeze_474 = None
        mul_602 = torch.ops.aten.mul.Tensor(where_45, sub_142)
        sum_67 = torch.ops.aten.sum.dim_IntList(mul_602, [0, 2, 3]);  mul_602 = None
        mul_603 = torch.ops.aten.mul.Tensor(sum_66, 0.002551020408163265)
        unsqueeze_475 = torch.ops.aten.unsqueeze.default(mul_603, 0);  mul_603 = None
        unsqueeze_476 = torch.ops.aten.unsqueeze.default(unsqueeze_475, 2);  unsqueeze_475 = None
        unsqueeze_477 = torch.ops.aten.unsqueeze.default(unsqueeze_476, 3);  unsqueeze_476 = None
        mul_604 = torch.ops.aten.mul.Tensor(sum_67, 0.002551020408163265)
        squeeze_64 = torch.ops.aten.squeeze.dims(rsqrt_21, [0, 2, 3]);  rsqrt_21 = None
        mul_605 = torch.ops.aten.mul.Tensor(squeeze_64, squeeze_64)
        mul_606 = torch.ops.aten.mul.Tensor(mul_604, mul_605);  mul_604 = mul_605 = None
        unsqueeze_478 = torch.ops.aten.unsqueeze.default(mul_606, 0);  mul_606 = None
        unsqueeze_479 = torch.ops.aten.unsqueeze.default(unsqueeze_478, 2);  unsqueeze_478 = None
        unsqueeze_480 = torch.ops.aten.unsqueeze.default(unsqueeze_479, 3);  unsqueeze_479 = None
        mul_607 = torch.ops.aten.mul.Tensor(squeeze_64, primals_144);  primals_144 = None
        unsqueeze_481 = torch.ops.aten.unsqueeze.default(mul_607, 0);  mul_607 = None
        unsqueeze_482 = torch.ops.aten.unsqueeze.default(unsqueeze_481, 2);  unsqueeze_481 = None
        unsqueeze_483 = torch.ops.aten.unsqueeze.default(unsqueeze_482, 3);  unsqueeze_482 = None
        mul_608 = torch.ops.aten.mul.Tensor(sub_142, unsqueeze_480);  sub_142 = unsqueeze_480 = None
        sub_144 = torch.ops.aten.sub.Tensor(where_45, mul_608);  where_45 = mul_608 = None
        sub_145 = torch.ops.aten.sub.Tensor(sub_144, unsqueeze_477);  sub_144 = unsqueeze_477 = None
        mul_609 = torch.ops.aten.mul.Tensor(sub_145, unsqueeze_483);  sub_145 = unsqueeze_483 = None
        mul_610 = torch.ops.aten.mul.Tensor(sum_67, squeeze_64);  sum_67 = squeeze_64 = None
        convolution_backward_34 = torch.ops.aten.convolution_backward.default(mul_609, add_114, primals_140, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_609 = add_114 = primals_140 = None
        getitem_194 = convolution_backward_34[0]
        getitem_195 = convolution_backward_34[1];  convolution_backward_34 = None
        add_297 = torch.ops.aten.add.Tensor(add_294, getitem_194);  add_294 = getitem_194 = None
        sum_68 = torch.ops.aten.sum.dim_IntList(add_297, [0, 2, 3])
        sub_146 = torch.ops.aten.sub.Tensor(convolution_26, unsqueeze_486);  convolution_26 = unsqueeze_486 = None
        mul_611 = torch.ops.aten.mul.Tensor(add_297, sub_146)
        sum_69 = torch.ops.aten.sum.dim_IntList(mul_611, [0, 2, 3]);  mul_611 = None
        mul_612 = torch.ops.aten.mul.Tensor(sum_68, 0.002551020408163265)
        unsqueeze_487 = torch.ops.aten.unsqueeze.default(mul_612, 0);  mul_612 = None
        unsqueeze_488 = torch.ops.aten.unsqueeze.default(unsqueeze_487, 2);  unsqueeze_487 = None
        unsqueeze_489 = torch.ops.aten.unsqueeze.default(unsqueeze_488, 3);  unsqueeze_488 = None
        mul_613 = torch.ops.aten.mul.Tensor(sum_69, 0.002551020408163265)
        mul_614 = torch.ops.aten.mul.Tensor(squeeze_61, squeeze_61)
        mul_615 = torch.ops.aten.mul.Tensor(mul_613, mul_614);  mul_613 = mul_614 = None
        unsqueeze_490 = torch.ops.aten.unsqueeze.default(mul_615, 0);  mul_615 = None
        unsqueeze_491 = torch.ops.aten.unsqueeze.default(unsqueeze_490, 2);  unsqueeze_490 = None
        unsqueeze_492 = torch.ops.aten.unsqueeze.default(unsqueeze_491, 3);  unsqueeze_491 = None
        mul_616 = torch.ops.aten.mul.Tensor(squeeze_61, primals_138);  primals_138 = None
        unsqueeze_493 = torch.ops.aten.unsqueeze.default(mul_616, 0);  mul_616 = None
        unsqueeze_494 = torch.ops.aten.unsqueeze.default(unsqueeze_493, 2);  unsqueeze_493 = None
        unsqueeze_495 = torch.ops.aten.unsqueeze.default(unsqueeze_494, 3);  unsqueeze_494 = None
        mul_617 = torch.ops.aten.mul.Tensor(sub_146, unsqueeze_492);  sub_146 = unsqueeze_492 = None
        sub_148 = torch.ops.aten.sub.Tensor(add_297, mul_617);  add_297 = mul_617 = None
        sub_149 = torch.ops.aten.sub.Tensor(sub_148, unsqueeze_489);  sub_148 = unsqueeze_489 = None
        mul_618 = torch.ops.aten.mul.Tensor(sub_149, unsqueeze_495);  sub_149 = unsqueeze_495 = None
        mul_619 = torch.ops.aten.mul.Tensor(sum_69, squeeze_61);  sum_69 = squeeze_61 = None
        convolution_backward_35 = torch.ops.aten.convolution_backward.default(mul_618, div_5, primals_134, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_618 = div_5 = primals_134 = None
        getitem_197 = convolution_backward_35[0]
        getitem_198 = convolution_backward_35[1];  convolution_backward_35 = None
        sub_19 = torch.ops.aten.sub.Tensor(convolution_25, getitem_39)
        mul_138 = torch.ops.aten.mul.Tensor(sub_19, rsqrt_19);  sub_19 = None
        unsqueeze_76 = torch.ops.aten.unsqueeze.default(primals_132, -1)
        unsqueeze_77 = torch.ops.aten.unsqueeze.default(unsqueeze_76, -1);  unsqueeze_76 = None
        mul_144 = torch.ops.aten.mul.Tensor(mul_138, unsqueeze_77);  mul_138 = unsqueeze_77 = None
        unsqueeze_78 = torch.ops.aten.unsqueeze.default(primals_133, -1);  primals_133 = None
        unsqueeze_79 = torch.ops.aten.unsqueeze.default(unsqueeze_78, -1);  unsqueeze_78 = None
        add_108 = torch.ops.aten.add.Tensor(mul_144, unsqueeze_79);  mul_144 = unsqueeze_79 = None
        le_23 = torch.ops.aten.le.Scalar(add_108, -3)
        lt_24 = torch.ops.aten.lt.Scalar(add_108, 3)
        div_54 = torch.ops.aten.div.Tensor(add_108, 3);  add_108 = None
        add_298 = torch.ops.aten.add.Tensor(div_54, 0.5);  div_54 = None
        mul_620 = torch.ops.aten.mul.Tensor(getitem_197, add_298);  add_298 = None
        where_46 = torch.ops.aten.where.self(lt_24, mul_620, getitem_197);  lt_24 = mul_620 = getitem_197 = None
        where_47 = torch.ops.aten.where.self(le_23, full_default, where_46);  le_23 = where_46 = None
        squeeze_57 = torch.ops.aten.squeeze.dims(getitem_39, [0, 2, 3]);  getitem_39 = None
        unsqueeze_496 = torch.ops.aten.unsqueeze.default(squeeze_57, 0);  squeeze_57 = None
        unsqueeze_497 = torch.ops.aten.unsqueeze.default(unsqueeze_496, 2);  unsqueeze_496 = None
        unsqueeze_498 = torch.ops.aten.unsqueeze.default(unsqueeze_497, 3);  unsqueeze_497 = None
        sum_70 = torch.ops.aten.sum.dim_IntList(where_47, [0, 2, 3])
        sub_150 = torch.ops.aten.sub.Tensor(convolution_25, unsqueeze_498);  convolution_25 = unsqueeze_498 = None
        mul_621 = torch.ops.aten.mul.Tensor(where_47, sub_150)
        sum_71 = torch.ops.aten.sum.dim_IntList(mul_621, [0, 2, 3]);  mul_621 = None
        mul_622 = torch.ops.aten.mul.Tensor(sum_70, 0.002551020408163265)
        unsqueeze_499 = torch.ops.aten.unsqueeze.default(mul_622, 0);  mul_622 = None
        unsqueeze_500 = torch.ops.aten.unsqueeze.default(unsqueeze_499, 2);  unsqueeze_499 = None
        unsqueeze_501 = torch.ops.aten.unsqueeze.default(unsqueeze_500, 3);  unsqueeze_500 = None
        mul_623 = torch.ops.aten.mul.Tensor(sum_71, 0.002551020408163265)
        squeeze_58 = torch.ops.aten.squeeze.dims(rsqrt_19, [0, 2, 3]);  rsqrt_19 = None
        mul_624 = torch.ops.aten.mul.Tensor(squeeze_58, squeeze_58)
        mul_625 = torch.ops.aten.mul.Tensor(mul_623, mul_624);  mul_623 = mul_624 = None
        unsqueeze_502 = torch.ops.aten.unsqueeze.default(mul_625, 0);  mul_625 = None
        unsqueeze_503 = torch.ops.aten.unsqueeze.default(unsqueeze_502, 2);  unsqueeze_502 = None
        unsqueeze_504 = torch.ops.aten.unsqueeze.default(unsqueeze_503, 3);  unsqueeze_503 = None
        mul_626 = torch.ops.aten.mul.Tensor(squeeze_58, primals_132);  primals_132 = None
        unsqueeze_505 = torch.ops.aten.unsqueeze.default(mul_626, 0);  mul_626 = None
        unsqueeze_506 = torch.ops.aten.unsqueeze.default(unsqueeze_505, 2);  unsqueeze_505 = None
        unsqueeze_507 = torch.ops.aten.unsqueeze.default(unsqueeze_506, 3);  unsqueeze_506 = None
        mul_627 = torch.ops.aten.mul.Tensor(sub_150, unsqueeze_504);  sub_150 = unsqueeze_504 = None
        sub_152 = torch.ops.aten.sub.Tensor(where_47, mul_627);  where_47 = mul_627 = None
        sub_153 = torch.ops.aten.sub.Tensor(sub_152, unsqueeze_501);  sub_152 = unsqueeze_501 = None
        mul_628 = torch.ops.aten.mul.Tensor(sub_153, unsqueeze_507);  sub_153 = unsqueeze_507 = None
        mul_629 = torch.ops.aten.mul.Tensor(sum_71, squeeze_58);  sum_71 = squeeze_58 = None
        convolution_backward_36 = torch.ops.aten.convolution_backward.default(mul_628, div_4, primals_128, [0], [2, 2], [1, 1], [1, 1], False, [0, 0], 240, [True, True, False]);  mul_628 = div_4 = primals_128 = None
        getitem_200 = convolution_backward_36[0]
        getitem_201 = convolution_backward_36[1];  convolution_backward_36 = None
        sub_18 = torch.ops.aten.sub.Tensor(convolution_24, getitem_37)
        mul_130 = torch.ops.aten.mul.Tensor(sub_18, rsqrt_18);  sub_18 = None
        unsqueeze_72 = torch.ops.aten.unsqueeze.default(primals_126, -1)
        unsqueeze_73 = torch.ops.aten.unsqueeze.default(unsqueeze_72, -1);  unsqueeze_72 = None
        mul_136 = torch.ops.aten.mul.Tensor(mul_130, unsqueeze_73);  mul_130 = unsqueeze_73 = None
        unsqueeze_74 = torch.ops.aten.unsqueeze.default(primals_127, -1);  primals_127 = None
        unsqueeze_75 = torch.ops.aten.unsqueeze.default(unsqueeze_74, -1);  unsqueeze_74 = None
        add_102 = torch.ops.aten.add.Tensor(mul_136, unsqueeze_75);  mul_136 = unsqueeze_75 = None
        le_24 = torch.ops.aten.le.Scalar(add_102, -3)
        lt_25 = torch.ops.aten.lt.Scalar(add_102, 3)
        div_55 = torch.ops.aten.div.Tensor(add_102, 3);  add_102 = None
        add_299 = torch.ops.aten.add.Tensor(div_55, 0.5);  div_55 = None
        mul_630 = torch.ops.aten.mul.Tensor(getitem_200, add_299);  add_299 = None
        where_48 = torch.ops.aten.where.self(lt_25, mul_630, getitem_200);  lt_25 = mul_630 = getitem_200 = None
        where_49 = torch.ops.aten.where.self(le_24, full_default, where_48);  le_24 = where_48 = None
        squeeze_54 = torch.ops.aten.squeeze.dims(getitem_37, [0, 2, 3]);  getitem_37 = None
        unsqueeze_508 = torch.ops.aten.unsqueeze.default(squeeze_54, 0);  squeeze_54 = None
        unsqueeze_509 = torch.ops.aten.unsqueeze.default(unsqueeze_508, 2);  unsqueeze_508 = None
        unsqueeze_510 = torch.ops.aten.unsqueeze.default(unsqueeze_509, 3);  unsqueeze_509 = None
        sum_72 = torch.ops.aten.sum.dim_IntList(where_49, [0, 2, 3])
        sub_154 = torch.ops.aten.sub.Tensor(convolution_24, unsqueeze_510);  convolution_24 = unsqueeze_510 = None
        mul_631 = torch.ops.aten.mul.Tensor(where_49, sub_154)
        sum_73 = torch.ops.aten.sum.dim_IntList(mul_631, [0, 2, 3]);  mul_631 = None
        mul_632 = torch.ops.aten.mul.Tensor(sum_72, 0.0006377551020408163)
        unsqueeze_511 = torch.ops.aten.unsqueeze.default(mul_632, 0);  mul_632 = None
        unsqueeze_512 = torch.ops.aten.unsqueeze.default(unsqueeze_511, 2);  unsqueeze_511 = None
        unsqueeze_513 = torch.ops.aten.unsqueeze.default(unsqueeze_512, 3);  unsqueeze_512 = None
        mul_633 = torch.ops.aten.mul.Tensor(sum_73, 0.0006377551020408163)
        squeeze_55 = torch.ops.aten.squeeze.dims(rsqrt_18, [0, 2, 3]);  rsqrt_18 = None
        mul_634 = torch.ops.aten.mul.Tensor(squeeze_55, squeeze_55)
        mul_635 = torch.ops.aten.mul.Tensor(mul_633, mul_634);  mul_633 = mul_634 = None
        unsqueeze_514 = torch.ops.aten.unsqueeze.default(mul_635, 0);  mul_635 = None
        unsqueeze_515 = torch.ops.aten.unsqueeze.default(unsqueeze_514, 2);  unsqueeze_514 = None
        unsqueeze_516 = torch.ops.aten.unsqueeze.default(unsqueeze_515, 3);  unsqueeze_515 = None
        mul_636 = torch.ops.aten.mul.Tensor(squeeze_55, primals_126);  primals_126 = None
        unsqueeze_517 = torch.ops.aten.unsqueeze.default(mul_636, 0);  mul_636 = None
        unsqueeze_518 = torch.ops.aten.unsqueeze.default(unsqueeze_517, 2);  unsqueeze_517 = None
        unsqueeze_519 = torch.ops.aten.unsqueeze.default(unsqueeze_518, 3);  unsqueeze_518 = None
        mul_637 = torch.ops.aten.mul.Tensor(sub_154, unsqueeze_516);  sub_154 = unsqueeze_516 = None
        sub_156 = torch.ops.aten.sub.Tensor(where_49, mul_637);  where_49 = mul_637 = None
        sub_157 = torch.ops.aten.sub.Tensor(sub_156, unsqueeze_513);  sub_156 = unsqueeze_513 = None
        mul_638 = torch.ops.aten.mul.Tensor(sub_157, unsqueeze_519);  sub_157 = unsqueeze_519 = None
        mul_639 = torch.ops.aten.mul.Tensor(sum_73, squeeze_55);  sum_73 = squeeze_55 = None
        convolution_backward_37 = torch.ops.aten.convolution_backward.default(mul_638, add_97, primals_122, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_638 = add_97 = primals_122 = None
        getitem_203 = convolution_backward_37[0]
        getitem_204 = convolution_backward_37[1];  convolution_backward_37 = None
        sum_74 = torch.ops.aten.sum.dim_IntList(getitem_203, [0, 2, 3])
        sub_158 = torch.ops.aten.sub.Tensor(convolution_23, unsqueeze_522);  convolution_23 = unsqueeze_522 = None
        mul_640 = torch.ops.aten.mul.Tensor(getitem_203, sub_158)
        sum_75 = torch.ops.aten.sum.dim_IntList(mul_640, [0, 2, 3]);  mul_640 = None
        mul_641 = torch.ops.aten.mul.Tensor(sum_74, 0.0006377551020408163)
        unsqueeze_523 = torch.ops.aten.unsqueeze.default(mul_641, 0);  mul_641 = None
        unsqueeze_524 = torch.ops.aten.unsqueeze.default(unsqueeze_523, 2);  unsqueeze_523 = None
        unsqueeze_525 = torch.ops.aten.unsqueeze.default(unsqueeze_524, 3);  unsqueeze_524 = None
        mul_642 = torch.ops.aten.mul.Tensor(sum_75, 0.0006377551020408163)
        mul_643 = torch.ops.aten.mul.Tensor(squeeze_52, squeeze_52)
        mul_644 = torch.ops.aten.mul.Tensor(mul_642, mul_643);  mul_642 = mul_643 = None
        unsqueeze_526 = torch.ops.aten.unsqueeze.default(mul_644, 0);  mul_644 = None
        unsqueeze_527 = torch.ops.aten.unsqueeze.default(unsqueeze_526, 2);  unsqueeze_526 = None
        unsqueeze_528 = torch.ops.aten.unsqueeze.default(unsqueeze_527, 3);  unsqueeze_527 = None
        mul_645 = torch.ops.aten.mul.Tensor(squeeze_52, primals_120);  primals_120 = None
        unsqueeze_529 = torch.ops.aten.unsqueeze.default(mul_645, 0);  mul_645 = None
        unsqueeze_530 = torch.ops.aten.unsqueeze.default(unsqueeze_529, 2);  unsqueeze_529 = None
        unsqueeze_531 = torch.ops.aten.unsqueeze.default(unsqueeze_530, 3);  unsqueeze_530 = None
        mul_646 = torch.ops.aten.mul.Tensor(sub_158, unsqueeze_528);  sub_158 = unsqueeze_528 = None
        sub_160 = torch.ops.aten.sub.Tensor(getitem_203, mul_646);  mul_646 = None
        sub_161 = torch.ops.aten.sub.Tensor(sub_160, unsqueeze_525);  sub_160 = unsqueeze_525 = None
        mul_647 = torch.ops.aten.mul.Tensor(sub_161, unsqueeze_531);  sub_161 = unsqueeze_531 = None
        mul_648 = torch.ops.aten.mul.Tensor(sum_75, squeeze_52);  sum_75 = squeeze_52 = None
        convolution_backward_38 = torch.ops.aten.convolution_backward.default(mul_647, mul_122, primals_116, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_647 = mul_122 = primals_116 = None
        getitem_206 = convolution_backward_38[0]
        getitem_207 = convolution_backward_38[1];  convolution_backward_38 = None
        add_91 = torch.ops.aten.add.Tensor(convolution_22, 3)
        clamp_min_3 = torch.ops.aten.clamp_min.default(add_91, 0);  add_91 = None
        clamp_max_3 = torch.ops.aten.clamp_max.default(clamp_min_3, 6);  clamp_min_3 = None
        div_3 = torch.ops.aten.div.Tensor(clamp_max_3, 6);  clamp_max_3 = None
        mul_649 = torch.ops.aten.mul.Tensor(getitem_206, div_3);  div_3 = None
        sub_16 = torch.ops.aten.sub.Tensor(convolution_20, getitem_33)
        mul_115 = torch.ops.aten.mul.Tensor(sub_16, rsqrt_16);  sub_16 = None
        unsqueeze_64 = torch.ops.aten.unsqueeze.default(primals_110, -1)
        unsqueeze_65 = torch.ops.aten.unsqueeze.default(unsqueeze_64, -1);  unsqueeze_64 = None
        mul_121 = torch.ops.aten.mul.Tensor(mul_115, unsqueeze_65);  mul_115 = unsqueeze_65 = None
        unsqueeze_66 = torch.ops.aten.unsqueeze.default(primals_111, -1);  primals_111 = None
        unsqueeze_67 = torch.ops.aten.unsqueeze.default(unsqueeze_66, -1);  unsqueeze_66 = None
        add_90 = torch.ops.aten.add.Tensor(mul_121, unsqueeze_67);  mul_121 = unsqueeze_67 = None
        relu_12 = torch.ops.aten.relu.default(add_90);  add_90 = None
        mul_650 = torch.ops.aten.mul.Tensor(getitem_206, relu_12);  getitem_206 = None
        sum_76 = torch.ops.aten.sum.dim_IntList(mul_650, [2, 3], True);  mul_650 = None
        gt_5 = torch.ops.aten.gt.Scalar(convolution_22, -3.0)
        lt_26 = torch.ops.aten.lt.Scalar(convolution_22, 3.0);  convolution_22 = None
        bitwise_and_5 = torch.ops.aten.bitwise_and.Tensor(gt_5, lt_26);  gt_5 = lt_26 = None
        mul_651 = torch.ops.aten.mul.Tensor(sum_76, 0.16666666666666666);  sum_76 = None
        where_50 = torch.ops.aten.where.self(bitwise_and_5, mul_651, full_default);  bitwise_and_5 = mul_651 = None
        sum_77 = torch.ops.aten.sum.dim_IntList(where_50, [0, 2, 3])
        convolution_backward_39 = torch.ops.aten.convolution_backward.default(where_50, relu_13, primals_114, [120], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  where_50 = primals_114 = None
        getitem_209 = convolution_backward_39[0]
        getitem_210 = convolution_backward_39[1];  convolution_backward_39 = None
        le_25 = torch.ops.aten.le.Scalar(relu_13, 0);  relu_13 = None
        where_51 = torch.ops.aten.where.self(le_25, full_default, getitem_209);  le_25 = getitem_209 = None
        sum_78 = torch.ops.aten.sum.dim_IntList(where_51, [0, 2, 3])
        convolution_backward_40 = torch.ops.aten.convolution_backward.default(where_51, mean_2, primals_112, [32], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  where_51 = mean_2 = primals_112 = None
        getitem_212 = convolution_backward_40[0]
        getitem_213 = convolution_backward_40[1];  convolution_backward_40 = None
        expand_6 = torch.ops.aten.expand.default(getitem_212, [2, 120, 28, 28]);  getitem_212 = None
        div_56 = torch.ops.aten.div.Scalar(expand_6, 784);  expand_6 = None
        add_300 = torch.ops.aten.add.Tensor(mul_649, div_56);  mul_649 = div_56 = None
        le_26 = torch.ops.aten.le.Scalar(relu_12, 0);  relu_12 = None
        where_52 = torch.ops.aten.where.self(le_26, full_default, add_300);  le_26 = add_300 = None
        squeeze_48 = torch.ops.aten.squeeze.dims(getitem_33, [0, 2, 3]);  getitem_33 = None
        unsqueeze_532 = torch.ops.aten.unsqueeze.default(squeeze_48, 0);  squeeze_48 = None
        unsqueeze_533 = torch.ops.aten.unsqueeze.default(unsqueeze_532, 2);  unsqueeze_532 = None
        unsqueeze_534 = torch.ops.aten.unsqueeze.default(unsqueeze_533, 3);  unsqueeze_533 = None
        sum_79 = torch.ops.aten.sum.dim_IntList(where_52, [0, 2, 3])
        sub_162 = torch.ops.aten.sub.Tensor(convolution_20, unsqueeze_534);  convolution_20 = unsqueeze_534 = None
        mul_652 = torch.ops.aten.mul.Tensor(where_52, sub_162)
        sum_80 = torch.ops.aten.sum.dim_IntList(mul_652, [0, 2, 3]);  mul_652 = None
        mul_653 = torch.ops.aten.mul.Tensor(sum_79, 0.0006377551020408163)
        unsqueeze_535 = torch.ops.aten.unsqueeze.default(mul_653, 0);  mul_653 = None
        unsqueeze_536 = torch.ops.aten.unsqueeze.default(unsqueeze_535, 2);  unsqueeze_535 = None
        unsqueeze_537 = torch.ops.aten.unsqueeze.default(unsqueeze_536, 3);  unsqueeze_536 = None
        mul_654 = torch.ops.aten.mul.Tensor(sum_80, 0.0006377551020408163)
        squeeze_49 = torch.ops.aten.squeeze.dims(rsqrt_16, [0, 2, 3]);  rsqrt_16 = None
        mul_655 = torch.ops.aten.mul.Tensor(squeeze_49, squeeze_49)
        mul_656 = torch.ops.aten.mul.Tensor(mul_654, mul_655);  mul_654 = mul_655 = None
        unsqueeze_538 = torch.ops.aten.unsqueeze.default(mul_656, 0);  mul_656 = None
        unsqueeze_539 = torch.ops.aten.unsqueeze.default(unsqueeze_538, 2);  unsqueeze_538 = None
        unsqueeze_540 = torch.ops.aten.unsqueeze.default(unsqueeze_539, 3);  unsqueeze_539 = None
        mul_657 = torch.ops.aten.mul.Tensor(squeeze_49, primals_110);  primals_110 = None
        unsqueeze_541 = torch.ops.aten.unsqueeze.default(mul_657, 0);  mul_657 = None
        unsqueeze_542 = torch.ops.aten.unsqueeze.default(unsqueeze_541, 2);  unsqueeze_541 = None
        unsqueeze_543 = torch.ops.aten.unsqueeze.default(unsqueeze_542, 3);  unsqueeze_542 = None
        mul_658 = torch.ops.aten.mul.Tensor(sub_162, unsqueeze_540);  sub_162 = unsqueeze_540 = None
        sub_164 = torch.ops.aten.sub.Tensor(where_52, mul_658);  where_52 = mul_658 = None
        sub_165 = torch.ops.aten.sub.Tensor(sub_164, unsqueeze_537);  sub_164 = unsqueeze_537 = None
        mul_659 = torch.ops.aten.mul.Tensor(sub_165, unsqueeze_543);  sub_165 = unsqueeze_543 = None
        mul_660 = torch.ops.aten.mul.Tensor(sum_80, squeeze_49);  sum_80 = squeeze_49 = None
        convolution_backward_41 = torch.ops.aten.convolution_backward.default(mul_659, relu_11, primals_106, [0], [1, 1], [2, 2], [1, 1], False, [0, 0], 120, [True, True, False]);  mul_659 = primals_106 = None
        getitem_215 = convolution_backward_41[0]
        getitem_216 = convolution_backward_41[1];  convolution_backward_41 = None
        le_27 = torch.ops.aten.le.Scalar(relu_11, 0);  relu_11 = None
        where_53 = torch.ops.aten.where.self(le_27, full_default, getitem_215);  le_27 = getitem_215 = None
        sum_81 = torch.ops.aten.sum.dim_IntList(where_53, [0, 2, 3])
        sub_166 = torch.ops.aten.sub.Tensor(convolution_19, unsqueeze_546);  convolution_19 = unsqueeze_546 = None
        mul_661 = torch.ops.aten.mul.Tensor(where_53, sub_166)
        sum_82 = torch.ops.aten.sum.dim_IntList(mul_661, [0, 2, 3]);  mul_661 = None
        mul_662 = torch.ops.aten.mul.Tensor(sum_81, 0.0006377551020408163)
        unsqueeze_547 = torch.ops.aten.unsqueeze.default(mul_662, 0);  mul_662 = None
        unsqueeze_548 = torch.ops.aten.unsqueeze.default(unsqueeze_547, 2);  unsqueeze_547 = None
        unsqueeze_549 = torch.ops.aten.unsqueeze.default(unsqueeze_548, 3);  unsqueeze_548 = None
        mul_663 = torch.ops.aten.mul.Tensor(sum_82, 0.0006377551020408163)
        mul_664 = torch.ops.aten.mul.Tensor(squeeze_46, squeeze_46)
        mul_665 = torch.ops.aten.mul.Tensor(mul_663, mul_664);  mul_663 = mul_664 = None
        unsqueeze_550 = torch.ops.aten.unsqueeze.default(mul_665, 0);  mul_665 = None
        unsqueeze_551 = torch.ops.aten.unsqueeze.default(unsqueeze_550, 2);  unsqueeze_550 = None
        unsqueeze_552 = torch.ops.aten.unsqueeze.default(unsqueeze_551, 3);  unsqueeze_551 = None
        mul_666 = torch.ops.aten.mul.Tensor(squeeze_46, primals_104);  primals_104 = None
        unsqueeze_553 = torch.ops.aten.unsqueeze.default(mul_666, 0);  mul_666 = None
        unsqueeze_554 = torch.ops.aten.unsqueeze.default(unsqueeze_553, 2);  unsqueeze_553 = None
        unsqueeze_555 = torch.ops.aten.unsqueeze.default(unsqueeze_554, 3);  unsqueeze_554 = None
        mul_667 = torch.ops.aten.mul.Tensor(sub_166, unsqueeze_552);  sub_166 = unsqueeze_552 = None
        sub_168 = torch.ops.aten.sub.Tensor(where_53, mul_667);  where_53 = mul_667 = None
        sub_169 = torch.ops.aten.sub.Tensor(sub_168, unsqueeze_549);  sub_168 = unsqueeze_549 = None
        mul_668 = torch.ops.aten.mul.Tensor(sub_169, unsqueeze_555);  sub_169 = unsqueeze_555 = None
        mul_669 = torch.ops.aten.mul.Tensor(sum_82, squeeze_46);  sum_82 = squeeze_46 = None
        convolution_backward_42 = torch.ops.aten.convolution_backward.default(mul_668, add_80, primals_100, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_668 = add_80 = primals_100 = None
        getitem_218 = convolution_backward_42[0]
        getitem_219 = convolution_backward_42[1];  convolution_backward_42 = None
        add_301 = torch.ops.aten.add.Tensor(getitem_203, getitem_218);  getitem_203 = getitem_218 = None
        sum_83 = torch.ops.aten.sum.dim_IntList(add_301, [0, 2, 3])
        sub_170 = torch.ops.aten.sub.Tensor(convolution_18, unsqueeze_558);  convolution_18 = unsqueeze_558 = None
        mul_670 = torch.ops.aten.mul.Tensor(add_301, sub_170)
        sum_84 = torch.ops.aten.sum.dim_IntList(mul_670, [0, 2, 3]);  mul_670 = None
        mul_671 = torch.ops.aten.mul.Tensor(sum_83, 0.0006377551020408163)
        unsqueeze_559 = torch.ops.aten.unsqueeze.default(mul_671, 0);  mul_671 = None
        unsqueeze_560 = torch.ops.aten.unsqueeze.default(unsqueeze_559, 2);  unsqueeze_559 = None
        unsqueeze_561 = torch.ops.aten.unsqueeze.default(unsqueeze_560, 3);  unsqueeze_560 = None
        mul_672 = torch.ops.aten.mul.Tensor(sum_84, 0.0006377551020408163)
        mul_673 = torch.ops.aten.mul.Tensor(squeeze_43, squeeze_43)
        mul_674 = torch.ops.aten.mul.Tensor(mul_672, mul_673);  mul_672 = mul_673 = None
        unsqueeze_562 = torch.ops.aten.unsqueeze.default(mul_674, 0);  mul_674 = None
        unsqueeze_563 = torch.ops.aten.unsqueeze.default(unsqueeze_562, 2);  unsqueeze_562 = None
        unsqueeze_564 = torch.ops.aten.unsqueeze.default(unsqueeze_563, 3);  unsqueeze_563 = None
        mul_675 = torch.ops.aten.mul.Tensor(squeeze_43, primals_98);  primals_98 = None
        unsqueeze_565 = torch.ops.aten.unsqueeze.default(mul_675, 0);  mul_675 = None
        unsqueeze_566 = torch.ops.aten.unsqueeze.default(unsqueeze_565, 2);  unsqueeze_565 = None
        unsqueeze_567 = torch.ops.aten.unsqueeze.default(unsqueeze_566, 3);  unsqueeze_566 = None
        mul_676 = torch.ops.aten.mul.Tensor(sub_170, unsqueeze_564);  sub_170 = unsqueeze_564 = None
        sub_172 = torch.ops.aten.sub.Tensor(add_301, mul_676);  mul_676 = None
        sub_173 = torch.ops.aten.sub.Tensor(sub_172, unsqueeze_561);  sub_172 = unsqueeze_561 = None
        mul_677 = torch.ops.aten.mul.Tensor(sub_173, unsqueeze_567);  sub_173 = unsqueeze_567 = None
        mul_678 = torch.ops.aten.mul.Tensor(sum_84, squeeze_43);  sum_84 = squeeze_43 = None
        convolution_backward_43 = torch.ops.aten.convolution_backward.default(mul_677, mul_100, primals_94, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_677 = mul_100 = primals_94 = None
        getitem_221 = convolution_backward_43[0]
        getitem_222 = convolution_backward_43[1];  convolution_backward_43 = None
        add_74 = torch.ops.aten.add.Tensor(convolution_17, 3)
        clamp_min_2 = torch.ops.aten.clamp_min.default(add_74, 0);  add_74 = None
        clamp_max_2 = torch.ops.aten.clamp_max.default(clamp_min_2, 6);  clamp_min_2 = None
        div_2 = torch.ops.aten.div.Tensor(clamp_max_2, 6);  clamp_max_2 = None
        mul_679 = torch.ops.aten.mul.Tensor(getitem_221, div_2);  div_2 = None
        sub_13 = torch.ops.aten.sub.Tensor(convolution_15, getitem_27)
        mul_93 = torch.ops.aten.mul.Tensor(sub_13, rsqrt_13);  sub_13 = None
        unsqueeze_52 = torch.ops.aten.unsqueeze.default(primals_88, -1)
        unsqueeze_53 = torch.ops.aten.unsqueeze.default(unsqueeze_52, -1);  unsqueeze_52 = None
        mul_99 = torch.ops.aten.mul.Tensor(mul_93, unsqueeze_53);  mul_93 = unsqueeze_53 = None
        unsqueeze_54 = torch.ops.aten.unsqueeze.default(primals_89, -1);  primals_89 = None
        unsqueeze_55 = torch.ops.aten.unsqueeze.default(unsqueeze_54, -1);  unsqueeze_54 = None
        add_73 = torch.ops.aten.add.Tensor(mul_99, unsqueeze_55);  mul_99 = unsqueeze_55 = None
        relu_9 = torch.ops.aten.relu.default(add_73);  add_73 = None
        mul_680 = torch.ops.aten.mul.Tensor(getitem_221, relu_9);  getitem_221 = None
        sum_85 = torch.ops.aten.sum.dim_IntList(mul_680, [2, 3], True);  mul_680 = None
        gt_6 = torch.ops.aten.gt.Scalar(convolution_17, -3.0)
        lt_27 = torch.ops.aten.lt.Scalar(convolution_17, 3.0);  convolution_17 = None
        bitwise_and_6 = torch.ops.aten.bitwise_and.Tensor(gt_6, lt_27);  gt_6 = lt_27 = None
        mul_681 = torch.ops.aten.mul.Tensor(sum_85, 0.16666666666666666);  sum_85 = None
        where_54 = torch.ops.aten.where.self(bitwise_and_6, mul_681, full_default);  bitwise_and_6 = mul_681 = None
        sum_86 = torch.ops.aten.sum.dim_IntList(where_54, [0, 2, 3])
        convolution_backward_44 = torch.ops.aten.convolution_backward.default(where_54, relu_10, primals_92, [120], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  where_54 = primals_92 = None
        getitem_224 = convolution_backward_44[0]
        getitem_225 = convolution_backward_44[1];  convolution_backward_44 = None
        le_28 = torch.ops.aten.le.Scalar(relu_10, 0);  relu_10 = None
        where_55 = torch.ops.aten.where.self(le_28, full_default, getitem_224);  le_28 = getitem_224 = None
        sum_87 = torch.ops.aten.sum.dim_IntList(where_55, [0, 2, 3])
        convolution_backward_45 = torch.ops.aten.convolution_backward.default(where_55, mean_1, primals_90, [32], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  where_55 = mean_1 = primals_90 = None
        getitem_227 = convolution_backward_45[0]
        getitem_228 = convolution_backward_45[1];  convolution_backward_45 = None
        expand_7 = torch.ops.aten.expand.default(getitem_227, [2, 120, 28, 28]);  getitem_227 = None
        div_57 = torch.ops.aten.div.Scalar(expand_7, 784);  expand_7 = None
        add_302 = torch.ops.aten.add.Tensor(mul_679, div_57);  mul_679 = div_57 = None
        le_29 = torch.ops.aten.le.Scalar(relu_9, 0);  relu_9 = None
        where_56 = torch.ops.aten.where.self(le_29, full_default, add_302);  le_29 = add_302 = None
        squeeze_39 = torch.ops.aten.squeeze.dims(getitem_27, [0, 2, 3]);  getitem_27 = None
        unsqueeze_568 = torch.ops.aten.unsqueeze.default(squeeze_39, 0);  squeeze_39 = None
        unsqueeze_569 = torch.ops.aten.unsqueeze.default(unsqueeze_568, 2);  unsqueeze_568 = None
        unsqueeze_570 = torch.ops.aten.unsqueeze.default(unsqueeze_569, 3);  unsqueeze_569 = None
        sum_88 = torch.ops.aten.sum.dim_IntList(where_56, [0, 2, 3])
        sub_174 = torch.ops.aten.sub.Tensor(convolution_15, unsqueeze_570);  convolution_15 = unsqueeze_570 = None
        mul_682 = torch.ops.aten.mul.Tensor(where_56, sub_174)
        sum_89 = torch.ops.aten.sum.dim_IntList(mul_682, [0, 2, 3]);  mul_682 = None
        mul_683 = torch.ops.aten.mul.Tensor(sum_88, 0.0006377551020408163)
        unsqueeze_571 = torch.ops.aten.unsqueeze.default(mul_683, 0);  mul_683 = None
        unsqueeze_572 = torch.ops.aten.unsqueeze.default(unsqueeze_571, 2);  unsqueeze_571 = None
        unsqueeze_573 = torch.ops.aten.unsqueeze.default(unsqueeze_572, 3);  unsqueeze_572 = None
        mul_684 = torch.ops.aten.mul.Tensor(sum_89, 0.0006377551020408163)
        squeeze_40 = torch.ops.aten.squeeze.dims(rsqrt_13, [0, 2, 3]);  rsqrt_13 = None
        mul_685 = torch.ops.aten.mul.Tensor(squeeze_40, squeeze_40)
        mul_686 = torch.ops.aten.mul.Tensor(mul_684, mul_685);  mul_684 = mul_685 = None
        unsqueeze_574 = torch.ops.aten.unsqueeze.default(mul_686, 0);  mul_686 = None
        unsqueeze_575 = torch.ops.aten.unsqueeze.default(unsqueeze_574, 2);  unsqueeze_574 = None
        unsqueeze_576 = torch.ops.aten.unsqueeze.default(unsqueeze_575, 3);  unsqueeze_575 = None
        mul_687 = torch.ops.aten.mul.Tensor(squeeze_40, primals_88);  primals_88 = None
        unsqueeze_577 = torch.ops.aten.unsqueeze.default(mul_687, 0);  mul_687 = None
        unsqueeze_578 = torch.ops.aten.unsqueeze.default(unsqueeze_577, 2);  unsqueeze_577 = None
        unsqueeze_579 = torch.ops.aten.unsqueeze.default(unsqueeze_578, 3);  unsqueeze_578 = None
        mul_688 = torch.ops.aten.mul.Tensor(sub_174, unsqueeze_576);  sub_174 = unsqueeze_576 = None
        sub_176 = torch.ops.aten.sub.Tensor(where_56, mul_688);  where_56 = mul_688 = None
        sub_177 = torch.ops.aten.sub.Tensor(sub_176, unsqueeze_573);  sub_176 = unsqueeze_573 = None
        mul_689 = torch.ops.aten.mul.Tensor(sub_177, unsqueeze_579);  sub_177 = unsqueeze_579 = None
        mul_690 = torch.ops.aten.mul.Tensor(sum_89, squeeze_40);  sum_89 = squeeze_40 = None
        convolution_backward_46 = torch.ops.aten.convolution_backward.default(mul_689, relu_8, primals_84, [0], [1, 1], [2, 2], [1, 1], False, [0, 0], 120, [True, True, False]);  mul_689 = primals_84 = None
        getitem_230 = convolution_backward_46[0]
        getitem_231 = convolution_backward_46[1];  convolution_backward_46 = None
        le_30 = torch.ops.aten.le.Scalar(relu_8, 0);  relu_8 = None
        where_57 = torch.ops.aten.where.self(le_30, full_default, getitem_230);  le_30 = getitem_230 = None
        sum_90 = torch.ops.aten.sum.dim_IntList(where_57, [0, 2, 3])
        sub_178 = torch.ops.aten.sub.Tensor(convolution_14, unsqueeze_582);  convolution_14 = unsqueeze_582 = None
        mul_691 = torch.ops.aten.mul.Tensor(where_57, sub_178)
        sum_91 = torch.ops.aten.sum.dim_IntList(mul_691, [0, 2, 3]);  mul_691 = None
        mul_692 = torch.ops.aten.mul.Tensor(sum_90, 0.0006377551020408163)
        unsqueeze_583 = torch.ops.aten.unsqueeze.default(mul_692, 0);  mul_692 = None
        unsqueeze_584 = torch.ops.aten.unsqueeze.default(unsqueeze_583, 2);  unsqueeze_583 = None
        unsqueeze_585 = torch.ops.aten.unsqueeze.default(unsqueeze_584, 3);  unsqueeze_584 = None
        mul_693 = torch.ops.aten.mul.Tensor(sum_91, 0.0006377551020408163)
        mul_694 = torch.ops.aten.mul.Tensor(squeeze_37, squeeze_37)
        mul_695 = torch.ops.aten.mul.Tensor(mul_693, mul_694);  mul_693 = mul_694 = None
        unsqueeze_586 = torch.ops.aten.unsqueeze.default(mul_695, 0);  mul_695 = None
        unsqueeze_587 = torch.ops.aten.unsqueeze.default(unsqueeze_586, 2);  unsqueeze_586 = None
        unsqueeze_588 = torch.ops.aten.unsqueeze.default(unsqueeze_587, 3);  unsqueeze_587 = None
        mul_696 = torch.ops.aten.mul.Tensor(squeeze_37, primals_82);  primals_82 = None
        unsqueeze_589 = torch.ops.aten.unsqueeze.default(mul_696, 0);  mul_696 = None
        unsqueeze_590 = torch.ops.aten.unsqueeze.default(unsqueeze_589, 2);  unsqueeze_589 = None
        unsqueeze_591 = torch.ops.aten.unsqueeze.default(unsqueeze_590, 3);  unsqueeze_590 = None
        mul_697 = torch.ops.aten.mul.Tensor(sub_178, unsqueeze_588);  sub_178 = unsqueeze_588 = None
        sub_180 = torch.ops.aten.sub.Tensor(where_57, mul_697);  where_57 = mul_697 = None
        sub_181 = torch.ops.aten.sub.Tensor(sub_180, unsqueeze_585);  sub_180 = unsqueeze_585 = None
        mul_698 = torch.ops.aten.mul.Tensor(sub_181, unsqueeze_591);  sub_181 = unsqueeze_591 = None
        mul_699 = torch.ops.aten.mul.Tensor(sum_91, squeeze_37);  sum_91 = squeeze_37 = None
        convolution_backward_47 = torch.ops.aten.convolution_backward.default(mul_698, add_63, primals_78, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_698 = add_63 = primals_78 = None
        getitem_233 = convolution_backward_47[0]
        getitem_234 = convolution_backward_47[1];  convolution_backward_47 = None
        add_303 = torch.ops.aten.add.Tensor(add_301, getitem_233);  add_301 = getitem_233 = None
        sum_92 = torch.ops.aten.sum.dim_IntList(add_303, [0, 2, 3])
        sub_182 = torch.ops.aten.sub.Tensor(convolution_13, unsqueeze_594);  convolution_13 = unsqueeze_594 = None
        mul_700 = torch.ops.aten.mul.Tensor(add_303, sub_182)
        sum_93 = torch.ops.aten.sum.dim_IntList(mul_700, [0, 2, 3]);  mul_700 = None
        mul_701 = torch.ops.aten.mul.Tensor(sum_92, 0.0006377551020408163)
        unsqueeze_595 = torch.ops.aten.unsqueeze.default(mul_701, 0);  mul_701 = None
        unsqueeze_596 = torch.ops.aten.unsqueeze.default(unsqueeze_595, 2);  unsqueeze_595 = None
        unsqueeze_597 = torch.ops.aten.unsqueeze.default(unsqueeze_596, 3);  unsqueeze_596 = None
        mul_702 = torch.ops.aten.mul.Tensor(sum_93, 0.0006377551020408163)
        mul_703 = torch.ops.aten.mul.Tensor(squeeze_34, squeeze_34)
        mul_704 = torch.ops.aten.mul.Tensor(mul_702, mul_703);  mul_702 = mul_703 = None
        unsqueeze_598 = torch.ops.aten.unsqueeze.default(mul_704, 0);  mul_704 = None
        unsqueeze_599 = torch.ops.aten.unsqueeze.default(unsqueeze_598, 2);  unsqueeze_598 = None
        unsqueeze_600 = torch.ops.aten.unsqueeze.default(unsqueeze_599, 3);  unsqueeze_599 = None
        mul_705 = torch.ops.aten.mul.Tensor(squeeze_34, primals_76);  primals_76 = None
        unsqueeze_601 = torch.ops.aten.unsqueeze.default(mul_705, 0);  mul_705 = None
        unsqueeze_602 = torch.ops.aten.unsqueeze.default(unsqueeze_601, 2);  unsqueeze_601 = None
        unsqueeze_603 = torch.ops.aten.unsqueeze.default(unsqueeze_602, 3);  unsqueeze_602 = None
        mul_706 = torch.ops.aten.mul.Tensor(sub_182, unsqueeze_600);  sub_182 = unsqueeze_600 = None
        sub_184 = torch.ops.aten.sub.Tensor(add_303, mul_706);  add_303 = mul_706 = None
        sub_185 = torch.ops.aten.sub.Tensor(sub_184, unsqueeze_597);  sub_184 = unsqueeze_597 = None
        mul_707 = torch.ops.aten.mul.Tensor(sub_185, unsqueeze_603);  sub_185 = unsqueeze_603 = None
        mul_708 = torch.ops.aten.mul.Tensor(sum_93, squeeze_34);  sum_93 = squeeze_34 = None
        convolution_backward_48 = torch.ops.aten.convolution_backward.default(mul_707, mul_78, primals_72, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_707 = mul_78 = primals_72 = None
        getitem_236 = convolution_backward_48[0]
        getitem_237 = convolution_backward_48[1];  convolution_backward_48 = None
        add_58 = torch.ops.aten.add.Tensor(convolution_12, 3)
        clamp_min_1 = torch.ops.aten.clamp_min.default(add_58, 0);  add_58 = None
        clamp_max_1 = torch.ops.aten.clamp_max.default(clamp_min_1, 6);  clamp_min_1 = None
        div_1 = torch.ops.aten.div.Tensor(clamp_max_1, 6);  clamp_max_1 = None
        mul_709 = torch.ops.aten.mul.Tensor(getitem_236, div_1);  div_1 = None
        sub_10 = torch.ops.aten.sub.Tensor(convolution_10, getitem_21)
        mul_71 = torch.ops.aten.mul.Tensor(sub_10, rsqrt_10);  sub_10 = None
        unsqueeze_40 = torch.ops.aten.unsqueeze.default(primals_66, -1)
        unsqueeze_41 = torch.ops.aten.unsqueeze.default(unsqueeze_40, -1);  unsqueeze_40 = None
        mul_77 = torch.ops.aten.mul.Tensor(mul_71, unsqueeze_41);  mul_71 = unsqueeze_41 = None
        unsqueeze_42 = torch.ops.aten.unsqueeze.default(primals_67, -1);  primals_67 = None
        unsqueeze_43 = torch.ops.aten.unsqueeze.default(unsqueeze_42, -1);  unsqueeze_42 = None
        add_57 = torch.ops.aten.add.Tensor(mul_77, unsqueeze_43);  mul_77 = unsqueeze_43 = None
        relu_6 = torch.ops.aten.relu.default(add_57);  add_57 = None
        mul_710 = torch.ops.aten.mul.Tensor(getitem_236, relu_6);  getitem_236 = None
        sum_94 = torch.ops.aten.sum.dim_IntList(mul_710, [2, 3], True);  mul_710 = None
        gt_7 = torch.ops.aten.gt.Scalar(convolution_12, -3.0)
        lt_28 = torch.ops.aten.lt.Scalar(convolution_12, 3.0);  convolution_12 = None
        bitwise_and_7 = torch.ops.aten.bitwise_and.Tensor(gt_7, lt_28);  gt_7 = lt_28 = None
        mul_711 = torch.ops.aten.mul.Tensor(sum_94, 0.16666666666666666);  sum_94 = None
        where_58 = torch.ops.aten.where.self(bitwise_and_7, mul_711, full_default);  bitwise_and_7 = mul_711 = None
        sum_95 = torch.ops.aten.sum.dim_IntList(where_58, [0, 2, 3])
        convolution_backward_49 = torch.ops.aten.convolution_backward.default(where_58, relu_7, primals_70, [72], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  where_58 = primals_70 = None
        getitem_239 = convolution_backward_49[0]
        getitem_240 = convolution_backward_49[1];  convolution_backward_49 = None
        le_31 = torch.ops.aten.le.Scalar(relu_7, 0);  relu_7 = None
        where_59 = torch.ops.aten.where.self(le_31, full_default, getitem_239);  le_31 = getitem_239 = None
        sum_96 = torch.ops.aten.sum.dim_IntList(where_59, [0, 2, 3])
        convolution_backward_50 = torch.ops.aten.convolution_backward.default(where_59, mean, primals_68, [24], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  where_59 = mean = primals_68 = None
        getitem_242 = convolution_backward_50[0]
        getitem_243 = convolution_backward_50[1];  convolution_backward_50 = None
        expand_8 = torch.ops.aten.expand.default(getitem_242, [2, 72, 28, 28]);  getitem_242 = None
        div_58 = torch.ops.aten.div.Scalar(expand_8, 784);  expand_8 = None
        add_304 = torch.ops.aten.add.Tensor(mul_709, div_58);  mul_709 = div_58 = None
        le_32 = torch.ops.aten.le.Scalar(relu_6, 0);  relu_6 = None
        where_60 = torch.ops.aten.where.self(le_32, full_default, add_304);  le_32 = add_304 = None
        squeeze_30 = torch.ops.aten.squeeze.dims(getitem_21, [0, 2, 3]);  getitem_21 = None
        unsqueeze_604 = torch.ops.aten.unsqueeze.default(squeeze_30, 0);  squeeze_30 = None
        unsqueeze_605 = torch.ops.aten.unsqueeze.default(unsqueeze_604, 2);  unsqueeze_604 = None
        unsqueeze_606 = torch.ops.aten.unsqueeze.default(unsqueeze_605, 3);  unsqueeze_605 = None
        sum_97 = torch.ops.aten.sum.dim_IntList(where_60, [0, 2, 3])
        sub_186 = torch.ops.aten.sub.Tensor(convolution_10, unsqueeze_606);  convolution_10 = unsqueeze_606 = None
        mul_712 = torch.ops.aten.mul.Tensor(where_60, sub_186)
        sum_98 = torch.ops.aten.sum.dim_IntList(mul_712, [0, 2, 3]);  mul_712 = None
        mul_713 = torch.ops.aten.mul.Tensor(sum_97, 0.0006377551020408163)
        unsqueeze_607 = torch.ops.aten.unsqueeze.default(mul_713, 0);  mul_713 = None
        unsqueeze_608 = torch.ops.aten.unsqueeze.default(unsqueeze_607, 2);  unsqueeze_607 = None
        unsqueeze_609 = torch.ops.aten.unsqueeze.default(unsqueeze_608, 3);  unsqueeze_608 = None
        mul_714 = torch.ops.aten.mul.Tensor(sum_98, 0.0006377551020408163)
        squeeze_31 = torch.ops.aten.squeeze.dims(rsqrt_10, [0, 2, 3]);  rsqrt_10 = None
        mul_715 = torch.ops.aten.mul.Tensor(squeeze_31, squeeze_31)
        mul_716 = torch.ops.aten.mul.Tensor(mul_714, mul_715);  mul_714 = mul_715 = None
        unsqueeze_610 = torch.ops.aten.unsqueeze.default(mul_716, 0);  mul_716 = None
        unsqueeze_611 = torch.ops.aten.unsqueeze.default(unsqueeze_610, 2);  unsqueeze_610 = None
        unsqueeze_612 = torch.ops.aten.unsqueeze.default(unsqueeze_611, 3);  unsqueeze_611 = None
        mul_717 = torch.ops.aten.mul.Tensor(squeeze_31, primals_66);  primals_66 = None
        unsqueeze_613 = torch.ops.aten.unsqueeze.default(mul_717, 0);  mul_717 = None
        unsqueeze_614 = torch.ops.aten.unsqueeze.default(unsqueeze_613, 2);  unsqueeze_613 = None
        unsqueeze_615 = torch.ops.aten.unsqueeze.default(unsqueeze_614, 3);  unsqueeze_614 = None
        mul_718 = torch.ops.aten.mul.Tensor(sub_186, unsqueeze_612);  sub_186 = unsqueeze_612 = None
        sub_188 = torch.ops.aten.sub.Tensor(where_60, mul_718);  where_60 = mul_718 = None
        sub_189 = torch.ops.aten.sub.Tensor(sub_188, unsqueeze_609);  sub_188 = unsqueeze_609 = None
        mul_719 = torch.ops.aten.mul.Tensor(sub_189, unsqueeze_615);  sub_189 = unsqueeze_615 = None
        mul_720 = torch.ops.aten.mul.Tensor(sum_98, squeeze_31);  sum_98 = squeeze_31 = None
        convolution_backward_51 = torch.ops.aten.convolution_backward.default(mul_719, relu_5, primals_62, [0], [2, 2], [2, 2], [1, 1], False, [0, 0], 72, [True, True, False]);  mul_719 = primals_62 = None
        getitem_245 = convolution_backward_51[0]
        getitem_246 = convolution_backward_51[1];  convolution_backward_51 = None
        le_33 = torch.ops.aten.le.Scalar(relu_5, 0);  relu_5 = None
        where_61 = torch.ops.aten.where.self(le_33, full_default, getitem_245);  le_33 = getitem_245 = None
        sum_99 = torch.ops.aten.sum.dim_IntList(where_61, [0, 2, 3])
        sub_190 = torch.ops.aten.sub.Tensor(convolution_9, unsqueeze_618);  convolution_9 = unsqueeze_618 = None
        mul_721 = torch.ops.aten.mul.Tensor(where_61, sub_190)
        sum_100 = torch.ops.aten.sum.dim_IntList(mul_721, [0, 2, 3]);  mul_721 = None
        mul_722 = torch.ops.aten.mul.Tensor(sum_99, 0.00015943877551020407)
        unsqueeze_619 = torch.ops.aten.unsqueeze.default(mul_722, 0);  mul_722 = None
        unsqueeze_620 = torch.ops.aten.unsqueeze.default(unsqueeze_619, 2);  unsqueeze_619 = None
        unsqueeze_621 = torch.ops.aten.unsqueeze.default(unsqueeze_620, 3);  unsqueeze_620 = None
        mul_723 = torch.ops.aten.mul.Tensor(sum_100, 0.00015943877551020407)
        mul_724 = torch.ops.aten.mul.Tensor(squeeze_28, squeeze_28)
        mul_725 = torch.ops.aten.mul.Tensor(mul_723, mul_724);  mul_723 = mul_724 = None
        unsqueeze_622 = torch.ops.aten.unsqueeze.default(mul_725, 0);  mul_725 = None
        unsqueeze_623 = torch.ops.aten.unsqueeze.default(unsqueeze_622, 2);  unsqueeze_622 = None
        unsqueeze_624 = torch.ops.aten.unsqueeze.default(unsqueeze_623, 3);  unsqueeze_623 = None
        mul_726 = torch.ops.aten.mul.Tensor(squeeze_28, primals_60);  primals_60 = None
        unsqueeze_625 = torch.ops.aten.unsqueeze.default(mul_726, 0);  mul_726 = None
        unsqueeze_626 = torch.ops.aten.unsqueeze.default(unsqueeze_625, 2);  unsqueeze_625 = None
        unsqueeze_627 = torch.ops.aten.unsqueeze.default(unsqueeze_626, 3);  unsqueeze_626 = None
        mul_727 = torch.ops.aten.mul.Tensor(sub_190, unsqueeze_624);  sub_190 = unsqueeze_624 = None
        sub_192 = torch.ops.aten.sub.Tensor(where_61, mul_727);  where_61 = mul_727 = None
        sub_193 = torch.ops.aten.sub.Tensor(sub_192, unsqueeze_621);  sub_192 = unsqueeze_621 = None
        mul_728 = torch.ops.aten.mul.Tensor(sub_193, unsqueeze_627);  sub_193 = unsqueeze_627 = None
        mul_729 = torch.ops.aten.mul.Tensor(sum_100, squeeze_28);  sum_100 = squeeze_28 = None
        convolution_backward_52 = torch.ops.aten.convolution_backward.default(mul_728, add_47, primals_56, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_728 = add_47 = primals_56 = None
        getitem_248 = convolution_backward_52[0]
        getitem_249 = convolution_backward_52[1];  convolution_backward_52 = None
        sum_101 = torch.ops.aten.sum.dim_IntList(getitem_248, [0, 2, 3])
        sub_194 = torch.ops.aten.sub.Tensor(convolution_8, unsqueeze_630);  convolution_8 = unsqueeze_630 = None
        mul_730 = torch.ops.aten.mul.Tensor(getitem_248, sub_194)
        sum_102 = torch.ops.aten.sum.dim_IntList(mul_730, [0, 2, 3]);  mul_730 = None
        mul_731 = torch.ops.aten.mul.Tensor(sum_101, 0.00015943877551020407)
        unsqueeze_631 = torch.ops.aten.unsqueeze.default(mul_731, 0);  mul_731 = None
        unsqueeze_632 = torch.ops.aten.unsqueeze.default(unsqueeze_631, 2);  unsqueeze_631 = None
        unsqueeze_633 = torch.ops.aten.unsqueeze.default(unsqueeze_632, 3);  unsqueeze_632 = None
        mul_732 = torch.ops.aten.mul.Tensor(sum_102, 0.00015943877551020407)
        mul_733 = torch.ops.aten.mul.Tensor(squeeze_25, squeeze_25)
        mul_734 = torch.ops.aten.mul.Tensor(mul_732, mul_733);  mul_732 = mul_733 = None
        unsqueeze_634 = torch.ops.aten.unsqueeze.default(mul_734, 0);  mul_734 = None
        unsqueeze_635 = torch.ops.aten.unsqueeze.default(unsqueeze_634, 2);  unsqueeze_634 = None
        unsqueeze_636 = torch.ops.aten.unsqueeze.default(unsqueeze_635, 3);  unsqueeze_635 = None
        mul_735 = torch.ops.aten.mul.Tensor(squeeze_25, primals_54);  primals_54 = None
        unsqueeze_637 = torch.ops.aten.unsqueeze.default(mul_735, 0);  mul_735 = None
        unsqueeze_638 = torch.ops.aten.unsqueeze.default(unsqueeze_637, 2);  unsqueeze_637 = None
        unsqueeze_639 = torch.ops.aten.unsqueeze.default(unsqueeze_638, 3);  unsqueeze_638 = None
        mul_736 = torch.ops.aten.mul.Tensor(sub_194, unsqueeze_636);  sub_194 = unsqueeze_636 = None
        sub_196 = torch.ops.aten.sub.Tensor(getitem_248, mul_736);  mul_736 = None
        sub_197 = torch.ops.aten.sub.Tensor(sub_196, unsqueeze_633);  sub_196 = unsqueeze_633 = None
        mul_737 = torch.ops.aten.mul.Tensor(sub_197, unsqueeze_639);  sub_197 = unsqueeze_639 = None
        mul_738 = torch.ops.aten.mul.Tensor(sum_102, squeeze_25);  sum_102 = squeeze_25 = None
        convolution_backward_53 = torch.ops.aten.convolution_backward.default(mul_737, relu_4, primals_50, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_737 = primals_50 = None
        getitem_251 = convolution_backward_53[0]
        getitem_252 = convolution_backward_53[1];  convolution_backward_53 = None
        le_34 = torch.ops.aten.le.Scalar(relu_4, 0);  relu_4 = None
        where_62 = torch.ops.aten.where.self(le_34, full_default, getitem_251);  le_34 = getitem_251 = None
        sum_103 = torch.ops.aten.sum.dim_IntList(where_62, [0, 2, 3])
        sub_198 = torch.ops.aten.sub.Tensor(convolution_7, unsqueeze_642);  convolution_7 = unsqueeze_642 = None
        mul_739 = torch.ops.aten.mul.Tensor(where_62, sub_198)
        sum_104 = torch.ops.aten.sum.dim_IntList(mul_739, [0, 2, 3]);  mul_739 = None
        mul_740 = torch.ops.aten.mul.Tensor(sum_103, 0.00015943877551020407)
        unsqueeze_643 = torch.ops.aten.unsqueeze.default(mul_740, 0);  mul_740 = None
        unsqueeze_644 = torch.ops.aten.unsqueeze.default(unsqueeze_643, 2);  unsqueeze_643 = None
        unsqueeze_645 = torch.ops.aten.unsqueeze.default(unsqueeze_644, 3);  unsqueeze_644 = None
        mul_741 = torch.ops.aten.mul.Tensor(sum_104, 0.00015943877551020407)
        mul_742 = torch.ops.aten.mul.Tensor(squeeze_22, squeeze_22)
        mul_743 = torch.ops.aten.mul.Tensor(mul_741, mul_742);  mul_741 = mul_742 = None
        unsqueeze_646 = torch.ops.aten.unsqueeze.default(mul_743, 0);  mul_743 = None
        unsqueeze_647 = torch.ops.aten.unsqueeze.default(unsqueeze_646, 2);  unsqueeze_646 = None
        unsqueeze_648 = torch.ops.aten.unsqueeze.default(unsqueeze_647, 3);  unsqueeze_647 = None
        mul_744 = torch.ops.aten.mul.Tensor(squeeze_22, primals_48);  primals_48 = None
        unsqueeze_649 = torch.ops.aten.unsqueeze.default(mul_744, 0);  mul_744 = None
        unsqueeze_650 = torch.ops.aten.unsqueeze.default(unsqueeze_649, 2);  unsqueeze_649 = None
        unsqueeze_651 = torch.ops.aten.unsqueeze.default(unsqueeze_650, 3);  unsqueeze_650 = None
        mul_745 = torch.ops.aten.mul.Tensor(sub_198, unsqueeze_648);  sub_198 = unsqueeze_648 = None
        sub_200 = torch.ops.aten.sub.Tensor(where_62, mul_745);  where_62 = mul_745 = None
        sub_201 = torch.ops.aten.sub.Tensor(sub_200, unsqueeze_645);  sub_200 = unsqueeze_645 = None
        mul_746 = torch.ops.aten.mul.Tensor(sub_201, unsqueeze_651);  sub_201 = unsqueeze_651 = None
        mul_747 = torch.ops.aten.mul.Tensor(sum_104, squeeze_22);  sum_104 = squeeze_22 = None
        convolution_backward_54 = torch.ops.aten.convolution_backward.default(mul_746, relu_3, primals_44, [0], [1, 1], [1, 1], [1, 1], False, [0, 0], 72, [True, True, False]);  mul_746 = primals_44 = None
        getitem_254 = convolution_backward_54[0]
        getitem_255 = convolution_backward_54[1];  convolution_backward_54 = None
        le_35 = torch.ops.aten.le.Scalar(relu_3, 0);  relu_3 = None
        where_63 = torch.ops.aten.where.self(le_35, full_default, getitem_254);  le_35 = getitem_254 = None
        sum_105 = torch.ops.aten.sum.dim_IntList(where_63, [0, 2, 3])
        sub_202 = torch.ops.aten.sub.Tensor(convolution_6, unsqueeze_654);  convolution_6 = unsqueeze_654 = None
        mul_748 = torch.ops.aten.mul.Tensor(where_63, sub_202)
        sum_106 = torch.ops.aten.sum.dim_IntList(mul_748, [0, 2, 3]);  mul_748 = None
        mul_749 = torch.ops.aten.mul.Tensor(sum_105, 0.00015943877551020407)
        unsqueeze_655 = torch.ops.aten.unsqueeze.default(mul_749, 0);  mul_749 = None
        unsqueeze_656 = torch.ops.aten.unsqueeze.default(unsqueeze_655, 2);  unsqueeze_655 = None
        unsqueeze_657 = torch.ops.aten.unsqueeze.default(unsqueeze_656, 3);  unsqueeze_656 = None
        mul_750 = torch.ops.aten.mul.Tensor(sum_106, 0.00015943877551020407)
        mul_751 = torch.ops.aten.mul.Tensor(squeeze_19, squeeze_19)
        mul_752 = torch.ops.aten.mul.Tensor(mul_750, mul_751);  mul_750 = mul_751 = None
        unsqueeze_658 = torch.ops.aten.unsqueeze.default(mul_752, 0);  mul_752 = None
        unsqueeze_659 = torch.ops.aten.unsqueeze.default(unsqueeze_658, 2);  unsqueeze_658 = None
        unsqueeze_660 = torch.ops.aten.unsqueeze.default(unsqueeze_659, 3);  unsqueeze_659 = None
        mul_753 = torch.ops.aten.mul.Tensor(squeeze_19, primals_42);  primals_42 = None
        unsqueeze_661 = torch.ops.aten.unsqueeze.default(mul_753, 0);  mul_753 = None
        unsqueeze_662 = torch.ops.aten.unsqueeze.default(unsqueeze_661, 2);  unsqueeze_661 = None
        unsqueeze_663 = torch.ops.aten.unsqueeze.default(unsqueeze_662, 3);  unsqueeze_662 = None
        mul_754 = torch.ops.aten.mul.Tensor(sub_202, unsqueeze_660);  sub_202 = unsqueeze_660 = None
        sub_204 = torch.ops.aten.sub.Tensor(where_63, mul_754);  where_63 = mul_754 = None
        sub_205 = torch.ops.aten.sub.Tensor(sub_204, unsqueeze_657);  sub_204 = unsqueeze_657 = None
        mul_755 = torch.ops.aten.mul.Tensor(sub_205, unsqueeze_663);  sub_205 = unsqueeze_663 = None
        mul_756 = torch.ops.aten.mul.Tensor(sum_106, squeeze_19);  sum_106 = squeeze_19 = None
        convolution_backward_55 = torch.ops.aten.convolution_backward.default(mul_755, add_31, primals_38, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_755 = add_31 = primals_38 = None
        getitem_257 = convolution_backward_55[0]
        getitem_258 = convolution_backward_55[1];  convolution_backward_55 = None
        add_305 = torch.ops.aten.add.Tensor(getitem_248, getitem_257);  getitem_248 = getitem_257 = None
        sum_107 = torch.ops.aten.sum.dim_IntList(add_305, [0, 2, 3])
        sub_206 = torch.ops.aten.sub.Tensor(convolution_5, unsqueeze_666);  convolution_5 = unsqueeze_666 = None
        mul_757 = torch.ops.aten.mul.Tensor(add_305, sub_206)
        sum_108 = torch.ops.aten.sum.dim_IntList(mul_757, [0, 2, 3]);  mul_757 = None
        mul_758 = torch.ops.aten.mul.Tensor(sum_107, 0.00015943877551020407)
        unsqueeze_667 = torch.ops.aten.unsqueeze.default(mul_758, 0);  mul_758 = None
        unsqueeze_668 = torch.ops.aten.unsqueeze.default(unsqueeze_667, 2);  unsqueeze_667 = None
        unsqueeze_669 = torch.ops.aten.unsqueeze.default(unsqueeze_668, 3);  unsqueeze_668 = None
        mul_759 = torch.ops.aten.mul.Tensor(sum_108, 0.00015943877551020407)
        mul_760 = torch.ops.aten.mul.Tensor(squeeze_16, squeeze_16)
        mul_761 = torch.ops.aten.mul.Tensor(mul_759, mul_760);  mul_759 = mul_760 = None
        unsqueeze_670 = torch.ops.aten.unsqueeze.default(mul_761, 0);  mul_761 = None
        unsqueeze_671 = torch.ops.aten.unsqueeze.default(unsqueeze_670, 2);  unsqueeze_670 = None
        unsqueeze_672 = torch.ops.aten.unsqueeze.default(unsqueeze_671, 3);  unsqueeze_671 = None
        mul_762 = torch.ops.aten.mul.Tensor(squeeze_16, primals_36);  primals_36 = None
        unsqueeze_673 = torch.ops.aten.unsqueeze.default(mul_762, 0);  mul_762 = None
        unsqueeze_674 = torch.ops.aten.unsqueeze.default(unsqueeze_673, 2);  unsqueeze_673 = None
        unsqueeze_675 = torch.ops.aten.unsqueeze.default(unsqueeze_674, 3);  unsqueeze_674 = None
        mul_763 = torch.ops.aten.mul.Tensor(sub_206, unsqueeze_672);  sub_206 = unsqueeze_672 = None
        sub_208 = torch.ops.aten.sub.Tensor(add_305, mul_763);  add_305 = mul_763 = None
        sub_209 = torch.ops.aten.sub.Tensor(sub_208, unsqueeze_669);  sub_208 = unsqueeze_669 = None
        mul_764 = torch.ops.aten.mul.Tensor(sub_209, unsqueeze_675);  sub_209 = unsqueeze_675 = None
        mul_765 = torch.ops.aten.mul.Tensor(sum_108, squeeze_16);  sum_108 = squeeze_16 = None
        convolution_backward_56 = torch.ops.aten.convolution_backward.default(mul_764, relu_2, primals_32, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_764 = primals_32 = None
        getitem_260 = convolution_backward_56[0]
        getitem_261 = convolution_backward_56[1];  convolution_backward_56 = None
        le_36 = torch.ops.aten.le.Scalar(relu_2, 0);  relu_2 = None
        where_64 = torch.ops.aten.where.self(le_36, full_default, getitem_260);  le_36 = getitem_260 = None
        sum_109 = torch.ops.aten.sum.dim_IntList(where_64, [0, 2, 3])
        sub_210 = torch.ops.aten.sub.Tensor(convolution_4, unsqueeze_678);  convolution_4 = unsqueeze_678 = None
        mul_766 = torch.ops.aten.mul.Tensor(where_64, sub_210)
        sum_110 = torch.ops.aten.sum.dim_IntList(mul_766, [0, 2, 3]);  mul_766 = None
        mul_767 = torch.ops.aten.mul.Tensor(sum_109, 0.00015943877551020407)
        unsqueeze_679 = torch.ops.aten.unsqueeze.default(mul_767, 0);  mul_767 = None
        unsqueeze_680 = torch.ops.aten.unsqueeze.default(unsqueeze_679, 2);  unsqueeze_679 = None
        unsqueeze_681 = torch.ops.aten.unsqueeze.default(unsqueeze_680, 3);  unsqueeze_680 = None
        mul_768 = torch.ops.aten.mul.Tensor(sum_110, 0.00015943877551020407)
        mul_769 = torch.ops.aten.mul.Tensor(squeeze_13, squeeze_13)
        mul_770 = torch.ops.aten.mul.Tensor(mul_768, mul_769);  mul_768 = mul_769 = None
        unsqueeze_682 = torch.ops.aten.unsqueeze.default(mul_770, 0);  mul_770 = None
        unsqueeze_683 = torch.ops.aten.unsqueeze.default(unsqueeze_682, 2);  unsqueeze_682 = None
        unsqueeze_684 = torch.ops.aten.unsqueeze.default(unsqueeze_683, 3);  unsqueeze_683 = None
        mul_771 = torch.ops.aten.mul.Tensor(squeeze_13, primals_30);  primals_30 = None
        unsqueeze_685 = torch.ops.aten.unsqueeze.default(mul_771, 0);  mul_771 = None
        unsqueeze_686 = torch.ops.aten.unsqueeze.default(unsqueeze_685, 2);  unsqueeze_685 = None
        unsqueeze_687 = torch.ops.aten.unsqueeze.default(unsqueeze_686, 3);  unsqueeze_686 = None
        mul_772 = torch.ops.aten.mul.Tensor(sub_210, unsqueeze_684);  sub_210 = unsqueeze_684 = None
        sub_212 = torch.ops.aten.sub.Tensor(where_64, mul_772);  where_64 = mul_772 = None
        sub_213 = torch.ops.aten.sub.Tensor(sub_212, unsqueeze_681);  sub_212 = unsqueeze_681 = None
        mul_773 = torch.ops.aten.mul.Tensor(sub_213, unsqueeze_687);  sub_213 = unsqueeze_687 = None
        mul_774 = torch.ops.aten.mul.Tensor(sum_110, squeeze_13);  sum_110 = squeeze_13 = None
        convolution_backward_57 = torch.ops.aten.convolution_backward.default(mul_773, relu_1, primals_26, [0], [2, 2], [1, 1], [1, 1], False, [0, 0], 64, [True, True, False]);  mul_773 = primals_26 = None
        getitem_263 = convolution_backward_57[0]
        getitem_264 = convolution_backward_57[1];  convolution_backward_57 = None
        le_37 = torch.ops.aten.le.Scalar(relu_1, 0);  relu_1 = None
        where_65 = torch.ops.aten.where.self(le_37, full_default, getitem_263);  le_37 = getitem_263 = None
        sum_111 = torch.ops.aten.sum.dim_IntList(where_65, [0, 2, 3])
        sub_214 = torch.ops.aten.sub.Tensor(convolution_3, unsqueeze_690);  convolution_3 = unsqueeze_690 = None
        mul_775 = torch.ops.aten.mul.Tensor(where_65, sub_214)
        sum_112 = torch.ops.aten.sum.dim_IntList(mul_775, [0, 2, 3]);  mul_775 = None
        mul_776 = torch.ops.aten.mul.Tensor(sum_111, 3.985969387755102e-05)
        unsqueeze_691 = torch.ops.aten.unsqueeze.default(mul_776, 0);  mul_776 = None
        unsqueeze_692 = torch.ops.aten.unsqueeze.default(unsqueeze_691, 2);  unsqueeze_691 = None
        unsqueeze_693 = torch.ops.aten.unsqueeze.default(unsqueeze_692, 3);  unsqueeze_692 = None
        mul_777 = torch.ops.aten.mul.Tensor(sum_112, 3.985969387755102e-05)
        mul_778 = torch.ops.aten.mul.Tensor(squeeze_10, squeeze_10)
        mul_779 = torch.ops.aten.mul.Tensor(mul_777, mul_778);  mul_777 = mul_778 = None
        unsqueeze_694 = torch.ops.aten.unsqueeze.default(mul_779, 0);  mul_779 = None
        unsqueeze_695 = torch.ops.aten.unsqueeze.default(unsqueeze_694, 2);  unsqueeze_694 = None
        unsqueeze_696 = torch.ops.aten.unsqueeze.default(unsqueeze_695, 3);  unsqueeze_695 = None
        mul_780 = torch.ops.aten.mul.Tensor(squeeze_10, primals_24);  primals_24 = None
        unsqueeze_697 = torch.ops.aten.unsqueeze.default(mul_780, 0);  mul_780 = None
        unsqueeze_698 = torch.ops.aten.unsqueeze.default(unsqueeze_697, 2);  unsqueeze_697 = None
        unsqueeze_699 = torch.ops.aten.unsqueeze.default(unsqueeze_698, 3);  unsqueeze_698 = None
        mul_781 = torch.ops.aten.mul.Tensor(sub_214, unsqueeze_696);  sub_214 = unsqueeze_696 = None
        sub_216 = torch.ops.aten.sub.Tensor(where_65, mul_781);  where_65 = mul_781 = None
        sub_217 = torch.ops.aten.sub.Tensor(sub_216, unsqueeze_693);  sub_216 = unsqueeze_693 = None
        mul_782 = torch.ops.aten.mul.Tensor(sub_217, unsqueeze_699);  sub_217 = unsqueeze_699 = None
        mul_783 = torch.ops.aten.mul.Tensor(sum_112, squeeze_10);  sum_112 = squeeze_10 = None
        convolution_backward_58 = torch.ops.aten.convolution_backward.default(mul_782, add_16, primals_20, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_782 = add_16 = primals_20 = None
        getitem_266 = convolution_backward_58[0]
        getitem_267 = convolution_backward_58[1];  convolution_backward_58 = None
        sum_113 = torch.ops.aten.sum.dim_IntList(getitem_266, [0, 2, 3])
        sub_218 = torch.ops.aten.sub.Tensor(convolution_2, unsqueeze_702);  convolution_2 = unsqueeze_702 = None
        mul_784 = torch.ops.aten.mul.Tensor(getitem_266, sub_218)
        sum_114 = torch.ops.aten.sum.dim_IntList(mul_784, [0, 2, 3]);  mul_784 = None
        mul_785 = torch.ops.aten.mul.Tensor(sum_113, 3.985969387755102e-05)
        unsqueeze_703 = torch.ops.aten.unsqueeze.default(mul_785, 0);  mul_785 = None
        unsqueeze_704 = torch.ops.aten.unsqueeze.default(unsqueeze_703, 2);  unsqueeze_703 = None
        unsqueeze_705 = torch.ops.aten.unsqueeze.default(unsqueeze_704, 3);  unsqueeze_704 = None
        mul_786 = torch.ops.aten.mul.Tensor(sum_114, 3.985969387755102e-05)
        mul_787 = torch.ops.aten.mul.Tensor(squeeze_7, squeeze_7)
        mul_788 = torch.ops.aten.mul.Tensor(mul_786, mul_787);  mul_786 = mul_787 = None
        unsqueeze_706 = torch.ops.aten.unsqueeze.default(mul_788, 0);  mul_788 = None
        unsqueeze_707 = torch.ops.aten.unsqueeze.default(unsqueeze_706, 2);  unsqueeze_706 = None
        unsqueeze_708 = torch.ops.aten.unsqueeze.default(unsqueeze_707, 3);  unsqueeze_707 = None
        mul_789 = torch.ops.aten.mul.Tensor(squeeze_7, primals_18);  primals_18 = None
        unsqueeze_709 = torch.ops.aten.unsqueeze.default(mul_789, 0);  mul_789 = None
        unsqueeze_710 = torch.ops.aten.unsqueeze.default(unsqueeze_709, 2);  unsqueeze_709 = None
        unsqueeze_711 = torch.ops.aten.unsqueeze.default(unsqueeze_710, 3);  unsqueeze_710 = None
        mul_790 = torch.ops.aten.mul.Tensor(sub_218, unsqueeze_708);  sub_218 = unsqueeze_708 = None
        sub_220 = torch.ops.aten.sub.Tensor(getitem_266, mul_790);  mul_790 = None
        sub_221 = torch.ops.aten.sub.Tensor(sub_220, unsqueeze_705);  sub_220 = unsqueeze_705 = None
        mul_791 = torch.ops.aten.mul.Tensor(sub_221, unsqueeze_711);  sub_221 = unsqueeze_711 = None
        mul_792 = torch.ops.aten.mul.Tensor(sum_114, squeeze_7);  sum_114 = squeeze_7 = None
        convolution_backward_59 = torch.ops.aten.convolution_backward.default(mul_791, relu, primals_14, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_791 = primals_14 = None
        getitem_269 = convolution_backward_59[0]
        getitem_270 = convolution_backward_59[1];  convolution_backward_59 = None
        le_38 = torch.ops.aten.le.Scalar(relu, 0);  relu = None
        where_66 = torch.ops.aten.where.self(le_38, full_default, getitem_269);  le_38 = getitem_269 = None
        sum_115 = torch.ops.aten.sum.dim_IntList(where_66, [0, 2, 3])
        sub_222 = torch.ops.aten.sub.Tensor(convolution_1, unsqueeze_714);  convolution_1 = unsqueeze_714 = None
        mul_793 = torch.ops.aten.mul.Tensor(where_66, sub_222)
        sum_116 = torch.ops.aten.sum.dim_IntList(mul_793, [0, 2, 3]);  mul_793 = None
        mul_794 = torch.ops.aten.mul.Tensor(sum_115, 3.985969387755102e-05)
        unsqueeze_715 = torch.ops.aten.unsqueeze.default(mul_794, 0);  mul_794 = None
        unsqueeze_716 = torch.ops.aten.unsqueeze.default(unsqueeze_715, 2);  unsqueeze_715 = None
        unsqueeze_717 = torch.ops.aten.unsqueeze.default(unsqueeze_716, 3);  unsqueeze_716 = None
        mul_795 = torch.ops.aten.mul.Tensor(sum_116, 3.985969387755102e-05)
        mul_796 = torch.ops.aten.mul.Tensor(squeeze_4, squeeze_4)
        mul_797 = torch.ops.aten.mul.Tensor(mul_795, mul_796);  mul_795 = mul_796 = None
        unsqueeze_718 = torch.ops.aten.unsqueeze.default(mul_797, 0);  mul_797 = None
        unsqueeze_719 = torch.ops.aten.unsqueeze.default(unsqueeze_718, 2);  unsqueeze_718 = None
        unsqueeze_720 = torch.ops.aten.unsqueeze.default(unsqueeze_719, 3);  unsqueeze_719 = None
        mul_798 = torch.ops.aten.mul.Tensor(squeeze_4, primals_12);  primals_12 = None
        unsqueeze_721 = torch.ops.aten.unsqueeze.default(mul_798, 0);  mul_798 = None
        unsqueeze_722 = torch.ops.aten.unsqueeze.default(unsqueeze_721, 2);  unsqueeze_721 = None
        unsqueeze_723 = torch.ops.aten.unsqueeze.default(unsqueeze_722, 3);  unsqueeze_722 = None
        mul_799 = torch.ops.aten.mul.Tensor(sub_222, unsqueeze_720);  sub_222 = unsqueeze_720 = None
        sub_224 = torch.ops.aten.sub.Tensor(where_66, mul_799);  where_66 = mul_799 = None
        sub_225 = torch.ops.aten.sub.Tensor(sub_224, unsqueeze_717);  sub_224 = unsqueeze_717 = None
        mul_800 = torch.ops.aten.mul.Tensor(sub_225, unsqueeze_723);  sub_225 = unsqueeze_723 = None
        mul_801 = torch.ops.aten.mul.Tensor(sum_116, squeeze_4);  sum_116 = squeeze_4 = None
        convolution_backward_60 = torch.ops.aten.convolution_backward.default(mul_800, div, primals_8, [0], [1, 1], [1, 1], [1, 1], False, [0, 0], 16, [True, True, False]);  mul_800 = div = primals_8 = None
        getitem_272 = convolution_backward_60[0]
        getitem_273 = convolution_backward_60[1];  convolution_backward_60 = None
        add_306 = torch.ops.aten.add.Tensor(getitem_266, getitem_272);  getitem_266 = getitem_272 = None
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
        add_307 = torch.ops.aten.add.Tensor(div_59, 0.5);  div_59 = None
        mul_802 = torch.ops.aten.mul.Tensor(add_306, add_307);  add_307 = None
        where_67 = torch.ops.aten.where.self(lt_29, mul_802, add_306);  lt_29 = mul_802 = add_306 = None
        where_68 = torch.ops.aten.where.self(le_39, full_default, where_67);  le_39 = full_default = where_67 = None
        squeeze = torch.ops.aten.squeeze.dims(getitem_1, [0, 2, 3]);  getitem_1 = None
        unsqueeze_724 = torch.ops.aten.unsqueeze.default(squeeze, 0);  squeeze = None
        unsqueeze_725 = torch.ops.aten.unsqueeze.default(unsqueeze_724, 2);  unsqueeze_724 = None
        unsqueeze_726 = torch.ops.aten.unsqueeze.default(unsqueeze_725, 3);  unsqueeze_725 = None
        sum_117 = torch.ops.aten.sum.dim_IntList(where_68, [0, 2, 3])
        sub_226 = torch.ops.aten.sub.Tensor(convolution, unsqueeze_726);  convolution = unsqueeze_726 = None
        mul_803 = torch.ops.aten.mul.Tensor(where_68, sub_226)
        sum_118 = torch.ops.aten.sum.dim_IntList(mul_803, [0, 2, 3]);  mul_803 = None
        mul_804 = torch.ops.aten.mul.Tensor(sum_117, 3.985969387755102e-05)
        unsqueeze_727 = torch.ops.aten.unsqueeze.default(mul_804, 0);  mul_804 = None
        unsqueeze_728 = torch.ops.aten.unsqueeze.default(unsqueeze_727, 2);  unsqueeze_727 = None
        unsqueeze_729 = torch.ops.aten.unsqueeze.default(unsqueeze_728, 3);  unsqueeze_728 = None
        mul_805 = torch.ops.aten.mul.Tensor(sum_118, 3.985969387755102e-05)
        squeeze_1 = torch.ops.aten.squeeze.dims(rsqrt, [0, 2, 3]);  rsqrt = None
        mul_806 = torch.ops.aten.mul.Tensor(squeeze_1, squeeze_1)
        mul_807 = torch.ops.aten.mul.Tensor(mul_805, mul_806);  mul_805 = mul_806 = None
        unsqueeze_730 = torch.ops.aten.unsqueeze.default(mul_807, 0);  mul_807 = None
        unsqueeze_731 = torch.ops.aten.unsqueeze.default(unsqueeze_730, 2);  unsqueeze_730 = None
        unsqueeze_732 = torch.ops.aten.unsqueeze.default(unsqueeze_731, 3);  unsqueeze_731 = None
        mul_808 = torch.ops.aten.mul.Tensor(squeeze_1, primals_6);  primals_6 = None
        unsqueeze_733 = torch.ops.aten.unsqueeze.default(mul_808, 0);  mul_808 = None
        unsqueeze_734 = torch.ops.aten.unsqueeze.default(unsqueeze_733, 2);  unsqueeze_733 = None
        unsqueeze_735 = torch.ops.aten.unsqueeze.default(unsqueeze_734, 3);  unsqueeze_734 = None
        mul_809 = torch.ops.aten.mul.Tensor(sub_226, unsqueeze_732);  sub_226 = unsqueeze_732 = None
        sub_228 = torch.ops.aten.sub.Tensor(where_68, mul_809);  where_68 = mul_809 = None
        sub_229 = torch.ops.aten.sub.Tensor(sub_228, unsqueeze_729);  sub_228 = unsqueeze_729 = None
        mul_810 = torch.ops.aten.mul.Tensor(sub_229, unsqueeze_735);  sub_229 = unsqueeze_735 = None
        mul_811 = torch.ops.aten.mul.Tensor(sum_118, squeeze_1);  sum_118 = squeeze_1 = None
        convolution_backward_61 = torch.ops.aten.convolution_backward.default(mul_810, primals_2, primals_1, [0], [2, 2], [1, 1], [1, 1], False, [0, 0], 1, [False, True, False]);  mul_810 = primals_2 = primals_1 = None
        getitem_276 = convolution_backward_61[1];  convolution_backward_61 = None
        return (getitem_276, None, None, None, None, mul_811, sum_117, getitem_273, None, None, None, mul_801, sum_115, getitem_270, None, None, None, mul_792, sum_113, getitem_267, None, None, None, mul_783, sum_111, getitem_264, None, None, None, mul_774, sum_109, getitem_261, None, None, None, mul_765, sum_107, getitem_258, None, None, None, mul_756, sum_105, getitem_255, None, None, None, mul_747, sum_103, getitem_252, None, None, None, mul_738, sum_101, getitem_249, None, None, None, mul_729, sum_99, getitem_246, None, None, None, mul_720, sum_97, getitem_243, sum_96, getitem_240, sum_95, getitem_237, None, None, None, mul_708, sum_92, getitem_234, None, None, None, mul_699, sum_90, getitem_231, None, None, None, mul_690, sum_88, getitem_228, sum_87, getitem_225, sum_86, getitem_222, None, None, None, mul_678, sum_83, getitem_219, None, None, None, mul_669, sum_81, getitem_216, None, None, None, mul_660, sum_79, getitem_213, sum_78, getitem_210, sum_77, getitem_207, None, None, None, mul_648, sum_74, getitem_204, None, None, None, mul_639, sum_72, getitem_201, None, None, None, mul_629, sum_70, getitem_198, None, None, None, mul_619, sum_68, getitem_195, None, None, None, mul_610, sum_66, getitem_192, None, None, None, mul_600, sum_64, getitem_189, None, None, None, mul_590, sum_62, getitem_186, None, None, None, mul_581, sum_60, getitem_183, None, None, None, mul_571, sum_58, getitem_180, None, None, None, mul_561, sum_56, getitem_177, None, None, None, mul_552, sum_54, getitem_174, None, None, None, mul_542, sum_52, getitem_171, None, None, None, mul_532, sum_50, getitem_168, None, None, None, mul_523, sum_48, getitem_165, None, None, None, mul_513, sum_46, getitem_162, sum_45, getitem_159, sum_44, getitem_156, None, None, None, mul_500, sum_41, getitem_153, None, None, None, mul_491, sum_39, getitem_150, None, None, None, mul_481, sum_37, getitem_147, sum_36, getitem_144, sum_35, getitem_141, None, None, None, mul_468, sum_32, getitem_138, None, None, None, mul_459, sum_30, getitem_135, None, None, None, mul_449, sum_28, getitem_132, sum_27, getitem_129, sum_26, getitem_126, None, None, None, mul_436, sum_23, getitem_123, None, None, None, mul_427, sum_21, getitem_120, None, None, None, mul_417, sum_19, getitem_117, sum_18, getitem_114, sum_17, getitem_111, None, None, None, mul_404, sum_14, getitem_108, None, None, None, mul_395, sum_12, getitem_105, None, None, None, mul_385, sum_10, getitem_102, sum_9, getitem_99, sum_8, getitem_96, None, None, None, mul_372, sum_5, getitem_93, None, None, None, mul_363, sum_3, mm_3, view_2, mm_1, view_1)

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
    reader.tensor(buf168, (2, 72, 1, 1), (72, 1, 72, 72), is_leaf=True)  # mean
    buf169 = reader.storage(None, 192, device=device(type='cuda', index=0))
    reader.tensor(buf169, (2, 24, 1, 1), (24, 1, 24, 24), is_leaf=True)  # relu_7
    buf170 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf170, (2, 72, 1, 1), (72, 1, 72, 72), is_leaf=True)  # convolution_12
    buf171 = reader.storage(None, 451584, device=device(type='cuda', index=0))
    reader.tensor(buf171, (2, 72, 28, 28), (56448, 1, 2016, 72), is_leaf=True)  # mul_78
    buf172 = reader.storage(None, 250880, device=device(type='cuda', index=0))
    reader.tensor(buf172, (2, 40, 28, 28), (31360, 1, 1120, 40), is_leaf=True)  # convolution_13
    buf173 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf173, (40,), is_leaf=True)  # squeeze_34
    buf174 = reader.storage(None, 250880, device=device(type='cuda', index=0))
    reader.tensor(buf174, (2, 40, 28, 28), (31360, 1, 1120, 40), is_leaf=True)  # add_63
    buf175 = reader.storage(None, 752640, device=device(type='cuda', index=0))
    reader.tensor(buf175, (2, 120, 28, 28), (94080, 1, 3360, 120), is_leaf=True)  # convolution_14
    buf176 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf176, (120,), is_leaf=True)  # squeeze_37
    buf177 = reader.storage(None, 752640, device=device(type='cuda', index=0))
    reader.tensor(buf177, (2, 120, 28, 28), (94080, 1, 3360, 120), is_leaf=True)  # relu_8
    buf178 = reader.storage(None, 752640, device=device(type='cuda', index=0))
    reader.tensor(buf178, (2, 120, 28, 28), (94080, 1, 3360, 120), is_leaf=True)  # convolution_15
    buf179 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf179, (1, 120, 1, 1), (120, 1, 120, 120), is_leaf=True)  # getitem_27
    buf180 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf180, (1, 120, 1, 1), (120, 1, 120, 120), is_leaf=True)  # rsqrt_13
    buf181 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf181, (2, 120, 1, 1), (120, 1, 120, 120), is_leaf=True)  # mean_1
    buf182 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf182, (2, 32, 1, 1), (32, 1, 32, 32), is_leaf=True)  # relu_10
    buf183 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf183, (2, 120, 1, 1), (120, 1, 120, 120), is_leaf=True)  # convolution_17
    buf184 = reader.storage(None, 752640, device=device(type='cuda', index=0))
    reader.tensor(buf184, (2, 120, 28, 28), (94080, 1, 3360, 120), is_leaf=True)  # mul_100
    buf185 = reader.storage(None, 250880, device=device(type='cuda', index=0))
    reader.tensor(buf185, (2, 40, 28, 28), (31360, 1, 1120, 40), is_leaf=True)  # convolution_18
    buf186 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf186, (40,), is_leaf=True)  # squeeze_43
    buf187 = reader.storage(None, 250880, device=device(type='cuda', index=0))
    reader.tensor(buf187, (2, 40, 28, 28), (31360, 1, 1120, 40), is_leaf=True)  # add_80
    buf188 = reader.storage(None, 752640, device=device(type='cuda', index=0))
    reader.tensor(buf188, (2, 120, 28, 28), (94080, 1, 3360, 120), is_leaf=True)  # convolution_19
    buf189 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf189, (120,), is_leaf=True)  # squeeze_46
    buf190 = reader.storage(None, 752640, device=device(type='cuda', index=0))
    reader.tensor(buf190, (2, 120, 28, 28), (94080, 1, 3360, 120), is_leaf=True)  # relu_11
    buf191 = reader.storage(None, 752640, device=device(type='cuda', index=0))
    reader.tensor(buf191, (2, 120, 28, 28), (94080, 1, 3360, 120), is_leaf=True)  # convolution_20
    buf192 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf192, (1, 120, 1, 1), (120, 1, 120, 120), is_leaf=True)  # getitem_33
    buf193 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf193, (1, 120, 1, 1), (120, 1, 120, 120), is_leaf=True)  # rsqrt_16
    buf194 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf194, (2, 120, 1, 1), (120, 1, 120, 120), is_leaf=True)  # mean_2
    buf195 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf195, (2, 32, 1, 1), (32, 1, 32, 32), is_leaf=True)  # relu_13
    buf196 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf196, (2, 120, 1, 1), (120, 1, 120, 120), is_leaf=True)  # convolution_22
    buf197 = reader.storage(None, 752640, device=device(type='cuda', index=0))
    reader.tensor(buf197, (2, 120, 28, 28), (94080, 1, 3360, 120), is_leaf=True)  # mul_122
    buf198 = reader.storage(None, 250880, device=device(type='cuda', index=0))
    reader.tensor(buf198, (2, 40, 28, 28), (31360, 1, 1120, 40), is_leaf=True)  # convolution_23
    buf199 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf199, (40,), is_leaf=True)  # squeeze_52
    buf200 = reader.storage(None, 250880, device=device(type='cuda', index=0))
    reader.tensor(buf200, (2, 40, 28, 28), (31360, 1, 1120, 40), is_leaf=True)  # add_97
    buf201 = reader.storage(None, 1505280, device=device(type='cuda', index=0))
    reader.tensor(buf201, (2, 240, 28, 28), (188160, 1, 6720, 240), is_leaf=True)  # convolution_24
    buf202 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf202, (1, 240, 1, 1), (240, 1, 240, 240), is_leaf=True)  # getitem_37
    buf203 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf203, (1, 240, 1, 1), (240, 1, 240, 240), is_leaf=True)  # rsqrt_18
    buf204 = reader.storage(None, 1505280, device=device(type='cuda', index=0))
    reader.tensor(buf204, (2, 240, 28, 28), (188160, 1, 6720, 240), is_leaf=True)  # div_4
    buf205 = reader.storage(None, 376320, device=device(type='cuda', index=0))
    reader.tensor(buf205, (2, 240, 14, 14), (47040, 1, 3360, 240), is_leaf=True)  # convolution_25
    buf206 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf206, (1, 240, 1, 1), (240, 1, 240, 240), is_leaf=True)  # getitem_39
    buf207 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf207, (1, 240, 1, 1), (240, 1, 240, 240), is_leaf=True)  # rsqrt_19
    buf208 = reader.storage(None, 376320, device=device(type='cuda', index=0))
    reader.tensor(buf208, (2, 240, 14, 14), (47040, 1, 3360, 240), is_leaf=True)  # div_5
    buf209 = reader.storage(None, 125440, device=device(type='cuda', index=0))
    reader.tensor(buf209, (2, 80, 14, 14), (15680, 1, 1120, 80), is_leaf=True)  # convolution_26
    buf210 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf210, (80,), is_leaf=True)  # squeeze_61
    buf211 = reader.storage(None, 125440, device=device(type='cuda', index=0))
    reader.tensor(buf211, (2, 80, 14, 14), (15680, 1, 1120, 80), is_leaf=True)  # add_114
    buf212 = reader.storage(None, 313600, device=device(type='cuda', index=0))
    reader.tensor(buf212, (2, 200, 14, 14), (39200, 1, 2800, 200), is_leaf=True)  # convolution_27
    buf213 = reader.storage(None, 800, device=device(type='cuda', index=0))
    reader.tensor(buf213, (1, 200, 1, 1), (200, 1, 200, 200), is_leaf=True)  # getitem_43
    buf214 = reader.storage(None, 800, device=device(type='cuda', index=0))
    reader.tensor(buf214, (1, 200, 1, 1), (200, 1, 200, 200), is_leaf=True)  # rsqrt_21
    buf215 = reader.storage(None, 313600, device=device(type='cuda', index=0))
    reader.tensor(buf215, (2, 200, 14, 14), (39200, 1, 2800, 200), is_leaf=True)  # div_6
    buf216 = reader.storage(None, 313600, device=device(type='cuda', index=0))
    reader.tensor(buf216, (2, 200, 14, 14), (39200, 1, 2800, 200), is_leaf=True)  # convolution_28
    buf217 = reader.storage(None, 800, device=device(type='cuda', index=0))
    reader.tensor(buf217, (1, 200, 1, 1), (200, 1, 200, 200), is_leaf=True)  # getitem_45
    buf218 = reader.storage(None, 800, device=device(type='cuda', index=0))
    reader.tensor(buf218, (1, 200, 1, 1), (200, 1, 200, 200), is_leaf=True)  # rsqrt_22
    buf219 = reader.storage(None, 313600, device=device(type='cuda', index=0))
    reader.tensor(buf219, (2, 200, 14, 14), (39200, 1, 2800, 200), is_leaf=True)  # div_7
    buf220 = reader.storage(None, 125440, device=device(type='cuda', index=0))
    reader.tensor(buf220, (2, 80, 14, 14), (15680, 1, 1120, 80), is_leaf=True)  # convolution_29
    buf221 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf221, (80,), is_leaf=True)  # squeeze_70
    buf222 = reader.storage(None, 125440, device=device(type='cuda', index=0))
    reader.tensor(buf222, (2, 80, 14, 14), (15680, 1, 1120, 80), is_leaf=True)  # add_132
    buf223 = reader.storage(None, 288512, device=device(type='cuda', index=0))
    reader.tensor(buf223, (2, 184, 14, 14), (36064, 1, 2576, 184), is_leaf=True)  # convolution_30
    buf224 = reader.storage(None, 736, device=device(type='cuda', index=0))
    reader.tensor(buf224, (1, 184, 1, 1), (184, 1, 184, 184), is_leaf=True)  # getitem_49
    buf225 = reader.storage(None, 736, device=device(type='cuda', index=0))
    reader.tensor(buf225, (1, 184, 1, 1), (184, 1, 184, 184), is_leaf=True)  # rsqrt_24
    buf226 = reader.storage(None, 288512, device=device(type='cuda', index=0))
    reader.tensor(buf226, (2, 184, 14, 14), (36064, 1, 2576, 184), is_leaf=True)  # div_8
    buf227 = reader.storage(None, 288512, device=device(type='cuda', index=0))
    reader.tensor(buf227, (2, 184, 14, 14), (36064, 1, 2576, 184), is_leaf=True)  # convolution_31
    buf228 = reader.storage(None, 736, device=device(type='cuda', index=0))
    reader.tensor(buf228, (1, 184, 1, 1), (184, 1, 184, 184), is_leaf=True)  # getitem_51
    buf229 = reader.storage(None, 736, device=device(type='cuda', index=0))
    reader.tensor(buf229, (1, 184, 1, 1), (184, 1, 184, 184), is_leaf=True)  # rsqrt_25
    buf230 = reader.storage(None, 288512, device=device(type='cuda', index=0))
    reader.tensor(buf230, (2, 184, 14, 14), (36064, 1, 2576, 184), is_leaf=True)  # div_9
    buf231 = reader.storage(None, 125440, device=device(type='cuda', index=0))
    reader.tensor(buf231, (2, 80, 14, 14), (15680, 1, 1120, 80), is_leaf=True)  # convolution_32
    buf232 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf232, (80,), is_leaf=True)  # squeeze_79
    buf233 = reader.storage(None, 125440, device=device(type='cuda', index=0))
    reader.tensor(buf233, (2, 80, 14, 14), (15680, 1, 1120, 80), is_leaf=True)  # add_150
    buf234 = reader.storage(None, 288512, device=device(type='cuda', index=0))
    reader.tensor(buf234, (2, 184, 14, 14), (36064, 1, 2576, 184), is_leaf=True)  # convolution_33
    buf235 = reader.storage(None, 736, device=device(type='cuda', index=0))
    reader.tensor(buf235, (1, 184, 1, 1), (184, 1, 184, 184), is_leaf=True)  # getitem_55
    buf236 = reader.storage(None, 736, device=device(type='cuda', index=0))
    reader.tensor(buf236, (1, 184, 1, 1), (184, 1, 184, 184), is_leaf=True)  # rsqrt_27
    buf237 = reader.storage(None, 288512, device=device(type='cuda', index=0))
    reader.tensor(buf237, (2, 184, 14, 14), (36064, 1, 2576, 184), is_leaf=True)  # div_10
    buf238 = reader.storage(None, 288512, device=device(type='cuda', index=0))
    reader.tensor(buf238, (2, 184, 14, 14), (36064, 1, 2576, 184), is_leaf=True)  # convolution_34
    buf239 = reader.storage(None, 736, device=device(type='cuda', index=0))
    reader.tensor(buf239, (1, 184, 1, 1), (184, 1, 184, 184), is_leaf=True)  # getitem_57
    buf240 = reader.storage(None, 736, device=device(type='cuda', index=0))
    reader.tensor(buf240, (1, 184, 1, 1), (184, 1, 184, 184), is_leaf=True)  # rsqrt_28
    buf241 = reader.storage(None, 288512, device=device(type='cuda', index=0))
    reader.tensor(buf241, (2, 184, 14, 14), (36064, 1, 2576, 184), is_leaf=True)  # div_11
    buf242 = reader.storage(None, 125440, device=device(type='cuda', index=0))
    reader.tensor(buf242, (2, 80, 14, 14), (15680, 1, 1120, 80), is_leaf=True)  # convolution_35
    buf243 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf243, (80,), is_leaf=True)  # squeeze_88
    buf244 = reader.storage(None, 125440, device=device(type='cuda', index=0))
    reader.tensor(buf244, (2, 80, 14, 14), (15680, 1, 1120, 80), is_leaf=True)  # add_168
    buf245 = reader.storage(None, 752640, device=device(type='cuda', index=0))
    reader.tensor(buf245, (2, 480, 14, 14), (94080, 1, 6720, 480), is_leaf=True)  # convolution_36
    buf246 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf246, (1, 480, 1, 1), (480, 1, 480, 480), is_leaf=True)  # getitem_61
    buf247 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf247, (1, 480, 1, 1), (480, 1, 480, 480), is_leaf=True)  # rsqrt_30
    buf248 = reader.storage(None, 752640, device=device(type='cuda', index=0))
    reader.tensor(buf248, (2, 480, 14, 14), (94080, 1, 6720, 480), is_leaf=True)  # div_12
    buf249 = reader.storage(None, 752640, device=device(type='cuda', index=0))
    reader.tensor(buf249, (2, 480, 14, 14), (94080, 1, 6720, 480), is_leaf=True)  # convolution_37
    buf250 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf250, (1, 480, 1, 1), (480, 1, 480, 480), is_leaf=True)  # getitem_63
    buf251 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf251, (1, 480, 1, 1), (480, 1, 480, 480), is_leaf=True)  # rsqrt_31
    buf252 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf252, (2, 480, 1, 1), (480, 1, 480, 480), is_leaf=True)  # mean_3
    buf253 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf253, (2, 120, 1, 1), (120, 1, 120, 120), is_leaf=True)  # relu_14
    buf254 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf254, (2, 480, 1, 1), (480, 1, 480, 480), is_leaf=True)  # convolution_39
    buf255 = reader.storage(None, 752640, device=device(type='cuda', index=0))
    reader.tensor(buf255, (2, 480, 14, 14), (94080, 1, 6720, 480), is_leaf=True)  # mul_238
    buf256 = reader.storage(None, 175616, device=device(type='cuda', index=0))
    reader.tensor(buf256, (2, 112, 14, 14), (21952, 1, 1568, 112), is_leaf=True)  # convolution_40
    buf257 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf257, (112,), is_leaf=True)  # squeeze_97
    buf258 = reader.storage(None, 175616, device=device(type='cuda', index=0))
    reader.tensor(buf258, (2, 112, 14, 14), (21952, 1, 1568, 112), is_leaf=True)  # add_186
    buf259 = reader.storage(None, 1053696, device=device(type='cuda', index=0))
    reader.tensor(buf259, (2, 672, 14, 14), (131712, 1, 9408, 672), is_leaf=True)  # convolution_41
    buf260 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf260, (1, 672, 1, 1), (672, 1, 672, 672), is_leaf=True)  # getitem_67
    buf261 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf261, (1, 672, 1, 1), (672, 1, 672, 672), is_leaf=True)  # rsqrt_33
    buf262 = reader.storage(None, 1053696, device=device(type='cuda', index=0))
    reader.tensor(buf262, (2, 672, 14, 14), (131712, 1, 9408, 672), is_leaf=True)  # div_15
    buf263 = reader.storage(None, 1053696, device=device(type='cuda', index=0))
    reader.tensor(buf263, (2, 672, 14, 14), (131712, 1, 9408, 672), is_leaf=True)  # convolution_42
    buf264 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf264, (1, 672, 1, 1), (672, 1, 672, 672), is_leaf=True)  # getitem_69
    buf265 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf265, (1, 672, 1, 1), (672, 1, 672, 672), is_leaf=True)  # rsqrt_34
    buf266 = reader.storage(None, 5376, device=device(type='cuda', index=0))
    reader.tensor(buf266, (2, 672, 1, 1), (672, 1, 672, 672), is_leaf=True)  # mean_4
    buf267 = reader.storage(None, 1344, device=device(type='cuda', index=0))
    reader.tensor(buf267, (2, 168, 1, 1), (168, 1, 168, 168), is_leaf=True)  # relu_15
    buf268 = reader.storage(None, 5376, device=device(type='cuda', index=0))
    reader.tensor(buf268, (2, 672, 1, 1), (672, 1, 672, 672), is_leaf=True)  # convolution_44
    buf269 = reader.storage(None, 1053696, device=device(type='cuda', index=0))
    reader.tensor(buf269, (2, 672, 14, 14), (131712, 1, 9408, 672), is_leaf=True)  # mul_262
    buf270 = reader.storage(None, 175616, device=device(type='cuda', index=0))
    reader.tensor(buf270, (2, 112, 14, 14), (21952, 1, 1568, 112), is_leaf=True)  # convolution_45
    buf271 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf271, (112,), is_leaf=True)  # squeeze_106
    buf272 = reader.storage(None, 175616, device=device(type='cuda', index=0))
    reader.tensor(buf272, (2, 112, 14, 14), (21952, 1, 1568, 112), is_leaf=True)  # add_205
    buf273 = reader.storage(None, 1053696, device=device(type='cuda', index=0))
    reader.tensor(buf273, (2, 672, 14, 14), (131712, 1, 9408, 672), is_leaf=True)  # convolution_46
    buf274 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf274, (1, 672, 1, 1), (672, 1, 672, 672), is_leaf=True)  # getitem_73
    buf275 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf275, (1, 672, 1, 1), (672, 1, 672, 672), is_leaf=True)  # rsqrt_36
    buf276 = reader.storage(None, 1053696, device=device(type='cuda', index=0))
    reader.tensor(buf276, (2, 672, 14, 14), (131712, 1, 9408, 672), is_leaf=True)  # div_18
    buf277 = reader.storage(None, 263424, device=device(type='cuda', index=0))
    reader.tensor(buf277, (2, 672, 7, 7), (32928, 1, 4704, 672), is_leaf=True)  # convolution_47
    buf278 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf278, (1, 672, 1, 1), (672, 1, 672, 672), is_leaf=True)  # getitem_75
    buf279 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf279, (1, 672, 1, 1), (672, 1, 672, 672), is_leaf=True)  # rsqrt_37
    buf280 = reader.storage(None, 5376, device=device(type='cuda', index=0))
    reader.tensor(buf280, (2, 672, 1, 1), (672, 1, 672, 672), is_leaf=True)  # mean_5
    buf281 = reader.storage(None, 1344, device=device(type='cuda', index=0))
    reader.tensor(buf281, (2, 168, 1, 1), (168, 1, 168, 168), is_leaf=True)  # relu_16
    buf282 = reader.storage(None, 5376, device=device(type='cuda', index=0))
    reader.tensor(buf282, (2, 672, 1, 1), (672, 1, 672, 672), is_leaf=True)  # convolution_49
    buf283 = reader.storage(None, 263424, device=device(type='cuda', index=0))
    reader.tensor(buf283, (2, 672, 7, 7), (32928, 1, 4704, 672), is_leaf=True)  # mul_286
    buf284 = reader.storage(None, 62720, device=device(type='cuda', index=0))
    reader.tensor(buf284, (2, 160, 7, 7), (7840, 1, 1120, 160), is_leaf=True)  # convolution_50
    buf285 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf285, (160,), is_leaf=True)  # squeeze_115
    buf286 = reader.storage(None, 62720, device=device(type='cuda', index=0))
    reader.tensor(buf286, (2, 160, 7, 7), (7840, 1, 1120, 160), is_leaf=True)  # add_223
    buf287 = reader.storage(None, 376320, device=device(type='cuda', index=0))
    reader.tensor(buf287, (2, 960, 7, 7), (47040, 1, 6720, 960), is_leaf=True)  # convolution_51
    buf288 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf288, (1, 960, 1, 1), (960, 1, 960, 960), is_leaf=True)  # getitem_79
    buf289 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf289, (1, 960, 1, 1), (960, 1, 960, 960), is_leaf=True)  # rsqrt_39
    buf290 = reader.storage(None, 376320, device=device(type='cuda', index=0))
    reader.tensor(buf290, (2, 960, 7, 7), (47040, 1, 6720, 960), is_leaf=True)  # div_21
    buf291 = reader.storage(None, 376320, device=device(type='cuda', index=0))
    reader.tensor(buf291, (2, 960, 7, 7), (47040, 1, 6720, 960), is_leaf=True)  # convolution_52
    buf292 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf292, (1, 960, 1, 1), (960, 1, 960, 960), is_leaf=True)  # getitem_81
    buf293 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf293, (1, 960, 1, 1), (960, 1, 960, 960), is_leaf=True)  # rsqrt_40
    buf294 = reader.storage(None, 7680, device=device(type='cuda', index=0))
    reader.tensor(buf294, (2, 960, 1, 1), (960, 1, 960, 960), is_leaf=True)  # mean_6
    buf295 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf295, (2, 240, 1, 1), (240, 1, 240, 240), is_leaf=True)  # relu_17
    buf296 = reader.storage(None, 7680, device=device(type='cuda', index=0))
    reader.tensor(buf296, (2, 960, 1, 1), (960, 1, 960, 960), is_leaf=True)  # convolution_54
    buf297 = reader.storage(None, 376320, device=device(type='cuda', index=0))
    reader.tensor(buf297, (2, 960, 7, 7), (47040, 1, 6720, 960), is_leaf=True)  # mul_310
    buf298 = reader.storage(None, 62720, device=device(type='cuda', index=0))
    reader.tensor(buf298, (2, 160, 7, 7), (7840, 1, 1120, 160), is_leaf=True)  # convolution_55
    buf299 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf299, (160,), is_leaf=True)  # squeeze_124
    buf300 = reader.storage(None, 62720, device=device(type='cuda', index=0))
    reader.tensor(buf300, (2, 160, 7, 7), (7840, 1, 1120, 160), is_leaf=True)  # add_242
    buf301 = reader.storage(None, 376320, device=device(type='cuda', index=0))
    reader.tensor(buf301, (2, 960, 7, 7), (47040, 1, 6720, 960), is_leaf=True)  # convolution_56
    buf302 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf302, (1, 960, 1, 1), (960, 1, 960, 960), is_leaf=True)  # getitem_85
    buf303 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf303, (1, 960, 1, 1), (960, 1, 960, 960), is_leaf=True)  # rsqrt_42
    buf304 = reader.storage(None, 376320, device=device(type='cuda', index=0))
    reader.tensor(buf304, (2, 960, 7, 7), (47040, 1, 6720, 960), is_leaf=True)  # div_24
    buf305 = reader.storage(None, 376320, device=device(type='cuda', index=0))
    reader.tensor(buf305, (2, 960, 7, 7), (47040, 1, 6720, 960), is_leaf=True)  # convolution_57
    buf306 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf306, (1, 960, 1, 1), (960, 1, 960, 960), is_leaf=True)  # getitem_87
    buf307 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf307, (1, 960, 1, 1), (960, 1, 960, 960), is_leaf=True)  # rsqrt_43
    buf308 = reader.storage(None, 7680, device=device(type='cuda', index=0))
    reader.tensor(buf308, (2, 960, 1, 1), (960, 1, 960, 960), is_leaf=True)  # mean_7
    buf309 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf309, (2, 240, 1, 1), (240, 1, 240, 240), is_leaf=True)  # relu_18
    buf310 = reader.storage(None, 7680, device=device(type='cuda', index=0))
    reader.tensor(buf310, (2, 960, 1, 1), (960, 1, 960, 960), is_leaf=True)  # convolution_59
    buf311 = reader.storage(None, 376320, device=device(type='cuda', index=0))
    reader.tensor(buf311, (2, 960, 7, 7), (47040, 1, 6720, 960), is_leaf=True)  # mul_334
    buf312 = reader.storage(None, 62720, device=device(type='cuda', index=0))
    reader.tensor(buf312, (2, 160, 7, 7), (7840, 1, 1120, 160), is_leaf=True)  # convolution_60
    buf313 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf313, (160,), is_leaf=True)  # squeeze_133
    buf314 = reader.storage(None, 62720, device=device(type='cuda', index=0))
    reader.tensor(buf314, (2, 160, 7, 7), (7840, 1, 1120, 160), is_leaf=True)  # add_261
    buf315 = reader.storage(None, 376320, device=device(type='cuda', index=0))
    reader.tensor(buf315, (2, 960, 7, 7), (47040, 1, 6720, 960), is_leaf=True)  # convolution_61
    buf316 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf316, (1, 960, 1, 1), is_leaf=True)  # getitem_91
    buf317 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf317, (1, 960, 1, 1), is_leaf=True)  # rsqrt_45
    buf318 = reader.storage(None, 7680, device=device(type='cuda', index=0))
    reader.tensor(buf318, (2, 960), is_leaf=True)  # view
    buf319 = reader.storage(None, 10240, device=device(type='cuda', index=0))
    reader.tensor(buf319, (2, 1280), is_leaf=True)  # addmm
    buf320 = reader.storage(None, 2560, device=device(type='cuda', index=0), dtype_hint=torch.bool)
    reader.tensor(buf320, (2, 1280), dtype=torch.bool, is_leaf=True)  # lt
    buf321 = reader.storage(None, 10240, device=device(type='cuda', index=0))
    reader.tensor(buf321, (2, 1280), is_leaf=True)  # mul_351
    buf322 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf322, (1, 160, 1, 1), is_leaf=True)  # unsqueeze_198
    buf323 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf323, (1, 160, 1, 1), is_leaf=True)  # unsqueeze_234
    buf324 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf324, (1, 160, 1, 1), is_leaf=True)  # unsqueeze_270
    buf325 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf325, (1, 112, 1, 1), is_leaf=True)  # unsqueeze_306
    buf326 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf326, (1, 112, 1, 1), is_leaf=True)  # unsqueeze_342
    buf327 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf327, (1, 80, 1, 1), is_leaf=True)  # unsqueeze_378
    buf328 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf328, (1, 80, 1, 1), is_leaf=True)  # unsqueeze_414
    buf329 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf329, (1, 80, 1, 1), is_leaf=True)  # unsqueeze_450
    buf330 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf330, (1, 80, 1, 1), is_leaf=True)  # unsqueeze_486
    buf331 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf331, (1, 40, 1, 1), is_leaf=True)  # unsqueeze_522
    buf332 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf332, (1, 120, 1, 1), is_leaf=True)  # unsqueeze_546
    buf333 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf333, (1, 40, 1, 1), is_leaf=True)  # unsqueeze_558
    buf334 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf334, (1, 120, 1, 1), is_leaf=True)  # unsqueeze_582
    buf335 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf335, (1, 40, 1, 1), is_leaf=True)  # unsqueeze_594
    buf336 = reader.storage(None, 288, device=device(type='cuda', index=0))
    reader.tensor(buf336, (1, 72, 1, 1), is_leaf=True)  # unsqueeze_618
    buf337 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf337, (1, 24, 1, 1), is_leaf=True)  # unsqueeze_630
    buf338 = reader.storage(None, 288, device=device(type='cuda', index=0))
    reader.tensor(buf338, (1, 72, 1, 1), is_leaf=True)  # unsqueeze_642
    buf339 = reader.storage(None, 288, device=device(type='cuda', index=0))
    reader.tensor(buf339, (1, 72, 1, 1), is_leaf=True)  # unsqueeze_654
    buf340 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf340, (1, 24, 1, 1), is_leaf=True)  # unsqueeze_666
    buf341 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf341, (1, 64, 1, 1), is_leaf=True)  # unsqueeze_678
    buf342 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf342, (1, 64, 1, 1), is_leaf=True)  # unsqueeze_690
    buf343 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf343, (1, 16, 1, 1), is_leaf=True)  # unsqueeze_702
    buf344 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf344, (1, 16, 1, 1), is_leaf=True)  # unsqueeze_714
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
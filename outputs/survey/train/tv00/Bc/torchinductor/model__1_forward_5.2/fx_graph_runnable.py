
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
torch._dynamo.config.assume_static_by_default = True
torch._dynamo.config.automatic_dynamic_shapes = False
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
torch._functorch.config.unlift_effect_tokens = True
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



    def forward(self, primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7, primals_8, primals_9, primals_10, primals_11, primals_12, primals_13, primals_14, primals_15, primals_16, primals_17, primals_18, primals_19, primals_20, primals_21, primals_22, primals_23, primals_24, primals_25, primals_26, primals_27, primals_28, primals_29, primals_30, primals_31, primals_32, primals_33, primals_34, primals_35, primals_36, primals_37, primals_38, primals_39, primals_40, primals_41, primals_42, primals_43, primals_44, primals_45, primals_46, primals_47, primals_48, primals_49, primals_50, primals_51, primals_52, primals_53, primals_54, primals_55, primals_56, primals_57, primals_58, primals_59, primals_60, primals_61, primals_62, primals_63, primals_64, primals_65, primals_66, primals_67, primals_68, primals_69, primals_70, primals_71, primals_72, primals_73, primals_74, primals_75, primals_76, primals_77, primals_78, primals_79, primals_80, primals_81, primals_82, primals_83, primals_84, primals_85, primals_86, primals_87, primals_88, primals_89, primals_90, primals_91, primals_92, primals_93, primals_94, primals_95, primals_96, primals_97, primals_98, primals_99, primals_100, primals_101, primals_102, primals_103, primals_104, primals_105, primals_106, primals_107, primals_108, primals_109, primals_110, primals_111, primals_112, primals_113, primals_114, primals_115, primals_116, primals_117, primals_118, primals_119, primals_120, primals_121, primals_122, primals_123, primals_124, primals_125, primals_126, primals_127, primals_128, primals_129, primals_130, primals_131, primals_132, primals_133, primals_134, primals_135, primals_136, primals_137, primals_138, primals_139, primals_140, primals_141, primals_142, primals_143, primals_144, primals_145, primals_146, primals_147, primals_148, primals_149, primals_150, primals_151, primals_152, primals_153, primals_154, primals_155, primals_156, primals_157, primals_158, primals_159, primals_160, primals_161, primals_162, primals_163, primals_164, primals_165, primals_166, primals_167, primals_168, primals_169, primals_170, primals_171, primals_172, primals_173, primals_174, primals_175, primals_176, primals_177, primals_178, primals_179, primals_180, primals_181, primals_182, primals_183, primals_184, primals_185, primals_186, primals_187, primals_188, primals_189, primals_190, primals_191, primals_192, primals_193, primals_194, primals_195, primals_196, primals_197, primals_198, primals_199, primals_200, primals_201, primals_202, primals_203, primals_204, primals_205, primals_206, primals_207, primals_208, primals_209, primals_210, primals_211, primals_212, primals_213, primals_214, primals_215, primals_216, primals_217, primals_218, primals_219, primals_220, primals_221, primals_222, primals_223, primals_224, primals_225, primals_226, primals_227, primals_228, primals_229, primals_230, primals_231, primals_232, primals_233, primals_234, primals_235, primals_236, primals_237, primals_238, primals_239, primals_240, primals_241, primals_242, primals_243, primals_244, primals_245, primals_246, primals_247, primals_248, primals_249, primals_250, primals_251, primals_252, primals_253, primals_254, primals_255, primals_256, primals_257, primals_258, primals_259, primals_260, primals_261, primals_262, primals_263, primals_264, primals_265, primals_266, primals_267, primals_268, primals_269, primals_270, primals_271, primals_272, primals_273, primals_274, primals_275, primals_276, primals_277, primals_278, primals_279, primals_280, primals_281, primals_282, primals_283, primals_284, primals_285, primals_286, primals_287, primals_288, primals_289, primals_290, primals_291, primals_292, primals_293, primals_294, primals_295, primals_296, primals_297, primals_298, primals_299, primals_300, primals_301, primals_302, primals_303, primals_304, primals_305, primals_306, primals_307, primals_308, primals_309, primals_310, primals_311, primals_312, primals_313):
        convolution = torch.ops.aten.convolution.default(primals_2, primals_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 1)
        add = torch.ops.aten.add.Tensor(primals_3, 1)
        var_mean = torch.ops.aten.var_mean.correction(convolution, [0, 2, 3], correction = 0, keepdim = True)
        getitem = var_mean[0]
        getitem_1 = var_mean[1];  var_mean = None
        add_1 = torch.ops.aten.add.Tensor(getitem, 0.001)
        rsqrt = torch.ops.aten.rsqrt.default(add_1);  add_1 = None
        sub = torch.ops.aten.sub.Tensor(convolution, getitem_1)
        mul = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = None
        squeeze = torch.ops.aten.squeeze.dims(getitem_1, [0, 2, 3])
        mul_1 = torch.ops.aten.mul.Tensor(squeeze, 0.01);  squeeze = None
        mul_2 = torch.ops.aten.mul.Tensor(primals_4, 0.99)
        add_2 = torch.ops.aten.add.Tensor(mul_1, mul_2);  mul_1 = mul_2 = None
        squeeze_2 = torch.ops.aten.squeeze.dims(getitem, [0, 2, 3]);  getitem = None
        mul_3 = torch.ops.aten.mul.Tensor(squeeze_2, 1.0000398612827361);  squeeze_2 = None
        mul_4 = torch.ops.aten.mul.Tensor(mul_3, 0.01);  mul_3 = None
        mul_5 = torch.ops.aten.mul.Tensor(primals_5, 0.99)
        add_3 = torch.ops.aten.add.Tensor(mul_4, mul_5);  mul_4 = mul_5 = None
        unsqueeze = torch.ops.aten.unsqueeze.default(primals_6, -1)
        unsqueeze_1 = torch.ops.aten.unsqueeze.default(unsqueeze, -1);  unsqueeze = None
        mul_6 = torch.ops.aten.mul.Tensor(mul, unsqueeze_1);  mul = unsqueeze_1 = None
        unsqueeze_2 = torch.ops.aten.unsqueeze.default(primals_7, -1)
        unsqueeze_3 = torch.ops.aten.unsqueeze.default(unsqueeze_2, -1);  unsqueeze_2 = None
        add_4 = torch.ops.aten.add.Tensor(mul_6, unsqueeze_3);  mul_6 = unsqueeze_3 = None
        add_5 = torch.ops.aten.add.Tensor(add_4, 3)
        clamp_min = torch.ops.aten.clamp_min.default(add_5, 0);  add_5 = None
        clamp_max = torch.ops.aten.clamp_max.default(clamp_min, 6);  clamp_min = None
        mul_7 = torch.ops.aten.mul.Tensor(add_4, clamp_max);  add_4 = clamp_max = None
        div = torch.ops.aten.div.Tensor(mul_7, 6);  mul_7 = None
        convolution_1 = torch.ops.aten.convolution.default(div, primals_8, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 16)
        add_6 = torch.ops.aten.add.Tensor(primals_9, 1)
        var_mean_1 = torch.ops.aten.var_mean.correction(convolution_1, [0, 2, 3], correction = 0, keepdim = True)
        getitem_2 = var_mean_1[0]
        getitem_3 = var_mean_1[1];  var_mean_1 = None
        add_7 = torch.ops.aten.add.Tensor(getitem_2, 0.001)
        rsqrt_1 = torch.ops.aten.rsqrt.default(add_7);  add_7 = None
        sub_1 = torch.ops.aten.sub.Tensor(convolution_1, getitem_3)
        mul_8 = torch.ops.aten.mul.Tensor(sub_1, rsqrt_1);  sub_1 = None
        squeeze_3 = torch.ops.aten.squeeze.dims(getitem_3, [0, 2, 3]);  getitem_3 = None
        squeeze_4 = torch.ops.aten.squeeze.dims(rsqrt_1, [0, 2, 3]);  rsqrt_1 = None
        mul_9 = torch.ops.aten.mul.Tensor(squeeze_3, 0.01)
        mul_10 = torch.ops.aten.mul.Tensor(primals_10, 0.99)
        add_8 = torch.ops.aten.add.Tensor(mul_9, mul_10);  mul_9 = mul_10 = None
        squeeze_5 = torch.ops.aten.squeeze.dims(getitem_2, [0, 2, 3]);  getitem_2 = None
        mul_11 = torch.ops.aten.mul.Tensor(squeeze_5, 1.0000398612827361);  squeeze_5 = None
        mul_12 = torch.ops.aten.mul.Tensor(mul_11, 0.01);  mul_11 = None
        mul_13 = torch.ops.aten.mul.Tensor(primals_11, 0.99)
        add_9 = torch.ops.aten.add.Tensor(mul_12, mul_13);  mul_12 = mul_13 = None
        unsqueeze_4 = torch.ops.aten.unsqueeze.default(primals_12, -1)
        unsqueeze_5 = torch.ops.aten.unsqueeze.default(unsqueeze_4, -1);  unsqueeze_4 = None
        mul_14 = torch.ops.aten.mul.Tensor(mul_8, unsqueeze_5);  mul_8 = unsqueeze_5 = None
        unsqueeze_6 = torch.ops.aten.unsqueeze.default(primals_13, -1);  primals_13 = None
        unsqueeze_7 = torch.ops.aten.unsqueeze.default(unsqueeze_6, -1);  unsqueeze_6 = None
        add_10 = torch.ops.aten.add.Tensor(mul_14, unsqueeze_7);  mul_14 = unsqueeze_7 = None
        relu = torch.ops.aten.relu.default(add_10);  add_10 = None
        convolution_2 = torch.ops.aten.convolution.default(relu, primals_14, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
        add_11 = torch.ops.aten.add.Tensor(primals_15, 1)
        var_mean_2 = torch.ops.aten.var_mean.correction(convolution_2, [0, 2, 3], correction = 0, keepdim = True)
        getitem_4 = var_mean_2[0]
        getitem_5 = var_mean_2[1];  var_mean_2 = None
        add_12 = torch.ops.aten.add.Tensor(getitem_4, 0.001)
        rsqrt_2 = torch.ops.aten.rsqrt.default(add_12);  add_12 = None
        sub_2 = torch.ops.aten.sub.Tensor(convolution_2, getitem_5)
        mul_15 = torch.ops.aten.mul.Tensor(sub_2, rsqrt_2);  sub_2 = None
        squeeze_6 = torch.ops.aten.squeeze.dims(getitem_5, [0, 2, 3]);  getitem_5 = None
        squeeze_7 = torch.ops.aten.squeeze.dims(rsqrt_2, [0, 2, 3]);  rsqrt_2 = None
        mul_16 = torch.ops.aten.mul.Tensor(squeeze_6, 0.01)
        mul_17 = torch.ops.aten.mul.Tensor(primals_16, 0.99)
        add_13 = torch.ops.aten.add.Tensor(mul_16, mul_17);  mul_16 = mul_17 = None
        squeeze_8 = torch.ops.aten.squeeze.dims(getitem_4, [0, 2, 3]);  getitem_4 = None
        mul_18 = torch.ops.aten.mul.Tensor(squeeze_8, 1.0000398612827361);  squeeze_8 = None
        mul_19 = torch.ops.aten.mul.Tensor(mul_18, 0.01);  mul_18 = None
        mul_20 = torch.ops.aten.mul.Tensor(primals_17, 0.99)
        add_14 = torch.ops.aten.add.Tensor(mul_19, mul_20);  mul_19 = mul_20 = None
        unsqueeze_8 = torch.ops.aten.unsqueeze.default(primals_18, -1)
        unsqueeze_9 = torch.ops.aten.unsqueeze.default(unsqueeze_8, -1);  unsqueeze_8 = None
        mul_21 = torch.ops.aten.mul.Tensor(mul_15, unsqueeze_9);  mul_15 = unsqueeze_9 = None
        unsqueeze_10 = torch.ops.aten.unsqueeze.default(primals_19, -1);  primals_19 = None
        unsqueeze_11 = torch.ops.aten.unsqueeze.default(unsqueeze_10, -1);  unsqueeze_10 = None
        add_15 = torch.ops.aten.add.Tensor(mul_21, unsqueeze_11);  mul_21 = unsqueeze_11 = None
        add_16 = torch.ops.aten.add.Tensor(add_15, div);  add_15 = None
        convolution_3 = torch.ops.aten.convolution.default(add_16, primals_20, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
        add_17 = torch.ops.aten.add.Tensor(primals_21, 1)
        var_mean_3 = torch.ops.aten.var_mean.correction(convolution_3, [0, 2, 3], correction = 0, keepdim = True)
        getitem_6 = var_mean_3[0]
        getitem_7 = var_mean_3[1];  var_mean_3 = None
        add_18 = torch.ops.aten.add.Tensor(getitem_6, 0.001)
        rsqrt_3 = torch.ops.aten.rsqrt.default(add_18);  add_18 = None
        sub_3 = torch.ops.aten.sub.Tensor(convolution_3, getitem_7)
        mul_22 = torch.ops.aten.mul.Tensor(sub_3, rsqrt_3);  sub_3 = None
        squeeze_9 = torch.ops.aten.squeeze.dims(getitem_7, [0, 2, 3]);  getitem_7 = None
        squeeze_10 = torch.ops.aten.squeeze.dims(rsqrt_3, [0, 2, 3]);  rsqrt_3 = None
        mul_23 = torch.ops.aten.mul.Tensor(squeeze_9, 0.01)
        mul_24 = torch.ops.aten.mul.Tensor(primals_22, 0.99)
        add_19 = torch.ops.aten.add.Tensor(mul_23, mul_24);  mul_23 = mul_24 = None
        squeeze_11 = torch.ops.aten.squeeze.dims(getitem_6, [0, 2, 3]);  getitem_6 = None
        mul_25 = torch.ops.aten.mul.Tensor(squeeze_11, 1.0000398612827361);  squeeze_11 = None
        mul_26 = torch.ops.aten.mul.Tensor(mul_25, 0.01);  mul_25 = None
        mul_27 = torch.ops.aten.mul.Tensor(primals_23, 0.99)
        add_20 = torch.ops.aten.add.Tensor(mul_26, mul_27);  mul_26 = mul_27 = None
        unsqueeze_12 = torch.ops.aten.unsqueeze.default(primals_24, -1)
        unsqueeze_13 = torch.ops.aten.unsqueeze.default(unsqueeze_12, -1);  unsqueeze_12 = None
        mul_28 = torch.ops.aten.mul.Tensor(mul_22, unsqueeze_13);  mul_22 = unsqueeze_13 = None
        unsqueeze_14 = torch.ops.aten.unsqueeze.default(primals_25, -1);  primals_25 = None
        unsqueeze_15 = torch.ops.aten.unsqueeze.default(unsqueeze_14, -1);  unsqueeze_14 = None
        add_21 = torch.ops.aten.add.Tensor(mul_28, unsqueeze_15);  mul_28 = unsqueeze_15 = None
        relu_1 = torch.ops.aten.relu.default(add_21);  add_21 = None
        convolution_4 = torch.ops.aten.convolution.default(relu_1, primals_26, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 64)
        add_22 = torch.ops.aten.add.Tensor(primals_27, 1)
        var_mean_4 = torch.ops.aten.var_mean.correction(convolution_4, [0, 2, 3], correction = 0, keepdim = True)
        getitem_8 = var_mean_4[0]
        getitem_9 = var_mean_4[1];  var_mean_4 = None
        add_23 = torch.ops.aten.add.Tensor(getitem_8, 0.001)
        rsqrt_4 = torch.ops.aten.rsqrt.default(add_23);  add_23 = None
        sub_4 = torch.ops.aten.sub.Tensor(convolution_4, getitem_9)
        mul_29 = torch.ops.aten.mul.Tensor(sub_4, rsqrt_4);  sub_4 = None
        squeeze_12 = torch.ops.aten.squeeze.dims(getitem_9, [0, 2, 3]);  getitem_9 = None
        squeeze_13 = torch.ops.aten.squeeze.dims(rsqrt_4, [0, 2, 3]);  rsqrt_4 = None
        mul_30 = torch.ops.aten.mul.Tensor(squeeze_12, 0.01)
        mul_31 = torch.ops.aten.mul.Tensor(primals_28, 0.99)
        add_24 = torch.ops.aten.add.Tensor(mul_30, mul_31);  mul_30 = mul_31 = None
        squeeze_14 = torch.ops.aten.squeeze.dims(getitem_8, [0, 2, 3]);  getitem_8 = None
        mul_32 = torch.ops.aten.mul.Tensor(squeeze_14, 1.0001594642002871);  squeeze_14 = None
        mul_33 = torch.ops.aten.mul.Tensor(mul_32, 0.01);  mul_32 = None
        mul_34 = torch.ops.aten.mul.Tensor(primals_29, 0.99)
        add_25 = torch.ops.aten.add.Tensor(mul_33, mul_34);  mul_33 = mul_34 = None
        unsqueeze_16 = torch.ops.aten.unsqueeze.default(primals_30, -1)
        unsqueeze_17 = torch.ops.aten.unsqueeze.default(unsqueeze_16, -1);  unsqueeze_16 = None
        mul_35 = torch.ops.aten.mul.Tensor(mul_29, unsqueeze_17);  mul_29 = unsqueeze_17 = None
        unsqueeze_18 = torch.ops.aten.unsqueeze.default(primals_31, -1);  primals_31 = None
        unsqueeze_19 = torch.ops.aten.unsqueeze.default(unsqueeze_18, -1);  unsqueeze_18 = None
        add_26 = torch.ops.aten.add.Tensor(mul_35, unsqueeze_19);  mul_35 = unsqueeze_19 = None
        relu_2 = torch.ops.aten.relu.default(add_26);  add_26 = None
        convolution_5 = torch.ops.aten.convolution.default(relu_2, primals_32, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
        add_27 = torch.ops.aten.add.Tensor(primals_33, 1)
        var_mean_5 = torch.ops.aten.var_mean.correction(convolution_5, [0, 2, 3], correction = 0, keepdim = True)
        getitem_10 = var_mean_5[0]
        getitem_11 = var_mean_5[1];  var_mean_5 = None
        add_28 = torch.ops.aten.add.Tensor(getitem_10, 0.001)
        rsqrt_5 = torch.ops.aten.rsqrt.default(add_28);  add_28 = None
        sub_5 = torch.ops.aten.sub.Tensor(convolution_5, getitem_11)
        mul_36 = torch.ops.aten.mul.Tensor(sub_5, rsqrt_5);  sub_5 = None
        squeeze_15 = torch.ops.aten.squeeze.dims(getitem_11, [0, 2, 3]);  getitem_11 = None
        squeeze_16 = torch.ops.aten.squeeze.dims(rsqrt_5, [0, 2, 3]);  rsqrt_5 = None
        mul_37 = torch.ops.aten.mul.Tensor(squeeze_15, 0.01)
        mul_38 = torch.ops.aten.mul.Tensor(primals_34, 0.99)
        add_29 = torch.ops.aten.add.Tensor(mul_37, mul_38);  mul_37 = mul_38 = None
        squeeze_17 = torch.ops.aten.squeeze.dims(getitem_10, [0, 2, 3]);  getitem_10 = None
        mul_39 = torch.ops.aten.mul.Tensor(squeeze_17, 1.0001594642002871);  squeeze_17 = None
        mul_40 = torch.ops.aten.mul.Tensor(mul_39, 0.01);  mul_39 = None
        mul_41 = torch.ops.aten.mul.Tensor(primals_35, 0.99)
        add_30 = torch.ops.aten.add.Tensor(mul_40, mul_41);  mul_40 = mul_41 = None
        unsqueeze_20 = torch.ops.aten.unsqueeze.default(primals_36, -1)
        unsqueeze_21 = torch.ops.aten.unsqueeze.default(unsqueeze_20, -1);  unsqueeze_20 = None
        mul_42 = torch.ops.aten.mul.Tensor(mul_36, unsqueeze_21);  mul_36 = unsqueeze_21 = None
        unsqueeze_22 = torch.ops.aten.unsqueeze.default(primals_37, -1);  primals_37 = None
        unsqueeze_23 = torch.ops.aten.unsqueeze.default(unsqueeze_22, -1);  unsqueeze_22 = None
        add_31 = torch.ops.aten.add.Tensor(mul_42, unsqueeze_23);  mul_42 = unsqueeze_23 = None
        convolution_6 = torch.ops.aten.convolution.default(add_31, primals_38, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
        add_32 = torch.ops.aten.add.Tensor(primals_39, 1)
        var_mean_6 = torch.ops.aten.var_mean.correction(convolution_6, [0, 2, 3], correction = 0, keepdim = True)
        getitem_12 = var_mean_6[0]
        getitem_13 = var_mean_6[1];  var_mean_6 = None
        add_33 = torch.ops.aten.add.Tensor(getitem_12, 0.001)
        rsqrt_6 = torch.ops.aten.rsqrt.default(add_33);  add_33 = None
        sub_6 = torch.ops.aten.sub.Tensor(convolution_6, getitem_13)
        mul_43 = torch.ops.aten.mul.Tensor(sub_6, rsqrt_6);  sub_6 = None
        squeeze_18 = torch.ops.aten.squeeze.dims(getitem_13, [0, 2, 3]);  getitem_13 = None
        squeeze_19 = torch.ops.aten.squeeze.dims(rsqrt_6, [0, 2, 3]);  rsqrt_6 = None
        mul_44 = torch.ops.aten.mul.Tensor(squeeze_18, 0.01)
        mul_45 = torch.ops.aten.mul.Tensor(primals_40, 0.99)
        add_34 = torch.ops.aten.add.Tensor(mul_44, mul_45);  mul_44 = mul_45 = None
        squeeze_20 = torch.ops.aten.squeeze.dims(getitem_12, [0, 2, 3]);  getitem_12 = None
        mul_46 = torch.ops.aten.mul.Tensor(squeeze_20, 1.0001594642002871);  squeeze_20 = None
        mul_47 = torch.ops.aten.mul.Tensor(mul_46, 0.01);  mul_46 = None
        mul_48 = torch.ops.aten.mul.Tensor(primals_41, 0.99)
        add_35 = torch.ops.aten.add.Tensor(mul_47, mul_48);  mul_47 = mul_48 = None
        unsqueeze_24 = torch.ops.aten.unsqueeze.default(primals_42, -1)
        unsqueeze_25 = torch.ops.aten.unsqueeze.default(unsqueeze_24, -1);  unsqueeze_24 = None
        mul_49 = torch.ops.aten.mul.Tensor(mul_43, unsqueeze_25);  mul_43 = unsqueeze_25 = None
        unsqueeze_26 = torch.ops.aten.unsqueeze.default(primals_43, -1);  primals_43 = None
        unsqueeze_27 = torch.ops.aten.unsqueeze.default(unsqueeze_26, -1);  unsqueeze_26 = None
        add_36 = torch.ops.aten.add.Tensor(mul_49, unsqueeze_27);  mul_49 = unsqueeze_27 = None
        relu_3 = torch.ops.aten.relu.default(add_36);  add_36 = None
        convolution_7 = torch.ops.aten.convolution.default(relu_3, primals_44, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 72)
        add_37 = torch.ops.aten.add.Tensor(primals_45, 1)
        var_mean_7 = torch.ops.aten.var_mean.correction(convolution_7, [0, 2, 3], correction = 0, keepdim = True)
        getitem_14 = var_mean_7[0]
        getitem_15 = var_mean_7[1];  var_mean_7 = None
        add_38 = torch.ops.aten.add.Tensor(getitem_14, 0.001)
        rsqrt_7 = torch.ops.aten.rsqrt.default(add_38);  add_38 = None
        sub_7 = torch.ops.aten.sub.Tensor(convolution_7, getitem_15)
        mul_50 = torch.ops.aten.mul.Tensor(sub_7, rsqrt_7);  sub_7 = None
        squeeze_21 = torch.ops.aten.squeeze.dims(getitem_15, [0, 2, 3]);  getitem_15 = None
        squeeze_22 = torch.ops.aten.squeeze.dims(rsqrt_7, [0, 2, 3]);  rsqrt_7 = None
        mul_51 = torch.ops.aten.mul.Tensor(squeeze_21, 0.01)
        mul_52 = torch.ops.aten.mul.Tensor(primals_46, 0.99)
        add_39 = torch.ops.aten.add.Tensor(mul_51, mul_52);  mul_51 = mul_52 = None
        squeeze_23 = torch.ops.aten.squeeze.dims(getitem_14, [0, 2, 3]);  getitem_14 = None
        mul_53 = torch.ops.aten.mul.Tensor(squeeze_23, 1.0001594642002871);  squeeze_23 = None
        mul_54 = torch.ops.aten.mul.Tensor(mul_53, 0.01);  mul_53 = None
        mul_55 = torch.ops.aten.mul.Tensor(primals_47, 0.99)
        add_40 = torch.ops.aten.add.Tensor(mul_54, mul_55);  mul_54 = mul_55 = None
        unsqueeze_28 = torch.ops.aten.unsqueeze.default(primals_48, -1)
        unsqueeze_29 = torch.ops.aten.unsqueeze.default(unsqueeze_28, -1);  unsqueeze_28 = None
        mul_56 = torch.ops.aten.mul.Tensor(mul_50, unsqueeze_29);  mul_50 = unsqueeze_29 = None
        unsqueeze_30 = torch.ops.aten.unsqueeze.default(primals_49, -1);  primals_49 = None
        unsqueeze_31 = torch.ops.aten.unsqueeze.default(unsqueeze_30, -1);  unsqueeze_30 = None
        add_41 = torch.ops.aten.add.Tensor(mul_56, unsqueeze_31);  mul_56 = unsqueeze_31 = None
        relu_4 = torch.ops.aten.relu.default(add_41);  add_41 = None
        convolution_8 = torch.ops.aten.convolution.default(relu_4, primals_50, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
        add_42 = torch.ops.aten.add.Tensor(primals_51, 1)
        var_mean_8 = torch.ops.aten.var_mean.correction(convolution_8, [0, 2, 3], correction = 0, keepdim = True)
        getitem_16 = var_mean_8[0]
        getitem_17 = var_mean_8[1];  var_mean_8 = None
        add_43 = torch.ops.aten.add.Tensor(getitem_16, 0.001)
        rsqrt_8 = torch.ops.aten.rsqrt.default(add_43);  add_43 = None
        sub_8 = torch.ops.aten.sub.Tensor(convolution_8, getitem_17)
        mul_57 = torch.ops.aten.mul.Tensor(sub_8, rsqrt_8);  sub_8 = None
        squeeze_24 = torch.ops.aten.squeeze.dims(getitem_17, [0, 2, 3]);  getitem_17 = None
        squeeze_25 = torch.ops.aten.squeeze.dims(rsqrt_8, [0, 2, 3]);  rsqrt_8 = None
        mul_58 = torch.ops.aten.mul.Tensor(squeeze_24, 0.01)
        mul_59 = torch.ops.aten.mul.Tensor(primals_52, 0.99)
        add_44 = torch.ops.aten.add.Tensor(mul_58, mul_59);  mul_58 = mul_59 = None
        squeeze_26 = torch.ops.aten.squeeze.dims(getitem_16, [0, 2, 3]);  getitem_16 = None
        mul_60 = torch.ops.aten.mul.Tensor(squeeze_26, 1.0001594642002871);  squeeze_26 = None
        mul_61 = torch.ops.aten.mul.Tensor(mul_60, 0.01);  mul_60 = None
        mul_62 = torch.ops.aten.mul.Tensor(primals_53, 0.99)
        add_45 = torch.ops.aten.add.Tensor(mul_61, mul_62);  mul_61 = mul_62 = None
        unsqueeze_32 = torch.ops.aten.unsqueeze.default(primals_54, -1)
        unsqueeze_33 = torch.ops.aten.unsqueeze.default(unsqueeze_32, -1);  unsqueeze_32 = None
        mul_63 = torch.ops.aten.mul.Tensor(mul_57, unsqueeze_33);  mul_57 = unsqueeze_33 = None
        unsqueeze_34 = torch.ops.aten.unsqueeze.default(primals_55, -1);  primals_55 = None
        unsqueeze_35 = torch.ops.aten.unsqueeze.default(unsqueeze_34, -1);  unsqueeze_34 = None
        add_46 = torch.ops.aten.add.Tensor(mul_63, unsqueeze_35);  mul_63 = unsqueeze_35 = None
        add_47 = torch.ops.aten.add.Tensor(add_46, add_31);  add_46 = None
        convolution_9 = torch.ops.aten.convolution.default(add_47, primals_56, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
        add_48 = torch.ops.aten.add.Tensor(primals_57, 1)
        var_mean_9 = torch.ops.aten.var_mean.correction(convolution_9, [0, 2, 3], correction = 0, keepdim = True)
        getitem_18 = var_mean_9[0]
        getitem_19 = var_mean_9[1];  var_mean_9 = None
        add_49 = torch.ops.aten.add.Tensor(getitem_18, 0.001)
        rsqrt_9 = torch.ops.aten.rsqrt.default(add_49);  add_49 = None
        sub_9 = torch.ops.aten.sub.Tensor(convolution_9, getitem_19)
        mul_64 = torch.ops.aten.mul.Tensor(sub_9, rsqrt_9);  sub_9 = None
        squeeze_27 = torch.ops.aten.squeeze.dims(getitem_19, [0, 2, 3]);  getitem_19 = None
        squeeze_28 = torch.ops.aten.squeeze.dims(rsqrt_9, [0, 2, 3]);  rsqrt_9 = None
        mul_65 = torch.ops.aten.mul.Tensor(squeeze_27, 0.01)
        mul_66 = torch.ops.aten.mul.Tensor(primals_58, 0.99)
        add_50 = torch.ops.aten.add.Tensor(mul_65, mul_66);  mul_65 = mul_66 = None
        squeeze_29 = torch.ops.aten.squeeze.dims(getitem_18, [0, 2, 3]);  getitem_18 = None
        mul_67 = torch.ops.aten.mul.Tensor(squeeze_29, 1.0001594642002871);  squeeze_29 = None
        mul_68 = torch.ops.aten.mul.Tensor(mul_67, 0.01);  mul_67 = None
        mul_69 = torch.ops.aten.mul.Tensor(primals_59, 0.99)
        add_51 = torch.ops.aten.add.Tensor(mul_68, mul_69);  mul_68 = mul_69 = None
        unsqueeze_36 = torch.ops.aten.unsqueeze.default(primals_60, -1)
        unsqueeze_37 = torch.ops.aten.unsqueeze.default(unsqueeze_36, -1);  unsqueeze_36 = None
        mul_70 = torch.ops.aten.mul.Tensor(mul_64, unsqueeze_37);  mul_64 = unsqueeze_37 = None
        unsqueeze_38 = torch.ops.aten.unsqueeze.default(primals_61, -1);  primals_61 = None
        unsqueeze_39 = torch.ops.aten.unsqueeze.default(unsqueeze_38, -1);  unsqueeze_38 = None
        add_52 = torch.ops.aten.add.Tensor(mul_70, unsqueeze_39);  mul_70 = unsqueeze_39 = None
        relu_5 = torch.ops.aten.relu.default(add_52);  add_52 = None
        convolution_10 = torch.ops.aten.convolution.default(relu_5, primals_62, None, [2, 2], [2, 2], [1, 1], False, [0, 0], 72)
        add_53 = torch.ops.aten.add.Tensor(primals_63, 1)
        var_mean_10 = torch.ops.aten.var_mean.correction(convolution_10, [0, 2, 3], correction = 0, keepdim = True)
        getitem_20 = var_mean_10[0]
        getitem_21 = var_mean_10[1];  var_mean_10 = None
        add_54 = torch.ops.aten.add.Tensor(getitem_20, 0.001)
        rsqrt_10 = torch.ops.aten.rsqrt.default(add_54);  add_54 = None
        sub_10 = torch.ops.aten.sub.Tensor(convolution_10, getitem_21)
        mul_71 = torch.ops.aten.mul.Tensor(sub_10, rsqrt_10);  sub_10 = None
        squeeze_30 = torch.ops.aten.squeeze.dims(getitem_21, [0, 2, 3])
        mul_72 = torch.ops.aten.mul.Tensor(squeeze_30, 0.01);  squeeze_30 = None
        mul_73 = torch.ops.aten.mul.Tensor(primals_64, 0.99)
        add_55 = torch.ops.aten.add.Tensor(mul_72, mul_73);  mul_72 = mul_73 = None
        squeeze_32 = torch.ops.aten.squeeze.dims(getitem_20, [0, 2, 3]);  getitem_20 = None
        mul_74 = torch.ops.aten.mul.Tensor(squeeze_32, 1.0006381620931717);  squeeze_32 = None
        mul_75 = torch.ops.aten.mul.Tensor(mul_74, 0.01);  mul_74 = None
        mul_76 = torch.ops.aten.mul.Tensor(primals_65, 0.99)
        add_56 = torch.ops.aten.add.Tensor(mul_75, mul_76);  mul_75 = mul_76 = None
        unsqueeze_40 = torch.ops.aten.unsqueeze.default(primals_66, -1)
        unsqueeze_41 = torch.ops.aten.unsqueeze.default(unsqueeze_40, -1);  unsqueeze_40 = None
        mul_77 = torch.ops.aten.mul.Tensor(mul_71, unsqueeze_41);  mul_71 = unsqueeze_41 = None
        unsqueeze_42 = torch.ops.aten.unsqueeze.default(primals_67, -1)
        unsqueeze_43 = torch.ops.aten.unsqueeze.default(unsqueeze_42, -1);  unsqueeze_42 = None
        add_57 = torch.ops.aten.add.Tensor(mul_77, unsqueeze_43);  mul_77 = unsqueeze_43 = None
        relu_6 = torch.ops.aten.relu.default(add_57);  add_57 = None
        mean = torch.ops.aten.mean.dim(relu_6, [-1, -2], True)
        view = torch.ops.aten.view.default(mean, [2, 72]);  mean = None
        unsqueeze_44 = torch.ops.aten.unsqueeze.default(view, 1);  view = None
        view_1 = torch.ops.aten.view.default(primals_68, [24, 72])
        mul_78 = torch.ops.aten.mul.Tensor(unsqueeze_44, view_1);  view_1 = None
        sum_1 = torch.ops.aten.sum.dim_IntList(mul_78, [-1]);  mul_78 = None
        add_58 = torch.ops.aten.add.Tensor(sum_1, primals_69);  sum_1 = primals_69 = None
        unsqueeze_45 = torch.ops.aten.unsqueeze.default(add_58, 2);  add_58 = None
        unsqueeze_46 = torch.ops.aten.unsqueeze.default(unsqueeze_45, 3);  unsqueeze_45 = None
        relu_7 = torch.ops.aten.relu.default(unsqueeze_46);  unsqueeze_46 = None
        view_2 = torch.ops.aten.view.default(relu_7, [2, 24])
        unsqueeze_47 = torch.ops.aten.unsqueeze.default(view_2, 1);  view_2 = None
        view_3 = torch.ops.aten.view.default(primals_70, [72, 24])
        mul_79 = torch.ops.aten.mul.Tensor(unsqueeze_47, view_3);  unsqueeze_47 = view_3 = None
        sum_2 = torch.ops.aten.sum.dim_IntList(mul_79, [-1]);  mul_79 = None
        add_59 = torch.ops.aten.add.Tensor(sum_2, primals_71);  sum_2 = primals_71 = None
        unsqueeze_48 = torch.ops.aten.unsqueeze.default(add_59, 2);  add_59 = None
        unsqueeze_49 = torch.ops.aten.unsqueeze.default(unsqueeze_48, 3);  unsqueeze_48 = None
        add_60 = torch.ops.aten.add.Tensor(unsqueeze_49, 3)
        clamp_min_1 = torch.ops.aten.clamp_min.default(add_60, 0);  add_60 = None
        clamp_max_1 = torch.ops.aten.clamp_max.default(clamp_min_1, 6);  clamp_min_1 = None
        div_1 = torch.ops.aten.div.Tensor(clamp_max_1, 6);  clamp_max_1 = None
        mul_80 = torch.ops.aten.mul.Tensor(div_1, relu_6);  div_1 = relu_6 = None
        convolution_11 = torch.ops.aten.convolution.default(mul_80, primals_72, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
        add_61 = torch.ops.aten.add.Tensor(primals_73, 1)
        var_mean_11 = torch.ops.aten.var_mean.correction(convolution_11, [0, 2, 3], correction = 0, keepdim = True)
        getitem_22 = var_mean_11[0]
        getitem_23 = var_mean_11[1];  var_mean_11 = None
        add_62 = torch.ops.aten.add.Tensor(getitem_22, 0.001)
        rsqrt_11 = torch.ops.aten.rsqrt.default(add_62);  add_62 = None
        sub_11 = torch.ops.aten.sub.Tensor(convolution_11, getitem_23)
        mul_81 = torch.ops.aten.mul.Tensor(sub_11, rsqrt_11);  sub_11 = None
        squeeze_33 = torch.ops.aten.squeeze.dims(getitem_23, [0, 2, 3]);  getitem_23 = None
        squeeze_34 = torch.ops.aten.squeeze.dims(rsqrt_11, [0, 2, 3]);  rsqrt_11 = None
        mul_82 = torch.ops.aten.mul.Tensor(squeeze_33, 0.01)
        mul_83 = torch.ops.aten.mul.Tensor(primals_74, 0.99)
        add_63 = torch.ops.aten.add.Tensor(mul_82, mul_83);  mul_82 = mul_83 = None
        squeeze_35 = torch.ops.aten.squeeze.dims(getitem_22, [0, 2, 3]);  getitem_22 = None
        mul_84 = torch.ops.aten.mul.Tensor(squeeze_35, 1.0006381620931717);  squeeze_35 = None
        mul_85 = torch.ops.aten.mul.Tensor(mul_84, 0.01);  mul_84 = None
        mul_86 = torch.ops.aten.mul.Tensor(primals_75, 0.99)
        add_64 = torch.ops.aten.add.Tensor(mul_85, mul_86);  mul_85 = mul_86 = None
        unsqueeze_50 = torch.ops.aten.unsqueeze.default(primals_76, -1)
        unsqueeze_51 = torch.ops.aten.unsqueeze.default(unsqueeze_50, -1);  unsqueeze_50 = None
        mul_87 = torch.ops.aten.mul.Tensor(mul_81, unsqueeze_51);  mul_81 = unsqueeze_51 = None
        unsqueeze_52 = torch.ops.aten.unsqueeze.default(primals_77, -1);  primals_77 = None
        unsqueeze_53 = torch.ops.aten.unsqueeze.default(unsqueeze_52, -1);  unsqueeze_52 = None
        add_65 = torch.ops.aten.add.Tensor(mul_87, unsqueeze_53);  mul_87 = unsqueeze_53 = None
        convolution_12 = torch.ops.aten.convolution.default(add_65, primals_78, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
        add_66 = torch.ops.aten.add.Tensor(primals_79, 1)
        var_mean_12 = torch.ops.aten.var_mean.correction(convolution_12, [0, 2, 3], correction = 0, keepdim = True)
        getitem_24 = var_mean_12[0]
        getitem_25 = var_mean_12[1];  var_mean_12 = None
        add_67 = torch.ops.aten.add.Tensor(getitem_24, 0.001)
        rsqrt_12 = torch.ops.aten.rsqrt.default(add_67);  add_67 = None
        sub_12 = torch.ops.aten.sub.Tensor(convolution_12, getitem_25)
        mul_88 = torch.ops.aten.mul.Tensor(sub_12, rsqrt_12);  sub_12 = None
        squeeze_36 = torch.ops.aten.squeeze.dims(getitem_25, [0, 2, 3]);  getitem_25 = None
        squeeze_37 = torch.ops.aten.squeeze.dims(rsqrt_12, [0, 2, 3]);  rsqrt_12 = None
        mul_89 = torch.ops.aten.mul.Tensor(squeeze_36, 0.01)
        mul_90 = torch.ops.aten.mul.Tensor(primals_80, 0.99)
        add_68 = torch.ops.aten.add.Tensor(mul_89, mul_90);  mul_89 = mul_90 = None
        squeeze_38 = torch.ops.aten.squeeze.dims(getitem_24, [0, 2, 3]);  getitem_24 = None
        mul_91 = torch.ops.aten.mul.Tensor(squeeze_38, 1.0006381620931717);  squeeze_38 = None
        mul_92 = torch.ops.aten.mul.Tensor(mul_91, 0.01);  mul_91 = None
        mul_93 = torch.ops.aten.mul.Tensor(primals_81, 0.99)
        add_69 = torch.ops.aten.add.Tensor(mul_92, mul_93);  mul_92 = mul_93 = None
        unsqueeze_54 = torch.ops.aten.unsqueeze.default(primals_82, -1)
        unsqueeze_55 = torch.ops.aten.unsqueeze.default(unsqueeze_54, -1);  unsqueeze_54 = None
        mul_94 = torch.ops.aten.mul.Tensor(mul_88, unsqueeze_55);  mul_88 = unsqueeze_55 = None
        unsqueeze_56 = torch.ops.aten.unsqueeze.default(primals_83, -1);  primals_83 = None
        unsqueeze_57 = torch.ops.aten.unsqueeze.default(unsqueeze_56, -1);  unsqueeze_56 = None
        add_70 = torch.ops.aten.add.Tensor(mul_94, unsqueeze_57);  mul_94 = unsqueeze_57 = None
        relu_8 = torch.ops.aten.relu.default(add_70);  add_70 = None
        convolution_13 = torch.ops.aten.convolution.default(relu_8, primals_84, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 120)
        add_71 = torch.ops.aten.add.Tensor(primals_85, 1)
        var_mean_13 = torch.ops.aten.var_mean.correction(convolution_13, [0, 2, 3], correction = 0, keepdim = True)
        getitem_26 = var_mean_13[0]
        getitem_27 = var_mean_13[1];  var_mean_13 = None
        add_72 = torch.ops.aten.add.Tensor(getitem_26, 0.001)
        rsqrt_13 = torch.ops.aten.rsqrt.default(add_72);  add_72 = None
        sub_13 = torch.ops.aten.sub.Tensor(convolution_13, getitem_27)
        mul_95 = torch.ops.aten.mul.Tensor(sub_13, rsqrt_13);  sub_13 = None
        squeeze_39 = torch.ops.aten.squeeze.dims(getitem_27, [0, 2, 3])
        mul_96 = torch.ops.aten.mul.Tensor(squeeze_39, 0.01);  squeeze_39 = None
        mul_97 = torch.ops.aten.mul.Tensor(primals_86, 0.99)
        add_73 = torch.ops.aten.add.Tensor(mul_96, mul_97);  mul_96 = mul_97 = None
        squeeze_41 = torch.ops.aten.squeeze.dims(getitem_26, [0, 2, 3]);  getitem_26 = None
        mul_98 = torch.ops.aten.mul.Tensor(squeeze_41, 1.0006381620931717);  squeeze_41 = None
        mul_99 = torch.ops.aten.mul.Tensor(mul_98, 0.01);  mul_98 = None
        mul_100 = torch.ops.aten.mul.Tensor(primals_87, 0.99)
        add_74 = torch.ops.aten.add.Tensor(mul_99, mul_100);  mul_99 = mul_100 = None
        unsqueeze_58 = torch.ops.aten.unsqueeze.default(primals_88, -1)
        unsqueeze_59 = torch.ops.aten.unsqueeze.default(unsqueeze_58, -1);  unsqueeze_58 = None
        mul_101 = torch.ops.aten.mul.Tensor(mul_95, unsqueeze_59);  mul_95 = unsqueeze_59 = None
        unsqueeze_60 = torch.ops.aten.unsqueeze.default(primals_89, -1)
        unsqueeze_61 = torch.ops.aten.unsqueeze.default(unsqueeze_60, -1);  unsqueeze_60 = None
        add_75 = torch.ops.aten.add.Tensor(mul_101, unsqueeze_61);  mul_101 = unsqueeze_61 = None
        relu_9 = torch.ops.aten.relu.default(add_75);  add_75 = None
        mean_1 = torch.ops.aten.mean.dim(relu_9, [-1, -2], True)
        view_4 = torch.ops.aten.view.default(mean_1, [2, 120]);  mean_1 = None
        unsqueeze_62 = torch.ops.aten.unsqueeze.default(view_4, 1);  view_4 = None
        view_5 = torch.ops.aten.view.default(primals_90, [32, 120])
        mul_102 = torch.ops.aten.mul.Tensor(unsqueeze_62, view_5);  view_5 = None
        sum_3 = torch.ops.aten.sum.dim_IntList(mul_102, [-1]);  mul_102 = None
        add_76 = torch.ops.aten.add.Tensor(sum_3, primals_91);  sum_3 = primals_91 = None
        unsqueeze_63 = torch.ops.aten.unsqueeze.default(add_76, 2);  add_76 = None
        unsqueeze_64 = torch.ops.aten.unsqueeze.default(unsqueeze_63, 3);  unsqueeze_63 = None
        relu_10 = torch.ops.aten.relu.default(unsqueeze_64);  unsqueeze_64 = None
        view_6 = torch.ops.aten.view.default(relu_10, [2, 32])
        unsqueeze_65 = torch.ops.aten.unsqueeze.default(view_6, 1);  view_6 = None
        view_7 = torch.ops.aten.view.default(primals_92, [120, 32])
        mul_103 = torch.ops.aten.mul.Tensor(unsqueeze_65, view_7);  unsqueeze_65 = view_7 = None
        sum_4 = torch.ops.aten.sum.dim_IntList(mul_103, [-1]);  mul_103 = None
        add_77 = torch.ops.aten.add.Tensor(sum_4, primals_93);  sum_4 = primals_93 = None
        unsqueeze_66 = torch.ops.aten.unsqueeze.default(add_77, 2);  add_77 = None
        unsqueeze_67 = torch.ops.aten.unsqueeze.default(unsqueeze_66, 3);  unsqueeze_66 = None
        add_78 = torch.ops.aten.add.Tensor(unsqueeze_67, 3)
        clamp_min_2 = torch.ops.aten.clamp_min.default(add_78, 0);  add_78 = None
        clamp_max_2 = torch.ops.aten.clamp_max.default(clamp_min_2, 6);  clamp_min_2 = None
        div_2 = torch.ops.aten.div.Tensor(clamp_max_2, 6);  clamp_max_2 = None
        mul_104 = torch.ops.aten.mul.Tensor(div_2, relu_9);  div_2 = relu_9 = None
        convolution_14 = torch.ops.aten.convolution.default(mul_104, primals_94, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
        add_79 = torch.ops.aten.add.Tensor(primals_95, 1)
        var_mean_14 = torch.ops.aten.var_mean.correction(convolution_14, [0, 2, 3], correction = 0, keepdim = True)
        getitem_28 = var_mean_14[0]
        getitem_29 = var_mean_14[1];  var_mean_14 = None
        add_80 = torch.ops.aten.add.Tensor(getitem_28, 0.001)
        rsqrt_14 = torch.ops.aten.rsqrt.default(add_80);  add_80 = None
        sub_14 = torch.ops.aten.sub.Tensor(convolution_14, getitem_29)
        mul_105 = torch.ops.aten.mul.Tensor(sub_14, rsqrt_14);  sub_14 = None
        squeeze_42 = torch.ops.aten.squeeze.dims(getitem_29, [0, 2, 3]);  getitem_29 = None
        squeeze_43 = torch.ops.aten.squeeze.dims(rsqrt_14, [0, 2, 3]);  rsqrt_14 = None
        mul_106 = torch.ops.aten.mul.Tensor(squeeze_42, 0.01)
        mul_107 = torch.ops.aten.mul.Tensor(primals_96, 0.99)
        add_81 = torch.ops.aten.add.Tensor(mul_106, mul_107);  mul_106 = mul_107 = None
        squeeze_44 = torch.ops.aten.squeeze.dims(getitem_28, [0, 2, 3]);  getitem_28 = None
        mul_108 = torch.ops.aten.mul.Tensor(squeeze_44, 1.0006381620931717);  squeeze_44 = None
        mul_109 = torch.ops.aten.mul.Tensor(mul_108, 0.01);  mul_108 = None
        mul_110 = torch.ops.aten.mul.Tensor(primals_97, 0.99)
        add_82 = torch.ops.aten.add.Tensor(mul_109, mul_110);  mul_109 = mul_110 = None
        unsqueeze_68 = torch.ops.aten.unsqueeze.default(primals_98, -1)
        unsqueeze_69 = torch.ops.aten.unsqueeze.default(unsqueeze_68, -1);  unsqueeze_68 = None
        mul_111 = torch.ops.aten.mul.Tensor(mul_105, unsqueeze_69);  mul_105 = unsqueeze_69 = None
        unsqueeze_70 = torch.ops.aten.unsqueeze.default(primals_99, -1);  primals_99 = None
        unsqueeze_71 = torch.ops.aten.unsqueeze.default(unsqueeze_70, -1);  unsqueeze_70 = None
        add_83 = torch.ops.aten.add.Tensor(mul_111, unsqueeze_71);  mul_111 = unsqueeze_71 = None
        add_84 = torch.ops.aten.add.Tensor(add_83, add_65);  add_83 = None
        convolution_15 = torch.ops.aten.convolution.default(add_84, primals_100, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
        add_85 = torch.ops.aten.add.Tensor(primals_101, 1)
        var_mean_15 = torch.ops.aten.var_mean.correction(convolution_15, [0, 2, 3], correction = 0, keepdim = True)
        getitem_30 = var_mean_15[0]
        getitem_31 = var_mean_15[1];  var_mean_15 = None
        add_86 = torch.ops.aten.add.Tensor(getitem_30, 0.001)
        rsqrt_15 = torch.ops.aten.rsqrt.default(add_86);  add_86 = None
        sub_15 = torch.ops.aten.sub.Tensor(convolution_15, getitem_31)
        mul_112 = torch.ops.aten.mul.Tensor(sub_15, rsqrt_15);  sub_15 = None
        squeeze_45 = torch.ops.aten.squeeze.dims(getitem_31, [0, 2, 3]);  getitem_31 = None
        squeeze_46 = torch.ops.aten.squeeze.dims(rsqrt_15, [0, 2, 3]);  rsqrt_15 = None
        mul_113 = torch.ops.aten.mul.Tensor(squeeze_45, 0.01)
        mul_114 = torch.ops.aten.mul.Tensor(primals_102, 0.99)
        add_87 = torch.ops.aten.add.Tensor(mul_113, mul_114);  mul_113 = mul_114 = None
        squeeze_47 = torch.ops.aten.squeeze.dims(getitem_30, [0, 2, 3]);  getitem_30 = None
        mul_115 = torch.ops.aten.mul.Tensor(squeeze_47, 1.0006381620931717);  squeeze_47 = None
        mul_116 = torch.ops.aten.mul.Tensor(mul_115, 0.01);  mul_115 = None
        mul_117 = torch.ops.aten.mul.Tensor(primals_103, 0.99)
        add_88 = torch.ops.aten.add.Tensor(mul_116, mul_117);  mul_116 = mul_117 = None
        unsqueeze_72 = torch.ops.aten.unsqueeze.default(primals_104, -1)
        unsqueeze_73 = torch.ops.aten.unsqueeze.default(unsqueeze_72, -1);  unsqueeze_72 = None
        mul_118 = torch.ops.aten.mul.Tensor(mul_112, unsqueeze_73);  mul_112 = unsqueeze_73 = None
        unsqueeze_74 = torch.ops.aten.unsqueeze.default(primals_105, -1);  primals_105 = None
        unsqueeze_75 = torch.ops.aten.unsqueeze.default(unsqueeze_74, -1);  unsqueeze_74 = None
        add_89 = torch.ops.aten.add.Tensor(mul_118, unsqueeze_75);  mul_118 = unsqueeze_75 = None
        relu_11 = torch.ops.aten.relu.default(add_89);  add_89 = None
        convolution_16 = torch.ops.aten.convolution.default(relu_11, primals_106, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 120)
        add_90 = torch.ops.aten.add.Tensor(primals_107, 1)
        var_mean_16 = torch.ops.aten.var_mean.correction(convolution_16, [0, 2, 3], correction = 0, keepdim = True)
        getitem_32 = var_mean_16[0]
        getitem_33 = var_mean_16[1];  var_mean_16 = None
        add_91 = torch.ops.aten.add.Tensor(getitem_32, 0.001)
        rsqrt_16 = torch.ops.aten.rsqrt.default(add_91);  add_91 = None
        sub_16 = torch.ops.aten.sub.Tensor(convolution_16, getitem_33)
        mul_119 = torch.ops.aten.mul.Tensor(sub_16, rsqrt_16);  sub_16 = None
        squeeze_48 = torch.ops.aten.squeeze.dims(getitem_33, [0, 2, 3])
        mul_120 = torch.ops.aten.mul.Tensor(squeeze_48, 0.01);  squeeze_48 = None
        mul_121 = torch.ops.aten.mul.Tensor(primals_108, 0.99)
        add_92 = torch.ops.aten.add.Tensor(mul_120, mul_121);  mul_120 = mul_121 = None
        squeeze_50 = torch.ops.aten.squeeze.dims(getitem_32, [0, 2, 3]);  getitem_32 = None
        mul_122 = torch.ops.aten.mul.Tensor(squeeze_50, 1.0006381620931717);  squeeze_50 = None
        mul_123 = torch.ops.aten.mul.Tensor(mul_122, 0.01);  mul_122 = None
        mul_124 = torch.ops.aten.mul.Tensor(primals_109, 0.99)
        add_93 = torch.ops.aten.add.Tensor(mul_123, mul_124);  mul_123 = mul_124 = None
        unsqueeze_76 = torch.ops.aten.unsqueeze.default(primals_110, -1)
        unsqueeze_77 = torch.ops.aten.unsqueeze.default(unsqueeze_76, -1);  unsqueeze_76 = None
        mul_125 = torch.ops.aten.mul.Tensor(mul_119, unsqueeze_77);  mul_119 = unsqueeze_77 = None
        unsqueeze_78 = torch.ops.aten.unsqueeze.default(primals_111, -1)
        unsqueeze_79 = torch.ops.aten.unsqueeze.default(unsqueeze_78, -1);  unsqueeze_78 = None
        add_94 = torch.ops.aten.add.Tensor(mul_125, unsqueeze_79);  mul_125 = unsqueeze_79 = None
        relu_12 = torch.ops.aten.relu.default(add_94);  add_94 = None
        mean_2 = torch.ops.aten.mean.dim(relu_12, [-1, -2], True)
        view_8 = torch.ops.aten.view.default(mean_2, [2, 120]);  mean_2 = None
        unsqueeze_80 = torch.ops.aten.unsqueeze.default(view_8, 1);  view_8 = None
        view_9 = torch.ops.aten.view.default(primals_112, [32, 120])
        mul_126 = torch.ops.aten.mul.Tensor(unsqueeze_80, view_9);  view_9 = None
        sum_5 = torch.ops.aten.sum.dim_IntList(mul_126, [-1]);  mul_126 = None
        add_95 = torch.ops.aten.add.Tensor(sum_5, primals_113);  sum_5 = primals_113 = None
        unsqueeze_81 = torch.ops.aten.unsqueeze.default(add_95, 2);  add_95 = None
        unsqueeze_82 = torch.ops.aten.unsqueeze.default(unsqueeze_81, 3);  unsqueeze_81 = None
        relu_13 = torch.ops.aten.relu.default(unsqueeze_82);  unsqueeze_82 = None
        view_10 = torch.ops.aten.view.default(relu_13, [2, 32])
        unsqueeze_83 = torch.ops.aten.unsqueeze.default(view_10, 1);  view_10 = None
        view_11 = torch.ops.aten.view.default(primals_114, [120, 32])
        mul_127 = torch.ops.aten.mul.Tensor(unsqueeze_83, view_11);  unsqueeze_83 = view_11 = None
        sum_6 = torch.ops.aten.sum.dim_IntList(mul_127, [-1]);  mul_127 = None
        add_96 = torch.ops.aten.add.Tensor(sum_6, primals_115);  sum_6 = primals_115 = None
        unsqueeze_84 = torch.ops.aten.unsqueeze.default(add_96, 2);  add_96 = None
        unsqueeze_85 = torch.ops.aten.unsqueeze.default(unsqueeze_84, 3);  unsqueeze_84 = None
        add_97 = torch.ops.aten.add.Tensor(unsqueeze_85, 3)
        clamp_min_3 = torch.ops.aten.clamp_min.default(add_97, 0);  add_97 = None
        clamp_max_3 = torch.ops.aten.clamp_max.default(clamp_min_3, 6);  clamp_min_3 = None
        div_3 = torch.ops.aten.div.Tensor(clamp_max_3, 6);  clamp_max_3 = None
        mul_128 = torch.ops.aten.mul.Tensor(div_3, relu_12);  div_3 = relu_12 = None
        convolution_17 = torch.ops.aten.convolution.default(mul_128, primals_116, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
        add_98 = torch.ops.aten.add.Tensor(primals_117, 1)
        var_mean_17 = torch.ops.aten.var_mean.correction(convolution_17, [0, 2, 3], correction = 0, keepdim = True)
        getitem_34 = var_mean_17[0]
        getitem_35 = var_mean_17[1];  var_mean_17 = None
        add_99 = torch.ops.aten.add.Tensor(getitem_34, 0.001)
        rsqrt_17 = torch.ops.aten.rsqrt.default(add_99);  add_99 = None
        sub_17 = torch.ops.aten.sub.Tensor(convolution_17, getitem_35)
        mul_129 = torch.ops.aten.mul.Tensor(sub_17, rsqrt_17);  sub_17 = None
        squeeze_51 = torch.ops.aten.squeeze.dims(getitem_35, [0, 2, 3]);  getitem_35 = None
        squeeze_52 = torch.ops.aten.squeeze.dims(rsqrt_17, [0, 2, 3]);  rsqrt_17 = None
        mul_130 = torch.ops.aten.mul.Tensor(squeeze_51, 0.01)
        mul_131 = torch.ops.aten.mul.Tensor(primals_118, 0.99)
        add_100 = torch.ops.aten.add.Tensor(mul_130, mul_131);  mul_130 = mul_131 = None
        squeeze_53 = torch.ops.aten.squeeze.dims(getitem_34, [0, 2, 3]);  getitem_34 = None
        mul_132 = torch.ops.aten.mul.Tensor(squeeze_53, 1.0006381620931717);  squeeze_53 = None
        mul_133 = torch.ops.aten.mul.Tensor(mul_132, 0.01);  mul_132 = None
        mul_134 = torch.ops.aten.mul.Tensor(primals_119, 0.99)
        add_101 = torch.ops.aten.add.Tensor(mul_133, mul_134);  mul_133 = mul_134 = None
        unsqueeze_86 = torch.ops.aten.unsqueeze.default(primals_120, -1)
        unsqueeze_87 = torch.ops.aten.unsqueeze.default(unsqueeze_86, -1);  unsqueeze_86 = None
        mul_135 = torch.ops.aten.mul.Tensor(mul_129, unsqueeze_87);  mul_129 = unsqueeze_87 = None
        unsqueeze_88 = torch.ops.aten.unsqueeze.default(primals_121, -1);  primals_121 = None
        unsqueeze_89 = torch.ops.aten.unsqueeze.default(unsqueeze_88, -1);  unsqueeze_88 = None
        add_102 = torch.ops.aten.add.Tensor(mul_135, unsqueeze_89);  mul_135 = unsqueeze_89 = None
        add_103 = torch.ops.aten.add.Tensor(add_102, add_84);  add_102 = None
        convolution_18 = torch.ops.aten.convolution.default(add_103, primals_122, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
        add_104 = torch.ops.aten.add.Tensor(primals_123, 1)
        var_mean_18 = torch.ops.aten.var_mean.correction(convolution_18, [0, 2, 3], correction = 0, keepdim = True)
        getitem_36 = var_mean_18[0]
        getitem_37 = var_mean_18[1];  var_mean_18 = None
        add_105 = torch.ops.aten.add.Tensor(getitem_36, 0.001)
        rsqrt_18 = torch.ops.aten.rsqrt.default(add_105);  add_105 = None
        sub_18 = torch.ops.aten.sub.Tensor(convolution_18, getitem_37)
        mul_136 = torch.ops.aten.mul.Tensor(sub_18, rsqrt_18);  sub_18 = None
        squeeze_54 = torch.ops.aten.squeeze.dims(getitem_37, [0, 2, 3])
        mul_137 = torch.ops.aten.mul.Tensor(squeeze_54, 0.01);  squeeze_54 = None
        mul_138 = torch.ops.aten.mul.Tensor(primals_124, 0.99)
        add_106 = torch.ops.aten.add.Tensor(mul_137, mul_138);  mul_137 = mul_138 = None
        squeeze_56 = torch.ops.aten.squeeze.dims(getitem_36, [0, 2, 3]);  getitem_36 = None
        mul_139 = torch.ops.aten.mul.Tensor(squeeze_56, 1.0006381620931717);  squeeze_56 = None
        mul_140 = torch.ops.aten.mul.Tensor(mul_139, 0.01);  mul_139 = None
        mul_141 = torch.ops.aten.mul.Tensor(primals_125, 0.99)
        add_107 = torch.ops.aten.add.Tensor(mul_140, mul_141);  mul_140 = mul_141 = None
        unsqueeze_90 = torch.ops.aten.unsqueeze.default(primals_126, -1)
        unsqueeze_91 = torch.ops.aten.unsqueeze.default(unsqueeze_90, -1);  unsqueeze_90 = None
        mul_142 = torch.ops.aten.mul.Tensor(mul_136, unsqueeze_91);  mul_136 = unsqueeze_91 = None
        unsqueeze_92 = torch.ops.aten.unsqueeze.default(primals_127, -1)
        unsqueeze_93 = torch.ops.aten.unsqueeze.default(unsqueeze_92, -1);  unsqueeze_92 = None
        add_108 = torch.ops.aten.add.Tensor(mul_142, unsqueeze_93);  mul_142 = unsqueeze_93 = None
        add_109 = torch.ops.aten.add.Tensor(add_108, 3)
        clamp_min_4 = torch.ops.aten.clamp_min.default(add_109, 0);  add_109 = None
        clamp_max_4 = torch.ops.aten.clamp_max.default(clamp_min_4, 6);  clamp_min_4 = None
        mul_143 = torch.ops.aten.mul.Tensor(add_108, clamp_max_4);  add_108 = clamp_max_4 = None
        div_4 = torch.ops.aten.div.Tensor(mul_143, 6);  mul_143 = None
        convolution_19 = torch.ops.aten.convolution.default(div_4, primals_128, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 240)
        add_110 = torch.ops.aten.add.Tensor(primals_129, 1)
        var_mean_19 = torch.ops.aten.var_mean.correction(convolution_19, [0, 2, 3], correction = 0, keepdim = True)
        getitem_38 = var_mean_19[0]
        getitem_39 = var_mean_19[1];  var_mean_19 = None
        add_111 = torch.ops.aten.add.Tensor(getitem_38, 0.001)
        rsqrt_19 = torch.ops.aten.rsqrt.default(add_111);  add_111 = None
        sub_19 = torch.ops.aten.sub.Tensor(convolution_19, getitem_39)
        mul_144 = torch.ops.aten.mul.Tensor(sub_19, rsqrt_19);  sub_19 = None
        squeeze_57 = torch.ops.aten.squeeze.dims(getitem_39, [0, 2, 3])
        mul_145 = torch.ops.aten.mul.Tensor(squeeze_57, 0.01);  squeeze_57 = None
        mul_146 = torch.ops.aten.mul.Tensor(primals_130, 0.99)
        add_112 = torch.ops.aten.add.Tensor(mul_145, mul_146);  mul_145 = mul_146 = None
        squeeze_59 = torch.ops.aten.squeeze.dims(getitem_38, [0, 2, 3]);  getitem_38 = None
        mul_147 = torch.ops.aten.mul.Tensor(squeeze_59, 1.0025575447570332);  squeeze_59 = None
        mul_148 = torch.ops.aten.mul.Tensor(mul_147, 0.01);  mul_147 = None
        mul_149 = torch.ops.aten.mul.Tensor(primals_131, 0.99)
        add_113 = torch.ops.aten.add.Tensor(mul_148, mul_149);  mul_148 = mul_149 = None
        unsqueeze_94 = torch.ops.aten.unsqueeze.default(primals_132, -1)
        unsqueeze_95 = torch.ops.aten.unsqueeze.default(unsqueeze_94, -1);  unsqueeze_94 = None
        mul_150 = torch.ops.aten.mul.Tensor(mul_144, unsqueeze_95);  mul_144 = unsqueeze_95 = None
        unsqueeze_96 = torch.ops.aten.unsqueeze.default(primals_133, -1)
        unsqueeze_97 = torch.ops.aten.unsqueeze.default(unsqueeze_96, -1);  unsqueeze_96 = None
        add_114 = torch.ops.aten.add.Tensor(mul_150, unsqueeze_97);  mul_150 = unsqueeze_97 = None
        add_115 = torch.ops.aten.add.Tensor(add_114, 3)
        clamp_min_5 = torch.ops.aten.clamp_min.default(add_115, 0);  add_115 = None
        clamp_max_5 = torch.ops.aten.clamp_max.default(clamp_min_5, 6);  clamp_min_5 = None
        mul_151 = torch.ops.aten.mul.Tensor(add_114, clamp_max_5);  add_114 = clamp_max_5 = None
        div_5 = torch.ops.aten.div.Tensor(mul_151, 6);  mul_151 = None
        convolution_20 = torch.ops.aten.convolution.default(div_5, primals_134, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
        add_116 = torch.ops.aten.add.Tensor(primals_135, 1)
        var_mean_20 = torch.ops.aten.var_mean.correction(convolution_20, [0, 2, 3], correction = 0, keepdim = True)
        getitem_40 = var_mean_20[0]
        getitem_41 = var_mean_20[1];  var_mean_20 = None
        add_117 = torch.ops.aten.add.Tensor(getitem_40, 0.001)
        rsqrt_20 = torch.ops.aten.rsqrt.default(add_117);  add_117 = None
        sub_20 = torch.ops.aten.sub.Tensor(convolution_20, getitem_41)
        mul_152 = torch.ops.aten.mul.Tensor(sub_20, rsqrt_20);  sub_20 = None
        squeeze_60 = torch.ops.aten.squeeze.dims(getitem_41, [0, 2, 3]);  getitem_41 = None
        squeeze_61 = torch.ops.aten.squeeze.dims(rsqrt_20, [0, 2, 3]);  rsqrt_20 = None
        mul_153 = torch.ops.aten.mul.Tensor(squeeze_60, 0.01)
        mul_154 = torch.ops.aten.mul.Tensor(primals_136, 0.99)
        add_118 = torch.ops.aten.add.Tensor(mul_153, mul_154);  mul_153 = mul_154 = None
        squeeze_62 = torch.ops.aten.squeeze.dims(getitem_40, [0, 2, 3]);  getitem_40 = None
        mul_155 = torch.ops.aten.mul.Tensor(squeeze_62, 1.0025575447570332);  squeeze_62 = None
        mul_156 = torch.ops.aten.mul.Tensor(mul_155, 0.01);  mul_155 = None
        mul_157 = torch.ops.aten.mul.Tensor(primals_137, 0.99)
        add_119 = torch.ops.aten.add.Tensor(mul_156, mul_157);  mul_156 = mul_157 = None
        unsqueeze_98 = torch.ops.aten.unsqueeze.default(primals_138, -1)
        unsqueeze_99 = torch.ops.aten.unsqueeze.default(unsqueeze_98, -1);  unsqueeze_98 = None
        mul_158 = torch.ops.aten.mul.Tensor(mul_152, unsqueeze_99);  mul_152 = unsqueeze_99 = None
        unsqueeze_100 = torch.ops.aten.unsqueeze.default(primals_139, -1);  primals_139 = None
        unsqueeze_101 = torch.ops.aten.unsqueeze.default(unsqueeze_100, -1);  unsqueeze_100 = None
        add_120 = torch.ops.aten.add.Tensor(mul_158, unsqueeze_101);  mul_158 = unsqueeze_101 = None
        convolution_21 = torch.ops.aten.convolution.default(add_120, primals_140, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
        add_121 = torch.ops.aten.add.Tensor(primals_141, 1)
        var_mean_21 = torch.ops.aten.var_mean.correction(convolution_21, [0, 2, 3], correction = 0, keepdim = True)
        getitem_42 = var_mean_21[0]
        getitem_43 = var_mean_21[1];  var_mean_21 = None
        add_122 = torch.ops.aten.add.Tensor(getitem_42, 0.001)
        rsqrt_21 = torch.ops.aten.rsqrt.default(add_122);  add_122 = None
        sub_21 = torch.ops.aten.sub.Tensor(convolution_21, getitem_43)
        mul_159 = torch.ops.aten.mul.Tensor(sub_21, rsqrt_21);  sub_21 = None
        squeeze_63 = torch.ops.aten.squeeze.dims(getitem_43, [0, 2, 3])
        mul_160 = torch.ops.aten.mul.Tensor(squeeze_63, 0.01);  squeeze_63 = None
        mul_161 = torch.ops.aten.mul.Tensor(primals_142, 0.99)
        add_123 = torch.ops.aten.add.Tensor(mul_160, mul_161);  mul_160 = mul_161 = None
        squeeze_65 = torch.ops.aten.squeeze.dims(getitem_42, [0, 2, 3]);  getitem_42 = None
        mul_162 = torch.ops.aten.mul.Tensor(squeeze_65, 1.0025575447570332);  squeeze_65 = None
        mul_163 = torch.ops.aten.mul.Tensor(mul_162, 0.01);  mul_162 = None
        mul_164 = torch.ops.aten.mul.Tensor(primals_143, 0.99)
        add_124 = torch.ops.aten.add.Tensor(mul_163, mul_164);  mul_163 = mul_164 = None
        unsqueeze_102 = torch.ops.aten.unsqueeze.default(primals_144, -1)
        unsqueeze_103 = torch.ops.aten.unsqueeze.default(unsqueeze_102, -1);  unsqueeze_102 = None
        mul_165 = torch.ops.aten.mul.Tensor(mul_159, unsqueeze_103);  mul_159 = unsqueeze_103 = None
        unsqueeze_104 = torch.ops.aten.unsqueeze.default(primals_145, -1)
        unsqueeze_105 = torch.ops.aten.unsqueeze.default(unsqueeze_104, -1);  unsqueeze_104 = None
        add_125 = torch.ops.aten.add.Tensor(mul_165, unsqueeze_105);  mul_165 = unsqueeze_105 = None
        add_126 = torch.ops.aten.add.Tensor(add_125, 3)
        clamp_min_6 = torch.ops.aten.clamp_min.default(add_126, 0);  add_126 = None
        clamp_max_6 = torch.ops.aten.clamp_max.default(clamp_min_6, 6);  clamp_min_6 = None
        mul_166 = torch.ops.aten.mul.Tensor(add_125, clamp_max_6);  add_125 = clamp_max_6 = None
        div_6 = torch.ops.aten.div.Tensor(mul_166, 6);  mul_166 = None
        convolution_22 = torch.ops.aten.convolution.default(div_6, primals_146, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 200)
        add_127 = torch.ops.aten.add.Tensor(primals_147, 1)
        var_mean_22 = torch.ops.aten.var_mean.correction(convolution_22, [0, 2, 3], correction = 0, keepdim = True)
        getitem_44 = var_mean_22[0]
        getitem_45 = var_mean_22[1];  var_mean_22 = None
        add_128 = torch.ops.aten.add.Tensor(getitem_44, 0.001)
        rsqrt_22 = torch.ops.aten.rsqrt.default(add_128);  add_128 = None
        sub_22 = torch.ops.aten.sub.Tensor(convolution_22, getitem_45)
        mul_167 = torch.ops.aten.mul.Tensor(sub_22, rsqrt_22);  sub_22 = None
        squeeze_66 = torch.ops.aten.squeeze.dims(getitem_45, [0, 2, 3])
        mul_168 = torch.ops.aten.mul.Tensor(squeeze_66, 0.01);  squeeze_66 = None
        mul_169 = torch.ops.aten.mul.Tensor(primals_148, 0.99)
        add_129 = torch.ops.aten.add.Tensor(mul_168, mul_169);  mul_168 = mul_169 = None
        squeeze_68 = torch.ops.aten.squeeze.dims(getitem_44, [0, 2, 3]);  getitem_44 = None
        mul_170 = torch.ops.aten.mul.Tensor(squeeze_68, 1.0025575447570332);  squeeze_68 = None
        mul_171 = torch.ops.aten.mul.Tensor(mul_170, 0.01);  mul_170 = None
        mul_172 = torch.ops.aten.mul.Tensor(primals_149, 0.99)
        add_130 = torch.ops.aten.add.Tensor(mul_171, mul_172);  mul_171 = mul_172 = None
        unsqueeze_106 = torch.ops.aten.unsqueeze.default(primals_150, -1)
        unsqueeze_107 = torch.ops.aten.unsqueeze.default(unsqueeze_106, -1);  unsqueeze_106 = None
        mul_173 = torch.ops.aten.mul.Tensor(mul_167, unsqueeze_107);  mul_167 = unsqueeze_107 = None
        unsqueeze_108 = torch.ops.aten.unsqueeze.default(primals_151, -1)
        unsqueeze_109 = torch.ops.aten.unsqueeze.default(unsqueeze_108, -1);  unsqueeze_108 = None
        add_131 = torch.ops.aten.add.Tensor(mul_173, unsqueeze_109);  mul_173 = unsqueeze_109 = None
        add_132 = torch.ops.aten.add.Tensor(add_131, 3)
        clamp_min_7 = torch.ops.aten.clamp_min.default(add_132, 0);  add_132 = None
        clamp_max_7 = torch.ops.aten.clamp_max.default(clamp_min_7, 6);  clamp_min_7 = None
        mul_174 = torch.ops.aten.mul.Tensor(add_131, clamp_max_7);  add_131 = clamp_max_7 = None
        div_7 = torch.ops.aten.div.Tensor(mul_174, 6);  mul_174 = None
        convolution_23 = torch.ops.aten.convolution.default(div_7, primals_152, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
        add_133 = torch.ops.aten.add.Tensor(primals_153, 1)
        var_mean_23 = torch.ops.aten.var_mean.correction(convolution_23, [0, 2, 3], correction = 0, keepdim = True)
        getitem_46 = var_mean_23[0]
        getitem_47 = var_mean_23[1];  var_mean_23 = None
        add_134 = torch.ops.aten.add.Tensor(getitem_46, 0.001)
        rsqrt_23 = torch.ops.aten.rsqrt.default(add_134);  add_134 = None
        sub_23 = torch.ops.aten.sub.Tensor(convolution_23, getitem_47)
        mul_175 = torch.ops.aten.mul.Tensor(sub_23, rsqrt_23);  sub_23 = None
        squeeze_69 = torch.ops.aten.squeeze.dims(getitem_47, [0, 2, 3]);  getitem_47 = None
        squeeze_70 = torch.ops.aten.squeeze.dims(rsqrt_23, [0, 2, 3]);  rsqrt_23 = None
        mul_176 = torch.ops.aten.mul.Tensor(squeeze_69, 0.01)
        mul_177 = torch.ops.aten.mul.Tensor(primals_154, 0.99)
        add_135 = torch.ops.aten.add.Tensor(mul_176, mul_177);  mul_176 = mul_177 = None
        squeeze_71 = torch.ops.aten.squeeze.dims(getitem_46, [0, 2, 3]);  getitem_46 = None
        mul_178 = torch.ops.aten.mul.Tensor(squeeze_71, 1.0025575447570332);  squeeze_71 = None
        mul_179 = torch.ops.aten.mul.Tensor(mul_178, 0.01);  mul_178 = None
        mul_180 = torch.ops.aten.mul.Tensor(primals_155, 0.99)
        add_136 = torch.ops.aten.add.Tensor(mul_179, mul_180);  mul_179 = mul_180 = None
        unsqueeze_110 = torch.ops.aten.unsqueeze.default(primals_156, -1)
        unsqueeze_111 = torch.ops.aten.unsqueeze.default(unsqueeze_110, -1);  unsqueeze_110 = None
        mul_181 = torch.ops.aten.mul.Tensor(mul_175, unsqueeze_111);  mul_175 = unsqueeze_111 = None
        unsqueeze_112 = torch.ops.aten.unsqueeze.default(primals_157, -1);  primals_157 = None
        unsqueeze_113 = torch.ops.aten.unsqueeze.default(unsqueeze_112, -1);  unsqueeze_112 = None
        add_137 = torch.ops.aten.add.Tensor(mul_181, unsqueeze_113);  mul_181 = unsqueeze_113 = None
        add_138 = torch.ops.aten.add.Tensor(add_137, add_120);  add_137 = None
        convolution_24 = torch.ops.aten.convolution.default(add_138, primals_158, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
        add_139 = torch.ops.aten.add.Tensor(primals_159, 1)
        var_mean_24 = torch.ops.aten.var_mean.correction(convolution_24, [0, 2, 3], correction = 0, keepdim = True)
        getitem_48 = var_mean_24[0]
        getitem_49 = var_mean_24[1];  var_mean_24 = None
        add_140 = torch.ops.aten.add.Tensor(getitem_48, 0.001)
        rsqrt_24 = torch.ops.aten.rsqrt.default(add_140);  add_140 = None
        sub_24 = torch.ops.aten.sub.Tensor(convolution_24, getitem_49)
        mul_182 = torch.ops.aten.mul.Tensor(sub_24, rsqrt_24);  sub_24 = None
        squeeze_72 = torch.ops.aten.squeeze.dims(getitem_49, [0, 2, 3])
        mul_183 = torch.ops.aten.mul.Tensor(squeeze_72, 0.01);  squeeze_72 = None
        mul_184 = torch.ops.aten.mul.Tensor(primals_160, 0.99)
        add_141 = torch.ops.aten.add.Tensor(mul_183, mul_184);  mul_183 = mul_184 = None
        squeeze_74 = torch.ops.aten.squeeze.dims(getitem_48, [0, 2, 3]);  getitem_48 = None
        mul_185 = torch.ops.aten.mul.Tensor(squeeze_74, 1.0025575447570332);  squeeze_74 = None
        mul_186 = torch.ops.aten.mul.Tensor(mul_185, 0.01);  mul_185 = None
        mul_187 = torch.ops.aten.mul.Tensor(primals_161, 0.99)
        add_142 = torch.ops.aten.add.Tensor(mul_186, mul_187);  mul_186 = mul_187 = None
        unsqueeze_114 = torch.ops.aten.unsqueeze.default(primals_162, -1)
        unsqueeze_115 = torch.ops.aten.unsqueeze.default(unsqueeze_114, -1);  unsqueeze_114 = None
        mul_188 = torch.ops.aten.mul.Tensor(mul_182, unsqueeze_115);  mul_182 = unsqueeze_115 = None
        unsqueeze_116 = torch.ops.aten.unsqueeze.default(primals_163, -1)
        unsqueeze_117 = torch.ops.aten.unsqueeze.default(unsqueeze_116, -1);  unsqueeze_116 = None
        add_143 = torch.ops.aten.add.Tensor(mul_188, unsqueeze_117);  mul_188 = unsqueeze_117 = None
        add_144 = torch.ops.aten.add.Tensor(add_143, 3)
        clamp_min_8 = torch.ops.aten.clamp_min.default(add_144, 0);  add_144 = None
        clamp_max_8 = torch.ops.aten.clamp_max.default(clamp_min_8, 6);  clamp_min_8 = None
        mul_189 = torch.ops.aten.mul.Tensor(add_143, clamp_max_8);  add_143 = clamp_max_8 = None
        div_8 = torch.ops.aten.div.Tensor(mul_189, 6);  mul_189 = None
        convolution_25 = torch.ops.aten.convolution.default(div_8, primals_164, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 184)
        add_145 = torch.ops.aten.add.Tensor(primals_165, 1)
        var_mean_25 = torch.ops.aten.var_mean.correction(convolution_25, [0, 2, 3], correction = 0, keepdim = True)
        getitem_50 = var_mean_25[0]
        getitem_51 = var_mean_25[1];  var_mean_25 = None
        add_146 = torch.ops.aten.add.Tensor(getitem_50, 0.001)
        rsqrt_25 = torch.ops.aten.rsqrt.default(add_146);  add_146 = None
        sub_25 = torch.ops.aten.sub.Tensor(convolution_25, getitem_51)
        mul_190 = torch.ops.aten.mul.Tensor(sub_25, rsqrt_25);  sub_25 = None
        squeeze_75 = torch.ops.aten.squeeze.dims(getitem_51, [0, 2, 3])
        mul_191 = torch.ops.aten.mul.Tensor(squeeze_75, 0.01);  squeeze_75 = None
        mul_192 = torch.ops.aten.mul.Tensor(primals_166, 0.99)
        add_147 = torch.ops.aten.add.Tensor(mul_191, mul_192);  mul_191 = mul_192 = None
        squeeze_77 = torch.ops.aten.squeeze.dims(getitem_50, [0, 2, 3]);  getitem_50 = None
        mul_193 = torch.ops.aten.mul.Tensor(squeeze_77, 1.0025575447570332);  squeeze_77 = None
        mul_194 = torch.ops.aten.mul.Tensor(mul_193, 0.01);  mul_193 = None
        mul_195 = torch.ops.aten.mul.Tensor(primals_167, 0.99)
        add_148 = torch.ops.aten.add.Tensor(mul_194, mul_195);  mul_194 = mul_195 = None
        unsqueeze_118 = torch.ops.aten.unsqueeze.default(primals_168, -1)
        unsqueeze_119 = torch.ops.aten.unsqueeze.default(unsqueeze_118, -1);  unsqueeze_118 = None
        mul_196 = torch.ops.aten.mul.Tensor(mul_190, unsqueeze_119);  mul_190 = unsqueeze_119 = None
        unsqueeze_120 = torch.ops.aten.unsqueeze.default(primals_169, -1)
        unsqueeze_121 = torch.ops.aten.unsqueeze.default(unsqueeze_120, -1);  unsqueeze_120 = None
        add_149 = torch.ops.aten.add.Tensor(mul_196, unsqueeze_121);  mul_196 = unsqueeze_121 = None
        add_150 = torch.ops.aten.add.Tensor(add_149, 3)
        clamp_min_9 = torch.ops.aten.clamp_min.default(add_150, 0);  add_150 = None
        clamp_max_9 = torch.ops.aten.clamp_max.default(clamp_min_9, 6);  clamp_min_9 = None
        mul_197 = torch.ops.aten.mul.Tensor(add_149, clamp_max_9);  add_149 = clamp_max_9 = None
        div_9 = torch.ops.aten.div.Tensor(mul_197, 6);  mul_197 = None
        convolution_26 = torch.ops.aten.convolution.default(div_9, primals_170, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
        add_151 = torch.ops.aten.add.Tensor(primals_171, 1)
        var_mean_26 = torch.ops.aten.var_mean.correction(convolution_26, [0, 2, 3], correction = 0, keepdim = True)
        getitem_52 = var_mean_26[0]
        getitem_53 = var_mean_26[1];  var_mean_26 = None
        add_152 = torch.ops.aten.add.Tensor(getitem_52, 0.001)
        rsqrt_26 = torch.ops.aten.rsqrt.default(add_152);  add_152 = None
        sub_26 = torch.ops.aten.sub.Tensor(convolution_26, getitem_53)
        mul_198 = torch.ops.aten.mul.Tensor(sub_26, rsqrt_26);  sub_26 = None
        squeeze_78 = torch.ops.aten.squeeze.dims(getitem_53, [0, 2, 3]);  getitem_53 = None
        squeeze_79 = torch.ops.aten.squeeze.dims(rsqrt_26, [0, 2, 3]);  rsqrt_26 = None
        mul_199 = torch.ops.aten.mul.Tensor(squeeze_78, 0.01)
        mul_200 = torch.ops.aten.mul.Tensor(primals_172, 0.99)
        add_153 = torch.ops.aten.add.Tensor(mul_199, mul_200);  mul_199 = mul_200 = None
        squeeze_80 = torch.ops.aten.squeeze.dims(getitem_52, [0, 2, 3]);  getitem_52 = None
        mul_201 = torch.ops.aten.mul.Tensor(squeeze_80, 1.0025575447570332);  squeeze_80 = None
        mul_202 = torch.ops.aten.mul.Tensor(mul_201, 0.01);  mul_201 = None
        mul_203 = torch.ops.aten.mul.Tensor(primals_173, 0.99)
        add_154 = torch.ops.aten.add.Tensor(mul_202, mul_203);  mul_202 = mul_203 = None
        unsqueeze_122 = torch.ops.aten.unsqueeze.default(primals_174, -1)
        unsqueeze_123 = torch.ops.aten.unsqueeze.default(unsqueeze_122, -1);  unsqueeze_122 = None
        mul_204 = torch.ops.aten.mul.Tensor(mul_198, unsqueeze_123);  mul_198 = unsqueeze_123 = None
        unsqueeze_124 = torch.ops.aten.unsqueeze.default(primals_175, -1);  primals_175 = None
        unsqueeze_125 = torch.ops.aten.unsqueeze.default(unsqueeze_124, -1);  unsqueeze_124 = None
        add_155 = torch.ops.aten.add.Tensor(mul_204, unsqueeze_125);  mul_204 = unsqueeze_125 = None
        add_156 = torch.ops.aten.add.Tensor(add_155, add_138);  add_155 = None
        convolution_27 = torch.ops.aten.convolution.default(add_156, primals_176, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
        add_157 = torch.ops.aten.add.Tensor(primals_177, 1)
        var_mean_27 = torch.ops.aten.var_mean.correction(convolution_27, [0, 2, 3], correction = 0, keepdim = True)
        getitem_54 = var_mean_27[0]
        getitem_55 = var_mean_27[1];  var_mean_27 = None
        add_158 = torch.ops.aten.add.Tensor(getitem_54, 0.001)
        rsqrt_27 = torch.ops.aten.rsqrt.default(add_158);  add_158 = None
        sub_27 = torch.ops.aten.sub.Tensor(convolution_27, getitem_55)
        mul_205 = torch.ops.aten.mul.Tensor(sub_27, rsqrt_27);  sub_27 = None
        squeeze_81 = torch.ops.aten.squeeze.dims(getitem_55, [0, 2, 3])
        mul_206 = torch.ops.aten.mul.Tensor(squeeze_81, 0.01);  squeeze_81 = None
        mul_207 = torch.ops.aten.mul.Tensor(primals_178, 0.99)
        add_159 = torch.ops.aten.add.Tensor(mul_206, mul_207);  mul_206 = mul_207 = None
        squeeze_83 = torch.ops.aten.squeeze.dims(getitem_54, [0, 2, 3]);  getitem_54 = None
        mul_208 = torch.ops.aten.mul.Tensor(squeeze_83, 1.0025575447570332);  squeeze_83 = None
        mul_209 = torch.ops.aten.mul.Tensor(mul_208, 0.01);  mul_208 = None
        mul_210 = torch.ops.aten.mul.Tensor(primals_179, 0.99)
        add_160 = torch.ops.aten.add.Tensor(mul_209, mul_210);  mul_209 = mul_210 = None
        unsqueeze_126 = torch.ops.aten.unsqueeze.default(primals_180, -1)
        unsqueeze_127 = torch.ops.aten.unsqueeze.default(unsqueeze_126, -1);  unsqueeze_126 = None
        mul_211 = torch.ops.aten.mul.Tensor(mul_205, unsqueeze_127);  mul_205 = unsqueeze_127 = None
        unsqueeze_128 = torch.ops.aten.unsqueeze.default(primals_181, -1)
        unsqueeze_129 = torch.ops.aten.unsqueeze.default(unsqueeze_128, -1);  unsqueeze_128 = None
        add_161 = torch.ops.aten.add.Tensor(mul_211, unsqueeze_129);  mul_211 = unsqueeze_129 = None
        add_162 = torch.ops.aten.add.Tensor(add_161, 3)
        clamp_min_10 = torch.ops.aten.clamp_min.default(add_162, 0);  add_162 = None
        clamp_max_10 = torch.ops.aten.clamp_max.default(clamp_min_10, 6);  clamp_min_10 = None
        mul_212 = torch.ops.aten.mul.Tensor(add_161, clamp_max_10);  add_161 = clamp_max_10 = None
        div_10 = torch.ops.aten.div.Tensor(mul_212, 6);  mul_212 = None
        convolution_28 = torch.ops.aten.convolution.default(div_10, primals_182, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 184)
        add_163 = torch.ops.aten.add.Tensor(primals_183, 1)
        var_mean_28 = torch.ops.aten.var_mean.correction(convolution_28, [0, 2, 3], correction = 0, keepdim = True)
        getitem_56 = var_mean_28[0]
        getitem_57 = var_mean_28[1];  var_mean_28 = None
        add_164 = torch.ops.aten.add.Tensor(getitem_56, 0.001)
        rsqrt_28 = torch.ops.aten.rsqrt.default(add_164);  add_164 = None
        sub_28 = torch.ops.aten.sub.Tensor(convolution_28, getitem_57)
        mul_213 = torch.ops.aten.mul.Tensor(sub_28, rsqrt_28);  sub_28 = None
        squeeze_84 = torch.ops.aten.squeeze.dims(getitem_57, [0, 2, 3])
        mul_214 = torch.ops.aten.mul.Tensor(squeeze_84, 0.01);  squeeze_84 = None
        mul_215 = torch.ops.aten.mul.Tensor(primals_184, 0.99)
        add_165 = torch.ops.aten.add.Tensor(mul_214, mul_215);  mul_214 = mul_215 = None
        squeeze_86 = torch.ops.aten.squeeze.dims(getitem_56, [0, 2, 3]);  getitem_56 = None
        mul_216 = torch.ops.aten.mul.Tensor(squeeze_86, 1.0025575447570332);  squeeze_86 = None
        mul_217 = torch.ops.aten.mul.Tensor(mul_216, 0.01);  mul_216 = None
        mul_218 = torch.ops.aten.mul.Tensor(primals_185, 0.99)
        add_166 = torch.ops.aten.add.Tensor(mul_217, mul_218);  mul_217 = mul_218 = None
        unsqueeze_130 = torch.ops.aten.unsqueeze.default(primals_186, -1)
        unsqueeze_131 = torch.ops.aten.unsqueeze.default(unsqueeze_130, -1);  unsqueeze_130 = None
        mul_219 = torch.ops.aten.mul.Tensor(mul_213, unsqueeze_131);  mul_213 = unsqueeze_131 = None
        unsqueeze_132 = torch.ops.aten.unsqueeze.default(primals_187, -1)
        unsqueeze_133 = torch.ops.aten.unsqueeze.default(unsqueeze_132, -1);  unsqueeze_132 = None
        add_167 = torch.ops.aten.add.Tensor(mul_219, unsqueeze_133);  mul_219 = unsqueeze_133 = None
        add_168 = torch.ops.aten.add.Tensor(add_167, 3)
        clamp_min_11 = torch.ops.aten.clamp_min.default(add_168, 0);  add_168 = None
        clamp_max_11 = torch.ops.aten.clamp_max.default(clamp_min_11, 6);  clamp_min_11 = None
        mul_220 = torch.ops.aten.mul.Tensor(add_167, clamp_max_11);  add_167 = clamp_max_11 = None
        div_11 = torch.ops.aten.div.Tensor(mul_220, 6);  mul_220 = None
        convolution_29 = torch.ops.aten.convolution.default(div_11, primals_188, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
        add_169 = torch.ops.aten.add.Tensor(primals_189, 1)
        var_mean_29 = torch.ops.aten.var_mean.correction(convolution_29, [0, 2, 3], correction = 0, keepdim = True)
        getitem_58 = var_mean_29[0]
        getitem_59 = var_mean_29[1];  var_mean_29 = None
        add_170 = torch.ops.aten.add.Tensor(getitem_58, 0.001)
        rsqrt_29 = torch.ops.aten.rsqrt.default(add_170);  add_170 = None
        sub_29 = torch.ops.aten.sub.Tensor(convolution_29, getitem_59)
        mul_221 = torch.ops.aten.mul.Tensor(sub_29, rsqrt_29);  sub_29 = None
        squeeze_87 = torch.ops.aten.squeeze.dims(getitem_59, [0, 2, 3]);  getitem_59 = None
        squeeze_88 = torch.ops.aten.squeeze.dims(rsqrt_29, [0, 2, 3]);  rsqrt_29 = None
        mul_222 = torch.ops.aten.mul.Tensor(squeeze_87, 0.01)
        mul_223 = torch.ops.aten.mul.Tensor(primals_190, 0.99)
        add_171 = torch.ops.aten.add.Tensor(mul_222, mul_223);  mul_222 = mul_223 = None
        squeeze_89 = torch.ops.aten.squeeze.dims(getitem_58, [0, 2, 3]);  getitem_58 = None
        mul_224 = torch.ops.aten.mul.Tensor(squeeze_89, 1.0025575447570332);  squeeze_89 = None
        mul_225 = torch.ops.aten.mul.Tensor(mul_224, 0.01);  mul_224 = None
        mul_226 = torch.ops.aten.mul.Tensor(primals_191, 0.99)
        add_172 = torch.ops.aten.add.Tensor(mul_225, mul_226);  mul_225 = mul_226 = None
        unsqueeze_134 = torch.ops.aten.unsqueeze.default(primals_192, -1)
        unsqueeze_135 = torch.ops.aten.unsqueeze.default(unsqueeze_134, -1);  unsqueeze_134 = None
        mul_227 = torch.ops.aten.mul.Tensor(mul_221, unsqueeze_135);  mul_221 = unsqueeze_135 = None
        unsqueeze_136 = torch.ops.aten.unsqueeze.default(primals_193, -1);  primals_193 = None
        unsqueeze_137 = torch.ops.aten.unsqueeze.default(unsqueeze_136, -1);  unsqueeze_136 = None
        add_173 = torch.ops.aten.add.Tensor(mul_227, unsqueeze_137);  mul_227 = unsqueeze_137 = None
        add_174 = torch.ops.aten.add.Tensor(add_173, add_156);  add_173 = None
        convolution_30 = torch.ops.aten.convolution.default(add_174, primals_194, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
        add_175 = torch.ops.aten.add.Tensor(primals_195, 1)
        var_mean_30 = torch.ops.aten.var_mean.correction(convolution_30, [0, 2, 3], correction = 0, keepdim = True)
        getitem_60 = var_mean_30[0]
        getitem_61 = var_mean_30[1];  var_mean_30 = None
        add_176 = torch.ops.aten.add.Tensor(getitem_60, 0.001)
        rsqrt_30 = torch.ops.aten.rsqrt.default(add_176);  add_176 = None
        sub_30 = torch.ops.aten.sub.Tensor(convolution_30, getitem_61)
        mul_228 = torch.ops.aten.mul.Tensor(sub_30, rsqrt_30);  sub_30 = None
        squeeze_90 = torch.ops.aten.squeeze.dims(getitem_61, [0, 2, 3])
        mul_229 = torch.ops.aten.mul.Tensor(squeeze_90, 0.01);  squeeze_90 = None
        mul_230 = torch.ops.aten.mul.Tensor(primals_196, 0.99)
        add_177 = torch.ops.aten.add.Tensor(mul_229, mul_230);  mul_229 = mul_230 = None
        squeeze_92 = torch.ops.aten.squeeze.dims(getitem_60, [0, 2, 3]);  getitem_60 = None
        mul_231 = torch.ops.aten.mul.Tensor(squeeze_92, 1.0025575447570332);  squeeze_92 = None
        mul_232 = torch.ops.aten.mul.Tensor(mul_231, 0.01);  mul_231 = None
        mul_233 = torch.ops.aten.mul.Tensor(primals_197, 0.99)
        add_178 = torch.ops.aten.add.Tensor(mul_232, mul_233);  mul_232 = mul_233 = None
        unsqueeze_138 = torch.ops.aten.unsqueeze.default(primals_198, -1)
        unsqueeze_139 = torch.ops.aten.unsqueeze.default(unsqueeze_138, -1);  unsqueeze_138 = None
        mul_234 = torch.ops.aten.mul.Tensor(mul_228, unsqueeze_139);  mul_228 = unsqueeze_139 = None
        unsqueeze_140 = torch.ops.aten.unsqueeze.default(primals_199, -1)
        unsqueeze_141 = torch.ops.aten.unsqueeze.default(unsqueeze_140, -1);  unsqueeze_140 = None
        add_179 = torch.ops.aten.add.Tensor(mul_234, unsqueeze_141);  mul_234 = unsqueeze_141 = None
        add_180 = torch.ops.aten.add.Tensor(add_179, 3)
        clamp_min_12 = torch.ops.aten.clamp_min.default(add_180, 0);  add_180 = None
        clamp_max_12 = torch.ops.aten.clamp_max.default(clamp_min_12, 6);  clamp_min_12 = None
        mul_235 = torch.ops.aten.mul.Tensor(add_179, clamp_max_12);  add_179 = clamp_max_12 = None
        div_12 = torch.ops.aten.div.Tensor(mul_235, 6);  mul_235 = None
        convolution_31 = torch.ops.aten.convolution.default(div_12, primals_200, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 480)
        add_181 = torch.ops.aten.add.Tensor(primals_201, 1)
        var_mean_31 = torch.ops.aten.var_mean.correction(convolution_31, [0, 2, 3], correction = 0, keepdim = True)
        getitem_62 = var_mean_31[0]
        getitem_63 = var_mean_31[1];  var_mean_31 = None
        add_182 = torch.ops.aten.add.Tensor(getitem_62, 0.001)
        rsqrt_31 = torch.ops.aten.rsqrt.default(add_182);  add_182 = None
        sub_31 = torch.ops.aten.sub.Tensor(convolution_31, getitem_63)
        mul_236 = torch.ops.aten.mul.Tensor(sub_31, rsqrt_31);  sub_31 = None
        squeeze_93 = torch.ops.aten.squeeze.dims(getitem_63, [0, 2, 3])
        mul_237 = torch.ops.aten.mul.Tensor(squeeze_93, 0.01);  squeeze_93 = None
        mul_238 = torch.ops.aten.mul.Tensor(primals_202, 0.99)
        add_183 = torch.ops.aten.add.Tensor(mul_237, mul_238);  mul_237 = mul_238 = None
        squeeze_95 = torch.ops.aten.squeeze.dims(getitem_62, [0, 2, 3]);  getitem_62 = None
        mul_239 = torch.ops.aten.mul.Tensor(squeeze_95, 1.0025575447570332);  squeeze_95 = None
        mul_240 = torch.ops.aten.mul.Tensor(mul_239, 0.01);  mul_239 = None
        mul_241 = torch.ops.aten.mul.Tensor(primals_203, 0.99)
        add_184 = torch.ops.aten.add.Tensor(mul_240, mul_241);  mul_240 = mul_241 = None
        unsqueeze_142 = torch.ops.aten.unsqueeze.default(primals_204, -1)
        unsqueeze_143 = torch.ops.aten.unsqueeze.default(unsqueeze_142, -1);  unsqueeze_142 = None
        mul_242 = torch.ops.aten.mul.Tensor(mul_236, unsqueeze_143);  mul_236 = unsqueeze_143 = None
        unsqueeze_144 = torch.ops.aten.unsqueeze.default(primals_205, -1)
        unsqueeze_145 = torch.ops.aten.unsqueeze.default(unsqueeze_144, -1);  unsqueeze_144 = None
        add_185 = torch.ops.aten.add.Tensor(mul_242, unsqueeze_145);  mul_242 = unsqueeze_145 = None
        add_186 = torch.ops.aten.add.Tensor(add_185, 3)
        clamp_min_13 = torch.ops.aten.clamp_min.default(add_186, 0);  add_186 = None
        clamp_max_13 = torch.ops.aten.clamp_max.default(clamp_min_13, 6);  clamp_min_13 = None
        mul_243 = torch.ops.aten.mul.Tensor(add_185, clamp_max_13);  add_185 = clamp_max_13 = None
        div_13 = torch.ops.aten.div.Tensor(mul_243, 6);  mul_243 = None
        mean_3 = torch.ops.aten.mean.dim(div_13, [-1, -2], True)
        view_12 = torch.ops.aten.view.default(mean_3, [2, 480]);  mean_3 = None
        unsqueeze_146 = torch.ops.aten.unsqueeze.default(view_12, 1);  view_12 = None
        view_13 = torch.ops.aten.view.default(primals_206, [120, 480])
        mul_244 = torch.ops.aten.mul.Tensor(unsqueeze_146, view_13);  view_13 = None
        sum_7 = torch.ops.aten.sum.dim_IntList(mul_244, [-1]);  mul_244 = None
        add_187 = torch.ops.aten.add.Tensor(sum_7, primals_207);  sum_7 = primals_207 = None
        unsqueeze_147 = torch.ops.aten.unsqueeze.default(add_187, 2);  add_187 = None
        unsqueeze_148 = torch.ops.aten.unsqueeze.default(unsqueeze_147, 3);  unsqueeze_147 = None
        relu_14 = torch.ops.aten.relu.default(unsqueeze_148);  unsqueeze_148 = None
        view_14 = torch.ops.aten.view.default(relu_14, [2, 120])
        unsqueeze_149 = torch.ops.aten.unsqueeze.default(view_14, 1);  view_14 = None
        view_15 = torch.ops.aten.view.default(primals_208, [480, 120])
        mul_245 = torch.ops.aten.mul.Tensor(unsqueeze_149, view_15);  unsqueeze_149 = view_15 = None
        sum_8 = torch.ops.aten.sum.dim_IntList(mul_245, [-1]);  mul_245 = None
        add_188 = torch.ops.aten.add.Tensor(sum_8, primals_209);  sum_8 = primals_209 = None
        unsqueeze_150 = torch.ops.aten.unsqueeze.default(add_188, 2);  add_188 = None
        unsqueeze_151 = torch.ops.aten.unsqueeze.default(unsqueeze_150, 3);  unsqueeze_150 = None
        add_189 = torch.ops.aten.add.Tensor(unsqueeze_151, 3)
        clamp_min_14 = torch.ops.aten.clamp_min.default(add_189, 0);  add_189 = None
        clamp_max_14 = torch.ops.aten.clamp_max.default(clamp_min_14, 6);  clamp_min_14 = None
        div_14 = torch.ops.aten.div.Tensor(clamp_max_14, 6);  clamp_max_14 = None
        mul_246 = torch.ops.aten.mul.Tensor(div_14, div_13);  div_14 = div_13 = None
        convolution_32 = torch.ops.aten.convolution.default(mul_246, primals_210, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
        add_190 = torch.ops.aten.add.Tensor(primals_211, 1)
        var_mean_32 = torch.ops.aten.var_mean.correction(convolution_32, [0, 2, 3], correction = 0, keepdim = True)
        getitem_64 = var_mean_32[0]
        getitem_65 = var_mean_32[1];  var_mean_32 = None
        add_191 = torch.ops.aten.add.Tensor(getitem_64, 0.001)
        rsqrt_32 = torch.ops.aten.rsqrt.default(add_191);  add_191 = None
        sub_32 = torch.ops.aten.sub.Tensor(convolution_32, getitem_65)
        mul_247 = torch.ops.aten.mul.Tensor(sub_32, rsqrt_32);  sub_32 = None
        squeeze_96 = torch.ops.aten.squeeze.dims(getitem_65, [0, 2, 3]);  getitem_65 = None
        squeeze_97 = torch.ops.aten.squeeze.dims(rsqrt_32, [0, 2, 3]);  rsqrt_32 = None
        mul_248 = torch.ops.aten.mul.Tensor(squeeze_96, 0.01)
        mul_249 = torch.ops.aten.mul.Tensor(primals_212, 0.99)
        add_192 = torch.ops.aten.add.Tensor(mul_248, mul_249);  mul_248 = mul_249 = None
        squeeze_98 = torch.ops.aten.squeeze.dims(getitem_64, [0, 2, 3]);  getitem_64 = None
        mul_250 = torch.ops.aten.mul.Tensor(squeeze_98, 1.0025575447570332);  squeeze_98 = None
        mul_251 = torch.ops.aten.mul.Tensor(mul_250, 0.01);  mul_250 = None
        mul_252 = torch.ops.aten.mul.Tensor(primals_213, 0.99)
        add_193 = torch.ops.aten.add.Tensor(mul_251, mul_252);  mul_251 = mul_252 = None
        unsqueeze_152 = torch.ops.aten.unsqueeze.default(primals_214, -1)
        unsqueeze_153 = torch.ops.aten.unsqueeze.default(unsqueeze_152, -1);  unsqueeze_152 = None
        mul_253 = torch.ops.aten.mul.Tensor(mul_247, unsqueeze_153);  mul_247 = unsqueeze_153 = None
        unsqueeze_154 = torch.ops.aten.unsqueeze.default(primals_215, -1);  primals_215 = None
        unsqueeze_155 = torch.ops.aten.unsqueeze.default(unsqueeze_154, -1);  unsqueeze_154 = None
        add_194 = torch.ops.aten.add.Tensor(mul_253, unsqueeze_155);  mul_253 = unsqueeze_155 = None
        convolution_33 = torch.ops.aten.convolution.default(add_194, primals_216, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
        add_195 = torch.ops.aten.add.Tensor(primals_217, 1)
        var_mean_33 = torch.ops.aten.var_mean.correction(convolution_33, [0, 2, 3], correction = 0, keepdim = True)
        getitem_66 = var_mean_33[0]
        getitem_67 = var_mean_33[1];  var_mean_33 = None
        add_196 = torch.ops.aten.add.Tensor(getitem_66, 0.001)
        rsqrt_33 = torch.ops.aten.rsqrt.default(add_196);  add_196 = None
        sub_33 = torch.ops.aten.sub.Tensor(convolution_33, getitem_67)
        mul_254 = torch.ops.aten.mul.Tensor(sub_33, rsqrt_33);  sub_33 = None
        squeeze_99 = torch.ops.aten.squeeze.dims(getitem_67, [0, 2, 3])
        mul_255 = torch.ops.aten.mul.Tensor(squeeze_99, 0.01);  squeeze_99 = None
        mul_256 = torch.ops.aten.mul.Tensor(primals_218, 0.99)
        add_197 = torch.ops.aten.add.Tensor(mul_255, mul_256);  mul_255 = mul_256 = None
        squeeze_101 = torch.ops.aten.squeeze.dims(getitem_66, [0, 2, 3]);  getitem_66 = None
        mul_257 = torch.ops.aten.mul.Tensor(squeeze_101, 1.0025575447570332);  squeeze_101 = None
        mul_258 = torch.ops.aten.mul.Tensor(mul_257, 0.01);  mul_257 = None
        mul_259 = torch.ops.aten.mul.Tensor(primals_219, 0.99)
        add_198 = torch.ops.aten.add.Tensor(mul_258, mul_259);  mul_258 = mul_259 = None
        unsqueeze_156 = torch.ops.aten.unsqueeze.default(primals_220, -1)
        unsqueeze_157 = torch.ops.aten.unsqueeze.default(unsqueeze_156, -1);  unsqueeze_156 = None
        mul_260 = torch.ops.aten.mul.Tensor(mul_254, unsqueeze_157);  mul_254 = unsqueeze_157 = None
        unsqueeze_158 = torch.ops.aten.unsqueeze.default(primals_221, -1)
        unsqueeze_159 = torch.ops.aten.unsqueeze.default(unsqueeze_158, -1);  unsqueeze_158 = None
        add_199 = torch.ops.aten.add.Tensor(mul_260, unsqueeze_159);  mul_260 = unsqueeze_159 = None
        add_200 = torch.ops.aten.add.Tensor(add_199, 3)
        clamp_min_15 = torch.ops.aten.clamp_min.default(add_200, 0);  add_200 = None
        clamp_max_15 = torch.ops.aten.clamp_max.default(clamp_min_15, 6);  clamp_min_15 = None
        mul_261 = torch.ops.aten.mul.Tensor(add_199, clamp_max_15);  add_199 = clamp_max_15 = None
        div_15 = torch.ops.aten.div.Tensor(mul_261, 6);  mul_261 = None
        convolution_34 = torch.ops.aten.convolution.default(div_15, primals_222, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 672)
        add_201 = torch.ops.aten.add.Tensor(primals_223, 1)
        var_mean_34 = torch.ops.aten.var_mean.correction(convolution_34, [0, 2, 3], correction = 0, keepdim = True)
        getitem_68 = var_mean_34[0]
        getitem_69 = var_mean_34[1];  var_mean_34 = None
        add_202 = torch.ops.aten.add.Tensor(getitem_68, 0.001)
        rsqrt_34 = torch.ops.aten.rsqrt.default(add_202);  add_202 = None
        sub_34 = torch.ops.aten.sub.Tensor(convolution_34, getitem_69)
        mul_262 = torch.ops.aten.mul.Tensor(sub_34, rsqrt_34);  sub_34 = None
        squeeze_102 = torch.ops.aten.squeeze.dims(getitem_69, [0, 2, 3])
        mul_263 = torch.ops.aten.mul.Tensor(squeeze_102, 0.01);  squeeze_102 = None
        mul_264 = torch.ops.aten.mul.Tensor(primals_224, 0.99)
        add_203 = torch.ops.aten.add.Tensor(mul_263, mul_264);  mul_263 = mul_264 = None
        squeeze_104 = torch.ops.aten.squeeze.dims(getitem_68, [0, 2, 3]);  getitem_68 = None
        mul_265 = torch.ops.aten.mul.Tensor(squeeze_104, 1.0025575447570332);  squeeze_104 = None
        mul_266 = torch.ops.aten.mul.Tensor(mul_265, 0.01);  mul_265 = None
        mul_267 = torch.ops.aten.mul.Tensor(primals_225, 0.99)
        add_204 = torch.ops.aten.add.Tensor(mul_266, mul_267);  mul_266 = mul_267 = None
        unsqueeze_160 = torch.ops.aten.unsqueeze.default(primals_226, -1)
        unsqueeze_161 = torch.ops.aten.unsqueeze.default(unsqueeze_160, -1);  unsqueeze_160 = None
        mul_268 = torch.ops.aten.mul.Tensor(mul_262, unsqueeze_161);  mul_262 = unsqueeze_161 = None
        unsqueeze_162 = torch.ops.aten.unsqueeze.default(primals_227, -1)
        unsqueeze_163 = torch.ops.aten.unsqueeze.default(unsqueeze_162, -1);  unsqueeze_162 = None
        add_205 = torch.ops.aten.add.Tensor(mul_268, unsqueeze_163);  mul_268 = unsqueeze_163 = None
        add_206 = torch.ops.aten.add.Tensor(add_205, 3)
        clamp_min_16 = torch.ops.aten.clamp_min.default(add_206, 0);  add_206 = None
        clamp_max_16 = torch.ops.aten.clamp_max.default(clamp_min_16, 6);  clamp_min_16 = None
        mul_269 = torch.ops.aten.mul.Tensor(add_205, clamp_max_16);  add_205 = clamp_max_16 = None
        div_16 = torch.ops.aten.div.Tensor(mul_269, 6);  mul_269 = None
        mean_4 = torch.ops.aten.mean.dim(div_16, [-1, -2], True)
        view_16 = torch.ops.aten.view.default(mean_4, [2, 672]);  mean_4 = None
        unsqueeze_164 = torch.ops.aten.unsqueeze.default(view_16, 1);  view_16 = None
        view_17 = torch.ops.aten.view.default(primals_228, [168, 672])
        mul_270 = torch.ops.aten.mul.Tensor(unsqueeze_164, view_17);  view_17 = None
        sum_9 = torch.ops.aten.sum.dim_IntList(mul_270, [-1]);  mul_270 = None
        add_207 = torch.ops.aten.add.Tensor(sum_9, primals_229);  sum_9 = primals_229 = None
        unsqueeze_165 = torch.ops.aten.unsqueeze.default(add_207, 2);  add_207 = None
        unsqueeze_166 = torch.ops.aten.unsqueeze.default(unsqueeze_165, 3);  unsqueeze_165 = None
        relu_15 = torch.ops.aten.relu.default(unsqueeze_166);  unsqueeze_166 = None
        view_18 = torch.ops.aten.view.default(relu_15, [2, 168])
        unsqueeze_167 = torch.ops.aten.unsqueeze.default(view_18, 1);  view_18 = None
        view_19 = torch.ops.aten.view.default(primals_230, [672, 168])
        mul_271 = torch.ops.aten.mul.Tensor(unsqueeze_167, view_19);  unsqueeze_167 = view_19 = None
        sum_10 = torch.ops.aten.sum.dim_IntList(mul_271, [-1]);  mul_271 = None
        add_208 = torch.ops.aten.add.Tensor(sum_10, primals_231);  sum_10 = primals_231 = None
        unsqueeze_168 = torch.ops.aten.unsqueeze.default(add_208, 2);  add_208 = None
        unsqueeze_169 = torch.ops.aten.unsqueeze.default(unsqueeze_168, 3);  unsqueeze_168 = None
        add_209 = torch.ops.aten.add.Tensor(unsqueeze_169, 3)
        clamp_min_17 = torch.ops.aten.clamp_min.default(add_209, 0);  add_209 = None
        clamp_max_17 = torch.ops.aten.clamp_max.default(clamp_min_17, 6);  clamp_min_17 = None
        div_17 = torch.ops.aten.div.Tensor(clamp_max_17, 6);  clamp_max_17 = None
        mul_272 = torch.ops.aten.mul.Tensor(div_17, div_16);  div_17 = div_16 = None
        convolution_35 = torch.ops.aten.convolution.default(mul_272, primals_232, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
        add_210 = torch.ops.aten.add.Tensor(primals_233, 1)
        var_mean_35 = torch.ops.aten.var_mean.correction(convolution_35, [0, 2, 3], correction = 0, keepdim = True)
        getitem_70 = var_mean_35[0]
        getitem_71 = var_mean_35[1];  var_mean_35 = None
        add_211 = torch.ops.aten.add.Tensor(getitem_70, 0.001)
        rsqrt_35 = torch.ops.aten.rsqrt.default(add_211);  add_211 = None
        sub_35 = torch.ops.aten.sub.Tensor(convolution_35, getitem_71)
        mul_273 = torch.ops.aten.mul.Tensor(sub_35, rsqrt_35);  sub_35 = None
        squeeze_105 = torch.ops.aten.squeeze.dims(getitem_71, [0, 2, 3]);  getitem_71 = None
        squeeze_106 = torch.ops.aten.squeeze.dims(rsqrt_35, [0, 2, 3]);  rsqrt_35 = None
        mul_274 = torch.ops.aten.mul.Tensor(squeeze_105, 0.01)
        mul_275 = torch.ops.aten.mul.Tensor(primals_234, 0.99)
        add_212 = torch.ops.aten.add.Tensor(mul_274, mul_275);  mul_274 = mul_275 = None
        squeeze_107 = torch.ops.aten.squeeze.dims(getitem_70, [0, 2, 3]);  getitem_70 = None
        mul_276 = torch.ops.aten.mul.Tensor(squeeze_107, 1.0025575447570332);  squeeze_107 = None
        mul_277 = torch.ops.aten.mul.Tensor(mul_276, 0.01);  mul_276 = None
        mul_278 = torch.ops.aten.mul.Tensor(primals_235, 0.99)
        add_213 = torch.ops.aten.add.Tensor(mul_277, mul_278);  mul_277 = mul_278 = None
        unsqueeze_170 = torch.ops.aten.unsqueeze.default(primals_236, -1)
        unsqueeze_171 = torch.ops.aten.unsqueeze.default(unsqueeze_170, -1);  unsqueeze_170 = None
        mul_279 = torch.ops.aten.mul.Tensor(mul_273, unsqueeze_171);  mul_273 = unsqueeze_171 = None
        unsqueeze_172 = torch.ops.aten.unsqueeze.default(primals_237, -1);  primals_237 = None
        unsqueeze_173 = torch.ops.aten.unsqueeze.default(unsqueeze_172, -1);  unsqueeze_172 = None
        add_214 = torch.ops.aten.add.Tensor(mul_279, unsqueeze_173);  mul_279 = unsqueeze_173 = None
        add_215 = torch.ops.aten.add.Tensor(add_214, add_194);  add_214 = None
        convolution_36 = torch.ops.aten.convolution.default(add_215, primals_238, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
        add_216 = torch.ops.aten.add.Tensor(primals_239, 1)
        var_mean_36 = torch.ops.aten.var_mean.correction(convolution_36, [0, 2, 3], correction = 0, keepdim = True)
        getitem_72 = var_mean_36[0]
        getitem_73 = var_mean_36[1];  var_mean_36 = None
        add_217 = torch.ops.aten.add.Tensor(getitem_72, 0.001)
        rsqrt_36 = torch.ops.aten.rsqrt.default(add_217);  add_217 = None
        sub_36 = torch.ops.aten.sub.Tensor(convolution_36, getitem_73)
        mul_280 = torch.ops.aten.mul.Tensor(sub_36, rsqrt_36);  sub_36 = None
        squeeze_108 = torch.ops.aten.squeeze.dims(getitem_73, [0, 2, 3])
        mul_281 = torch.ops.aten.mul.Tensor(squeeze_108, 0.01);  squeeze_108 = None
        mul_282 = torch.ops.aten.mul.Tensor(primals_240, 0.99)
        add_218 = torch.ops.aten.add.Tensor(mul_281, mul_282);  mul_281 = mul_282 = None
        squeeze_110 = torch.ops.aten.squeeze.dims(getitem_72, [0, 2, 3]);  getitem_72 = None
        mul_283 = torch.ops.aten.mul.Tensor(squeeze_110, 1.0025575447570332);  squeeze_110 = None
        mul_284 = torch.ops.aten.mul.Tensor(mul_283, 0.01);  mul_283 = None
        mul_285 = torch.ops.aten.mul.Tensor(primals_241, 0.99)
        add_219 = torch.ops.aten.add.Tensor(mul_284, mul_285);  mul_284 = mul_285 = None
        unsqueeze_174 = torch.ops.aten.unsqueeze.default(primals_242, -1)
        unsqueeze_175 = torch.ops.aten.unsqueeze.default(unsqueeze_174, -1);  unsqueeze_174 = None
        mul_286 = torch.ops.aten.mul.Tensor(mul_280, unsqueeze_175);  mul_280 = unsqueeze_175 = None
        unsqueeze_176 = torch.ops.aten.unsqueeze.default(primals_243, -1)
        unsqueeze_177 = torch.ops.aten.unsqueeze.default(unsqueeze_176, -1);  unsqueeze_176 = None
        add_220 = torch.ops.aten.add.Tensor(mul_286, unsqueeze_177);  mul_286 = unsqueeze_177 = None
        add_221 = torch.ops.aten.add.Tensor(add_220, 3)
        clamp_min_18 = torch.ops.aten.clamp_min.default(add_221, 0);  add_221 = None
        clamp_max_18 = torch.ops.aten.clamp_max.default(clamp_min_18, 6);  clamp_min_18 = None
        mul_287 = torch.ops.aten.mul.Tensor(add_220, clamp_max_18);  add_220 = clamp_max_18 = None
        div_18 = torch.ops.aten.div.Tensor(mul_287, 6);  mul_287 = None
        convolution_37 = torch.ops.aten.convolution.default(div_18, primals_244, None, [2, 2], [2, 2], [1, 1], False, [0, 0], 672)
        add_222 = torch.ops.aten.add.Tensor(primals_245, 1)
        var_mean_37 = torch.ops.aten.var_mean.correction(convolution_37, [0, 2, 3], correction = 0, keepdim = True)
        getitem_74 = var_mean_37[0]
        getitem_75 = var_mean_37[1];  var_mean_37 = None
        add_223 = torch.ops.aten.add.Tensor(getitem_74, 0.001)
        rsqrt_37 = torch.ops.aten.rsqrt.default(add_223);  add_223 = None
        sub_37 = torch.ops.aten.sub.Tensor(convolution_37, getitem_75)
        mul_288 = torch.ops.aten.mul.Tensor(sub_37, rsqrt_37);  sub_37 = None
        squeeze_111 = torch.ops.aten.squeeze.dims(getitem_75, [0, 2, 3])
        mul_289 = torch.ops.aten.mul.Tensor(squeeze_111, 0.01);  squeeze_111 = None
        mul_290 = torch.ops.aten.mul.Tensor(primals_246, 0.99)
        add_224 = torch.ops.aten.add.Tensor(mul_289, mul_290);  mul_289 = mul_290 = None
        squeeze_113 = torch.ops.aten.squeeze.dims(getitem_74, [0, 2, 3]);  getitem_74 = None
        mul_291 = torch.ops.aten.mul.Tensor(squeeze_113, 1.0103092783505154);  squeeze_113 = None
        mul_292 = torch.ops.aten.mul.Tensor(mul_291, 0.01);  mul_291 = None
        mul_293 = torch.ops.aten.mul.Tensor(primals_247, 0.99)
        add_225 = torch.ops.aten.add.Tensor(mul_292, mul_293);  mul_292 = mul_293 = None
        unsqueeze_178 = torch.ops.aten.unsqueeze.default(primals_248, -1)
        unsqueeze_179 = torch.ops.aten.unsqueeze.default(unsqueeze_178, -1);  unsqueeze_178 = None
        mul_294 = torch.ops.aten.mul.Tensor(mul_288, unsqueeze_179);  mul_288 = unsqueeze_179 = None
        unsqueeze_180 = torch.ops.aten.unsqueeze.default(primals_249, -1)
        unsqueeze_181 = torch.ops.aten.unsqueeze.default(unsqueeze_180, -1);  unsqueeze_180 = None
        add_226 = torch.ops.aten.add.Tensor(mul_294, unsqueeze_181);  mul_294 = unsqueeze_181 = None
        add_227 = torch.ops.aten.add.Tensor(add_226, 3)
        clamp_min_19 = torch.ops.aten.clamp_min.default(add_227, 0);  add_227 = None
        clamp_max_19 = torch.ops.aten.clamp_max.default(clamp_min_19, 6);  clamp_min_19 = None
        mul_295 = torch.ops.aten.mul.Tensor(add_226, clamp_max_19);  add_226 = clamp_max_19 = None
        div_19 = torch.ops.aten.div.Tensor(mul_295, 6);  mul_295 = None
        mean_5 = torch.ops.aten.mean.dim(div_19, [-1, -2], True)
        view_20 = torch.ops.aten.view.default(mean_5, [2, 672]);  mean_5 = None
        unsqueeze_182 = torch.ops.aten.unsqueeze.default(view_20, 1);  view_20 = None
        view_21 = torch.ops.aten.view.default(primals_250, [168, 672])
        mul_296 = torch.ops.aten.mul.Tensor(unsqueeze_182, view_21);  view_21 = None
        sum_11 = torch.ops.aten.sum.dim_IntList(mul_296, [-1]);  mul_296 = None
        add_228 = torch.ops.aten.add.Tensor(sum_11, primals_251);  sum_11 = primals_251 = None
        unsqueeze_183 = torch.ops.aten.unsqueeze.default(add_228, 2);  add_228 = None
        unsqueeze_184 = torch.ops.aten.unsqueeze.default(unsqueeze_183, 3);  unsqueeze_183 = None
        relu_16 = torch.ops.aten.relu.default(unsqueeze_184);  unsqueeze_184 = None
        view_22 = torch.ops.aten.view.default(relu_16, [2, 168])
        unsqueeze_185 = torch.ops.aten.unsqueeze.default(view_22, 1);  view_22 = None
        view_23 = torch.ops.aten.view.default(primals_252, [672, 168])
        mul_297 = torch.ops.aten.mul.Tensor(unsqueeze_185, view_23);  unsqueeze_185 = view_23 = None
        sum_12 = torch.ops.aten.sum.dim_IntList(mul_297, [-1]);  mul_297 = None
        add_229 = torch.ops.aten.add.Tensor(sum_12, primals_253);  sum_12 = primals_253 = None
        unsqueeze_186 = torch.ops.aten.unsqueeze.default(add_229, 2);  add_229 = None
        unsqueeze_187 = torch.ops.aten.unsqueeze.default(unsqueeze_186, 3);  unsqueeze_186 = None
        add_230 = torch.ops.aten.add.Tensor(unsqueeze_187, 3)
        clamp_min_20 = torch.ops.aten.clamp_min.default(add_230, 0);  add_230 = None
        clamp_max_20 = torch.ops.aten.clamp_max.default(clamp_min_20, 6);  clamp_min_20 = None
        div_20 = torch.ops.aten.div.Tensor(clamp_max_20, 6);  clamp_max_20 = None
        mul_298 = torch.ops.aten.mul.Tensor(div_20, div_19);  div_20 = div_19 = None
        convolution_38 = torch.ops.aten.convolution.default(mul_298, primals_254, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
        add_231 = torch.ops.aten.add.Tensor(primals_255, 1)
        var_mean_38 = torch.ops.aten.var_mean.correction(convolution_38, [0, 2, 3], correction = 0, keepdim = True)
        getitem_76 = var_mean_38[0]
        getitem_77 = var_mean_38[1];  var_mean_38 = None
        add_232 = torch.ops.aten.add.Tensor(getitem_76, 0.001)
        rsqrt_38 = torch.ops.aten.rsqrt.default(add_232);  add_232 = None
        sub_38 = torch.ops.aten.sub.Tensor(convolution_38, getitem_77)
        mul_299 = torch.ops.aten.mul.Tensor(sub_38, rsqrt_38);  sub_38 = None
        squeeze_114 = torch.ops.aten.squeeze.dims(getitem_77, [0, 2, 3]);  getitem_77 = None
        squeeze_115 = torch.ops.aten.squeeze.dims(rsqrt_38, [0, 2, 3]);  rsqrt_38 = None
        mul_300 = torch.ops.aten.mul.Tensor(squeeze_114, 0.01)
        mul_301 = torch.ops.aten.mul.Tensor(primals_256, 0.99)
        add_233 = torch.ops.aten.add.Tensor(mul_300, mul_301);  mul_300 = mul_301 = None
        squeeze_116 = torch.ops.aten.squeeze.dims(getitem_76, [0, 2, 3]);  getitem_76 = None
        mul_302 = torch.ops.aten.mul.Tensor(squeeze_116, 1.0103092783505154);  squeeze_116 = None
        mul_303 = torch.ops.aten.mul.Tensor(mul_302, 0.01);  mul_302 = None
        mul_304 = torch.ops.aten.mul.Tensor(primals_257, 0.99)
        add_234 = torch.ops.aten.add.Tensor(mul_303, mul_304);  mul_303 = mul_304 = None
        unsqueeze_188 = torch.ops.aten.unsqueeze.default(primals_258, -1)
        unsqueeze_189 = torch.ops.aten.unsqueeze.default(unsqueeze_188, -1);  unsqueeze_188 = None
        mul_305 = torch.ops.aten.mul.Tensor(mul_299, unsqueeze_189);  mul_299 = unsqueeze_189 = None
        unsqueeze_190 = torch.ops.aten.unsqueeze.default(primals_259, -1);  primals_259 = None
        unsqueeze_191 = torch.ops.aten.unsqueeze.default(unsqueeze_190, -1);  unsqueeze_190 = None
        add_235 = torch.ops.aten.add.Tensor(mul_305, unsqueeze_191);  mul_305 = unsqueeze_191 = None
        convolution_39 = torch.ops.aten.convolution.default(add_235, primals_260, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
        add_236 = torch.ops.aten.add.Tensor(primals_261, 1)
        var_mean_39 = torch.ops.aten.var_mean.correction(convolution_39, [0, 2, 3], correction = 0, keepdim = True)
        getitem_78 = var_mean_39[0]
        getitem_79 = var_mean_39[1];  var_mean_39 = None
        add_237 = torch.ops.aten.add.Tensor(getitem_78, 0.001)
        rsqrt_39 = torch.ops.aten.rsqrt.default(add_237);  add_237 = None
        sub_39 = torch.ops.aten.sub.Tensor(convolution_39, getitem_79)
        mul_306 = torch.ops.aten.mul.Tensor(sub_39, rsqrt_39);  sub_39 = None
        squeeze_117 = torch.ops.aten.squeeze.dims(getitem_79, [0, 2, 3])
        mul_307 = torch.ops.aten.mul.Tensor(squeeze_117, 0.01);  squeeze_117 = None
        mul_308 = torch.ops.aten.mul.Tensor(primals_262, 0.99)
        add_238 = torch.ops.aten.add.Tensor(mul_307, mul_308);  mul_307 = mul_308 = None
        squeeze_119 = torch.ops.aten.squeeze.dims(getitem_78, [0, 2, 3]);  getitem_78 = None
        mul_309 = torch.ops.aten.mul.Tensor(squeeze_119, 1.0103092783505154);  squeeze_119 = None
        mul_310 = torch.ops.aten.mul.Tensor(mul_309, 0.01);  mul_309 = None
        mul_311 = torch.ops.aten.mul.Tensor(primals_263, 0.99)
        add_239 = torch.ops.aten.add.Tensor(mul_310, mul_311);  mul_310 = mul_311 = None
        unsqueeze_192 = torch.ops.aten.unsqueeze.default(primals_264, -1)
        unsqueeze_193 = torch.ops.aten.unsqueeze.default(unsqueeze_192, -1);  unsqueeze_192 = None
        mul_312 = torch.ops.aten.mul.Tensor(mul_306, unsqueeze_193);  mul_306 = unsqueeze_193 = None
        unsqueeze_194 = torch.ops.aten.unsqueeze.default(primals_265, -1)
        unsqueeze_195 = torch.ops.aten.unsqueeze.default(unsqueeze_194, -1);  unsqueeze_194 = None
        add_240 = torch.ops.aten.add.Tensor(mul_312, unsqueeze_195);  mul_312 = unsqueeze_195 = None
        add_241 = torch.ops.aten.add.Tensor(add_240, 3)
        clamp_min_21 = torch.ops.aten.clamp_min.default(add_241, 0);  add_241 = None
        clamp_max_21 = torch.ops.aten.clamp_max.default(clamp_min_21, 6);  clamp_min_21 = None
        mul_313 = torch.ops.aten.mul.Tensor(add_240, clamp_max_21);  add_240 = clamp_max_21 = None
        div_21 = torch.ops.aten.div.Tensor(mul_313, 6);  mul_313 = None
        convolution_40 = torch.ops.aten.convolution.default(div_21, primals_266, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 960)
        add_242 = torch.ops.aten.add.Tensor(primals_267, 1)
        var_mean_40 = torch.ops.aten.var_mean.correction(convolution_40, [0, 2, 3], correction = 0, keepdim = True)
        getitem_80 = var_mean_40[0]
        getitem_81 = var_mean_40[1];  var_mean_40 = None
        add_243 = torch.ops.aten.add.Tensor(getitem_80, 0.001)
        rsqrt_40 = torch.ops.aten.rsqrt.default(add_243);  add_243 = None
        sub_40 = torch.ops.aten.sub.Tensor(convolution_40, getitem_81)
        mul_314 = torch.ops.aten.mul.Tensor(sub_40, rsqrt_40);  sub_40 = None
        squeeze_120 = torch.ops.aten.squeeze.dims(getitem_81, [0, 2, 3])
        mul_315 = torch.ops.aten.mul.Tensor(squeeze_120, 0.01);  squeeze_120 = None
        mul_316 = torch.ops.aten.mul.Tensor(primals_268, 0.99)
        add_244 = torch.ops.aten.add.Tensor(mul_315, mul_316);  mul_315 = mul_316 = None
        squeeze_122 = torch.ops.aten.squeeze.dims(getitem_80, [0, 2, 3]);  getitem_80 = None
        mul_317 = torch.ops.aten.mul.Tensor(squeeze_122, 1.0103092783505154);  squeeze_122 = None
        mul_318 = torch.ops.aten.mul.Tensor(mul_317, 0.01);  mul_317 = None
        mul_319 = torch.ops.aten.mul.Tensor(primals_269, 0.99)
        add_245 = torch.ops.aten.add.Tensor(mul_318, mul_319);  mul_318 = mul_319 = None
        unsqueeze_196 = torch.ops.aten.unsqueeze.default(primals_270, -1)
        unsqueeze_197 = torch.ops.aten.unsqueeze.default(unsqueeze_196, -1);  unsqueeze_196 = None
        mul_320 = torch.ops.aten.mul.Tensor(mul_314, unsqueeze_197);  mul_314 = unsqueeze_197 = None
        unsqueeze_198 = torch.ops.aten.unsqueeze.default(primals_271, -1)
        unsqueeze_199 = torch.ops.aten.unsqueeze.default(unsqueeze_198, -1);  unsqueeze_198 = None
        add_246 = torch.ops.aten.add.Tensor(mul_320, unsqueeze_199);  mul_320 = unsqueeze_199 = None
        add_247 = torch.ops.aten.add.Tensor(add_246, 3)
        clamp_min_22 = torch.ops.aten.clamp_min.default(add_247, 0);  add_247 = None
        clamp_max_22 = torch.ops.aten.clamp_max.default(clamp_min_22, 6);  clamp_min_22 = None
        mul_321 = torch.ops.aten.mul.Tensor(add_246, clamp_max_22);  add_246 = clamp_max_22 = None
        div_22 = torch.ops.aten.div.Tensor(mul_321, 6);  mul_321 = None
        mean_6 = torch.ops.aten.mean.dim(div_22, [-1, -2], True)
        view_24 = torch.ops.aten.view.default(mean_6, [2, 960]);  mean_6 = None
        unsqueeze_200 = torch.ops.aten.unsqueeze.default(view_24, 1);  view_24 = None
        view_25 = torch.ops.aten.view.default(primals_272, [240, 960])
        mul_322 = torch.ops.aten.mul.Tensor(unsqueeze_200, view_25);  view_25 = None
        sum_13 = torch.ops.aten.sum.dim_IntList(mul_322, [-1]);  mul_322 = None
        add_248 = torch.ops.aten.add.Tensor(sum_13, primals_273);  sum_13 = primals_273 = None
        unsqueeze_201 = torch.ops.aten.unsqueeze.default(add_248, 2);  add_248 = None
        unsqueeze_202 = torch.ops.aten.unsqueeze.default(unsqueeze_201, 3);  unsqueeze_201 = None
        relu_17 = torch.ops.aten.relu.default(unsqueeze_202);  unsqueeze_202 = None
        view_26 = torch.ops.aten.view.default(relu_17, [2, 240])
        unsqueeze_203 = torch.ops.aten.unsqueeze.default(view_26, 1);  view_26 = None
        view_27 = torch.ops.aten.view.default(primals_274, [960, 240])
        mul_323 = torch.ops.aten.mul.Tensor(unsqueeze_203, view_27);  unsqueeze_203 = view_27 = None
        sum_14 = torch.ops.aten.sum.dim_IntList(mul_323, [-1]);  mul_323 = None
        add_249 = torch.ops.aten.add.Tensor(sum_14, primals_275);  sum_14 = primals_275 = None
        unsqueeze_204 = torch.ops.aten.unsqueeze.default(add_249, 2);  add_249 = None
        unsqueeze_205 = torch.ops.aten.unsqueeze.default(unsqueeze_204, 3);  unsqueeze_204 = None
        add_250 = torch.ops.aten.add.Tensor(unsqueeze_205, 3)
        clamp_min_23 = torch.ops.aten.clamp_min.default(add_250, 0);  add_250 = None
        clamp_max_23 = torch.ops.aten.clamp_max.default(clamp_min_23, 6);  clamp_min_23 = None
        div_23 = torch.ops.aten.div.Tensor(clamp_max_23, 6);  clamp_max_23 = None
        mul_324 = torch.ops.aten.mul.Tensor(div_23, div_22);  div_23 = div_22 = None
        convolution_41 = torch.ops.aten.convolution.default(mul_324, primals_276, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
        add_251 = torch.ops.aten.add.Tensor(primals_277, 1)
        var_mean_41 = torch.ops.aten.var_mean.correction(convolution_41, [0, 2, 3], correction = 0, keepdim = True)
        getitem_82 = var_mean_41[0]
        getitem_83 = var_mean_41[1];  var_mean_41 = None
        add_252 = torch.ops.aten.add.Tensor(getitem_82, 0.001)
        rsqrt_41 = torch.ops.aten.rsqrt.default(add_252);  add_252 = None
        sub_41 = torch.ops.aten.sub.Tensor(convolution_41, getitem_83)
        mul_325 = torch.ops.aten.mul.Tensor(sub_41, rsqrt_41);  sub_41 = None
        squeeze_123 = torch.ops.aten.squeeze.dims(getitem_83, [0, 2, 3]);  getitem_83 = None
        squeeze_124 = torch.ops.aten.squeeze.dims(rsqrt_41, [0, 2, 3]);  rsqrt_41 = None
        mul_326 = torch.ops.aten.mul.Tensor(squeeze_123, 0.01)
        mul_327 = torch.ops.aten.mul.Tensor(primals_278, 0.99)
        add_253 = torch.ops.aten.add.Tensor(mul_326, mul_327);  mul_326 = mul_327 = None
        squeeze_125 = torch.ops.aten.squeeze.dims(getitem_82, [0, 2, 3]);  getitem_82 = None
        mul_328 = torch.ops.aten.mul.Tensor(squeeze_125, 1.0103092783505154);  squeeze_125 = None
        mul_329 = torch.ops.aten.mul.Tensor(mul_328, 0.01);  mul_328 = None
        mul_330 = torch.ops.aten.mul.Tensor(primals_279, 0.99)
        add_254 = torch.ops.aten.add.Tensor(mul_329, mul_330);  mul_329 = mul_330 = None
        unsqueeze_206 = torch.ops.aten.unsqueeze.default(primals_280, -1)
        unsqueeze_207 = torch.ops.aten.unsqueeze.default(unsqueeze_206, -1);  unsqueeze_206 = None
        mul_331 = torch.ops.aten.mul.Tensor(mul_325, unsqueeze_207);  mul_325 = unsqueeze_207 = None
        unsqueeze_208 = torch.ops.aten.unsqueeze.default(primals_281, -1);  primals_281 = None
        unsqueeze_209 = torch.ops.aten.unsqueeze.default(unsqueeze_208, -1);  unsqueeze_208 = None
        add_255 = torch.ops.aten.add.Tensor(mul_331, unsqueeze_209);  mul_331 = unsqueeze_209 = None
        add_256 = torch.ops.aten.add.Tensor(add_255, add_235);  add_255 = None
        convolution_42 = torch.ops.aten.convolution.default(add_256, primals_282, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
        add_257 = torch.ops.aten.add.Tensor(primals_283, 1)
        var_mean_42 = torch.ops.aten.var_mean.correction(convolution_42, [0, 2, 3], correction = 0, keepdim = True)
        getitem_84 = var_mean_42[0]
        getitem_85 = var_mean_42[1];  var_mean_42 = None
        add_258 = torch.ops.aten.add.Tensor(getitem_84, 0.001)
        rsqrt_42 = torch.ops.aten.rsqrt.default(add_258);  add_258 = None
        sub_42 = torch.ops.aten.sub.Tensor(convolution_42, getitem_85)
        mul_332 = torch.ops.aten.mul.Tensor(sub_42, rsqrt_42);  sub_42 = None
        squeeze_126 = torch.ops.aten.squeeze.dims(getitem_85, [0, 2, 3])
        mul_333 = torch.ops.aten.mul.Tensor(squeeze_126, 0.01);  squeeze_126 = None
        mul_334 = torch.ops.aten.mul.Tensor(primals_284, 0.99)
        add_259 = torch.ops.aten.add.Tensor(mul_333, mul_334);  mul_333 = mul_334 = None
        squeeze_128 = torch.ops.aten.squeeze.dims(getitem_84, [0, 2, 3]);  getitem_84 = None
        mul_335 = torch.ops.aten.mul.Tensor(squeeze_128, 1.0103092783505154);  squeeze_128 = None
        mul_336 = torch.ops.aten.mul.Tensor(mul_335, 0.01);  mul_335 = None
        mul_337 = torch.ops.aten.mul.Tensor(primals_285, 0.99)
        add_260 = torch.ops.aten.add.Tensor(mul_336, mul_337);  mul_336 = mul_337 = None
        unsqueeze_210 = torch.ops.aten.unsqueeze.default(primals_286, -1)
        unsqueeze_211 = torch.ops.aten.unsqueeze.default(unsqueeze_210, -1);  unsqueeze_210 = None
        mul_338 = torch.ops.aten.mul.Tensor(mul_332, unsqueeze_211);  mul_332 = unsqueeze_211 = None
        unsqueeze_212 = torch.ops.aten.unsqueeze.default(primals_287, -1)
        unsqueeze_213 = torch.ops.aten.unsqueeze.default(unsqueeze_212, -1);  unsqueeze_212 = None
        add_261 = torch.ops.aten.add.Tensor(mul_338, unsqueeze_213);  mul_338 = unsqueeze_213 = None
        add_262 = torch.ops.aten.add.Tensor(add_261, 3)
        clamp_min_24 = torch.ops.aten.clamp_min.default(add_262, 0);  add_262 = None
        clamp_max_24 = torch.ops.aten.clamp_max.default(clamp_min_24, 6);  clamp_min_24 = None
        mul_339 = torch.ops.aten.mul.Tensor(add_261, clamp_max_24);  add_261 = clamp_max_24 = None
        div_24 = torch.ops.aten.div.Tensor(mul_339, 6);  mul_339 = None
        convolution_43 = torch.ops.aten.convolution.default(div_24, primals_288, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 960)
        add_263 = torch.ops.aten.add.Tensor(primals_289, 1)
        var_mean_43 = torch.ops.aten.var_mean.correction(convolution_43, [0, 2, 3], correction = 0, keepdim = True)
        getitem_86 = var_mean_43[0]
        getitem_87 = var_mean_43[1];  var_mean_43 = None
        add_264 = torch.ops.aten.add.Tensor(getitem_86, 0.001)
        rsqrt_43 = torch.ops.aten.rsqrt.default(add_264);  add_264 = None
        sub_43 = torch.ops.aten.sub.Tensor(convolution_43, getitem_87)
        mul_340 = torch.ops.aten.mul.Tensor(sub_43, rsqrt_43);  sub_43 = None
        squeeze_129 = torch.ops.aten.squeeze.dims(getitem_87, [0, 2, 3])
        mul_341 = torch.ops.aten.mul.Tensor(squeeze_129, 0.01);  squeeze_129 = None
        mul_342 = torch.ops.aten.mul.Tensor(primals_290, 0.99)
        add_265 = torch.ops.aten.add.Tensor(mul_341, mul_342);  mul_341 = mul_342 = None
        squeeze_131 = torch.ops.aten.squeeze.dims(getitem_86, [0, 2, 3]);  getitem_86 = None
        mul_343 = torch.ops.aten.mul.Tensor(squeeze_131, 1.0103092783505154);  squeeze_131 = None
        mul_344 = torch.ops.aten.mul.Tensor(mul_343, 0.01);  mul_343 = None
        mul_345 = torch.ops.aten.mul.Tensor(primals_291, 0.99)
        add_266 = torch.ops.aten.add.Tensor(mul_344, mul_345);  mul_344 = mul_345 = None
        unsqueeze_214 = torch.ops.aten.unsqueeze.default(primals_292, -1)
        unsqueeze_215 = torch.ops.aten.unsqueeze.default(unsqueeze_214, -1);  unsqueeze_214 = None
        mul_346 = torch.ops.aten.mul.Tensor(mul_340, unsqueeze_215);  mul_340 = unsqueeze_215 = None
        unsqueeze_216 = torch.ops.aten.unsqueeze.default(primals_293, -1)
        unsqueeze_217 = torch.ops.aten.unsqueeze.default(unsqueeze_216, -1);  unsqueeze_216 = None
        add_267 = torch.ops.aten.add.Tensor(mul_346, unsqueeze_217);  mul_346 = unsqueeze_217 = None
        add_268 = torch.ops.aten.add.Tensor(add_267, 3)
        clamp_min_25 = torch.ops.aten.clamp_min.default(add_268, 0);  add_268 = None
        clamp_max_25 = torch.ops.aten.clamp_max.default(clamp_min_25, 6);  clamp_min_25 = None
        mul_347 = torch.ops.aten.mul.Tensor(add_267, clamp_max_25);  add_267 = clamp_max_25 = None
        div_25 = torch.ops.aten.div.Tensor(mul_347, 6);  mul_347 = None
        mean_7 = torch.ops.aten.mean.dim(div_25, [-1, -2], True)
        view_28 = torch.ops.aten.view.default(mean_7, [2, 960]);  mean_7 = None
        unsqueeze_218 = torch.ops.aten.unsqueeze.default(view_28, 1);  view_28 = None
        view_29 = torch.ops.aten.view.default(primals_294, [240, 960])
        mul_348 = torch.ops.aten.mul.Tensor(unsqueeze_218, view_29);  view_29 = None
        sum_15 = torch.ops.aten.sum.dim_IntList(mul_348, [-1]);  mul_348 = None
        add_269 = torch.ops.aten.add.Tensor(sum_15, primals_295);  sum_15 = primals_295 = None
        unsqueeze_219 = torch.ops.aten.unsqueeze.default(add_269, 2);  add_269 = None
        unsqueeze_220 = torch.ops.aten.unsqueeze.default(unsqueeze_219, 3);  unsqueeze_219 = None
        relu_18 = torch.ops.aten.relu.default(unsqueeze_220);  unsqueeze_220 = None
        view_30 = torch.ops.aten.view.default(relu_18, [2, 240])
        unsqueeze_221 = torch.ops.aten.unsqueeze.default(view_30, 1);  view_30 = None
        view_31 = torch.ops.aten.view.default(primals_296, [960, 240])
        mul_349 = torch.ops.aten.mul.Tensor(unsqueeze_221, view_31);  unsqueeze_221 = view_31 = None
        sum_16 = torch.ops.aten.sum.dim_IntList(mul_349, [-1]);  mul_349 = None
        add_270 = torch.ops.aten.add.Tensor(sum_16, primals_297);  sum_16 = primals_297 = None
        unsqueeze_222 = torch.ops.aten.unsqueeze.default(add_270, 2);  add_270 = None
        unsqueeze_223 = torch.ops.aten.unsqueeze.default(unsqueeze_222, 3);  unsqueeze_222 = None
        add_271 = torch.ops.aten.add.Tensor(unsqueeze_223, 3)
        clamp_min_26 = torch.ops.aten.clamp_min.default(add_271, 0);  add_271 = None
        clamp_max_26 = torch.ops.aten.clamp_max.default(clamp_min_26, 6);  clamp_min_26 = None
        div_26 = torch.ops.aten.div.Tensor(clamp_max_26, 6);  clamp_max_26 = None
        mul_350 = torch.ops.aten.mul.Tensor(div_26, div_25);  div_26 = div_25 = None
        convolution_44 = torch.ops.aten.convolution.default(mul_350, primals_298, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
        add_272 = torch.ops.aten.add.Tensor(primals_299, 1)
        var_mean_44 = torch.ops.aten.var_mean.correction(convolution_44, [0, 2, 3], correction = 0, keepdim = True)
        getitem_88 = var_mean_44[0]
        getitem_89 = var_mean_44[1];  var_mean_44 = None
        add_273 = torch.ops.aten.add.Tensor(getitem_88, 0.001)
        rsqrt_44 = torch.ops.aten.rsqrt.default(add_273);  add_273 = None
        sub_44 = torch.ops.aten.sub.Tensor(convolution_44, getitem_89)
        mul_351 = torch.ops.aten.mul.Tensor(sub_44, rsqrt_44);  sub_44 = None
        squeeze_132 = torch.ops.aten.squeeze.dims(getitem_89, [0, 2, 3]);  getitem_89 = None
        squeeze_133 = torch.ops.aten.squeeze.dims(rsqrt_44, [0, 2, 3]);  rsqrt_44 = None
        mul_352 = torch.ops.aten.mul.Tensor(squeeze_132, 0.01)
        mul_353 = torch.ops.aten.mul.Tensor(primals_300, 0.99)
        add_274 = torch.ops.aten.add.Tensor(mul_352, mul_353);  mul_352 = mul_353 = None
        squeeze_134 = torch.ops.aten.squeeze.dims(getitem_88, [0, 2, 3]);  getitem_88 = None
        mul_354 = torch.ops.aten.mul.Tensor(squeeze_134, 1.0103092783505154);  squeeze_134 = None
        mul_355 = torch.ops.aten.mul.Tensor(mul_354, 0.01);  mul_354 = None
        mul_356 = torch.ops.aten.mul.Tensor(primals_301, 0.99)
        add_275 = torch.ops.aten.add.Tensor(mul_355, mul_356);  mul_355 = mul_356 = None
        unsqueeze_224 = torch.ops.aten.unsqueeze.default(primals_302, -1)
        unsqueeze_225 = torch.ops.aten.unsqueeze.default(unsqueeze_224, -1);  unsqueeze_224 = None
        mul_357 = torch.ops.aten.mul.Tensor(mul_351, unsqueeze_225);  mul_351 = unsqueeze_225 = None
        unsqueeze_226 = torch.ops.aten.unsqueeze.default(primals_303, -1);  primals_303 = None
        unsqueeze_227 = torch.ops.aten.unsqueeze.default(unsqueeze_226, -1);  unsqueeze_226 = None
        add_276 = torch.ops.aten.add.Tensor(mul_357, unsqueeze_227);  mul_357 = unsqueeze_227 = None
        add_277 = torch.ops.aten.add.Tensor(add_276, add_256);  add_276 = None
        convolution_45 = torch.ops.aten.convolution.default(add_277, primals_304, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1)
        add_278 = torch.ops.aten.add.Tensor(primals_305, 1)
        var_mean_45 = torch.ops.aten.var_mean.correction(convolution_45, [0, 2, 3], correction = 0, keepdim = True)
        getitem_90 = var_mean_45[0]
        getitem_91 = var_mean_45[1];  var_mean_45 = None
        add_279 = torch.ops.aten.add.Tensor(getitem_90, 0.001)
        rsqrt_45 = torch.ops.aten.rsqrt.default(add_279);  add_279 = None
        sub_45 = torch.ops.aten.sub.Tensor(convolution_45, getitem_91)
        mul_358 = torch.ops.aten.mul.Tensor(sub_45, rsqrt_45);  sub_45 = None
        squeeze_135 = torch.ops.aten.squeeze.dims(getitem_91, [0, 2, 3])
        mul_359 = torch.ops.aten.mul.Tensor(squeeze_135, 0.01);  squeeze_135 = None
        mul_360 = torch.ops.aten.mul.Tensor(primals_306, 0.99)
        add_280 = torch.ops.aten.add.Tensor(mul_359, mul_360);  mul_359 = mul_360 = None
        squeeze_137 = torch.ops.aten.squeeze.dims(getitem_90, [0, 2, 3]);  getitem_90 = None
        mul_361 = torch.ops.aten.mul.Tensor(squeeze_137, 1.0103092783505154);  squeeze_137 = None
        mul_362 = torch.ops.aten.mul.Tensor(mul_361, 0.01);  mul_361 = None
        mul_363 = torch.ops.aten.mul.Tensor(primals_307, 0.99)
        add_281 = torch.ops.aten.add.Tensor(mul_362, mul_363);  mul_362 = mul_363 = None
        unsqueeze_228 = torch.ops.aten.unsqueeze.default(primals_308, -1)
        unsqueeze_229 = torch.ops.aten.unsqueeze.default(unsqueeze_228, -1);  unsqueeze_228 = None
        mul_364 = torch.ops.aten.mul.Tensor(mul_358, unsqueeze_229);  mul_358 = unsqueeze_229 = None
        unsqueeze_230 = torch.ops.aten.unsqueeze.default(primals_309, -1)
        unsqueeze_231 = torch.ops.aten.unsqueeze.default(unsqueeze_230, -1);  unsqueeze_230 = None
        add_282 = torch.ops.aten.add.Tensor(mul_364, unsqueeze_231);  mul_364 = unsqueeze_231 = None
        add_283 = torch.ops.aten.add.Tensor(add_282, 3)
        clamp_min_27 = torch.ops.aten.clamp_min.default(add_283, 0);  add_283 = None
        clamp_max_27 = torch.ops.aten.clamp_max.default(clamp_min_27, 6);  clamp_min_27 = None
        mul_365 = torch.ops.aten.mul.Tensor(add_282, clamp_max_27);  add_282 = clamp_max_27 = None
        div_27 = torch.ops.aten.div.Tensor(mul_365, 6);  mul_365 = None
        mean_8 = torch.ops.aten.mean.dim(div_27, [-1, -2], True);  div_27 = None
        view_32 = torch.ops.aten.view.default(mean_8, [2, 960]);  mean_8 = None
        permute = torch.ops.aten.permute.default(primals_310, [1, 0])
        addmm = torch.ops.aten.addmm.default(primals_311, view_32, permute);  primals_311 = permute = None
        add_284 = torch.ops.aten.add.Tensor(addmm, 3)
        clamp_min_28 = torch.ops.aten.clamp_min.default(add_284, 0);  add_284 = None
        clamp_max_28 = torch.ops.aten.clamp_max.default(clamp_min_28, 6);  clamp_min_28 = None
        mul_366 = torch.ops.aten.mul.Tensor(addmm, clamp_max_28);  clamp_max_28 = None
        div_28 = torch.ops.aten.div.Tensor(mul_366, 6);  mul_366 = None
        inductor_seeds_default = torch.ops.prims.inductor_seeds.default(1, device(type='cuda', index=0))
        inductor_lookup_seed_default = torch.ops.prims.inductor_lookup_seed.default(inductor_seeds_default, 0);  inductor_seeds_default = None
        inductor_random_default = torch.ops.prims.inductor_random.default([2, 1280], inductor_lookup_seed_default, 'rand');  inductor_lookup_seed_default = None
        lt = torch.ops.aten.lt.Scalar(inductor_random_default, 0.8);  inductor_random_default = None
        convert_element_type = torch.ops.prims.convert_element_type.default(lt, torch.float32)
        div_29 = torch.ops.aten.div.Scalar(convert_element_type, 0.8);  convert_element_type = None
        mul_367 = torch.ops.aten.mul.Tensor(div_28, div_29);  div_28 = div_29 = None
        permute_1 = torch.ops.aten.permute.default(primals_312, [1, 0])
        addmm_1 = torch.ops.aten.addmm.default(primals_313, mul_367, permute_1);  primals_313 = permute_1 = None
        unsqueeze_244 = torch.ops.aten.unsqueeze.default(squeeze_132, 0);  squeeze_132 = None
        unsqueeze_245 = torch.ops.aten.unsqueeze.default(unsqueeze_244, 2);  unsqueeze_244 = None
        unsqueeze_246 = torch.ops.aten.unsqueeze.default(unsqueeze_245, 3);  unsqueeze_245 = None
        unsqueeze_282 = torch.ops.aten.unsqueeze.default(squeeze_123, 0);  squeeze_123 = None
        unsqueeze_283 = torch.ops.aten.unsqueeze.default(unsqueeze_282, 2);  unsqueeze_282 = None
        unsqueeze_284 = torch.ops.aten.unsqueeze.default(unsqueeze_283, 3);  unsqueeze_283 = None
        unsqueeze_320 = torch.ops.aten.unsqueeze.default(squeeze_114, 0);  squeeze_114 = None
        unsqueeze_321 = torch.ops.aten.unsqueeze.default(unsqueeze_320, 2);  unsqueeze_320 = None
        unsqueeze_322 = torch.ops.aten.unsqueeze.default(unsqueeze_321, 3);  unsqueeze_321 = None
        unsqueeze_358 = torch.ops.aten.unsqueeze.default(squeeze_105, 0);  squeeze_105 = None
        unsqueeze_359 = torch.ops.aten.unsqueeze.default(unsqueeze_358, 2);  unsqueeze_358 = None
        unsqueeze_360 = torch.ops.aten.unsqueeze.default(unsqueeze_359, 3);  unsqueeze_359 = None
        unsqueeze_396 = torch.ops.aten.unsqueeze.default(squeeze_96, 0);  squeeze_96 = None
        unsqueeze_397 = torch.ops.aten.unsqueeze.default(unsqueeze_396, 2);  unsqueeze_396 = None
        unsqueeze_398 = torch.ops.aten.unsqueeze.default(unsqueeze_397, 3);  unsqueeze_397 = None
        unsqueeze_434 = torch.ops.aten.unsqueeze.default(squeeze_87, 0);  squeeze_87 = None
        unsqueeze_435 = torch.ops.aten.unsqueeze.default(unsqueeze_434, 2);  unsqueeze_434 = None
        unsqueeze_436 = torch.ops.aten.unsqueeze.default(unsqueeze_435, 3);  unsqueeze_435 = None
        unsqueeze_470 = torch.ops.aten.unsqueeze.default(squeeze_78, 0);  squeeze_78 = None
        unsqueeze_471 = torch.ops.aten.unsqueeze.default(unsqueeze_470, 2);  unsqueeze_470 = None
        unsqueeze_472 = torch.ops.aten.unsqueeze.default(unsqueeze_471, 3);  unsqueeze_471 = None
        unsqueeze_506 = torch.ops.aten.unsqueeze.default(squeeze_69, 0);  squeeze_69 = None
        unsqueeze_507 = torch.ops.aten.unsqueeze.default(unsqueeze_506, 2);  unsqueeze_506 = None
        unsqueeze_508 = torch.ops.aten.unsqueeze.default(unsqueeze_507, 3);  unsqueeze_507 = None
        unsqueeze_542 = torch.ops.aten.unsqueeze.default(squeeze_60, 0);  squeeze_60 = None
        unsqueeze_543 = torch.ops.aten.unsqueeze.default(unsqueeze_542, 2);  unsqueeze_542 = None
        unsqueeze_544 = torch.ops.aten.unsqueeze.default(unsqueeze_543, 3);  unsqueeze_543 = None
        unsqueeze_578 = torch.ops.aten.unsqueeze.default(squeeze_51, 0);  squeeze_51 = None
        unsqueeze_579 = torch.ops.aten.unsqueeze.default(unsqueeze_578, 2);  unsqueeze_578 = None
        unsqueeze_580 = torch.ops.aten.unsqueeze.default(unsqueeze_579, 3);  unsqueeze_579 = None
        unsqueeze_604 = torch.ops.aten.unsqueeze.default(squeeze_45, 0);  squeeze_45 = None
        unsqueeze_605 = torch.ops.aten.unsqueeze.default(unsqueeze_604, 2);  unsqueeze_604 = None
        unsqueeze_606 = torch.ops.aten.unsqueeze.default(unsqueeze_605, 3);  unsqueeze_605 = None
        unsqueeze_616 = torch.ops.aten.unsqueeze.default(squeeze_42, 0);  squeeze_42 = None
        unsqueeze_617 = torch.ops.aten.unsqueeze.default(unsqueeze_616, 2);  unsqueeze_616 = None
        unsqueeze_618 = torch.ops.aten.unsqueeze.default(unsqueeze_617, 3);  unsqueeze_617 = None
        unsqueeze_642 = torch.ops.aten.unsqueeze.default(squeeze_36, 0);  squeeze_36 = None
        unsqueeze_643 = torch.ops.aten.unsqueeze.default(unsqueeze_642, 2);  unsqueeze_642 = None
        unsqueeze_644 = torch.ops.aten.unsqueeze.default(unsqueeze_643, 3);  unsqueeze_643 = None
        unsqueeze_654 = torch.ops.aten.unsqueeze.default(squeeze_33, 0);  squeeze_33 = None
        unsqueeze_655 = torch.ops.aten.unsqueeze.default(unsqueeze_654, 2);  unsqueeze_654 = None
        unsqueeze_656 = torch.ops.aten.unsqueeze.default(unsqueeze_655, 3);  unsqueeze_655 = None
        unsqueeze_680 = torch.ops.aten.unsqueeze.default(squeeze_27, 0);  squeeze_27 = None
        unsqueeze_681 = torch.ops.aten.unsqueeze.default(unsqueeze_680, 2);  unsqueeze_680 = None
        unsqueeze_682 = torch.ops.aten.unsqueeze.default(unsqueeze_681, 3);  unsqueeze_681 = None
        unsqueeze_692 = torch.ops.aten.unsqueeze.default(squeeze_24, 0);  squeeze_24 = None
        unsqueeze_693 = torch.ops.aten.unsqueeze.default(unsqueeze_692, 2);  unsqueeze_692 = None
        unsqueeze_694 = torch.ops.aten.unsqueeze.default(unsqueeze_693, 3);  unsqueeze_693 = None
        unsqueeze_704 = torch.ops.aten.unsqueeze.default(squeeze_21, 0);  squeeze_21 = None
        unsqueeze_705 = torch.ops.aten.unsqueeze.default(unsqueeze_704, 2);  unsqueeze_704 = None
        unsqueeze_706 = torch.ops.aten.unsqueeze.default(unsqueeze_705, 3);  unsqueeze_705 = None
        unsqueeze_716 = torch.ops.aten.unsqueeze.default(squeeze_18, 0);  squeeze_18 = None
        unsqueeze_717 = torch.ops.aten.unsqueeze.default(unsqueeze_716, 2);  unsqueeze_716 = None
        unsqueeze_718 = torch.ops.aten.unsqueeze.default(unsqueeze_717, 3);  unsqueeze_717 = None
        unsqueeze_728 = torch.ops.aten.unsqueeze.default(squeeze_15, 0);  squeeze_15 = None
        unsqueeze_729 = torch.ops.aten.unsqueeze.default(unsqueeze_728, 2);  unsqueeze_728 = None
        unsqueeze_730 = torch.ops.aten.unsqueeze.default(unsqueeze_729, 3);  unsqueeze_729 = None
        unsqueeze_740 = torch.ops.aten.unsqueeze.default(squeeze_12, 0);  squeeze_12 = None
        unsqueeze_741 = torch.ops.aten.unsqueeze.default(unsqueeze_740, 2);  unsqueeze_740 = None
        unsqueeze_742 = torch.ops.aten.unsqueeze.default(unsqueeze_741, 3);  unsqueeze_741 = None
        unsqueeze_752 = torch.ops.aten.unsqueeze.default(squeeze_9, 0);  squeeze_9 = None
        unsqueeze_753 = torch.ops.aten.unsqueeze.default(unsqueeze_752, 2);  unsqueeze_752 = None
        unsqueeze_754 = torch.ops.aten.unsqueeze.default(unsqueeze_753, 3);  unsqueeze_753 = None
        unsqueeze_764 = torch.ops.aten.unsqueeze.default(squeeze_6, 0);  squeeze_6 = None
        unsqueeze_765 = torch.ops.aten.unsqueeze.default(unsqueeze_764, 2);  unsqueeze_764 = None
        unsqueeze_766 = torch.ops.aten.unsqueeze.default(unsqueeze_765, 3);  unsqueeze_765 = None
        unsqueeze_776 = torch.ops.aten.unsqueeze.default(squeeze_3, 0);  squeeze_3 = None
        unsqueeze_777 = torch.ops.aten.unsqueeze.default(unsqueeze_776, 2);  unsqueeze_776 = None
        unsqueeze_778 = torch.ops.aten.unsqueeze.default(unsqueeze_777, 3);  unsqueeze_777 = None
        copy_ = torch.ops.aten.copy_.default(primals_3, add);  primals_3 = add = copy_ = None
        copy__1 = torch.ops.aten.copy_.default(primals_4, add_2);  primals_4 = add_2 = copy__1 = None
        copy__2 = torch.ops.aten.copy_.default(primals_5, add_3);  primals_5 = add_3 = copy__2 = None
        copy__3 = torch.ops.aten.copy_.default(primals_9, add_6);  primals_9 = add_6 = copy__3 = None
        copy__4 = torch.ops.aten.copy_.default(primals_10, add_8);  primals_10 = add_8 = copy__4 = None
        copy__5 = torch.ops.aten.copy_.default(primals_11, add_9);  primals_11 = add_9 = copy__5 = None
        copy__6 = torch.ops.aten.copy_.default(primals_15, add_11);  primals_15 = add_11 = copy__6 = None
        copy__7 = torch.ops.aten.copy_.default(primals_16, add_13);  primals_16 = add_13 = copy__7 = None
        copy__8 = torch.ops.aten.copy_.default(primals_17, add_14);  primals_17 = add_14 = copy__8 = None
        copy__9 = torch.ops.aten.copy_.default(primals_21, add_17);  primals_21 = add_17 = copy__9 = None
        copy__10 = torch.ops.aten.copy_.default(primals_22, add_19);  primals_22 = add_19 = copy__10 = None
        copy__11 = torch.ops.aten.copy_.default(primals_23, add_20);  primals_23 = add_20 = copy__11 = None
        copy__12 = torch.ops.aten.copy_.default(primals_27, add_22);  primals_27 = add_22 = copy__12 = None
        copy__13 = torch.ops.aten.copy_.default(primals_28, add_24);  primals_28 = add_24 = copy__13 = None
        copy__14 = torch.ops.aten.copy_.default(primals_29, add_25);  primals_29 = add_25 = copy__14 = None
        copy__15 = torch.ops.aten.copy_.default(primals_33, add_27);  primals_33 = add_27 = copy__15 = None
        copy__16 = torch.ops.aten.copy_.default(primals_34, add_29);  primals_34 = add_29 = copy__16 = None
        copy__17 = torch.ops.aten.copy_.default(primals_35, add_30);  primals_35 = add_30 = copy__17 = None
        copy__18 = torch.ops.aten.copy_.default(primals_39, add_32);  primals_39 = add_32 = copy__18 = None
        copy__19 = torch.ops.aten.copy_.default(primals_40, add_34);  primals_40 = add_34 = copy__19 = None
        copy__20 = torch.ops.aten.copy_.default(primals_41, add_35);  primals_41 = add_35 = copy__20 = None
        copy__21 = torch.ops.aten.copy_.default(primals_45, add_37);  primals_45 = add_37 = copy__21 = None
        copy__22 = torch.ops.aten.copy_.default(primals_46, add_39);  primals_46 = add_39 = copy__22 = None
        copy__23 = torch.ops.aten.copy_.default(primals_47, add_40);  primals_47 = add_40 = copy__23 = None
        copy__24 = torch.ops.aten.copy_.default(primals_51, add_42);  primals_51 = add_42 = copy__24 = None
        copy__25 = torch.ops.aten.copy_.default(primals_52, add_44);  primals_52 = add_44 = copy__25 = None
        copy__26 = torch.ops.aten.copy_.default(primals_53, add_45);  primals_53 = add_45 = copy__26 = None
        copy__27 = torch.ops.aten.copy_.default(primals_57, add_48);  primals_57 = add_48 = copy__27 = None
        copy__28 = torch.ops.aten.copy_.default(primals_58, add_50);  primals_58 = add_50 = copy__28 = None
        copy__29 = torch.ops.aten.copy_.default(primals_59, add_51);  primals_59 = add_51 = copy__29 = None
        copy__30 = torch.ops.aten.copy_.default(primals_63, add_53);  primals_63 = add_53 = copy__30 = None
        copy__31 = torch.ops.aten.copy_.default(primals_64, add_55);  primals_64 = add_55 = copy__31 = None
        copy__32 = torch.ops.aten.copy_.default(primals_65, add_56);  primals_65 = add_56 = copy__32 = None
        copy__33 = torch.ops.aten.copy_.default(primals_73, add_61);  primals_73 = add_61 = copy__33 = None
        copy__34 = torch.ops.aten.copy_.default(primals_74, add_63);  primals_74 = add_63 = copy__34 = None
        copy__35 = torch.ops.aten.copy_.default(primals_75, add_64);  primals_75 = add_64 = copy__35 = None
        copy__36 = torch.ops.aten.copy_.default(primals_79, add_66);  primals_79 = add_66 = copy__36 = None
        copy__37 = torch.ops.aten.copy_.default(primals_80, add_68);  primals_80 = add_68 = copy__37 = None
        copy__38 = torch.ops.aten.copy_.default(primals_81, add_69);  primals_81 = add_69 = copy__38 = None
        copy__39 = torch.ops.aten.copy_.default(primals_85, add_71);  primals_85 = add_71 = copy__39 = None
        copy__40 = torch.ops.aten.copy_.default(primals_86, add_73);  primals_86 = add_73 = copy__40 = None
        copy__41 = torch.ops.aten.copy_.default(primals_87, add_74);  primals_87 = add_74 = copy__41 = None
        copy__42 = torch.ops.aten.copy_.default(primals_95, add_79);  primals_95 = add_79 = copy__42 = None
        copy__43 = torch.ops.aten.copy_.default(primals_96, add_81);  primals_96 = add_81 = copy__43 = None
        copy__44 = torch.ops.aten.copy_.default(primals_97, add_82);  primals_97 = add_82 = copy__44 = None
        copy__45 = torch.ops.aten.copy_.default(primals_101, add_85);  primals_101 = add_85 = copy__45 = None
        copy__46 = torch.ops.aten.copy_.default(primals_102, add_87);  primals_102 = add_87 = copy__46 = None
        copy__47 = torch.ops.aten.copy_.default(primals_103, add_88);  primals_103 = add_88 = copy__47 = None
        copy__48 = torch.ops.aten.copy_.default(primals_107, add_90);  primals_107 = add_90 = copy__48 = None
        copy__49 = torch.ops.aten.copy_.default(primals_108, add_92);  primals_108 = add_92 = copy__49 = None
        copy__50 = torch.ops.aten.copy_.default(primals_109, add_93);  primals_109 = add_93 = copy__50 = None
        copy__51 = torch.ops.aten.copy_.default(primals_117, add_98);  primals_117 = add_98 = copy__51 = None
        copy__52 = torch.ops.aten.copy_.default(primals_118, add_100);  primals_118 = add_100 = copy__52 = None
        copy__53 = torch.ops.aten.copy_.default(primals_119, add_101);  primals_119 = add_101 = copy__53 = None
        copy__54 = torch.ops.aten.copy_.default(primals_123, add_104);  primals_123 = add_104 = copy__54 = None
        copy__55 = torch.ops.aten.copy_.default(primals_124, add_106);  primals_124 = add_106 = copy__55 = None
        copy__56 = torch.ops.aten.copy_.default(primals_125, add_107);  primals_125 = add_107 = copy__56 = None
        copy__57 = torch.ops.aten.copy_.default(primals_129, add_110);  primals_129 = add_110 = copy__57 = None
        copy__58 = torch.ops.aten.copy_.default(primals_130, add_112);  primals_130 = add_112 = copy__58 = None
        copy__59 = torch.ops.aten.copy_.default(primals_131, add_113);  primals_131 = add_113 = copy__59 = None
        copy__60 = torch.ops.aten.copy_.default(primals_135, add_116);  primals_135 = add_116 = copy__60 = None
        copy__61 = torch.ops.aten.copy_.default(primals_136, add_118);  primals_136 = add_118 = copy__61 = None
        copy__62 = torch.ops.aten.copy_.default(primals_137, add_119);  primals_137 = add_119 = copy__62 = None
        copy__63 = torch.ops.aten.copy_.default(primals_141, add_121);  primals_141 = add_121 = copy__63 = None
        copy__64 = torch.ops.aten.copy_.default(primals_142, add_123);  primals_142 = add_123 = copy__64 = None
        copy__65 = torch.ops.aten.copy_.default(primals_143, add_124);  primals_143 = add_124 = copy__65 = None
        copy__66 = torch.ops.aten.copy_.default(primals_147, add_127);  primals_147 = add_127 = copy__66 = None
        copy__67 = torch.ops.aten.copy_.default(primals_148, add_129);  primals_148 = add_129 = copy__67 = None
        copy__68 = torch.ops.aten.copy_.default(primals_149, add_130);  primals_149 = add_130 = copy__68 = None
        copy__69 = torch.ops.aten.copy_.default(primals_153, add_133);  primals_153 = add_133 = copy__69 = None
        copy__70 = torch.ops.aten.copy_.default(primals_154, add_135);  primals_154 = add_135 = copy__70 = None
        copy__71 = torch.ops.aten.copy_.default(primals_155, add_136);  primals_155 = add_136 = copy__71 = None
        copy__72 = torch.ops.aten.copy_.default(primals_159, add_139);  primals_159 = add_139 = copy__72 = None
        copy__73 = torch.ops.aten.copy_.default(primals_160, add_141);  primals_160 = add_141 = copy__73 = None
        copy__74 = torch.ops.aten.copy_.default(primals_161, add_142);  primals_161 = add_142 = copy__74 = None
        copy__75 = torch.ops.aten.copy_.default(primals_165, add_145);  primals_165 = add_145 = copy__75 = None
        copy__76 = torch.ops.aten.copy_.default(primals_166, add_147);  primals_166 = add_147 = copy__76 = None
        copy__77 = torch.ops.aten.copy_.default(primals_167, add_148);  primals_167 = add_148 = copy__77 = None
        copy__78 = torch.ops.aten.copy_.default(primals_171, add_151);  primals_171 = add_151 = copy__78 = None
        copy__79 = torch.ops.aten.copy_.default(primals_172, add_153);  primals_172 = add_153 = copy__79 = None
        copy__80 = torch.ops.aten.copy_.default(primals_173, add_154);  primals_173 = add_154 = copy__80 = None
        copy__81 = torch.ops.aten.copy_.default(primals_177, add_157);  primals_177 = add_157 = copy__81 = None
        copy__82 = torch.ops.aten.copy_.default(primals_178, add_159);  primals_178 = add_159 = copy__82 = None
        copy__83 = torch.ops.aten.copy_.default(primals_179, add_160);  primals_179 = add_160 = copy__83 = None
        copy__84 = torch.ops.aten.copy_.default(primals_183, add_163);  primals_183 = add_163 = copy__84 = None
        copy__85 = torch.ops.aten.copy_.default(primals_184, add_165);  primals_184 = add_165 = copy__85 = None
        copy__86 = torch.ops.aten.copy_.default(primals_185, add_166);  primals_185 = add_166 = copy__86 = None
        copy__87 = torch.ops.aten.copy_.default(primals_189, add_169);  primals_189 = add_169 = copy__87 = None
        copy__88 = torch.ops.aten.copy_.default(primals_190, add_171);  primals_190 = add_171 = copy__88 = None
        copy__89 = torch.ops.aten.copy_.default(primals_191, add_172);  primals_191 = add_172 = copy__89 = None
        copy__90 = torch.ops.aten.copy_.default(primals_195, add_175);  primals_195 = add_175 = copy__90 = None
        copy__91 = torch.ops.aten.copy_.default(primals_196, add_177);  primals_196 = add_177 = copy__91 = None
        copy__92 = torch.ops.aten.copy_.default(primals_197, add_178);  primals_197 = add_178 = copy__92 = None
        copy__93 = torch.ops.aten.copy_.default(primals_201, add_181);  primals_201 = add_181 = copy__93 = None
        copy__94 = torch.ops.aten.copy_.default(primals_202, add_183);  primals_202 = add_183 = copy__94 = None
        copy__95 = torch.ops.aten.copy_.default(primals_203, add_184);  primals_203 = add_184 = copy__95 = None
        copy__96 = torch.ops.aten.copy_.default(primals_211, add_190);  primals_211 = add_190 = copy__96 = None
        copy__97 = torch.ops.aten.copy_.default(primals_212, add_192);  primals_212 = add_192 = copy__97 = None
        copy__98 = torch.ops.aten.copy_.default(primals_213, add_193);  primals_213 = add_193 = copy__98 = None
        copy__99 = torch.ops.aten.copy_.default(primals_217, add_195);  primals_217 = add_195 = copy__99 = None
        copy__100 = torch.ops.aten.copy_.default(primals_218, add_197);  primals_218 = add_197 = copy__100 = None
        copy__101 = torch.ops.aten.copy_.default(primals_219, add_198);  primals_219 = add_198 = copy__101 = None
        copy__102 = torch.ops.aten.copy_.default(primals_223, add_201);  primals_223 = add_201 = copy__102 = None
        copy__103 = torch.ops.aten.copy_.default(primals_224, add_203);  primals_224 = add_203 = copy__103 = None
        copy__104 = torch.ops.aten.copy_.default(primals_225, add_204);  primals_225 = add_204 = copy__104 = None
        copy__105 = torch.ops.aten.copy_.default(primals_233, add_210);  primals_233 = add_210 = copy__105 = None
        copy__106 = torch.ops.aten.copy_.default(primals_234, add_212);  primals_234 = add_212 = copy__106 = None
        copy__107 = torch.ops.aten.copy_.default(primals_235, add_213);  primals_235 = add_213 = copy__107 = None
        copy__108 = torch.ops.aten.copy_.default(primals_239, add_216);  primals_239 = add_216 = copy__108 = None
        copy__109 = torch.ops.aten.copy_.default(primals_240, add_218);  primals_240 = add_218 = copy__109 = None
        copy__110 = torch.ops.aten.copy_.default(primals_241, add_219);  primals_241 = add_219 = copy__110 = None
        copy__111 = torch.ops.aten.copy_.default(primals_245, add_222);  primals_245 = add_222 = copy__111 = None
        copy__112 = torch.ops.aten.copy_.default(primals_246, add_224);  primals_246 = add_224 = copy__112 = None
        copy__113 = torch.ops.aten.copy_.default(primals_247, add_225);  primals_247 = add_225 = copy__113 = None
        copy__114 = torch.ops.aten.copy_.default(primals_255, add_231);  primals_255 = add_231 = copy__114 = None
        copy__115 = torch.ops.aten.copy_.default(primals_256, add_233);  primals_256 = add_233 = copy__115 = None
        copy__116 = torch.ops.aten.copy_.default(primals_257, add_234);  primals_257 = add_234 = copy__116 = None
        copy__117 = torch.ops.aten.copy_.default(primals_261, add_236);  primals_261 = add_236 = copy__117 = None
        copy__118 = torch.ops.aten.copy_.default(primals_262, add_238);  primals_262 = add_238 = copy__118 = None
        copy__119 = torch.ops.aten.copy_.default(primals_263, add_239);  primals_263 = add_239 = copy__119 = None
        copy__120 = torch.ops.aten.copy_.default(primals_267, add_242);  primals_267 = add_242 = copy__120 = None
        copy__121 = torch.ops.aten.copy_.default(primals_268, add_244);  primals_268 = add_244 = copy__121 = None
        copy__122 = torch.ops.aten.copy_.default(primals_269, add_245);  primals_269 = add_245 = copy__122 = None
        copy__123 = torch.ops.aten.copy_.default(primals_277, add_251);  primals_277 = add_251 = copy__123 = None
        copy__124 = torch.ops.aten.copy_.default(primals_278, add_253);  primals_278 = add_253 = copy__124 = None
        copy__125 = torch.ops.aten.copy_.default(primals_279, add_254);  primals_279 = add_254 = copy__125 = None
        copy__126 = torch.ops.aten.copy_.default(primals_283, add_257);  primals_283 = add_257 = copy__126 = None
        copy__127 = torch.ops.aten.copy_.default(primals_284, add_259);  primals_284 = add_259 = copy__127 = None
        copy__128 = torch.ops.aten.copy_.default(primals_285, add_260);  primals_285 = add_260 = copy__128 = None
        copy__129 = torch.ops.aten.copy_.default(primals_289, add_263);  primals_289 = add_263 = copy__129 = None
        copy__130 = torch.ops.aten.copy_.default(primals_290, add_265);  primals_290 = add_265 = copy__130 = None
        copy__131 = torch.ops.aten.copy_.default(primals_291, add_266);  primals_291 = add_266 = copy__131 = None
        copy__132 = torch.ops.aten.copy_.default(primals_299, add_272);  primals_299 = add_272 = copy__132 = None
        copy__133 = torch.ops.aten.copy_.default(primals_300, add_274);  primals_300 = add_274 = copy__133 = None
        copy__134 = torch.ops.aten.copy_.default(primals_301, add_275);  primals_301 = add_275 = copy__134 = None
        copy__135 = torch.ops.aten.copy_.default(primals_305, add_278);  primals_305 = add_278 = copy__135 = None
        copy__136 = torch.ops.aten.copy_.default(primals_306, add_280);  primals_306 = add_280 = copy__136 = None
        copy__137 = torch.ops.aten.copy_.default(primals_307, add_281);  primals_307 = add_281 = copy__137 = None
        return (addmm_1, primals_1, primals_2, primals_6, primals_7, primals_8, primals_12, primals_14, primals_18, primals_20, primals_24, primals_26, primals_30, primals_32, primals_36, primals_38, primals_42, primals_44, primals_48, primals_50, primals_54, primals_56, primals_60, primals_62, primals_66, primals_67, primals_68, primals_70, primals_72, primals_76, primals_78, primals_82, primals_84, primals_88, primals_89, primals_90, primals_92, primals_94, primals_98, primals_100, primals_104, primals_106, primals_110, primals_111, primals_112, primals_114, primals_116, primals_120, primals_122, primals_126, primals_127, primals_128, primals_132, primals_133, primals_134, primals_138, primals_140, primals_144, primals_145, primals_146, primals_150, primals_151, primals_152, primals_156, primals_158, primals_162, primals_163, primals_164, primals_168, primals_169, primals_170, primals_174, primals_176, primals_180, primals_181, primals_182, primals_186, primals_187, primals_188, primals_192, primals_194, primals_198, primals_199, primals_200, primals_204, primals_205, primals_206, primals_208, primals_210, primals_214, primals_216, primals_220, primals_221, primals_222, primals_226, primals_227, primals_228, primals_230, primals_232, primals_236, primals_238, primals_242, primals_243, primals_244, primals_248, primals_249, primals_250, primals_252, primals_254, primals_258, primals_260, primals_264, primals_265, primals_266, primals_270, primals_271, primals_272, primals_274, primals_276, primals_280, primals_282, primals_286, primals_287, primals_288, primals_292, primals_293, primals_294, primals_296, primals_298, primals_302, primals_304, primals_308, primals_309, primals_310, primals_312, convolution, getitem_1, rsqrt, div, convolution_1, squeeze_4, relu, convolution_2, squeeze_7, add_16, convolution_3, squeeze_10, relu_1, convolution_4, squeeze_13, relu_2, convolution_5, squeeze_16, add_31, convolution_6, squeeze_19, relu_3, convolution_7, squeeze_22, relu_4, convolution_8, squeeze_25, add_47, convolution_9, squeeze_28, relu_5, convolution_10, getitem_21, rsqrt_10, unsqueeze_44, relu_7, unsqueeze_49, mul_80, convolution_11, squeeze_34, add_65, convolution_12, squeeze_37, relu_8, convolution_13, getitem_27, rsqrt_13, unsqueeze_62, relu_10, unsqueeze_67, mul_104, convolution_14, squeeze_43, add_84, convolution_15, squeeze_46, relu_11, convolution_16, getitem_33, rsqrt_16, unsqueeze_80, relu_13, unsqueeze_85, mul_128, convolution_17, squeeze_52, add_103, convolution_18, getitem_37, rsqrt_18, div_4, convolution_19, getitem_39, rsqrt_19, div_5, convolution_20, squeeze_61, add_120, convolution_21, getitem_43, rsqrt_21, div_6, convolution_22, getitem_45, rsqrt_22, div_7, convolution_23, squeeze_70, add_138, convolution_24, getitem_49, rsqrt_24, div_8, convolution_25, getitem_51, rsqrt_25, div_9, convolution_26, squeeze_79, add_156, convolution_27, getitem_55, rsqrt_27, div_10, convolution_28, getitem_57, rsqrt_28, div_11, convolution_29, squeeze_88, add_174, convolution_30, getitem_61, rsqrt_30, div_12, convolution_31, getitem_63, rsqrt_31, unsqueeze_146, relu_14, unsqueeze_151, mul_246, convolution_32, squeeze_97, add_194, convolution_33, getitem_67, rsqrt_33, div_15, convolution_34, getitem_69, rsqrt_34, unsqueeze_164, relu_15, unsqueeze_169, mul_272, convolution_35, squeeze_106, add_215, convolution_36, getitem_73, rsqrt_36, div_18, convolution_37, getitem_75, rsqrt_37, unsqueeze_182, relu_16, unsqueeze_187, mul_298, convolution_38, squeeze_115, add_235, convolution_39, getitem_79, rsqrt_39, div_21, convolution_40, getitem_81, rsqrt_40, unsqueeze_200, relu_17, unsqueeze_205, mul_324, convolution_41, squeeze_124, add_256, convolution_42, getitem_85, rsqrt_42, div_24, convolution_43, getitem_87, rsqrt_43, unsqueeze_218, relu_18, unsqueeze_223, mul_350, convolution_44, squeeze_133, add_277, convolution_45, getitem_91, rsqrt_45, view_32, addmm, lt, mul_367, unsqueeze_246, unsqueeze_284, unsqueeze_322, unsqueeze_360, unsqueeze_398, unsqueeze_436, unsqueeze_472, unsqueeze_508, unsqueeze_544, unsqueeze_580, unsqueeze_606, unsqueeze_618, unsqueeze_644, unsqueeze_656, unsqueeze_682, unsqueeze_694, unsqueeze_706, unsqueeze_718, unsqueeze_730, unsqueeze_742, unsqueeze_754, unsqueeze_766, unsqueeze_778)

def load_args(reader):
    buf0 = reader.storage(None, 1728, device=device(type='cuda', index=0))
    reader.tensor(buf0, (16, 3, 3, 3), is_leaf=True)  # primals_1
    buf1 = reader.storage(None, 1204224, device=device(type='cuda', index=0))
    reader.tensor(buf1, (2, 3, 224, 224), is_leaf=True)  # primals_2
    buf2 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf2, (), dtype=torch.int64, is_leaf=True)  # primals_3
    buf3 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf3, (16,), is_leaf=True)  # primals_4
    buf4 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf4, (16,), is_leaf=True)  # primals_5
    buf5 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf5, (16,), is_leaf=True)  # primals_6
    buf6 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf6, (16,), is_leaf=True)  # primals_7
    buf7 = reader.storage(None, 576, device=device(type='cuda', index=0))
    reader.tensor(buf7, (16, 1, 3, 3), is_leaf=True)  # primals_8
    buf8 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf8, (), dtype=torch.int64, is_leaf=True)  # primals_9
    buf9 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf9, (16,), is_leaf=True)  # primals_10
    buf10 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf10, (16,), is_leaf=True)  # primals_11
    buf11 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf11, (16,), is_leaf=True)  # primals_12
    buf12 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf12, (16,), is_leaf=True)  # primals_13
    buf13 = reader.storage(None, 1024, device=device(type='cuda', index=0))
    reader.tensor(buf13, (16, 16, 1, 1), is_leaf=True)  # primals_14
    buf14 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf14, (), dtype=torch.int64, is_leaf=True)  # primals_15
    buf15 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf15, (16,), is_leaf=True)  # primals_16
    buf16 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf16, (16,), is_leaf=True)  # primals_17
    buf17 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf17, (16,), is_leaf=True)  # primals_18
    buf18 = reader.storage(None, 64, device=device(type='cuda', index=0))
    reader.tensor(buf18, (16,), is_leaf=True)  # primals_19
    buf19 = reader.storage(None, 4096, device=device(type='cuda', index=0))
    reader.tensor(buf19, (64, 16, 1, 1), is_leaf=True)  # primals_20
    buf20 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf20, (), dtype=torch.int64, is_leaf=True)  # primals_21
    buf21 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf21, (64,), is_leaf=True)  # primals_22
    buf22 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf22, (64,), is_leaf=True)  # primals_23
    buf23 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf23, (64,), is_leaf=True)  # primals_24
    buf24 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf24, (64,), is_leaf=True)  # primals_25
    buf25 = reader.storage(None, 2304, device=device(type='cuda', index=0))
    reader.tensor(buf25, (64, 1, 3, 3), is_leaf=True)  # primals_26
    buf26 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf26, (), dtype=torch.int64, is_leaf=True)  # primals_27
    buf27 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf27, (64,), is_leaf=True)  # primals_28
    buf28 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf28, (64,), is_leaf=True)  # primals_29
    buf29 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf29, (64,), is_leaf=True)  # primals_30
    buf30 = reader.storage(None, 256, device=device(type='cuda', index=0))
    reader.tensor(buf30, (64,), is_leaf=True)  # primals_31
    buf31 = reader.storage(None, 6144, device=device(type='cuda', index=0))
    reader.tensor(buf31, (24, 64, 1, 1), is_leaf=True)  # primals_32
    buf32 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf32, (), dtype=torch.int64, is_leaf=True)  # primals_33
    buf33 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf33, (24,), is_leaf=True)  # primals_34
    buf34 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf34, (24,), is_leaf=True)  # primals_35
    buf35 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf35, (24,), is_leaf=True)  # primals_36
    buf36 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf36, (24,), is_leaf=True)  # primals_37
    buf37 = reader.storage(None, 6912, device=device(type='cuda', index=0))
    reader.tensor(buf37, (72, 24, 1, 1), is_leaf=True)  # primals_38
    buf38 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf38, (), dtype=torch.int64, is_leaf=True)  # primals_39
    buf39 = reader.storage(None, 288, device=device(type='cuda', index=0))
    reader.tensor(buf39, (72,), is_leaf=True)  # primals_40
    buf40 = reader.storage(None, 288, device=device(type='cuda', index=0))
    reader.tensor(buf40, (72,), is_leaf=True)  # primals_41
    buf41 = reader.storage(None, 288, device=device(type='cuda', index=0))
    reader.tensor(buf41, (72,), is_leaf=True)  # primals_42
    buf42 = reader.storage(None, 288, device=device(type='cuda', index=0))
    reader.tensor(buf42, (72,), is_leaf=True)  # primals_43
    buf43 = reader.storage(None, 2592, device=device(type='cuda', index=0))
    reader.tensor(buf43, (72, 1, 3, 3), is_leaf=True)  # primals_44
    buf44 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf44, (), dtype=torch.int64, is_leaf=True)  # primals_45
    buf45 = reader.storage(None, 288, device=device(type='cuda', index=0))
    reader.tensor(buf45, (72,), is_leaf=True)  # primals_46
    buf46 = reader.storage(None, 288, device=device(type='cuda', index=0))
    reader.tensor(buf46, (72,), is_leaf=True)  # primals_47
    buf47 = reader.storage(None, 288, device=device(type='cuda', index=0))
    reader.tensor(buf47, (72,), is_leaf=True)  # primals_48
    buf48 = reader.storage(None, 288, device=device(type='cuda', index=0))
    reader.tensor(buf48, (72,), is_leaf=True)  # primals_49
    buf49 = reader.storage(None, 6912, device=device(type='cuda', index=0))
    reader.tensor(buf49, (24, 72, 1, 1), is_leaf=True)  # primals_50
    buf50 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf50, (), dtype=torch.int64, is_leaf=True)  # primals_51
    buf51 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf51, (24,), is_leaf=True)  # primals_52
    buf52 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf52, (24,), is_leaf=True)  # primals_53
    buf53 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf53, (24,), is_leaf=True)  # primals_54
    buf54 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf54, (24,), is_leaf=True)  # primals_55
    buf55 = reader.storage(None, 6912, device=device(type='cuda', index=0))
    reader.tensor(buf55, (72, 24, 1, 1), is_leaf=True)  # primals_56
    buf56 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf56, (), dtype=torch.int64, is_leaf=True)  # primals_57
    buf57 = reader.storage(None, 288, device=device(type='cuda', index=0))
    reader.tensor(buf57, (72,), is_leaf=True)  # primals_58
    buf58 = reader.storage(None, 288, device=device(type='cuda', index=0))
    reader.tensor(buf58, (72,), is_leaf=True)  # primals_59
    buf59 = reader.storage(None, 288, device=device(type='cuda', index=0))
    reader.tensor(buf59, (72,), is_leaf=True)  # primals_60
    buf60 = reader.storage(None, 288, device=device(type='cuda', index=0))
    reader.tensor(buf60, (72,), is_leaf=True)  # primals_61
    buf61 = reader.storage(None, 7200, device=device(type='cuda', index=0))
    reader.tensor(buf61, (72, 1, 5, 5), is_leaf=True)  # primals_62
    buf62 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf62, (), dtype=torch.int64, is_leaf=True)  # primals_63
    buf63 = reader.storage(None, 288, device=device(type='cuda', index=0))
    reader.tensor(buf63, (72,), is_leaf=True)  # primals_64
    buf64 = reader.storage(None, 288, device=device(type='cuda', index=0))
    reader.tensor(buf64, (72,), is_leaf=True)  # primals_65
    buf65 = reader.storage(None, 288, device=device(type='cuda', index=0))
    reader.tensor(buf65, (72,), is_leaf=True)  # primals_66
    buf66 = reader.storage(None, 288, device=device(type='cuda', index=0))
    reader.tensor(buf66, (72,), is_leaf=True)  # primals_67
    buf67 = reader.storage(None, 6912, device=device(type='cuda', index=0))
    reader.tensor(buf67, (24, 72, 1, 1), is_leaf=True)  # primals_68
    buf68 = reader.storage(None, 96, device=device(type='cuda', index=0))
    reader.tensor(buf68, (24,), is_leaf=True)  # primals_69
    buf69 = reader.storage(None, 6912, device=device(type='cuda', index=0))
    reader.tensor(buf69, (72, 24, 1, 1), is_leaf=True)  # primals_70
    buf70 = reader.storage(None, 288, device=device(type='cuda', index=0))
    reader.tensor(buf70, (72,), is_leaf=True)  # primals_71
    buf71 = reader.storage(None, 11520, device=device(type='cuda', index=0))
    reader.tensor(buf71, (40, 72, 1, 1), is_leaf=True)  # primals_72
    buf72 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf72, (), dtype=torch.int64, is_leaf=True)  # primals_73
    buf73 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf73, (40,), is_leaf=True)  # primals_74
    buf74 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf74, (40,), is_leaf=True)  # primals_75
    buf75 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf75, (40,), is_leaf=True)  # primals_76
    buf76 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf76, (40,), is_leaf=True)  # primals_77
    buf77 = reader.storage(None, 19200, device=device(type='cuda', index=0))
    reader.tensor(buf77, (120, 40, 1, 1), is_leaf=True)  # primals_78
    buf78 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf78, (), dtype=torch.int64, is_leaf=True)  # primals_79
    buf79 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf79, (120,), is_leaf=True)  # primals_80
    buf80 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf80, (120,), is_leaf=True)  # primals_81
    buf81 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf81, (120,), is_leaf=True)  # primals_82
    buf82 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf82, (120,), is_leaf=True)  # primals_83
    buf83 = reader.storage(None, 12000, device=device(type='cuda', index=0))
    reader.tensor(buf83, (120, 1, 5, 5), is_leaf=True)  # primals_84
    buf84 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf84, (), dtype=torch.int64, is_leaf=True)  # primals_85
    buf85 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf85, (120,), is_leaf=True)  # primals_86
    buf86 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf86, (120,), is_leaf=True)  # primals_87
    buf87 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf87, (120,), is_leaf=True)  # primals_88
    buf88 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf88, (120,), is_leaf=True)  # primals_89
    buf89 = reader.storage(None, 15360, device=device(type='cuda', index=0))
    reader.tensor(buf89, (32, 120, 1, 1), is_leaf=True)  # primals_90
    buf90 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf90, (32,), is_leaf=True)  # primals_91
    buf91 = reader.storage(None, 15360, device=device(type='cuda', index=0))
    reader.tensor(buf91, (120, 32, 1, 1), is_leaf=True)  # primals_92
    buf92 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf92, (120,), is_leaf=True)  # primals_93
    buf93 = reader.storage(None, 19200, device=device(type='cuda', index=0))
    reader.tensor(buf93, (40, 120, 1, 1), is_leaf=True)  # primals_94
    buf94 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf94, (), dtype=torch.int64, is_leaf=True)  # primals_95
    buf95 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf95, (40,), is_leaf=True)  # primals_96
    buf96 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf96, (40,), is_leaf=True)  # primals_97
    buf97 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf97, (40,), is_leaf=True)  # primals_98
    buf98 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf98, (40,), is_leaf=True)  # primals_99
    buf99 = reader.storage(None, 19200, device=device(type='cuda', index=0))
    reader.tensor(buf99, (120, 40, 1, 1), is_leaf=True)  # primals_100
    buf100 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf100, (), dtype=torch.int64, is_leaf=True)  # primals_101
    buf101 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf101, (120,), is_leaf=True)  # primals_102
    buf102 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf102, (120,), is_leaf=True)  # primals_103
    buf103 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf103, (120,), is_leaf=True)  # primals_104
    buf104 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf104, (120,), is_leaf=True)  # primals_105
    buf105 = reader.storage(None, 12000, device=device(type='cuda', index=0))
    reader.tensor(buf105, (120, 1, 5, 5), is_leaf=True)  # primals_106
    buf106 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf106, (), dtype=torch.int64, is_leaf=True)  # primals_107
    buf107 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf107, (120,), is_leaf=True)  # primals_108
    buf108 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf108, (120,), is_leaf=True)  # primals_109
    buf109 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf109, (120,), is_leaf=True)  # primals_110
    buf110 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf110, (120,), is_leaf=True)  # primals_111
    buf111 = reader.storage(None, 15360, device=device(type='cuda', index=0))
    reader.tensor(buf111, (32, 120, 1, 1), is_leaf=True)  # primals_112
    buf112 = reader.storage(None, 128, device=device(type='cuda', index=0))
    reader.tensor(buf112, (32,), is_leaf=True)  # primals_113
    buf113 = reader.storage(None, 15360, device=device(type='cuda', index=0))
    reader.tensor(buf113, (120, 32, 1, 1), is_leaf=True)  # primals_114
    buf114 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf114, (120,), is_leaf=True)  # primals_115
    buf115 = reader.storage(None, 19200, device=device(type='cuda', index=0))
    reader.tensor(buf115, (40, 120, 1, 1), is_leaf=True)  # primals_116
    buf116 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf116, (), dtype=torch.int64, is_leaf=True)  # primals_117
    buf117 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf117, (40,), is_leaf=True)  # primals_118
    buf118 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf118, (40,), is_leaf=True)  # primals_119
    buf119 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf119, (40,), is_leaf=True)  # primals_120
    buf120 = reader.storage(None, 160, device=device(type='cuda', index=0))
    reader.tensor(buf120, (40,), is_leaf=True)  # primals_121
    buf121 = reader.storage(None, 38400, device=device(type='cuda', index=0))
    reader.tensor(buf121, (240, 40, 1, 1), is_leaf=True)  # primals_122
    buf122 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf122, (), dtype=torch.int64, is_leaf=True)  # primals_123
    buf123 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf123, (240,), is_leaf=True)  # primals_124
    buf124 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf124, (240,), is_leaf=True)  # primals_125
    buf125 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf125, (240,), is_leaf=True)  # primals_126
    buf126 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf126, (240,), is_leaf=True)  # primals_127
    buf127 = reader.storage(None, 8640, device=device(type='cuda', index=0))
    reader.tensor(buf127, (240, 1, 3, 3), is_leaf=True)  # primals_128
    buf128 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf128, (), dtype=torch.int64, is_leaf=True)  # primals_129
    buf129 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf129, (240,), is_leaf=True)  # primals_130
    buf130 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf130, (240,), is_leaf=True)  # primals_131
    buf131 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf131, (240,), is_leaf=True)  # primals_132
    buf132 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf132, (240,), is_leaf=True)  # primals_133
    buf133 = reader.storage(None, 76800, device=device(type='cuda', index=0))
    reader.tensor(buf133, (80, 240, 1, 1), is_leaf=True)  # primals_134
    buf134 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf134, (), dtype=torch.int64, is_leaf=True)  # primals_135
    buf135 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf135, (80,), is_leaf=True)  # primals_136
    buf136 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf136, (80,), is_leaf=True)  # primals_137
    buf137 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf137, (80,), is_leaf=True)  # primals_138
    buf138 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf138, (80,), is_leaf=True)  # primals_139
    buf139 = reader.storage(None, 64000, device=device(type='cuda', index=0))
    reader.tensor(buf139, (200, 80, 1, 1), is_leaf=True)  # primals_140
    buf140 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf140, (), dtype=torch.int64, is_leaf=True)  # primals_141
    buf141 = reader.storage(None, 800, device=device(type='cuda', index=0))
    reader.tensor(buf141, (200,), is_leaf=True)  # primals_142
    buf142 = reader.storage(None, 800, device=device(type='cuda', index=0))
    reader.tensor(buf142, (200,), is_leaf=True)  # primals_143
    buf143 = reader.storage(None, 800, device=device(type='cuda', index=0))
    reader.tensor(buf143, (200,), is_leaf=True)  # primals_144
    buf144 = reader.storage(None, 800, device=device(type='cuda', index=0))
    reader.tensor(buf144, (200,), is_leaf=True)  # primals_145
    buf145 = reader.storage(None, 7200, device=device(type='cuda', index=0))
    reader.tensor(buf145, (200, 1, 3, 3), is_leaf=True)  # primals_146
    buf146 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf146, (), dtype=torch.int64, is_leaf=True)  # primals_147
    buf147 = reader.storage(None, 800, device=device(type='cuda', index=0))
    reader.tensor(buf147, (200,), is_leaf=True)  # primals_148
    buf148 = reader.storage(None, 800, device=device(type='cuda', index=0))
    reader.tensor(buf148, (200,), is_leaf=True)  # primals_149
    buf149 = reader.storage(None, 800, device=device(type='cuda', index=0))
    reader.tensor(buf149, (200,), is_leaf=True)  # primals_150
    buf150 = reader.storage(None, 800, device=device(type='cuda', index=0))
    reader.tensor(buf150, (200,), is_leaf=True)  # primals_151
    buf151 = reader.storage(None, 64000, device=device(type='cuda', index=0))
    reader.tensor(buf151, (80, 200, 1, 1), is_leaf=True)  # primals_152
    buf152 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf152, (), dtype=torch.int64, is_leaf=True)  # primals_153
    buf153 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf153, (80,), is_leaf=True)  # primals_154
    buf154 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf154, (80,), is_leaf=True)  # primals_155
    buf155 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf155, (80,), is_leaf=True)  # primals_156
    buf156 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf156, (80,), is_leaf=True)  # primals_157
    buf157 = reader.storage(None, 58880, device=device(type='cuda', index=0))
    reader.tensor(buf157, (184, 80, 1, 1), is_leaf=True)  # primals_158
    buf158 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf158, (), dtype=torch.int64, is_leaf=True)  # primals_159
    buf159 = reader.storage(None, 736, device=device(type='cuda', index=0))
    reader.tensor(buf159, (184,), is_leaf=True)  # primals_160
    buf160 = reader.storage(None, 736, device=device(type='cuda', index=0))
    reader.tensor(buf160, (184,), is_leaf=True)  # primals_161
    buf161 = reader.storage(None, 736, device=device(type='cuda', index=0))
    reader.tensor(buf161, (184,), is_leaf=True)  # primals_162
    buf162 = reader.storage(None, 736, device=device(type='cuda', index=0))
    reader.tensor(buf162, (184,), is_leaf=True)  # primals_163
    buf163 = reader.storage(None, 6624, device=device(type='cuda', index=0))
    reader.tensor(buf163, (184, 1, 3, 3), is_leaf=True)  # primals_164
    buf164 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf164, (), dtype=torch.int64, is_leaf=True)  # primals_165
    buf165 = reader.storage(None, 736, device=device(type='cuda', index=0))
    reader.tensor(buf165, (184,), is_leaf=True)  # primals_166
    buf166 = reader.storage(None, 736, device=device(type='cuda', index=0))
    reader.tensor(buf166, (184,), is_leaf=True)  # primals_167
    buf167 = reader.storage(None, 736, device=device(type='cuda', index=0))
    reader.tensor(buf167, (184,), is_leaf=True)  # primals_168
    buf168 = reader.storage(None, 736, device=device(type='cuda', index=0))
    reader.tensor(buf168, (184,), is_leaf=True)  # primals_169
    buf169 = reader.storage(None, 58880, device=device(type='cuda', index=0))
    reader.tensor(buf169, (80, 184, 1, 1), is_leaf=True)  # primals_170
    buf170 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf170, (), dtype=torch.int64, is_leaf=True)  # primals_171
    buf171 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf171, (80,), is_leaf=True)  # primals_172
    buf172 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf172, (80,), is_leaf=True)  # primals_173
    buf173 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf173, (80,), is_leaf=True)  # primals_174
    buf174 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf174, (80,), is_leaf=True)  # primals_175
    buf175 = reader.storage(None, 58880, device=device(type='cuda', index=0))
    reader.tensor(buf175, (184, 80, 1, 1), is_leaf=True)  # primals_176
    buf176 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf176, (), dtype=torch.int64, is_leaf=True)  # primals_177
    buf177 = reader.storage(None, 736, device=device(type='cuda', index=0))
    reader.tensor(buf177, (184,), is_leaf=True)  # primals_178
    buf178 = reader.storage(None, 736, device=device(type='cuda', index=0))
    reader.tensor(buf178, (184,), is_leaf=True)  # primals_179
    buf179 = reader.storage(None, 736, device=device(type='cuda', index=0))
    reader.tensor(buf179, (184,), is_leaf=True)  # primals_180
    buf180 = reader.storage(None, 736, device=device(type='cuda', index=0))
    reader.tensor(buf180, (184,), is_leaf=True)  # primals_181
    buf181 = reader.storage(None, 6624, device=device(type='cuda', index=0))
    reader.tensor(buf181, (184, 1, 3, 3), is_leaf=True)  # primals_182
    buf182 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf182, (), dtype=torch.int64, is_leaf=True)  # primals_183
    buf183 = reader.storage(None, 736, device=device(type='cuda', index=0))
    reader.tensor(buf183, (184,), is_leaf=True)  # primals_184
    buf184 = reader.storage(None, 736, device=device(type='cuda', index=0))
    reader.tensor(buf184, (184,), is_leaf=True)  # primals_185
    buf185 = reader.storage(None, 736, device=device(type='cuda', index=0))
    reader.tensor(buf185, (184,), is_leaf=True)  # primals_186
    buf186 = reader.storage(None, 736, device=device(type='cuda', index=0))
    reader.tensor(buf186, (184,), is_leaf=True)  # primals_187
    buf187 = reader.storage(None, 58880, device=device(type='cuda', index=0))
    reader.tensor(buf187, (80, 184, 1, 1), is_leaf=True)  # primals_188
    buf188 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf188, (), dtype=torch.int64, is_leaf=True)  # primals_189
    buf189 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf189, (80,), is_leaf=True)  # primals_190
    buf190 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf190, (80,), is_leaf=True)  # primals_191
    buf191 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf191, (80,), is_leaf=True)  # primals_192
    buf192 = reader.storage(None, 320, device=device(type='cuda', index=0))
    reader.tensor(buf192, (80,), is_leaf=True)  # primals_193
    buf193 = reader.storage(None, 153600, device=device(type='cuda', index=0))
    reader.tensor(buf193, (480, 80, 1, 1), is_leaf=True)  # primals_194
    buf194 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf194, (), dtype=torch.int64, is_leaf=True)  # primals_195
    buf195 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf195, (480,), is_leaf=True)  # primals_196
    buf196 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf196, (480,), is_leaf=True)  # primals_197
    buf197 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf197, (480,), is_leaf=True)  # primals_198
    buf198 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf198, (480,), is_leaf=True)  # primals_199
    buf199 = reader.storage(None, 17280, device=device(type='cuda', index=0))
    reader.tensor(buf199, (480, 1, 3, 3), is_leaf=True)  # primals_200
    buf200 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf200, (), dtype=torch.int64, is_leaf=True)  # primals_201
    buf201 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf201, (480,), is_leaf=True)  # primals_202
    buf202 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf202, (480,), is_leaf=True)  # primals_203
    buf203 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf203, (480,), is_leaf=True)  # primals_204
    buf204 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf204, (480,), is_leaf=True)  # primals_205
    buf205 = reader.storage(None, 230400, device=device(type='cuda', index=0))
    reader.tensor(buf205, (120, 480, 1, 1), is_leaf=True)  # primals_206
    buf206 = reader.storage(None, 480, device=device(type='cuda', index=0))
    reader.tensor(buf206, (120,), is_leaf=True)  # primals_207
    buf207 = reader.storage(None, 230400, device=device(type='cuda', index=0))
    reader.tensor(buf207, (480, 120, 1, 1), is_leaf=True)  # primals_208
    buf208 = reader.storage(None, 1920, device=device(type='cuda', index=0))
    reader.tensor(buf208, (480,), is_leaf=True)  # primals_209
    buf209 = reader.storage(None, 215040, device=device(type='cuda', index=0))
    reader.tensor(buf209, (112, 480, 1, 1), is_leaf=True)  # primals_210
    buf210 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf210, (), dtype=torch.int64, is_leaf=True)  # primals_211
    buf211 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf211, (112,), is_leaf=True)  # primals_212
    buf212 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf212, (112,), is_leaf=True)  # primals_213
    buf213 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf213, (112,), is_leaf=True)  # primals_214
    buf214 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf214, (112,), is_leaf=True)  # primals_215
    buf215 = reader.storage(None, 301056, device=device(type='cuda', index=0))
    reader.tensor(buf215, (672, 112, 1, 1), is_leaf=True)  # primals_216
    buf216 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf216, (), dtype=torch.int64, is_leaf=True)  # primals_217
    buf217 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf217, (672,), is_leaf=True)  # primals_218
    buf218 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf218, (672,), is_leaf=True)  # primals_219
    buf219 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf219, (672,), is_leaf=True)  # primals_220
    buf220 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf220, (672,), is_leaf=True)  # primals_221
    buf221 = reader.storage(None, 24192, device=device(type='cuda', index=0))
    reader.tensor(buf221, (672, 1, 3, 3), is_leaf=True)  # primals_222
    buf222 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf222, (), dtype=torch.int64, is_leaf=True)  # primals_223
    buf223 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf223, (672,), is_leaf=True)  # primals_224
    buf224 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf224, (672,), is_leaf=True)  # primals_225
    buf225 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf225, (672,), is_leaf=True)  # primals_226
    buf226 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf226, (672,), is_leaf=True)  # primals_227
    buf227 = reader.storage(None, 451584, device=device(type='cuda', index=0))
    reader.tensor(buf227, (168, 672, 1, 1), is_leaf=True)  # primals_228
    buf228 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf228, (168,), is_leaf=True)  # primals_229
    buf229 = reader.storage(None, 451584, device=device(type='cuda', index=0))
    reader.tensor(buf229, (672, 168, 1, 1), is_leaf=True)  # primals_230
    buf230 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf230, (672,), is_leaf=True)  # primals_231
    buf231 = reader.storage(None, 301056, device=device(type='cuda', index=0))
    reader.tensor(buf231, (112, 672, 1, 1), is_leaf=True)  # primals_232
    buf232 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf232, (), dtype=torch.int64, is_leaf=True)  # primals_233
    buf233 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf233, (112,), is_leaf=True)  # primals_234
    buf234 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf234, (112,), is_leaf=True)  # primals_235
    buf235 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf235, (112,), is_leaf=True)  # primals_236
    buf236 = reader.storage(None, 448, device=device(type='cuda', index=0))
    reader.tensor(buf236, (112,), is_leaf=True)  # primals_237
    buf237 = reader.storage(None, 301056, device=device(type='cuda', index=0))
    reader.tensor(buf237, (672, 112, 1, 1), is_leaf=True)  # primals_238
    buf238 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf238, (), dtype=torch.int64, is_leaf=True)  # primals_239
    buf239 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf239, (672,), is_leaf=True)  # primals_240
    buf240 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf240, (672,), is_leaf=True)  # primals_241
    buf241 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf241, (672,), is_leaf=True)  # primals_242
    buf242 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf242, (672,), is_leaf=True)  # primals_243
    buf243 = reader.storage(None, 67200, device=device(type='cuda', index=0))
    reader.tensor(buf243, (672, 1, 5, 5), is_leaf=True)  # primals_244
    buf244 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf244, (), dtype=torch.int64, is_leaf=True)  # primals_245
    buf245 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf245, (672,), is_leaf=True)  # primals_246
    buf246 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf246, (672,), is_leaf=True)  # primals_247
    buf247 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf247, (672,), is_leaf=True)  # primals_248
    buf248 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf248, (672,), is_leaf=True)  # primals_249
    buf249 = reader.storage(None, 451584, device=device(type='cuda', index=0))
    reader.tensor(buf249, (168, 672, 1, 1), is_leaf=True)  # primals_250
    buf250 = reader.storage(None, 672, device=device(type='cuda', index=0))
    reader.tensor(buf250, (168,), is_leaf=True)  # primals_251
    buf251 = reader.storage(None, 451584, device=device(type='cuda', index=0))
    reader.tensor(buf251, (672, 168, 1, 1), is_leaf=True)  # primals_252
    buf252 = reader.storage(None, 2688, device=device(type='cuda', index=0))
    reader.tensor(buf252, (672,), is_leaf=True)  # primals_253
    buf253 = reader.storage(None, 430080, device=device(type='cuda', index=0))
    reader.tensor(buf253, (160, 672, 1, 1), is_leaf=True)  # primals_254
    buf254 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf254, (), dtype=torch.int64, is_leaf=True)  # primals_255
    buf255 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf255, (160,), is_leaf=True)  # primals_256
    buf256 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf256, (160,), is_leaf=True)  # primals_257
    buf257 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf257, (160,), is_leaf=True)  # primals_258
    buf258 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf258, (160,), is_leaf=True)  # primals_259
    buf259 = reader.storage(None, 614400, device=device(type='cuda', index=0))
    reader.tensor(buf259, (960, 160, 1, 1), is_leaf=True)  # primals_260
    buf260 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf260, (), dtype=torch.int64, is_leaf=True)  # primals_261
    buf261 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf261, (960,), is_leaf=True)  # primals_262
    buf262 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf262, (960,), is_leaf=True)  # primals_263
    buf263 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf263, (960,), is_leaf=True)  # primals_264
    buf264 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf264, (960,), is_leaf=True)  # primals_265
    buf265 = reader.storage(None, 96000, device=device(type='cuda', index=0))
    reader.tensor(buf265, (960, 1, 5, 5), is_leaf=True)  # primals_266
    buf266 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf266, (), dtype=torch.int64, is_leaf=True)  # primals_267
    buf267 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf267, (960,), is_leaf=True)  # primals_268
    buf268 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf268, (960,), is_leaf=True)  # primals_269
    buf269 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf269, (960,), is_leaf=True)  # primals_270
    buf270 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf270, (960,), is_leaf=True)  # primals_271
    buf271 = reader.storage(None, 921600, device=device(type='cuda', index=0))
    reader.tensor(buf271, (240, 960, 1, 1), is_leaf=True)  # primals_272
    buf272 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf272, (240,), is_leaf=True)  # primals_273
    buf273 = reader.storage(None, 921600, device=device(type='cuda', index=0))
    reader.tensor(buf273, (960, 240, 1, 1), is_leaf=True)  # primals_274
    buf274 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf274, (960,), is_leaf=True)  # primals_275
    buf275 = reader.storage(None, 614400, device=device(type='cuda', index=0))
    reader.tensor(buf275, (160, 960, 1, 1), is_leaf=True)  # primals_276
    buf276 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf276, (), dtype=torch.int64, is_leaf=True)  # primals_277
    buf277 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf277, (160,), is_leaf=True)  # primals_278
    buf278 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf278, (160,), is_leaf=True)  # primals_279
    buf279 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf279, (160,), is_leaf=True)  # primals_280
    buf280 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf280, (160,), is_leaf=True)  # primals_281
    buf281 = reader.storage(None, 614400, device=device(type='cuda', index=0))
    reader.tensor(buf281, (960, 160, 1, 1), is_leaf=True)  # primals_282
    buf282 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf282, (), dtype=torch.int64, is_leaf=True)  # primals_283
    buf283 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf283, (960,), is_leaf=True)  # primals_284
    buf284 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf284, (960,), is_leaf=True)  # primals_285
    buf285 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf285, (960,), is_leaf=True)  # primals_286
    buf286 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf286, (960,), is_leaf=True)  # primals_287
    buf287 = reader.storage(None, 96000, device=device(type='cuda', index=0))
    reader.tensor(buf287, (960, 1, 5, 5), is_leaf=True)  # primals_288
    buf288 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf288, (), dtype=torch.int64, is_leaf=True)  # primals_289
    buf289 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf289, (960,), is_leaf=True)  # primals_290
    buf290 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf290, (960,), is_leaf=True)  # primals_291
    buf291 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf291, (960,), is_leaf=True)  # primals_292
    buf292 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf292, (960,), is_leaf=True)  # primals_293
    buf293 = reader.storage(None, 921600, device=device(type='cuda', index=0))
    reader.tensor(buf293, (240, 960, 1, 1), is_leaf=True)  # primals_294
    buf294 = reader.storage(None, 960, device=device(type='cuda', index=0))
    reader.tensor(buf294, (240,), is_leaf=True)  # primals_295
    buf295 = reader.storage(None, 921600, device=device(type='cuda', index=0))
    reader.tensor(buf295, (960, 240, 1, 1), is_leaf=True)  # primals_296
    buf296 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf296, (960,), is_leaf=True)  # primals_297
    buf297 = reader.storage(None, 614400, device=device(type='cuda', index=0))
    reader.tensor(buf297, (160, 960, 1, 1), is_leaf=True)  # primals_298
    buf298 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf298, (), dtype=torch.int64, is_leaf=True)  # primals_299
    buf299 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf299, (160,), is_leaf=True)  # primals_300
    buf300 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf300, (160,), is_leaf=True)  # primals_301
    buf301 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf301, (160,), is_leaf=True)  # primals_302
    buf302 = reader.storage(None, 640, device=device(type='cuda', index=0))
    reader.tensor(buf302, (160,), is_leaf=True)  # primals_303
    buf303 = reader.storage(None, 614400, device=device(type='cuda', index=0))
    reader.tensor(buf303, (960, 160, 1, 1), is_leaf=True)  # primals_304
    buf304 = reader.storage(None, 8, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf304, (), dtype=torch.int64, is_leaf=True)  # primals_305
    buf305 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf305, (960,), is_leaf=True)  # primals_306
    buf306 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf306, (960,), is_leaf=True)  # primals_307
    buf307 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf307, (960,), is_leaf=True)  # primals_308
    buf308 = reader.storage(None, 3840, device=device(type='cuda', index=0))
    reader.tensor(buf308, (960,), is_leaf=True)  # primals_309
    buf309 = reader.storage(None, 4915200, device=device(type='cuda', index=0))
    reader.tensor(buf309, (1280, 960), is_leaf=True)  # primals_310
    buf310 = reader.storage(None, 5120, device=device(type='cuda', index=0))
    reader.tensor(buf310, (1280,), is_leaf=True)  # primals_311
    buf311 = reader.storage(None, 5120000, device=device(type='cuda', index=0))
    reader.tensor(buf311, (1000, 1280), is_leaf=True)  # primals_312
    buf312 = reader.storage(None, 4000, device=device(type='cuda', index=0))
    reader.tensor(buf312, (1000,), is_leaf=True)  # primals_313
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None, is_inference=False)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None, is_inference=False)
        # mod(*args)
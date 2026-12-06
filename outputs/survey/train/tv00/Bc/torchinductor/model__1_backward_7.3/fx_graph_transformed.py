class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "f32[16, 3, 3, 3]", primals_2: "f32[2, 3, 224, 224]", primals_6: "f32[16]", primals_7: "f32[16]", primals_8: "f32[16, 1, 3, 3]", primals_12: "f32[16]", primals_14: "f32[16, 16, 1, 1]", primals_18: "f32[16]", primals_20: "f32[64, 16, 1, 1]", primals_24: "f32[64]", primals_26: "f32[64, 1, 3, 3]", primals_30: "f32[64]", primals_32: "f32[24, 64, 1, 1]", primals_36: "f32[24]", primals_38: "f32[72, 24, 1, 1]", primals_42: "f32[72]", primals_44: "f32[72, 1, 3, 3]", primals_48: "f32[72]", primals_50: "f32[24, 72, 1, 1]", primals_54: "f32[24]", primals_56: "f32[72, 24, 1, 1]", primals_60: "f32[72]", primals_62: "f32[72, 1, 5, 5]", primals_66: "f32[72]", primals_67: "f32[72]", primals_68: "f32[24, 72, 1, 1]", primals_70: "f32[72, 24, 1, 1]", primals_72: "f32[40, 72, 1, 1]", primals_76: "f32[40]", primals_78: "f32[120, 40, 1, 1]", primals_82: "f32[120]", primals_84: "f32[120, 1, 5, 5]", primals_88: "f32[120]", primals_89: "f32[120]", primals_90: "f32[32, 120, 1, 1]", primals_92: "f32[120, 32, 1, 1]", primals_94: "f32[40, 120, 1, 1]", primals_98: "f32[40]", primals_100: "f32[120, 40, 1, 1]", primals_104: "f32[120]", primals_106: "f32[120, 1, 5, 5]", primals_110: "f32[120]", primals_111: "f32[120]", primals_112: "f32[32, 120, 1, 1]", primals_114: "f32[120, 32, 1, 1]", primals_116: "f32[40, 120, 1, 1]", primals_120: "f32[40]", primals_122: "f32[240, 40, 1, 1]", primals_126: "f32[240]", primals_127: "f32[240]", primals_128: "f32[240, 1, 3, 3]", primals_132: "f32[240]", primals_133: "f32[240]", primals_134: "f32[80, 240, 1, 1]", primals_138: "f32[80]", primals_140: "f32[200, 80, 1, 1]", primals_144: "f32[200]", primals_145: "f32[200]", primals_146: "f32[200, 1, 3, 3]", primals_150: "f32[200]", primals_151: "f32[200]", primals_152: "f32[80, 200, 1, 1]", primals_156: "f32[80]", primals_158: "f32[184, 80, 1, 1]", primals_162: "f32[184]", primals_163: "f32[184]", primals_164: "f32[184, 1, 3, 3]", primals_168: "f32[184]", primals_169: "f32[184]", primals_170: "f32[80, 184, 1, 1]", primals_174: "f32[80]", primals_176: "f32[184, 80, 1, 1]", primals_180: "f32[184]", primals_181: "f32[184]", primals_182: "f32[184, 1, 3, 3]", primals_186: "f32[184]", primals_187: "f32[184]", primals_188: "f32[80, 184, 1, 1]", primals_192: "f32[80]", primals_194: "f32[480, 80, 1, 1]", primals_198: "f32[480]", primals_199: "f32[480]", primals_200: "f32[480, 1, 3, 3]", primals_204: "f32[480]", primals_205: "f32[480]", primals_206: "f32[120, 480, 1, 1]", primals_208: "f32[480, 120, 1, 1]", primals_210: "f32[112, 480, 1, 1]", primals_214: "f32[112]", primals_216: "f32[672, 112, 1, 1]", primals_220: "f32[672]", primals_221: "f32[672]", primals_222: "f32[672, 1, 3, 3]", primals_226: "f32[672]", primals_227: "f32[672]", primals_228: "f32[168, 672, 1, 1]", primals_230: "f32[672, 168, 1, 1]", primals_232: "f32[112, 672, 1, 1]", primals_236: "f32[112]", primals_238: "f32[672, 112, 1, 1]", primals_242: "f32[672]", primals_243: "f32[672]", primals_244: "f32[672, 1, 5, 5]", primals_248: "f32[672]", primals_249: "f32[672]", primals_250: "f32[168, 672, 1, 1]", primals_252: "f32[672, 168, 1, 1]", primals_254: "f32[160, 672, 1, 1]", primals_258: "f32[160]", primals_260: "f32[960, 160, 1, 1]", primals_264: "f32[960]", primals_265: "f32[960]", primals_266: "f32[960, 1, 5, 5]", primals_270: "f32[960]", primals_271: "f32[960]", primals_272: "f32[240, 960, 1, 1]", primals_274: "f32[960, 240, 1, 1]", primals_276: "f32[160, 960, 1, 1]", primals_280: "f32[160]", primals_282: "f32[960, 160, 1, 1]", primals_286: "f32[960]", primals_287: "f32[960]", primals_288: "f32[960, 1, 5, 5]", primals_292: "f32[960]", primals_293: "f32[960]", primals_294: "f32[240, 960, 1, 1]", primals_296: "f32[960, 240, 1, 1]", primals_298: "f32[160, 960, 1, 1]", primals_302: "f32[160]", primals_304: "f32[960, 160, 1, 1]", primals_308: "f32[960]", primals_309: "f32[960]", primals_310: "f32[1280, 960]", primals_312: "f32[1000, 1280]", convolution: "f32[2, 16, 112, 112]", getitem_1: "f32[1, 16, 1, 1]", rsqrt: "f32[1, 16, 1, 1]", div: "f32[2, 16, 112, 112]", convolution_1: "f32[2, 16, 112, 112]", squeeze_4: "f32[16]", relu: "f32[2, 16, 112, 112]", convolution_2: "f32[2, 16, 112, 112]", squeeze_7: "f32[16]", add_16: "f32[2, 16, 112, 112]", convolution_3: "f32[2, 64, 112, 112]", squeeze_10: "f32[64]", relu_1: "f32[2, 64, 112, 112]", convolution_4: "f32[2, 64, 56, 56]", squeeze_13: "f32[64]", relu_2: "f32[2, 64, 56, 56]", convolution_5: "f32[2, 24, 56, 56]", squeeze_16: "f32[24]", add_31: "f32[2, 24, 56, 56]", convolution_6: "f32[2, 72, 56, 56]", squeeze_19: "f32[72]", relu_3: "f32[2, 72, 56, 56]", convolution_7: "f32[2, 72, 56, 56]", squeeze_22: "f32[72]", relu_4: "f32[2, 72, 56, 56]", convolution_8: "f32[2, 24, 56, 56]", squeeze_25: "f32[24]", add_47: "f32[2, 24, 56, 56]", convolution_9: "f32[2, 72, 56, 56]", squeeze_28: "f32[72]", relu_5: "f32[2, 72, 56, 56]", convolution_10: "f32[2, 72, 28, 28]", getitem_21: "f32[1, 72, 1, 1]", rsqrt_10: "f32[1, 72, 1, 1]", unsqueeze_44: "f32[2, 1, 72]", relu_7: "f32[2, 24, 1, 1]", unsqueeze_49: "f32[2, 72, 1, 1]", mul_80: "f32[2, 72, 28, 28]", convolution_11: "f32[2, 40, 28, 28]", squeeze_34: "f32[40]", add_65: "f32[2, 40, 28, 28]", convolution_12: "f32[2, 120, 28, 28]", squeeze_37: "f32[120]", relu_8: "f32[2, 120, 28, 28]", convolution_13: "f32[2, 120, 28, 28]", getitem_27: "f32[1, 120, 1, 1]", rsqrt_13: "f32[1, 120, 1, 1]", unsqueeze_62: "f32[2, 1, 120]", relu_10: "f32[2, 32, 1, 1]", unsqueeze_67: "f32[2, 120, 1, 1]", mul_104: "f32[2, 120, 28, 28]", convolution_14: "f32[2, 40, 28, 28]", squeeze_43: "f32[40]", add_84: "f32[2, 40, 28, 28]", convolution_15: "f32[2, 120, 28, 28]", squeeze_46: "f32[120]", relu_11: "f32[2, 120, 28, 28]", convolution_16: "f32[2, 120, 28, 28]", getitem_33: "f32[1, 120, 1, 1]", rsqrt_16: "f32[1, 120, 1, 1]", unsqueeze_80: "f32[2, 1, 120]", relu_13: "f32[2, 32, 1, 1]", unsqueeze_85: "f32[2, 120, 1, 1]", mul_128: "f32[2, 120, 28, 28]", convolution_17: "f32[2, 40, 28, 28]", squeeze_52: "f32[40]", add_103: "f32[2, 40, 28, 28]", convolution_18: "f32[2, 240, 28, 28]", getitem_37: "f32[1, 240, 1, 1]", rsqrt_18: "f32[1, 240, 1, 1]", div_4: "f32[2, 240, 28, 28]", convolution_19: "f32[2, 240, 14, 14]", getitem_39: "f32[1, 240, 1, 1]", rsqrt_19: "f32[1, 240, 1, 1]", div_5: "f32[2, 240, 14, 14]", convolution_20: "f32[2, 80, 14, 14]", squeeze_61: "f32[80]", add_120: "f32[2, 80, 14, 14]", convolution_21: "f32[2, 200, 14, 14]", getitem_43: "f32[1, 200, 1, 1]", rsqrt_21: "f32[1, 200, 1, 1]", div_6: "f32[2, 200, 14, 14]", convolution_22: "f32[2, 200, 14, 14]", getitem_45: "f32[1, 200, 1, 1]", rsqrt_22: "f32[1, 200, 1, 1]", div_7: "f32[2, 200, 14, 14]", convolution_23: "f32[2, 80, 14, 14]", squeeze_70: "f32[80]", add_138: "f32[2, 80, 14, 14]", convolution_24: "f32[2, 184, 14, 14]", getitem_49: "f32[1, 184, 1, 1]", rsqrt_24: "f32[1, 184, 1, 1]", div_8: "f32[2, 184, 14, 14]", convolution_25: "f32[2, 184, 14, 14]", getitem_51: "f32[1, 184, 1, 1]", rsqrt_25: "f32[1, 184, 1, 1]", div_9: "f32[2, 184, 14, 14]", convolution_26: "f32[2, 80, 14, 14]", squeeze_79: "f32[80]", add_156: "f32[2, 80, 14, 14]", convolution_27: "f32[2, 184, 14, 14]", getitem_55: "f32[1, 184, 1, 1]", rsqrt_27: "f32[1, 184, 1, 1]", div_10: "f32[2, 184, 14, 14]", convolution_28: "f32[2, 184, 14, 14]", getitem_57: "f32[1, 184, 1, 1]", rsqrt_28: "f32[1, 184, 1, 1]", div_11: "f32[2, 184, 14, 14]", convolution_29: "f32[2, 80, 14, 14]", squeeze_88: "f32[80]", add_174: "f32[2, 80, 14, 14]", convolution_30: "f32[2, 480, 14, 14]", getitem_61: "f32[1, 480, 1, 1]", rsqrt_30: "f32[1, 480, 1, 1]", div_12: "f32[2, 480, 14, 14]", convolution_31: "f32[2, 480, 14, 14]", getitem_63: "f32[1, 480, 1, 1]", rsqrt_31: "f32[1, 480, 1, 1]", unsqueeze_146: "f32[2, 1, 480]", relu_14: "f32[2, 120, 1, 1]", unsqueeze_151: "f32[2, 480, 1, 1]", mul_246: "f32[2, 480, 14, 14]", convolution_32: "f32[2, 112, 14, 14]", squeeze_97: "f32[112]", add_194: "f32[2, 112, 14, 14]", convolution_33: "f32[2, 672, 14, 14]", getitem_67: "f32[1, 672, 1, 1]", rsqrt_33: "f32[1, 672, 1, 1]", div_15: "f32[2, 672, 14, 14]", convolution_34: "f32[2, 672, 14, 14]", getitem_69: "f32[1, 672, 1, 1]", rsqrt_34: "f32[1, 672, 1, 1]", unsqueeze_164: "f32[2, 1, 672]", relu_15: "f32[2, 168, 1, 1]", unsqueeze_169: "f32[2, 672, 1, 1]", mul_272: "f32[2, 672, 14, 14]", convolution_35: "f32[2, 112, 14, 14]", squeeze_106: "f32[112]", add_215: "f32[2, 112, 14, 14]", convolution_36: "f32[2, 672, 14, 14]", getitem_73: "f32[1, 672, 1, 1]", rsqrt_36: "f32[1, 672, 1, 1]", div_18: "f32[2, 672, 14, 14]", convolution_37: "f32[2, 672, 7, 7]", getitem_75: "f32[1, 672, 1, 1]", rsqrt_37: "f32[1, 672, 1, 1]", unsqueeze_182: "f32[2, 1, 672]", relu_16: "f32[2, 168, 1, 1]", unsqueeze_187: "f32[2, 672, 1, 1]", mul_298: "f32[2, 672, 7, 7]", convolution_38: "f32[2, 160, 7, 7]", squeeze_115: "f32[160]", add_235: "f32[2, 160, 7, 7]", convolution_39: "f32[2, 960, 7, 7]", getitem_79: "f32[1, 960, 1, 1]", rsqrt_39: "f32[1, 960, 1, 1]", div_21: "f32[2, 960, 7, 7]", convolution_40: "f32[2, 960, 7, 7]", getitem_81: "f32[1, 960, 1, 1]", rsqrt_40: "f32[1, 960, 1, 1]", unsqueeze_200: "f32[2, 1, 960]", relu_17: "f32[2, 240, 1, 1]", unsqueeze_205: "f32[2, 960, 1, 1]", mul_324: "f32[2, 960, 7, 7]", convolution_41: "f32[2, 160, 7, 7]", squeeze_124: "f32[160]", add_256: "f32[2, 160, 7, 7]", convolution_42: "f32[2, 960, 7, 7]", getitem_85: "f32[1, 960, 1, 1]", rsqrt_42: "f32[1, 960, 1, 1]", div_24: "f32[2, 960, 7, 7]", convolution_43: "f32[2, 960, 7, 7]", getitem_87: "f32[1, 960, 1, 1]", rsqrt_43: "f32[1, 960, 1, 1]", unsqueeze_218: "f32[2, 1, 960]", relu_18: "f32[2, 240, 1, 1]", unsqueeze_223: "f32[2, 960, 1, 1]", mul_350: "f32[2, 960, 7, 7]", convolution_44: "f32[2, 160, 7, 7]", squeeze_133: "f32[160]", add_277: "f32[2, 160, 7, 7]", convolution_45: "f32[2, 960, 7, 7]", getitem_91: "f32[1, 960, 1, 1]", rsqrt_45: "f32[1, 960, 1, 1]", view_32: "f32[2, 960]", addmm: "f32[2, 1280]", lt: "b8[2, 1280]", mul_367: "f32[2, 1280]", unsqueeze_246: "f32[1, 160, 1, 1]", unsqueeze_284: "f32[1, 160, 1, 1]", unsqueeze_322: "f32[1, 160, 1, 1]", unsqueeze_360: "f32[1, 112, 1, 1]", unsqueeze_398: "f32[1, 112, 1, 1]", unsqueeze_436: "f32[1, 80, 1, 1]", unsqueeze_472: "f32[1, 80, 1, 1]", unsqueeze_508: "f32[1, 80, 1, 1]", unsqueeze_544: "f32[1, 80, 1, 1]", unsqueeze_580: "f32[1, 40, 1, 1]", unsqueeze_606: "f32[1, 120, 1, 1]", unsqueeze_618: "f32[1, 40, 1, 1]", unsqueeze_644: "f32[1, 120, 1, 1]", unsqueeze_656: "f32[1, 40, 1, 1]", unsqueeze_682: "f32[1, 72, 1, 1]", unsqueeze_694: "f32[1, 24, 1, 1]", unsqueeze_706: "f32[1, 72, 1, 1]", unsqueeze_718: "f32[1, 72, 1, 1]", unsqueeze_730: "f32[1, 24, 1, 1]", unsqueeze_742: "f32[1, 64, 1, 1]", unsqueeze_754: "f32[1, 64, 1, 1]", unsqueeze_766: "f32[1, 16, 1, 1]", unsqueeze_778: "f32[1, 16, 1, 1]", tangents_1: "f32[2, 1000]"):
        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:216 in _forward_impl, code: x = self.classifier(x)
        permute_1: "f32[1280, 1000]" = torch.ops.aten.permute.default(primals_312, [1, 0]);  primals_312 = None
        permute_2: "f32[1000, 1280]" = torch.ops.aten.permute.default(permute_1, [1, 0]);  permute_1 = None
        mm: "f32[2, 1280]" = torch.ops.aten.mm.default(tangents_1, permute_2);  permute_2 = None
        permute_3: "f32[1000, 2]" = torch.ops.aten.permute.default(tangents_1, [1, 0])
        mm_1: "f32[1000, 1280]" = torch.ops.aten.mm.default(permute_3, mul_367);  permute_3 = mul_367 = None
        sum_17: "f32[1, 1000]" = torch.ops.aten.sum.dim_IntList(tangents_1, [0], True);  tangents_1 = None
        view_33: "f32[1000]" = torch.ops.aten.reshape.default(sum_17, [1000]);  sum_17 = None
        convert_element_type: "f32[2, 1280]" = torch.ops.prims.convert_element_type.default(lt, torch.float32);  lt = None
        div_29: "f32[2, 1280]" = torch.ops.aten.div.Scalar(convert_element_type, 0.8);  convert_element_type = None
        mul_368: "f32[2, 1280]" = torch.ops.aten.mul.Tensor(mm, div_29);  mm = div_29 = None
        le: "b8[2, 1280]" = torch.ops.aten.le.Scalar(addmm, -3)
        lt_1: "b8[2, 1280]" = torch.ops.aten.lt.Scalar(addmm, 3)
        div_30: "f32[2, 1280]" = torch.ops.aten.div.Tensor(addmm, 3);  addmm = None
        add_285: "f32[2, 1280]" = torch.ops.aten.add.Tensor(div_30, 0.5);  div_30 = None
        mul_369: "f32[2, 1280]" = torch.ops.aten.mul.Tensor(mul_368, add_285);  add_285 = None
        where: "f32[2, 1280]" = torch.ops.aten.where.self(lt_1, mul_369, mul_368);  lt_1 = mul_369 = mul_368 = None
        full_default: "f32[]" = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_1: "f32[2, 1280]" = torch.ops.aten.where.self(le, full_default, where);  le = where = None
        permute: "f32[960, 1280]" = torch.ops.aten.permute.default(primals_310, [1, 0]);  primals_310 = None
        permute_6: "f32[1280, 960]" = torch.ops.aten.permute.default(permute, [1, 0]);  permute = None
        mm_2: "f32[2, 960]" = torch.ops.aten.mm.default(where_1, permute_6);  permute_6 = None
        permute_7: "f32[1280, 2]" = torch.ops.aten.permute.default(where_1, [1, 0])
        mm_3: "f32[1280, 960]" = torch.ops.aten.mm.default(permute_7, view_32);  permute_7 = view_32 = None
        sum_18: "f32[1, 1280]" = torch.ops.aten.sum.dim_IntList(where_1, [0], True);  where_1 = None
        view_34: "f32[1280]" = torch.ops.aten.reshape.default(sum_18, [1280]);  sum_18 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:214 in _forward_impl, code: x = torch.flatten(x, 1)
        view_35: "f32[2, 960, 1, 1]" = torch.ops.aten.reshape.default(mm_2, [2, 960, 1, 1]);  mm_2 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:213 in _forward_impl, code: x = self.avgpool(x)
        expand: "f32[2, 960, 7, 7]" = torch.ops.aten.expand.default(view_35, [2, 960, 7, 7]);  view_35 = None
        div_31: "f32[2, 960, 7, 7]" = torch.ops.aten.div.Scalar(expand, 49);  expand = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:211 in _forward_impl, code: x = self.features(x)
        sub_45: "f32[2, 960, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_45, getitem_91)
        mul_358: "f32[2, 960, 7, 7]" = torch.ops.aten.mul.Tensor(sub_45, rsqrt_45);  sub_45 = None
        unsqueeze_228: "f32[960, 1]" = torch.ops.aten.unsqueeze.default(primals_308, -1)
        unsqueeze_229: "f32[960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_228, -1);  unsqueeze_228 = None
        mul_364: "f32[2, 960, 7, 7]" = torch.ops.aten.mul.Tensor(mul_358, unsqueeze_229);  mul_358 = unsqueeze_229 = None
        unsqueeze_230: "f32[960, 1]" = torch.ops.aten.unsqueeze.default(primals_309, -1);  primals_309 = None
        unsqueeze_231: "f32[960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_230, -1);  unsqueeze_230 = None
        add_282: "f32[2, 960, 7, 7]" = torch.ops.aten.add.Tensor(mul_364, unsqueeze_231);  mul_364 = unsqueeze_231 = None
        le_1: "b8[2, 960, 7, 7]" = torch.ops.aten.le.Scalar(add_282, -3)
        lt_2: "b8[2, 960, 7, 7]" = torch.ops.aten.lt.Scalar(add_282, 3)
        div_32: "f32[2, 960, 7, 7]" = torch.ops.aten.div.Tensor(add_282, 3);  add_282 = None
        add_286: "f32[2, 960, 7, 7]" = torch.ops.aten.add.Tensor(div_32, 0.5);  div_32 = None
        mul_370: "f32[2, 960, 7, 7]" = torch.ops.aten.mul.Tensor(div_31, add_286);  add_286 = None
        where_2: "f32[2, 960, 7, 7]" = torch.ops.aten.where.self(lt_2, mul_370, div_31);  lt_2 = mul_370 = div_31 = None
        where_3: "f32[2, 960, 7, 7]" = torch.ops.aten.where.self(le_1, full_default, where_2);  le_1 = where_2 = None
        squeeze_135: "f32[960]" = torch.ops.aten.squeeze.dims(getitem_91, [0, 2, 3]);  getitem_91 = None
        unsqueeze_232: "f32[1, 960]" = torch.ops.aten.unsqueeze.default(squeeze_135, 0);  squeeze_135 = None
        unsqueeze_233: "f32[1, 960, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_232, 2);  unsqueeze_232 = None
        unsqueeze_234: "f32[1, 960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_233, 3);  unsqueeze_233 = None
        sum_19: "f32[960]" = torch.ops.aten.sum.dim_IntList(where_3, [0, 2, 3])
        sub_46: "f32[2, 960, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_45, unsqueeze_234);  convolution_45 = unsqueeze_234 = None
        mul_371: "f32[2, 960, 7, 7]" = torch.ops.aten.mul.Tensor(where_3, sub_46)
        sum_20: "f32[960]" = torch.ops.aten.sum.dim_IntList(mul_371, [0, 2, 3]);  mul_371 = None
        mul_372: "f32[960]" = torch.ops.aten.mul.Tensor(sum_19, 0.01020408163265306)
        unsqueeze_235: "f32[1, 960]" = torch.ops.aten.unsqueeze.default(mul_372, 0);  mul_372 = None
        unsqueeze_236: "f32[1, 960, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_235, 2);  unsqueeze_235 = None
        unsqueeze_237: "f32[1, 960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_236, 3);  unsqueeze_236 = None
        mul_373: "f32[960]" = torch.ops.aten.mul.Tensor(sum_20, 0.01020408163265306)
        squeeze_136: "f32[960]" = torch.ops.aten.squeeze.dims(rsqrt_45, [0, 2, 3]);  rsqrt_45 = None
        mul_374: "f32[960]" = torch.ops.aten.mul.Tensor(squeeze_136, squeeze_136)
        mul_375: "f32[960]" = torch.ops.aten.mul.Tensor(mul_373, mul_374);  mul_373 = mul_374 = None
        unsqueeze_238: "f32[1, 960]" = torch.ops.aten.unsqueeze.default(mul_375, 0);  mul_375 = None
        unsqueeze_239: "f32[1, 960, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_238, 2);  unsqueeze_238 = None
        unsqueeze_240: "f32[1, 960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_239, 3);  unsqueeze_239 = None
        mul_376: "f32[960]" = torch.ops.aten.mul.Tensor(squeeze_136, primals_308);  primals_308 = None
        unsqueeze_241: "f32[1, 960]" = torch.ops.aten.unsqueeze.default(mul_376, 0);  mul_376 = None
        unsqueeze_242: "f32[1, 960, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_241, 2);  unsqueeze_241 = None
        unsqueeze_243: "f32[1, 960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_242, 3);  unsqueeze_242 = None
        mul_377: "f32[2, 960, 7, 7]" = torch.ops.aten.mul.Tensor(sub_46, unsqueeze_240);  sub_46 = unsqueeze_240 = None
        sub_48: "f32[2, 960, 7, 7]" = torch.ops.aten.sub.Tensor(where_3, mul_377);  where_3 = mul_377 = None
        sub_49: "f32[2, 960, 7, 7]" = torch.ops.aten.sub.Tensor(sub_48, unsqueeze_237);  sub_48 = unsqueeze_237 = None
        mul_378: "f32[2, 960, 7, 7]" = torch.ops.aten.mul.Tensor(sub_49, unsqueeze_243);  sub_49 = unsqueeze_243 = None
        mul_379: "f32[960]" = torch.ops.aten.mul.Tensor(sum_20, squeeze_136);  sum_20 = squeeze_136 = None
        convolution_backward = torch.ops.aten.convolution_backward.default(mul_378, add_277, primals_304, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_378 = add_277 = primals_304 = None
        getitem_92: "f32[2, 160, 7, 7]" = convolution_backward[0]
        getitem_93: "f32[960, 160, 1, 1]" = convolution_backward[1];  convolution_backward = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        sum_21: "f32[160]" = torch.ops.aten.sum.dim_IntList(getitem_92, [0, 2, 3])
        sub_50: "f32[2, 160, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_44, unsqueeze_246);  convolution_44 = unsqueeze_246 = None
        mul_380: "f32[2, 160, 7, 7]" = torch.ops.aten.mul.Tensor(getitem_92, sub_50)
        sum_22: "f32[160]" = torch.ops.aten.sum.dim_IntList(mul_380, [0, 2, 3]);  mul_380 = None
        mul_381: "f32[160]" = torch.ops.aten.mul.Tensor(sum_21, 0.01020408163265306)
        unsqueeze_247: "f32[1, 160]" = torch.ops.aten.unsqueeze.default(mul_381, 0);  mul_381 = None
        unsqueeze_248: "f32[1, 160, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_247, 2);  unsqueeze_247 = None
        unsqueeze_249: "f32[1, 160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_248, 3);  unsqueeze_248 = None
        mul_382: "f32[160]" = torch.ops.aten.mul.Tensor(sum_22, 0.01020408163265306)
        mul_383: "f32[160]" = torch.ops.aten.mul.Tensor(squeeze_133, squeeze_133)
        mul_384: "f32[160]" = torch.ops.aten.mul.Tensor(mul_382, mul_383);  mul_382 = mul_383 = None
        unsqueeze_250: "f32[1, 160]" = torch.ops.aten.unsqueeze.default(mul_384, 0);  mul_384 = None
        unsqueeze_251: "f32[1, 160, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_250, 2);  unsqueeze_250 = None
        unsqueeze_252: "f32[1, 160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_251, 3);  unsqueeze_251 = None
        mul_385: "f32[160]" = torch.ops.aten.mul.Tensor(squeeze_133, primals_302);  primals_302 = None
        unsqueeze_253: "f32[1, 160]" = torch.ops.aten.unsqueeze.default(mul_385, 0);  mul_385 = None
        unsqueeze_254: "f32[1, 160, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_253, 2);  unsqueeze_253 = None
        unsqueeze_255: "f32[1, 160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_254, 3);  unsqueeze_254 = None
        mul_386: "f32[2, 160, 7, 7]" = torch.ops.aten.mul.Tensor(sub_50, unsqueeze_252);  sub_50 = unsqueeze_252 = None
        sub_52: "f32[2, 160, 7, 7]" = torch.ops.aten.sub.Tensor(getitem_92, mul_386);  mul_386 = None
        sub_53: "f32[2, 160, 7, 7]" = torch.ops.aten.sub.Tensor(sub_52, unsqueeze_249);  sub_52 = unsqueeze_249 = None
        mul_387: "f32[2, 160, 7, 7]" = torch.ops.aten.mul.Tensor(sub_53, unsqueeze_255);  sub_53 = unsqueeze_255 = None
        mul_388: "f32[160]" = torch.ops.aten.mul.Tensor(sum_22, squeeze_133);  sum_22 = squeeze_133 = None
        convolution_backward_1 = torch.ops.aten.convolution_backward.default(mul_387, mul_350, primals_298, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_387 = mul_350 = primals_298 = None
        getitem_95: "f32[2, 960, 7, 7]" = convolution_backward_1[0]
        getitem_96: "f32[160, 960, 1, 1]" = convolution_backward_1[1];  convolution_backward_1 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        add_271: "f32[2, 960, 1, 1]" = torch.ops.aten.add.Tensor(unsqueeze_223, 3)
        clamp_min_26: "f32[2, 960, 1, 1]" = torch.ops.aten.clamp_min.default(add_271, 0);  add_271 = None
        clamp_max_26: "f32[2, 960, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_26, 6);  clamp_min_26 = None
        div_26: "f32[2, 960, 1, 1]" = torch.ops.aten.div.Tensor(clamp_max_26, 6);  clamp_max_26 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_389: "f32[2, 960, 7, 7]" = torch.ops.aten.mul.Tensor(getitem_95, div_26);  div_26 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        sub_43: "f32[2, 960, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_43, getitem_87)
        mul_340: "f32[2, 960, 7, 7]" = torch.ops.aten.mul.Tensor(sub_43, rsqrt_43);  sub_43 = None
        unsqueeze_214: "f32[960, 1]" = torch.ops.aten.unsqueeze.default(primals_292, -1)
        unsqueeze_215: "f32[960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_214, -1);  unsqueeze_214 = None
        mul_346: "f32[2, 960, 7, 7]" = torch.ops.aten.mul.Tensor(mul_340, unsqueeze_215);  mul_340 = unsqueeze_215 = None
        unsqueeze_216: "f32[960, 1]" = torch.ops.aten.unsqueeze.default(primals_293, -1);  primals_293 = None
        unsqueeze_217: "f32[960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_216, -1);  unsqueeze_216 = None
        add_267: "f32[2, 960, 7, 7]" = torch.ops.aten.add.Tensor(mul_346, unsqueeze_217);  mul_346 = unsqueeze_217 = None
        add_268: "f32[2, 960, 7, 7]" = torch.ops.aten.add.Tensor(add_267, 3)
        clamp_min_25: "f32[2, 960, 7, 7]" = torch.ops.aten.clamp_min.default(add_268, 0);  add_268 = None
        clamp_max_25: "f32[2, 960, 7, 7]" = torch.ops.aten.clamp_max.default(clamp_min_25, 6);  clamp_min_25 = None
        mul_347: "f32[2, 960, 7, 7]" = torch.ops.aten.mul.Tensor(add_267, clamp_max_25);  clamp_max_25 = None
        div_25: "f32[2, 960, 7, 7]" = torch.ops.aten.div.Tensor(mul_347, 6);  mul_347 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_390: "f32[2, 960, 7, 7]" = torch.ops.aten.mul.Tensor(getitem_95, div_25);  getitem_95 = div_25 = None
        sum_23: "f32[2, 960, 1, 1]" = torch.ops.aten.sum.dim_IntList(mul_390, [2, 3], True);  mul_390 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        gt: "b8[2, 960, 1, 1]" = torch.ops.aten.gt.Scalar(unsqueeze_223, -3.0)
        lt_3: "b8[2, 960, 1, 1]" = torch.ops.aten.lt.Scalar(unsqueeze_223, 3.0);  unsqueeze_223 = None
        bitwise_and: "b8[2, 960, 1, 1]" = torch.ops.aten.bitwise_and.Tensor(gt, lt_3);  gt = lt_3 = None
        mul_391: "f32[2, 960, 1, 1]" = torch.ops.aten.mul.Tensor(sum_23, 0.16666666666666666);  sum_23 = None
        where_4: "f32[2, 960, 1, 1]" = torch.ops.aten.where.self(bitwise_and, mul_391, full_default);  bitwise_and = mul_391 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:79 in channel_sum, code: return y[:,:,None,None]
        squeeze_138: "f32[2, 960, 1]" = torch.ops.aten.squeeze.dim(where_4, 3);  where_4 = None
        squeeze_139: "f32[2, 960]" = torch.ops.aten.squeeze.dim(squeeze_138, 2);  squeeze_138 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:78 in channel_sum, code: if self.bias is not None:y=y+self.bias
        sum_24: "f32[1, 960]" = torch.ops.aten.sum.dim_IntList(squeeze_139, [0], True)
        view_36: "f32[960]" = torch.ops.aten.reshape.default(sum_24, [960]);  sum_24 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:77 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_256: "f32[2, 960, 1]" = torch.ops.aten.unsqueeze.default(squeeze_139, -1);  squeeze_139 = None
        expand_1: "f32[2, 960, 240]" = torch.ops.aten.expand.default(unsqueeze_256, [2, 960, 240]);  unsqueeze_256 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:76 in channel_sum, code: v=x.flatten(1)
        view_30: "f32[2, 240]" = torch.ops.aten.reshape.default(relu_18, [2, 240])

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:77 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_221: "f32[2, 1, 240]" = torch.ops.aten.unsqueeze.default(view_30, 1);  view_30 = None
        mul_392: "f32[2, 960, 240]" = torch.ops.aten.mul.Tensor(expand_1, unsqueeze_221);  unsqueeze_221 = None
        view_31: "f32[960, 240]" = torch.ops.aten.reshape.default(primals_296, [960, 240]);  primals_296 = None
        mul_393: "f32[2, 960, 240]" = torch.ops.aten.mul.Tensor(expand_1, view_31);  expand_1 = view_31 = None
        sum_25: "f32[2, 1, 240]" = torch.ops.aten.sum.dim_IntList(mul_393, [1], True);  mul_393 = None
        sum_26: "f32[1, 960, 240]" = torch.ops.aten.sum.dim_IntList(mul_392, [0], True);  mul_392 = None
        view_37: "f32[960, 240]" = torch.ops.aten.reshape.default(sum_26, [960, 240]);  sum_26 = None
        view_38: "f32[960, 240, 1, 1]" = torch.ops.aten.reshape.default(view_37, [960, 240, 1, 1]);  view_37 = None
        squeeze_140: "f32[2, 240]" = torch.ops.aten.squeeze.dim(sum_25, 1);  sum_25 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:76 in channel_sum, code: v=x.flatten(1)
        view_39: "f32[2, 240, 1, 1]" = torch.ops.aten.reshape.default(squeeze_140, [2, 240, 1, 1]);  squeeze_140 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        le_2: "b8[2, 240, 1, 1]" = torch.ops.aten.le.Scalar(relu_18, 0);  relu_18 = None
        where_5: "f32[2, 240, 1, 1]" = torch.ops.aten.where.self(le_2, full_default, view_39);  le_2 = view_39 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:79 in channel_sum, code: return y[:,:,None,None]
        squeeze_141: "f32[2, 240, 1]" = torch.ops.aten.squeeze.dim(where_5, 3);  where_5 = None
        squeeze_142: "f32[2, 240]" = torch.ops.aten.squeeze.dim(squeeze_141, 2);  squeeze_141 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:78 in channel_sum, code: if self.bias is not None:y=y+self.bias
        sum_27: "f32[1, 240]" = torch.ops.aten.sum.dim_IntList(squeeze_142, [0], True)
        view_40: "f32[240]" = torch.ops.aten.reshape.default(sum_27, [240]);  sum_27 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:77 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_257: "f32[2, 240, 1]" = torch.ops.aten.unsqueeze.default(squeeze_142, -1);  squeeze_142 = None
        expand_2: "f32[2, 240, 960]" = torch.ops.aten.expand.default(unsqueeze_257, [2, 240, 960]);  unsqueeze_257 = None
        mul_394: "f32[2, 240, 960]" = torch.ops.aten.mul.Tensor(expand_2, unsqueeze_218);  unsqueeze_218 = None
        view_29: "f32[240, 960]" = torch.ops.aten.reshape.default(primals_294, [240, 960]);  primals_294 = None
        mul_395: "f32[2, 240, 960]" = torch.ops.aten.mul.Tensor(expand_2, view_29);  expand_2 = view_29 = None
        sum_28: "f32[2, 1, 960]" = torch.ops.aten.sum.dim_IntList(mul_395, [1], True);  mul_395 = None
        sum_29: "f32[1, 240, 960]" = torch.ops.aten.sum.dim_IntList(mul_394, [0], True);  mul_394 = None
        view_41: "f32[240, 960]" = torch.ops.aten.reshape.default(sum_29, [240, 960]);  sum_29 = None
        view_42: "f32[240, 960, 1, 1]" = torch.ops.aten.reshape.default(view_41, [240, 960, 1, 1]);  view_41 = None
        squeeze_143: "f32[2, 960]" = torch.ops.aten.squeeze.dim(sum_28, 1);  sum_28 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:76 in channel_sum, code: v=x.flatten(1)
        view_43: "f32[2, 960, 1, 1]" = torch.ops.aten.reshape.default(squeeze_143, [2, 960, 1, 1]);  squeeze_143 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        expand_3: "f32[2, 960, 7, 7]" = torch.ops.aten.expand.default(view_43, [2, 960, 7, 7]);  view_43 = None
        div_33: "f32[2, 960, 7, 7]" = torch.ops.aten.div.Scalar(expand_3, 49);  expand_3 = None
        add_287: "f32[2, 960, 7, 7]" = torch.ops.aten.add.Tensor(mul_389, div_33);  mul_389 = div_33 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        le_3: "b8[2, 960, 7, 7]" = torch.ops.aten.le.Scalar(add_267, -3)
        lt_4: "b8[2, 960, 7, 7]" = torch.ops.aten.lt.Scalar(add_267, 3)
        div_34: "f32[2, 960, 7, 7]" = torch.ops.aten.div.Tensor(add_267, 3);  add_267 = None
        add_288: "f32[2, 960, 7, 7]" = torch.ops.aten.add.Tensor(div_34, 0.5);  div_34 = None
        mul_396: "f32[2, 960, 7, 7]" = torch.ops.aten.mul.Tensor(add_287, add_288);  add_288 = None
        where_6: "f32[2, 960, 7, 7]" = torch.ops.aten.where.self(lt_4, mul_396, add_287);  lt_4 = mul_396 = add_287 = None
        where_7: "f32[2, 960, 7, 7]" = torch.ops.aten.where.self(le_3, full_default, where_6);  le_3 = where_6 = None
        squeeze_129: "f32[960]" = torch.ops.aten.squeeze.dims(getitem_87, [0, 2, 3]);  getitem_87 = None
        unsqueeze_258: "f32[1, 960]" = torch.ops.aten.unsqueeze.default(squeeze_129, 0);  squeeze_129 = None
        unsqueeze_259: "f32[1, 960, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_258, 2);  unsqueeze_258 = None
        unsqueeze_260: "f32[1, 960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_259, 3);  unsqueeze_259 = None
        sum_30: "f32[960]" = torch.ops.aten.sum.dim_IntList(where_7, [0, 2, 3])
        sub_54: "f32[2, 960, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_43, unsqueeze_260);  convolution_43 = unsqueeze_260 = None
        mul_397: "f32[2, 960, 7, 7]" = torch.ops.aten.mul.Tensor(where_7, sub_54)
        sum_31: "f32[960]" = torch.ops.aten.sum.dim_IntList(mul_397, [0, 2, 3]);  mul_397 = None
        mul_398: "f32[960]" = torch.ops.aten.mul.Tensor(sum_30, 0.01020408163265306)
        unsqueeze_261: "f32[1, 960]" = torch.ops.aten.unsqueeze.default(mul_398, 0);  mul_398 = None
        unsqueeze_262: "f32[1, 960, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_261, 2);  unsqueeze_261 = None
        unsqueeze_263: "f32[1, 960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_262, 3);  unsqueeze_262 = None
        mul_399: "f32[960]" = torch.ops.aten.mul.Tensor(sum_31, 0.01020408163265306)
        squeeze_130: "f32[960]" = torch.ops.aten.squeeze.dims(rsqrt_43, [0, 2, 3]);  rsqrt_43 = None
        mul_400: "f32[960]" = torch.ops.aten.mul.Tensor(squeeze_130, squeeze_130)
        mul_401: "f32[960]" = torch.ops.aten.mul.Tensor(mul_399, mul_400);  mul_399 = mul_400 = None
        unsqueeze_264: "f32[1, 960]" = torch.ops.aten.unsqueeze.default(mul_401, 0);  mul_401 = None
        unsqueeze_265: "f32[1, 960, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_264, 2);  unsqueeze_264 = None
        unsqueeze_266: "f32[1, 960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_265, 3);  unsqueeze_265 = None
        mul_402: "f32[960]" = torch.ops.aten.mul.Tensor(squeeze_130, primals_292);  primals_292 = None
        unsqueeze_267: "f32[1, 960]" = torch.ops.aten.unsqueeze.default(mul_402, 0);  mul_402 = None
        unsqueeze_268: "f32[1, 960, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_267, 2);  unsqueeze_267 = None
        unsqueeze_269: "f32[1, 960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_268, 3);  unsqueeze_268 = None
        mul_403: "f32[2, 960, 7, 7]" = torch.ops.aten.mul.Tensor(sub_54, unsqueeze_266);  sub_54 = unsqueeze_266 = None
        sub_56: "f32[2, 960, 7, 7]" = torch.ops.aten.sub.Tensor(where_7, mul_403);  where_7 = mul_403 = None
        sub_57: "f32[2, 960, 7, 7]" = torch.ops.aten.sub.Tensor(sub_56, unsqueeze_263);  sub_56 = unsqueeze_263 = None
        mul_404: "f32[2, 960, 7, 7]" = torch.ops.aten.mul.Tensor(sub_57, unsqueeze_269);  sub_57 = unsqueeze_269 = None
        mul_405: "f32[960]" = torch.ops.aten.mul.Tensor(sum_31, squeeze_130);  sum_31 = squeeze_130 = None
        convolution_backward_2 = torch.ops.aten.convolution_backward.default(mul_404, div_24, primals_288, [0], [1, 1], [2, 2], [1, 1], False, [0, 0], 960, [True, True, False]);  mul_404 = div_24 = primals_288 = None
        getitem_98: "f32[2, 960, 7, 7]" = convolution_backward_2[0]
        getitem_99: "f32[960, 1, 5, 5]" = convolution_backward_2[1];  convolution_backward_2 = None
        sub_42: "f32[2, 960, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_42, getitem_85)
        mul_332: "f32[2, 960, 7, 7]" = torch.ops.aten.mul.Tensor(sub_42, rsqrt_42);  sub_42 = None
        unsqueeze_210: "f32[960, 1]" = torch.ops.aten.unsqueeze.default(primals_286, -1)
        unsqueeze_211: "f32[960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_210, -1);  unsqueeze_210 = None
        mul_338: "f32[2, 960, 7, 7]" = torch.ops.aten.mul.Tensor(mul_332, unsqueeze_211);  mul_332 = unsqueeze_211 = None
        unsqueeze_212: "f32[960, 1]" = torch.ops.aten.unsqueeze.default(primals_287, -1);  primals_287 = None
        unsqueeze_213: "f32[960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_212, -1);  unsqueeze_212 = None
        add_261: "f32[2, 960, 7, 7]" = torch.ops.aten.add.Tensor(mul_338, unsqueeze_213);  mul_338 = unsqueeze_213 = None
        le_4: "b8[2, 960, 7, 7]" = torch.ops.aten.le.Scalar(add_261, -3)
        lt_5: "b8[2, 960, 7, 7]" = torch.ops.aten.lt.Scalar(add_261, 3)
        div_35: "f32[2, 960, 7, 7]" = torch.ops.aten.div.Tensor(add_261, 3);  add_261 = None
        add_289: "f32[2, 960, 7, 7]" = torch.ops.aten.add.Tensor(div_35, 0.5);  div_35 = None
        mul_406: "f32[2, 960, 7, 7]" = torch.ops.aten.mul.Tensor(getitem_98, add_289);  add_289 = None
        where_8: "f32[2, 960, 7, 7]" = torch.ops.aten.where.self(lt_5, mul_406, getitem_98);  lt_5 = mul_406 = getitem_98 = None
        where_9: "f32[2, 960, 7, 7]" = torch.ops.aten.where.self(le_4, full_default, where_8);  le_4 = where_8 = None
        squeeze_126: "f32[960]" = torch.ops.aten.squeeze.dims(getitem_85, [0, 2, 3]);  getitem_85 = None
        unsqueeze_270: "f32[1, 960]" = torch.ops.aten.unsqueeze.default(squeeze_126, 0);  squeeze_126 = None
        unsqueeze_271: "f32[1, 960, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_270, 2);  unsqueeze_270 = None
        unsqueeze_272: "f32[1, 960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_271, 3);  unsqueeze_271 = None
        sum_32: "f32[960]" = torch.ops.aten.sum.dim_IntList(where_9, [0, 2, 3])
        sub_58: "f32[2, 960, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_42, unsqueeze_272);  convolution_42 = unsqueeze_272 = None
        mul_407: "f32[2, 960, 7, 7]" = torch.ops.aten.mul.Tensor(where_9, sub_58)
        sum_33: "f32[960]" = torch.ops.aten.sum.dim_IntList(mul_407, [0, 2, 3]);  mul_407 = None
        mul_408: "f32[960]" = torch.ops.aten.mul.Tensor(sum_32, 0.01020408163265306)
        unsqueeze_273: "f32[1, 960]" = torch.ops.aten.unsqueeze.default(mul_408, 0);  mul_408 = None
        unsqueeze_274: "f32[1, 960, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_273, 2);  unsqueeze_273 = None
        unsqueeze_275: "f32[1, 960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_274, 3);  unsqueeze_274 = None
        mul_409: "f32[960]" = torch.ops.aten.mul.Tensor(sum_33, 0.01020408163265306)
        squeeze_127: "f32[960]" = torch.ops.aten.squeeze.dims(rsqrt_42, [0, 2, 3]);  rsqrt_42 = None
        mul_410: "f32[960]" = torch.ops.aten.mul.Tensor(squeeze_127, squeeze_127)
        mul_411: "f32[960]" = torch.ops.aten.mul.Tensor(mul_409, mul_410);  mul_409 = mul_410 = None
        unsqueeze_276: "f32[1, 960]" = torch.ops.aten.unsqueeze.default(mul_411, 0);  mul_411 = None
        unsqueeze_277: "f32[1, 960, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_276, 2);  unsqueeze_276 = None
        unsqueeze_278: "f32[1, 960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_277, 3);  unsqueeze_277 = None
        mul_412: "f32[960]" = torch.ops.aten.mul.Tensor(squeeze_127, primals_286);  primals_286 = None
        unsqueeze_279: "f32[1, 960]" = torch.ops.aten.unsqueeze.default(mul_412, 0);  mul_412 = None
        unsqueeze_280: "f32[1, 960, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_279, 2);  unsqueeze_279 = None
        unsqueeze_281: "f32[1, 960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_280, 3);  unsqueeze_280 = None
        mul_413: "f32[2, 960, 7, 7]" = torch.ops.aten.mul.Tensor(sub_58, unsqueeze_278);  sub_58 = unsqueeze_278 = None
        sub_60: "f32[2, 960, 7, 7]" = torch.ops.aten.sub.Tensor(where_9, mul_413);  where_9 = mul_413 = None
        sub_61: "f32[2, 960, 7, 7]" = torch.ops.aten.sub.Tensor(sub_60, unsqueeze_275);  sub_60 = unsqueeze_275 = None
        mul_414: "f32[2, 960, 7, 7]" = torch.ops.aten.mul.Tensor(sub_61, unsqueeze_281);  sub_61 = unsqueeze_281 = None
        mul_415: "f32[960]" = torch.ops.aten.mul.Tensor(sum_33, squeeze_127);  sum_33 = squeeze_127 = None
        convolution_backward_3 = torch.ops.aten.convolution_backward.default(mul_414, add_256, primals_282, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_414 = add_256 = primals_282 = None
        getitem_101: "f32[2, 160, 7, 7]" = convolution_backward_3[0]
        getitem_102: "f32[960, 160, 1, 1]" = convolution_backward_3[1];  convolution_backward_3 = None
        add_290: "f32[2, 160, 7, 7]" = torch.ops.aten.add.Tensor(getitem_92, getitem_101);  getitem_92 = getitem_101 = None
        sum_34: "f32[160]" = torch.ops.aten.sum.dim_IntList(add_290, [0, 2, 3])
        sub_62: "f32[2, 160, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_41, unsqueeze_284);  convolution_41 = unsqueeze_284 = None
        mul_416: "f32[2, 160, 7, 7]" = torch.ops.aten.mul.Tensor(add_290, sub_62)
        sum_35: "f32[160]" = torch.ops.aten.sum.dim_IntList(mul_416, [0, 2, 3]);  mul_416 = None
        mul_417: "f32[160]" = torch.ops.aten.mul.Tensor(sum_34, 0.01020408163265306)
        unsqueeze_285: "f32[1, 160]" = torch.ops.aten.unsqueeze.default(mul_417, 0);  mul_417 = None
        unsqueeze_286: "f32[1, 160, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_285, 2);  unsqueeze_285 = None
        unsqueeze_287: "f32[1, 160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_286, 3);  unsqueeze_286 = None
        mul_418: "f32[160]" = torch.ops.aten.mul.Tensor(sum_35, 0.01020408163265306)
        mul_419: "f32[160]" = torch.ops.aten.mul.Tensor(squeeze_124, squeeze_124)
        mul_420: "f32[160]" = torch.ops.aten.mul.Tensor(mul_418, mul_419);  mul_418 = mul_419 = None
        unsqueeze_288: "f32[1, 160]" = torch.ops.aten.unsqueeze.default(mul_420, 0);  mul_420 = None
        unsqueeze_289: "f32[1, 160, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_288, 2);  unsqueeze_288 = None
        unsqueeze_290: "f32[1, 160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_289, 3);  unsqueeze_289 = None
        mul_421: "f32[160]" = torch.ops.aten.mul.Tensor(squeeze_124, primals_280);  primals_280 = None
        unsqueeze_291: "f32[1, 160]" = torch.ops.aten.unsqueeze.default(mul_421, 0);  mul_421 = None
        unsqueeze_292: "f32[1, 160, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_291, 2);  unsqueeze_291 = None
        unsqueeze_293: "f32[1, 160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_292, 3);  unsqueeze_292 = None
        mul_422: "f32[2, 160, 7, 7]" = torch.ops.aten.mul.Tensor(sub_62, unsqueeze_290);  sub_62 = unsqueeze_290 = None
        sub_64: "f32[2, 160, 7, 7]" = torch.ops.aten.sub.Tensor(add_290, mul_422);  mul_422 = None
        sub_65: "f32[2, 160, 7, 7]" = torch.ops.aten.sub.Tensor(sub_64, unsqueeze_287);  sub_64 = unsqueeze_287 = None
        mul_423: "f32[2, 160, 7, 7]" = torch.ops.aten.mul.Tensor(sub_65, unsqueeze_293);  sub_65 = unsqueeze_293 = None
        mul_424: "f32[160]" = torch.ops.aten.mul.Tensor(sum_35, squeeze_124);  sum_35 = squeeze_124 = None
        convolution_backward_4 = torch.ops.aten.convolution_backward.default(mul_423, mul_324, primals_276, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_423 = mul_324 = primals_276 = None
        getitem_104: "f32[2, 960, 7, 7]" = convolution_backward_4[0]
        getitem_105: "f32[160, 960, 1, 1]" = convolution_backward_4[1];  convolution_backward_4 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        add_250: "f32[2, 960, 1, 1]" = torch.ops.aten.add.Tensor(unsqueeze_205, 3)
        clamp_min_23: "f32[2, 960, 1, 1]" = torch.ops.aten.clamp_min.default(add_250, 0);  add_250 = None
        clamp_max_23: "f32[2, 960, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_23, 6);  clamp_min_23 = None
        div_23: "f32[2, 960, 1, 1]" = torch.ops.aten.div.Tensor(clamp_max_23, 6);  clamp_max_23 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_425: "f32[2, 960, 7, 7]" = torch.ops.aten.mul.Tensor(getitem_104, div_23);  div_23 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        sub_40: "f32[2, 960, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_40, getitem_81)
        mul_314: "f32[2, 960, 7, 7]" = torch.ops.aten.mul.Tensor(sub_40, rsqrt_40);  sub_40 = None
        unsqueeze_196: "f32[960, 1]" = torch.ops.aten.unsqueeze.default(primals_270, -1)
        unsqueeze_197: "f32[960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_196, -1);  unsqueeze_196 = None
        mul_320: "f32[2, 960, 7, 7]" = torch.ops.aten.mul.Tensor(mul_314, unsqueeze_197);  mul_314 = unsqueeze_197 = None
        unsqueeze_198: "f32[960, 1]" = torch.ops.aten.unsqueeze.default(primals_271, -1);  primals_271 = None
        unsqueeze_199: "f32[960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_198, -1);  unsqueeze_198 = None
        add_246: "f32[2, 960, 7, 7]" = torch.ops.aten.add.Tensor(mul_320, unsqueeze_199);  mul_320 = unsqueeze_199 = None
        add_247: "f32[2, 960, 7, 7]" = torch.ops.aten.add.Tensor(add_246, 3)
        clamp_min_22: "f32[2, 960, 7, 7]" = torch.ops.aten.clamp_min.default(add_247, 0);  add_247 = None
        clamp_max_22: "f32[2, 960, 7, 7]" = torch.ops.aten.clamp_max.default(clamp_min_22, 6);  clamp_min_22 = None
        mul_321: "f32[2, 960, 7, 7]" = torch.ops.aten.mul.Tensor(add_246, clamp_max_22);  clamp_max_22 = None
        div_22: "f32[2, 960, 7, 7]" = torch.ops.aten.div.Tensor(mul_321, 6);  mul_321 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_426: "f32[2, 960, 7, 7]" = torch.ops.aten.mul.Tensor(getitem_104, div_22);  getitem_104 = div_22 = None
        sum_36: "f32[2, 960, 1, 1]" = torch.ops.aten.sum.dim_IntList(mul_426, [2, 3], True);  mul_426 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        gt_1: "b8[2, 960, 1, 1]" = torch.ops.aten.gt.Scalar(unsqueeze_205, -3.0)
        lt_6: "b8[2, 960, 1, 1]" = torch.ops.aten.lt.Scalar(unsqueeze_205, 3.0);  unsqueeze_205 = None
        bitwise_and_1: "b8[2, 960, 1, 1]" = torch.ops.aten.bitwise_and.Tensor(gt_1, lt_6);  gt_1 = lt_6 = None
        mul_427: "f32[2, 960, 1, 1]" = torch.ops.aten.mul.Tensor(sum_36, 0.16666666666666666);  sum_36 = None
        where_10: "f32[2, 960, 1, 1]" = torch.ops.aten.where.self(bitwise_and_1, mul_427, full_default);  bitwise_and_1 = mul_427 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:79 in channel_sum, code: return y[:,:,None,None]
        squeeze_144: "f32[2, 960, 1]" = torch.ops.aten.squeeze.dim(where_10, 3);  where_10 = None
        squeeze_145: "f32[2, 960]" = torch.ops.aten.squeeze.dim(squeeze_144, 2);  squeeze_144 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:78 in channel_sum, code: if self.bias is not None:y=y+self.bias
        sum_37: "f32[1, 960]" = torch.ops.aten.sum.dim_IntList(squeeze_145, [0], True)
        view_44: "f32[960]" = torch.ops.aten.reshape.default(sum_37, [960]);  sum_37 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:77 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_294: "f32[2, 960, 1]" = torch.ops.aten.unsqueeze.default(squeeze_145, -1);  squeeze_145 = None
        expand_4: "f32[2, 960, 240]" = torch.ops.aten.expand.default(unsqueeze_294, [2, 960, 240]);  unsqueeze_294 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:76 in channel_sum, code: v=x.flatten(1)
        view_26: "f32[2, 240]" = torch.ops.aten.reshape.default(relu_17, [2, 240])

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:77 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_203: "f32[2, 1, 240]" = torch.ops.aten.unsqueeze.default(view_26, 1);  view_26 = None
        mul_428: "f32[2, 960, 240]" = torch.ops.aten.mul.Tensor(expand_4, unsqueeze_203);  unsqueeze_203 = None
        view_27: "f32[960, 240]" = torch.ops.aten.reshape.default(primals_274, [960, 240]);  primals_274 = None
        mul_429: "f32[2, 960, 240]" = torch.ops.aten.mul.Tensor(expand_4, view_27);  expand_4 = view_27 = None
        sum_38: "f32[2, 1, 240]" = torch.ops.aten.sum.dim_IntList(mul_429, [1], True);  mul_429 = None
        sum_39: "f32[1, 960, 240]" = torch.ops.aten.sum.dim_IntList(mul_428, [0], True);  mul_428 = None
        view_45: "f32[960, 240]" = torch.ops.aten.reshape.default(sum_39, [960, 240]);  sum_39 = None
        view_46: "f32[960, 240, 1, 1]" = torch.ops.aten.reshape.default(view_45, [960, 240, 1, 1]);  view_45 = None
        squeeze_146: "f32[2, 240]" = torch.ops.aten.squeeze.dim(sum_38, 1);  sum_38 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:76 in channel_sum, code: v=x.flatten(1)
        view_47: "f32[2, 240, 1, 1]" = torch.ops.aten.reshape.default(squeeze_146, [2, 240, 1, 1]);  squeeze_146 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        le_5: "b8[2, 240, 1, 1]" = torch.ops.aten.le.Scalar(relu_17, 0);  relu_17 = None
        where_11: "f32[2, 240, 1, 1]" = torch.ops.aten.where.self(le_5, full_default, view_47);  le_5 = view_47 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:79 in channel_sum, code: return y[:,:,None,None]
        squeeze_147: "f32[2, 240, 1]" = torch.ops.aten.squeeze.dim(where_11, 3);  where_11 = None
        squeeze_148: "f32[2, 240]" = torch.ops.aten.squeeze.dim(squeeze_147, 2);  squeeze_147 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:78 in channel_sum, code: if self.bias is not None:y=y+self.bias
        sum_40: "f32[1, 240]" = torch.ops.aten.sum.dim_IntList(squeeze_148, [0], True)
        view_48: "f32[240]" = torch.ops.aten.reshape.default(sum_40, [240]);  sum_40 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:77 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_295: "f32[2, 240, 1]" = torch.ops.aten.unsqueeze.default(squeeze_148, -1);  squeeze_148 = None
        expand_5: "f32[2, 240, 960]" = torch.ops.aten.expand.default(unsqueeze_295, [2, 240, 960]);  unsqueeze_295 = None
        mul_430: "f32[2, 240, 960]" = torch.ops.aten.mul.Tensor(expand_5, unsqueeze_200);  unsqueeze_200 = None
        view_25: "f32[240, 960]" = torch.ops.aten.reshape.default(primals_272, [240, 960]);  primals_272 = None
        mul_431: "f32[2, 240, 960]" = torch.ops.aten.mul.Tensor(expand_5, view_25);  expand_5 = view_25 = None
        sum_41: "f32[2, 1, 960]" = torch.ops.aten.sum.dim_IntList(mul_431, [1], True);  mul_431 = None
        sum_42: "f32[1, 240, 960]" = torch.ops.aten.sum.dim_IntList(mul_430, [0], True);  mul_430 = None
        view_49: "f32[240, 960]" = torch.ops.aten.reshape.default(sum_42, [240, 960]);  sum_42 = None
        view_50: "f32[240, 960, 1, 1]" = torch.ops.aten.reshape.default(view_49, [240, 960, 1, 1]);  view_49 = None
        squeeze_149: "f32[2, 960]" = torch.ops.aten.squeeze.dim(sum_41, 1);  sum_41 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:76 in channel_sum, code: v=x.flatten(1)
        view_51: "f32[2, 960, 1, 1]" = torch.ops.aten.reshape.default(squeeze_149, [2, 960, 1, 1]);  squeeze_149 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        expand_6: "f32[2, 960, 7, 7]" = torch.ops.aten.expand.default(view_51, [2, 960, 7, 7]);  view_51 = None
        div_36: "f32[2, 960, 7, 7]" = torch.ops.aten.div.Scalar(expand_6, 49);  expand_6 = None
        add_291: "f32[2, 960, 7, 7]" = torch.ops.aten.add.Tensor(mul_425, div_36);  mul_425 = div_36 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        le_6: "b8[2, 960, 7, 7]" = torch.ops.aten.le.Scalar(add_246, -3)
        lt_7: "b8[2, 960, 7, 7]" = torch.ops.aten.lt.Scalar(add_246, 3)
        div_37: "f32[2, 960, 7, 7]" = torch.ops.aten.div.Tensor(add_246, 3);  add_246 = None
        add_292: "f32[2, 960, 7, 7]" = torch.ops.aten.add.Tensor(div_37, 0.5);  div_37 = None
        mul_432: "f32[2, 960, 7, 7]" = torch.ops.aten.mul.Tensor(add_291, add_292);  add_292 = None
        where_12: "f32[2, 960, 7, 7]" = torch.ops.aten.where.self(lt_7, mul_432, add_291);  lt_7 = mul_432 = add_291 = None
        where_13: "f32[2, 960, 7, 7]" = torch.ops.aten.where.self(le_6, full_default, where_12);  le_6 = where_12 = None
        squeeze_120: "f32[960]" = torch.ops.aten.squeeze.dims(getitem_81, [0, 2, 3]);  getitem_81 = None
        unsqueeze_296: "f32[1, 960]" = torch.ops.aten.unsqueeze.default(squeeze_120, 0);  squeeze_120 = None
        unsqueeze_297: "f32[1, 960, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_296, 2);  unsqueeze_296 = None
        unsqueeze_298: "f32[1, 960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_297, 3);  unsqueeze_297 = None
        sum_43: "f32[960]" = torch.ops.aten.sum.dim_IntList(where_13, [0, 2, 3])
        sub_66: "f32[2, 960, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_40, unsqueeze_298);  convolution_40 = unsqueeze_298 = None
        mul_433: "f32[2, 960, 7, 7]" = torch.ops.aten.mul.Tensor(where_13, sub_66)
        sum_44: "f32[960]" = torch.ops.aten.sum.dim_IntList(mul_433, [0, 2, 3]);  mul_433 = None
        mul_434: "f32[960]" = torch.ops.aten.mul.Tensor(sum_43, 0.01020408163265306)
        unsqueeze_299: "f32[1, 960]" = torch.ops.aten.unsqueeze.default(mul_434, 0);  mul_434 = None
        unsqueeze_300: "f32[1, 960, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_299, 2);  unsqueeze_299 = None
        unsqueeze_301: "f32[1, 960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_300, 3);  unsqueeze_300 = None
        mul_435: "f32[960]" = torch.ops.aten.mul.Tensor(sum_44, 0.01020408163265306)
        squeeze_121: "f32[960]" = torch.ops.aten.squeeze.dims(rsqrt_40, [0, 2, 3]);  rsqrt_40 = None
        mul_436: "f32[960]" = torch.ops.aten.mul.Tensor(squeeze_121, squeeze_121)
        mul_437: "f32[960]" = torch.ops.aten.mul.Tensor(mul_435, mul_436);  mul_435 = mul_436 = None
        unsqueeze_302: "f32[1, 960]" = torch.ops.aten.unsqueeze.default(mul_437, 0);  mul_437 = None
        unsqueeze_303: "f32[1, 960, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_302, 2);  unsqueeze_302 = None
        unsqueeze_304: "f32[1, 960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_303, 3);  unsqueeze_303 = None
        mul_438: "f32[960]" = torch.ops.aten.mul.Tensor(squeeze_121, primals_270);  primals_270 = None
        unsqueeze_305: "f32[1, 960]" = torch.ops.aten.unsqueeze.default(mul_438, 0);  mul_438 = None
        unsqueeze_306: "f32[1, 960, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_305, 2);  unsqueeze_305 = None
        unsqueeze_307: "f32[1, 960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_306, 3);  unsqueeze_306 = None
        mul_439: "f32[2, 960, 7, 7]" = torch.ops.aten.mul.Tensor(sub_66, unsqueeze_304);  sub_66 = unsqueeze_304 = None
        sub_68: "f32[2, 960, 7, 7]" = torch.ops.aten.sub.Tensor(where_13, mul_439);  where_13 = mul_439 = None
        sub_69: "f32[2, 960, 7, 7]" = torch.ops.aten.sub.Tensor(sub_68, unsqueeze_301);  sub_68 = unsqueeze_301 = None
        mul_440: "f32[2, 960, 7, 7]" = torch.ops.aten.mul.Tensor(sub_69, unsqueeze_307);  sub_69 = unsqueeze_307 = None
        mul_441: "f32[960]" = torch.ops.aten.mul.Tensor(sum_44, squeeze_121);  sum_44 = squeeze_121 = None
        convolution_backward_5 = torch.ops.aten.convolution_backward.default(mul_440, div_21, primals_266, [0], [1, 1], [2, 2], [1, 1], False, [0, 0], 960, [True, True, False]);  mul_440 = div_21 = primals_266 = None
        getitem_107: "f32[2, 960, 7, 7]" = convolution_backward_5[0]
        getitem_108: "f32[960, 1, 5, 5]" = convolution_backward_5[1];  convolution_backward_5 = None
        sub_39: "f32[2, 960, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_39, getitem_79)
        mul_306: "f32[2, 960, 7, 7]" = torch.ops.aten.mul.Tensor(sub_39, rsqrt_39);  sub_39 = None
        unsqueeze_192: "f32[960, 1]" = torch.ops.aten.unsqueeze.default(primals_264, -1)
        unsqueeze_193: "f32[960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_192, -1);  unsqueeze_192 = None
        mul_312: "f32[2, 960, 7, 7]" = torch.ops.aten.mul.Tensor(mul_306, unsqueeze_193);  mul_306 = unsqueeze_193 = None
        unsqueeze_194: "f32[960, 1]" = torch.ops.aten.unsqueeze.default(primals_265, -1);  primals_265 = None
        unsqueeze_195: "f32[960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_194, -1);  unsqueeze_194 = None
        add_240: "f32[2, 960, 7, 7]" = torch.ops.aten.add.Tensor(mul_312, unsqueeze_195);  mul_312 = unsqueeze_195 = None
        le_7: "b8[2, 960, 7, 7]" = torch.ops.aten.le.Scalar(add_240, -3)
        lt_8: "b8[2, 960, 7, 7]" = torch.ops.aten.lt.Scalar(add_240, 3)
        div_38: "f32[2, 960, 7, 7]" = torch.ops.aten.div.Tensor(add_240, 3);  add_240 = None
        add_293: "f32[2, 960, 7, 7]" = torch.ops.aten.add.Tensor(div_38, 0.5);  div_38 = None
        mul_442: "f32[2, 960, 7, 7]" = torch.ops.aten.mul.Tensor(getitem_107, add_293);  add_293 = None
        where_14: "f32[2, 960, 7, 7]" = torch.ops.aten.where.self(lt_8, mul_442, getitem_107);  lt_8 = mul_442 = getitem_107 = None
        where_15: "f32[2, 960, 7, 7]" = torch.ops.aten.where.self(le_7, full_default, where_14);  le_7 = where_14 = None
        squeeze_117: "f32[960]" = torch.ops.aten.squeeze.dims(getitem_79, [0, 2, 3]);  getitem_79 = None
        unsqueeze_308: "f32[1, 960]" = torch.ops.aten.unsqueeze.default(squeeze_117, 0);  squeeze_117 = None
        unsqueeze_309: "f32[1, 960, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_308, 2);  unsqueeze_308 = None
        unsqueeze_310: "f32[1, 960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_309, 3);  unsqueeze_309 = None
        sum_45: "f32[960]" = torch.ops.aten.sum.dim_IntList(where_15, [0, 2, 3])
        sub_70: "f32[2, 960, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_39, unsqueeze_310);  convolution_39 = unsqueeze_310 = None
        mul_443: "f32[2, 960, 7, 7]" = torch.ops.aten.mul.Tensor(where_15, sub_70)
        sum_46: "f32[960]" = torch.ops.aten.sum.dim_IntList(mul_443, [0, 2, 3]);  mul_443 = None
        mul_444: "f32[960]" = torch.ops.aten.mul.Tensor(sum_45, 0.01020408163265306)
        unsqueeze_311: "f32[1, 960]" = torch.ops.aten.unsqueeze.default(mul_444, 0);  mul_444 = None
        unsqueeze_312: "f32[1, 960, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_311, 2);  unsqueeze_311 = None
        unsqueeze_313: "f32[1, 960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_312, 3);  unsqueeze_312 = None
        mul_445: "f32[960]" = torch.ops.aten.mul.Tensor(sum_46, 0.01020408163265306)
        squeeze_118: "f32[960]" = torch.ops.aten.squeeze.dims(rsqrt_39, [0, 2, 3]);  rsqrt_39 = None
        mul_446: "f32[960]" = torch.ops.aten.mul.Tensor(squeeze_118, squeeze_118)
        mul_447: "f32[960]" = torch.ops.aten.mul.Tensor(mul_445, mul_446);  mul_445 = mul_446 = None
        unsqueeze_314: "f32[1, 960]" = torch.ops.aten.unsqueeze.default(mul_447, 0);  mul_447 = None
        unsqueeze_315: "f32[1, 960, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_314, 2);  unsqueeze_314 = None
        unsqueeze_316: "f32[1, 960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_315, 3);  unsqueeze_315 = None
        mul_448: "f32[960]" = torch.ops.aten.mul.Tensor(squeeze_118, primals_264);  primals_264 = None
        unsqueeze_317: "f32[1, 960]" = torch.ops.aten.unsqueeze.default(mul_448, 0);  mul_448 = None
        unsqueeze_318: "f32[1, 960, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_317, 2);  unsqueeze_317 = None
        unsqueeze_319: "f32[1, 960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_318, 3);  unsqueeze_318 = None
        mul_449: "f32[2, 960, 7, 7]" = torch.ops.aten.mul.Tensor(sub_70, unsqueeze_316);  sub_70 = unsqueeze_316 = None
        sub_72: "f32[2, 960, 7, 7]" = torch.ops.aten.sub.Tensor(where_15, mul_449);  where_15 = mul_449 = None
        sub_73: "f32[2, 960, 7, 7]" = torch.ops.aten.sub.Tensor(sub_72, unsqueeze_313);  sub_72 = unsqueeze_313 = None
        mul_450: "f32[2, 960, 7, 7]" = torch.ops.aten.mul.Tensor(sub_73, unsqueeze_319);  sub_73 = unsqueeze_319 = None
        mul_451: "f32[960]" = torch.ops.aten.mul.Tensor(sum_46, squeeze_118);  sum_46 = squeeze_118 = None
        convolution_backward_6 = torch.ops.aten.convolution_backward.default(mul_450, add_235, primals_260, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_450 = add_235 = primals_260 = None
        getitem_110: "f32[2, 160, 7, 7]" = convolution_backward_6[0]
        getitem_111: "f32[960, 160, 1, 1]" = convolution_backward_6[1];  convolution_backward_6 = None
        add_294: "f32[2, 160, 7, 7]" = torch.ops.aten.add.Tensor(add_290, getitem_110);  add_290 = getitem_110 = None
        sum_47: "f32[160]" = torch.ops.aten.sum.dim_IntList(add_294, [0, 2, 3])
        sub_74: "f32[2, 160, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_38, unsqueeze_322);  convolution_38 = unsqueeze_322 = None
        mul_452: "f32[2, 160, 7, 7]" = torch.ops.aten.mul.Tensor(add_294, sub_74)
        sum_48: "f32[160]" = torch.ops.aten.sum.dim_IntList(mul_452, [0, 2, 3]);  mul_452 = None
        mul_453: "f32[160]" = torch.ops.aten.mul.Tensor(sum_47, 0.01020408163265306)
        unsqueeze_323: "f32[1, 160]" = torch.ops.aten.unsqueeze.default(mul_453, 0);  mul_453 = None
        unsqueeze_324: "f32[1, 160, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_323, 2);  unsqueeze_323 = None
        unsqueeze_325: "f32[1, 160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_324, 3);  unsqueeze_324 = None
        mul_454: "f32[160]" = torch.ops.aten.mul.Tensor(sum_48, 0.01020408163265306)
        mul_455: "f32[160]" = torch.ops.aten.mul.Tensor(squeeze_115, squeeze_115)
        mul_456: "f32[160]" = torch.ops.aten.mul.Tensor(mul_454, mul_455);  mul_454 = mul_455 = None
        unsqueeze_326: "f32[1, 160]" = torch.ops.aten.unsqueeze.default(mul_456, 0);  mul_456 = None
        unsqueeze_327: "f32[1, 160, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_326, 2);  unsqueeze_326 = None
        unsqueeze_328: "f32[1, 160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_327, 3);  unsqueeze_327 = None
        mul_457: "f32[160]" = torch.ops.aten.mul.Tensor(squeeze_115, primals_258);  primals_258 = None
        unsqueeze_329: "f32[1, 160]" = torch.ops.aten.unsqueeze.default(mul_457, 0);  mul_457 = None
        unsqueeze_330: "f32[1, 160, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_329, 2);  unsqueeze_329 = None
        unsqueeze_331: "f32[1, 160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_330, 3);  unsqueeze_330 = None
        mul_458: "f32[2, 160, 7, 7]" = torch.ops.aten.mul.Tensor(sub_74, unsqueeze_328);  sub_74 = unsqueeze_328 = None
        sub_76: "f32[2, 160, 7, 7]" = torch.ops.aten.sub.Tensor(add_294, mul_458);  add_294 = mul_458 = None
        sub_77: "f32[2, 160, 7, 7]" = torch.ops.aten.sub.Tensor(sub_76, unsqueeze_325);  sub_76 = unsqueeze_325 = None
        mul_459: "f32[2, 160, 7, 7]" = torch.ops.aten.mul.Tensor(sub_77, unsqueeze_331);  sub_77 = unsqueeze_331 = None
        mul_460: "f32[160]" = torch.ops.aten.mul.Tensor(sum_48, squeeze_115);  sum_48 = squeeze_115 = None
        convolution_backward_7 = torch.ops.aten.convolution_backward.default(mul_459, mul_298, primals_254, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_459 = mul_298 = primals_254 = None
        getitem_113: "f32[2, 672, 7, 7]" = convolution_backward_7[0]
        getitem_114: "f32[160, 672, 1, 1]" = convolution_backward_7[1];  convolution_backward_7 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        add_230: "f32[2, 672, 1, 1]" = torch.ops.aten.add.Tensor(unsqueeze_187, 3)
        clamp_min_20: "f32[2, 672, 1, 1]" = torch.ops.aten.clamp_min.default(add_230, 0);  add_230 = None
        clamp_max_20: "f32[2, 672, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_20, 6);  clamp_min_20 = None
        div_20: "f32[2, 672, 1, 1]" = torch.ops.aten.div.Tensor(clamp_max_20, 6);  clamp_max_20 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_461: "f32[2, 672, 7, 7]" = torch.ops.aten.mul.Tensor(getitem_113, div_20);  div_20 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        sub_37: "f32[2, 672, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_37, getitem_75)
        mul_288: "f32[2, 672, 7, 7]" = torch.ops.aten.mul.Tensor(sub_37, rsqrt_37);  sub_37 = None
        unsqueeze_178: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(primals_248, -1)
        unsqueeze_179: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_178, -1);  unsqueeze_178 = None
        mul_294: "f32[2, 672, 7, 7]" = torch.ops.aten.mul.Tensor(mul_288, unsqueeze_179);  mul_288 = unsqueeze_179 = None
        unsqueeze_180: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(primals_249, -1);  primals_249 = None
        unsqueeze_181: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_180, -1);  unsqueeze_180 = None
        add_226: "f32[2, 672, 7, 7]" = torch.ops.aten.add.Tensor(mul_294, unsqueeze_181);  mul_294 = unsqueeze_181 = None
        add_227: "f32[2, 672, 7, 7]" = torch.ops.aten.add.Tensor(add_226, 3)
        clamp_min_19: "f32[2, 672, 7, 7]" = torch.ops.aten.clamp_min.default(add_227, 0);  add_227 = None
        clamp_max_19: "f32[2, 672, 7, 7]" = torch.ops.aten.clamp_max.default(clamp_min_19, 6);  clamp_min_19 = None
        mul_295: "f32[2, 672, 7, 7]" = torch.ops.aten.mul.Tensor(add_226, clamp_max_19);  clamp_max_19 = None
        div_19: "f32[2, 672, 7, 7]" = torch.ops.aten.div.Tensor(mul_295, 6);  mul_295 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_462: "f32[2, 672, 7, 7]" = torch.ops.aten.mul.Tensor(getitem_113, div_19);  getitem_113 = div_19 = None
        sum_49: "f32[2, 672, 1, 1]" = torch.ops.aten.sum.dim_IntList(mul_462, [2, 3], True);  mul_462 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        gt_2: "b8[2, 672, 1, 1]" = torch.ops.aten.gt.Scalar(unsqueeze_187, -3.0)
        lt_9: "b8[2, 672, 1, 1]" = torch.ops.aten.lt.Scalar(unsqueeze_187, 3.0);  unsqueeze_187 = None
        bitwise_and_2: "b8[2, 672, 1, 1]" = torch.ops.aten.bitwise_and.Tensor(gt_2, lt_9);  gt_2 = lt_9 = None
        mul_463: "f32[2, 672, 1, 1]" = torch.ops.aten.mul.Tensor(sum_49, 0.16666666666666666);  sum_49 = None
        where_16: "f32[2, 672, 1, 1]" = torch.ops.aten.where.self(bitwise_and_2, mul_463, full_default);  bitwise_and_2 = mul_463 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:79 in channel_sum, code: return y[:,:,None,None]
        squeeze_150: "f32[2, 672, 1]" = torch.ops.aten.squeeze.dim(where_16, 3);  where_16 = None
        squeeze_151: "f32[2, 672]" = torch.ops.aten.squeeze.dim(squeeze_150, 2);  squeeze_150 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:78 in channel_sum, code: if self.bias is not None:y=y+self.bias
        sum_50: "f32[1, 672]" = torch.ops.aten.sum.dim_IntList(squeeze_151, [0], True)
        view_52: "f32[672]" = torch.ops.aten.reshape.default(sum_50, [672]);  sum_50 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:77 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_332: "f32[2, 672, 1]" = torch.ops.aten.unsqueeze.default(squeeze_151, -1);  squeeze_151 = None
        expand_7: "f32[2, 672, 168]" = torch.ops.aten.expand.default(unsqueeze_332, [2, 672, 168]);  unsqueeze_332 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:76 in channel_sum, code: v=x.flatten(1)
        view_22: "f32[2, 168]" = torch.ops.aten.reshape.default(relu_16, [2, 168])

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:77 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_185: "f32[2, 1, 168]" = torch.ops.aten.unsqueeze.default(view_22, 1);  view_22 = None
        mul_464: "f32[2, 672, 168]" = torch.ops.aten.mul.Tensor(expand_7, unsqueeze_185);  unsqueeze_185 = None
        view_23: "f32[672, 168]" = torch.ops.aten.reshape.default(primals_252, [672, 168]);  primals_252 = None
        mul_465: "f32[2, 672, 168]" = torch.ops.aten.mul.Tensor(expand_7, view_23);  expand_7 = view_23 = None
        sum_51: "f32[2, 1, 168]" = torch.ops.aten.sum.dim_IntList(mul_465, [1], True);  mul_465 = None
        sum_52: "f32[1, 672, 168]" = torch.ops.aten.sum.dim_IntList(mul_464, [0], True);  mul_464 = None
        view_53: "f32[672, 168]" = torch.ops.aten.reshape.default(sum_52, [672, 168]);  sum_52 = None
        view_54: "f32[672, 168, 1, 1]" = torch.ops.aten.reshape.default(view_53, [672, 168, 1, 1]);  view_53 = None
        squeeze_152: "f32[2, 168]" = torch.ops.aten.squeeze.dim(sum_51, 1);  sum_51 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:76 in channel_sum, code: v=x.flatten(1)
        view_55: "f32[2, 168, 1, 1]" = torch.ops.aten.reshape.default(squeeze_152, [2, 168, 1, 1]);  squeeze_152 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        le_8: "b8[2, 168, 1, 1]" = torch.ops.aten.le.Scalar(relu_16, 0);  relu_16 = None
        where_17: "f32[2, 168, 1, 1]" = torch.ops.aten.where.self(le_8, full_default, view_55);  le_8 = view_55 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:79 in channel_sum, code: return y[:,:,None,None]
        squeeze_153: "f32[2, 168, 1]" = torch.ops.aten.squeeze.dim(where_17, 3);  where_17 = None
        squeeze_154: "f32[2, 168]" = torch.ops.aten.squeeze.dim(squeeze_153, 2);  squeeze_153 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:78 in channel_sum, code: if self.bias is not None:y=y+self.bias
        sum_53: "f32[1, 168]" = torch.ops.aten.sum.dim_IntList(squeeze_154, [0], True)
        view_56: "f32[168]" = torch.ops.aten.reshape.default(sum_53, [168]);  sum_53 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:77 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_333: "f32[2, 168, 1]" = torch.ops.aten.unsqueeze.default(squeeze_154, -1);  squeeze_154 = None
        expand_8: "f32[2, 168, 672]" = torch.ops.aten.expand.default(unsqueeze_333, [2, 168, 672]);  unsqueeze_333 = None
        mul_466: "f32[2, 168, 672]" = torch.ops.aten.mul.Tensor(expand_8, unsqueeze_182);  unsqueeze_182 = None
        view_21: "f32[168, 672]" = torch.ops.aten.reshape.default(primals_250, [168, 672]);  primals_250 = None
        mul_467: "f32[2, 168, 672]" = torch.ops.aten.mul.Tensor(expand_8, view_21);  expand_8 = view_21 = None
        sum_54: "f32[2, 1, 672]" = torch.ops.aten.sum.dim_IntList(mul_467, [1], True);  mul_467 = None
        sum_55: "f32[1, 168, 672]" = torch.ops.aten.sum.dim_IntList(mul_466, [0], True);  mul_466 = None
        view_57: "f32[168, 672]" = torch.ops.aten.reshape.default(sum_55, [168, 672]);  sum_55 = None
        view_58: "f32[168, 672, 1, 1]" = torch.ops.aten.reshape.default(view_57, [168, 672, 1, 1]);  view_57 = None
        squeeze_155: "f32[2, 672]" = torch.ops.aten.squeeze.dim(sum_54, 1);  sum_54 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:76 in channel_sum, code: v=x.flatten(1)
        view_59: "f32[2, 672, 1, 1]" = torch.ops.aten.reshape.default(squeeze_155, [2, 672, 1, 1]);  squeeze_155 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        expand_9: "f32[2, 672, 7, 7]" = torch.ops.aten.expand.default(view_59, [2, 672, 7, 7]);  view_59 = None
        div_39: "f32[2, 672, 7, 7]" = torch.ops.aten.div.Scalar(expand_9, 49);  expand_9 = None
        add_295: "f32[2, 672, 7, 7]" = torch.ops.aten.add.Tensor(mul_461, div_39);  mul_461 = div_39 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        le_9: "b8[2, 672, 7, 7]" = torch.ops.aten.le.Scalar(add_226, -3)
        lt_10: "b8[2, 672, 7, 7]" = torch.ops.aten.lt.Scalar(add_226, 3)
        div_40: "f32[2, 672, 7, 7]" = torch.ops.aten.div.Tensor(add_226, 3);  add_226 = None
        add_296: "f32[2, 672, 7, 7]" = torch.ops.aten.add.Tensor(div_40, 0.5);  div_40 = None
        mul_468: "f32[2, 672, 7, 7]" = torch.ops.aten.mul.Tensor(add_295, add_296);  add_296 = None
        where_18: "f32[2, 672, 7, 7]" = torch.ops.aten.where.self(lt_10, mul_468, add_295);  lt_10 = mul_468 = add_295 = None
        where_19: "f32[2, 672, 7, 7]" = torch.ops.aten.where.self(le_9, full_default, where_18);  le_9 = where_18 = None
        squeeze_111: "f32[672]" = torch.ops.aten.squeeze.dims(getitem_75, [0, 2, 3]);  getitem_75 = None
        unsqueeze_334: "f32[1, 672]" = torch.ops.aten.unsqueeze.default(squeeze_111, 0);  squeeze_111 = None
        unsqueeze_335: "f32[1, 672, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_334, 2);  unsqueeze_334 = None
        unsqueeze_336: "f32[1, 672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_335, 3);  unsqueeze_335 = None
        sum_56: "f32[672]" = torch.ops.aten.sum.dim_IntList(where_19, [0, 2, 3])
        sub_78: "f32[2, 672, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_37, unsqueeze_336);  convolution_37 = unsqueeze_336 = None
        mul_469: "f32[2, 672, 7, 7]" = torch.ops.aten.mul.Tensor(where_19, sub_78)
        sum_57: "f32[672]" = torch.ops.aten.sum.dim_IntList(mul_469, [0, 2, 3]);  mul_469 = None
        mul_470: "f32[672]" = torch.ops.aten.mul.Tensor(sum_56, 0.01020408163265306)
        unsqueeze_337: "f32[1, 672]" = torch.ops.aten.unsqueeze.default(mul_470, 0);  mul_470 = None
        unsqueeze_338: "f32[1, 672, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_337, 2);  unsqueeze_337 = None
        unsqueeze_339: "f32[1, 672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_338, 3);  unsqueeze_338 = None
        mul_471: "f32[672]" = torch.ops.aten.mul.Tensor(sum_57, 0.01020408163265306)
        squeeze_112: "f32[672]" = torch.ops.aten.squeeze.dims(rsqrt_37, [0, 2, 3]);  rsqrt_37 = None
        mul_472: "f32[672]" = torch.ops.aten.mul.Tensor(squeeze_112, squeeze_112)
        mul_473: "f32[672]" = torch.ops.aten.mul.Tensor(mul_471, mul_472);  mul_471 = mul_472 = None
        unsqueeze_340: "f32[1, 672]" = torch.ops.aten.unsqueeze.default(mul_473, 0);  mul_473 = None
        unsqueeze_341: "f32[1, 672, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_340, 2);  unsqueeze_340 = None
        unsqueeze_342: "f32[1, 672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_341, 3);  unsqueeze_341 = None
        mul_474: "f32[672]" = torch.ops.aten.mul.Tensor(squeeze_112, primals_248);  primals_248 = None
        unsqueeze_343: "f32[1, 672]" = torch.ops.aten.unsqueeze.default(mul_474, 0);  mul_474 = None
        unsqueeze_344: "f32[1, 672, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_343, 2);  unsqueeze_343 = None
        unsqueeze_345: "f32[1, 672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_344, 3);  unsqueeze_344 = None
        mul_475: "f32[2, 672, 7, 7]" = torch.ops.aten.mul.Tensor(sub_78, unsqueeze_342);  sub_78 = unsqueeze_342 = None
        sub_80: "f32[2, 672, 7, 7]" = torch.ops.aten.sub.Tensor(where_19, mul_475);  where_19 = mul_475 = None
        sub_81: "f32[2, 672, 7, 7]" = torch.ops.aten.sub.Tensor(sub_80, unsqueeze_339);  sub_80 = unsqueeze_339 = None
        mul_476: "f32[2, 672, 7, 7]" = torch.ops.aten.mul.Tensor(sub_81, unsqueeze_345);  sub_81 = unsqueeze_345 = None
        mul_477: "f32[672]" = torch.ops.aten.mul.Tensor(sum_57, squeeze_112);  sum_57 = squeeze_112 = None
        convolution_backward_8 = torch.ops.aten.convolution_backward.default(mul_476, div_18, primals_244, [0], [2, 2], [2, 2], [1, 1], False, [0, 0], 672, [True, True, False]);  mul_476 = div_18 = primals_244 = None
        getitem_116: "f32[2, 672, 14, 14]" = convolution_backward_8[0]
        getitem_117: "f32[672, 1, 5, 5]" = convolution_backward_8[1];  convolution_backward_8 = None
        sub_36: "f32[2, 672, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_36, getitem_73)
        mul_280: "f32[2, 672, 14, 14]" = torch.ops.aten.mul.Tensor(sub_36, rsqrt_36);  sub_36 = None
        unsqueeze_174: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(primals_242, -1)
        unsqueeze_175: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_174, -1);  unsqueeze_174 = None
        mul_286: "f32[2, 672, 14, 14]" = torch.ops.aten.mul.Tensor(mul_280, unsqueeze_175);  mul_280 = unsqueeze_175 = None
        unsqueeze_176: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(primals_243, -1);  primals_243 = None
        unsqueeze_177: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_176, -1);  unsqueeze_176 = None
        add_220: "f32[2, 672, 14, 14]" = torch.ops.aten.add.Tensor(mul_286, unsqueeze_177);  mul_286 = unsqueeze_177 = None
        le_10: "b8[2, 672, 14, 14]" = torch.ops.aten.le.Scalar(add_220, -3)
        lt_11: "b8[2, 672, 14, 14]" = torch.ops.aten.lt.Scalar(add_220, 3)
        div_41: "f32[2, 672, 14, 14]" = torch.ops.aten.div.Tensor(add_220, 3);  add_220 = None
        add_297: "f32[2, 672, 14, 14]" = torch.ops.aten.add.Tensor(div_41, 0.5);  div_41 = None
        mul_478: "f32[2, 672, 14, 14]" = torch.ops.aten.mul.Tensor(getitem_116, add_297);  add_297 = None
        where_20: "f32[2, 672, 14, 14]" = torch.ops.aten.where.self(lt_11, mul_478, getitem_116);  lt_11 = mul_478 = getitem_116 = None
        where_21: "f32[2, 672, 14, 14]" = torch.ops.aten.where.self(le_10, full_default, where_20);  le_10 = where_20 = None
        squeeze_108: "f32[672]" = torch.ops.aten.squeeze.dims(getitem_73, [0, 2, 3]);  getitem_73 = None
        unsqueeze_346: "f32[1, 672]" = torch.ops.aten.unsqueeze.default(squeeze_108, 0);  squeeze_108 = None
        unsqueeze_347: "f32[1, 672, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_346, 2);  unsqueeze_346 = None
        unsqueeze_348: "f32[1, 672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_347, 3);  unsqueeze_347 = None
        sum_58: "f32[672]" = torch.ops.aten.sum.dim_IntList(where_21, [0, 2, 3])
        sub_82: "f32[2, 672, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_36, unsqueeze_348);  convolution_36 = unsqueeze_348 = None
        mul_479: "f32[2, 672, 14, 14]" = torch.ops.aten.mul.Tensor(where_21, sub_82)
        sum_59: "f32[672]" = torch.ops.aten.sum.dim_IntList(mul_479, [0, 2, 3]);  mul_479 = None
        mul_480: "f32[672]" = torch.ops.aten.mul.Tensor(sum_58, 0.002551020408163265)
        unsqueeze_349: "f32[1, 672]" = torch.ops.aten.unsqueeze.default(mul_480, 0);  mul_480 = None
        unsqueeze_350: "f32[1, 672, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_349, 2);  unsqueeze_349 = None
        unsqueeze_351: "f32[1, 672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_350, 3);  unsqueeze_350 = None
        mul_481: "f32[672]" = torch.ops.aten.mul.Tensor(sum_59, 0.002551020408163265)
        squeeze_109: "f32[672]" = torch.ops.aten.squeeze.dims(rsqrt_36, [0, 2, 3]);  rsqrt_36 = None
        mul_482: "f32[672]" = torch.ops.aten.mul.Tensor(squeeze_109, squeeze_109)
        mul_483: "f32[672]" = torch.ops.aten.mul.Tensor(mul_481, mul_482);  mul_481 = mul_482 = None
        unsqueeze_352: "f32[1, 672]" = torch.ops.aten.unsqueeze.default(mul_483, 0);  mul_483 = None
        unsqueeze_353: "f32[1, 672, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_352, 2);  unsqueeze_352 = None
        unsqueeze_354: "f32[1, 672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_353, 3);  unsqueeze_353 = None
        mul_484: "f32[672]" = torch.ops.aten.mul.Tensor(squeeze_109, primals_242);  primals_242 = None
        unsqueeze_355: "f32[1, 672]" = torch.ops.aten.unsqueeze.default(mul_484, 0);  mul_484 = None
        unsqueeze_356: "f32[1, 672, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_355, 2);  unsqueeze_355 = None
        unsqueeze_357: "f32[1, 672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_356, 3);  unsqueeze_356 = None
        mul_485: "f32[2, 672, 14, 14]" = torch.ops.aten.mul.Tensor(sub_82, unsqueeze_354);  sub_82 = unsqueeze_354 = None
        sub_84: "f32[2, 672, 14, 14]" = torch.ops.aten.sub.Tensor(where_21, mul_485);  where_21 = mul_485 = None
        sub_85: "f32[2, 672, 14, 14]" = torch.ops.aten.sub.Tensor(sub_84, unsqueeze_351);  sub_84 = unsqueeze_351 = None
        mul_486: "f32[2, 672, 14, 14]" = torch.ops.aten.mul.Tensor(sub_85, unsqueeze_357);  sub_85 = unsqueeze_357 = None
        mul_487: "f32[672]" = torch.ops.aten.mul.Tensor(sum_59, squeeze_109);  sum_59 = squeeze_109 = None
        convolution_backward_9 = torch.ops.aten.convolution_backward.default(mul_486, add_215, primals_238, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_486 = add_215 = primals_238 = None
        getitem_119: "f32[2, 112, 14, 14]" = convolution_backward_9[0]
        getitem_120: "f32[672, 112, 1, 1]" = convolution_backward_9[1];  convolution_backward_9 = None
        sum_60: "f32[112]" = torch.ops.aten.sum.dim_IntList(getitem_119, [0, 2, 3])
        sub_86: "f32[2, 112, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_35, unsqueeze_360);  convolution_35 = unsqueeze_360 = None
        mul_488: "f32[2, 112, 14, 14]" = torch.ops.aten.mul.Tensor(getitem_119, sub_86)
        sum_61: "f32[112]" = torch.ops.aten.sum.dim_IntList(mul_488, [0, 2, 3]);  mul_488 = None
        mul_489: "f32[112]" = torch.ops.aten.mul.Tensor(sum_60, 0.002551020408163265)
        unsqueeze_361: "f32[1, 112]" = torch.ops.aten.unsqueeze.default(mul_489, 0);  mul_489 = None
        unsqueeze_362: "f32[1, 112, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_361, 2);  unsqueeze_361 = None
        unsqueeze_363: "f32[1, 112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_362, 3);  unsqueeze_362 = None
        mul_490: "f32[112]" = torch.ops.aten.mul.Tensor(sum_61, 0.002551020408163265)
        mul_491: "f32[112]" = torch.ops.aten.mul.Tensor(squeeze_106, squeeze_106)
        mul_492: "f32[112]" = torch.ops.aten.mul.Tensor(mul_490, mul_491);  mul_490 = mul_491 = None
        unsqueeze_364: "f32[1, 112]" = torch.ops.aten.unsqueeze.default(mul_492, 0);  mul_492 = None
        unsqueeze_365: "f32[1, 112, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_364, 2);  unsqueeze_364 = None
        unsqueeze_366: "f32[1, 112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_365, 3);  unsqueeze_365 = None
        mul_493: "f32[112]" = torch.ops.aten.mul.Tensor(squeeze_106, primals_236);  primals_236 = None
        unsqueeze_367: "f32[1, 112]" = torch.ops.aten.unsqueeze.default(mul_493, 0);  mul_493 = None
        unsqueeze_368: "f32[1, 112, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_367, 2);  unsqueeze_367 = None
        unsqueeze_369: "f32[1, 112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_368, 3);  unsqueeze_368 = None
        mul_494: "f32[2, 112, 14, 14]" = torch.ops.aten.mul.Tensor(sub_86, unsqueeze_366);  sub_86 = unsqueeze_366 = None
        sub_88: "f32[2, 112, 14, 14]" = torch.ops.aten.sub.Tensor(getitem_119, mul_494);  mul_494 = None
        sub_89: "f32[2, 112, 14, 14]" = torch.ops.aten.sub.Tensor(sub_88, unsqueeze_363);  sub_88 = unsqueeze_363 = None
        mul_495: "f32[2, 112, 14, 14]" = torch.ops.aten.mul.Tensor(sub_89, unsqueeze_369);  sub_89 = unsqueeze_369 = None
        mul_496: "f32[112]" = torch.ops.aten.mul.Tensor(sum_61, squeeze_106);  sum_61 = squeeze_106 = None
        convolution_backward_10 = torch.ops.aten.convolution_backward.default(mul_495, mul_272, primals_232, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_495 = mul_272 = primals_232 = None
        getitem_122: "f32[2, 672, 14, 14]" = convolution_backward_10[0]
        getitem_123: "f32[112, 672, 1, 1]" = convolution_backward_10[1];  convolution_backward_10 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        add_209: "f32[2, 672, 1, 1]" = torch.ops.aten.add.Tensor(unsqueeze_169, 3)
        clamp_min_17: "f32[2, 672, 1, 1]" = torch.ops.aten.clamp_min.default(add_209, 0);  add_209 = None
        clamp_max_17: "f32[2, 672, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_17, 6);  clamp_min_17 = None
        div_17: "f32[2, 672, 1, 1]" = torch.ops.aten.div.Tensor(clamp_max_17, 6);  clamp_max_17 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_497: "f32[2, 672, 14, 14]" = torch.ops.aten.mul.Tensor(getitem_122, div_17);  div_17 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        sub_34: "f32[2, 672, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_34, getitem_69)
        mul_262: "f32[2, 672, 14, 14]" = torch.ops.aten.mul.Tensor(sub_34, rsqrt_34);  sub_34 = None
        unsqueeze_160: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(primals_226, -1)
        unsqueeze_161: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_160, -1);  unsqueeze_160 = None
        mul_268: "f32[2, 672, 14, 14]" = torch.ops.aten.mul.Tensor(mul_262, unsqueeze_161);  mul_262 = unsqueeze_161 = None
        unsqueeze_162: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(primals_227, -1);  primals_227 = None
        unsqueeze_163: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_162, -1);  unsqueeze_162 = None
        add_205: "f32[2, 672, 14, 14]" = torch.ops.aten.add.Tensor(mul_268, unsqueeze_163);  mul_268 = unsqueeze_163 = None
        add_206: "f32[2, 672, 14, 14]" = torch.ops.aten.add.Tensor(add_205, 3)
        clamp_min_16: "f32[2, 672, 14, 14]" = torch.ops.aten.clamp_min.default(add_206, 0);  add_206 = None
        clamp_max_16: "f32[2, 672, 14, 14]" = torch.ops.aten.clamp_max.default(clamp_min_16, 6);  clamp_min_16 = None
        mul_269: "f32[2, 672, 14, 14]" = torch.ops.aten.mul.Tensor(add_205, clamp_max_16);  clamp_max_16 = None
        div_16: "f32[2, 672, 14, 14]" = torch.ops.aten.div.Tensor(mul_269, 6);  mul_269 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_498: "f32[2, 672, 14, 14]" = torch.ops.aten.mul.Tensor(getitem_122, div_16);  getitem_122 = div_16 = None
        sum_62: "f32[2, 672, 1, 1]" = torch.ops.aten.sum.dim_IntList(mul_498, [2, 3], True);  mul_498 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        gt_3: "b8[2, 672, 1, 1]" = torch.ops.aten.gt.Scalar(unsqueeze_169, -3.0)
        lt_12: "b8[2, 672, 1, 1]" = torch.ops.aten.lt.Scalar(unsqueeze_169, 3.0);  unsqueeze_169 = None
        bitwise_and_3: "b8[2, 672, 1, 1]" = torch.ops.aten.bitwise_and.Tensor(gt_3, lt_12);  gt_3 = lt_12 = None
        mul_499: "f32[2, 672, 1, 1]" = torch.ops.aten.mul.Tensor(sum_62, 0.16666666666666666);  sum_62 = None
        where_22: "f32[2, 672, 1, 1]" = torch.ops.aten.where.self(bitwise_and_3, mul_499, full_default);  bitwise_and_3 = mul_499 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:79 in channel_sum, code: return y[:,:,None,None]
        squeeze_156: "f32[2, 672, 1]" = torch.ops.aten.squeeze.dim(where_22, 3);  where_22 = None
        squeeze_157: "f32[2, 672]" = torch.ops.aten.squeeze.dim(squeeze_156, 2);  squeeze_156 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:78 in channel_sum, code: if self.bias is not None:y=y+self.bias
        sum_63: "f32[1, 672]" = torch.ops.aten.sum.dim_IntList(squeeze_157, [0], True)
        view_60: "f32[672]" = torch.ops.aten.reshape.default(sum_63, [672]);  sum_63 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:77 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_370: "f32[2, 672, 1]" = torch.ops.aten.unsqueeze.default(squeeze_157, -1);  squeeze_157 = None
        expand_10: "f32[2, 672, 168]" = torch.ops.aten.expand.default(unsqueeze_370, [2, 672, 168]);  unsqueeze_370 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:76 in channel_sum, code: v=x.flatten(1)
        view_18: "f32[2, 168]" = torch.ops.aten.reshape.default(relu_15, [2, 168])

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:77 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_167: "f32[2, 1, 168]" = torch.ops.aten.unsqueeze.default(view_18, 1);  view_18 = None
        mul_500: "f32[2, 672, 168]" = torch.ops.aten.mul.Tensor(expand_10, unsqueeze_167);  unsqueeze_167 = None
        view_19: "f32[672, 168]" = torch.ops.aten.reshape.default(primals_230, [672, 168]);  primals_230 = None
        mul_501: "f32[2, 672, 168]" = torch.ops.aten.mul.Tensor(expand_10, view_19);  expand_10 = view_19 = None
        sum_64: "f32[2, 1, 168]" = torch.ops.aten.sum.dim_IntList(mul_501, [1], True);  mul_501 = None
        sum_65: "f32[1, 672, 168]" = torch.ops.aten.sum.dim_IntList(mul_500, [0], True);  mul_500 = None
        view_61: "f32[672, 168]" = torch.ops.aten.reshape.default(sum_65, [672, 168]);  sum_65 = None
        view_62: "f32[672, 168, 1, 1]" = torch.ops.aten.reshape.default(view_61, [672, 168, 1, 1]);  view_61 = None
        squeeze_158: "f32[2, 168]" = torch.ops.aten.squeeze.dim(sum_64, 1);  sum_64 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:76 in channel_sum, code: v=x.flatten(1)
        view_63: "f32[2, 168, 1, 1]" = torch.ops.aten.reshape.default(squeeze_158, [2, 168, 1, 1]);  squeeze_158 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        le_11: "b8[2, 168, 1, 1]" = torch.ops.aten.le.Scalar(relu_15, 0);  relu_15 = None
        where_23: "f32[2, 168, 1, 1]" = torch.ops.aten.where.self(le_11, full_default, view_63);  le_11 = view_63 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:79 in channel_sum, code: return y[:,:,None,None]
        squeeze_159: "f32[2, 168, 1]" = torch.ops.aten.squeeze.dim(where_23, 3);  where_23 = None
        squeeze_160: "f32[2, 168]" = torch.ops.aten.squeeze.dim(squeeze_159, 2);  squeeze_159 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:78 in channel_sum, code: if self.bias is not None:y=y+self.bias
        sum_66: "f32[1, 168]" = torch.ops.aten.sum.dim_IntList(squeeze_160, [0], True)
        view_64: "f32[168]" = torch.ops.aten.reshape.default(sum_66, [168]);  sum_66 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:77 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_371: "f32[2, 168, 1]" = torch.ops.aten.unsqueeze.default(squeeze_160, -1);  squeeze_160 = None
        expand_11: "f32[2, 168, 672]" = torch.ops.aten.expand.default(unsqueeze_371, [2, 168, 672]);  unsqueeze_371 = None
        mul_502: "f32[2, 168, 672]" = torch.ops.aten.mul.Tensor(expand_11, unsqueeze_164);  unsqueeze_164 = None
        view_17: "f32[168, 672]" = torch.ops.aten.reshape.default(primals_228, [168, 672]);  primals_228 = None
        mul_503: "f32[2, 168, 672]" = torch.ops.aten.mul.Tensor(expand_11, view_17);  expand_11 = view_17 = None
        sum_67: "f32[2, 1, 672]" = torch.ops.aten.sum.dim_IntList(mul_503, [1], True);  mul_503 = None
        sum_68: "f32[1, 168, 672]" = torch.ops.aten.sum.dim_IntList(mul_502, [0], True);  mul_502 = None
        view_65: "f32[168, 672]" = torch.ops.aten.reshape.default(sum_68, [168, 672]);  sum_68 = None
        view_66: "f32[168, 672, 1, 1]" = torch.ops.aten.reshape.default(view_65, [168, 672, 1, 1]);  view_65 = None
        squeeze_161: "f32[2, 672]" = torch.ops.aten.squeeze.dim(sum_67, 1);  sum_67 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:76 in channel_sum, code: v=x.flatten(1)
        view_67: "f32[2, 672, 1, 1]" = torch.ops.aten.reshape.default(squeeze_161, [2, 672, 1, 1]);  squeeze_161 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        expand_12: "f32[2, 672, 14, 14]" = torch.ops.aten.expand.default(view_67, [2, 672, 14, 14]);  view_67 = None
        div_42: "f32[2, 672, 14, 14]" = torch.ops.aten.div.Scalar(expand_12, 196);  expand_12 = None
        add_298: "f32[2, 672, 14, 14]" = torch.ops.aten.add.Tensor(mul_497, div_42);  mul_497 = div_42 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        le_12: "b8[2, 672, 14, 14]" = torch.ops.aten.le.Scalar(add_205, -3)
        lt_13: "b8[2, 672, 14, 14]" = torch.ops.aten.lt.Scalar(add_205, 3)
        div_43: "f32[2, 672, 14, 14]" = torch.ops.aten.div.Tensor(add_205, 3);  add_205 = None
        add_299: "f32[2, 672, 14, 14]" = torch.ops.aten.add.Tensor(div_43, 0.5);  div_43 = None
        mul_504: "f32[2, 672, 14, 14]" = torch.ops.aten.mul.Tensor(add_298, add_299);  add_299 = None
        where_24: "f32[2, 672, 14, 14]" = torch.ops.aten.where.self(lt_13, mul_504, add_298);  lt_13 = mul_504 = add_298 = None
        where_25: "f32[2, 672, 14, 14]" = torch.ops.aten.where.self(le_12, full_default, where_24);  le_12 = where_24 = None
        squeeze_102: "f32[672]" = torch.ops.aten.squeeze.dims(getitem_69, [0, 2, 3]);  getitem_69 = None
        unsqueeze_372: "f32[1, 672]" = torch.ops.aten.unsqueeze.default(squeeze_102, 0);  squeeze_102 = None
        unsqueeze_373: "f32[1, 672, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_372, 2);  unsqueeze_372 = None
        unsqueeze_374: "f32[1, 672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_373, 3);  unsqueeze_373 = None
        sum_69: "f32[672]" = torch.ops.aten.sum.dim_IntList(where_25, [0, 2, 3])
        sub_90: "f32[2, 672, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_34, unsqueeze_374);  convolution_34 = unsqueeze_374 = None
        mul_505: "f32[2, 672, 14, 14]" = torch.ops.aten.mul.Tensor(where_25, sub_90)
        sum_70: "f32[672]" = torch.ops.aten.sum.dim_IntList(mul_505, [0, 2, 3]);  mul_505 = None
        mul_506: "f32[672]" = torch.ops.aten.mul.Tensor(sum_69, 0.002551020408163265)
        unsqueeze_375: "f32[1, 672]" = torch.ops.aten.unsqueeze.default(mul_506, 0);  mul_506 = None
        unsqueeze_376: "f32[1, 672, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_375, 2);  unsqueeze_375 = None
        unsqueeze_377: "f32[1, 672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_376, 3);  unsqueeze_376 = None
        mul_507: "f32[672]" = torch.ops.aten.mul.Tensor(sum_70, 0.002551020408163265)
        squeeze_103: "f32[672]" = torch.ops.aten.squeeze.dims(rsqrt_34, [0, 2, 3]);  rsqrt_34 = None
        mul_508: "f32[672]" = torch.ops.aten.mul.Tensor(squeeze_103, squeeze_103)
        mul_509: "f32[672]" = torch.ops.aten.mul.Tensor(mul_507, mul_508);  mul_507 = mul_508 = None
        unsqueeze_378: "f32[1, 672]" = torch.ops.aten.unsqueeze.default(mul_509, 0);  mul_509 = None
        unsqueeze_379: "f32[1, 672, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_378, 2);  unsqueeze_378 = None
        unsqueeze_380: "f32[1, 672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_379, 3);  unsqueeze_379 = None
        mul_510: "f32[672]" = torch.ops.aten.mul.Tensor(squeeze_103, primals_226);  primals_226 = None
        unsqueeze_381: "f32[1, 672]" = torch.ops.aten.unsqueeze.default(mul_510, 0);  mul_510 = None
        unsqueeze_382: "f32[1, 672, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_381, 2);  unsqueeze_381 = None
        unsqueeze_383: "f32[1, 672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_382, 3);  unsqueeze_382 = None
        mul_511: "f32[2, 672, 14, 14]" = torch.ops.aten.mul.Tensor(sub_90, unsqueeze_380);  sub_90 = unsqueeze_380 = None
        sub_92: "f32[2, 672, 14, 14]" = torch.ops.aten.sub.Tensor(where_25, mul_511);  where_25 = mul_511 = None
        sub_93: "f32[2, 672, 14, 14]" = torch.ops.aten.sub.Tensor(sub_92, unsqueeze_377);  sub_92 = unsqueeze_377 = None
        mul_512: "f32[2, 672, 14, 14]" = torch.ops.aten.mul.Tensor(sub_93, unsqueeze_383);  sub_93 = unsqueeze_383 = None
        mul_513: "f32[672]" = torch.ops.aten.mul.Tensor(sum_70, squeeze_103);  sum_70 = squeeze_103 = None
        convolution_backward_11 = torch.ops.aten.convolution_backward.default(mul_512, div_15, primals_222, [0], [1, 1], [1, 1], [1, 1], False, [0, 0], 672, [True, True, False]);  mul_512 = div_15 = primals_222 = None
        getitem_125: "f32[2, 672, 14, 14]" = convolution_backward_11[0]
        getitem_126: "f32[672, 1, 3, 3]" = convolution_backward_11[1];  convolution_backward_11 = None
        sub_33: "f32[2, 672, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_33, getitem_67)
        mul_254: "f32[2, 672, 14, 14]" = torch.ops.aten.mul.Tensor(sub_33, rsqrt_33);  sub_33 = None
        unsqueeze_156: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(primals_220, -1)
        unsqueeze_157: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_156, -1);  unsqueeze_156 = None
        mul_260: "f32[2, 672, 14, 14]" = torch.ops.aten.mul.Tensor(mul_254, unsqueeze_157);  mul_254 = unsqueeze_157 = None
        unsqueeze_158: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(primals_221, -1);  primals_221 = None
        unsqueeze_159: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_158, -1);  unsqueeze_158 = None
        add_199: "f32[2, 672, 14, 14]" = torch.ops.aten.add.Tensor(mul_260, unsqueeze_159);  mul_260 = unsqueeze_159 = None
        le_13: "b8[2, 672, 14, 14]" = torch.ops.aten.le.Scalar(add_199, -3)
        lt_14: "b8[2, 672, 14, 14]" = torch.ops.aten.lt.Scalar(add_199, 3)
        div_44: "f32[2, 672, 14, 14]" = torch.ops.aten.div.Tensor(add_199, 3);  add_199 = None
        add_300: "f32[2, 672, 14, 14]" = torch.ops.aten.add.Tensor(div_44, 0.5);  div_44 = None
        mul_514: "f32[2, 672, 14, 14]" = torch.ops.aten.mul.Tensor(getitem_125, add_300);  add_300 = None
        where_26: "f32[2, 672, 14, 14]" = torch.ops.aten.where.self(lt_14, mul_514, getitem_125);  lt_14 = mul_514 = getitem_125 = None
        where_27: "f32[2, 672, 14, 14]" = torch.ops.aten.where.self(le_13, full_default, where_26);  le_13 = where_26 = None
        squeeze_99: "f32[672]" = torch.ops.aten.squeeze.dims(getitem_67, [0, 2, 3]);  getitem_67 = None
        unsqueeze_384: "f32[1, 672]" = torch.ops.aten.unsqueeze.default(squeeze_99, 0);  squeeze_99 = None
        unsqueeze_385: "f32[1, 672, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_384, 2);  unsqueeze_384 = None
        unsqueeze_386: "f32[1, 672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_385, 3);  unsqueeze_385 = None
        sum_71: "f32[672]" = torch.ops.aten.sum.dim_IntList(where_27, [0, 2, 3])
        sub_94: "f32[2, 672, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_33, unsqueeze_386);  convolution_33 = unsqueeze_386 = None
        mul_515: "f32[2, 672, 14, 14]" = torch.ops.aten.mul.Tensor(where_27, sub_94)
        sum_72: "f32[672]" = torch.ops.aten.sum.dim_IntList(mul_515, [0, 2, 3]);  mul_515 = None
        mul_516: "f32[672]" = torch.ops.aten.mul.Tensor(sum_71, 0.002551020408163265)
        unsqueeze_387: "f32[1, 672]" = torch.ops.aten.unsqueeze.default(mul_516, 0);  mul_516 = None
        unsqueeze_388: "f32[1, 672, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_387, 2);  unsqueeze_387 = None
        unsqueeze_389: "f32[1, 672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_388, 3);  unsqueeze_388 = None
        mul_517: "f32[672]" = torch.ops.aten.mul.Tensor(sum_72, 0.002551020408163265)
        squeeze_100: "f32[672]" = torch.ops.aten.squeeze.dims(rsqrt_33, [0, 2, 3]);  rsqrt_33 = None
        mul_518: "f32[672]" = torch.ops.aten.mul.Tensor(squeeze_100, squeeze_100)
        mul_519: "f32[672]" = torch.ops.aten.mul.Tensor(mul_517, mul_518);  mul_517 = mul_518 = None
        unsqueeze_390: "f32[1, 672]" = torch.ops.aten.unsqueeze.default(mul_519, 0);  mul_519 = None
        unsqueeze_391: "f32[1, 672, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_390, 2);  unsqueeze_390 = None
        unsqueeze_392: "f32[1, 672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_391, 3);  unsqueeze_391 = None
        mul_520: "f32[672]" = torch.ops.aten.mul.Tensor(squeeze_100, primals_220);  primals_220 = None
        unsqueeze_393: "f32[1, 672]" = torch.ops.aten.unsqueeze.default(mul_520, 0);  mul_520 = None
        unsqueeze_394: "f32[1, 672, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_393, 2);  unsqueeze_393 = None
        unsqueeze_395: "f32[1, 672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_394, 3);  unsqueeze_394 = None
        mul_521: "f32[2, 672, 14, 14]" = torch.ops.aten.mul.Tensor(sub_94, unsqueeze_392);  sub_94 = unsqueeze_392 = None
        sub_96: "f32[2, 672, 14, 14]" = torch.ops.aten.sub.Tensor(where_27, mul_521);  where_27 = mul_521 = None
        sub_97: "f32[2, 672, 14, 14]" = torch.ops.aten.sub.Tensor(sub_96, unsqueeze_389);  sub_96 = unsqueeze_389 = None
        mul_522: "f32[2, 672, 14, 14]" = torch.ops.aten.mul.Tensor(sub_97, unsqueeze_395);  sub_97 = unsqueeze_395 = None
        mul_523: "f32[672]" = torch.ops.aten.mul.Tensor(sum_72, squeeze_100);  sum_72 = squeeze_100 = None
        convolution_backward_12 = torch.ops.aten.convolution_backward.default(mul_522, add_194, primals_216, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_522 = add_194 = primals_216 = None
        getitem_128: "f32[2, 112, 14, 14]" = convolution_backward_12[0]
        getitem_129: "f32[672, 112, 1, 1]" = convolution_backward_12[1];  convolution_backward_12 = None
        add_301: "f32[2, 112, 14, 14]" = torch.ops.aten.add.Tensor(getitem_119, getitem_128);  getitem_119 = getitem_128 = None
        sum_73: "f32[112]" = torch.ops.aten.sum.dim_IntList(add_301, [0, 2, 3])
        sub_98: "f32[2, 112, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_32, unsqueeze_398);  convolution_32 = unsqueeze_398 = None
        mul_524: "f32[2, 112, 14, 14]" = torch.ops.aten.mul.Tensor(add_301, sub_98)
        sum_74: "f32[112]" = torch.ops.aten.sum.dim_IntList(mul_524, [0, 2, 3]);  mul_524 = None
        mul_525: "f32[112]" = torch.ops.aten.mul.Tensor(sum_73, 0.002551020408163265)
        unsqueeze_399: "f32[1, 112]" = torch.ops.aten.unsqueeze.default(mul_525, 0);  mul_525 = None
        unsqueeze_400: "f32[1, 112, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_399, 2);  unsqueeze_399 = None
        unsqueeze_401: "f32[1, 112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_400, 3);  unsqueeze_400 = None
        mul_526: "f32[112]" = torch.ops.aten.mul.Tensor(sum_74, 0.002551020408163265)
        mul_527: "f32[112]" = torch.ops.aten.mul.Tensor(squeeze_97, squeeze_97)
        mul_528: "f32[112]" = torch.ops.aten.mul.Tensor(mul_526, mul_527);  mul_526 = mul_527 = None
        unsqueeze_402: "f32[1, 112]" = torch.ops.aten.unsqueeze.default(mul_528, 0);  mul_528 = None
        unsqueeze_403: "f32[1, 112, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_402, 2);  unsqueeze_402 = None
        unsqueeze_404: "f32[1, 112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_403, 3);  unsqueeze_403 = None
        mul_529: "f32[112]" = torch.ops.aten.mul.Tensor(squeeze_97, primals_214);  primals_214 = None
        unsqueeze_405: "f32[1, 112]" = torch.ops.aten.unsqueeze.default(mul_529, 0);  mul_529 = None
        unsqueeze_406: "f32[1, 112, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_405, 2);  unsqueeze_405 = None
        unsqueeze_407: "f32[1, 112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_406, 3);  unsqueeze_406 = None
        mul_530: "f32[2, 112, 14, 14]" = torch.ops.aten.mul.Tensor(sub_98, unsqueeze_404);  sub_98 = unsqueeze_404 = None
        sub_100: "f32[2, 112, 14, 14]" = torch.ops.aten.sub.Tensor(add_301, mul_530);  add_301 = mul_530 = None
        sub_101: "f32[2, 112, 14, 14]" = torch.ops.aten.sub.Tensor(sub_100, unsqueeze_401);  sub_100 = unsqueeze_401 = None
        mul_531: "f32[2, 112, 14, 14]" = torch.ops.aten.mul.Tensor(sub_101, unsqueeze_407);  sub_101 = unsqueeze_407 = None
        mul_532: "f32[112]" = torch.ops.aten.mul.Tensor(sum_74, squeeze_97);  sum_74 = squeeze_97 = None
        convolution_backward_13 = torch.ops.aten.convolution_backward.default(mul_531, mul_246, primals_210, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_531 = mul_246 = primals_210 = None
        getitem_131: "f32[2, 480, 14, 14]" = convolution_backward_13[0]
        getitem_132: "f32[112, 480, 1, 1]" = convolution_backward_13[1];  convolution_backward_13 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        add_189: "f32[2, 480, 1, 1]" = torch.ops.aten.add.Tensor(unsqueeze_151, 3)
        clamp_min_14: "f32[2, 480, 1, 1]" = torch.ops.aten.clamp_min.default(add_189, 0);  add_189 = None
        clamp_max_14: "f32[2, 480, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_14, 6);  clamp_min_14 = None
        div_14: "f32[2, 480, 1, 1]" = torch.ops.aten.div.Tensor(clamp_max_14, 6);  clamp_max_14 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_533: "f32[2, 480, 14, 14]" = torch.ops.aten.mul.Tensor(getitem_131, div_14);  div_14 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        sub_31: "f32[2, 480, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_31, getitem_63)
        mul_236: "f32[2, 480, 14, 14]" = torch.ops.aten.mul.Tensor(sub_31, rsqrt_31);  sub_31 = None
        unsqueeze_142: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(primals_204, -1)
        unsqueeze_143: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_142, -1);  unsqueeze_142 = None
        mul_242: "f32[2, 480, 14, 14]" = torch.ops.aten.mul.Tensor(mul_236, unsqueeze_143);  mul_236 = unsqueeze_143 = None
        unsqueeze_144: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(primals_205, -1);  primals_205 = None
        unsqueeze_145: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_144, -1);  unsqueeze_144 = None
        add_185: "f32[2, 480, 14, 14]" = torch.ops.aten.add.Tensor(mul_242, unsqueeze_145);  mul_242 = unsqueeze_145 = None
        add_186: "f32[2, 480, 14, 14]" = torch.ops.aten.add.Tensor(add_185, 3)
        clamp_min_13: "f32[2, 480, 14, 14]" = torch.ops.aten.clamp_min.default(add_186, 0);  add_186 = None
        clamp_max_13: "f32[2, 480, 14, 14]" = torch.ops.aten.clamp_max.default(clamp_min_13, 6);  clamp_min_13 = None
        mul_243: "f32[2, 480, 14, 14]" = torch.ops.aten.mul.Tensor(add_185, clamp_max_13);  clamp_max_13 = None
        div_13: "f32[2, 480, 14, 14]" = torch.ops.aten.div.Tensor(mul_243, 6);  mul_243 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_534: "f32[2, 480, 14, 14]" = torch.ops.aten.mul.Tensor(getitem_131, div_13);  getitem_131 = div_13 = None
        sum_75: "f32[2, 480, 1, 1]" = torch.ops.aten.sum.dim_IntList(mul_534, [2, 3], True);  mul_534 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        gt_4: "b8[2, 480, 1, 1]" = torch.ops.aten.gt.Scalar(unsqueeze_151, -3.0)
        lt_15: "b8[2, 480, 1, 1]" = torch.ops.aten.lt.Scalar(unsqueeze_151, 3.0);  unsqueeze_151 = None
        bitwise_and_4: "b8[2, 480, 1, 1]" = torch.ops.aten.bitwise_and.Tensor(gt_4, lt_15);  gt_4 = lt_15 = None
        mul_535: "f32[2, 480, 1, 1]" = torch.ops.aten.mul.Tensor(sum_75, 0.16666666666666666);  sum_75 = None
        where_28: "f32[2, 480, 1, 1]" = torch.ops.aten.where.self(bitwise_and_4, mul_535, full_default);  bitwise_and_4 = mul_535 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:79 in channel_sum, code: return y[:,:,None,None]
        squeeze_162: "f32[2, 480, 1]" = torch.ops.aten.squeeze.dim(where_28, 3);  where_28 = None
        squeeze_163: "f32[2, 480]" = torch.ops.aten.squeeze.dim(squeeze_162, 2);  squeeze_162 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:78 in channel_sum, code: if self.bias is not None:y=y+self.bias
        sum_76: "f32[1, 480]" = torch.ops.aten.sum.dim_IntList(squeeze_163, [0], True)
        view_68: "f32[480]" = torch.ops.aten.reshape.default(sum_76, [480]);  sum_76 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:77 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_408: "f32[2, 480, 1]" = torch.ops.aten.unsqueeze.default(squeeze_163, -1);  squeeze_163 = None
        expand_13: "f32[2, 480, 120]" = torch.ops.aten.expand.default(unsqueeze_408, [2, 480, 120]);  unsqueeze_408 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:76 in channel_sum, code: v=x.flatten(1)
        view_14: "f32[2, 120]" = torch.ops.aten.reshape.default(relu_14, [2, 120])

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:77 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_149: "f32[2, 1, 120]" = torch.ops.aten.unsqueeze.default(view_14, 1);  view_14 = None
        mul_536: "f32[2, 480, 120]" = torch.ops.aten.mul.Tensor(expand_13, unsqueeze_149);  unsqueeze_149 = None
        view_15: "f32[480, 120]" = torch.ops.aten.reshape.default(primals_208, [480, 120]);  primals_208 = None
        mul_537: "f32[2, 480, 120]" = torch.ops.aten.mul.Tensor(expand_13, view_15);  expand_13 = view_15 = None
        sum_77: "f32[2, 1, 120]" = torch.ops.aten.sum.dim_IntList(mul_537, [1], True);  mul_537 = None
        sum_78: "f32[1, 480, 120]" = torch.ops.aten.sum.dim_IntList(mul_536, [0], True);  mul_536 = None
        view_69: "f32[480, 120]" = torch.ops.aten.reshape.default(sum_78, [480, 120]);  sum_78 = None
        view_70: "f32[480, 120, 1, 1]" = torch.ops.aten.reshape.default(view_69, [480, 120, 1, 1]);  view_69 = None
        squeeze_164: "f32[2, 120]" = torch.ops.aten.squeeze.dim(sum_77, 1);  sum_77 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:76 in channel_sum, code: v=x.flatten(1)
        view_71: "f32[2, 120, 1, 1]" = torch.ops.aten.reshape.default(squeeze_164, [2, 120, 1, 1]);  squeeze_164 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        le_14: "b8[2, 120, 1, 1]" = torch.ops.aten.le.Scalar(relu_14, 0);  relu_14 = None
        where_29: "f32[2, 120, 1, 1]" = torch.ops.aten.where.self(le_14, full_default, view_71);  le_14 = view_71 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:79 in channel_sum, code: return y[:,:,None,None]
        squeeze_165: "f32[2, 120, 1]" = torch.ops.aten.squeeze.dim(where_29, 3);  where_29 = None
        squeeze_166: "f32[2, 120]" = torch.ops.aten.squeeze.dim(squeeze_165, 2);  squeeze_165 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:78 in channel_sum, code: if self.bias is not None:y=y+self.bias
        sum_79: "f32[1, 120]" = torch.ops.aten.sum.dim_IntList(squeeze_166, [0], True)
        view_72: "f32[120]" = torch.ops.aten.reshape.default(sum_79, [120]);  sum_79 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:77 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_409: "f32[2, 120, 1]" = torch.ops.aten.unsqueeze.default(squeeze_166, -1);  squeeze_166 = None
        expand_14: "f32[2, 120, 480]" = torch.ops.aten.expand.default(unsqueeze_409, [2, 120, 480]);  unsqueeze_409 = None
        mul_538: "f32[2, 120, 480]" = torch.ops.aten.mul.Tensor(expand_14, unsqueeze_146);  unsqueeze_146 = None
        view_13: "f32[120, 480]" = torch.ops.aten.reshape.default(primals_206, [120, 480]);  primals_206 = None
        mul_539: "f32[2, 120, 480]" = torch.ops.aten.mul.Tensor(expand_14, view_13);  expand_14 = view_13 = None
        sum_80: "f32[2, 1, 480]" = torch.ops.aten.sum.dim_IntList(mul_539, [1], True);  mul_539 = None
        sum_81: "f32[1, 120, 480]" = torch.ops.aten.sum.dim_IntList(mul_538, [0], True);  mul_538 = None
        view_73: "f32[120, 480]" = torch.ops.aten.reshape.default(sum_81, [120, 480]);  sum_81 = None
        view_74: "f32[120, 480, 1, 1]" = torch.ops.aten.reshape.default(view_73, [120, 480, 1, 1]);  view_73 = None
        squeeze_167: "f32[2, 480]" = torch.ops.aten.squeeze.dim(sum_80, 1);  sum_80 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:76 in channel_sum, code: v=x.flatten(1)
        view_75: "f32[2, 480, 1, 1]" = torch.ops.aten.reshape.default(squeeze_167, [2, 480, 1, 1]);  squeeze_167 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        expand_15: "f32[2, 480, 14, 14]" = torch.ops.aten.expand.default(view_75, [2, 480, 14, 14]);  view_75 = None
        div_45: "f32[2, 480, 14, 14]" = torch.ops.aten.div.Scalar(expand_15, 196);  expand_15 = None
        add_302: "f32[2, 480, 14, 14]" = torch.ops.aten.add.Tensor(mul_533, div_45);  mul_533 = div_45 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        le_15: "b8[2, 480, 14, 14]" = torch.ops.aten.le.Scalar(add_185, -3)
        lt_16: "b8[2, 480, 14, 14]" = torch.ops.aten.lt.Scalar(add_185, 3)
        div_46: "f32[2, 480, 14, 14]" = torch.ops.aten.div.Tensor(add_185, 3);  add_185 = None
        add_303: "f32[2, 480, 14, 14]" = torch.ops.aten.add.Tensor(div_46, 0.5);  div_46 = None
        mul_540: "f32[2, 480, 14, 14]" = torch.ops.aten.mul.Tensor(add_302, add_303);  add_303 = None
        where_30: "f32[2, 480, 14, 14]" = torch.ops.aten.where.self(lt_16, mul_540, add_302);  lt_16 = mul_540 = add_302 = None
        where_31: "f32[2, 480, 14, 14]" = torch.ops.aten.where.self(le_15, full_default, where_30);  le_15 = where_30 = None
        squeeze_93: "f32[480]" = torch.ops.aten.squeeze.dims(getitem_63, [0, 2, 3]);  getitem_63 = None
        unsqueeze_410: "f32[1, 480]" = torch.ops.aten.unsqueeze.default(squeeze_93, 0);  squeeze_93 = None
        unsqueeze_411: "f32[1, 480, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_410, 2);  unsqueeze_410 = None
        unsqueeze_412: "f32[1, 480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_411, 3);  unsqueeze_411 = None
        sum_82: "f32[480]" = torch.ops.aten.sum.dim_IntList(where_31, [0, 2, 3])
        sub_102: "f32[2, 480, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_31, unsqueeze_412);  convolution_31 = unsqueeze_412 = None
        mul_541: "f32[2, 480, 14, 14]" = torch.ops.aten.mul.Tensor(where_31, sub_102)
        sum_83: "f32[480]" = torch.ops.aten.sum.dim_IntList(mul_541, [0, 2, 3]);  mul_541 = None
        mul_542: "f32[480]" = torch.ops.aten.mul.Tensor(sum_82, 0.002551020408163265)
        unsqueeze_413: "f32[1, 480]" = torch.ops.aten.unsqueeze.default(mul_542, 0);  mul_542 = None
        unsqueeze_414: "f32[1, 480, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_413, 2);  unsqueeze_413 = None
        unsqueeze_415: "f32[1, 480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_414, 3);  unsqueeze_414 = None
        mul_543: "f32[480]" = torch.ops.aten.mul.Tensor(sum_83, 0.002551020408163265)
        squeeze_94: "f32[480]" = torch.ops.aten.squeeze.dims(rsqrt_31, [0, 2, 3]);  rsqrt_31 = None
        mul_544: "f32[480]" = torch.ops.aten.mul.Tensor(squeeze_94, squeeze_94)
        mul_545: "f32[480]" = torch.ops.aten.mul.Tensor(mul_543, mul_544);  mul_543 = mul_544 = None
        unsqueeze_416: "f32[1, 480]" = torch.ops.aten.unsqueeze.default(mul_545, 0);  mul_545 = None
        unsqueeze_417: "f32[1, 480, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_416, 2);  unsqueeze_416 = None
        unsqueeze_418: "f32[1, 480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_417, 3);  unsqueeze_417 = None
        mul_546: "f32[480]" = torch.ops.aten.mul.Tensor(squeeze_94, primals_204);  primals_204 = None
        unsqueeze_419: "f32[1, 480]" = torch.ops.aten.unsqueeze.default(mul_546, 0);  mul_546 = None
        unsqueeze_420: "f32[1, 480, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_419, 2);  unsqueeze_419 = None
        unsqueeze_421: "f32[1, 480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_420, 3);  unsqueeze_420 = None
        mul_547: "f32[2, 480, 14, 14]" = torch.ops.aten.mul.Tensor(sub_102, unsqueeze_418);  sub_102 = unsqueeze_418 = None
        sub_104: "f32[2, 480, 14, 14]" = torch.ops.aten.sub.Tensor(where_31, mul_547);  where_31 = mul_547 = None
        sub_105: "f32[2, 480, 14, 14]" = torch.ops.aten.sub.Tensor(sub_104, unsqueeze_415);  sub_104 = unsqueeze_415 = None
        mul_548: "f32[2, 480, 14, 14]" = torch.ops.aten.mul.Tensor(sub_105, unsqueeze_421);  sub_105 = unsqueeze_421 = None
        mul_549: "f32[480]" = torch.ops.aten.mul.Tensor(sum_83, squeeze_94);  sum_83 = squeeze_94 = None
        convolution_backward_14 = torch.ops.aten.convolution_backward.default(mul_548, div_12, primals_200, [0], [1, 1], [1, 1], [1, 1], False, [0, 0], 480, [True, True, False]);  mul_548 = div_12 = primals_200 = None
        getitem_134: "f32[2, 480, 14, 14]" = convolution_backward_14[0]
        getitem_135: "f32[480, 1, 3, 3]" = convolution_backward_14[1];  convolution_backward_14 = None
        sub_30: "f32[2, 480, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_30, getitem_61)
        mul_228: "f32[2, 480, 14, 14]" = torch.ops.aten.mul.Tensor(sub_30, rsqrt_30);  sub_30 = None
        unsqueeze_138: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(primals_198, -1)
        unsqueeze_139: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_138, -1);  unsqueeze_138 = None
        mul_234: "f32[2, 480, 14, 14]" = torch.ops.aten.mul.Tensor(mul_228, unsqueeze_139);  mul_228 = unsqueeze_139 = None
        unsqueeze_140: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(primals_199, -1);  primals_199 = None
        unsqueeze_141: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_140, -1);  unsqueeze_140 = None
        add_179: "f32[2, 480, 14, 14]" = torch.ops.aten.add.Tensor(mul_234, unsqueeze_141);  mul_234 = unsqueeze_141 = None
        le_16: "b8[2, 480, 14, 14]" = torch.ops.aten.le.Scalar(add_179, -3)
        lt_17: "b8[2, 480, 14, 14]" = torch.ops.aten.lt.Scalar(add_179, 3)
        div_47: "f32[2, 480, 14, 14]" = torch.ops.aten.div.Tensor(add_179, 3);  add_179 = None
        add_304: "f32[2, 480, 14, 14]" = torch.ops.aten.add.Tensor(div_47, 0.5);  div_47 = None
        mul_550: "f32[2, 480, 14, 14]" = torch.ops.aten.mul.Tensor(getitem_134, add_304);  add_304 = None
        where_32: "f32[2, 480, 14, 14]" = torch.ops.aten.where.self(lt_17, mul_550, getitem_134);  lt_17 = mul_550 = getitem_134 = None
        where_33: "f32[2, 480, 14, 14]" = torch.ops.aten.where.self(le_16, full_default, where_32);  le_16 = where_32 = None
        squeeze_90: "f32[480]" = torch.ops.aten.squeeze.dims(getitem_61, [0, 2, 3]);  getitem_61 = None
        unsqueeze_422: "f32[1, 480]" = torch.ops.aten.unsqueeze.default(squeeze_90, 0);  squeeze_90 = None
        unsqueeze_423: "f32[1, 480, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_422, 2);  unsqueeze_422 = None
        unsqueeze_424: "f32[1, 480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_423, 3);  unsqueeze_423 = None
        sum_84: "f32[480]" = torch.ops.aten.sum.dim_IntList(where_33, [0, 2, 3])
        sub_106: "f32[2, 480, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_30, unsqueeze_424);  convolution_30 = unsqueeze_424 = None
        mul_551: "f32[2, 480, 14, 14]" = torch.ops.aten.mul.Tensor(where_33, sub_106)
        sum_85: "f32[480]" = torch.ops.aten.sum.dim_IntList(mul_551, [0, 2, 3]);  mul_551 = None
        mul_552: "f32[480]" = torch.ops.aten.mul.Tensor(sum_84, 0.002551020408163265)
        unsqueeze_425: "f32[1, 480]" = torch.ops.aten.unsqueeze.default(mul_552, 0);  mul_552 = None
        unsqueeze_426: "f32[1, 480, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_425, 2);  unsqueeze_425 = None
        unsqueeze_427: "f32[1, 480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_426, 3);  unsqueeze_426 = None
        mul_553: "f32[480]" = torch.ops.aten.mul.Tensor(sum_85, 0.002551020408163265)
        squeeze_91: "f32[480]" = torch.ops.aten.squeeze.dims(rsqrt_30, [0, 2, 3]);  rsqrt_30 = None
        mul_554: "f32[480]" = torch.ops.aten.mul.Tensor(squeeze_91, squeeze_91)
        mul_555: "f32[480]" = torch.ops.aten.mul.Tensor(mul_553, mul_554);  mul_553 = mul_554 = None
        unsqueeze_428: "f32[1, 480]" = torch.ops.aten.unsqueeze.default(mul_555, 0);  mul_555 = None
        unsqueeze_429: "f32[1, 480, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_428, 2);  unsqueeze_428 = None
        unsqueeze_430: "f32[1, 480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_429, 3);  unsqueeze_429 = None
        mul_556: "f32[480]" = torch.ops.aten.mul.Tensor(squeeze_91, primals_198);  primals_198 = None
        unsqueeze_431: "f32[1, 480]" = torch.ops.aten.unsqueeze.default(mul_556, 0);  mul_556 = None
        unsqueeze_432: "f32[1, 480, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_431, 2);  unsqueeze_431 = None
        unsqueeze_433: "f32[1, 480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_432, 3);  unsqueeze_432 = None
        mul_557: "f32[2, 480, 14, 14]" = torch.ops.aten.mul.Tensor(sub_106, unsqueeze_430);  sub_106 = unsqueeze_430 = None
        sub_108: "f32[2, 480, 14, 14]" = torch.ops.aten.sub.Tensor(where_33, mul_557);  where_33 = mul_557 = None
        sub_109: "f32[2, 480, 14, 14]" = torch.ops.aten.sub.Tensor(sub_108, unsqueeze_427);  sub_108 = unsqueeze_427 = None
        mul_558: "f32[2, 480, 14, 14]" = torch.ops.aten.mul.Tensor(sub_109, unsqueeze_433);  sub_109 = unsqueeze_433 = None
        mul_559: "f32[480]" = torch.ops.aten.mul.Tensor(sum_85, squeeze_91);  sum_85 = squeeze_91 = None
        convolution_backward_15 = torch.ops.aten.convolution_backward.default(mul_558, add_174, primals_194, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_558 = add_174 = primals_194 = None
        getitem_137: "f32[2, 80, 14, 14]" = convolution_backward_15[0]
        getitem_138: "f32[480, 80, 1, 1]" = convolution_backward_15[1];  convolution_backward_15 = None
        sum_86: "f32[80]" = torch.ops.aten.sum.dim_IntList(getitem_137, [0, 2, 3])
        sub_110: "f32[2, 80, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_29, unsqueeze_436);  convolution_29 = unsqueeze_436 = None
        mul_560: "f32[2, 80, 14, 14]" = torch.ops.aten.mul.Tensor(getitem_137, sub_110)
        sum_87: "f32[80]" = torch.ops.aten.sum.dim_IntList(mul_560, [0, 2, 3]);  mul_560 = None
        mul_561: "f32[80]" = torch.ops.aten.mul.Tensor(sum_86, 0.002551020408163265)
        unsqueeze_437: "f32[1, 80]" = torch.ops.aten.unsqueeze.default(mul_561, 0);  mul_561 = None
        unsqueeze_438: "f32[1, 80, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_437, 2);  unsqueeze_437 = None
        unsqueeze_439: "f32[1, 80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_438, 3);  unsqueeze_438 = None
        mul_562: "f32[80]" = torch.ops.aten.mul.Tensor(sum_87, 0.002551020408163265)
        mul_563: "f32[80]" = torch.ops.aten.mul.Tensor(squeeze_88, squeeze_88)
        mul_564: "f32[80]" = torch.ops.aten.mul.Tensor(mul_562, mul_563);  mul_562 = mul_563 = None
        unsqueeze_440: "f32[1, 80]" = torch.ops.aten.unsqueeze.default(mul_564, 0);  mul_564 = None
        unsqueeze_441: "f32[1, 80, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_440, 2);  unsqueeze_440 = None
        unsqueeze_442: "f32[1, 80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_441, 3);  unsqueeze_441 = None
        mul_565: "f32[80]" = torch.ops.aten.mul.Tensor(squeeze_88, primals_192);  primals_192 = None
        unsqueeze_443: "f32[1, 80]" = torch.ops.aten.unsqueeze.default(mul_565, 0);  mul_565 = None
        unsqueeze_444: "f32[1, 80, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_443, 2);  unsqueeze_443 = None
        unsqueeze_445: "f32[1, 80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_444, 3);  unsqueeze_444 = None
        mul_566: "f32[2, 80, 14, 14]" = torch.ops.aten.mul.Tensor(sub_110, unsqueeze_442);  sub_110 = unsqueeze_442 = None
        sub_112: "f32[2, 80, 14, 14]" = torch.ops.aten.sub.Tensor(getitem_137, mul_566);  mul_566 = None
        sub_113: "f32[2, 80, 14, 14]" = torch.ops.aten.sub.Tensor(sub_112, unsqueeze_439);  sub_112 = unsqueeze_439 = None
        mul_567: "f32[2, 80, 14, 14]" = torch.ops.aten.mul.Tensor(sub_113, unsqueeze_445);  sub_113 = unsqueeze_445 = None
        mul_568: "f32[80]" = torch.ops.aten.mul.Tensor(sum_87, squeeze_88);  sum_87 = squeeze_88 = None
        convolution_backward_16 = torch.ops.aten.convolution_backward.default(mul_567, div_11, primals_188, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_567 = div_11 = primals_188 = None
        getitem_140: "f32[2, 184, 14, 14]" = convolution_backward_16[0]
        getitem_141: "f32[80, 184, 1, 1]" = convolution_backward_16[1];  convolution_backward_16 = None
        sub_28: "f32[2, 184, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_28, getitem_57)
        mul_213: "f32[2, 184, 14, 14]" = torch.ops.aten.mul.Tensor(sub_28, rsqrt_28);  sub_28 = None
        unsqueeze_130: "f32[184, 1]" = torch.ops.aten.unsqueeze.default(primals_186, -1)
        unsqueeze_131: "f32[184, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_130, -1);  unsqueeze_130 = None
        mul_219: "f32[2, 184, 14, 14]" = torch.ops.aten.mul.Tensor(mul_213, unsqueeze_131);  mul_213 = unsqueeze_131 = None
        unsqueeze_132: "f32[184, 1]" = torch.ops.aten.unsqueeze.default(primals_187, -1);  primals_187 = None
        unsqueeze_133: "f32[184, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_132, -1);  unsqueeze_132 = None
        add_167: "f32[2, 184, 14, 14]" = torch.ops.aten.add.Tensor(mul_219, unsqueeze_133);  mul_219 = unsqueeze_133 = None
        le_17: "b8[2, 184, 14, 14]" = torch.ops.aten.le.Scalar(add_167, -3)
        lt_18: "b8[2, 184, 14, 14]" = torch.ops.aten.lt.Scalar(add_167, 3)
        div_48: "f32[2, 184, 14, 14]" = torch.ops.aten.div.Tensor(add_167, 3);  add_167 = None
        add_305: "f32[2, 184, 14, 14]" = torch.ops.aten.add.Tensor(div_48, 0.5);  div_48 = None
        mul_569: "f32[2, 184, 14, 14]" = torch.ops.aten.mul.Tensor(getitem_140, add_305);  add_305 = None
        where_34: "f32[2, 184, 14, 14]" = torch.ops.aten.where.self(lt_18, mul_569, getitem_140);  lt_18 = mul_569 = getitem_140 = None
        where_35: "f32[2, 184, 14, 14]" = torch.ops.aten.where.self(le_17, full_default, where_34);  le_17 = where_34 = None
        squeeze_84: "f32[184]" = torch.ops.aten.squeeze.dims(getitem_57, [0, 2, 3]);  getitem_57 = None
        unsqueeze_446: "f32[1, 184]" = torch.ops.aten.unsqueeze.default(squeeze_84, 0);  squeeze_84 = None
        unsqueeze_447: "f32[1, 184, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_446, 2);  unsqueeze_446 = None
        unsqueeze_448: "f32[1, 184, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_447, 3);  unsqueeze_447 = None
        sum_88: "f32[184]" = torch.ops.aten.sum.dim_IntList(where_35, [0, 2, 3])
        sub_114: "f32[2, 184, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_28, unsqueeze_448);  convolution_28 = unsqueeze_448 = None
        mul_570: "f32[2, 184, 14, 14]" = torch.ops.aten.mul.Tensor(where_35, sub_114)
        sum_89: "f32[184]" = torch.ops.aten.sum.dim_IntList(mul_570, [0, 2, 3]);  mul_570 = None
        mul_571: "f32[184]" = torch.ops.aten.mul.Tensor(sum_88, 0.002551020408163265)
        unsqueeze_449: "f32[1, 184]" = torch.ops.aten.unsqueeze.default(mul_571, 0);  mul_571 = None
        unsqueeze_450: "f32[1, 184, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_449, 2);  unsqueeze_449 = None
        unsqueeze_451: "f32[1, 184, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_450, 3);  unsqueeze_450 = None
        mul_572: "f32[184]" = torch.ops.aten.mul.Tensor(sum_89, 0.002551020408163265)
        squeeze_85: "f32[184]" = torch.ops.aten.squeeze.dims(rsqrt_28, [0, 2, 3]);  rsqrt_28 = None
        mul_573: "f32[184]" = torch.ops.aten.mul.Tensor(squeeze_85, squeeze_85)
        mul_574: "f32[184]" = torch.ops.aten.mul.Tensor(mul_572, mul_573);  mul_572 = mul_573 = None
        unsqueeze_452: "f32[1, 184]" = torch.ops.aten.unsqueeze.default(mul_574, 0);  mul_574 = None
        unsqueeze_453: "f32[1, 184, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_452, 2);  unsqueeze_452 = None
        unsqueeze_454: "f32[1, 184, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_453, 3);  unsqueeze_453 = None
        mul_575: "f32[184]" = torch.ops.aten.mul.Tensor(squeeze_85, primals_186);  primals_186 = None
        unsqueeze_455: "f32[1, 184]" = torch.ops.aten.unsqueeze.default(mul_575, 0);  mul_575 = None
        unsqueeze_456: "f32[1, 184, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_455, 2);  unsqueeze_455 = None
        unsqueeze_457: "f32[1, 184, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_456, 3);  unsqueeze_456 = None
        mul_576: "f32[2, 184, 14, 14]" = torch.ops.aten.mul.Tensor(sub_114, unsqueeze_454);  sub_114 = unsqueeze_454 = None
        sub_116: "f32[2, 184, 14, 14]" = torch.ops.aten.sub.Tensor(where_35, mul_576);  where_35 = mul_576 = None
        sub_117: "f32[2, 184, 14, 14]" = torch.ops.aten.sub.Tensor(sub_116, unsqueeze_451);  sub_116 = unsqueeze_451 = None
        mul_577: "f32[2, 184, 14, 14]" = torch.ops.aten.mul.Tensor(sub_117, unsqueeze_457);  sub_117 = unsqueeze_457 = None
        mul_578: "f32[184]" = torch.ops.aten.mul.Tensor(sum_89, squeeze_85);  sum_89 = squeeze_85 = None
        convolution_backward_17 = torch.ops.aten.convolution_backward.default(mul_577, div_10, primals_182, [0], [1, 1], [1, 1], [1, 1], False, [0, 0], 184, [True, True, False]);  mul_577 = div_10 = primals_182 = None
        getitem_143: "f32[2, 184, 14, 14]" = convolution_backward_17[0]
        getitem_144: "f32[184, 1, 3, 3]" = convolution_backward_17[1];  convolution_backward_17 = None
        sub_27: "f32[2, 184, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_27, getitem_55)
        mul_205: "f32[2, 184, 14, 14]" = torch.ops.aten.mul.Tensor(sub_27, rsqrt_27);  sub_27 = None
        unsqueeze_126: "f32[184, 1]" = torch.ops.aten.unsqueeze.default(primals_180, -1)
        unsqueeze_127: "f32[184, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_126, -1);  unsqueeze_126 = None
        mul_211: "f32[2, 184, 14, 14]" = torch.ops.aten.mul.Tensor(mul_205, unsqueeze_127);  mul_205 = unsqueeze_127 = None
        unsqueeze_128: "f32[184, 1]" = torch.ops.aten.unsqueeze.default(primals_181, -1);  primals_181 = None
        unsqueeze_129: "f32[184, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_128, -1);  unsqueeze_128 = None
        add_161: "f32[2, 184, 14, 14]" = torch.ops.aten.add.Tensor(mul_211, unsqueeze_129);  mul_211 = unsqueeze_129 = None
        le_18: "b8[2, 184, 14, 14]" = torch.ops.aten.le.Scalar(add_161, -3)
        lt_19: "b8[2, 184, 14, 14]" = torch.ops.aten.lt.Scalar(add_161, 3)
        div_49: "f32[2, 184, 14, 14]" = torch.ops.aten.div.Tensor(add_161, 3);  add_161 = None
        add_306: "f32[2, 184, 14, 14]" = torch.ops.aten.add.Tensor(div_49, 0.5);  div_49 = None
        mul_579: "f32[2, 184, 14, 14]" = torch.ops.aten.mul.Tensor(getitem_143, add_306);  add_306 = None
        where_36: "f32[2, 184, 14, 14]" = torch.ops.aten.where.self(lt_19, mul_579, getitem_143);  lt_19 = mul_579 = getitem_143 = None
        where_37: "f32[2, 184, 14, 14]" = torch.ops.aten.where.self(le_18, full_default, where_36);  le_18 = where_36 = None
        squeeze_81: "f32[184]" = torch.ops.aten.squeeze.dims(getitem_55, [0, 2, 3]);  getitem_55 = None
        unsqueeze_458: "f32[1, 184]" = torch.ops.aten.unsqueeze.default(squeeze_81, 0);  squeeze_81 = None
        unsqueeze_459: "f32[1, 184, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_458, 2);  unsqueeze_458 = None
        unsqueeze_460: "f32[1, 184, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_459, 3);  unsqueeze_459 = None
        sum_90: "f32[184]" = torch.ops.aten.sum.dim_IntList(where_37, [0, 2, 3])
        sub_118: "f32[2, 184, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_27, unsqueeze_460);  convolution_27 = unsqueeze_460 = None
        mul_580: "f32[2, 184, 14, 14]" = torch.ops.aten.mul.Tensor(where_37, sub_118)
        sum_91: "f32[184]" = torch.ops.aten.sum.dim_IntList(mul_580, [0, 2, 3]);  mul_580 = None
        mul_581: "f32[184]" = torch.ops.aten.mul.Tensor(sum_90, 0.002551020408163265)
        unsqueeze_461: "f32[1, 184]" = torch.ops.aten.unsqueeze.default(mul_581, 0);  mul_581 = None
        unsqueeze_462: "f32[1, 184, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_461, 2);  unsqueeze_461 = None
        unsqueeze_463: "f32[1, 184, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_462, 3);  unsqueeze_462 = None
        mul_582: "f32[184]" = torch.ops.aten.mul.Tensor(sum_91, 0.002551020408163265)
        squeeze_82: "f32[184]" = torch.ops.aten.squeeze.dims(rsqrt_27, [0, 2, 3]);  rsqrt_27 = None
        mul_583: "f32[184]" = torch.ops.aten.mul.Tensor(squeeze_82, squeeze_82)
        mul_584: "f32[184]" = torch.ops.aten.mul.Tensor(mul_582, mul_583);  mul_582 = mul_583 = None
        unsqueeze_464: "f32[1, 184]" = torch.ops.aten.unsqueeze.default(mul_584, 0);  mul_584 = None
        unsqueeze_465: "f32[1, 184, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_464, 2);  unsqueeze_464 = None
        unsqueeze_466: "f32[1, 184, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_465, 3);  unsqueeze_465 = None
        mul_585: "f32[184]" = torch.ops.aten.mul.Tensor(squeeze_82, primals_180);  primals_180 = None
        unsqueeze_467: "f32[1, 184]" = torch.ops.aten.unsqueeze.default(mul_585, 0);  mul_585 = None
        unsqueeze_468: "f32[1, 184, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_467, 2);  unsqueeze_467 = None
        unsqueeze_469: "f32[1, 184, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_468, 3);  unsqueeze_468 = None
        mul_586: "f32[2, 184, 14, 14]" = torch.ops.aten.mul.Tensor(sub_118, unsqueeze_466);  sub_118 = unsqueeze_466 = None
        sub_120: "f32[2, 184, 14, 14]" = torch.ops.aten.sub.Tensor(where_37, mul_586);  where_37 = mul_586 = None
        sub_121: "f32[2, 184, 14, 14]" = torch.ops.aten.sub.Tensor(sub_120, unsqueeze_463);  sub_120 = unsqueeze_463 = None
        mul_587: "f32[2, 184, 14, 14]" = torch.ops.aten.mul.Tensor(sub_121, unsqueeze_469);  sub_121 = unsqueeze_469 = None
        mul_588: "f32[184]" = torch.ops.aten.mul.Tensor(sum_91, squeeze_82);  sum_91 = squeeze_82 = None
        convolution_backward_18 = torch.ops.aten.convolution_backward.default(mul_587, add_156, primals_176, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_587 = add_156 = primals_176 = None
        getitem_146: "f32[2, 80, 14, 14]" = convolution_backward_18[0]
        getitem_147: "f32[184, 80, 1, 1]" = convolution_backward_18[1];  convolution_backward_18 = None
        add_307: "f32[2, 80, 14, 14]" = torch.ops.aten.add.Tensor(getitem_137, getitem_146);  getitem_137 = getitem_146 = None
        sum_92: "f32[80]" = torch.ops.aten.sum.dim_IntList(add_307, [0, 2, 3])
        sub_122: "f32[2, 80, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_26, unsqueeze_472);  convolution_26 = unsqueeze_472 = None
        mul_589: "f32[2, 80, 14, 14]" = torch.ops.aten.mul.Tensor(add_307, sub_122)
        sum_93: "f32[80]" = torch.ops.aten.sum.dim_IntList(mul_589, [0, 2, 3]);  mul_589 = None
        mul_590: "f32[80]" = torch.ops.aten.mul.Tensor(sum_92, 0.002551020408163265)
        unsqueeze_473: "f32[1, 80]" = torch.ops.aten.unsqueeze.default(mul_590, 0);  mul_590 = None
        unsqueeze_474: "f32[1, 80, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_473, 2);  unsqueeze_473 = None
        unsqueeze_475: "f32[1, 80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_474, 3);  unsqueeze_474 = None
        mul_591: "f32[80]" = torch.ops.aten.mul.Tensor(sum_93, 0.002551020408163265)
        mul_592: "f32[80]" = torch.ops.aten.mul.Tensor(squeeze_79, squeeze_79)
        mul_593: "f32[80]" = torch.ops.aten.mul.Tensor(mul_591, mul_592);  mul_591 = mul_592 = None
        unsqueeze_476: "f32[1, 80]" = torch.ops.aten.unsqueeze.default(mul_593, 0);  mul_593 = None
        unsqueeze_477: "f32[1, 80, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_476, 2);  unsqueeze_476 = None
        unsqueeze_478: "f32[1, 80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_477, 3);  unsqueeze_477 = None
        mul_594: "f32[80]" = torch.ops.aten.mul.Tensor(squeeze_79, primals_174);  primals_174 = None
        unsqueeze_479: "f32[1, 80]" = torch.ops.aten.unsqueeze.default(mul_594, 0);  mul_594 = None
        unsqueeze_480: "f32[1, 80, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_479, 2);  unsqueeze_479 = None
        unsqueeze_481: "f32[1, 80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_480, 3);  unsqueeze_480 = None
        mul_595: "f32[2, 80, 14, 14]" = torch.ops.aten.mul.Tensor(sub_122, unsqueeze_478);  sub_122 = unsqueeze_478 = None
        sub_124: "f32[2, 80, 14, 14]" = torch.ops.aten.sub.Tensor(add_307, mul_595);  mul_595 = None
        sub_125: "f32[2, 80, 14, 14]" = torch.ops.aten.sub.Tensor(sub_124, unsqueeze_475);  sub_124 = unsqueeze_475 = None
        mul_596: "f32[2, 80, 14, 14]" = torch.ops.aten.mul.Tensor(sub_125, unsqueeze_481);  sub_125 = unsqueeze_481 = None
        mul_597: "f32[80]" = torch.ops.aten.mul.Tensor(sum_93, squeeze_79);  sum_93 = squeeze_79 = None
        convolution_backward_19 = torch.ops.aten.convolution_backward.default(mul_596, div_9, primals_170, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_596 = div_9 = primals_170 = None
        getitem_149: "f32[2, 184, 14, 14]" = convolution_backward_19[0]
        getitem_150: "f32[80, 184, 1, 1]" = convolution_backward_19[1];  convolution_backward_19 = None
        sub_25: "f32[2, 184, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_25, getitem_51)
        mul_190: "f32[2, 184, 14, 14]" = torch.ops.aten.mul.Tensor(sub_25, rsqrt_25);  sub_25 = None
        unsqueeze_118: "f32[184, 1]" = torch.ops.aten.unsqueeze.default(primals_168, -1)
        unsqueeze_119: "f32[184, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_118, -1);  unsqueeze_118 = None
        mul_196: "f32[2, 184, 14, 14]" = torch.ops.aten.mul.Tensor(mul_190, unsqueeze_119);  mul_190 = unsqueeze_119 = None
        unsqueeze_120: "f32[184, 1]" = torch.ops.aten.unsqueeze.default(primals_169, -1);  primals_169 = None
        unsqueeze_121: "f32[184, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_120, -1);  unsqueeze_120 = None
        add_149: "f32[2, 184, 14, 14]" = torch.ops.aten.add.Tensor(mul_196, unsqueeze_121);  mul_196 = unsqueeze_121 = None
        le_19: "b8[2, 184, 14, 14]" = torch.ops.aten.le.Scalar(add_149, -3)
        lt_20: "b8[2, 184, 14, 14]" = torch.ops.aten.lt.Scalar(add_149, 3)
        div_50: "f32[2, 184, 14, 14]" = torch.ops.aten.div.Tensor(add_149, 3);  add_149 = None
        add_308: "f32[2, 184, 14, 14]" = torch.ops.aten.add.Tensor(div_50, 0.5);  div_50 = None
        mul_598: "f32[2, 184, 14, 14]" = torch.ops.aten.mul.Tensor(getitem_149, add_308);  add_308 = None
        where_38: "f32[2, 184, 14, 14]" = torch.ops.aten.where.self(lt_20, mul_598, getitem_149);  lt_20 = mul_598 = getitem_149 = None
        where_39: "f32[2, 184, 14, 14]" = torch.ops.aten.where.self(le_19, full_default, where_38);  le_19 = where_38 = None
        squeeze_75: "f32[184]" = torch.ops.aten.squeeze.dims(getitem_51, [0, 2, 3]);  getitem_51 = None
        unsqueeze_482: "f32[1, 184]" = torch.ops.aten.unsqueeze.default(squeeze_75, 0);  squeeze_75 = None
        unsqueeze_483: "f32[1, 184, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_482, 2);  unsqueeze_482 = None
        unsqueeze_484: "f32[1, 184, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_483, 3);  unsqueeze_483 = None
        sum_94: "f32[184]" = torch.ops.aten.sum.dim_IntList(where_39, [0, 2, 3])
        sub_126: "f32[2, 184, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_25, unsqueeze_484);  convolution_25 = unsqueeze_484 = None
        mul_599: "f32[2, 184, 14, 14]" = torch.ops.aten.mul.Tensor(where_39, sub_126)
        sum_95: "f32[184]" = torch.ops.aten.sum.dim_IntList(mul_599, [0, 2, 3]);  mul_599 = None
        mul_600: "f32[184]" = torch.ops.aten.mul.Tensor(sum_94, 0.002551020408163265)
        unsqueeze_485: "f32[1, 184]" = torch.ops.aten.unsqueeze.default(mul_600, 0);  mul_600 = None
        unsqueeze_486: "f32[1, 184, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_485, 2);  unsqueeze_485 = None
        unsqueeze_487: "f32[1, 184, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_486, 3);  unsqueeze_486 = None
        mul_601: "f32[184]" = torch.ops.aten.mul.Tensor(sum_95, 0.002551020408163265)
        squeeze_76: "f32[184]" = torch.ops.aten.squeeze.dims(rsqrt_25, [0, 2, 3]);  rsqrt_25 = None
        mul_602: "f32[184]" = torch.ops.aten.mul.Tensor(squeeze_76, squeeze_76)
        mul_603: "f32[184]" = torch.ops.aten.mul.Tensor(mul_601, mul_602);  mul_601 = mul_602 = None
        unsqueeze_488: "f32[1, 184]" = torch.ops.aten.unsqueeze.default(mul_603, 0);  mul_603 = None
        unsqueeze_489: "f32[1, 184, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_488, 2);  unsqueeze_488 = None
        unsqueeze_490: "f32[1, 184, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_489, 3);  unsqueeze_489 = None
        mul_604: "f32[184]" = torch.ops.aten.mul.Tensor(squeeze_76, primals_168);  primals_168 = None
        unsqueeze_491: "f32[1, 184]" = torch.ops.aten.unsqueeze.default(mul_604, 0);  mul_604 = None
        unsqueeze_492: "f32[1, 184, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_491, 2);  unsqueeze_491 = None
        unsqueeze_493: "f32[1, 184, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_492, 3);  unsqueeze_492 = None
        mul_605: "f32[2, 184, 14, 14]" = torch.ops.aten.mul.Tensor(sub_126, unsqueeze_490);  sub_126 = unsqueeze_490 = None
        sub_128: "f32[2, 184, 14, 14]" = torch.ops.aten.sub.Tensor(where_39, mul_605);  where_39 = mul_605 = None
        sub_129: "f32[2, 184, 14, 14]" = torch.ops.aten.sub.Tensor(sub_128, unsqueeze_487);  sub_128 = unsqueeze_487 = None
        mul_606: "f32[2, 184, 14, 14]" = torch.ops.aten.mul.Tensor(sub_129, unsqueeze_493);  sub_129 = unsqueeze_493 = None
        mul_607: "f32[184]" = torch.ops.aten.mul.Tensor(sum_95, squeeze_76);  sum_95 = squeeze_76 = None
        convolution_backward_20 = torch.ops.aten.convolution_backward.default(mul_606, div_8, primals_164, [0], [1, 1], [1, 1], [1, 1], False, [0, 0], 184, [True, True, False]);  mul_606 = div_8 = primals_164 = None
        getitem_152: "f32[2, 184, 14, 14]" = convolution_backward_20[0]
        getitem_153: "f32[184, 1, 3, 3]" = convolution_backward_20[1];  convolution_backward_20 = None
        sub_24: "f32[2, 184, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_24, getitem_49)
        mul_182: "f32[2, 184, 14, 14]" = torch.ops.aten.mul.Tensor(sub_24, rsqrt_24);  sub_24 = None
        unsqueeze_114: "f32[184, 1]" = torch.ops.aten.unsqueeze.default(primals_162, -1)
        unsqueeze_115: "f32[184, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_114, -1);  unsqueeze_114 = None
        mul_188: "f32[2, 184, 14, 14]" = torch.ops.aten.mul.Tensor(mul_182, unsqueeze_115);  mul_182 = unsqueeze_115 = None
        unsqueeze_116: "f32[184, 1]" = torch.ops.aten.unsqueeze.default(primals_163, -1);  primals_163 = None
        unsqueeze_117: "f32[184, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_116, -1);  unsqueeze_116 = None
        add_143: "f32[2, 184, 14, 14]" = torch.ops.aten.add.Tensor(mul_188, unsqueeze_117);  mul_188 = unsqueeze_117 = None
        le_20: "b8[2, 184, 14, 14]" = torch.ops.aten.le.Scalar(add_143, -3)
        lt_21: "b8[2, 184, 14, 14]" = torch.ops.aten.lt.Scalar(add_143, 3)
        div_51: "f32[2, 184, 14, 14]" = torch.ops.aten.div.Tensor(add_143, 3);  add_143 = None
        add_309: "f32[2, 184, 14, 14]" = torch.ops.aten.add.Tensor(div_51, 0.5);  div_51 = None
        mul_608: "f32[2, 184, 14, 14]" = torch.ops.aten.mul.Tensor(getitem_152, add_309);  add_309 = None
        where_40: "f32[2, 184, 14, 14]" = torch.ops.aten.where.self(lt_21, mul_608, getitem_152);  lt_21 = mul_608 = getitem_152 = None
        where_41: "f32[2, 184, 14, 14]" = torch.ops.aten.where.self(le_20, full_default, where_40);  le_20 = where_40 = None
        squeeze_72: "f32[184]" = torch.ops.aten.squeeze.dims(getitem_49, [0, 2, 3]);  getitem_49 = None
        unsqueeze_494: "f32[1, 184]" = torch.ops.aten.unsqueeze.default(squeeze_72, 0);  squeeze_72 = None
        unsqueeze_495: "f32[1, 184, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_494, 2);  unsqueeze_494 = None
        unsqueeze_496: "f32[1, 184, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_495, 3);  unsqueeze_495 = None
        sum_96: "f32[184]" = torch.ops.aten.sum.dim_IntList(where_41, [0, 2, 3])
        sub_130: "f32[2, 184, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_24, unsqueeze_496);  convolution_24 = unsqueeze_496 = None
        mul_609: "f32[2, 184, 14, 14]" = torch.ops.aten.mul.Tensor(where_41, sub_130)
        sum_97: "f32[184]" = torch.ops.aten.sum.dim_IntList(mul_609, [0, 2, 3]);  mul_609 = None
        mul_610: "f32[184]" = torch.ops.aten.mul.Tensor(sum_96, 0.002551020408163265)
        unsqueeze_497: "f32[1, 184]" = torch.ops.aten.unsqueeze.default(mul_610, 0);  mul_610 = None
        unsqueeze_498: "f32[1, 184, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_497, 2);  unsqueeze_497 = None
        unsqueeze_499: "f32[1, 184, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_498, 3);  unsqueeze_498 = None
        mul_611: "f32[184]" = torch.ops.aten.mul.Tensor(sum_97, 0.002551020408163265)
        squeeze_73: "f32[184]" = torch.ops.aten.squeeze.dims(rsqrt_24, [0, 2, 3]);  rsqrt_24 = None
        mul_612: "f32[184]" = torch.ops.aten.mul.Tensor(squeeze_73, squeeze_73)
        mul_613: "f32[184]" = torch.ops.aten.mul.Tensor(mul_611, mul_612);  mul_611 = mul_612 = None
        unsqueeze_500: "f32[1, 184]" = torch.ops.aten.unsqueeze.default(mul_613, 0);  mul_613 = None
        unsqueeze_501: "f32[1, 184, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_500, 2);  unsqueeze_500 = None
        unsqueeze_502: "f32[1, 184, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_501, 3);  unsqueeze_501 = None
        mul_614: "f32[184]" = torch.ops.aten.mul.Tensor(squeeze_73, primals_162);  primals_162 = None
        unsqueeze_503: "f32[1, 184]" = torch.ops.aten.unsqueeze.default(mul_614, 0);  mul_614 = None
        unsqueeze_504: "f32[1, 184, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_503, 2);  unsqueeze_503 = None
        unsqueeze_505: "f32[1, 184, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_504, 3);  unsqueeze_504 = None
        mul_615: "f32[2, 184, 14, 14]" = torch.ops.aten.mul.Tensor(sub_130, unsqueeze_502);  sub_130 = unsqueeze_502 = None
        sub_132: "f32[2, 184, 14, 14]" = torch.ops.aten.sub.Tensor(where_41, mul_615);  where_41 = mul_615 = None
        sub_133: "f32[2, 184, 14, 14]" = torch.ops.aten.sub.Tensor(sub_132, unsqueeze_499);  sub_132 = unsqueeze_499 = None
        mul_616: "f32[2, 184, 14, 14]" = torch.ops.aten.mul.Tensor(sub_133, unsqueeze_505);  sub_133 = unsqueeze_505 = None
        mul_617: "f32[184]" = torch.ops.aten.mul.Tensor(sum_97, squeeze_73);  sum_97 = squeeze_73 = None
        convolution_backward_21 = torch.ops.aten.convolution_backward.default(mul_616, add_138, primals_158, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_616 = add_138 = primals_158 = None
        getitem_155: "f32[2, 80, 14, 14]" = convolution_backward_21[0]
        getitem_156: "f32[184, 80, 1, 1]" = convolution_backward_21[1];  convolution_backward_21 = None
        add_310: "f32[2, 80, 14, 14]" = torch.ops.aten.add.Tensor(add_307, getitem_155);  add_307 = getitem_155 = None
        sum_98: "f32[80]" = torch.ops.aten.sum.dim_IntList(add_310, [0, 2, 3])
        sub_134: "f32[2, 80, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_23, unsqueeze_508);  convolution_23 = unsqueeze_508 = None
        mul_618: "f32[2, 80, 14, 14]" = torch.ops.aten.mul.Tensor(add_310, sub_134)
        sum_99: "f32[80]" = torch.ops.aten.sum.dim_IntList(mul_618, [0, 2, 3]);  mul_618 = None
        mul_619: "f32[80]" = torch.ops.aten.mul.Tensor(sum_98, 0.002551020408163265)
        unsqueeze_509: "f32[1, 80]" = torch.ops.aten.unsqueeze.default(mul_619, 0);  mul_619 = None
        unsqueeze_510: "f32[1, 80, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_509, 2);  unsqueeze_509 = None
        unsqueeze_511: "f32[1, 80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_510, 3);  unsqueeze_510 = None
        mul_620: "f32[80]" = torch.ops.aten.mul.Tensor(sum_99, 0.002551020408163265)
        mul_621: "f32[80]" = torch.ops.aten.mul.Tensor(squeeze_70, squeeze_70)
        mul_622: "f32[80]" = torch.ops.aten.mul.Tensor(mul_620, mul_621);  mul_620 = mul_621 = None
        unsqueeze_512: "f32[1, 80]" = torch.ops.aten.unsqueeze.default(mul_622, 0);  mul_622 = None
        unsqueeze_513: "f32[1, 80, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_512, 2);  unsqueeze_512 = None
        unsqueeze_514: "f32[1, 80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_513, 3);  unsqueeze_513 = None
        mul_623: "f32[80]" = torch.ops.aten.mul.Tensor(squeeze_70, primals_156);  primals_156 = None
        unsqueeze_515: "f32[1, 80]" = torch.ops.aten.unsqueeze.default(mul_623, 0);  mul_623 = None
        unsqueeze_516: "f32[1, 80, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_515, 2);  unsqueeze_515 = None
        unsqueeze_517: "f32[1, 80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_516, 3);  unsqueeze_516 = None
        mul_624: "f32[2, 80, 14, 14]" = torch.ops.aten.mul.Tensor(sub_134, unsqueeze_514);  sub_134 = unsqueeze_514 = None
        sub_136: "f32[2, 80, 14, 14]" = torch.ops.aten.sub.Tensor(add_310, mul_624);  mul_624 = None
        sub_137: "f32[2, 80, 14, 14]" = torch.ops.aten.sub.Tensor(sub_136, unsqueeze_511);  sub_136 = unsqueeze_511 = None
        mul_625: "f32[2, 80, 14, 14]" = torch.ops.aten.mul.Tensor(sub_137, unsqueeze_517);  sub_137 = unsqueeze_517 = None
        mul_626: "f32[80]" = torch.ops.aten.mul.Tensor(sum_99, squeeze_70);  sum_99 = squeeze_70 = None
        convolution_backward_22 = torch.ops.aten.convolution_backward.default(mul_625, div_7, primals_152, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_625 = div_7 = primals_152 = None
        getitem_158: "f32[2, 200, 14, 14]" = convolution_backward_22[0]
        getitem_159: "f32[80, 200, 1, 1]" = convolution_backward_22[1];  convolution_backward_22 = None
        sub_22: "f32[2, 200, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_22, getitem_45)
        mul_167: "f32[2, 200, 14, 14]" = torch.ops.aten.mul.Tensor(sub_22, rsqrt_22);  sub_22 = None
        unsqueeze_106: "f32[200, 1]" = torch.ops.aten.unsqueeze.default(primals_150, -1)
        unsqueeze_107: "f32[200, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_106, -1);  unsqueeze_106 = None
        mul_173: "f32[2, 200, 14, 14]" = torch.ops.aten.mul.Tensor(mul_167, unsqueeze_107);  mul_167 = unsqueeze_107 = None
        unsqueeze_108: "f32[200, 1]" = torch.ops.aten.unsqueeze.default(primals_151, -1);  primals_151 = None
        unsqueeze_109: "f32[200, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_108, -1);  unsqueeze_108 = None
        add_131: "f32[2, 200, 14, 14]" = torch.ops.aten.add.Tensor(mul_173, unsqueeze_109);  mul_173 = unsqueeze_109 = None
        le_21: "b8[2, 200, 14, 14]" = torch.ops.aten.le.Scalar(add_131, -3)
        lt_22: "b8[2, 200, 14, 14]" = torch.ops.aten.lt.Scalar(add_131, 3)
        div_52: "f32[2, 200, 14, 14]" = torch.ops.aten.div.Tensor(add_131, 3);  add_131 = None
        add_311: "f32[2, 200, 14, 14]" = torch.ops.aten.add.Tensor(div_52, 0.5);  div_52 = None
        mul_627: "f32[2, 200, 14, 14]" = torch.ops.aten.mul.Tensor(getitem_158, add_311);  add_311 = None
        where_42: "f32[2, 200, 14, 14]" = torch.ops.aten.where.self(lt_22, mul_627, getitem_158);  lt_22 = mul_627 = getitem_158 = None
        where_43: "f32[2, 200, 14, 14]" = torch.ops.aten.where.self(le_21, full_default, where_42);  le_21 = where_42 = None
        squeeze_66: "f32[200]" = torch.ops.aten.squeeze.dims(getitem_45, [0, 2, 3]);  getitem_45 = None
        unsqueeze_518: "f32[1, 200]" = torch.ops.aten.unsqueeze.default(squeeze_66, 0);  squeeze_66 = None
        unsqueeze_519: "f32[1, 200, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_518, 2);  unsqueeze_518 = None
        unsqueeze_520: "f32[1, 200, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_519, 3);  unsqueeze_519 = None
        sum_100: "f32[200]" = torch.ops.aten.sum.dim_IntList(where_43, [0, 2, 3])
        sub_138: "f32[2, 200, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_22, unsqueeze_520);  convolution_22 = unsqueeze_520 = None
        mul_628: "f32[2, 200, 14, 14]" = torch.ops.aten.mul.Tensor(where_43, sub_138)
        sum_101: "f32[200]" = torch.ops.aten.sum.dim_IntList(mul_628, [0, 2, 3]);  mul_628 = None
        mul_629: "f32[200]" = torch.ops.aten.mul.Tensor(sum_100, 0.002551020408163265)
        unsqueeze_521: "f32[1, 200]" = torch.ops.aten.unsqueeze.default(mul_629, 0);  mul_629 = None
        unsqueeze_522: "f32[1, 200, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_521, 2);  unsqueeze_521 = None
        unsqueeze_523: "f32[1, 200, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_522, 3);  unsqueeze_522 = None
        mul_630: "f32[200]" = torch.ops.aten.mul.Tensor(sum_101, 0.002551020408163265)
        squeeze_67: "f32[200]" = torch.ops.aten.squeeze.dims(rsqrt_22, [0, 2, 3]);  rsqrt_22 = None
        mul_631: "f32[200]" = torch.ops.aten.mul.Tensor(squeeze_67, squeeze_67)
        mul_632: "f32[200]" = torch.ops.aten.mul.Tensor(mul_630, mul_631);  mul_630 = mul_631 = None
        unsqueeze_524: "f32[1, 200]" = torch.ops.aten.unsqueeze.default(mul_632, 0);  mul_632 = None
        unsqueeze_525: "f32[1, 200, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_524, 2);  unsqueeze_524 = None
        unsqueeze_526: "f32[1, 200, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_525, 3);  unsqueeze_525 = None
        mul_633: "f32[200]" = torch.ops.aten.mul.Tensor(squeeze_67, primals_150);  primals_150 = None
        unsqueeze_527: "f32[1, 200]" = torch.ops.aten.unsqueeze.default(mul_633, 0);  mul_633 = None
        unsqueeze_528: "f32[1, 200, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_527, 2);  unsqueeze_527 = None
        unsqueeze_529: "f32[1, 200, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_528, 3);  unsqueeze_528 = None
        mul_634: "f32[2, 200, 14, 14]" = torch.ops.aten.mul.Tensor(sub_138, unsqueeze_526);  sub_138 = unsqueeze_526 = None
        sub_140: "f32[2, 200, 14, 14]" = torch.ops.aten.sub.Tensor(where_43, mul_634);  where_43 = mul_634 = None
        sub_141: "f32[2, 200, 14, 14]" = torch.ops.aten.sub.Tensor(sub_140, unsqueeze_523);  sub_140 = unsqueeze_523 = None
        mul_635: "f32[2, 200, 14, 14]" = torch.ops.aten.mul.Tensor(sub_141, unsqueeze_529);  sub_141 = unsqueeze_529 = None
        mul_636: "f32[200]" = torch.ops.aten.mul.Tensor(sum_101, squeeze_67);  sum_101 = squeeze_67 = None
        convolution_backward_23 = torch.ops.aten.convolution_backward.default(mul_635, div_6, primals_146, [0], [1, 1], [1, 1], [1, 1], False, [0, 0], 200, [True, True, False]);  mul_635 = div_6 = primals_146 = None
        getitem_161: "f32[2, 200, 14, 14]" = convolution_backward_23[0]
        getitem_162: "f32[200, 1, 3, 3]" = convolution_backward_23[1];  convolution_backward_23 = None
        sub_21: "f32[2, 200, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_21, getitem_43)
        mul_159: "f32[2, 200, 14, 14]" = torch.ops.aten.mul.Tensor(sub_21, rsqrt_21);  sub_21 = None
        unsqueeze_102: "f32[200, 1]" = torch.ops.aten.unsqueeze.default(primals_144, -1)
        unsqueeze_103: "f32[200, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_102, -1);  unsqueeze_102 = None
        mul_165: "f32[2, 200, 14, 14]" = torch.ops.aten.mul.Tensor(mul_159, unsqueeze_103);  mul_159 = unsqueeze_103 = None
        unsqueeze_104: "f32[200, 1]" = torch.ops.aten.unsqueeze.default(primals_145, -1);  primals_145 = None
        unsqueeze_105: "f32[200, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_104, -1);  unsqueeze_104 = None
        add_125: "f32[2, 200, 14, 14]" = torch.ops.aten.add.Tensor(mul_165, unsqueeze_105);  mul_165 = unsqueeze_105 = None
        le_22: "b8[2, 200, 14, 14]" = torch.ops.aten.le.Scalar(add_125, -3)
        lt_23: "b8[2, 200, 14, 14]" = torch.ops.aten.lt.Scalar(add_125, 3)
        div_53: "f32[2, 200, 14, 14]" = torch.ops.aten.div.Tensor(add_125, 3);  add_125 = None
        add_312: "f32[2, 200, 14, 14]" = torch.ops.aten.add.Tensor(div_53, 0.5);  div_53 = None
        mul_637: "f32[2, 200, 14, 14]" = torch.ops.aten.mul.Tensor(getitem_161, add_312);  add_312 = None
        where_44: "f32[2, 200, 14, 14]" = torch.ops.aten.where.self(lt_23, mul_637, getitem_161);  lt_23 = mul_637 = getitem_161 = None
        where_45: "f32[2, 200, 14, 14]" = torch.ops.aten.where.self(le_22, full_default, where_44);  le_22 = where_44 = None
        squeeze_63: "f32[200]" = torch.ops.aten.squeeze.dims(getitem_43, [0, 2, 3]);  getitem_43 = None
        unsqueeze_530: "f32[1, 200]" = torch.ops.aten.unsqueeze.default(squeeze_63, 0);  squeeze_63 = None
        unsqueeze_531: "f32[1, 200, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_530, 2);  unsqueeze_530 = None
        unsqueeze_532: "f32[1, 200, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_531, 3);  unsqueeze_531 = None
        sum_102: "f32[200]" = torch.ops.aten.sum.dim_IntList(where_45, [0, 2, 3])
        sub_142: "f32[2, 200, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_21, unsqueeze_532);  convolution_21 = unsqueeze_532 = None
        mul_638: "f32[2, 200, 14, 14]" = torch.ops.aten.mul.Tensor(where_45, sub_142)
        sum_103: "f32[200]" = torch.ops.aten.sum.dim_IntList(mul_638, [0, 2, 3]);  mul_638 = None
        mul_639: "f32[200]" = torch.ops.aten.mul.Tensor(sum_102, 0.002551020408163265)
        unsqueeze_533: "f32[1, 200]" = torch.ops.aten.unsqueeze.default(mul_639, 0);  mul_639 = None
        unsqueeze_534: "f32[1, 200, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_533, 2);  unsqueeze_533 = None
        unsqueeze_535: "f32[1, 200, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_534, 3);  unsqueeze_534 = None
        mul_640: "f32[200]" = torch.ops.aten.mul.Tensor(sum_103, 0.002551020408163265)
        squeeze_64: "f32[200]" = torch.ops.aten.squeeze.dims(rsqrt_21, [0, 2, 3]);  rsqrt_21 = None
        mul_641: "f32[200]" = torch.ops.aten.mul.Tensor(squeeze_64, squeeze_64)
        mul_642: "f32[200]" = torch.ops.aten.mul.Tensor(mul_640, mul_641);  mul_640 = mul_641 = None
        unsqueeze_536: "f32[1, 200]" = torch.ops.aten.unsqueeze.default(mul_642, 0);  mul_642 = None
        unsqueeze_537: "f32[1, 200, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_536, 2);  unsqueeze_536 = None
        unsqueeze_538: "f32[1, 200, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_537, 3);  unsqueeze_537 = None
        mul_643: "f32[200]" = torch.ops.aten.mul.Tensor(squeeze_64, primals_144);  primals_144 = None
        unsqueeze_539: "f32[1, 200]" = torch.ops.aten.unsqueeze.default(mul_643, 0);  mul_643 = None
        unsqueeze_540: "f32[1, 200, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_539, 2);  unsqueeze_539 = None
        unsqueeze_541: "f32[1, 200, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_540, 3);  unsqueeze_540 = None
        mul_644: "f32[2, 200, 14, 14]" = torch.ops.aten.mul.Tensor(sub_142, unsqueeze_538);  sub_142 = unsqueeze_538 = None
        sub_144: "f32[2, 200, 14, 14]" = torch.ops.aten.sub.Tensor(where_45, mul_644);  where_45 = mul_644 = None
        sub_145: "f32[2, 200, 14, 14]" = torch.ops.aten.sub.Tensor(sub_144, unsqueeze_535);  sub_144 = unsqueeze_535 = None
        mul_645: "f32[2, 200, 14, 14]" = torch.ops.aten.mul.Tensor(sub_145, unsqueeze_541);  sub_145 = unsqueeze_541 = None
        mul_646: "f32[200]" = torch.ops.aten.mul.Tensor(sum_103, squeeze_64);  sum_103 = squeeze_64 = None
        convolution_backward_24 = torch.ops.aten.convolution_backward.default(mul_645, add_120, primals_140, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_645 = add_120 = primals_140 = None
        getitem_164: "f32[2, 80, 14, 14]" = convolution_backward_24[0]
        getitem_165: "f32[200, 80, 1, 1]" = convolution_backward_24[1];  convolution_backward_24 = None
        add_313: "f32[2, 80, 14, 14]" = torch.ops.aten.add.Tensor(add_310, getitem_164);  add_310 = getitem_164 = None
        sum_104: "f32[80]" = torch.ops.aten.sum.dim_IntList(add_313, [0, 2, 3])
        sub_146: "f32[2, 80, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_20, unsqueeze_544);  convolution_20 = unsqueeze_544 = None
        mul_647: "f32[2, 80, 14, 14]" = torch.ops.aten.mul.Tensor(add_313, sub_146)
        sum_105: "f32[80]" = torch.ops.aten.sum.dim_IntList(mul_647, [0, 2, 3]);  mul_647 = None
        mul_648: "f32[80]" = torch.ops.aten.mul.Tensor(sum_104, 0.002551020408163265)
        unsqueeze_545: "f32[1, 80]" = torch.ops.aten.unsqueeze.default(mul_648, 0);  mul_648 = None
        unsqueeze_546: "f32[1, 80, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_545, 2);  unsqueeze_545 = None
        unsqueeze_547: "f32[1, 80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_546, 3);  unsqueeze_546 = None
        mul_649: "f32[80]" = torch.ops.aten.mul.Tensor(sum_105, 0.002551020408163265)
        mul_650: "f32[80]" = torch.ops.aten.mul.Tensor(squeeze_61, squeeze_61)
        mul_651: "f32[80]" = torch.ops.aten.mul.Tensor(mul_649, mul_650);  mul_649 = mul_650 = None
        unsqueeze_548: "f32[1, 80]" = torch.ops.aten.unsqueeze.default(mul_651, 0);  mul_651 = None
        unsqueeze_549: "f32[1, 80, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_548, 2);  unsqueeze_548 = None
        unsqueeze_550: "f32[1, 80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_549, 3);  unsqueeze_549 = None
        mul_652: "f32[80]" = torch.ops.aten.mul.Tensor(squeeze_61, primals_138);  primals_138 = None
        unsqueeze_551: "f32[1, 80]" = torch.ops.aten.unsqueeze.default(mul_652, 0);  mul_652 = None
        unsqueeze_552: "f32[1, 80, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_551, 2);  unsqueeze_551 = None
        unsqueeze_553: "f32[1, 80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_552, 3);  unsqueeze_552 = None
        mul_653: "f32[2, 80, 14, 14]" = torch.ops.aten.mul.Tensor(sub_146, unsqueeze_550);  sub_146 = unsqueeze_550 = None
        sub_148: "f32[2, 80, 14, 14]" = torch.ops.aten.sub.Tensor(add_313, mul_653);  add_313 = mul_653 = None
        sub_149: "f32[2, 80, 14, 14]" = torch.ops.aten.sub.Tensor(sub_148, unsqueeze_547);  sub_148 = unsqueeze_547 = None
        mul_654: "f32[2, 80, 14, 14]" = torch.ops.aten.mul.Tensor(sub_149, unsqueeze_553);  sub_149 = unsqueeze_553 = None
        mul_655: "f32[80]" = torch.ops.aten.mul.Tensor(sum_105, squeeze_61);  sum_105 = squeeze_61 = None
        convolution_backward_25 = torch.ops.aten.convolution_backward.default(mul_654, div_5, primals_134, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_654 = div_5 = primals_134 = None
        getitem_167: "f32[2, 240, 14, 14]" = convolution_backward_25[0]
        getitem_168: "f32[80, 240, 1, 1]" = convolution_backward_25[1];  convolution_backward_25 = None
        sub_19: "f32[2, 240, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_19, getitem_39)
        mul_144: "f32[2, 240, 14, 14]" = torch.ops.aten.mul.Tensor(sub_19, rsqrt_19);  sub_19 = None
        unsqueeze_94: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(primals_132, -1)
        unsqueeze_95: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_94, -1);  unsqueeze_94 = None
        mul_150: "f32[2, 240, 14, 14]" = torch.ops.aten.mul.Tensor(mul_144, unsqueeze_95);  mul_144 = unsqueeze_95 = None
        unsqueeze_96: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(primals_133, -1);  primals_133 = None
        unsqueeze_97: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_96, -1);  unsqueeze_96 = None
        add_114: "f32[2, 240, 14, 14]" = torch.ops.aten.add.Tensor(mul_150, unsqueeze_97);  mul_150 = unsqueeze_97 = None
        le_23: "b8[2, 240, 14, 14]" = torch.ops.aten.le.Scalar(add_114, -3)
        lt_24: "b8[2, 240, 14, 14]" = torch.ops.aten.lt.Scalar(add_114, 3)
        div_54: "f32[2, 240, 14, 14]" = torch.ops.aten.div.Tensor(add_114, 3);  add_114 = None
        add_314: "f32[2, 240, 14, 14]" = torch.ops.aten.add.Tensor(div_54, 0.5);  div_54 = None
        mul_656: "f32[2, 240, 14, 14]" = torch.ops.aten.mul.Tensor(getitem_167, add_314);  add_314 = None
        where_46: "f32[2, 240, 14, 14]" = torch.ops.aten.where.self(lt_24, mul_656, getitem_167);  lt_24 = mul_656 = getitem_167 = None
        where_47: "f32[2, 240, 14, 14]" = torch.ops.aten.where.self(le_23, full_default, where_46);  le_23 = where_46 = None
        squeeze_57: "f32[240]" = torch.ops.aten.squeeze.dims(getitem_39, [0, 2, 3]);  getitem_39 = None
        unsqueeze_554: "f32[1, 240]" = torch.ops.aten.unsqueeze.default(squeeze_57, 0);  squeeze_57 = None
        unsqueeze_555: "f32[1, 240, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_554, 2);  unsqueeze_554 = None
        unsqueeze_556: "f32[1, 240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_555, 3);  unsqueeze_555 = None
        sum_106: "f32[240]" = torch.ops.aten.sum.dim_IntList(where_47, [0, 2, 3])
        sub_150: "f32[2, 240, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_19, unsqueeze_556);  convolution_19 = unsqueeze_556 = None
        mul_657: "f32[2, 240, 14, 14]" = torch.ops.aten.mul.Tensor(where_47, sub_150)
        sum_107: "f32[240]" = torch.ops.aten.sum.dim_IntList(mul_657, [0, 2, 3]);  mul_657 = None
        mul_658: "f32[240]" = torch.ops.aten.mul.Tensor(sum_106, 0.002551020408163265)
        unsqueeze_557: "f32[1, 240]" = torch.ops.aten.unsqueeze.default(mul_658, 0);  mul_658 = None
        unsqueeze_558: "f32[1, 240, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_557, 2);  unsqueeze_557 = None
        unsqueeze_559: "f32[1, 240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_558, 3);  unsqueeze_558 = None
        mul_659: "f32[240]" = torch.ops.aten.mul.Tensor(sum_107, 0.002551020408163265)
        squeeze_58: "f32[240]" = torch.ops.aten.squeeze.dims(rsqrt_19, [0, 2, 3]);  rsqrt_19 = None
        mul_660: "f32[240]" = torch.ops.aten.mul.Tensor(squeeze_58, squeeze_58)
        mul_661: "f32[240]" = torch.ops.aten.mul.Tensor(mul_659, mul_660);  mul_659 = mul_660 = None
        unsqueeze_560: "f32[1, 240]" = torch.ops.aten.unsqueeze.default(mul_661, 0);  mul_661 = None
        unsqueeze_561: "f32[1, 240, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_560, 2);  unsqueeze_560 = None
        unsqueeze_562: "f32[1, 240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_561, 3);  unsqueeze_561 = None
        mul_662: "f32[240]" = torch.ops.aten.mul.Tensor(squeeze_58, primals_132);  primals_132 = None
        unsqueeze_563: "f32[1, 240]" = torch.ops.aten.unsqueeze.default(mul_662, 0);  mul_662 = None
        unsqueeze_564: "f32[1, 240, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_563, 2);  unsqueeze_563 = None
        unsqueeze_565: "f32[1, 240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_564, 3);  unsqueeze_564 = None
        mul_663: "f32[2, 240, 14, 14]" = torch.ops.aten.mul.Tensor(sub_150, unsqueeze_562);  sub_150 = unsqueeze_562 = None
        sub_152: "f32[2, 240, 14, 14]" = torch.ops.aten.sub.Tensor(where_47, mul_663);  where_47 = mul_663 = None
        sub_153: "f32[2, 240, 14, 14]" = torch.ops.aten.sub.Tensor(sub_152, unsqueeze_559);  sub_152 = unsqueeze_559 = None
        mul_664: "f32[2, 240, 14, 14]" = torch.ops.aten.mul.Tensor(sub_153, unsqueeze_565);  sub_153 = unsqueeze_565 = None
        mul_665: "f32[240]" = torch.ops.aten.mul.Tensor(sum_107, squeeze_58);  sum_107 = squeeze_58 = None
        convolution_backward_26 = torch.ops.aten.convolution_backward.default(mul_664, div_4, primals_128, [0], [2, 2], [1, 1], [1, 1], False, [0, 0], 240, [True, True, False]);  mul_664 = div_4 = primals_128 = None
        getitem_170: "f32[2, 240, 28, 28]" = convolution_backward_26[0]
        getitem_171: "f32[240, 1, 3, 3]" = convolution_backward_26[1];  convolution_backward_26 = None
        sub_18: "f32[2, 240, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_18, getitem_37)
        mul_136: "f32[2, 240, 28, 28]" = torch.ops.aten.mul.Tensor(sub_18, rsqrt_18);  sub_18 = None
        unsqueeze_90: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(primals_126, -1)
        unsqueeze_91: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_90, -1);  unsqueeze_90 = None
        mul_142: "f32[2, 240, 28, 28]" = torch.ops.aten.mul.Tensor(mul_136, unsqueeze_91);  mul_136 = unsqueeze_91 = None
        unsqueeze_92: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(primals_127, -1);  primals_127 = None
        unsqueeze_93: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_92, -1);  unsqueeze_92 = None
        add_108: "f32[2, 240, 28, 28]" = torch.ops.aten.add.Tensor(mul_142, unsqueeze_93);  mul_142 = unsqueeze_93 = None
        le_24: "b8[2, 240, 28, 28]" = torch.ops.aten.le.Scalar(add_108, -3)
        lt_25: "b8[2, 240, 28, 28]" = torch.ops.aten.lt.Scalar(add_108, 3)
        div_55: "f32[2, 240, 28, 28]" = torch.ops.aten.div.Tensor(add_108, 3);  add_108 = None
        add_315: "f32[2, 240, 28, 28]" = torch.ops.aten.add.Tensor(div_55, 0.5);  div_55 = None
        mul_666: "f32[2, 240, 28, 28]" = torch.ops.aten.mul.Tensor(getitem_170, add_315);  add_315 = None
        where_48: "f32[2, 240, 28, 28]" = torch.ops.aten.where.self(lt_25, mul_666, getitem_170);  lt_25 = mul_666 = getitem_170 = None
        where_49: "f32[2, 240, 28, 28]" = torch.ops.aten.where.self(le_24, full_default, where_48);  le_24 = where_48 = None
        squeeze_54: "f32[240]" = torch.ops.aten.squeeze.dims(getitem_37, [0, 2, 3]);  getitem_37 = None
        unsqueeze_566: "f32[1, 240]" = torch.ops.aten.unsqueeze.default(squeeze_54, 0);  squeeze_54 = None
        unsqueeze_567: "f32[1, 240, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_566, 2);  unsqueeze_566 = None
        unsqueeze_568: "f32[1, 240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_567, 3);  unsqueeze_567 = None
        sum_108: "f32[240]" = torch.ops.aten.sum.dim_IntList(where_49, [0, 2, 3])
        sub_154: "f32[2, 240, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_18, unsqueeze_568);  convolution_18 = unsqueeze_568 = None
        mul_667: "f32[2, 240, 28, 28]" = torch.ops.aten.mul.Tensor(where_49, sub_154)
        sum_109: "f32[240]" = torch.ops.aten.sum.dim_IntList(mul_667, [0, 2, 3]);  mul_667 = None
        mul_668: "f32[240]" = torch.ops.aten.mul.Tensor(sum_108, 0.0006377551020408163)
        unsqueeze_569: "f32[1, 240]" = torch.ops.aten.unsqueeze.default(mul_668, 0);  mul_668 = None
        unsqueeze_570: "f32[1, 240, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_569, 2);  unsqueeze_569 = None
        unsqueeze_571: "f32[1, 240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_570, 3);  unsqueeze_570 = None
        mul_669: "f32[240]" = torch.ops.aten.mul.Tensor(sum_109, 0.0006377551020408163)
        squeeze_55: "f32[240]" = torch.ops.aten.squeeze.dims(rsqrt_18, [0, 2, 3]);  rsqrt_18 = None
        mul_670: "f32[240]" = torch.ops.aten.mul.Tensor(squeeze_55, squeeze_55)
        mul_671: "f32[240]" = torch.ops.aten.mul.Tensor(mul_669, mul_670);  mul_669 = mul_670 = None
        unsqueeze_572: "f32[1, 240]" = torch.ops.aten.unsqueeze.default(mul_671, 0);  mul_671 = None
        unsqueeze_573: "f32[1, 240, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_572, 2);  unsqueeze_572 = None
        unsqueeze_574: "f32[1, 240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_573, 3);  unsqueeze_573 = None
        mul_672: "f32[240]" = torch.ops.aten.mul.Tensor(squeeze_55, primals_126);  primals_126 = None
        unsqueeze_575: "f32[1, 240]" = torch.ops.aten.unsqueeze.default(mul_672, 0);  mul_672 = None
        unsqueeze_576: "f32[1, 240, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_575, 2);  unsqueeze_575 = None
        unsqueeze_577: "f32[1, 240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_576, 3);  unsqueeze_576 = None
        mul_673: "f32[2, 240, 28, 28]" = torch.ops.aten.mul.Tensor(sub_154, unsqueeze_574);  sub_154 = unsqueeze_574 = None
        sub_156: "f32[2, 240, 28, 28]" = torch.ops.aten.sub.Tensor(where_49, mul_673);  where_49 = mul_673 = None
        sub_157: "f32[2, 240, 28, 28]" = torch.ops.aten.sub.Tensor(sub_156, unsqueeze_571);  sub_156 = unsqueeze_571 = None
        mul_674: "f32[2, 240, 28, 28]" = torch.ops.aten.mul.Tensor(sub_157, unsqueeze_577);  sub_157 = unsqueeze_577 = None
        mul_675: "f32[240]" = torch.ops.aten.mul.Tensor(sum_109, squeeze_55);  sum_109 = squeeze_55 = None
        convolution_backward_27 = torch.ops.aten.convolution_backward.default(mul_674, add_103, primals_122, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_674 = add_103 = primals_122 = None
        getitem_173: "f32[2, 40, 28, 28]" = convolution_backward_27[0]
        getitem_174: "f32[240, 40, 1, 1]" = convolution_backward_27[1];  convolution_backward_27 = None
        sum_110: "f32[40]" = torch.ops.aten.sum.dim_IntList(getitem_173, [0, 2, 3])
        sub_158: "f32[2, 40, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_17, unsqueeze_580);  convolution_17 = unsqueeze_580 = None
        mul_676: "f32[2, 40, 28, 28]" = torch.ops.aten.mul.Tensor(getitem_173, sub_158)
        sum_111: "f32[40]" = torch.ops.aten.sum.dim_IntList(mul_676, [0, 2, 3]);  mul_676 = None
        mul_677: "f32[40]" = torch.ops.aten.mul.Tensor(sum_110, 0.0006377551020408163)
        unsqueeze_581: "f32[1, 40]" = torch.ops.aten.unsqueeze.default(mul_677, 0);  mul_677 = None
        unsqueeze_582: "f32[1, 40, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_581, 2);  unsqueeze_581 = None
        unsqueeze_583: "f32[1, 40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_582, 3);  unsqueeze_582 = None
        mul_678: "f32[40]" = torch.ops.aten.mul.Tensor(sum_111, 0.0006377551020408163)
        mul_679: "f32[40]" = torch.ops.aten.mul.Tensor(squeeze_52, squeeze_52)
        mul_680: "f32[40]" = torch.ops.aten.mul.Tensor(mul_678, mul_679);  mul_678 = mul_679 = None
        unsqueeze_584: "f32[1, 40]" = torch.ops.aten.unsqueeze.default(mul_680, 0);  mul_680 = None
        unsqueeze_585: "f32[1, 40, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_584, 2);  unsqueeze_584 = None
        unsqueeze_586: "f32[1, 40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_585, 3);  unsqueeze_585 = None
        mul_681: "f32[40]" = torch.ops.aten.mul.Tensor(squeeze_52, primals_120);  primals_120 = None
        unsqueeze_587: "f32[1, 40]" = torch.ops.aten.unsqueeze.default(mul_681, 0);  mul_681 = None
        unsqueeze_588: "f32[1, 40, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_587, 2);  unsqueeze_587 = None
        unsqueeze_589: "f32[1, 40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_588, 3);  unsqueeze_588 = None
        mul_682: "f32[2, 40, 28, 28]" = torch.ops.aten.mul.Tensor(sub_158, unsqueeze_586);  sub_158 = unsqueeze_586 = None
        sub_160: "f32[2, 40, 28, 28]" = torch.ops.aten.sub.Tensor(getitem_173, mul_682);  mul_682 = None
        sub_161: "f32[2, 40, 28, 28]" = torch.ops.aten.sub.Tensor(sub_160, unsqueeze_583);  sub_160 = unsqueeze_583 = None
        mul_683: "f32[2, 40, 28, 28]" = torch.ops.aten.mul.Tensor(sub_161, unsqueeze_589);  sub_161 = unsqueeze_589 = None
        mul_684: "f32[40]" = torch.ops.aten.mul.Tensor(sum_111, squeeze_52);  sum_111 = squeeze_52 = None
        convolution_backward_28 = torch.ops.aten.convolution_backward.default(mul_683, mul_128, primals_116, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_683 = mul_128 = primals_116 = None
        getitem_176: "f32[2, 120, 28, 28]" = convolution_backward_28[0]
        getitem_177: "f32[40, 120, 1, 1]" = convolution_backward_28[1];  convolution_backward_28 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        add_97: "f32[2, 120, 1, 1]" = torch.ops.aten.add.Tensor(unsqueeze_85, 3)
        clamp_min_3: "f32[2, 120, 1, 1]" = torch.ops.aten.clamp_min.default(add_97, 0);  add_97 = None
        clamp_max_3: "f32[2, 120, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_3, 6);  clamp_min_3 = None
        div_3: "f32[2, 120, 1, 1]" = torch.ops.aten.div.Tensor(clamp_max_3, 6);  clamp_max_3 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_685: "f32[2, 120, 28, 28]" = torch.ops.aten.mul.Tensor(getitem_176, div_3);  div_3 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        sub_16: "f32[2, 120, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_16, getitem_33)
        mul_119: "f32[2, 120, 28, 28]" = torch.ops.aten.mul.Tensor(sub_16, rsqrt_16);  sub_16 = None
        unsqueeze_76: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(primals_110, -1)
        unsqueeze_77: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_76, -1);  unsqueeze_76 = None
        mul_125: "f32[2, 120, 28, 28]" = torch.ops.aten.mul.Tensor(mul_119, unsqueeze_77);  mul_119 = unsqueeze_77 = None
        unsqueeze_78: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(primals_111, -1);  primals_111 = None
        unsqueeze_79: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_78, -1);  unsqueeze_78 = None
        add_94: "f32[2, 120, 28, 28]" = torch.ops.aten.add.Tensor(mul_125, unsqueeze_79);  mul_125 = unsqueeze_79 = None
        relu_12: "f32[2, 120, 28, 28]" = torch.ops.aten.relu.default(add_94);  add_94 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_686: "f32[2, 120, 28, 28]" = torch.ops.aten.mul.Tensor(getitem_176, relu_12);  getitem_176 = None
        sum_112: "f32[2, 120, 1, 1]" = torch.ops.aten.sum.dim_IntList(mul_686, [2, 3], True);  mul_686 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        gt_5: "b8[2, 120, 1, 1]" = torch.ops.aten.gt.Scalar(unsqueeze_85, -3.0)
        lt_26: "b8[2, 120, 1, 1]" = torch.ops.aten.lt.Scalar(unsqueeze_85, 3.0);  unsqueeze_85 = None
        bitwise_and_5: "b8[2, 120, 1, 1]" = torch.ops.aten.bitwise_and.Tensor(gt_5, lt_26);  gt_5 = lt_26 = None
        mul_687: "f32[2, 120, 1, 1]" = torch.ops.aten.mul.Tensor(sum_112, 0.16666666666666666);  sum_112 = None
        where_50: "f32[2, 120, 1, 1]" = torch.ops.aten.where.self(bitwise_and_5, mul_687, full_default);  bitwise_and_5 = mul_687 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:79 in channel_sum, code: return y[:,:,None,None]
        squeeze_168: "f32[2, 120, 1]" = torch.ops.aten.squeeze.dim(where_50, 3);  where_50 = None
        squeeze_169: "f32[2, 120]" = torch.ops.aten.squeeze.dim(squeeze_168, 2);  squeeze_168 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:78 in channel_sum, code: if self.bias is not None:y=y+self.bias
        sum_113: "f32[1, 120]" = torch.ops.aten.sum.dim_IntList(squeeze_169, [0], True)
        view_76: "f32[120]" = torch.ops.aten.reshape.default(sum_113, [120]);  sum_113 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:77 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_590: "f32[2, 120, 1]" = torch.ops.aten.unsqueeze.default(squeeze_169, -1);  squeeze_169 = None
        expand_16: "f32[2, 120, 32]" = torch.ops.aten.expand.default(unsqueeze_590, [2, 120, 32]);  unsqueeze_590 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:76 in channel_sum, code: v=x.flatten(1)
        view_10: "f32[2, 32]" = torch.ops.aten.reshape.default(relu_13, [2, 32])

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:77 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_83: "f32[2, 1, 32]" = torch.ops.aten.unsqueeze.default(view_10, 1);  view_10 = None
        mul_688: "f32[2, 120, 32]" = torch.ops.aten.mul.Tensor(expand_16, unsqueeze_83);  unsqueeze_83 = None
        view_11: "f32[120, 32]" = torch.ops.aten.reshape.default(primals_114, [120, 32]);  primals_114 = None
        mul_689: "f32[2, 120, 32]" = torch.ops.aten.mul.Tensor(expand_16, view_11);  expand_16 = view_11 = None
        sum_114: "f32[2, 1, 32]" = torch.ops.aten.sum.dim_IntList(mul_689, [1], True);  mul_689 = None
        sum_115: "f32[1, 120, 32]" = torch.ops.aten.sum.dim_IntList(mul_688, [0], True);  mul_688 = None
        view_77: "f32[120, 32]" = torch.ops.aten.reshape.default(sum_115, [120, 32]);  sum_115 = None
        view_78: "f32[120, 32, 1, 1]" = torch.ops.aten.reshape.default(view_77, [120, 32, 1, 1]);  view_77 = None
        squeeze_170: "f32[2, 32]" = torch.ops.aten.squeeze.dim(sum_114, 1);  sum_114 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:76 in channel_sum, code: v=x.flatten(1)
        view_79: "f32[2, 32, 1, 1]" = torch.ops.aten.reshape.default(squeeze_170, [2, 32, 1, 1]);  squeeze_170 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        le_25: "b8[2, 32, 1, 1]" = torch.ops.aten.le.Scalar(relu_13, 0);  relu_13 = None
        where_51: "f32[2, 32, 1, 1]" = torch.ops.aten.where.self(le_25, full_default, view_79);  le_25 = view_79 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:79 in channel_sum, code: return y[:,:,None,None]
        squeeze_171: "f32[2, 32, 1]" = torch.ops.aten.squeeze.dim(where_51, 3);  where_51 = None
        squeeze_172: "f32[2, 32]" = torch.ops.aten.squeeze.dim(squeeze_171, 2);  squeeze_171 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:78 in channel_sum, code: if self.bias is not None:y=y+self.bias
        sum_116: "f32[1, 32]" = torch.ops.aten.sum.dim_IntList(squeeze_172, [0], True)
        view_80: "f32[32]" = torch.ops.aten.reshape.default(sum_116, [32]);  sum_116 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:77 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_591: "f32[2, 32, 1]" = torch.ops.aten.unsqueeze.default(squeeze_172, -1);  squeeze_172 = None
        expand_17: "f32[2, 32, 120]" = torch.ops.aten.expand.default(unsqueeze_591, [2, 32, 120]);  unsqueeze_591 = None
        mul_690: "f32[2, 32, 120]" = torch.ops.aten.mul.Tensor(expand_17, unsqueeze_80);  unsqueeze_80 = None
        view_9: "f32[32, 120]" = torch.ops.aten.reshape.default(primals_112, [32, 120]);  primals_112 = None
        mul_691: "f32[2, 32, 120]" = torch.ops.aten.mul.Tensor(expand_17, view_9);  expand_17 = view_9 = None
        sum_117: "f32[2, 1, 120]" = torch.ops.aten.sum.dim_IntList(mul_691, [1], True);  mul_691 = None
        sum_118: "f32[1, 32, 120]" = torch.ops.aten.sum.dim_IntList(mul_690, [0], True);  mul_690 = None
        view_81: "f32[32, 120]" = torch.ops.aten.reshape.default(sum_118, [32, 120]);  sum_118 = None
        view_82: "f32[32, 120, 1, 1]" = torch.ops.aten.reshape.default(view_81, [32, 120, 1, 1]);  view_81 = None
        squeeze_173: "f32[2, 120]" = torch.ops.aten.squeeze.dim(sum_117, 1);  sum_117 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:76 in channel_sum, code: v=x.flatten(1)
        view_83: "f32[2, 120, 1, 1]" = torch.ops.aten.reshape.default(squeeze_173, [2, 120, 1, 1]);  squeeze_173 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        expand_18: "f32[2, 120, 28, 28]" = torch.ops.aten.expand.default(view_83, [2, 120, 28, 28]);  view_83 = None
        div_56: "f32[2, 120, 28, 28]" = torch.ops.aten.div.Scalar(expand_18, 784);  expand_18 = None
        add_316: "f32[2, 120, 28, 28]" = torch.ops.aten.add.Tensor(mul_685, div_56);  mul_685 = div_56 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        le_26: "b8[2, 120, 28, 28]" = torch.ops.aten.le.Scalar(relu_12, 0);  relu_12 = None
        where_52: "f32[2, 120, 28, 28]" = torch.ops.aten.where.self(le_26, full_default, add_316);  le_26 = add_316 = None
        squeeze_48: "f32[120]" = torch.ops.aten.squeeze.dims(getitem_33, [0, 2, 3]);  getitem_33 = None
        unsqueeze_592: "f32[1, 120]" = torch.ops.aten.unsqueeze.default(squeeze_48, 0);  squeeze_48 = None
        unsqueeze_593: "f32[1, 120, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_592, 2);  unsqueeze_592 = None
        unsqueeze_594: "f32[1, 120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_593, 3);  unsqueeze_593 = None
        sum_119: "f32[120]" = torch.ops.aten.sum.dim_IntList(where_52, [0, 2, 3])
        sub_162: "f32[2, 120, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_16, unsqueeze_594);  convolution_16 = unsqueeze_594 = None
        mul_692: "f32[2, 120, 28, 28]" = torch.ops.aten.mul.Tensor(where_52, sub_162)
        sum_120: "f32[120]" = torch.ops.aten.sum.dim_IntList(mul_692, [0, 2, 3]);  mul_692 = None
        mul_693: "f32[120]" = torch.ops.aten.mul.Tensor(sum_119, 0.0006377551020408163)
        unsqueeze_595: "f32[1, 120]" = torch.ops.aten.unsqueeze.default(mul_693, 0);  mul_693 = None
        unsqueeze_596: "f32[1, 120, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_595, 2);  unsqueeze_595 = None
        unsqueeze_597: "f32[1, 120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_596, 3);  unsqueeze_596 = None
        mul_694: "f32[120]" = torch.ops.aten.mul.Tensor(sum_120, 0.0006377551020408163)
        squeeze_49: "f32[120]" = torch.ops.aten.squeeze.dims(rsqrt_16, [0, 2, 3]);  rsqrt_16 = None
        mul_695: "f32[120]" = torch.ops.aten.mul.Tensor(squeeze_49, squeeze_49)
        mul_696: "f32[120]" = torch.ops.aten.mul.Tensor(mul_694, mul_695);  mul_694 = mul_695 = None
        unsqueeze_598: "f32[1, 120]" = torch.ops.aten.unsqueeze.default(mul_696, 0);  mul_696 = None
        unsqueeze_599: "f32[1, 120, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_598, 2);  unsqueeze_598 = None
        unsqueeze_600: "f32[1, 120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_599, 3);  unsqueeze_599 = None
        mul_697: "f32[120]" = torch.ops.aten.mul.Tensor(squeeze_49, primals_110);  primals_110 = None
        unsqueeze_601: "f32[1, 120]" = torch.ops.aten.unsqueeze.default(mul_697, 0);  mul_697 = None
        unsqueeze_602: "f32[1, 120, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_601, 2);  unsqueeze_601 = None
        unsqueeze_603: "f32[1, 120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_602, 3);  unsqueeze_602 = None
        mul_698: "f32[2, 120, 28, 28]" = torch.ops.aten.mul.Tensor(sub_162, unsqueeze_600);  sub_162 = unsqueeze_600 = None
        sub_164: "f32[2, 120, 28, 28]" = torch.ops.aten.sub.Tensor(where_52, mul_698);  where_52 = mul_698 = None
        sub_165: "f32[2, 120, 28, 28]" = torch.ops.aten.sub.Tensor(sub_164, unsqueeze_597);  sub_164 = unsqueeze_597 = None
        mul_699: "f32[2, 120, 28, 28]" = torch.ops.aten.mul.Tensor(sub_165, unsqueeze_603);  sub_165 = unsqueeze_603 = None
        mul_700: "f32[120]" = torch.ops.aten.mul.Tensor(sum_120, squeeze_49);  sum_120 = squeeze_49 = None
        convolution_backward_29 = torch.ops.aten.convolution_backward.default(mul_699, relu_11, primals_106, [0], [1, 1], [2, 2], [1, 1], False, [0, 0], 120, [True, True, False]);  mul_699 = primals_106 = None
        getitem_179: "f32[2, 120, 28, 28]" = convolution_backward_29[0]
        getitem_180: "f32[120, 1, 5, 5]" = convolution_backward_29[1];  convolution_backward_29 = None
        le_27: "b8[2, 120, 28, 28]" = torch.ops.aten.le.Scalar(relu_11, 0);  relu_11 = None
        where_53: "f32[2, 120, 28, 28]" = torch.ops.aten.where.self(le_27, full_default, getitem_179);  le_27 = getitem_179 = None
        sum_121: "f32[120]" = torch.ops.aten.sum.dim_IntList(where_53, [0, 2, 3])
        sub_166: "f32[2, 120, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_15, unsqueeze_606);  convolution_15 = unsqueeze_606 = None
        mul_701: "f32[2, 120, 28, 28]" = torch.ops.aten.mul.Tensor(where_53, sub_166)
        sum_122: "f32[120]" = torch.ops.aten.sum.dim_IntList(mul_701, [0, 2, 3]);  mul_701 = None
        mul_702: "f32[120]" = torch.ops.aten.mul.Tensor(sum_121, 0.0006377551020408163)
        unsqueeze_607: "f32[1, 120]" = torch.ops.aten.unsqueeze.default(mul_702, 0);  mul_702 = None
        unsqueeze_608: "f32[1, 120, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_607, 2);  unsqueeze_607 = None
        unsqueeze_609: "f32[1, 120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_608, 3);  unsqueeze_608 = None
        mul_703: "f32[120]" = torch.ops.aten.mul.Tensor(sum_122, 0.0006377551020408163)
        mul_704: "f32[120]" = torch.ops.aten.mul.Tensor(squeeze_46, squeeze_46)
        mul_705: "f32[120]" = torch.ops.aten.mul.Tensor(mul_703, mul_704);  mul_703 = mul_704 = None
        unsqueeze_610: "f32[1, 120]" = torch.ops.aten.unsqueeze.default(mul_705, 0);  mul_705 = None
        unsqueeze_611: "f32[1, 120, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_610, 2);  unsqueeze_610 = None
        unsqueeze_612: "f32[1, 120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_611, 3);  unsqueeze_611 = None
        mul_706: "f32[120]" = torch.ops.aten.mul.Tensor(squeeze_46, primals_104);  primals_104 = None
        unsqueeze_613: "f32[1, 120]" = torch.ops.aten.unsqueeze.default(mul_706, 0);  mul_706 = None
        unsqueeze_614: "f32[1, 120, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_613, 2);  unsqueeze_613 = None
        unsqueeze_615: "f32[1, 120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_614, 3);  unsqueeze_614 = None
        mul_707: "f32[2, 120, 28, 28]" = torch.ops.aten.mul.Tensor(sub_166, unsqueeze_612);  sub_166 = unsqueeze_612 = None
        sub_168: "f32[2, 120, 28, 28]" = torch.ops.aten.sub.Tensor(where_53, mul_707);  where_53 = mul_707 = None
        sub_169: "f32[2, 120, 28, 28]" = torch.ops.aten.sub.Tensor(sub_168, unsqueeze_609);  sub_168 = unsqueeze_609 = None
        mul_708: "f32[2, 120, 28, 28]" = torch.ops.aten.mul.Tensor(sub_169, unsqueeze_615);  sub_169 = unsqueeze_615 = None
        mul_709: "f32[120]" = torch.ops.aten.mul.Tensor(sum_122, squeeze_46);  sum_122 = squeeze_46 = None
        convolution_backward_30 = torch.ops.aten.convolution_backward.default(mul_708, add_84, primals_100, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_708 = add_84 = primals_100 = None
        getitem_182: "f32[2, 40, 28, 28]" = convolution_backward_30[0]
        getitem_183: "f32[120, 40, 1, 1]" = convolution_backward_30[1];  convolution_backward_30 = None
        add_317: "f32[2, 40, 28, 28]" = torch.ops.aten.add.Tensor(getitem_173, getitem_182);  getitem_173 = getitem_182 = None
        sum_123: "f32[40]" = torch.ops.aten.sum.dim_IntList(add_317, [0, 2, 3])
        sub_170: "f32[2, 40, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_14, unsqueeze_618);  convolution_14 = unsqueeze_618 = None
        mul_710: "f32[2, 40, 28, 28]" = torch.ops.aten.mul.Tensor(add_317, sub_170)
        sum_124: "f32[40]" = torch.ops.aten.sum.dim_IntList(mul_710, [0, 2, 3]);  mul_710 = None
        mul_711: "f32[40]" = torch.ops.aten.mul.Tensor(sum_123, 0.0006377551020408163)
        unsqueeze_619: "f32[1, 40]" = torch.ops.aten.unsqueeze.default(mul_711, 0);  mul_711 = None
        unsqueeze_620: "f32[1, 40, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_619, 2);  unsqueeze_619 = None
        unsqueeze_621: "f32[1, 40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_620, 3);  unsqueeze_620 = None
        mul_712: "f32[40]" = torch.ops.aten.mul.Tensor(sum_124, 0.0006377551020408163)
        mul_713: "f32[40]" = torch.ops.aten.mul.Tensor(squeeze_43, squeeze_43)
        mul_714: "f32[40]" = torch.ops.aten.mul.Tensor(mul_712, mul_713);  mul_712 = mul_713 = None
        unsqueeze_622: "f32[1, 40]" = torch.ops.aten.unsqueeze.default(mul_714, 0);  mul_714 = None
        unsqueeze_623: "f32[1, 40, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_622, 2);  unsqueeze_622 = None
        unsqueeze_624: "f32[1, 40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_623, 3);  unsqueeze_623 = None
        mul_715: "f32[40]" = torch.ops.aten.mul.Tensor(squeeze_43, primals_98);  primals_98 = None
        unsqueeze_625: "f32[1, 40]" = torch.ops.aten.unsqueeze.default(mul_715, 0);  mul_715 = None
        unsqueeze_626: "f32[1, 40, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_625, 2);  unsqueeze_625 = None
        unsqueeze_627: "f32[1, 40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_626, 3);  unsqueeze_626 = None
        mul_716: "f32[2, 40, 28, 28]" = torch.ops.aten.mul.Tensor(sub_170, unsqueeze_624);  sub_170 = unsqueeze_624 = None
        sub_172: "f32[2, 40, 28, 28]" = torch.ops.aten.sub.Tensor(add_317, mul_716);  mul_716 = None
        sub_173: "f32[2, 40, 28, 28]" = torch.ops.aten.sub.Tensor(sub_172, unsqueeze_621);  sub_172 = unsqueeze_621 = None
        mul_717: "f32[2, 40, 28, 28]" = torch.ops.aten.mul.Tensor(sub_173, unsqueeze_627);  sub_173 = unsqueeze_627 = None
        mul_718: "f32[40]" = torch.ops.aten.mul.Tensor(sum_124, squeeze_43);  sum_124 = squeeze_43 = None
        convolution_backward_31 = torch.ops.aten.convolution_backward.default(mul_717, mul_104, primals_94, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_717 = mul_104 = primals_94 = None
        getitem_185: "f32[2, 120, 28, 28]" = convolution_backward_31[0]
        getitem_186: "f32[40, 120, 1, 1]" = convolution_backward_31[1];  convolution_backward_31 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        add_78: "f32[2, 120, 1, 1]" = torch.ops.aten.add.Tensor(unsqueeze_67, 3)
        clamp_min_2: "f32[2, 120, 1, 1]" = torch.ops.aten.clamp_min.default(add_78, 0);  add_78 = None
        clamp_max_2: "f32[2, 120, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_2, 6);  clamp_min_2 = None
        div_2: "f32[2, 120, 1, 1]" = torch.ops.aten.div.Tensor(clamp_max_2, 6);  clamp_max_2 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_719: "f32[2, 120, 28, 28]" = torch.ops.aten.mul.Tensor(getitem_185, div_2);  div_2 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        sub_13: "f32[2, 120, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_13, getitem_27)
        mul_95: "f32[2, 120, 28, 28]" = torch.ops.aten.mul.Tensor(sub_13, rsqrt_13);  sub_13 = None
        unsqueeze_58: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(primals_88, -1)
        unsqueeze_59: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_58, -1);  unsqueeze_58 = None
        mul_101: "f32[2, 120, 28, 28]" = torch.ops.aten.mul.Tensor(mul_95, unsqueeze_59);  mul_95 = unsqueeze_59 = None
        unsqueeze_60: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(primals_89, -1);  primals_89 = None
        unsqueeze_61: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_60, -1);  unsqueeze_60 = None
        add_75: "f32[2, 120, 28, 28]" = torch.ops.aten.add.Tensor(mul_101, unsqueeze_61);  mul_101 = unsqueeze_61 = None
        relu_9: "f32[2, 120, 28, 28]" = torch.ops.aten.relu.default(add_75);  add_75 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_720: "f32[2, 120, 28, 28]" = torch.ops.aten.mul.Tensor(getitem_185, relu_9);  getitem_185 = None
        sum_125: "f32[2, 120, 1, 1]" = torch.ops.aten.sum.dim_IntList(mul_720, [2, 3], True);  mul_720 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        gt_6: "b8[2, 120, 1, 1]" = torch.ops.aten.gt.Scalar(unsqueeze_67, -3.0)
        lt_27: "b8[2, 120, 1, 1]" = torch.ops.aten.lt.Scalar(unsqueeze_67, 3.0);  unsqueeze_67 = None
        bitwise_and_6: "b8[2, 120, 1, 1]" = torch.ops.aten.bitwise_and.Tensor(gt_6, lt_27);  gt_6 = lt_27 = None
        mul_721: "f32[2, 120, 1, 1]" = torch.ops.aten.mul.Tensor(sum_125, 0.16666666666666666);  sum_125 = None
        where_54: "f32[2, 120, 1, 1]" = torch.ops.aten.where.self(bitwise_and_6, mul_721, full_default);  bitwise_and_6 = mul_721 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:79 in channel_sum, code: return y[:,:,None,None]
        squeeze_174: "f32[2, 120, 1]" = torch.ops.aten.squeeze.dim(where_54, 3);  where_54 = None
        squeeze_175: "f32[2, 120]" = torch.ops.aten.squeeze.dim(squeeze_174, 2);  squeeze_174 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:78 in channel_sum, code: if self.bias is not None:y=y+self.bias
        sum_126: "f32[1, 120]" = torch.ops.aten.sum.dim_IntList(squeeze_175, [0], True)
        view_84: "f32[120]" = torch.ops.aten.reshape.default(sum_126, [120]);  sum_126 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:77 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_628: "f32[2, 120, 1]" = torch.ops.aten.unsqueeze.default(squeeze_175, -1);  squeeze_175 = None
        expand_19: "f32[2, 120, 32]" = torch.ops.aten.expand.default(unsqueeze_628, [2, 120, 32]);  unsqueeze_628 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:76 in channel_sum, code: v=x.flatten(1)
        view_6: "f32[2, 32]" = torch.ops.aten.reshape.default(relu_10, [2, 32])

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:77 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_65: "f32[2, 1, 32]" = torch.ops.aten.unsqueeze.default(view_6, 1);  view_6 = None
        mul_722: "f32[2, 120, 32]" = torch.ops.aten.mul.Tensor(expand_19, unsqueeze_65);  unsqueeze_65 = None
        view_7: "f32[120, 32]" = torch.ops.aten.reshape.default(primals_92, [120, 32]);  primals_92 = None
        mul_723: "f32[2, 120, 32]" = torch.ops.aten.mul.Tensor(expand_19, view_7);  expand_19 = view_7 = None
        sum_127: "f32[2, 1, 32]" = torch.ops.aten.sum.dim_IntList(mul_723, [1], True);  mul_723 = None
        sum_128: "f32[1, 120, 32]" = torch.ops.aten.sum.dim_IntList(mul_722, [0], True);  mul_722 = None
        view_85: "f32[120, 32]" = torch.ops.aten.reshape.default(sum_128, [120, 32]);  sum_128 = None
        view_86: "f32[120, 32, 1, 1]" = torch.ops.aten.reshape.default(view_85, [120, 32, 1, 1]);  view_85 = None
        squeeze_176: "f32[2, 32]" = torch.ops.aten.squeeze.dim(sum_127, 1);  sum_127 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:76 in channel_sum, code: v=x.flatten(1)
        view_87: "f32[2, 32, 1, 1]" = torch.ops.aten.reshape.default(squeeze_176, [2, 32, 1, 1]);  squeeze_176 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        le_28: "b8[2, 32, 1, 1]" = torch.ops.aten.le.Scalar(relu_10, 0);  relu_10 = None
        where_55: "f32[2, 32, 1, 1]" = torch.ops.aten.where.self(le_28, full_default, view_87);  le_28 = view_87 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:79 in channel_sum, code: return y[:,:,None,None]
        squeeze_177: "f32[2, 32, 1]" = torch.ops.aten.squeeze.dim(where_55, 3);  where_55 = None
        squeeze_178: "f32[2, 32]" = torch.ops.aten.squeeze.dim(squeeze_177, 2);  squeeze_177 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:78 in channel_sum, code: if self.bias is not None:y=y+self.bias
        sum_129: "f32[1, 32]" = torch.ops.aten.sum.dim_IntList(squeeze_178, [0], True)
        view_88: "f32[32]" = torch.ops.aten.reshape.default(sum_129, [32]);  sum_129 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:77 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_629: "f32[2, 32, 1]" = torch.ops.aten.unsqueeze.default(squeeze_178, -1);  squeeze_178 = None
        expand_20: "f32[2, 32, 120]" = torch.ops.aten.expand.default(unsqueeze_629, [2, 32, 120]);  unsqueeze_629 = None
        mul_724: "f32[2, 32, 120]" = torch.ops.aten.mul.Tensor(expand_20, unsqueeze_62);  unsqueeze_62 = None
        view_5: "f32[32, 120]" = torch.ops.aten.reshape.default(primals_90, [32, 120]);  primals_90 = None
        mul_725: "f32[2, 32, 120]" = torch.ops.aten.mul.Tensor(expand_20, view_5);  expand_20 = view_5 = None
        sum_130: "f32[2, 1, 120]" = torch.ops.aten.sum.dim_IntList(mul_725, [1], True);  mul_725 = None
        sum_131: "f32[1, 32, 120]" = torch.ops.aten.sum.dim_IntList(mul_724, [0], True);  mul_724 = None
        view_89: "f32[32, 120]" = torch.ops.aten.reshape.default(sum_131, [32, 120]);  sum_131 = None
        view_90: "f32[32, 120, 1, 1]" = torch.ops.aten.reshape.default(view_89, [32, 120, 1, 1]);  view_89 = None
        squeeze_179: "f32[2, 120]" = torch.ops.aten.squeeze.dim(sum_130, 1);  sum_130 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:76 in channel_sum, code: v=x.flatten(1)
        view_91: "f32[2, 120, 1, 1]" = torch.ops.aten.reshape.default(squeeze_179, [2, 120, 1, 1]);  squeeze_179 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        expand_21: "f32[2, 120, 28, 28]" = torch.ops.aten.expand.default(view_91, [2, 120, 28, 28]);  view_91 = None
        div_57: "f32[2, 120, 28, 28]" = torch.ops.aten.div.Scalar(expand_21, 784);  expand_21 = None
        add_318: "f32[2, 120, 28, 28]" = torch.ops.aten.add.Tensor(mul_719, div_57);  mul_719 = div_57 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        le_29: "b8[2, 120, 28, 28]" = torch.ops.aten.le.Scalar(relu_9, 0);  relu_9 = None
        where_56: "f32[2, 120, 28, 28]" = torch.ops.aten.where.self(le_29, full_default, add_318);  le_29 = add_318 = None
        squeeze_39: "f32[120]" = torch.ops.aten.squeeze.dims(getitem_27, [0, 2, 3]);  getitem_27 = None
        unsqueeze_630: "f32[1, 120]" = torch.ops.aten.unsqueeze.default(squeeze_39, 0);  squeeze_39 = None
        unsqueeze_631: "f32[1, 120, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_630, 2);  unsqueeze_630 = None
        unsqueeze_632: "f32[1, 120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_631, 3);  unsqueeze_631 = None
        sum_132: "f32[120]" = torch.ops.aten.sum.dim_IntList(where_56, [0, 2, 3])
        sub_174: "f32[2, 120, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_13, unsqueeze_632);  convolution_13 = unsqueeze_632 = None
        mul_726: "f32[2, 120, 28, 28]" = torch.ops.aten.mul.Tensor(where_56, sub_174)
        sum_133: "f32[120]" = torch.ops.aten.sum.dim_IntList(mul_726, [0, 2, 3]);  mul_726 = None
        mul_727: "f32[120]" = torch.ops.aten.mul.Tensor(sum_132, 0.0006377551020408163)
        unsqueeze_633: "f32[1, 120]" = torch.ops.aten.unsqueeze.default(mul_727, 0);  mul_727 = None
        unsqueeze_634: "f32[1, 120, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_633, 2);  unsqueeze_633 = None
        unsqueeze_635: "f32[1, 120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_634, 3);  unsqueeze_634 = None
        mul_728: "f32[120]" = torch.ops.aten.mul.Tensor(sum_133, 0.0006377551020408163)
        squeeze_40: "f32[120]" = torch.ops.aten.squeeze.dims(rsqrt_13, [0, 2, 3]);  rsqrt_13 = None
        mul_729: "f32[120]" = torch.ops.aten.mul.Tensor(squeeze_40, squeeze_40)
        mul_730: "f32[120]" = torch.ops.aten.mul.Tensor(mul_728, mul_729);  mul_728 = mul_729 = None
        unsqueeze_636: "f32[1, 120]" = torch.ops.aten.unsqueeze.default(mul_730, 0);  mul_730 = None
        unsqueeze_637: "f32[1, 120, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_636, 2);  unsqueeze_636 = None
        unsqueeze_638: "f32[1, 120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_637, 3);  unsqueeze_637 = None
        mul_731: "f32[120]" = torch.ops.aten.mul.Tensor(squeeze_40, primals_88);  primals_88 = None
        unsqueeze_639: "f32[1, 120]" = torch.ops.aten.unsqueeze.default(mul_731, 0);  mul_731 = None
        unsqueeze_640: "f32[1, 120, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_639, 2);  unsqueeze_639 = None
        unsqueeze_641: "f32[1, 120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_640, 3);  unsqueeze_640 = None
        mul_732: "f32[2, 120, 28, 28]" = torch.ops.aten.mul.Tensor(sub_174, unsqueeze_638);  sub_174 = unsqueeze_638 = None
        sub_176: "f32[2, 120, 28, 28]" = torch.ops.aten.sub.Tensor(where_56, mul_732);  where_56 = mul_732 = None
        sub_177: "f32[2, 120, 28, 28]" = torch.ops.aten.sub.Tensor(sub_176, unsqueeze_635);  sub_176 = unsqueeze_635 = None
        mul_733: "f32[2, 120, 28, 28]" = torch.ops.aten.mul.Tensor(sub_177, unsqueeze_641);  sub_177 = unsqueeze_641 = None
        mul_734: "f32[120]" = torch.ops.aten.mul.Tensor(sum_133, squeeze_40);  sum_133 = squeeze_40 = None
        convolution_backward_32 = torch.ops.aten.convolution_backward.default(mul_733, relu_8, primals_84, [0], [1, 1], [2, 2], [1, 1], False, [0, 0], 120, [True, True, False]);  mul_733 = primals_84 = None
        getitem_188: "f32[2, 120, 28, 28]" = convolution_backward_32[0]
        getitem_189: "f32[120, 1, 5, 5]" = convolution_backward_32[1];  convolution_backward_32 = None
        le_30: "b8[2, 120, 28, 28]" = torch.ops.aten.le.Scalar(relu_8, 0);  relu_8 = None
        where_57: "f32[2, 120, 28, 28]" = torch.ops.aten.where.self(le_30, full_default, getitem_188);  le_30 = getitem_188 = None
        sum_134: "f32[120]" = torch.ops.aten.sum.dim_IntList(where_57, [0, 2, 3])
        sub_178: "f32[2, 120, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_12, unsqueeze_644);  convolution_12 = unsqueeze_644 = None
        mul_735: "f32[2, 120, 28, 28]" = torch.ops.aten.mul.Tensor(where_57, sub_178)
        sum_135: "f32[120]" = torch.ops.aten.sum.dim_IntList(mul_735, [0, 2, 3]);  mul_735 = None
        mul_736: "f32[120]" = torch.ops.aten.mul.Tensor(sum_134, 0.0006377551020408163)
        unsqueeze_645: "f32[1, 120]" = torch.ops.aten.unsqueeze.default(mul_736, 0);  mul_736 = None
        unsqueeze_646: "f32[1, 120, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_645, 2);  unsqueeze_645 = None
        unsqueeze_647: "f32[1, 120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_646, 3);  unsqueeze_646 = None
        mul_737: "f32[120]" = torch.ops.aten.mul.Tensor(sum_135, 0.0006377551020408163)
        mul_738: "f32[120]" = torch.ops.aten.mul.Tensor(squeeze_37, squeeze_37)
        mul_739: "f32[120]" = torch.ops.aten.mul.Tensor(mul_737, mul_738);  mul_737 = mul_738 = None
        unsqueeze_648: "f32[1, 120]" = torch.ops.aten.unsqueeze.default(mul_739, 0);  mul_739 = None
        unsqueeze_649: "f32[1, 120, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_648, 2);  unsqueeze_648 = None
        unsqueeze_650: "f32[1, 120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_649, 3);  unsqueeze_649 = None
        mul_740: "f32[120]" = torch.ops.aten.mul.Tensor(squeeze_37, primals_82);  primals_82 = None
        unsqueeze_651: "f32[1, 120]" = torch.ops.aten.unsqueeze.default(mul_740, 0);  mul_740 = None
        unsqueeze_652: "f32[1, 120, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_651, 2);  unsqueeze_651 = None
        unsqueeze_653: "f32[1, 120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_652, 3);  unsqueeze_652 = None
        mul_741: "f32[2, 120, 28, 28]" = torch.ops.aten.mul.Tensor(sub_178, unsqueeze_650);  sub_178 = unsqueeze_650 = None
        sub_180: "f32[2, 120, 28, 28]" = torch.ops.aten.sub.Tensor(where_57, mul_741);  where_57 = mul_741 = None
        sub_181: "f32[2, 120, 28, 28]" = torch.ops.aten.sub.Tensor(sub_180, unsqueeze_647);  sub_180 = unsqueeze_647 = None
        mul_742: "f32[2, 120, 28, 28]" = torch.ops.aten.mul.Tensor(sub_181, unsqueeze_653);  sub_181 = unsqueeze_653 = None
        mul_743: "f32[120]" = torch.ops.aten.mul.Tensor(sum_135, squeeze_37);  sum_135 = squeeze_37 = None
        convolution_backward_33 = torch.ops.aten.convolution_backward.default(mul_742, add_65, primals_78, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_742 = add_65 = primals_78 = None
        getitem_191: "f32[2, 40, 28, 28]" = convolution_backward_33[0]
        getitem_192: "f32[120, 40, 1, 1]" = convolution_backward_33[1];  convolution_backward_33 = None
        add_319: "f32[2, 40, 28, 28]" = torch.ops.aten.add.Tensor(add_317, getitem_191);  add_317 = getitem_191 = None
        sum_136: "f32[40]" = torch.ops.aten.sum.dim_IntList(add_319, [0, 2, 3])
        sub_182: "f32[2, 40, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_11, unsqueeze_656);  convolution_11 = unsqueeze_656 = None
        mul_744: "f32[2, 40, 28, 28]" = torch.ops.aten.mul.Tensor(add_319, sub_182)
        sum_137: "f32[40]" = torch.ops.aten.sum.dim_IntList(mul_744, [0, 2, 3]);  mul_744 = None
        mul_745: "f32[40]" = torch.ops.aten.mul.Tensor(sum_136, 0.0006377551020408163)
        unsqueeze_657: "f32[1, 40]" = torch.ops.aten.unsqueeze.default(mul_745, 0);  mul_745 = None
        unsqueeze_658: "f32[1, 40, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_657, 2);  unsqueeze_657 = None
        unsqueeze_659: "f32[1, 40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_658, 3);  unsqueeze_658 = None
        mul_746: "f32[40]" = torch.ops.aten.mul.Tensor(sum_137, 0.0006377551020408163)
        mul_747: "f32[40]" = torch.ops.aten.mul.Tensor(squeeze_34, squeeze_34)
        mul_748: "f32[40]" = torch.ops.aten.mul.Tensor(mul_746, mul_747);  mul_746 = mul_747 = None
        unsqueeze_660: "f32[1, 40]" = torch.ops.aten.unsqueeze.default(mul_748, 0);  mul_748 = None
        unsqueeze_661: "f32[1, 40, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_660, 2);  unsqueeze_660 = None
        unsqueeze_662: "f32[1, 40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_661, 3);  unsqueeze_661 = None
        mul_749: "f32[40]" = torch.ops.aten.mul.Tensor(squeeze_34, primals_76);  primals_76 = None
        unsqueeze_663: "f32[1, 40]" = torch.ops.aten.unsqueeze.default(mul_749, 0);  mul_749 = None
        unsqueeze_664: "f32[1, 40, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_663, 2);  unsqueeze_663 = None
        unsqueeze_665: "f32[1, 40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_664, 3);  unsqueeze_664 = None
        mul_750: "f32[2, 40, 28, 28]" = torch.ops.aten.mul.Tensor(sub_182, unsqueeze_662);  sub_182 = unsqueeze_662 = None
        sub_184: "f32[2, 40, 28, 28]" = torch.ops.aten.sub.Tensor(add_319, mul_750);  add_319 = mul_750 = None
        sub_185: "f32[2, 40, 28, 28]" = torch.ops.aten.sub.Tensor(sub_184, unsqueeze_659);  sub_184 = unsqueeze_659 = None
        mul_751: "f32[2, 40, 28, 28]" = torch.ops.aten.mul.Tensor(sub_185, unsqueeze_665);  sub_185 = unsqueeze_665 = None
        mul_752: "f32[40]" = torch.ops.aten.mul.Tensor(sum_137, squeeze_34);  sum_137 = squeeze_34 = None
        convolution_backward_34 = torch.ops.aten.convolution_backward.default(mul_751, mul_80, primals_72, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_751 = mul_80 = primals_72 = None
        getitem_194: "f32[2, 72, 28, 28]" = convolution_backward_34[0]
        getitem_195: "f32[40, 72, 1, 1]" = convolution_backward_34[1];  convolution_backward_34 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        add_60: "f32[2, 72, 1, 1]" = torch.ops.aten.add.Tensor(unsqueeze_49, 3)
        clamp_min_1: "f32[2, 72, 1, 1]" = torch.ops.aten.clamp_min.default(add_60, 0);  add_60 = None
        clamp_max_1: "f32[2, 72, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_1, 6);  clamp_min_1 = None
        div_1: "f32[2, 72, 1, 1]" = torch.ops.aten.div.Tensor(clamp_max_1, 6);  clamp_max_1 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_753: "f32[2, 72, 28, 28]" = torch.ops.aten.mul.Tensor(getitem_194, div_1);  div_1 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        sub_10: "f32[2, 72, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_10, getitem_21)
        mul_71: "f32[2, 72, 28, 28]" = torch.ops.aten.mul.Tensor(sub_10, rsqrt_10);  sub_10 = None
        unsqueeze_40: "f32[72, 1]" = torch.ops.aten.unsqueeze.default(primals_66, -1)
        unsqueeze_41: "f32[72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_40, -1);  unsqueeze_40 = None
        mul_77: "f32[2, 72, 28, 28]" = torch.ops.aten.mul.Tensor(mul_71, unsqueeze_41);  mul_71 = unsqueeze_41 = None
        unsqueeze_42: "f32[72, 1]" = torch.ops.aten.unsqueeze.default(primals_67, -1);  primals_67 = None
        unsqueeze_43: "f32[72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_42, -1);  unsqueeze_42 = None
        add_57: "f32[2, 72, 28, 28]" = torch.ops.aten.add.Tensor(mul_77, unsqueeze_43);  mul_77 = unsqueeze_43 = None
        relu_6: "f32[2, 72, 28, 28]" = torch.ops.aten.relu.default(add_57);  add_57 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_754: "f32[2, 72, 28, 28]" = torch.ops.aten.mul.Tensor(getitem_194, relu_6);  getitem_194 = None
        sum_138: "f32[2, 72, 1, 1]" = torch.ops.aten.sum.dim_IntList(mul_754, [2, 3], True);  mul_754 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        gt_7: "b8[2, 72, 1, 1]" = torch.ops.aten.gt.Scalar(unsqueeze_49, -3.0)
        lt_28: "b8[2, 72, 1, 1]" = torch.ops.aten.lt.Scalar(unsqueeze_49, 3.0);  unsqueeze_49 = None
        bitwise_and_7: "b8[2, 72, 1, 1]" = torch.ops.aten.bitwise_and.Tensor(gt_7, lt_28);  gt_7 = lt_28 = None
        mul_755: "f32[2, 72, 1, 1]" = torch.ops.aten.mul.Tensor(sum_138, 0.16666666666666666);  sum_138 = None
        where_58: "f32[2, 72, 1, 1]" = torch.ops.aten.where.self(bitwise_and_7, mul_755, full_default);  bitwise_and_7 = mul_755 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:79 in channel_sum, code: return y[:,:,None,None]
        squeeze_180: "f32[2, 72, 1]" = torch.ops.aten.squeeze.dim(where_58, 3);  where_58 = None
        squeeze_181: "f32[2, 72]" = torch.ops.aten.squeeze.dim(squeeze_180, 2);  squeeze_180 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:78 in channel_sum, code: if self.bias is not None:y=y+self.bias
        sum_139: "f32[1, 72]" = torch.ops.aten.sum.dim_IntList(squeeze_181, [0], True)
        view_92: "f32[72]" = torch.ops.aten.reshape.default(sum_139, [72]);  sum_139 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:77 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_666: "f32[2, 72, 1]" = torch.ops.aten.unsqueeze.default(squeeze_181, -1);  squeeze_181 = None
        expand_22: "f32[2, 72, 24]" = torch.ops.aten.expand.default(unsqueeze_666, [2, 72, 24]);  unsqueeze_666 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:76 in channel_sum, code: v=x.flatten(1)
        view_2: "f32[2, 24]" = torch.ops.aten.reshape.default(relu_7, [2, 24])

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:77 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_47: "f32[2, 1, 24]" = torch.ops.aten.unsqueeze.default(view_2, 1);  view_2 = None
        mul_756: "f32[2, 72, 24]" = torch.ops.aten.mul.Tensor(expand_22, unsqueeze_47);  unsqueeze_47 = None
        view_3: "f32[72, 24]" = torch.ops.aten.reshape.default(primals_70, [72, 24]);  primals_70 = None
        mul_757: "f32[2, 72, 24]" = torch.ops.aten.mul.Tensor(expand_22, view_3);  expand_22 = view_3 = None
        sum_140: "f32[2, 1, 24]" = torch.ops.aten.sum.dim_IntList(mul_757, [1], True);  mul_757 = None
        sum_141: "f32[1, 72, 24]" = torch.ops.aten.sum.dim_IntList(mul_756, [0], True);  mul_756 = None
        view_93: "f32[72, 24]" = torch.ops.aten.reshape.default(sum_141, [72, 24]);  sum_141 = None
        view_94: "f32[72, 24, 1, 1]" = torch.ops.aten.reshape.default(view_93, [72, 24, 1, 1]);  view_93 = None
        squeeze_182: "f32[2, 24]" = torch.ops.aten.squeeze.dim(sum_140, 1);  sum_140 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:76 in channel_sum, code: v=x.flatten(1)
        view_95: "f32[2, 24, 1, 1]" = torch.ops.aten.reshape.default(squeeze_182, [2, 24, 1, 1]);  squeeze_182 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        le_31: "b8[2, 24, 1, 1]" = torch.ops.aten.le.Scalar(relu_7, 0);  relu_7 = None
        where_59: "f32[2, 24, 1, 1]" = torch.ops.aten.where.self(le_31, full_default, view_95);  le_31 = view_95 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:79 in channel_sum, code: return y[:,:,None,None]
        squeeze_183: "f32[2, 24, 1]" = torch.ops.aten.squeeze.dim(where_59, 3);  where_59 = None
        squeeze_184: "f32[2, 24]" = torch.ops.aten.squeeze.dim(squeeze_183, 2);  squeeze_183 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:78 in channel_sum, code: if self.bias is not None:y=y+self.bias
        sum_142: "f32[1, 24]" = torch.ops.aten.sum.dim_IntList(squeeze_184, [0], True)
        view_96: "f32[24]" = torch.ops.aten.reshape.default(sum_142, [24]);  sum_142 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:77 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_667: "f32[2, 24, 1]" = torch.ops.aten.unsqueeze.default(squeeze_184, -1);  squeeze_184 = None
        expand_23: "f32[2, 24, 72]" = torch.ops.aten.expand.default(unsqueeze_667, [2, 24, 72]);  unsqueeze_667 = None
        mul_758: "f32[2, 24, 72]" = torch.ops.aten.mul.Tensor(expand_23, unsqueeze_44);  unsqueeze_44 = None
        view_1: "f32[24, 72]" = torch.ops.aten.reshape.default(primals_68, [24, 72]);  primals_68 = None
        mul_759: "f32[2, 24, 72]" = torch.ops.aten.mul.Tensor(expand_23, view_1);  expand_23 = view_1 = None
        sum_143: "f32[2, 1, 72]" = torch.ops.aten.sum.dim_IntList(mul_759, [1], True);  mul_759 = None
        sum_144: "f32[1, 24, 72]" = torch.ops.aten.sum.dim_IntList(mul_758, [0], True);  mul_758 = None
        view_97: "f32[24, 72]" = torch.ops.aten.reshape.default(sum_144, [24, 72]);  sum_144 = None
        view_98: "f32[24, 72, 1, 1]" = torch.ops.aten.reshape.default(view_97, [24, 72, 1, 1]);  view_97 = None
        squeeze_185: "f32[2, 72]" = torch.ops.aten.squeeze.dim(sum_143, 1);  sum_143 = None

        # Backward of forward node: File: /workspace/outputs/survey/code/models.py:76 in channel_sum, code: v=x.flatten(1)
        view_99: "f32[2, 72, 1, 1]" = torch.ops.aten.reshape.default(squeeze_185, [2, 72, 1, 1]);  squeeze_185 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        expand_24: "f32[2, 72, 28, 28]" = torch.ops.aten.expand.default(view_99, [2, 72, 28, 28]);  view_99 = None
        div_58: "f32[2, 72, 28, 28]" = torch.ops.aten.div.Scalar(expand_24, 784);  expand_24 = None
        add_320: "f32[2, 72, 28, 28]" = torch.ops.aten.add.Tensor(mul_753, div_58);  mul_753 = div_58 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        le_32: "b8[2, 72, 28, 28]" = torch.ops.aten.le.Scalar(relu_6, 0);  relu_6 = None
        where_60: "f32[2, 72, 28, 28]" = torch.ops.aten.where.self(le_32, full_default, add_320);  le_32 = add_320 = None
        squeeze_30: "f32[72]" = torch.ops.aten.squeeze.dims(getitem_21, [0, 2, 3]);  getitem_21 = None
        unsqueeze_668: "f32[1, 72]" = torch.ops.aten.unsqueeze.default(squeeze_30, 0);  squeeze_30 = None
        unsqueeze_669: "f32[1, 72, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_668, 2);  unsqueeze_668 = None
        unsqueeze_670: "f32[1, 72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_669, 3);  unsqueeze_669 = None
        sum_145: "f32[72]" = torch.ops.aten.sum.dim_IntList(where_60, [0, 2, 3])
        sub_186: "f32[2, 72, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_10, unsqueeze_670);  convolution_10 = unsqueeze_670 = None
        mul_760: "f32[2, 72, 28, 28]" = torch.ops.aten.mul.Tensor(where_60, sub_186)
        sum_146: "f32[72]" = torch.ops.aten.sum.dim_IntList(mul_760, [0, 2, 3]);  mul_760 = None
        mul_761: "f32[72]" = torch.ops.aten.mul.Tensor(sum_145, 0.0006377551020408163)
        unsqueeze_671: "f32[1, 72]" = torch.ops.aten.unsqueeze.default(mul_761, 0);  mul_761 = None
        unsqueeze_672: "f32[1, 72, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_671, 2);  unsqueeze_671 = None
        unsqueeze_673: "f32[1, 72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_672, 3);  unsqueeze_672 = None
        mul_762: "f32[72]" = torch.ops.aten.mul.Tensor(sum_146, 0.0006377551020408163)
        squeeze_31: "f32[72]" = torch.ops.aten.squeeze.dims(rsqrt_10, [0, 2, 3]);  rsqrt_10 = None
        mul_763: "f32[72]" = torch.ops.aten.mul.Tensor(squeeze_31, squeeze_31)
        mul_764: "f32[72]" = torch.ops.aten.mul.Tensor(mul_762, mul_763);  mul_762 = mul_763 = None
        unsqueeze_674: "f32[1, 72]" = torch.ops.aten.unsqueeze.default(mul_764, 0);  mul_764 = None
        unsqueeze_675: "f32[1, 72, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_674, 2);  unsqueeze_674 = None
        unsqueeze_676: "f32[1, 72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_675, 3);  unsqueeze_675 = None
        mul_765: "f32[72]" = torch.ops.aten.mul.Tensor(squeeze_31, primals_66);  primals_66 = None
        unsqueeze_677: "f32[1, 72]" = torch.ops.aten.unsqueeze.default(mul_765, 0);  mul_765 = None
        unsqueeze_678: "f32[1, 72, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_677, 2);  unsqueeze_677 = None
        unsqueeze_679: "f32[1, 72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_678, 3);  unsqueeze_678 = None
        mul_766: "f32[2, 72, 28, 28]" = torch.ops.aten.mul.Tensor(sub_186, unsqueeze_676);  sub_186 = unsqueeze_676 = None
        sub_188: "f32[2, 72, 28, 28]" = torch.ops.aten.sub.Tensor(where_60, mul_766);  where_60 = mul_766 = None
        sub_189: "f32[2, 72, 28, 28]" = torch.ops.aten.sub.Tensor(sub_188, unsqueeze_673);  sub_188 = unsqueeze_673 = None
        mul_767: "f32[2, 72, 28, 28]" = torch.ops.aten.mul.Tensor(sub_189, unsqueeze_679);  sub_189 = unsqueeze_679 = None
        mul_768: "f32[72]" = torch.ops.aten.mul.Tensor(sum_146, squeeze_31);  sum_146 = squeeze_31 = None
        convolution_backward_35 = torch.ops.aten.convolution_backward.default(mul_767, relu_5, primals_62, [0], [2, 2], [2, 2], [1, 1], False, [0, 0], 72, [True, True, False]);  mul_767 = primals_62 = None
        getitem_197: "f32[2, 72, 56, 56]" = convolution_backward_35[0]
        getitem_198: "f32[72, 1, 5, 5]" = convolution_backward_35[1];  convolution_backward_35 = None
        le_33: "b8[2, 72, 56, 56]" = torch.ops.aten.le.Scalar(relu_5, 0);  relu_5 = None
        where_61: "f32[2, 72, 56, 56]" = torch.ops.aten.where.self(le_33, full_default, getitem_197);  le_33 = getitem_197 = None
        sum_147: "f32[72]" = torch.ops.aten.sum.dim_IntList(where_61, [0, 2, 3])
        sub_190: "f32[2, 72, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_9, unsqueeze_682);  convolution_9 = unsqueeze_682 = None
        mul_769: "f32[2, 72, 56, 56]" = torch.ops.aten.mul.Tensor(where_61, sub_190)
        sum_148: "f32[72]" = torch.ops.aten.sum.dim_IntList(mul_769, [0, 2, 3]);  mul_769 = None
        mul_770: "f32[72]" = torch.ops.aten.mul.Tensor(sum_147, 0.00015943877551020407)
        unsqueeze_683: "f32[1, 72]" = torch.ops.aten.unsqueeze.default(mul_770, 0);  mul_770 = None
        unsqueeze_684: "f32[1, 72, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_683, 2);  unsqueeze_683 = None
        unsqueeze_685: "f32[1, 72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_684, 3);  unsqueeze_684 = None
        mul_771: "f32[72]" = torch.ops.aten.mul.Tensor(sum_148, 0.00015943877551020407)
        mul_772: "f32[72]" = torch.ops.aten.mul.Tensor(squeeze_28, squeeze_28)
        mul_773: "f32[72]" = torch.ops.aten.mul.Tensor(mul_771, mul_772);  mul_771 = mul_772 = None
        unsqueeze_686: "f32[1, 72]" = torch.ops.aten.unsqueeze.default(mul_773, 0);  mul_773 = None
        unsqueeze_687: "f32[1, 72, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_686, 2);  unsqueeze_686 = None
        unsqueeze_688: "f32[1, 72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_687, 3);  unsqueeze_687 = None
        mul_774: "f32[72]" = torch.ops.aten.mul.Tensor(squeeze_28, primals_60);  primals_60 = None
        unsqueeze_689: "f32[1, 72]" = torch.ops.aten.unsqueeze.default(mul_774, 0);  mul_774 = None
        unsqueeze_690: "f32[1, 72, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_689, 2);  unsqueeze_689 = None
        unsqueeze_691: "f32[1, 72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_690, 3);  unsqueeze_690 = None
        mul_775: "f32[2, 72, 56, 56]" = torch.ops.aten.mul.Tensor(sub_190, unsqueeze_688);  sub_190 = unsqueeze_688 = None
        sub_192: "f32[2, 72, 56, 56]" = torch.ops.aten.sub.Tensor(where_61, mul_775);  where_61 = mul_775 = None
        sub_193: "f32[2, 72, 56, 56]" = torch.ops.aten.sub.Tensor(sub_192, unsqueeze_685);  sub_192 = unsqueeze_685 = None
        mul_776: "f32[2, 72, 56, 56]" = torch.ops.aten.mul.Tensor(sub_193, unsqueeze_691);  sub_193 = unsqueeze_691 = None
        mul_777: "f32[72]" = torch.ops.aten.mul.Tensor(sum_148, squeeze_28);  sum_148 = squeeze_28 = None
        convolution_backward_36 = torch.ops.aten.convolution_backward.default(mul_776, add_47, primals_56, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_776 = add_47 = primals_56 = None
        getitem_200: "f32[2, 24, 56, 56]" = convolution_backward_36[0]
        getitem_201: "f32[72, 24, 1, 1]" = convolution_backward_36[1];  convolution_backward_36 = None
        sum_149: "f32[24]" = torch.ops.aten.sum.dim_IntList(getitem_200, [0, 2, 3])
        sub_194: "f32[2, 24, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_8, unsqueeze_694);  convolution_8 = unsqueeze_694 = None
        mul_778: "f32[2, 24, 56, 56]" = torch.ops.aten.mul.Tensor(getitem_200, sub_194)
        sum_150: "f32[24]" = torch.ops.aten.sum.dim_IntList(mul_778, [0, 2, 3]);  mul_778 = None
        mul_779: "f32[24]" = torch.ops.aten.mul.Tensor(sum_149, 0.00015943877551020407)
        unsqueeze_695: "f32[1, 24]" = torch.ops.aten.unsqueeze.default(mul_779, 0);  mul_779 = None
        unsqueeze_696: "f32[1, 24, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_695, 2);  unsqueeze_695 = None
        unsqueeze_697: "f32[1, 24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_696, 3);  unsqueeze_696 = None
        mul_780: "f32[24]" = torch.ops.aten.mul.Tensor(sum_150, 0.00015943877551020407)
        mul_781: "f32[24]" = torch.ops.aten.mul.Tensor(squeeze_25, squeeze_25)
        mul_782: "f32[24]" = torch.ops.aten.mul.Tensor(mul_780, mul_781);  mul_780 = mul_781 = None
        unsqueeze_698: "f32[1, 24]" = torch.ops.aten.unsqueeze.default(mul_782, 0);  mul_782 = None
        unsqueeze_699: "f32[1, 24, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_698, 2);  unsqueeze_698 = None
        unsqueeze_700: "f32[1, 24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_699, 3);  unsqueeze_699 = None
        mul_783: "f32[24]" = torch.ops.aten.mul.Tensor(squeeze_25, primals_54);  primals_54 = None
        unsqueeze_701: "f32[1, 24]" = torch.ops.aten.unsqueeze.default(mul_783, 0);  mul_783 = None
        unsqueeze_702: "f32[1, 24, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_701, 2);  unsqueeze_701 = None
        unsqueeze_703: "f32[1, 24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_702, 3);  unsqueeze_702 = None
        mul_784: "f32[2, 24, 56, 56]" = torch.ops.aten.mul.Tensor(sub_194, unsqueeze_700);  sub_194 = unsqueeze_700 = None
        sub_196: "f32[2, 24, 56, 56]" = torch.ops.aten.sub.Tensor(getitem_200, mul_784);  mul_784 = None
        sub_197: "f32[2, 24, 56, 56]" = torch.ops.aten.sub.Tensor(sub_196, unsqueeze_697);  sub_196 = unsqueeze_697 = None
        mul_785: "f32[2, 24, 56, 56]" = torch.ops.aten.mul.Tensor(sub_197, unsqueeze_703);  sub_197 = unsqueeze_703 = None
        mul_786: "f32[24]" = torch.ops.aten.mul.Tensor(sum_150, squeeze_25);  sum_150 = squeeze_25 = None
        convolution_backward_37 = torch.ops.aten.convolution_backward.default(mul_785, relu_4, primals_50, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_785 = primals_50 = None
        getitem_203: "f32[2, 72, 56, 56]" = convolution_backward_37[0]
        getitem_204: "f32[24, 72, 1, 1]" = convolution_backward_37[1];  convolution_backward_37 = None
        le_34: "b8[2, 72, 56, 56]" = torch.ops.aten.le.Scalar(relu_4, 0);  relu_4 = None
        where_62: "f32[2, 72, 56, 56]" = torch.ops.aten.where.self(le_34, full_default, getitem_203);  le_34 = getitem_203 = None
        sum_151: "f32[72]" = torch.ops.aten.sum.dim_IntList(where_62, [0, 2, 3])
        sub_198: "f32[2, 72, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_7, unsqueeze_706);  convolution_7 = unsqueeze_706 = None
        mul_787: "f32[2, 72, 56, 56]" = torch.ops.aten.mul.Tensor(where_62, sub_198)
        sum_152: "f32[72]" = torch.ops.aten.sum.dim_IntList(mul_787, [0, 2, 3]);  mul_787 = None
        mul_788: "f32[72]" = torch.ops.aten.mul.Tensor(sum_151, 0.00015943877551020407)
        unsqueeze_707: "f32[1, 72]" = torch.ops.aten.unsqueeze.default(mul_788, 0);  mul_788 = None
        unsqueeze_708: "f32[1, 72, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_707, 2);  unsqueeze_707 = None
        unsqueeze_709: "f32[1, 72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_708, 3);  unsqueeze_708 = None
        mul_789: "f32[72]" = torch.ops.aten.mul.Tensor(sum_152, 0.00015943877551020407)
        mul_790: "f32[72]" = torch.ops.aten.mul.Tensor(squeeze_22, squeeze_22)
        mul_791: "f32[72]" = torch.ops.aten.mul.Tensor(mul_789, mul_790);  mul_789 = mul_790 = None
        unsqueeze_710: "f32[1, 72]" = torch.ops.aten.unsqueeze.default(mul_791, 0);  mul_791 = None
        unsqueeze_711: "f32[1, 72, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_710, 2);  unsqueeze_710 = None
        unsqueeze_712: "f32[1, 72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_711, 3);  unsqueeze_711 = None
        mul_792: "f32[72]" = torch.ops.aten.mul.Tensor(squeeze_22, primals_48);  primals_48 = None
        unsqueeze_713: "f32[1, 72]" = torch.ops.aten.unsqueeze.default(mul_792, 0);  mul_792 = None
        unsqueeze_714: "f32[1, 72, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_713, 2);  unsqueeze_713 = None
        unsqueeze_715: "f32[1, 72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_714, 3);  unsqueeze_714 = None
        mul_793: "f32[2, 72, 56, 56]" = torch.ops.aten.mul.Tensor(sub_198, unsqueeze_712);  sub_198 = unsqueeze_712 = None
        sub_200: "f32[2, 72, 56, 56]" = torch.ops.aten.sub.Tensor(where_62, mul_793);  where_62 = mul_793 = None
        sub_201: "f32[2, 72, 56, 56]" = torch.ops.aten.sub.Tensor(sub_200, unsqueeze_709);  sub_200 = unsqueeze_709 = None
        mul_794: "f32[2, 72, 56, 56]" = torch.ops.aten.mul.Tensor(sub_201, unsqueeze_715);  sub_201 = unsqueeze_715 = None
        mul_795: "f32[72]" = torch.ops.aten.mul.Tensor(sum_152, squeeze_22);  sum_152 = squeeze_22 = None
        convolution_backward_38 = torch.ops.aten.convolution_backward.default(mul_794, relu_3, primals_44, [0], [1, 1], [1, 1], [1, 1], False, [0, 0], 72, [True, True, False]);  mul_794 = primals_44 = None
        getitem_206: "f32[2, 72, 56, 56]" = convolution_backward_38[0]
        getitem_207: "f32[72, 1, 3, 3]" = convolution_backward_38[1];  convolution_backward_38 = None
        le_35: "b8[2, 72, 56, 56]" = torch.ops.aten.le.Scalar(relu_3, 0);  relu_3 = None
        where_63: "f32[2, 72, 56, 56]" = torch.ops.aten.where.self(le_35, full_default, getitem_206);  le_35 = getitem_206 = None
        sum_153: "f32[72]" = torch.ops.aten.sum.dim_IntList(where_63, [0, 2, 3])
        sub_202: "f32[2, 72, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_6, unsqueeze_718);  convolution_6 = unsqueeze_718 = None
        mul_796: "f32[2, 72, 56, 56]" = torch.ops.aten.mul.Tensor(where_63, sub_202)
        sum_154: "f32[72]" = torch.ops.aten.sum.dim_IntList(mul_796, [0, 2, 3]);  mul_796 = None
        mul_797: "f32[72]" = torch.ops.aten.mul.Tensor(sum_153, 0.00015943877551020407)
        unsqueeze_719: "f32[1, 72]" = torch.ops.aten.unsqueeze.default(mul_797, 0);  mul_797 = None
        unsqueeze_720: "f32[1, 72, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_719, 2);  unsqueeze_719 = None
        unsqueeze_721: "f32[1, 72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_720, 3);  unsqueeze_720 = None
        mul_798: "f32[72]" = torch.ops.aten.mul.Tensor(sum_154, 0.00015943877551020407)
        mul_799: "f32[72]" = torch.ops.aten.mul.Tensor(squeeze_19, squeeze_19)
        mul_800: "f32[72]" = torch.ops.aten.mul.Tensor(mul_798, mul_799);  mul_798 = mul_799 = None
        unsqueeze_722: "f32[1, 72]" = torch.ops.aten.unsqueeze.default(mul_800, 0);  mul_800 = None
        unsqueeze_723: "f32[1, 72, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_722, 2);  unsqueeze_722 = None
        unsqueeze_724: "f32[1, 72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_723, 3);  unsqueeze_723 = None
        mul_801: "f32[72]" = torch.ops.aten.mul.Tensor(squeeze_19, primals_42);  primals_42 = None
        unsqueeze_725: "f32[1, 72]" = torch.ops.aten.unsqueeze.default(mul_801, 0);  mul_801 = None
        unsqueeze_726: "f32[1, 72, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_725, 2);  unsqueeze_725 = None
        unsqueeze_727: "f32[1, 72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_726, 3);  unsqueeze_726 = None
        mul_802: "f32[2, 72, 56, 56]" = torch.ops.aten.mul.Tensor(sub_202, unsqueeze_724);  sub_202 = unsqueeze_724 = None
        sub_204: "f32[2, 72, 56, 56]" = torch.ops.aten.sub.Tensor(where_63, mul_802);  where_63 = mul_802 = None
        sub_205: "f32[2, 72, 56, 56]" = torch.ops.aten.sub.Tensor(sub_204, unsqueeze_721);  sub_204 = unsqueeze_721 = None
        mul_803: "f32[2, 72, 56, 56]" = torch.ops.aten.mul.Tensor(sub_205, unsqueeze_727);  sub_205 = unsqueeze_727 = None
        mul_804: "f32[72]" = torch.ops.aten.mul.Tensor(sum_154, squeeze_19);  sum_154 = squeeze_19 = None
        convolution_backward_39 = torch.ops.aten.convolution_backward.default(mul_803, add_31, primals_38, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_803 = add_31 = primals_38 = None
        getitem_209: "f32[2, 24, 56, 56]" = convolution_backward_39[0]
        getitem_210: "f32[72, 24, 1, 1]" = convolution_backward_39[1];  convolution_backward_39 = None
        add_321: "f32[2, 24, 56, 56]" = torch.ops.aten.add.Tensor(getitem_200, getitem_209);  getitem_200 = getitem_209 = None
        sum_155: "f32[24]" = torch.ops.aten.sum.dim_IntList(add_321, [0, 2, 3])
        sub_206: "f32[2, 24, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_5, unsqueeze_730);  convolution_5 = unsqueeze_730 = None
        mul_805: "f32[2, 24, 56, 56]" = torch.ops.aten.mul.Tensor(add_321, sub_206)
        sum_156: "f32[24]" = torch.ops.aten.sum.dim_IntList(mul_805, [0, 2, 3]);  mul_805 = None
        mul_806: "f32[24]" = torch.ops.aten.mul.Tensor(sum_155, 0.00015943877551020407)
        unsqueeze_731: "f32[1, 24]" = torch.ops.aten.unsqueeze.default(mul_806, 0);  mul_806 = None
        unsqueeze_732: "f32[1, 24, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_731, 2);  unsqueeze_731 = None
        unsqueeze_733: "f32[1, 24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_732, 3);  unsqueeze_732 = None
        mul_807: "f32[24]" = torch.ops.aten.mul.Tensor(sum_156, 0.00015943877551020407)
        mul_808: "f32[24]" = torch.ops.aten.mul.Tensor(squeeze_16, squeeze_16)
        mul_809: "f32[24]" = torch.ops.aten.mul.Tensor(mul_807, mul_808);  mul_807 = mul_808 = None
        unsqueeze_734: "f32[1, 24]" = torch.ops.aten.unsqueeze.default(mul_809, 0);  mul_809 = None
        unsqueeze_735: "f32[1, 24, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_734, 2);  unsqueeze_734 = None
        unsqueeze_736: "f32[1, 24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_735, 3);  unsqueeze_735 = None
        mul_810: "f32[24]" = torch.ops.aten.mul.Tensor(squeeze_16, primals_36);  primals_36 = None
        unsqueeze_737: "f32[1, 24]" = torch.ops.aten.unsqueeze.default(mul_810, 0);  mul_810 = None
        unsqueeze_738: "f32[1, 24, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_737, 2);  unsqueeze_737 = None
        unsqueeze_739: "f32[1, 24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_738, 3);  unsqueeze_738 = None
        mul_811: "f32[2, 24, 56, 56]" = torch.ops.aten.mul.Tensor(sub_206, unsqueeze_736);  sub_206 = unsqueeze_736 = None
        sub_208: "f32[2, 24, 56, 56]" = torch.ops.aten.sub.Tensor(add_321, mul_811);  add_321 = mul_811 = None
        sub_209: "f32[2, 24, 56, 56]" = torch.ops.aten.sub.Tensor(sub_208, unsqueeze_733);  sub_208 = unsqueeze_733 = None
        mul_812: "f32[2, 24, 56, 56]" = torch.ops.aten.mul.Tensor(sub_209, unsqueeze_739);  sub_209 = unsqueeze_739 = None
        mul_813: "f32[24]" = torch.ops.aten.mul.Tensor(sum_156, squeeze_16);  sum_156 = squeeze_16 = None
        convolution_backward_40 = torch.ops.aten.convolution_backward.default(mul_812, relu_2, primals_32, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_812 = primals_32 = None
        getitem_212: "f32[2, 64, 56, 56]" = convolution_backward_40[0]
        getitem_213: "f32[24, 64, 1, 1]" = convolution_backward_40[1];  convolution_backward_40 = None
        le_36: "b8[2, 64, 56, 56]" = torch.ops.aten.le.Scalar(relu_2, 0);  relu_2 = None
        where_64: "f32[2, 64, 56, 56]" = torch.ops.aten.where.self(le_36, full_default, getitem_212);  le_36 = getitem_212 = None
        sum_157: "f32[64]" = torch.ops.aten.sum.dim_IntList(where_64, [0, 2, 3])
        sub_210: "f32[2, 64, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_4, unsqueeze_742);  convolution_4 = unsqueeze_742 = None
        mul_814: "f32[2, 64, 56, 56]" = torch.ops.aten.mul.Tensor(where_64, sub_210)
        sum_158: "f32[64]" = torch.ops.aten.sum.dim_IntList(mul_814, [0, 2, 3]);  mul_814 = None
        mul_815: "f32[64]" = torch.ops.aten.mul.Tensor(sum_157, 0.00015943877551020407)
        unsqueeze_743: "f32[1, 64]" = torch.ops.aten.unsqueeze.default(mul_815, 0);  mul_815 = None
        unsqueeze_744: "f32[1, 64, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_743, 2);  unsqueeze_743 = None
        unsqueeze_745: "f32[1, 64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_744, 3);  unsqueeze_744 = None
        mul_816: "f32[64]" = torch.ops.aten.mul.Tensor(sum_158, 0.00015943877551020407)
        mul_817: "f32[64]" = torch.ops.aten.mul.Tensor(squeeze_13, squeeze_13)
        mul_818: "f32[64]" = torch.ops.aten.mul.Tensor(mul_816, mul_817);  mul_816 = mul_817 = None
        unsqueeze_746: "f32[1, 64]" = torch.ops.aten.unsqueeze.default(mul_818, 0);  mul_818 = None
        unsqueeze_747: "f32[1, 64, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_746, 2);  unsqueeze_746 = None
        unsqueeze_748: "f32[1, 64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_747, 3);  unsqueeze_747 = None
        mul_819: "f32[64]" = torch.ops.aten.mul.Tensor(squeeze_13, primals_30);  primals_30 = None
        unsqueeze_749: "f32[1, 64]" = torch.ops.aten.unsqueeze.default(mul_819, 0);  mul_819 = None
        unsqueeze_750: "f32[1, 64, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_749, 2);  unsqueeze_749 = None
        unsqueeze_751: "f32[1, 64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_750, 3);  unsqueeze_750 = None
        mul_820: "f32[2, 64, 56, 56]" = torch.ops.aten.mul.Tensor(sub_210, unsqueeze_748);  sub_210 = unsqueeze_748 = None
        sub_212: "f32[2, 64, 56, 56]" = torch.ops.aten.sub.Tensor(where_64, mul_820);  where_64 = mul_820 = None
        sub_213: "f32[2, 64, 56, 56]" = torch.ops.aten.sub.Tensor(sub_212, unsqueeze_745);  sub_212 = unsqueeze_745 = None
        mul_821: "f32[2, 64, 56, 56]" = torch.ops.aten.mul.Tensor(sub_213, unsqueeze_751);  sub_213 = unsqueeze_751 = None
        mul_822: "f32[64]" = torch.ops.aten.mul.Tensor(sum_158, squeeze_13);  sum_158 = squeeze_13 = None
        convolution_backward_41 = torch.ops.aten.convolution_backward.default(mul_821, relu_1, primals_26, [0], [2, 2], [1, 1], [1, 1], False, [0, 0], 64, [True, True, False]);  mul_821 = primals_26 = None
        getitem_215: "f32[2, 64, 112, 112]" = convolution_backward_41[0]
        getitem_216: "f32[64, 1, 3, 3]" = convolution_backward_41[1];  convolution_backward_41 = None
        le_37: "b8[2, 64, 112, 112]" = torch.ops.aten.le.Scalar(relu_1, 0);  relu_1 = None
        where_65: "f32[2, 64, 112, 112]" = torch.ops.aten.where.self(le_37, full_default, getitem_215);  le_37 = getitem_215 = None
        sum_159: "f32[64]" = torch.ops.aten.sum.dim_IntList(where_65, [0, 2, 3])
        sub_214: "f32[2, 64, 112, 112]" = torch.ops.aten.sub.Tensor(convolution_3, unsqueeze_754);  convolution_3 = unsqueeze_754 = None
        mul_823: "f32[2, 64, 112, 112]" = torch.ops.aten.mul.Tensor(where_65, sub_214)
        sum_160: "f32[64]" = torch.ops.aten.sum.dim_IntList(mul_823, [0, 2, 3]);  mul_823 = None
        mul_824: "f32[64]" = torch.ops.aten.mul.Tensor(sum_159, 3.985969387755102e-05)
        unsqueeze_755: "f32[1, 64]" = torch.ops.aten.unsqueeze.default(mul_824, 0);  mul_824 = None
        unsqueeze_756: "f32[1, 64, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_755, 2);  unsqueeze_755 = None
        unsqueeze_757: "f32[1, 64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_756, 3);  unsqueeze_756 = None
        mul_825: "f32[64]" = torch.ops.aten.mul.Tensor(sum_160, 3.985969387755102e-05)
        mul_826: "f32[64]" = torch.ops.aten.mul.Tensor(squeeze_10, squeeze_10)
        mul_827: "f32[64]" = torch.ops.aten.mul.Tensor(mul_825, mul_826);  mul_825 = mul_826 = None
        unsqueeze_758: "f32[1, 64]" = torch.ops.aten.unsqueeze.default(mul_827, 0);  mul_827 = None
        unsqueeze_759: "f32[1, 64, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_758, 2);  unsqueeze_758 = None
        unsqueeze_760: "f32[1, 64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_759, 3);  unsqueeze_759 = None
        mul_828: "f32[64]" = torch.ops.aten.mul.Tensor(squeeze_10, primals_24);  primals_24 = None
        unsqueeze_761: "f32[1, 64]" = torch.ops.aten.unsqueeze.default(mul_828, 0);  mul_828 = None
        unsqueeze_762: "f32[1, 64, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_761, 2);  unsqueeze_761 = None
        unsqueeze_763: "f32[1, 64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_762, 3);  unsqueeze_762 = None
        mul_829: "f32[2, 64, 112, 112]" = torch.ops.aten.mul.Tensor(sub_214, unsqueeze_760);  sub_214 = unsqueeze_760 = None
        sub_216: "f32[2, 64, 112, 112]" = torch.ops.aten.sub.Tensor(where_65, mul_829);  where_65 = mul_829 = None
        sub_217: "f32[2, 64, 112, 112]" = torch.ops.aten.sub.Tensor(sub_216, unsqueeze_757);  sub_216 = unsqueeze_757 = None
        mul_830: "f32[2, 64, 112, 112]" = torch.ops.aten.mul.Tensor(sub_217, unsqueeze_763);  sub_217 = unsqueeze_763 = None
        mul_831: "f32[64]" = torch.ops.aten.mul.Tensor(sum_160, squeeze_10);  sum_160 = squeeze_10 = None
        convolution_backward_42 = torch.ops.aten.convolution_backward.default(mul_830, add_16, primals_20, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_830 = add_16 = primals_20 = None
        getitem_218: "f32[2, 16, 112, 112]" = convolution_backward_42[0]
        getitem_219: "f32[64, 16, 1, 1]" = convolution_backward_42[1];  convolution_backward_42 = None
        sum_161: "f32[16]" = torch.ops.aten.sum.dim_IntList(getitem_218, [0, 2, 3])
        sub_218: "f32[2, 16, 112, 112]" = torch.ops.aten.sub.Tensor(convolution_2, unsqueeze_766);  convolution_2 = unsqueeze_766 = None
        mul_832: "f32[2, 16, 112, 112]" = torch.ops.aten.mul.Tensor(getitem_218, sub_218)
        sum_162: "f32[16]" = torch.ops.aten.sum.dim_IntList(mul_832, [0, 2, 3]);  mul_832 = None
        mul_833: "f32[16]" = torch.ops.aten.mul.Tensor(sum_161, 3.985969387755102e-05)
        unsqueeze_767: "f32[1, 16]" = torch.ops.aten.unsqueeze.default(mul_833, 0);  mul_833 = None
        unsqueeze_768: "f32[1, 16, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_767, 2);  unsqueeze_767 = None
        unsqueeze_769: "f32[1, 16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_768, 3);  unsqueeze_768 = None
        mul_834: "f32[16]" = torch.ops.aten.mul.Tensor(sum_162, 3.985969387755102e-05)
        mul_835: "f32[16]" = torch.ops.aten.mul.Tensor(squeeze_7, squeeze_7)
        mul_836: "f32[16]" = torch.ops.aten.mul.Tensor(mul_834, mul_835);  mul_834 = mul_835 = None
        unsqueeze_770: "f32[1, 16]" = torch.ops.aten.unsqueeze.default(mul_836, 0);  mul_836 = None
        unsqueeze_771: "f32[1, 16, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_770, 2);  unsqueeze_770 = None
        unsqueeze_772: "f32[1, 16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_771, 3);  unsqueeze_771 = None
        mul_837: "f32[16]" = torch.ops.aten.mul.Tensor(squeeze_7, primals_18);  primals_18 = None
        unsqueeze_773: "f32[1, 16]" = torch.ops.aten.unsqueeze.default(mul_837, 0);  mul_837 = None
        unsqueeze_774: "f32[1, 16, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_773, 2);  unsqueeze_773 = None
        unsqueeze_775: "f32[1, 16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_774, 3);  unsqueeze_774 = None
        mul_838: "f32[2, 16, 112, 112]" = torch.ops.aten.mul.Tensor(sub_218, unsqueeze_772);  sub_218 = unsqueeze_772 = None
        sub_220: "f32[2, 16, 112, 112]" = torch.ops.aten.sub.Tensor(getitem_218, mul_838);  mul_838 = None
        sub_221: "f32[2, 16, 112, 112]" = torch.ops.aten.sub.Tensor(sub_220, unsqueeze_769);  sub_220 = unsqueeze_769 = None
        mul_839: "f32[2, 16, 112, 112]" = torch.ops.aten.mul.Tensor(sub_221, unsqueeze_775);  sub_221 = unsqueeze_775 = None
        mul_840: "f32[16]" = torch.ops.aten.mul.Tensor(sum_162, squeeze_7);  sum_162 = squeeze_7 = None
        convolution_backward_43 = torch.ops.aten.convolution_backward.default(mul_839, relu, primals_14, [0], [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [True, True, False]);  mul_839 = primals_14 = None
        getitem_221: "f32[2, 16, 112, 112]" = convolution_backward_43[0]
        getitem_222: "f32[16, 16, 1, 1]" = convolution_backward_43[1];  convolution_backward_43 = None
        le_38: "b8[2, 16, 112, 112]" = torch.ops.aten.le.Scalar(relu, 0);  relu = None
        where_66: "f32[2, 16, 112, 112]" = torch.ops.aten.where.self(le_38, full_default, getitem_221);  le_38 = getitem_221 = None
        sum_163: "f32[16]" = torch.ops.aten.sum.dim_IntList(where_66, [0, 2, 3])
        sub_222: "f32[2, 16, 112, 112]" = torch.ops.aten.sub.Tensor(convolution_1, unsqueeze_778);  convolution_1 = unsqueeze_778 = None
        mul_841: "f32[2, 16, 112, 112]" = torch.ops.aten.mul.Tensor(where_66, sub_222)
        sum_164: "f32[16]" = torch.ops.aten.sum.dim_IntList(mul_841, [0, 2, 3]);  mul_841 = None
        mul_842: "f32[16]" = torch.ops.aten.mul.Tensor(sum_163, 3.985969387755102e-05)
        unsqueeze_779: "f32[1, 16]" = torch.ops.aten.unsqueeze.default(mul_842, 0);  mul_842 = None
        unsqueeze_780: "f32[1, 16, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_779, 2);  unsqueeze_779 = None
        unsqueeze_781: "f32[1, 16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_780, 3);  unsqueeze_780 = None
        mul_843: "f32[16]" = torch.ops.aten.mul.Tensor(sum_164, 3.985969387755102e-05)
        mul_844: "f32[16]" = torch.ops.aten.mul.Tensor(squeeze_4, squeeze_4)
        mul_845: "f32[16]" = torch.ops.aten.mul.Tensor(mul_843, mul_844);  mul_843 = mul_844 = None
        unsqueeze_782: "f32[1, 16]" = torch.ops.aten.unsqueeze.default(mul_845, 0);  mul_845 = None
        unsqueeze_783: "f32[1, 16, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_782, 2);  unsqueeze_782 = None
        unsqueeze_784: "f32[1, 16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_783, 3);  unsqueeze_783 = None
        mul_846: "f32[16]" = torch.ops.aten.mul.Tensor(squeeze_4, primals_12);  primals_12 = None
        unsqueeze_785: "f32[1, 16]" = torch.ops.aten.unsqueeze.default(mul_846, 0);  mul_846 = None
        unsqueeze_786: "f32[1, 16, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_785, 2);  unsqueeze_785 = None
        unsqueeze_787: "f32[1, 16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_786, 3);  unsqueeze_786 = None
        mul_847: "f32[2, 16, 112, 112]" = torch.ops.aten.mul.Tensor(sub_222, unsqueeze_784);  sub_222 = unsqueeze_784 = None
        sub_224: "f32[2, 16, 112, 112]" = torch.ops.aten.sub.Tensor(where_66, mul_847);  where_66 = mul_847 = None
        sub_225: "f32[2, 16, 112, 112]" = torch.ops.aten.sub.Tensor(sub_224, unsqueeze_781);  sub_224 = unsqueeze_781 = None
        mul_848: "f32[2, 16, 112, 112]" = torch.ops.aten.mul.Tensor(sub_225, unsqueeze_787);  sub_225 = unsqueeze_787 = None
        mul_849: "f32[16]" = torch.ops.aten.mul.Tensor(sum_164, squeeze_4);  sum_164 = squeeze_4 = None
        convolution_backward_44 = torch.ops.aten.convolution_backward.default(mul_848, div, primals_8, [0], [1, 1], [1, 1], [1, 1], False, [0, 0], 16, [True, True, False]);  mul_848 = div = primals_8 = None
        getitem_224: "f32[2, 16, 112, 112]" = convolution_backward_44[0]
        getitem_225: "f32[16, 1, 3, 3]" = convolution_backward_44[1];  convolution_backward_44 = None
        add_322: "f32[2, 16, 112, 112]" = torch.ops.aten.add.Tensor(getitem_218, getitem_224);  getitem_218 = getitem_224 = None

        # Backward of forward node: File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:211 in _forward_impl, code: x = self.features(x)
        sub: "f32[2, 16, 112, 112]" = torch.ops.aten.sub.Tensor(convolution, getitem_1)
        mul: "f32[2, 16, 112, 112]" = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = None
        unsqueeze: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(primals_6, -1)
        unsqueeze_1: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze, -1);  unsqueeze = None
        mul_6: "f32[2, 16, 112, 112]" = torch.ops.aten.mul.Tensor(mul, unsqueeze_1);  mul = unsqueeze_1 = None
        unsqueeze_2: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(primals_7, -1);  primals_7 = None
        unsqueeze_3: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_2, -1);  unsqueeze_2 = None
        add_4: "f32[2, 16, 112, 112]" = torch.ops.aten.add.Tensor(mul_6, unsqueeze_3);  mul_6 = unsqueeze_3 = None
        le_39: "b8[2, 16, 112, 112]" = torch.ops.aten.le.Scalar(add_4, -3)
        lt_29: "b8[2, 16, 112, 112]" = torch.ops.aten.lt.Scalar(add_4, 3)
        div_59: "f32[2, 16, 112, 112]" = torch.ops.aten.div.Tensor(add_4, 3);  add_4 = None
        add_323: "f32[2, 16, 112, 112]" = torch.ops.aten.add.Tensor(div_59, 0.5);  div_59 = None
        mul_850: "f32[2, 16, 112, 112]" = torch.ops.aten.mul.Tensor(add_322, add_323);  add_323 = None
        where_67: "f32[2, 16, 112, 112]" = torch.ops.aten.where.self(lt_29, mul_850, add_322);  lt_29 = mul_850 = add_322 = None
        where_68: "f32[2, 16, 112, 112]" = torch.ops.aten.where.self(le_39, full_default, where_67);  le_39 = full_default = where_67 = None
        squeeze: "f32[16]" = torch.ops.aten.squeeze.dims(getitem_1, [0, 2, 3]);  getitem_1 = None
        unsqueeze_788: "f32[1, 16]" = torch.ops.aten.unsqueeze.default(squeeze, 0);  squeeze = None
        unsqueeze_789: "f32[1, 16, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_788, 2);  unsqueeze_788 = None
        unsqueeze_790: "f32[1, 16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_789, 3);  unsqueeze_789 = None
        sum_165: "f32[16]" = torch.ops.aten.sum.dim_IntList(where_68, [0, 2, 3])
        sub_226: "f32[2, 16, 112, 112]" = torch.ops.aten.sub.Tensor(convolution, unsqueeze_790);  convolution = unsqueeze_790 = None
        mul_851: "f32[2, 16, 112, 112]" = torch.ops.aten.mul.Tensor(where_68, sub_226)
        sum_166: "f32[16]" = torch.ops.aten.sum.dim_IntList(mul_851, [0, 2, 3]);  mul_851 = None
        mul_852: "f32[16]" = torch.ops.aten.mul.Tensor(sum_165, 3.985969387755102e-05)
        unsqueeze_791: "f32[1, 16]" = torch.ops.aten.unsqueeze.default(mul_852, 0);  mul_852 = None
        unsqueeze_792: "f32[1, 16, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_791, 2);  unsqueeze_791 = None
        unsqueeze_793: "f32[1, 16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_792, 3);  unsqueeze_792 = None
        mul_853: "f32[16]" = torch.ops.aten.mul.Tensor(sum_166, 3.985969387755102e-05)
        squeeze_1: "f32[16]" = torch.ops.aten.squeeze.dims(rsqrt, [0, 2, 3]);  rsqrt = None
        mul_854: "f32[16]" = torch.ops.aten.mul.Tensor(squeeze_1, squeeze_1)
        mul_855: "f32[16]" = torch.ops.aten.mul.Tensor(mul_853, mul_854);  mul_853 = mul_854 = None
        unsqueeze_794: "f32[1, 16]" = torch.ops.aten.unsqueeze.default(mul_855, 0);  mul_855 = None
        unsqueeze_795: "f32[1, 16, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_794, 2);  unsqueeze_794 = None
        unsqueeze_796: "f32[1, 16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_795, 3);  unsqueeze_795 = None
        mul_856: "f32[16]" = torch.ops.aten.mul.Tensor(squeeze_1, primals_6);  primals_6 = None
        unsqueeze_797: "f32[1, 16]" = torch.ops.aten.unsqueeze.default(mul_856, 0);  mul_856 = None
        unsqueeze_798: "f32[1, 16, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_797, 2);  unsqueeze_797 = None
        unsqueeze_799: "f32[1, 16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_798, 3);  unsqueeze_798 = None
        mul_857: "f32[2, 16, 112, 112]" = torch.ops.aten.mul.Tensor(sub_226, unsqueeze_796);  sub_226 = unsqueeze_796 = None
        sub_228: "f32[2, 16, 112, 112]" = torch.ops.aten.sub.Tensor(where_68, mul_857);  where_68 = mul_857 = None
        sub_229: "f32[2, 16, 112, 112]" = torch.ops.aten.sub.Tensor(sub_228, unsqueeze_793);  sub_228 = unsqueeze_793 = None
        mul_858: "f32[2, 16, 112, 112]" = torch.ops.aten.mul.Tensor(sub_229, unsqueeze_799);  sub_229 = unsqueeze_799 = None
        mul_859: "f32[16]" = torch.ops.aten.mul.Tensor(sum_166, squeeze_1);  sum_166 = squeeze_1 = None
        convolution_backward_45 = torch.ops.aten.convolution_backward.default(mul_858, primals_2, primals_1, [0], [2, 2], [1, 1], [1, 1], False, [0, 0], 1, [False, True, False]);  mul_858 = primals_2 = primals_1 = None
        getitem_228: "f32[16, 3, 3, 3]" = convolution_backward_45[1];  convolution_backward_45 = None
        return (getitem_228, None, None, None, None, mul_859, sum_165, getitem_225, None, None, None, mul_849, sum_163, getitem_222, None, None, None, mul_840, sum_161, getitem_219, None, None, None, mul_831, sum_159, getitem_216, None, None, None, mul_822, sum_157, getitem_213, None, None, None, mul_813, sum_155, getitem_210, None, None, None, mul_804, sum_153, getitem_207, None, None, None, mul_795, sum_151, getitem_204, None, None, None, mul_786, sum_149, getitem_201, None, None, None, mul_777, sum_147, getitem_198, None, None, None, mul_768, sum_145, view_98, view_96, view_94, view_92, getitem_195, None, None, None, mul_752, sum_136, getitem_192, None, None, None, mul_743, sum_134, getitem_189, None, None, None, mul_734, sum_132, view_90, view_88, view_86, view_84, getitem_186, None, None, None, mul_718, sum_123, getitem_183, None, None, None, mul_709, sum_121, getitem_180, None, None, None, mul_700, sum_119, view_82, view_80, view_78, view_76, getitem_177, None, None, None, mul_684, sum_110, getitem_174, None, None, None, mul_675, sum_108, getitem_171, None, None, None, mul_665, sum_106, getitem_168, None, None, None, mul_655, sum_104, getitem_165, None, None, None, mul_646, sum_102, getitem_162, None, None, None, mul_636, sum_100, getitem_159, None, None, None, mul_626, sum_98, getitem_156, None, None, None, mul_617, sum_96, getitem_153, None, None, None, mul_607, sum_94, getitem_150, None, None, None, mul_597, sum_92, getitem_147, None, None, None, mul_588, sum_90, getitem_144, None, None, None, mul_578, sum_88, getitem_141, None, None, None, mul_568, sum_86, getitem_138, None, None, None, mul_559, sum_84, getitem_135, None, None, None, mul_549, sum_82, view_74, view_72, view_70, view_68, getitem_132, None, None, None, mul_532, sum_73, getitem_129, None, None, None, mul_523, sum_71, getitem_126, None, None, None, mul_513, sum_69, view_66, view_64, view_62, view_60, getitem_123, None, None, None, mul_496, sum_60, getitem_120, None, None, None, mul_487, sum_58, getitem_117, None, None, None, mul_477, sum_56, view_58, view_56, view_54, view_52, getitem_114, None, None, None, mul_460, sum_47, getitem_111, None, None, None, mul_451, sum_45, getitem_108, None, None, None, mul_441, sum_43, view_50, view_48, view_46, view_44, getitem_105, None, None, None, mul_424, sum_34, getitem_102, None, None, None, mul_415, sum_32, getitem_99, None, None, None, mul_405, sum_30, view_42, view_40, view_38, view_36, getitem_96, None, None, None, mul_388, sum_21, getitem_93, None, None, None, mul_379, sum_19, mm_3, view_34, mm_1, view_33)

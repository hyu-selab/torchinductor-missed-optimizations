class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[8, 3, 3, 3]", arg1_1: "f32[1, 3, 224, 224]", arg2_1: "f32[8]", arg3_1: "f32[8]", arg4_1: "f32[8]", arg5_1: "f32[8]", arg6_1: "f32[8, 1, 3, 3]", arg7_1: "f32[8]", arg8_1: "f32[8]", arg9_1: "f32[8]", arg10_1: "f32[8]", arg11_1: "f32[16, 8, 1, 1]", arg12_1: "f32[16]", arg13_1: "f32[16]", arg14_1: "f32[16]", arg15_1: "f32[16]", arg16_1: "f32[16, 1, 3, 3]", arg17_1: "f32[16]", arg18_1: "f32[16]", arg19_1: "f32[16]", arg20_1: "f32[16]", arg21_1: "f32[32, 16, 1, 1]", arg22_1: "f32[32]", arg23_1: "f32[32]", arg24_1: "f32[32]", arg25_1: "f32[32]", arg26_1: "f32[32, 1, 3, 3]", arg27_1: "f32[32]", arg28_1: "f32[32]", arg29_1: "f32[32]", arg30_1: "f32[32]", arg31_1: "f32[32, 32, 1, 1]", arg32_1: "f32[32]", arg33_1: "f32[32]", arg34_1: "f32[32]", arg35_1: "f32[32]", arg36_1: "f32[32, 1, 3, 3]", arg37_1: "f32[32]", arg38_1: "f32[32]", arg39_1: "f32[32]", arg40_1: "f32[32]", arg41_1: "f32[64, 32, 1, 1]", arg42_1: "f32[64]", arg43_1: "f32[64]", arg44_1: "f32[64]", arg45_1: "f32[64]", arg46_1: "f32[64, 1, 3, 3]", arg47_1: "f32[64]", arg48_1: "f32[64]", arg49_1: "f32[64]", arg50_1: "f32[64]", arg51_1: "f32[64, 64, 1, 1]", arg52_1: "f32[64]", arg53_1: "f32[64]", arg54_1: "f32[64]", arg55_1: "f32[64]", arg56_1: "f32[64, 1, 3, 3]", arg57_1: "f32[64]", arg58_1: "f32[64]", arg59_1: "f32[64]", arg60_1: "f32[64]", arg61_1: "f32[128, 64, 1, 1]", arg62_1: "f32[128]", arg63_1: "f32[128]", arg64_1: "f32[128]", arg65_1: "f32[128]", arg66_1: "f32[128, 1, 5, 5]", arg67_1: "f32[128]", arg68_1: "f32[128]", arg69_1: "f32[128]", arg70_1: "f32[128]", arg71_1: "f32[128, 128, 1, 1]", arg72_1: "f32[128]", arg73_1: "f32[128]", arg74_1: "f32[128]", arg75_1: "f32[128]", arg76_1: "f32[128, 1, 5, 5]", arg77_1: "f32[128]", arg78_1: "f32[128]", arg79_1: "f32[128]", arg80_1: "f32[128]", arg81_1: "f32[128, 128, 1, 1]", arg82_1: "f32[128]", arg83_1: "f32[128]", arg84_1: "f32[128]", arg85_1: "f32[128]", arg86_1: "f32[128, 1, 5, 5]", arg87_1: "f32[128]", arg88_1: "f32[128]", arg89_1: "f32[128]", arg90_1: "f32[128]", arg91_1: "f32[128, 128, 1, 1]", arg92_1: "f32[128]", arg93_1: "f32[128]", arg94_1: "f32[128]", arg95_1: "f32[128]", arg96_1: "f32[128, 1, 5, 5]", arg97_1: "f32[128]", arg98_1: "f32[128]", arg99_1: "f32[128]", arg100_1: "f32[128]", arg101_1: "f32[128, 128, 1, 1]", arg102_1: "f32[128]", arg103_1: "f32[128]", arg104_1: "f32[128]", arg105_1: "f32[128]", arg106_1: "f32[128, 1, 5, 5]", arg107_1: "f32[128]", arg108_1: "f32[128]", arg109_1: "f32[128]", arg110_1: "f32[128]", arg111_1: "f32[128, 128, 1, 1]", arg112_1: "f32[128]", arg113_1: "f32[128]", arg114_1: "f32[128]", arg115_1: "f32[128]", arg116_1: "f32[128, 1, 5, 5]", arg117_1: "f32[128]", arg118_1: "f32[128]", arg119_1: "f32[128]", arg120_1: "f32[128]", arg121_1: "f32[32, 128, 1, 1]", arg122_1: "f32[32]", arg123_1: "f32[128, 32, 1, 1]", arg124_1: "f32[128]", arg125_1: "f32[256, 128, 1, 1]", arg126_1: "f32[256]", arg127_1: "f32[256]", arg128_1: "f32[256]", arg129_1: "f32[256]", arg130_1: "f32[256, 1, 5, 5]", arg131_1: "f32[256]", arg132_1: "f32[256]", arg133_1: "f32[256]", arg134_1: "f32[256]", arg135_1: "f32[64, 256, 1, 1]", arg136_1: "f32[64]", arg137_1: "f32[256, 64, 1, 1]", arg138_1: "f32[256]", arg139_1: "f32[256, 256, 1, 1]", arg140_1: "f32[256]", arg141_1: "f32[256]", arg142_1: "f32[256]", arg143_1: "f32[256]", arg144_1: "f32[1280, 256, 1, 1]", arg145_1: "f32[1280]", arg146_1: "f32[1000, 1280]", arg147_1: "f32[1000]"):
        # File: /workspace/work/survey/deps/timm/models/mobilenetv3.py:331 in forward_features, code: x = self.conv_stem(x)
        convolution: "f32[1, 8, 112, 112]" = torch.ops.aten.convolution.default(arg1_1, arg0_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 1);  arg1_1 = arg0_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        add: "f32[8]" = torch.ops.aten.add.Tensor(arg3_1, 1e-05);  arg3_1 = None
        rsqrt: "f32[8]" = torch.ops.aten.rsqrt.default(add);  add = None
        unsqueeze: "f32[8, 1]" = torch.ops.aten.unsqueeze.default(arg2_1, -1);  arg2_1 = None
        unsqueeze_1: "f32[8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze, -1);  unsqueeze = None
        unsqueeze_2: "f32[8, 1]" = torch.ops.aten.unsqueeze.default(rsqrt, -1);  rsqrt = None
        unsqueeze_3: "f32[8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_2, -1);  unsqueeze_2 = None
        sub: "f32[1, 8, 112, 112]" = torch.ops.aten.sub.Tensor(convolution, unsqueeze_1);  convolution = unsqueeze_1 = None
        mul: "f32[1, 8, 112, 112]" = torch.ops.aten.mul.Tensor(sub, unsqueeze_3);  sub = unsqueeze_3 = None
        unsqueeze_4: "f32[8, 1]" = torch.ops.aten.unsqueeze.default(arg4_1, -1);  arg4_1 = None
        unsqueeze_5: "f32[8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_4, -1);  unsqueeze_4 = None
        mul_1: "f32[1, 8, 112, 112]" = torch.ops.aten.mul.Tensor(mul, unsqueeze_5);  mul = unsqueeze_5 = None
        unsqueeze_6: "f32[8, 1]" = torch.ops.aten.unsqueeze.default(arg5_1, -1);  arg5_1 = None
        unsqueeze_7: "f32[8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_6, -1);  unsqueeze_6 = None
        add_1: "f32[1, 8, 112, 112]" = torch.ops.aten.add.Tensor(mul_1, unsqueeze_7);  mul_1 = unsqueeze_7 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        add_2: "f32[1, 8, 112, 112]" = torch.ops.aten.add.Tensor(add_1, 3)
        clamp_min: "f32[1, 8, 112, 112]" = torch.ops.aten.clamp_min.default(add_2, 0);  add_2 = None
        clamp_max: "f32[1, 8, 112, 112]" = torch.ops.aten.clamp_max.default(clamp_min, 6);  clamp_min = None
        mul_2: "f32[1, 8, 112, 112]" = torch.ops.aten.mul.Tensor(add_1, clamp_max);  add_1 = clamp_max = None
        div: "f32[1, 8, 112, 112]" = torch.ops.aten.div.Tensor(mul_2, 6);  mul_2 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:223 in forward, code: x = self.conv_dw(x)
        convolution_1: "f32[1, 8, 112, 112]" = torch.ops.aten.convolution.default(div, arg6_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 8);  div = arg6_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        add_3: "f32[8]" = torch.ops.aten.add.Tensor(arg8_1, 1e-05);  arg8_1 = None
        rsqrt_1: "f32[8]" = torch.ops.aten.rsqrt.default(add_3);  add_3 = None
        unsqueeze_8: "f32[8, 1]" = torch.ops.aten.unsqueeze.default(arg7_1, -1);  arg7_1 = None
        unsqueeze_9: "f32[8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_8, -1);  unsqueeze_8 = None
        unsqueeze_10: "f32[8, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_1, -1);  rsqrt_1 = None
        unsqueeze_11: "f32[8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_10, -1);  unsqueeze_10 = None
        sub_1: "f32[1, 8, 112, 112]" = torch.ops.aten.sub.Tensor(convolution_1, unsqueeze_9);  convolution_1 = unsqueeze_9 = None
        mul_3: "f32[1, 8, 112, 112]" = torch.ops.aten.mul.Tensor(sub_1, unsqueeze_11);  sub_1 = unsqueeze_11 = None
        unsqueeze_12: "f32[8, 1]" = torch.ops.aten.unsqueeze.default(arg9_1, -1);  arg9_1 = None
        unsqueeze_13: "f32[8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_12, -1);  unsqueeze_12 = None
        mul_4: "f32[1, 8, 112, 112]" = torch.ops.aten.mul.Tensor(mul_3, unsqueeze_13);  mul_3 = unsqueeze_13 = None
        unsqueeze_14: "f32[8, 1]" = torch.ops.aten.unsqueeze.default(arg10_1, -1);  arg10_1 = None
        unsqueeze_15: "f32[8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_14, -1);  unsqueeze_14 = None
        add_4: "f32[1, 8, 112, 112]" = torch.ops.aten.add.Tensor(mul_4, unsqueeze_15);  mul_4 = unsqueeze_15 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        add_5: "f32[1, 8, 112, 112]" = torch.ops.aten.add.Tensor(add_4, 3)
        clamp_min_1: "f32[1, 8, 112, 112]" = torch.ops.aten.clamp_min.default(add_5, 0);  add_5 = None
        clamp_max_1: "f32[1, 8, 112, 112]" = torch.ops.aten.clamp_max.default(clamp_min_1, 6);  clamp_min_1 = None
        mul_5: "f32[1, 8, 112, 112]" = torch.ops.aten.mul.Tensor(add_4, clamp_max_1);  add_4 = clamp_max_1 = None
        div_1: "f32[1, 8, 112, 112]" = torch.ops.aten.div.Tensor(mul_5, 6);  mul_5 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:227 in forward, code: x = self.conv_pw(x)
        convolution_2: "f32[1, 16, 112, 112]" = torch.ops.aten.convolution.default(div_1, arg11_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_1 = arg11_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        add_6: "f32[16]" = torch.ops.aten.add.Tensor(arg13_1, 1e-05);  arg13_1 = None
        rsqrt_2: "f32[16]" = torch.ops.aten.rsqrt.default(add_6);  add_6 = None
        unsqueeze_16: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg12_1, -1);  arg12_1 = None
        unsqueeze_17: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_16, -1);  unsqueeze_16 = None
        unsqueeze_18: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_2, -1);  rsqrt_2 = None
        unsqueeze_19: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_18, -1);  unsqueeze_18 = None
        sub_2: "f32[1, 16, 112, 112]" = torch.ops.aten.sub.Tensor(convolution_2, unsqueeze_17);  convolution_2 = unsqueeze_17 = None
        mul_6: "f32[1, 16, 112, 112]" = torch.ops.aten.mul.Tensor(sub_2, unsqueeze_19);  sub_2 = unsqueeze_19 = None
        unsqueeze_20: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg14_1, -1);  arg14_1 = None
        unsqueeze_21: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_20, -1);  unsqueeze_20 = None
        mul_7: "f32[1, 16, 112, 112]" = torch.ops.aten.mul.Tensor(mul_6, unsqueeze_21);  mul_6 = unsqueeze_21 = None
        unsqueeze_22: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg15_1, -1);  arg15_1 = None
        unsqueeze_23: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_22, -1);  unsqueeze_22 = None
        add_7: "f32[1, 16, 112, 112]" = torch.ops.aten.add.Tensor(mul_7, unsqueeze_23);  mul_7 = unsqueeze_23 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        add_8: "f32[1, 16, 112, 112]" = torch.ops.aten.add.Tensor(add_7, 3)
        clamp_min_2: "f32[1, 16, 112, 112]" = torch.ops.aten.clamp_min.default(add_8, 0);  add_8 = None
        clamp_max_2: "f32[1, 16, 112, 112]" = torch.ops.aten.clamp_max.default(clamp_min_2, 6);  clamp_min_2 = None
        mul_8: "f32[1, 16, 112, 112]" = torch.ops.aten.mul.Tensor(add_7, clamp_max_2);  add_7 = clamp_max_2 = None
        div_2: "f32[1, 16, 112, 112]" = torch.ops.aten.div.Tensor(mul_8, 6);  mul_8 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:223 in forward, code: x = self.conv_dw(x)
        convolution_3: "f32[1, 16, 56, 56]" = torch.ops.aten.convolution.default(div_2, arg16_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 16);  div_2 = arg16_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        add_9: "f32[16]" = torch.ops.aten.add.Tensor(arg18_1, 1e-05);  arg18_1 = None
        rsqrt_3: "f32[16]" = torch.ops.aten.rsqrt.default(add_9);  add_9 = None
        unsqueeze_24: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg17_1, -1);  arg17_1 = None
        unsqueeze_25: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_24, -1);  unsqueeze_24 = None
        unsqueeze_26: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_3, -1);  rsqrt_3 = None
        unsqueeze_27: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_26, -1);  unsqueeze_26 = None
        sub_3: "f32[1, 16, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_3, unsqueeze_25);  convolution_3 = unsqueeze_25 = None
        mul_9: "f32[1, 16, 56, 56]" = torch.ops.aten.mul.Tensor(sub_3, unsqueeze_27);  sub_3 = unsqueeze_27 = None
        unsqueeze_28: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg19_1, -1);  arg19_1 = None
        unsqueeze_29: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_28, -1);  unsqueeze_28 = None
        mul_10: "f32[1, 16, 56, 56]" = torch.ops.aten.mul.Tensor(mul_9, unsqueeze_29);  mul_9 = unsqueeze_29 = None
        unsqueeze_30: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg20_1, -1);  arg20_1 = None
        unsqueeze_31: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_30, -1);  unsqueeze_30 = None
        add_10: "f32[1, 16, 56, 56]" = torch.ops.aten.add.Tensor(mul_10, unsqueeze_31);  mul_10 = unsqueeze_31 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        add_11: "f32[1, 16, 56, 56]" = torch.ops.aten.add.Tensor(add_10, 3)
        clamp_min_3: "f32[1, 16, 56, 56]" = torch.ops.aten.clamp_min.default(add_11, 0);  add_11 = None
        clamp_max_3: "f32[1, 16, 56, 56]" = torch.ops.aten.clamp_max.default(clamp_min_3, 6);  clamp_min_3 = None
        mul_11: "f32[1, 16, 56, 56]" = torch.ops.aten.mul.Tensor(add_10, clamp_max_3);  add_10 = clamp_max_3 = None
        div_3: "f32[1, 16, 56, 56]" = torch.ops.aten.div.Tensor(mul_11, 6);  mul_11 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:227 in forward, code: x = self.conv_pw(x)
        convolution_4: "f32[1, 32, 56, 56]" = torch.ops.aten.convolution.default(div_3, arg21_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_3 = arg21_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        add_12: "f32[32]" = torch.ops.aten.add.Tensor(arg23_1, 1e-05);  arg23_1 = None
        rsqrt_4: "f32[32]" = torch.ops.aten.rsqrt.default(add_12);  add_12 = None
        unsqueeze_32: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg22_1, -1);  arg22_1 = None
        unsqueeze_33: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_32, -1);  unsqueeze_32 = None
        unsqueeze_34: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_4, -1);  rsqrt_4 = None
        unsqueeze_35: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_34, -1);  unsqueeze_34 = None
        sub_4: "f32[1, 32, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_4, unsqueeze_33);  convolution_4 = unsqueeze_33 = None
        mul_12: "f32[1, 32, 56, 56]" = torch.ops.aten.mul.Tensor(sub_4, unsqueeze_35);  sub_4 = unsqueeze_35 = None
        unsqueeze_36: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg24_1, -1);  arg24_1 = None
        unsqueeze_37: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_36, -1);  unsqueeze_36 = None
        mul_13: "f32[1, 32, 56, 56]" = torch.ops.aten.mul.Tensor(mul_12, unsqueeze_37);  mul_12 = unsqueeze_37 = None
        unsqueeze_38: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg25_1, -1);  arg25_1 = None
        unsqueeze_39: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_38, -1);  unsqueeze_38 = None
        add_13: "f32[1, 32, 56, 56]" = torch.ops.aten.add.Tensor(mul_13, unsqueeze_39);  mul_13 = unsqueeze_39 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        add_14: "f32[1, 32, 56, 56]" = torch.ops.aten.add.Tensor(add_13, 3)
        clamp_min_4: "f32[1, 32, 56, 56]" = torch.ops.aten.clamp_min.default(add_14, 0);  add_14 = None
        clamp_max_4: "f32[1, 32, 56, 56]" = torch.ops.aten.clamp_max.default(clamp_min_4, 6);  clamp_min_4 = None
        mul_14: "f32[1, 32, 56, 56]" = torch.ops.aten.mul.Tensor(add_13, clamp_max_4);  add_13 = clamp_max_4 = None
        div_4: "f32[1, 32, 56, 56]" = torch.ops.aten.div.Tensor(mul_14, 6);  mul_14 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:223 in forward, code: x = self.conv_dw(x)
        convolution_5: "f32[1, 32, 56, 56]" = torch.ops.aten.convolution.default(div_4, arg26_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 32);  div_4 = arg26_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        add_15: "f32[32]" = torch.ops.aten.add.Tensor(arg28_1, 1e-05);  arg28_1 = None
        rsqrt_5: "f32[32]" = torch.ops.aten.rsqrt.default(add_15);  add_15 = None
        unsqueeze_40: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg27_1, -1);  arg27_1 = None
        unsqueeze_41: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_40, -1);  unsqueeze_40 = None
        unsqueeze_42: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_5, -1);  rsqrt_5 = None
        unsqueeze_43: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_42, -1);  unsqueeze_42 = None
        sub_5: "f32[1, 32, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_5, unsqueeze_41);  convolution_5 = unsqueeze_41 = None
        mul_15: "f32[1, 32, 56, 56]" = torch.ops.aten.mul.Tensor(sub_5, unsqueeze_43);  sub_5 = unsqueeze_43 = None
        unsqueeze_44: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg29_1, -1);  arg29_1 = None
        unsqueeze_45: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_44, -1);  unsqueeze_44 = None
        mul_16: "f32[1, 32, 56, 56]" = torch.ops.aten.mul.Tensor(mul_15, unsqueeze_45);  mul_15 = unsqueeze_45 = None
        unsqueeze_46: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg30_1, -1);  arg30_1 = None
        unsqueeze_47: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_46, -1);  unsqueeze_46 = None
        add_16: "f32[1, 32, 56, 56]" = torch.ops.aten.add.Tensor(mul_16, unsqueeze_47);  mul_16 = unsqueeze_47 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        add_17: "f32[1, 32, 56, 56]" = torch.ops.aten.add.Tensor(add_16, 3)
        clamp_min_5: "f32[1, 32, 56, 56]" = torch.ops.aten.clamp_min.default(add_17, 0);  add_17 = None
        clamp_max_5: "f32[1, 32, 56, 56]" = torch.ops.aten.clamp_max.default(clamp_min_5, 6);  clamp_min_5 = None
        mul_17: "f32[1, 32, 56, 56]" = torch.ops.aten.mul.Tensor(add_16, clamp_max_5);  add_16 = clamp_max_5 = None
        div_5: "f32[1, 32, 56, 56]" = torch.ops.aten.div.Tensor(mul_17, 6);  mul_17 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:227 in forward, code: x = self.conv_pw(x)
        convolution_6: "f32[1, 32, 56, 56]" = torch.ops.aten.convolution.default(div_5, arg31_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_5 = arg31_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        add_18: "f32[32]" = torch.ops.aten.add.Tensor(arg33_1, 1e-05);  arg33_1 = None
        rsqrt_6: "f32[32]" = torch.ops.aten.rsqrt.default(add_18);  add_18 = None
        unsqueeze_48: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg32_1, -1);  arg32_1 = None
        unsqueeze_49: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_48, -1);  unsqueeze_48 = None
        unsqueeze_50: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_6, -1);  rsqrt_6 = None
        unsqueeze_51: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_50, -1);  unsqueeze_50 = None
        sub_6: "f32[1, 32, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_6, unsqueeze_49);  convolution_6 = unsqueeze_49 = None
        mul_18: "f32[1, 32, 56, 56]" = torch.ops.aten.mul.Tensor(sub_6, unsqueeze_51);  sub_6 = unsqueeze_51 = None
        unsqueeze_52: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg34_1, -1);  arg34_1 = None
        unsqueeze_53: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_52, -1);  unsqueeze_52 = None
        mul_19: "f32[1, 32, 56, 56]" = torch.ops.aten.mul.Tensor(mul_18, unsqueeze_53);  mul_18 = unsqueeze_53 = None
        unsqueeze_54: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg35_1, -1);  arg35_1 = None
        unsqueeze_55: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_54, -1);  unsqueeze_54 = None
        add_19: "f32[1, 32, 56, 56]" = torch.ops.aten.add.Tensor(mul_19, unsqueeze_55);  mul_19 = unsqueeze_55 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        add_20: "f32[1, 32, 56, 56]" = torch.ops.aten.add.Tensor(add_19, 3)
        clamp_min_6: "f32[1, 32, 56, 56]" = torch.ops.aten.clamp_min.default(add_20, 0);  add_20 = None
        clamp_max_6: "f32[1, 32, 56, 56]" = torch.ops.aten.clamp_max.default(clamp_min_6, 6);  clamp_min_6 = None
        mul_20: "f32[1, 32, 56, 56]" = torch.ops.aten.mul.Tensor(add_19, clamp_max_6);  add_19 = clamp_max_6 = None
        div_6: "f32[1, 32, 56, 56]" = torch.ops.aten.div.Tensor(mul_20, 6);  mul_20 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:223 in forward, code: x = self.conv_dw(x)
        convolution_7: "f32[1, 32, 28, 28]" = torch.ops.aten.convolution.default(div_6, arg36_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 32);  div_6 = arg36_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        add_21: "f32[32]" = torch.ops.aten.add.Tensor(arg38_1, 1e-05);  arg38_1 = None
        rsqrt_7: "f32[32]" = torch.ops.aten.rsqrt.default(add_21);  add_21 = None
        unsqueeze_56: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg37_1, -1);  arg37_1 = None
        unsqueeze_57: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_56, -1);  unsqueeze_56 = None
        unsqueeze_58: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_7, -1);  rsqrt_7 = None
        unsqueeze_59: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_58, -1);  unsqueeze_58 = None
        sub_7: "f32[1, 32, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_7, unsqueeze_57);  convolution_7 = unsqueeze_57 = None
        mul_21: "f32[1, 32, 28, 28]" = torch.ops.aten.mul.Tensor(sub_7, unsqueeze_59);  sub_7 = unsqueeze_59 = None
        unsqueeze_60: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg39_1, -1);  arg39_1 = None
        unsqueeze_61: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_60, -1);  unsqueeze_60 = None
        mul_22: "f32[1, 32, 28, 28]" = torch.ops.aten.mul.Tensor(mul_21, unsqueeze_61);  mul_21 = unsqueeze_61 = None
        unsqueeze_62: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg40_1, -1);  arg40_1 = None
        unsqueeze_63: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_62, -1);  unsqueeze_62 = None
        add_22: "f32[1, 32, 28, 28]" = torch.ops.aten.add.Tensor(mul_22, unsqueeze_63);  mul_22 = unsqueeze_63 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        add_23: "f32[1, 32, 28, 28]" = torch.ops.aten.add.Tensor(add_22, 3)
        clamp_min_7: "f32[1, 32, 28, 28]" = torch.ops.aten.clamp_min.default(add_23, 0);  add_23 = None
        clamp_max_7: "f32[1, 32, 28, 28]" = torch.ops.aten.clamp_max.default(clamp_min_7, 6);  clamp_min_7 = None
        mul_23: "f32[1, 32, 28, 28]" = torch.ops.aten.mul.Tensor(add_22, clamp_max_7);  add_22 = clamp_max_7 = None
        div_7: "f32[1, 32, 28, 28]" = torch.ops.aten.div.Tensor(mul_23, 6);  mul_23 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:227 in forward, code: x = self.conv_pw(x)
        convolution_8: "f32[1, 64, 28, 28]" = torch.ops.aten.convolution.default(div_7, arg41_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_7 = arg41_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        add_24: "f32[64]" = torch.ops.aten.add.Tensor(arg43_1, 1e-05);  arg43_1 = None
        rsqrt_8: "f32[64]" = torch.ops.aten.rsqrt.default(add_24);  add_24 = None
        unsqueeze_64: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg42_1, -1);  arg42_1 = None
        unsqueeze_65: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_64, -1);  unsqueeze_64 = None
        unsqueeze_66: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_8, -1);  rsqrt_8 = None
        unsqueeze_67: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_66, -1);  unsqueeze_66 = None
        sub_8: "f32[1, 64, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_8, unsqueeze_65);  convolution_8 = unsqueeze_65 = None
        mul_24: "f32[1, 64, 28, 28]" = torch.ops.aten.mul.Tensor(sub_8, unsqueeze_67);  sub_8 = unsqueeze_67 = None
        unsqueeze_68: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg44_1, -1);  arg44_1 = None
        unsqueeze_69: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_68, -1);  unsqueeze_68 = None
        mul_25: "f32[1, 64, 28, 28]" = torch.ops.aten.mul.Tensor(mul_24, unsqueeze_69);  mul_24 = unsqueeze_69 = None
        unsqueeze_70: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg45_1, -1);  arg45_1 = None
        unsqueeze_71: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_70, -1);  unsqueeze_70 = None
        add_25: "f32[1, 64, 28, 28]" = torch.ops.aten.add.Tensor(mul_25, unsqueeze_71);  mul_25 = unsqueeze_71 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        add_26: "f32[1, 64, 28, 28]" = torch.ops.aten.add.Tensor(add_25, 3)
        clamp_min_8: "f32[1, 64, 28, 28]" = torch.ops.aten.clamp_min.default(add_26, 0);  add_26 = None
        clamp_max_8: "f32[1, 64, 28, 28]" = torch.ops.aten.clamp_max.default(clamp_min_8, 6);  clamp_min_8 = None
        mul_26: "f32[1, 64, 28, 28]" = torch.ops.aten.mul.Tensor(add_25, clamp_max_8);  add_25 = clamp_max_8 = None
        div_8: "f32[1, 64, 28, 28]" = torch.ops.aten.div.Tensor(mul_26, 6);  mul_26 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:223 in forward, code: x = self.conv_dw(x)
        convolution_9: "f32[1, 64, 28, 28]" = torch.ops.aten.convolution.default(div_8, arg46_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 64);  div_8 = arg46_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        add_27: "f32[64]" = torch.ops.aten.add.Tensor(arg48_1, 1e-05);  arg48_1 = None
        rsqrt_9: "f32[64]" = torch.ops.aten.rsqrt.default(add_27);  add_27 = None
        unsqueeze_72: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg47_1, -1);  arg47_1 = None
        unsqueeze_73: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_72, -1);  unsqueeze_72 = None
        unsqueeze_74: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_9, -1);  rsqrt_9 = None
        unsqueeze_75: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_74, -1);  unsqueeze_74 = None
        sub_9: "f32[1, 64, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_9, unsqueeze_73);  convolution_9 = unsqueeze_73 = None
        mul_27: "f32[1, 64, 28, 28]" = torch.ops.aten.mul.Tensor(sub_9, unsqueeze_75);  sub_9 = unsqueeze_75 = None
        unsqueeze_76: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg49_1, -1);  arg49_1 = None
        unsqueeze_77: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_76, -1);  unsqueeze_76 = None
        mul_28: "f32[1, 64, 28, 28]" = torch.ops.aten.mul.Tensor(mul_27, unsqueeze_77);  mul_27 = unsqueeze_77 = None
        unsqueeze_78: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg50_1, -1);  arg50_1 = None
        unsqueeze_79: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_78, -1);  unsqueeze_78 = None
        add_28: "f32[1, 64, 28, 28]" = torch.ops.aten.add.Tensor(mul_28, unsqueeze_79);  mul_28 = unsqueeze_79 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        add_29: "f32[1, 64, 28, 28]" = torch.ops.aten.add.Tensor(add_28, 3)
        clamp_min_9: "f32[1, 64, 28, 28]" = torch.ops.aten.clamp_min.default(add_29, 0);  add_29 = None
        clamp_max_9: "f32[1, 64, 28, 28]" = torch.ops.aten.clamp_max.default(clamp_min_9, 6);  clamp_min_9 = None
        mul_29: "f32[1, 64, 28, 28]" = torch.ops.aten.mul.Tensor(add_28, clamp_max_9);  add_28 = clamp_max_9 = None
        div_9: "f32[1, 64, 28, 28]" = torch.ops.aten.div.Tensor(mul_29, 6);  mul_29 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:227 in forward, code: x = self.conv_pw(x)
        convolution_10: "f32[1, 64, 28, 28]" = torch.ops.aten.convolution.default(div_9, arg51_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_9 = arg51_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        add_30: "f32[64]" = torch.ops.aten.add.Tensor(arg53_1, 1e-05);  arg53_1 = None
        rsqrt_10: "f32[64]" = torch.ops.aten.rsqrt.default(add_30);  add_30 = None
        unsqueeze_80: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg52_1, -1);  arg52_1 = None
        unsqueeze_81: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_80, -1);  unsqueeze_80 = None
        unsqueeze_82: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_10, -1);  rsqrt_10 = None
        unsqueeze_83: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_82, -1);  unsqueeze_82 = None
        sub_10: "f32[1, 64, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_10, unsqueeze_81);  convolution_10 = unsqueeze_81 = None
        mul_30: "f32[1, 64, 28, 28]" = torch.ops.aten.mul.Tensor(sub_10, unsqueeze_83);  sub_10 = unsqueeze_83 = None
        unsqueeze_84: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg54_1, -1);  arg54_1 = None
        unsqueeze_85: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_84, -1);  unsqueeze_84 = None
        mul_31: "f32[1, 64, 28, 28]" = torch.ops.aten.mul.Tensor(mul_30, unsqueeze_85);  mul_30 = unsqueeze_85 = None
        unsqueeze_86: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg55_1, -1);  arg55_1 = None
        unsqueeze_87: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_86, -1);  unsqueeze_86 = None
        add_31: "f32[1, 64, 28, 28]" = torch.ops.aten.add.Tensor(mul_31, unsqueeze_87);  mul_31 = unsqueeze_87 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        add_32: "f32[1, 64, 28, 28]" = torch.ops.aten.add.Tensor(add_31, 3)
        clamp_min_10: "f32[1, 64, 28, 28]" = torch.ops.aten.clamp_min.default(add_32, 0);  add_32 = None
        clamp_max_10: "f32[1, 64, 28, 28]" = torch.ops.aten.clamp_max.default(clamp_min_10, 6);  clamp_min_10 = None
        mul_32: "f32[1, 64, 28, 28]" = torch.ops.aten.mul.Tensor(add_31, clamp_max_10);  add_31 = clamp_max_10 = None
        div_10: "f32[1, 64, 28, 28]" = torch.ops.aten.div.Tensor(mul_32, 6);  mul_32 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:223 in forward, code: x = self.conv_dw(x)
        convolution_11: "f32[1, 64, 14, 14]" = torch.ops.aten.convolution.default(div_10, arg56_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 64);  div_10 = arg56_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        add_33: "f32[64]" = torch.ops.aten.add.Tensor(arg58_1, 1e-05);  arg58_1 = None
        rsqrt_11: "f32[64]" = torch.ops.aten.rsqrt.default(add_33);  add_33 = None
        unsqueeze_88: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg57_1, -1);  arg57_1 = None
        unsqueeze_89: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_88, -1);  unsqueeze_88 = None
        unsqueeze_90: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_11, -1);  rsqrt_11 = None
        unsqueeze_91: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_90, -1);  unsqueeze_90 = None
        sub_11: "f32[1, 64, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_11, unsqueeze_89);  convolution_11 = unsqueeze_89 = None
        mul_33: "f32[1, 64, 14, 14]" = torch.ops.aten.mul.Tensor(sub_11, unsqueeze_91);  sub_11 = unsqueeze_91 = None
        unsqueeze_92: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg59_1, -1);  arg59_1 = None
        unsqueeze_93: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_92, -1);  unsqueeze_92 = None
        mul_34: "f32[1, 64, 14, 14]" = torch.ops.aten.mul.Tensor(mul_33, unsqueeze_93);  mul_33 = unsqueeze_93 = None
        unsqueeze_94: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg60_1, -1);  arg60_1 = None
        unsqueeze_95: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_94, -1);  unsqueeze_94 = None
        add_34: "f32[1, 64, 14, 14]" = torch.ops.aten.add.Tensor(mul_34, unsqueeze_95);  mul_34 = unsqueeze_95 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        add_35: "f32[1, 64, 14, 14]" = torch.ops.aten.add.Tensor(add_34, 3)
        clamp_min_11: "f32[1, 64, 14, 14]" = torch.ops.aten.clamp_min.default(add_35, 0);  add_35 = None
        clamp_max_11: "f32[1, 64, 14, 14]" = torch.ops.aten.clamp_max.default(clamp_min_11, 6);  clamp_min_11 = None
        mul_35: "f32[1, 64, 14, 14]" = torch.ops.aten.mul.Tensor(add_34, clamp_max_11);  add_34 = clamp_max_11 = None
        div_11: "f32[1, 64, 14, 14]" = torch.ops.aten.div.Tensor(mul_35, 6);  mul_35 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:227 in forward, code: x = self.conv_pw(x)
        convolution_12: "f32[1, 128, 14, 14]" = torch.ops.aten.convolution.default(div_11, arg61_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_11 = arg61_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        add_36: "f32[128]" = torch.ops.aten.add.Tensor(arg63_1, 1e-05);  arg63_1 = None
        rsqrt_12: "f32[128]" = torch.ops.aten.rsqrt.default(add_36);  add_36 = None
        unsqueeze_96: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg62_1, -1);  arg62_1 = None
        unsqueeze_97: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_96, -1);  unsqueeze_96 = None
        unsqueeze_98: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_12, -1);  rsqrt_12 = None
        unsqueeze_99: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_98, -1);  unsqueeze_98 = None
        sub_12: "f32[1, 128, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_12, unsqueeze_97);  convolution_12 = unsqueeze_97 = None
        mul_36: "f32[1, 128, 14, 14]" = torch.ops.aten.mul.Tensor(sub_12, unsqueeze_99);  sub_12 = unsqueeze_99 = None
        unsqueeze_100: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg64_1, -1);  arg64_1 = None
        unsqueeze_101: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_100, -1);  unsqueeze_100 = None
        mul_37: "f32[1, 128, 14, 14]" = torch.ops.aten.mul.Tensor(mul_36, unsqueeze_101);  mul_36 = unsqueeze_101 = None
        unsqueeze_102: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg65_1, -1);  arg65_1 = None
        unsqueeze_103: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_102, -1);  unsqueeze_102 = None
        add_37: "f32[1, 128, 14, 14]" = torch.ops.aten.add.Tensor(mul_37, unsqueeze_103);  mul_37 = unsqueeze_103 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        add_38: "f32[1, 128, 14, 14]" = torch.ops.aten.add.Tensor(add_37, 3)
        clamp_min_12: "f32[1, 128, 14, 14]" = torch.ops.aten.clamp_min.default(add_38, 0);  add_38 = None
        clamp_max_12: "f32[1, 128, 14, 14]" = torch.ops.aten.clamp_max.default(clamp_min_12, 6);  clamp_min_12 = None
        mul_38: "f32[1, 128, 14, 14]" = torch.ops.aten.mul.Tensor(add_37, clamp_max_12);  add_37 = clamp_max_12 = None
        div_12: "f32[1, 128, 14, 14]" = torch.ops.aten.div.Tensor(mul_38, 6);  mul_38 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:223 in forward, code: x = self.conv_dw(x)
        convolution_13: "f32[1, 128, 14, 14]" = torch.ops.aten.convolution.default(div_12, arg66_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 128);  div_12 = arg66_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        add_39: "f32[128]" = torch.ops.aten.add.Tensor(arg68_1, 1e-05);  arg68_1 = None
        rsqrt_13: "f32[128]" = torch.ops.aten.rsqrt.default(add_39);  add_39 = None
        unsqueeze_104: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg67_1, -1);  arg67_1 = None
        unsqueeze_105: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_104, -1);  unsqueeze_104 = None
        unsqueeze_106: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_13, -1);  rsqrt_13 = None
        unsqueeze_107: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_106, -1);  unsqueeze_106 = None
        sub_13: "f32[1, 128, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_13, unsqueeze_105);  convolution_13 = unsqueeze_105 = None
        mul_39: "f32[1, 128, 14, 14]" = torch.ops.aten.mul.Tensor(sub_13, unsqueeze_107);  sub_13 = unsqueeze_107 = None
        unsqueeze_108: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg69_1, -1);  arg69_1 = None
        unsqueeze_109: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_108, -1);  unsqueeze_108 = None
        mul_40: "f32[1, 128, 14, 14]" = torch.ops.aten.mul.Tensor(mul_39, unsqueeze_109);  mul_39 = unsqueeze_109 = None
        unsqueeze_110: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg70_1, -1);  arg70_1 = None
        unsqueeze_111: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_110, -1);  unsqueeze_110 = None
        add_40: "f32[1, 128, 14, 14]" = torch.ops.aten.add.Tensor(mul_40, unsqueeze_111);  mul_40 = unsqueeze_111 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        add_41: "f32[1, 128, 14, 14]" = torch.ops.aten.add.Tensor(add_40, 3)
        clamp_min_13: "f32[1, 128, 14, 14]" = torch.ops.aten.clamp_min.default(add_41, 0);  add_41 = None
        clamp_max_13: "f32[1, 128, 14, 14]" = torch.ops.aten.clamp_max.default(clamp_min_13, 6);  clamp_min_13 = None
        mul_41: "f32[1, 128, 14, 14]" = torch.ops.aten.mul.Tensor(add_40, clamp_max_13);  add_40 = clamp_max_13 = None
        div_13: "f32[1, 128, 14, 14]" = torch.ops.aten.div.Tensor(mul_41, 6);  mul_41 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:227 in forward, code: x = self.conv_pw(x)
        convolution_14: "f32[1, 128, 14, 14]" = torch.ops.aten.convolution.default(div_13, arg71_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_13 = arg71_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        add_42: "f32[128]" = torch.ops.aten.add.Tensor(arg73_1, 1e-05);  arg73_1 = None
        rsqrt_14: "f32[128]" = torch.ops.aten.rsqrt.default(add_42);  add_42 = None
        unsqueeze_112: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg72_1, -1);  arg72_1 = None
        unsqueeze_113: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_112, -1);  unsqueeze_112 = None
        unsqueeze_114: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_14, -1);  rsqrt_14 = None
        unsqueeze_115: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_114, -1);  unsqueeze_114 = None
        sub_14: "f32[1, 128, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_14, unsqueeze_113);  convolution_14 = unsqueeze_113 = None
        mul_42: "f32[1, 128, 14, 14]" = torch.ops.aten.mul.Tensor(sub_14, unsqueeze_115);  sub_14 = unsqueeze_115 = None
        unsqueeze_116: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg74_1, -1);  arg74_1 = None
        unsqueeze_117: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_116, -1);  unsqueeze_116 = None
        mul_43: "f32[1, 128, 14, 14]" = torch.ops.aten.mul.Tensor(mul_42, unsqueeze_117);  mul_42 = unsqueeze_117 = None
        unsqueeze_118: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg75_1, -1);  arg75_1 = None
        unsqueeze_119: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_118, -1);  unsqueeze_118 = None
        add_43: "f32[1, 128, 14, 14]" = torch.ops.aten.add.Tensor(mul_43, unsqueeze_119);  mul_43 = unsqueeze_119 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        add_44: "f32[1, 128, 14, 14]" = torch.ops.aten.add.Tensor(add_43, 3)
        clamp_min_14: "f32[1, 128, 14, 14]" = torch.ops.aten.clamp_min.default(add_44, 0);  add_44 = None
        clamp_max_14: "f32[1, 128, 14, 14]" = torch.ops.aten.clamp_max.default(clamp_min_14, 6);  clamp_min_14 = None
        mul_44: "f32[1, 128, 14, 14]" = torch.ops.aten.mul.Tensor(add_43, clamp_max_14);  add_43 = clamp_max_14 = None
        div_14: "f32[1, 128, 14, 14]" = torch.ops.aten.div.Tensor(mul_44, 6);  mul_44 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:223 in forward, code: x = self.conv_dw(x)
        convolution_15: "f32[1, 128, 14, 14]" = torch.ops.aten.convolution.default(div_14, arg76_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 128);  div_14 = arg76_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        add_45: "f32[128]" = torch.ops.aten.add.Tensor(arg78_1, 1e-05);  arg78_1 = None
        rsqrt_15: "f32[128]" = torch.ops.aten.rsqrt.default(add_45);  add_45 = None
        unsqueeze_120: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg77_1, -1);  arg77_1 = None
        unsqueeze_121: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_120, -1);  unsqueeze_120 = None
        unsqueeze_122: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_15, -1);  rsqrt_15 = None
        unsqueeze_123: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_122, -1);  unsqueeze_122 = None
        sub_15: "f32[1, 128, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_15, unsqueeze_121);  convolution_15 = unsqueeze_121 = None
        mul_45: "f32[1, 128, 14, 14]" = torch.ops.aten.mul.Tensor(sub_15, unsqueeze_123);  sub_15 = unsqueeze_123 = None
        unsqueeze_124: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg79_1, -1);  arg79_1 = None
        unsqueeze_125: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_124, -1);  unsqueeze_124 = None
        mul_46: "f32[1, 128, 14, 14]" = torch.ops.aten.mul.Tensor(mul_45, unsqueeze_125);  mul_45 = unsqueeze_125 = None
        unsqueeze_126: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg80_1, -1);  arg80_1 = None
        unsqueeze_127: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_126, -1);  unsqueeze_126 = None
        add_46: "f32[1, 128, 14, 14]" = torch.ops.aten.add.Tensor(mul_46, unsqueeze_127);  mul_46 = unsqueeze_127 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        add_47: "f32[1, 128, 14, 14]" = torch.ops.aten.add.Tensor(add_46, 3)
        clamp_min_15: "f32[1, 128, 14, 14]" = torch.ops.aten.clamp_min.default(add_47, 0);  add_47 = None
        clamp_max_15: "f32[1, 128, 14, 14]" = torch.ops.aten.clamp_max.default(clamp_min_15, 6);  clamp_min_15 = None
        mul_47: "f32[1, 128, 14, 14]" = torch.ops.aten.mul.Tensor(add_46, clamp_max_15);  add_46 = clamp_max_15 = None
        div_15: "f32[1, 128, 14, 14]" = torch.ops.aten.div.Tensor(mul_47, 6);  mul_47 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:227 in forward, code: x = self.conv_pw(x)
        convolution_16: "f32[1, 128, 14, 14]" = torch.ops.aten.convolution.default(div_15, arg81_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_15 = arg81_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        add_48: "f32[128]" = torch.ops.aten.add.Tensor(arg83_1, 1e-05);  arg83_1 = None
        rsqrt_16: "f32[128]" = torch.ops.aten.rsqrt.default(add_48);  add_48 = None
        unsqueeze_128: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg82_1, -1);  arg82_1 = None
        unsqueeze_129: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_128, -1);  unsqueeze_128 = None
        unsqueeze_130: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_16, -1);  rsqrt_16 = None
        unsqueeze_131: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_130, -1);  unsqueeze_130 = None
        sub_16: "f32[1, 128, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_16, unsqueeze_129);  convolution_16 = unsqueeze_129 = None
        mul_48: "f32[1, 128, 14, 14]" = torch.ops.aten.mul.Tensor(sub_16, unsqueeze_131);  sub_16 = unsqueeze_131 = None
        unsqueeze_132: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg84_1, -1);  arg84_1 = None
        unsqueeze_133: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_132, -1);  unsqueeze_132 = None
        mul_49: "f32[1, 128, 14, 14]" = torch.ops.aten.mul.Tensor(mul_48, unsqueeze_133);  mul_48 = unsqueeze_133 = None
        unsqueeze_134: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg85_1, -1);  arg85_1 = None
        unsqueeze_135: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_134, -1);  unsqueeze_134 = None
        add_49: "f32[1, 128, 14, 14]" = torch.ops.aten.add.Tensor(mul_49, unsqueeze_135);  mul_49 = unsqueeze_135 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        add_50: "f32[1, 128, 14, 14]" = torch.ops.aten.add.Tensor(add_49, 3)
        clamp_min_16: "f32[1, 128, 14, 14]" = torch.ops.aten.clamp_min.default(add_50, 0);  add_50 = None
        clamp_max_16: "f32[1, 128, 14, 14]" = torch.ops.aten.clamp_max.default(clamp_min_16, 6);  clamp_min_16 = None
        mul_50: "f32[1, 128, 14, 14]" = torch.ops.aten.mul.Tensor(add_49, clamp_max_16);  add_49 = clamp_max_16 = None
        div_16: "f32[1, 128, 14, 14]" = torch.ops.aten.div.Tensor(mul_50, 6);  mul_50 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:223 in forward, code: x = self.conv_dw(x)
        convolution_17: "f32[1, 128, 14, 14]" = torch.ops.aten.convolution.default(div_16, arg86_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 128);  div_16 = arg86_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        add_51: "f32[128]" = torch.ops.aten.add.Tensor(arg88_1, 1e-05);  arg88_1 = None
        rsqrt_17: "f32[128]" = torch.ops.aten.rsqrt.default(add_51);  add_51 = None
        unsqueeze_136: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg87_1, -1);  arg87_1 = None
        unsqueeze_137: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_136, -1);  unsqueeze_136 = None
        unsqueeze_138: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_17, -1);  rsqrt_17 = None
        unsqueeze_139: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_138, -1);  unsqueeze_138 = None
        sub_17: "f32[1, 128, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_17, unsqueeze_137);  convolution_17 = unsqueeze_137 = None
        mul_51: "f32[1, 128, 14, 14]" = torch.ops.aten.mul.Tensor(sub_17, unsqueeze_139);  sub_17 = unsqueeze_139 = None
        unsqueeze_140: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg89_1, -1);  arg89_1 = None
        unsqueeze_141: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_140, -1);  unsqueeze_140 = None
        mul_52: "f32[1, 128, 14, 14]" = torch.ops.aten.mul.Tensor(mul_51, unsqueeze_141);  mul_51 = unsqueeze_141 = None
        unsqueeze_142: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg90_1, -1);  arg90_1 = None
        unsqueeze_143: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_142, -1);  unsqueeze_142 = None
        add_52: "f32[1, 128, 14, 14]" = torch.ops.aten.add.Tensor(mul_52, unsqueeze_143);  mul_52 = unsqueeze_143 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        add_53: "f32[1, 128, 14, 14]" = torch.ops.aten.add.Tensor(add_52, 3)
        clamp_min_17: "f32[1, 128, 14, 14]" = torch.ops.aten.clamp_min.default(add_53, 0);  add_53 = None
        clamp_max_17: "f32[1, 128, 14, 14]" = torch.ops.aten.clamp_max.default(clamp_min_17, 6);  clamp_min_17 = None
        mul_53: "f32[1, 128, 14, 14]" = torch.ops.aten.mul.Tensor(add_52, clamp_max_17);  add_52 = clamp_max_17 = None
        div_17: "f32[1, 128, 14, 14]" = torch.ops.aten.div.Tensor(mul_53, 6);  mul_53 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:227 in forward, code: x = self.conv_pw(x)
        convolution_18: "f32[1, 128, 14, 14]" = torch.ops.aten.convolution.default(div_17, arg91_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_17 = arg91_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        add_54: "f32[128]" = torch.ops.aten.add.Tensor(arg93_1, 1e-05);  arg93_1 = None
        rsqrt_18: "f32[128]" = torch.ops.aten.rsqrt.default(add_54);  add_54 = None
        unsqueeze_144: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg92_1, -1);  arg92_1 = None
        unsqueeze_145: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_144, -1);  unsqueeze_144 = None
        unsqueeze_146: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_18, -1);  rsqrt_18 = None
        unsqueeze_147: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_146, -1);  unsqueeze_146 = None
        sub_18: "f32[1, 128, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_18, unsqueeze_145);  convolution_18 = unsqueeze_145 = None
        mul_54: "f32[1, 128, 14, 14]" = torch.ops.aten.mul.Tensor(sub_18, unsqueeze_147);  sub_18 = unsqueeze_147 = None
        unsqueeze_148: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg94_1, -1);  arg94_1 = None
        unsqueeze_149: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_148, -1);  unsqueeze_148 = None
        mul_55: "f32[1, 128, 14, 14]" = torch.ops.aten.mul.Tensor(mul_54, unsqueeze_149);  mul_54 = unsqueeze_149 = None
        unsqueeze_150: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg95_1, -1);  arg95_1 = None
        unsqueeze_151: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_150, -1);  unsqueeze_150 = None
        add_55: "f32[1, 128, 14, 14]" = torch.ops.aten.add.Tensor(mul_55, unsqueeze_151);  mul_55 = unsqueeze_151 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        add_56: "f32[1, 128, 14, 14]" = torch.ops.aten.add.Tensor(add_55, 3)
        clamp_min_18: "f32[1, 128, 14, 14]" = torch.ops.aten.clamp_min.default(add_56, 0);  add_56 = None
        clamp_max_18: "f32[1, 128, 14, 14]" = torch.ops.aten.clamp_max.default(clamp_min_18, 6);  clamp_min_18 = None
        mul_56: "f32[1, 128, 14, 14]" = torch.ops.aten.mul.Tensor(add_55, clamp_max_18);  add_55 = clamp_max_18 = None
        div_18: "f32[1, 128, 14, 14]" = torch.ops.aten.div.Tensor(mul_56, 6);  mul_56 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:223 in forward, code: x = self.conv_dw(x)
        convolution_19: "f32[1, 128, 14, 14]" = torch.ops.aten.convolution.default(div_18, arg96_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 128);  div_18 = arg96_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        add_57: "f32[128]" = torch.ops.aten.add.Tensor(arg98_1, 1e-05);  arg98_1 = None
        rsqrt_19: "f32[128]" = torch.ops.aten.rsqrt.default(add_57);  add_57 = None
        unsqueeze_152: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg97_1, -1);  arg97_1 = None
        unsqueeze_153: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_152, -1);  unsqueeze_152 = None
        unsqueeze_154: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_19, -1);  rsqrt_19 = None
        unsqueeze_155: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_154, -1);  unsqueeze_154 = None
        sub_19: "f32[1, 128, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_19, unsqueeze_153);  convolution_19 = unsqueeze_153 = None
        mul_57: "f32[1, 128, 14, 14]" = torch.ops.aten.mul.Tensor(sub_19, unsqueeze_155);  sub_19 = unsqueeze_155 = None
        unsqueeze_156: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg99_1, -1);  arg99_1 = None
        unsqueeze_157: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_156, -1);  unsqueeze_156 = None
        mul_58: "f32[1, 128, 14, 14]" = torch.ops.aten.mul.Tensor(mul_57, unsqueeze_157);  mul_57 = unsqueeze_157 = None
        unsqueeze_158: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg100_1, -1);  arg100_1 = None
        unsqueeze_159: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_158, -1);  unsqueeze_158 = None
        add_58: "f32[1, 128, 14, 14]" = torch.ops.aten.add.Tensor(mul_58, unsqueeze_159);  mul_58 = unsqueeze_159 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        add_59: "f32[1, 128, 14, 14]" = torch.ops.aten.add.Tensor(add_58, 3)
        clamp_min_19: "f32[1, 128, 14, 14]" = torch.ops.aten.clamp_min.default(add_59, 0);  add_59 = None
        clamp_max_19: "f32[1, 128, 14, 14]" = torch.ops.aten.clamp_max.default(clamp_min_19, 6);  clamp_min_19 = None
        mul_59: "f32[1, 128, 14, 14]" = torch.ops.aten.mul.Tensor(add_58, clamp_max_19);  add_58 = clamp_max_19 = None
        div_19: "f32[1, 128, 14, 14]" = torch.ops.aten.div.Tensor(mul_59, 6);  mul_59 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:227 in forward, code: x = self.conv_pw(x)
        convolution_20: "f32[1, 128, 14, 14]" = torch.ops.aten.convolution.default(div_19, arg101_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_19 = arg101_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        add_60: "f32[128]" = torch.ops.aten.add.Tensor(arg103_1, 1e-05);  arg103_1 = None
        rsqrt_20: "f32[128]" = torch.ops.aten.rsqrt.default(add_60);  add_60 = None
        unsqueeze_160: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg102_1, -1);  arg102_1 = None
        unsqueeze_161: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_160, -1);  unsqueeze_160 = None
        unsqueeze_162: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_20, -1);  rsqrt_20 = None
        unsqueeze_163: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_162, -1);  unsqueeze_162 = None
        sub_20: "f32[1, 128, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_20, unsqueeze_161);  convolution_20 = unsqueeze_161 = None
        mul_60: "f32[1, 128, 14, 14]" = torch.ops.aten.mul.Tensor(sub_20, unsqueeze_163);  sub_20 = unsqueeze_163 = None
        unsqueeze_164: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg104_1, -1);  arg104_1 = None
        unsqueeze_165: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_164, -1);  unsqueeze_164 = None
        mul_61: "f32[1, 128, 14, 14]" = torch.ops.aten.mul.Tensor(mul_60, unsqueeze_165);  mul_60 = unsqueeze_165 = None
        unsqueeze_166: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg105_1, -1);  arg105_1 = None
        unsqueeze_167: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_166, -1);  unsqueeze_166 = None
        add_61: "f32[1, 128, 14, 14]" = torch.ops.aten.add.Tensor(mul_61, unsqueeze_167);  mul_61 = unsqueeze_167 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        add_62: "f32[1, 128, 14, 14]" = torch.ops.aten.add.Tensor(add_61, 3)
        clamp_min_20: "f32[1, 128, 14, 14]" = torch.ops.aten.clamp_min.default(add_62, 0);  add_62 = None
        clamp_max_20: "f32[1, 128, 14, 14]" = torch.ops.aten.clamp_max.default(clamp_min_20, 6);  clamp_min_20 = None
        mul_62: "f32[1, 128, 14, 14]" = torch.ops.aten.mul.Tensor(add_61, clamp_max_20);  add_61 = clamp_max_20 = None
        div_20: "f32[1, 128, 14, 14]" = torch.ops.aten.div.Tensor(mul_62, 6);  mul_62 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:223 in forward, code: x = self.conv_dw(x)
        convolution_21: "f32[1, 128, 14, 14]" = torch.ops.aten.convolution.default(div_20, arg106_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 128);  div_20 = arg106_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        add_63: "f32[128]" = torch.ops.aten.add.Tensor(arg108_1, 1e-05);  arg108_1 = None
        rsqrt_21: "f32[128]" = torch.ops.aten.rsqrt.default(add_63);  add_63 = None
        unsqueeze_168: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg107_1, -1);  arg107_1 = None
        unsqueeze_169: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_168, -1);  unsqueeze_168 = None
        unsqueeze_170: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_21, -1);  rsqrt_21 = None
        unsqueeze_171: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_170, -1);  unsqueeze_170 = None
        sub_21: "f32[1, 128, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_21, unsqueeze_169);  convolution_21 = unsqueeze_169 = None
        mul_63: "f32[1, 128, 14, 14]" = torch.ops.aten.mul.Tensor(sub_21, unsqueeze_171);  sub_21 = unsqueeze_171 = None
        unsqueeze_172: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg109_1, -1);  arg109_1 = None
        unsqueeze_173: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_172, -1);  unsqueeze_172 = None
        mul_64: "f32[1, 128, 14, 14]" = torch.ops.aten.mul.Tensor(mul_63, unsqueeze_173);  mul_63 = unsqueeze_173 = None
        unsqueeze_174: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg110_1, -1);  arg110_1 = None
        unsqueeze_175: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_174, -1);  unsqueeze_174 = None
        add_64: "f32[1, 128, 14, 14]" = torch.ops.aten.add.Tensor(mul_64, unsqueeze_175);  mul_64 = unsqueeze_175 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        add_65: "f32[1, 128, 14, 14]" = torch.ops.aten.add.Tensor(add_64, 3)
        clamp_min_21: "f32[1, 128, 14, 14]" = torch.ops.aten.clamp_min.default(add_65, 0);  add_65 = None
        clamp_max_21: "f32[1, 128, 14, 14]" = torch.ops.aten.clamp_max.default(clamp_min_21, 6);  clamp_min_21 = None
        mul_65: "f32[1, 128, 14, 14]" = torch.ops.aten.mul.Tensor(add_64, clamp_max_21);  add_64 = clamp_max_21 = None
        div_21: "f32[1, 128, 14, 14]" = torch.ops.aten.div.Tensor(mul_65, 6);  mul_65 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:227 in forward, code: x = self.conv_pw(x)
        convolution_22: "f32[1, 128, 14, 14]" = torch.ops.aten.convolution.default(div_21, arg111_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_21 = arg111_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        add_66: "f32[128]" = torch.ops.aten.add.Tensor(arg113_1, 1e-05);  arg113_1 = None
        rsqrt_22: "f32[128]" = torch.ops.aten.rsqrt.default(add_66);  add_66 = None
        unsqueeze_176: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg112_1, -1);  arg112_1 = None
        unsqueeze_177: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_176, -1);  unsqueeze_176 = None
        unsqueeze_178: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_22, -1);  rsqrt_22 = None
        unsqueeze_179: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_178, -1);  unsqueeze_178 = None
        sub_22: "f32[1, 128, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_22, unsqueeze_177);  convolution_22 = unsqueeze_177 = None
        mul_66: "f32[1, 128, 14, 14]" = torch.ops.aten.mul.Tensor(sub_22, unsqueeze_179);  sub_22 = unsqueeze_179 = None
        unsqueeze_180: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg114_1, -1);  arg114_1 = None
        unsqueeze_181: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_180, -1);  unsqueeze_180 = None
        mul_67: "f32[1, 128, 14, 14]" = torch.ops.aten.mul.Tensor(mul_66, unsqueeze_181);  mul_66 = unsqueeze_181 = None
        unsqueeze_182: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg115_1, -1);  arg115_1 = None
        unsqueeze_183: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_182, -1);  unsqueeze_182 = None
        add_67: "f32[1, 128, 14, 14]" = torch.ops.aten.add.Tensor(mul_67, unsqueeze_183);  mul_67 = unsqueeze_183 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        add_68: "f32[1, 128, 14, 14]" = torch.ops.aten.add.Tensor(add_67, 3)
        clamp_min_22: "f32[1, 128, 14, 14]" = torch.ops.aten.clamp_min.default(add_68, 0);  add_68 = None
        clamp_max_22: "f32[1, 128, 14, 14]" = torch.ops.aten.clamp_max.default(clamp_min_22, 6);  clamp_min_22 = None
        mul_68: "f32[1, 128, 14, 14]" = torch.ops.aten.mul.Tensor(add_67, clamp_max_22);  add_67 = clamp_max_22 = None
        div_22: "f32[1, 128, 14, 14]" = torch.ops.aten.div.Tensor(mul_68, 6);  mul_68 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:223 in forward, code: x = self.conv_dw(x)
        convolution_23: "f32[1, 128, 7, 7]" = torch.ops.aten.convolution.default(div_22, arg116_1, None, [2, 2], [2, 2], [1, 1], False, [0, 0], 128);  div_22 = arg116_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        add_69: "f32[128]" = torch.ops.aten.add.Tensor(arg118_1, 1e-05);  arg118_1 = None
        rsqrt_23: "f32[128]" = torch.ops.aten.rsqrt.default(add_69);  add_69 = None
        unsqueeze_184: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg117_1, -1);  arg117_1 = None
        unsqueeze_185: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_184, -1);  unsqueeze_184 = None
        unsqueeze_186: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_23, -1);  rsqrt_23 = None
        unsqueeze_187: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_186, -1);  unsqueeze_186 = None
        sub_23: "f32[1, 128, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_23, unsqueeze_185);  convolution_23 = unsqueeze_185 = None
        mul_69: "f32[1, 128, 7, 7]" = torch.ops.aten.mul.Tensor(sub_23, unsqueeze_187);  sub_23 = unsqueeze_187 = None
        unsqueeze_188: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg119_1, -1);  arg119_1 = None
        unsqueeze_189: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_188, -1);  unsqueeze_188 = None
        mul_70: "f32[1, 128, 7, 7]" = torch.ops.aten.mul.Tensor(mul_69, unsqueeze_189);  mul_69 = unsqueeze_189 = None
        unsqueeze_190: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg120_1, -1);  arg120_1 = None
        unsqueeze_191: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_190, -1);  unsqueeze_190 = None
        add_70: "f32[1, 128, 7, 7]" = torch.ops.aten.add.Tensor(mul_70, unsqueeze_191);  mul_70 = unsqueeze_191 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        add_71: "f32[1, 128, 7, 7]" = torch.ops.aten.add.Tensor(add_70, 3)
        clamp_min_23: "f32[1, 128, 7, 7]" = torch.ops.aten.clamp_min.default(add_71, 0);  add_71 = None
        clamp_max_23: "f32[1, 128, 7, 7]" = torch.ops.aten.clamp_max.default(clamp_min_23, 6);  clamp_min_23 = None
        mul_71: "f32[1, 128, 7, 7]" = torch.ops.aten.mul.Tensor(add_70, clamp_max_23);  add_70 = clamp_max_23 = None
        div_23: "f32[1, 128, 7, 7]" = torch.ops.aten.div.Tensor(mul_71, 6);  mul_71 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:79 in forward, code: x_se = x.mean((2, 3), keepdim=True)
        mean: "f32[1, 128, 1, 1]" = torch.ops.aten.mean.dim(div_23, [2, 3], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view: "f32[1, 128]" = torch.ops.aten.view.default(mean, [1, 128]);  mean = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_192: "f32[1, 1, 128]" = torch.ops.aten.unsqueeze.default(view, 1);  view = None
        view_1: "f32[32, 128]" = torch.ops.aten.view.default(arg121_1, [32, 128]);  arg121_1 = None
        mul_72: "f32[1, 32, 128]" = torch.ops.aten.mul.Tensor(unsqueeze_192, view_1);  unsqueeze_192 = view_1 = None
        sum_1: "f32[1, 32]" = torch.ops.aten.sum.dim_IntList(mul_72, [-1]);  mul_72 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_72: "f32[1, 32]" = torch.ops.aten.add.Tensor(sum_1, arg122_1);  sum_1 = arg122_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_193: "f32[1, 32, 1]" = torch.ops.aten.unsqueeze.default(add_72, 2);  add_72 = None
        unsqueeze_194: "f32[1, 32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_193, 3);  unsqueeze_193 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:81 in forward, code: x_se = self.act1(x_se)
        relu: "f32[1, 32, 1, 1]" = torch.ops.aten.relu.default(unsqueeze_194);  unsqueeze_194 = None
        squeeze: "f32[1, 32, 1]" = torch.ops.aten.squeeze.dim(relu, 3);  relu = None
        squeeze_1: "f32[1, 32]" = torch.ops.aten.squeeze.dim(squeeze, 2);  squeeze = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        view_4: "f32[128, 32]" = torch.ops.aten.view.default(arg123_1, [128, 32]);  arg123_1 = None
        unsqueeze_201: "f32[1, 32, 1]" = torch.ops.aten.unsqueeze.default(squeeze_1, 2);  squeeze_1 = None
        unsqueeze_202: "f32[1, 32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_201, 3);  unsqueeze_201 = None
        view_5: "f32[1, 32]" = torch.ops.aten.view.default(unsqueeze_202, [1, 32]);  unsqueeze_202 = None
        unsqueeze_203: "f32[1, 1, 32]" = torch.ops.aten.unsqueeze.default(view_5, 1);  view_5 = None
        mul_73: "f32[1, 128, 32]" = torch.ops.aten.mul.Tensor(unsqueeze_203, view_4);  unsqueeze_203 = view_4 = None
        sum_2: "f32[1, 128]" = torch.ops.aten.sum.dim_IntList(mul_73, [-1]);  mul_73 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_73: "f32[1, 128]" = torch.ops.aten.add.Tensor(sum_2, arg124_1);  sum_2 = arg124_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_204: "f32[1, 128, 1]" = torch.ops.aten.unsqueeze.default(add_73, 2);  add_73 = None
        unsqueeze_205: "f32[1, 128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_204, 3);  unsqueeze_204 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:83 in forward, code: return x * self.gate(x_se)
        add_74: "f32[1, 128, 1, 1]" = torch.ops.aten.add.Tensor(unsqueeze_205, 3);  unsqueeze_205 = None
        clamp_min_24: "f32[1, 128, 1, 1]" = torch.ops.aten.clamp_min.default(add_74, 0);  add_74 = None
        clamp_max_24: "f32[1, 128, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_24, 6);  clamp_min_24 = None
        div_24: "f32[1, 128, 1, 1]" = torch.ops.aten.div.Tensor(clamp_max_24, 6);  clamp_max_24 = None
        mul_74: "f32[1, 128, 7, 7]" = torch.ops.aten.mul.Tensor(div_23, div_24);  div_23 = div_24 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:227 in forward, code: x = self.conv_pw(x)
        convolution_24: "f32[1, 256, 7, 7]" = torch.ops.aten.convolution.default(mul_74, arg125_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_74 = arg125_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        add_75: "f32[256]" = torch.ops.aten.add.Tensor(arg127_1, 1e-05);  arg127_1 = None
        rsqrt_24: "f32[256]" = torch.ops.aten.rsqrt.default(add_75);  add_75 = None
        unsqueeze_206: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg126_1, -1);  arg126_1 = None
        unsqueeze_207: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_206, -1);  unsqueeze_206 = None
        unsqueeze_208: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_24, -1);  rsqrt_24 = None
        unsqueeze_209: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_208, -1);  unsqueeze_208 = None
        sub_24: "f32[1, 256, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_24, unsqueeze_207);  convolution_24 = unsqueeze_207 = None
        mul_75: "f32[1, 256, 7, 7]" = torch.ops.aten.mul.Tensor(sub_24, unsqueeze_209);  sub_24 = unsqueeze_209 = None
        unsqueeze_210: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg128_1, -1);  arg128_1 = None
        unsqueeze_211: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_210, -1);  unsqueeze_210 = None
        mul_76: "f32[1, 256, 7, 7]" = torch.ops.aten.mul.Tensor(mul_75, unsqueeze_211);  mul_75 = unsqueeze_211 = None
        unsqueeze_212: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg129_1, -1);  arg129_1 = None
        unsqueeze_213: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_212, -1);  unsqueeze_212 = None
        add_76: "f32[1, 256, 7, 7]" = torch.ops.aten.add.Tensor(mul_76, unsqueeze_213);  mul_76 = unsqueeze_213 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        add_77: "f32[1, 256, 7, 7]" = torch.ops.aten.add.Tensor(add_76, 3)
        clamp_min_25: "f32[1, 256, 7, 7]" = torch.ops.aten.clamp_min.default(add_77, 0);  add_77 = None
        clamp_max_25: "f32[1, 256, 7, 7]" = torch.ops.aten.clamp_max.default(clamp_min_25, 6);  clamp_min_25 = None
        mul_77: "f32[1, 256, 7, 7]" = torch.ops.aten.mul.Tensor(add_76, clamp_max_25);  add_76 = clamp_max_25 = None
        div_25: "f32[1, 256, 7, 7]" = torch.ops.aten.div.Tensor(mul_77, 6);  mul_77 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:223 in forward, code: x = self.conv_dw(x)
        convolution_25: "f32[1, 256, 7, 7]" = torch.ops.aten.convolution.default(div_25, arg130_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 256);  div_25 = arg130_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        add_78: "f32[256]" = torch.ops.aten.add.Tensor(arg132_1, 1e-05);  arg132_1 = None
        rsqrt_25: "f32[256]" = torch.ops.aten.rsqrt.default(add_78);  add_78 = None
        unsqueeze_214: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg131_1, -1);  arg131_1 = None
        unsqueeze_215: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_214, -1);  unsqueeze_214 = None
        unsqueeze_216: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_25, -1);  rsqrt_25 = None
        unsqueeze_217: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_216, -1);  unsqueeze_216 = None
        sub_25: "f32[1, 256, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_25, unsqueeze_215);  convolution_25 = unsqueeze_215 = None
        mul_78: "f32[1, 256, 7, 7]" = torch.ops.aten.mul.Tensor(sub_25, unsqueeze_217);  sub_25 = unsqueeze_217 = None
        unsqueeze_218: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg133_1, -1);  arg133_1 = None
        unsqueeze_219: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_218, -1);  unsqueeze_218 = None
        mul_79: "f32[1, 256, 7, 7]" = torch.ops.aten.mul.Tensor(mul_78, unsqueeze_219);  mul_78 = unsqueeze_219 = None
        unsqueeze_220: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg134_1, -1);  arg134_1 = None
        unsqueeze_221: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_220, -1);  unsqueeze_220 = None
        add_79: "f32[1, 256, 7, 7]" = torch.ops.aten.add.Tensor(mul_79, unsqueeze_221);  mul_79 = unsqueeze_221 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        add_80: "f32[1, 256, 7, 7]" = torch.ops.aten.add.Tensor(add_79, 3)
        clamp_min_26: "f32[1, 256, 7, 7]" = torch.ops.aten.clamp_min.default(add_80, 0);  add_80 = None
        clamp_max_26: "f32[1, 256, 7, 7]" = torch.ops.aten.clamp_max.default(clamp_min_26, 6);  clamp_min_26 = None
        mul_80: "f32[1, 256, 7, 7]" = torch.ops.aten.mul.Tensor(add_79, clamp_max_26);  add_79 = clamp_max_26 = None
        div_26: "f32[1, 256, 7, 7]" = torch.ops.aten.div.Tensor(mul_80, 6);  mul_80 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:79 in forward, code: x_se = x.mean((2, 3), keepdim=True)
        mean_1: "f32[1, 256, 1, 1]" = torch.ops.aten.mean.dim(div_26, [2, 3], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_6: "f32[1, 256]" = torch.ops.aten.view.default(mean_1, [1, 256]);  mean_1 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_222: "f32[1, 1, 256]" = torch.ops.aten.unsqueeze.default(view_6, 1);  view_6 = None
        view_7: "f32[64, 256]" = torch.ops.aten.view.default(arg135_1, [64, 256]);  arg135_1 = None
        mul_81: "f32[1, 64, 256]" = torch.ops.aten.mul.Tensor(unsqueeze_222, view_7);  unsqueeze_222 = view_7 = None
        sum_3: "f32[1, 64]" = torch.ops.aten.sum.dim_IntList(mul_81, [-1]);  mul_81 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_81: "f32[1, 64]" = torch.ops.aten.add.Tensor(sum_3, arg136_1);  sum_3 = arg136_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_223: "f32[1, 64, 1]" = torch.ops.aten.unsqueeze.default(add_81, 2);  add_81 = None
        unsqueeze_224: "f32[1, 64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_223, 3);  unsqueeze_223 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:81 in forward, code: x_se = self.act1(x_se)
        relu_1: "f32[1, 64, 1, 1]" = torch.ops.aten.relu.default(unsqueeze_224);  unsqueeze_224 = None
        squeeze_2: "f32[1, 64, 1]" = torch.ops.aten.squeeze.dim(relu_1, 3);  relu_1 = None
        squeeze_3: "f32[1, 64]" = torch.ops.aten.squeeze.dim(squeeze_2, 2);  squeeze_2 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        view_10: "f32[256, 64]" = torch.ops.aten.view.default(arg137_1, [256, 64]);  arg137_1 = None
        unsqueeze_231: "f32[1, 64, 1]" = torch.ops.aten.unsqueeze.default(squeeze_3, 2);  squeeze_3 = None
        unsqueeze_232: "f32[1, 64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_231, 3);  unsqueeze_231 = None
        view_11: "f32[1, 64]" = torch.ops.aten.view.default(unsqueeze_232, [1, 64]);  unsqueeze_232 = None
        unsqueeze_233: "f32[1, 1, 64]" = torch.ops.aten.unsqueeze.default(view_11, 1);  view_11 = None
        mul_82: "f32[1, 256, 64]" = torch.ops.aten.mul.Tensor(unsqueeze_233, view_10);  unsqueeze_233 = view_10 = None
        sum_4: "f32[1, 256]" = torch.ops.aten.sum.dim_IntList(mul_82, [-1]);  mul_82 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_82: "f32[1, 256]" = torch.ops.aten.add.Tensor(sum_4, arg138_1);  sum_4 = arg138_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_234: "f32[1, 256, 1]" = torch.ops.aten.unsqueeze.default(add_82, 2);  add_82 = None
        unsqueeze_235: "f32[1, 256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_234, 3);  unsqueeze_234 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:83 in forward, code: return x * self.gate(x_se)
        add_83: "f32[1, 256, 1, 1]" = torch.ops.aten.add.Tensor(unsqueeze_235, 3);  unsqueeze_235 = None
        clamp_min_27: "f32[1, 256, 1, 1]" = torch.ops.aten.clamp_min.default(add_83, 0);  add_83 = None
        clamp_max_27: "f32[1, 256, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_27, 6);  clamp_min_27 = None
        div_27: "f32[1, 256, 1, 1]" = torch.ops.aten.div.Tensor(clamp_max_27, 6);  clamp_max_27 = None
        mul_83: "f32[1, 256, 7, 7]" = torch.ops.aten.mul.Tensor(div_26, div_27);  div_26 = div_27 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:227 in forward, code: x = self.conv_pw(x)
        convolution_26: "f32[1, 256, 7, 7]" = torch.ops.aten.convolution.default(mul_83, arg139_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_83 = arg139_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        add_84: "f32[256]" = torch.ops.aten.add.Tensor(arg141_1, 1e-05);  arg141_1 = None
        rsqrt_26: "f32[256]" = torch.ops.aten.rsqrt.default(add_84);  add_84 = None
        unsqueeze_236: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg140_1, -1);  arg140_1 = None
        unsqueeze_237: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_236, -1);  unsqueeze_236 = None
        unsqueeze_238: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_26, -1);  rsqrt_26 = None
        unsqueeze_239: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_238, -1);  unsqueeze_238 = None
        sub_26: "f32[1, 256, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_26, unsqueeze_237);  convolution_26 = unsqueeze_237 = None
        mul_84: "f32[1, 256, 7, 7]" = torch.ops.aten.mul.Tensor(sub_26, unsqueeze_239);  sub_26 = unsqueeze_239 = None
        unsqueeze_240: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg142_1, -1);  arg142_1 = None
        unsqueeze_241: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_240, -1);  unsqueeze_240 = None
        mul_85: "f32[1, 256, 7, 7]" = torch.ops.aten.mul.Tensor(mul_84, unsqueeze_241);  mul_84 = unsqueeze_241 = None
        unsqueeze_242: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg143_1, -1);  arg143_1 = None
        unsqueeze_243: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_242, -1);  unsqueeze_242 = None
        add_85: "f32[1, 256, 7, 7]" = torch.ops.aten.add.Tensor(mul_85, unsqueeze_243);  mul_85 = unsqueeze_243 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        add_86: "f32[1, 256, 7, 7]" = torch.ops.aten.add.Tensor(add_85, 3)
        clamp_min_28: "f32[1, 256, 7, 7]" = torch.ops.aten.clamp_min.default(add_86, 0);  add_86 = None
        clamp_max_28: "f32[1, 256, 7, 7]" = torch.ops.aten.clamp_max.default(clamp_min_28, 6);  clamp_min_28 = None
        mul_86: "f32[1, 256, 7, 7]" = torch.ops.aten.mul.Tensor(add_85, clamp_max_28);  add_85 = clamp_max_28 = None
        div_28: "f32[1, 256, 7, 7]" = torch.ops.aten.div.Tensor(mul_86, 6);  mul_86 = None

        # File: /workspace/work/survey/deps/timm/layers/adaptive_avgmax_pool.py:172 in forward, code: x = self.pool(x)
        mean_2: "f32[1, 256, 1, 1]" = torch.ops.aten.mean.dim(div_28, [-1, -2], True);  div_28 = None

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_12: "f32[1, 256]" = torch.ops.aten.view.default(mean_2, [1, 256]);  mean_2 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_244: "f32[1, 1, 256]" = torch.ops.aten.unsqueeze.default(view_12, 1);  view_12 = None
        view_13: "f32[1280, 256]" = torch.ops.aten.view.default(arg144_1, [1280, 256]);  arg144_1 = None
        mul_87: "f32[1, 1280, 256]" = torch.ops.aten.mul.Tensor(unsqueeze_244, view_13);  unsqueeze_244 = view_13 = None
        sum_5: "f32[1, 1280]" = torch.ops.aten.sum.dim_IntList(mul_87, [-1]);  mul_87 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_87: "f32[1, 1280]" = torch.ops.aten.add.Tensor(sum_5, arg145_1);  sum_5 = arg145_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_245: "f32[1, 1280, 1]" = torch.ops.aten.unsqueeze.default(add_87, 2);  add_87 = None
        unsqueeze_246: "f32[1, 1280, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_245, 3);  unsqueeze_245 = None

        # File: /workspace/work/survey/deps/timm/models/mobilenetv3.py:352 in forward_head, code: x = self.act2(x)
        add_88: "f32[1, 1280, 1, 1]" = torch.ops.aten.add.Tensor(unsqueeze_246, 3)
        clamp_min_29: "f32[1, 1280, 1, 1]" = torch.ops.aten.clamp_min.default(add_88, 0);  add_88 = None
        clamp_max_29: "f32[1, 1280, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_29, 6);  clamp_min_29 = None
        mul_88: "f32[1, 1280, 1, 1]" = torch.ops.aten.mul.Tensor(unsqueeze_246, clamp_max_29);  unsqueeze_246 = clamp_max_29 = None
        div_29: "f32[1, 1280, 1, 1]" = torch.ops.aten.div.Tensor(mul_88, 6);  mul_88 = None
        squeeze_4: "f32[1, 1280, 1]" = torch.ops.aten.squeeze.dim(div_29, 3);  div_29 = None
        squeeze_5: "f32[1, 1280]" = torch.ops.aten.squeeze.dim(squeeze_4, 2);  squeeze_4 = None

        # File: /workspace/work/survey/deps/timm/layers/linear.py:19 in forward, code: return F.linear(input, self.weight, self.bias)
        permute: "f32[1280, 1000]" = torch.ops.aten.permute.default(arg146_1, [1, 0]);  arg146_1 = None

        # File: /workspace/work/survey/deps/timm/models/mobilenetv3.py:353 in forward_head, code: x = self.flatten(x)
        unsqueeze_250: "f32[1, 1280, 1]" = torch.ops.aten.unsqueeze.default(squeeze_5, 2);  squeeze_5 = None
        unsqueeze_251: "f32[1, 1280, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_250, 3);  unsqueeze_250 = None
        view_15: "f32[1, 1280]" = torch.ops.aten.view.default(unsqueeze_251, [1, 1280]);  unsqueeze_251 = None

        # File: /workspace/work/survey/deps/timm/layers/linear.py:19 in forward, code: return F.linear(input, self.weight, self.bias)
        addmm: "f32[1, 1000]" = torch.ops.aten.addmm.default(arg147_1, view_15, permute);  arg147_1 = view_15 = permute = None
        return (addmm,)

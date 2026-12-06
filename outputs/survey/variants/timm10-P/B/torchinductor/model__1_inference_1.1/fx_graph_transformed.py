class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[24, 3, 3, 3]", arg1_1: "f32[1, 3, 224, 224]", arg2_1: "f32[24]", arg3_1: "f32[24]", arg4_1: "f32[24]", arg5_1: "f32[24]", arg6_1: "f32[24, 1, 3, 3]", arg7_1: "f32[24]", arg8_1: "f32[24]", arg9_1: "f32[24]", arg10_1: "f32[24]", arg11_1: "f32[16, 24, 1, 1]", arg12_1: "f32[16]", arg13_1: "f32[16]", arg14_1: "f32[16]", arg15_1: "f32[16]", arg16_1: "f32[96, 16, 1, 1]", arg17_1: "f32[96]", arg18_1: "f32[96]", arg19_1: "f32[96]", arg20_1: "f32[96]", arg21_1: "f32[96, 1, 3, 3]", arg22_1: "f32[96]", arg23_1: "f32[96]", arg24_1: "f32[96]", arg25_1: "f32[96]", arg26_1: "f32[24, 96, 1, 1]", arg27_1: "f32[24]", arg28_1: "f32[24]", arg29_1: "f32[24]", arg30_1: "f32[24]", arg31_1: "f32[144, 24, 1, 1]", arg32_1: "f32[144]", arg33_1: "f32[144]", arg34_1: "f32[144]", arg35_1: "f32[144]", arg36_1: "f32[144, 1, 3, 3]", arg37_1: "f32[144]", arg38_1: "f32[144]", arg39_1: "f32[144]", arg40_1: "f32[144]", arg41_1: "f32[24, 144, 1, 1]", arg42_1: "f32[24]", arg43_1: "f32[24]", arg44_1: "f32[24]", arg45_1: "f32[24]", arg46_1: "f32[72, 24, 1, 1]", arg47_1: "f32[72]", arg48_1: "f32[72]", arg49_1: "f32[72]", arg50_1: "f32[72]", arg51_1: "f32[72, 1, 5, 5]", arg52_1: "f32[72]", arg53_1: "f32[72]", arg54_1: "f32[72]", arg55_1: "f32[72]", arg56_1: "f32[6, 72, 1, 1]", arg57_1: "f32[6]", arg58_1: "f32[72, 6, 1, 1]", arg59_1: "f32[72]", arg60_1: "f32[32, 72, 1, 1]", arg61_1: "f32[32]", arg62_1: "f32[32]", arg63_1: "f32[32]", arg64_1: "f32[32]", arg65_1: "f32[96, 32, 1, 1]", arg66_1: "f32[96]", arg67_1: "f32[96]", arg68_1: "f32[96]", arg69_1: "f32[96]", arg70_1: "f32[96, 1, 5, 5]", arg71_1: "f32[96]", arg72_1: "f32[96]", arg73_1: "f32[96]", arg74_1: "f32[96]", arg75_1: "f32[8, 96, 1, 1]", arg76_1: "f32[8]", arg77_1: "f32[96, 8, 1, 1]", arg78_1: "f32[96]", arg79_1: "f32[32, 96, 1, 1]", arg80_1: "f32[32]", arg81_1: "f32[32]", arg82_1: "f32[32]", arg83_1: "f32[32]", arg84_1: "f32[96, 32, 1, 1]", arg85_1: "f32[96]", arg86_1: "f32[96]", arg87_1: "f32[96]", arg88_1: "f32[96]", arg89_1: "f32[96, 1, 5, 5]", arg90_1: "f32[96]", arg91_1: "f32[96]", arg92_1: "f32[96]", arg93_1: "f32[96]", arg94_1: "f32[8, 96, 1, 1]", arg95_1: "f32[8]", arg96_1: "f32[96, 8, 1, 1]", arg97_1: "f32[96]", arg98_1: "f32[32, 96, 1, 1]", arg99_1: "f32[32]", arg100_1: "f32[32]", arg101_1: "f32[32]", arg102_1: "f32[32]", arg103_1: "f32[192, 32, 1, 1]", arg104_1: "f32[192]", arg105_1: "f32[192]", arg106_1: "f32[192]", arg107_1: "f32[192]", arg108_1: "f32[192, 1, 3, 3]", arg109_1: "f32[192]", arg110_1: "f32[192]", arg111_1: "f32[192]", arg112_1: "f32[192]", arg113_1: "f32[64, 192, 1, 1]", arg114_1: "f32[64]", arg115_1: "f32[64]", arg116_1: "f32[64]", arg117_1: "f32[64]", arg118_1: "f32[384, 64, 1, 1]", arg119_1: "f32[384]", arg120_1: "f32[384]", arg121_1: "f32[384]", arg122_1: "f32[384]", arg123_1: "f32[384, 1, 3, 3]", arg124_1: "f32[384]", arg125_1: "f32[384]", arg126_1: "f32[384]", arg127_1: "f32[384]", arg128_1: "f32[64, 384, 1, 1]", arg129_1: "f32[64]", arg130_1: "f32[64]", arg131_1: "f32[64]", arg132_1: "f32[64]", arg133_1: "f32[384, 64, 1, 1]", arg134_1: "f32[384]", arg135_1: "f32[384]", arg136_1: "f32[384]", arg137_1: "f32[384]", arg138_1: "f32[384, 1, 3, 3]", arg139_1: "f32[384]", arg140_1: "f32[384]", arg141_1: "f32[384]", arg142_1: "f32[384]", arg143_1: "f32[64, 384, 1, 1]", arg144_1: "f32[64]", arg145_1: "f32[64]", arg146_1: "f32[64]", arg147_1: "f32[64]", arg148_1: "f32[384, 64, 1, 1]", arg149_1: "f32[384]", arg150_1: "f32[384]", arg151_1: "f32[384]", arg152_1: "f32[384]", arg153_1: "f32[384, 1, 3, 3]", arg154_1: "f32[384]", arg155_1: "f32[384]", arg156_1: "f32[384]", arg157_1: "f32[384]", arg158_1: "f32[64, 384, 1, 1]", arg159_1: "f32[64]", arg160_1: "f32[64]", arg161_1: "f32[64]", arg162_1: "f32[64]", arg163_1: "f32[384, 64, 1, 1]", arg164_1: "f32[384]", arg165_1: "f32[384]", arg166_1: "f32[384]", arg167_1: "f32[384]", arg168_1: "f32[384, 1, 3, 3]", arg169_1: "f32[384]", arg170_1: "f32[384]", arg171_1: "f32[384]", arg172_1: "f32[384]", arg173_1: "f32[16, 384, 1, 1]", arg174_1: "f32[16]", arg175_1: "f32[384, 16, 1, 1]", arg176_1: "f32[384]", arg177_1: "f32[88, 384, 1, 1]", arg178_1: "f32[88]", arg179_1: "f32[88]", arg180_1: "f32[88]", arg181_1: "f32[88]", arg182_1: "f32[528, 88, 1, 1]", arg183_1: "f32[528]", arg184_1: "f32[528]", arg185_1: "f32[528]", arg186_1: "f32[528]", arg187_1: "f32[528, 1, 3, 3]", arg188_1: "f32[528]", arg189_1: "f32[528]", arg190_1: "f32[528]", arg191_1: "f32[528]", arg192_1: "f32[22, 528, 1, 1]", arg193_1: "f32[22]", arg194_1: "f32[528, 22, 1, 1]", arg195_1: "f32[528]", arg196_1: "f32[88, 528, 1, 1]", arg197_1: "f32[88]", arg198_1: "f32[88]", arg199_1: "f32[88]", arg200_1: "f32[88]", arg201_1: "f32[528, 88, 1, 1]", arg202_1: "f32[528]", arg203_1: "f32[528]", arg204_1: "f32[528]", arg205_1: "f32[528]", arg206_1: "f32[528, 1, 5, 5]", arg207_1: "f32[528]", arg208_1: "f32[528]", arg209_1: "f32[528]", arg210_1: "f32[528]", arg211_1: "f32[22, 528, 1, 1]", arg212_1: "f32[22]", arg213_1: "f32[528, 22, 1, 1]", arg214_1: "f32[528]", arg215_1: "f32[120, 528, 1, 1]", arg216_1: "f32[120]", arg217_1: "f32[120]", arg218_1: "f32[120]", arg219_1: "f32[120]", arg220_1: "f32[720, 120, 1, 1]", arg221_1: "f32[720]", arg222_1: "f32[720]", arg223_1: "f32[720]", arg224_1: "f32[720]", arg225_1: "f32[720, 1, 5, 5]", arg226_1: "f32[720]", arg227_1: "f32[720]", arg228_1: "f32[720]", arg229_1: "f32[720]", arg230_1: "f32[30, 720, 1, 1]", arg231_1: "f32[30]", arg232_1: "f32[720, 30, 1, 1]", arg233_1: "f32[720]", arg234_1: "f32[120, 720, 1, 1]", arg235_1: "f32[120]", arg236_1: "f32[120]", arg237_1: "f32[120]", arg238_1: "f32[120]", arg239_1: "f32[720, 120, 1, 1]", arg240_1: "f32[720]", arg241_1: "f32[720]", arg242_1: "f32[720]", arg243_1: "f32[720]", arg244_1: "f32[720, 1, 5, 5]", arg245_1: "f32[720]", arg246_1: "f32[720]", arg247_1: "f32[720]", arg248_1: "f32[720]", arg249_1: "f32[30, 720, 1, 1]", arg250_1: "f32[30]", arg251_1: "f32[720, 30, 1, 1]", arg252_1: "f32[720]", arg253_1: "f32[120, 720, 1, 1]", arg254_1: "f32[120]", arg255_1: "f32[120]", arg256_1: "f32[120]", arg257_1: "f32[120]", arg258_1: "f32[720, 120, 1, 1]", arg259_1: "f32[720]", arg260_1: "f32[720]", arg261_1: "f32[720]", arg262_1: "f32[720]", arg263_1: "f32[720, 1, 3, 3]", arg264_1: "f32[720]", arg265_1: "f32[720]", arg266_1: "f32[720]", arg267_1: "f32[720]", arg268_1: "f32[240, 720, 1, 1]", arg269_1: "f32[240]", arg270_1: "f32[240]", arg271_1: "f32[240]", arg272_1: "f32[240]", arg273_1: "f32[1280, 240, 1, 1]", arg274_1: "f32[1280]", arg275_1: "f32[1280]", arg276_1: "f32[1280]", arg277_1: "f32[1280]", arg278_1: "f32[1000, 1280]", arg279_1: "f32[1000]"):
        # File: /workspace/work/survey/deps/timm/models/efficientnet.py:353 in forward_features, code: x = self.conv_stem(x)
        convolution: "f32[1, 24, 112, 112]" = torch.ops.aten.convolution.default(arg1_1, arg0_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 1);  arg1_1 = arg0_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg2_1, -1);  arg2_1 = None
        unsqueeze_1: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze, -1);  unsqueeze = None
        sub: "f32[1, 24, 112, 112]" = torch.ops.aten.sub.Tensor(convolution, unsqueeze_1);  convolution = unsqueeze_1 = None
        add: "f32[24]" = torch.ops.aten.add.Tensor(arg3_1, 1e-05);  arg3_1 = None
        rsqrt: "f32[24]" = torch.ops.aten.rsqrt.default(add);  add = None
        unsqueeze_2: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(rsqrt, -1);  rsqrt = None
        unsqueeze_3: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_2, -1);  unsqueeze_2 = None
        mul: "f32[1, 24, 112, 112]" = torch.ops.aten.mul.Tensor(sub, unsqueeze_3);  sub = unsqueeze_3 = None
        unsqueeze_4: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg4_1, -1);  arg4_1 = None
        unsqueeze_5: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_4, -1);  unsqueeze_4 = None
        mul_1: "f32[1, 24, 112, 112]" = torch.ops.aten.mul.Tensor(mul, unsqueeze_5);  mul = unsqueeze_5 = None
        unsqueeze_6: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg5_1, -1);  arg5_1 = None
        unsqueeze_7: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_6, -1);  unsqueeze_6 = None
        add_1: "f32[1, 24, 112, 112]" = torch.ops.aten.add.Tensor(mul_1, unsqueeze_7);  mul_1 = unsqueeze_7 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        relu: "f32[1, 24, 112, 112]" = torch.ops.aten.relu.default(add_1);  add_1 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:223 in forward, code: x = self.conv_dw(x)
        convolution_1: "f32[1, 24, 112, 112]" = torch.ops.aten.convolution.default(relu, arg6_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 24);  relu = arg6_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_8: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg7_1, -1);  arg7_1 = None
        unsqueeze_9: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_8, -1);  unsqueeze_8 = None
        sub_1: "f32[1, 24, 112, 112]" = torch.ops.aten.sub.Tensor(convolution_1, unsqueeze_9);  convolution_1 = unsqueeze_9 = None
        add_2: "f32[24]" = torch.ops.aten.add.Tensor(arg8_1, 1e-05);  arg8_1 = None
        rsqrt_1: "f32[24]" = torch.ops.aten.rsqrt.default(add_2);  add_2 = None
        unsqueeze_10: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_1, -1);  rsqrt_1 = None
        unsqueeze_11: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_10, -1);  unsqueeze_10 = None
        mul_2: "f32[1, 24, 112, 112]" = torch.ops.aten.mul.Tensor(sub_1, unsqueeze_11);  sub_1 = unsqueeze_11 = None
        unsqueeze_12: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg9_1, -1);  arg9_1 = None
        unsqueeze_13: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_12, -1);  unsqueeze_12 = None
        mul_3: "f32[1, 24, 112, 112]" = torch.ops.aten.mul.Tensor(mul_2, unsqueeze_13);  mul_2 = unsqueeze_13 = None
        unsqueeze_14: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg10_1, -1);  arg10_1 = None
        unsqueeze_15: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_14, -1);  unsqueeze_14 = None
        add_3: "f32[1, 24, 112, 112]" = torch.ops.aten.add.Tensor(mul_3, unsqueeze_15);  mul_3 = unsqueeze_15 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        relu_1: "f32[1, 24, 112, 112]" = torch.ops.aten.relu.default(add_3);  add_3 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:227 in forward, code: x = self.conv_pw(x)
        convolution_2: "f32[1, 16, 112, 112]" = torch.ops.aten.convolution.default(relu_1, arg11_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_1 = arg11_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_16: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg12_1, -1);  arg12_1 = None
        unsqueeze_17: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_16, -1);  unsqueeze_16 = None
        sub_2: "f32[1, 16, 112, 112]" = torch.ops.aten.sub.Tensor(convolution_2, unsqueeze_17);  convolution_2 = unsqueeze_17 = None
        add_4: "f32[16]" = torch.ops.aten.add.Tensor(arg13_1, 1e-05);  arg13_1 = None
        rsqrt_2: "f32[16]" = torch.ops.aten.rsqrt.default(add_4);  add_4 = None
        unsqueeze_18: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_2, -1);  rsqrt_2 = None
        unsqueeze_19: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_18, -1);  unsqueeze_18 = None
        mul_4: "f32[1, 16, 112, 112]" = torch.ops.aten.mul.Tensor(sub_2, unsqueeze_19);  sub_2 = unsqueeze_19 = None
        unsqueeze_20: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg14_1, -1);  arg14_1 = None
        unsqueeze_21: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_20, -1);  unsqueeze_20 = None
        mul_5: "f32[1, 16, 112, 112]" = torch.ops.aten.mul.Tensor(mul_4, unsqueeze_21);  mul_4 = unsqueeze_21 = None
        unsqueeze_22: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg15_1, -1);  arg15_1 = None
        unsqueeze_23: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_22, -1);  unsqueeze_22 = None
        add_5: "f32[1, 16, 112, 112]" = torch.ops.aten.add.Tensor(mul_5, unsqueeze_23);  mul_5 = unsqueeze_23 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:329 in forward, code: x = self.conv_pw(x)
        convolution_3: "f32[1, 96, 112, 112]" = torch.ops.aten.convolution.default(add_5, arg16_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_5 = arg16_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_24: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg17_1, -1);  arg17_1 = None
        unsqueeze_25: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_24, -1);  unsqueeze_24 = None
        sub_3: "f32[1, 96, 112, 112]" = torch.ops.aten.sub.Tensor(convolution_3, unsqueeze_25);  convolution_3 = unsqueeze_25 = None
        add_6: "f32[96]" = torch.ops.aten.add.Tensor(arg18_1, 1e-05);  arg18_1 = None
        rsqrt_3: "f32[96]" = torch.ops.aten.rsqrt.default(add_6);  add_6 = None
        unsqueeze_26: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_3, -1);  rsqrt_3 = None
        unsqueeze_27: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_26, -1);  unsqueeze_26 = None
        mul_6: "f32[1, 96, 112, 112]" = torch.ops.aten.mul.Tensor(sub_3, unsqueeze_27);  sub_3 = unsqueeze_27 = None
        unsqueeze_28: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg19_1, -1);  arg19_1 = None
        unsqueeze_29: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_28, -1);  unsqueeze_28 = None
        mul_7: "f32[1, 96, 112, 112]" = torch.ops.aten.mul.Tensor(mul_6, unsqueeze_29);  mul_6 = unsqueeze_29 = None
        unsqueeze_30: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg20_1, -1);  arg20_1 = None
        unsqueeze_31: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_30, -1);  unsqueeze_30 = None
        add_7: "f32[1, 96, 112, 112]" = torch.ops.aten.add.Tensor(mul_7, unsqueeze_31);  mul_7 = unsqueeze_31 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        relu_2: "f32[1, 96, 112, 112]" = torch.ops.aten.relu.default(add_7);  add_7 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:331 in forward, code: x = self.conv_dw(x)
        convolution_4: "f32[1, 96, 56, 56]" = torch.ops.aten.convolution.default(relu_2, arg21_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 96);  relu_2 = arg21_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_32: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg22_1, -1);  arg22_1 = None
        unsqueeze_33: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_32, -1);  unsqueeze_32 = None
        sub_4: "f32[1, 96, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_4, unsqueeze_33);  convolution_4 = unsqueeze_33 = None
        add_8: "f32[96]" = torch.ops.aten.add.Tensor(arg23_1, 1e-05);  arg23_1 = None
        rsqrt_4: "f32[96]" = torch.ops.aten.rsqrt.default(add_8);  add_8 = None
        unsqueeze_34: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_4, -1);  rsqrt_4 = None
        unsqueeze_35: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_34, -1);  unsqueeze_34 = None
        mul_8: "f32[1, 96, 56, 56]" = torch.ops.aten.mul.Tensor(sub_4, unsqueeze_35);  sub_4 = unsqueeze_35 = None
        unsqueeze_36: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg24_1, -1);  arg24_1 = None
        unsqueeze_37: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_36, -1);  unsqueeze_36 = None
        mul_9: "f32[1, 96, 56, 56]" = torch.ops.aten.mul.Tensor(mul_8, unsqueeze_37);  mul_8 = unsqueeze_37 = None
        unsqueeze_38: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg25_1, -1);  arg25_1 = None
        unsqueeze_39: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_38, -1);  unsqueeze_38 = None
        add_9: "f32[1, 96, 56, 56]" = torch.ops.aten.add.Tensor(mul_9, unsqueeze_39);  mul_9 = unsqueeze_39 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        relu_3: "f32[1, 96, 56, 56]" = torch.ops.aten.relu.default(add_9);  add_9 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:335 in forward, code: x = self.conv_pwl(x)
        convolution_5: "f32[1, 24, 56, 56]" = torch.ops.aten.convolution.default(relu_3, arg26_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_3 = arg26_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_40: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg27_1, -1);  arg27_1 = None
        unsqueeze_41: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_40, -1);  unsqueeze_40 = None
        sub_5: "f32[1, 24, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_5, unsqueeze_41);  convolution_5 = unsqueeze_41 = None
        add_10: "f32[24]" = torch.ops.aten.add.Tensor(arg28_1, 1e-05);  arg28_1 = None
        rsqrt_5: "f32[24]" = torch.ops.aten.rsqrt.default(add_10);  add_10 = None
        unsqueeze_42: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_5, -1);  rsqrt_5 = None
        unsqueeze_43: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_42, -1);  unsqueeze_42 = None
        mul_10: "f32[1, 24, 56, 56]" = torch.ops.aten.mul.Tensor(sub_5, unsqueeze_43);  sub_5 = unsqueeze_43 = None
        unsqueeze_44: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg29_1, -1);  arg29_1 = None
        unsqueeze_45: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_44, -1);  unsqueeze_44 = None
        mul_11: "f32[1, 24, 56, 56]" = torch.ops.aten.mul.Tensor(mul_10, unsqueeze_45);  mul_10 = unsqueeze_45 = None
        unsqueeze_46: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg30_1, -1);  arg30_1 = None
        unsqueeze_47: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_46, -1);  unsqueeze_46 = None
        add_11: "f32[1, 24, 56, 56]" = torch.ops.aten.add.Tensor(mul_11, unsqueeze_47);  mul_11 = unsqueeze_47 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:329 in forward, code: x = self.conv_pw(x)
        convolution_6: "f32[1, 144, 56, 56]" = torch.ops.aten.convolution.default(add_11, arg31_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg31_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_48: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(arg32_1, -1);  arg32_1 = None
        unsqueeze_49: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_48, -1);  unsqueeze_48 = None
        sub_6: "f32[1, 144, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_6, unsqueeze_49);  convolution_6 = unsqueeze_49 = None
        add_12: "f32[144]" = torch.ops.aten.add.Tensor(arg33_1, 1e-05);  arg33_1 = None
        rsqrt_6: "f32[144]" = torch.ops.aten.rsqrt.default(add_12);  add_12 = None
        unsqueeze_50: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_6, -1);  rsqrt_6 = None
        unsqueeze_51: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_50, -1);  unsqueeze_50 = None
        mul_12: "f32[1, 144, 56, 56]" = torch.ops.aten.mul.Tensor(sub_6, unsqueeze_51);  sub_6 = unsqueeze_51 = None
        unsqueeze_52: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(arg34_1, -1);  arg34_1 = None
        unsqueeze_53: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_52, -1);  unsqueeze_52 = None
        mul_13: "f32[1, 144, 56, 56]" = torch.ops.aten.mul.Tensor(mul_12, unsqueeze_53);  mul_12 = unsqueeze_53 = None
        unsqueeze_54: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(arg35_1, -1);  arg35_1 = None
        unsqueeze_55: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_54, -1);  unsqueeze_54 = None
        add_13: "f32[1, 144, 56, 56]" = torch.ops.aten.add.Tensor(mul_13, unsqueeze_55);  mul_13 = unsqueeze_55 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        relu_4: "f32[1, 144, 56, 56]" = torch.ops.aten.relu.default(add_13);  add_13 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:331 in forward, code: x = self.conv_dw(x)
        convolution_7: "f32[1, 144, 56, 56]" = torch.ops.aten.convolution.default(relu_4, arg36_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 144);  relu_4 = arg36_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_56: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(arg37_1, -1);  arg37_1 = None
        unsqueeze_57: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_56, -1);  unsqueeze_56 = None
        sub_7: "f32[1, 144, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_7, unsqueeze_57);  convolution_7 = unsqueeze_57 = None
        add_14: "f32[144]" = torch.ops.aten.add.Tensor(arg38_1, 1e-05);  arg38_1 = None
        rsqrt_7: "f32[144]" = torch.ops.aten.rsqrt.default(add_14);  add_14 = None
        unsqueeze_58: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_7, -1);  rsqrt_7 = None
        unsqueeze_59: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_58, -1);  unsqueeze_58 = None
        mul_14: "f32[1, 144, 56, 56]" = torch.ops.aten.mul.Tensor(sub_7, unsqueeze_59);  sub_7 = unsqueeze_59 = None
        unsqueeze_60: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(arg39_1, -1);  arg39_1 = None
        unsqueeze_61: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_60, -1);  unsqueeze_60 = None
        mul_15: "f32[1, 144, 56, 56]" = torch.ops.aten.mul.Tensor(mul_14, unsqueeze_61);  mul_14 = unsqueeze_61 = None
        unsqueeze_62: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(arg40_1, -1);  arg40_1 = None
        unsqueeze_63: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_62, -1);  unsqueeze_62 = None
        add_15: "f32[1, 144, 56, 56]" = torch.ops.aten.add.Tensor(mul_15, unsqueeze_63);  mul_15 = unsqueeze_63 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        relu_5: "f32[1, 144, 56, 56]" = torch.ops.aten.relu.default(add_15);  add_15 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:335 in forward, code: x = self.conv_pwl(x)
        convolution_8: "f32[1, 24, 56, 56]" = torch.ops.aten.convolution.default(relu_5, arg41_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_5 = arg41_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_64: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg42_1, -1);  arg42_1 = None
        unsqueeze_65: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_64, -1);  unsqueeze_64 = None
        sub_8: "f32[1, 24, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_8, unsqueeze_65);  convolution_8 = unsqueeze_65 = None
        add_16: "f32[24]" = torch.ops.aten.add.Tensor(arg43_1, 1e-05);  arg43_1 = None
        rsqrt_8: "f32[24]" = torch.ops.aten.rsqrt.default(add_16);  add_16 = None
        unsqueeze_66: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_8, -1);  rsqrt_8 = None
        unsqueeze_67: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_66, -1);  unsqueeze_66 = None
        mul_16: "f32[1, 24, 56, 56]" = torch.ops.aten.mul.Tensor(sub_8, unsqueeze_67);  sub_8 = unsqueeze_67 = None
        unsqueeze_68: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg44_1, -1);  arg44_1 = None
        unsqueeze_69: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_68, -1);  unsqueeze_68 = None
        mul_17: "f32[1, 24, 56, 56]" = torch.ops.aten.mul.Tensor(mul_16, unsqueeze_69);  mul_16 = unsqueeze_69 = None
        unsqueeze_70: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg45_1, -1);  arg45_1 = None
        unsqueeze_71: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_70, -1);  unsqueeze_70 = None
        add_17: "f32[1, 24, 56, 56]" = torch.ops.aten.add.Tensor(mul_17, unsqueeze_71);  mul_17 = unsqueeze_71 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:338 in forward, code: x = self.drop_path(x) + shortcut
        add_18: "f32[1, 24, 56, 56]" = torch.ops.aten.add.Tensor(add_17, add_11);  add_17 = add_11 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:329 in forward, code: x = self.conv_pw(x)
        convolution_9: "f32[1, 72, 56, 56]" = torch.ops.aten.convolution.default(add_18, arg46_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_18 = arg46_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_72: "f32[72, 1]" = torch.ops.aten.unsqueeze.default(arg47_1, -1);  arg47_1 = None
        unsqueeze_73: "f32[72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_72, -1);  unsqueeze_72 = None
        sub_9: "f32[1, 72, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_9, unsqueeze_73);  convolution_9 = unsqueeze_73 = None
        add_19: "f32[72]" = torch.ops.aten.add.Tensor(arg48_1, 1e-05);  arg48_1 = None
        rsqrt_9: "f32[72]" = torch.ops.aten.rsqrt.default(add_19);  add_19 = None
        unsqueeze_74: "f32[72, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_9, -1);  rsqrt_9 = None
        unsqueeze_75: "f32[72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_74, -1);  unsqueeze_74 = None
        mul_18: "f32[1, 72, 56, 56]" = torch.ops.aten.mul.Tensor(sub_9, unsqueeze_75);  sub_9 = unsqueeze_75 = None
        unsqueeze_76: "f32[72, 1]" = torch.ops.aten.unsqueeze.default(arg49_1, -1);  arg49_1 = None
        unsqueeze_77: "f32[72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_76, -1);  unsqueeze_76 = None
        mul_19: "f32[1, 72, 56, 56]" = torch.ops.aten.mul.Tensor(mul_18, unsqueeze_77);  mul_18 = unsqueeze_77 = None
        unsqueeze_78: "f32[72, 1]" = torch.ops.aten.unsqueeze.default(arg50_1, -1);  arg50_1 = None
        unsqueeze_79: "f32[72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_78, -1);  unsqueeze_78 = None
        add_20: "f32[1, 72, 56, 56]" = torch.ops.aten.add.Tensor(mul_19, unsqueeze_79);  mul_19 = unsqueeze_79 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        relu_6: "f32[1, 72, 56, 56]" = torch.ops.aten.relu.default(add_20);  add_20 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:331 in forward, code: x = self.conv_dw(x)
        convolution_10: "f32[1, 72, 28, 28]" = torch.ops.aten.convolution.default(relu_6, arg51_1, None, [2, 2], [2, 2], [1, 1], False, [0, 0], 72);  relu_6 = arg51_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_80: "f32[72, 1]" = torch.ops.aten.unsqueeze.default(arg52_1, -1);  arg52_1 = None
        unsqueeze_81: "f32[72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_80, -1);  unsqueeze_80 = None
        sub_10: "f32[1, 72, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_10, unsqueeze_81);  convolution_10 = unsqueeze_81 = None
        add_21: "f32[72]" = torch.ops.aten.add.Tensor(arg53_1, 1e-05);  arg53_1 = None
        rsqrt_10: "f32[72]" = torch.ops.aten.rsqrt.default(add_21);  add_21 = None
        unsqueeze_82: "f32[72, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_10, -1);  rsqrt_10 = None
        unsqueeze_83: "f32[72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_82, -1);  unsqueeze_82 = None
        mul_20: "f32[1, 72, 28, 28]" = torch.ops.aten.mul.Tensor(sub_10, unsqueeze_83);  sub_10 = unsqueeze_83 = None
        unsqueeze_84: "f32[72, 1]" = torch.ops.aten.unsqueeze.default(arg54_1, -1);  arg54_1 = None
        unsqueeze_85: "f32[72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_84, -1);  unsqueeze_84 = None
        mul_21: "f32[1, 72, 28, 28]" = torch.ops.aten.mul.Tensor(mul_20, unsqueeze_85);  mul_20 = unsqueeze_85 = None
        unsqueeze_86: "f32[72, 1]" = torch.ops.aten.unsqueeze.default(arg55_1, -1);  arg55_1 = None
        unsqueeze_87: "f32[72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_86, -1);  unsqueeze_86 = None
        add_22: "f32[1, 72, 28, 28]" = torch.ops.aten.add.Tensor(mul_21, unsqueeze_87);  mul_21 = unsqueeze_87 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        relu_7: "f32[1, 72, 28, 28]" = torch.ops.aten.relu.default(add_22);  add_22 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:79 in forward, code: x_se = x.mean((2, 3), keepdim=True)
        mean: "f32[1, 72, 1, 1]" = torch.ops.aten.mean.dim(relu_7, [2, 3], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view: "f32[1, 72]" = torch.ops.aten.reshape.default(mean, [1, 72]);  mean = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_88: "f32[1, 1, 72]" = torch.ops.aten.unsqueeze.default(view, 1);  view = None
        view_1: "f32[6, 72]" = torch.ops.aten.reshape.default(arg56_1, [6, 72]);  arg56_1 = None
        mul_22: "f32[1, 6, 72]" = torch.ops.aten.mul.Tensor(unsqueeze_88, view_1);  unsqueeze_88 = view_1 = None
        sum_1: "f32[1, 6]" = torch.ops.aten.sum.dim_IntList(mul_22, [-1]);  mul_22 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_23: "f32[1, 6]" = torch.ops.aten.add.Tensor(sum_1, arg57_1);  sum_1 = arg57_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_89: "f32[1, 6, 1]" = torch.ops.aten.unsqueeze.default(add_23, 2);  add_23 = None
        unsqueeze_90: "f32[1, 6, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_89, 3);  unsqueeze_89 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:81 in forward, code: x_se = self.act1(x_se)
        relu_8: "f32[1, 6, 1, 1]" = torch.ops.aten.relu.default(unsqueeze_90);  unsqueeze_90 = None
        squeeze: "f32[1, 6, 1]" = torch.ops.aten.squeeze.dim(relu_8, 3);  relu_8 = None
        squeeze_1: "f32[1, 6]" = torch.ops.aten.squeeze.dim(squeeze, 2);  squeeze = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_97: "f32[1, 6, 1]" = torch.ops.aten.unsqueeze.default(squeeze_1, 2);  squeeze_1 = None
        unsqueeze_98: "f32[1, 6, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_97, 3);  unsqueeze_97 = None
        view_5: "f32[1, 6]" = torch.ops.aten.reshape.default(unsqueeze_98, [1, 6]);  unsqueeze_98 = None
        unsqueeze_99: "f32[1, 1, 6]" = torch.ops.aten.unsqueeze.default(view_5, 1);  view_5 = None
        view_4: "f32[72, 6]" = torch.ops.aten.reshape.default(arg58_1, [72, 6]);  arg58_1 = None
        mul_23: "f32[1, 72, 6]" = torch.ops.aten.mul.Tensor(unsqueeze_99, view_4);  unsqueeze_99 = view_4 = None
        sum_2: "f32[1, 72]" = torch.ops.aten.sum.dim_IntList(mul_23, [-1]);  mul_23 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_24: "f32[1, 72]" = torch.ops.aten.add.Tensor(sum_2, arg59_1);  sum_2 = arg59_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_100: "f32[1, 72, 1]" = torch.ops.aten.unsqueeze.default(add_24, 2);  add_24 = None
        unsqueeze_101: "f32[1, 72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_100, 3);  unsqueeze_100 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:83 in forward, code: return x * self.gate(x_se)
        sigmoid: "f32[1, 72, 1, 1]" = torch.ops.aten.sigmoid.default(unsqueeze_101);  unsqueeze_101 = None
        mul_24: "f32[1, 72, 28, 28]" = torch.ops.aten.mul.Tensor(relu_7, sigmoid);  relu_7 = sigmoid = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:335 in forward, code: x = self.conv_pwl(x)
        convolution_11: "f32[1, 32, 28, 28]" = torch.ops.aten.convolution.default(mul_24, arg60_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_24 = arg60_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_102: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg61_1, -1);  arg61_1 = None
        unsqueeze_103: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_102, -1);  unsqueeze_102 = None
        sub_11: "f32[1, 32, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_11, unsqueeze_103);  convolution_11 = unsqueeze_103 = None
        add_25: "f32[32]" = torch.ops.aten.add.Tensor(arg62_1, 1e-05);  arg62_1 = None
        rsqrt_11: "f32[32]" = torch.ops.aten.rsqrt.default(add_25);  add_25 = None
        unsqueeze_104: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_11, -1);  rsqrt_11 = None
        unsqueeze_105: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_104, -1);  unsqueeze_104 = None
        mul_25: "f32[1, 32, 28, 28]" = torch.ops.aten.mul.Tensor(sub_11, unsqueeze_105);  sub_11 = unsqueeze_105 = None
        unsqueeze_106: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg63_1, -1);  arg63_1 = None
        unsqueeze_107: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_106, -1);  unsqueeze_106 = None
        mul_26: "f32[1, 32, 28, 28]" = torch.ops.aten.mul.Tensor(mul_25, unsqueeze_107);  mul_25 = unsqueeze_107 = None
        unsqueeze_108: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg64_1, -1);  arg64_1 = None
        unsqueeze_109: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_108, -1);  unsqueeze_108 = None
        add_26: "f32[1, 32, 28, 28]" = torch.ops.aten.add.Tensor(mul_26, unsqueeze_109);  mul_26 = unsqueeze_109 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:329 in forward, code: x = self.conv_pw(x)
        convolution_12: "f32[1, 96, 28, 28]" = torch.ops.aten.convolution.default(add_26, arg65_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg65_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_110: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg66_1, -1);  arg66_1 = None
        unsqueeze_111: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_110, -1);  unsqueeze_110 = None
        sub_12: "f32[1, 96, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_12, unsqueeze_111);  convolution_12 = unsqueeze_111 = None
        add_27: "f32[96]" = torch.ops.aten.add.Tensor(arg67_1, 1e-05);  arg67_1 = None
        rsqrt_12: "f32[96]" = torch.ops.aten.rsqrt.default(add_27);  add_27 = None
        unsqueeze_112: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_12, -1);  rsqrt_12 = None
        unsqueeze_113: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_112, -1);  unsqueeze_112 = None
        mul_27: "f32[1, 96, 28, 28]" = torch.ops.aten.mul.Tensor(sub_12, unsqueeze_113);  sub_12 = unsqueeze_113 = None
        unsqueeze_114: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg68_1, -1);  arg68_1 = None
        unsqueeze_115: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_114, -1);  unsqueeze_114 = None
        mul_28: "f32[1, 96, 28, 28]" = torch.ops.aten.mul.Tensor(mul_27, unsqueeze_115);  mul_27 = unsqueeze_115 = None
        unsqueeze_116: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg69_1, -1);  arg69_1 = None
        unsqueeze_117: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_116, -1);  unsqueeze_116 = None
        add_28: "f32[1, 96, 28, 28]" = torch.ops.aten.add.Tensor(mul_28, unsqueeze_117);  mul_28 = unsqueeze_117 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        relu_9: "f32[1, 96, 28, 28]" = torch.ops.aten.relu.default(add_28);  add_28 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:331 in forward, code: x = self.conv_dw(x)
        convolution_13: "f32[1, 96, 28, 28]" = torch.ops.aten.convolution.default(relu_9, arg70_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 96);  relu_9 = arg70_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_118: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg71_1, -1);  arg71_1 = None
        unsqueeze_119: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_118, -1);  unsqueeze_118 = None
        sub_13: "f32[1, 96, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_13, unsqueeze_119);  convolution_13 = unsqueeze_119 = None
        add_29: "f32[96]" = torch.ops.aten.add.Tensor(arg72_1, 1e-05);  arg72_1 = None
        rsqrt_13: "f32[96]" = torch.ops.aten.rsqrt.default(add_29);  add_29 = None
        unsqueeze_120: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_13, -1);  rsqrt_13 = None
        unsqueeze_121: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_120, -1);  unsqueeze_120 = None
        mul_29: "f32[1, 96, 28, 28]" = torch.ops.aten.mul.Tensor(sub_13, unsqueeze_121);  sub_13 = unsqueeze_121 = None
        unsqueeze_122: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg73_1, -1);  arg73_1 = None
        unsqueeze_123: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_122, -1);  unsqueeze_122 = None
        mul_30: "f32[1, 96, 28, 28]" = torch.ops.aten.mul.Tensor(mul_29, unsqueeze_123);  mul_29 = unsqueeze_123 = None
        unsqueeze_124: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg74_1, -1);  arg74_1 = None
        unsqueeze_125: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_124, -1);  unsqueeze_124 = None
        add_30: "f32[1, 96, 28, 28]" = torch.ops.aten.add.Tensor(mul_30, unsqueeze_125);  mul_30 = unsqueeze_125 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        relu_10: "f32[1, 96, 28, 28]" = torch.ops.aten.relu.default(add_30);  add_30 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:79 in forward, code: x_se = x.mean((2, 3), keepdim=True)
        mean_1: "f32[1, 96, 1, 1]" = torch.ops.aten.mean.dim(relu_10, [2, 3], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_6: "f32[1, 96]" = torch.ops.aten.reshape.default(mean_1, [1, 96]);  mean_1 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_126: "f32[1, 1, 96]" = torch.ops.aten.unsqueeze.default(view_6, 1);  view_6 = None
        view_7: "f32[8, 96]" = torch.ops.aten.reshape.default(arg75_1, [8, 96]);  arg75_1 = None
        mul_31: "f32[1, 8, 96]" = torch.ops.aten.mul.Tensor(unsqueeze_126, view_7);  unsqueeze_126 = view_7 = None
        sum_3: "f32[1, 8]" = torch.ops.aten.sum.dim_IntList(mul_31, [-1]);  mul_31 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_31: "f32[1, 8]" = torch.ops.aten.add.Tensor(sum_3, arg76_1);  sum_3 = arg76_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_127: "f32[1, 8, 1]" = torch.ops.aten.unsqueeze.default(add_31, 2);  add_31 = None
        unsqueeze_128: "f32[1, 8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_127, 3);  unsqueeze_127 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:81 in forward, code: x_se = self.act1(x_se)
        relu_11: "f32[1, 8, 1, 1]" = torch.ops.aten.relu.default(unsqueeze_128);  unsqueeze_128 = None
        squeeze_2: "f32[1, 8, 1]" = torch.ops.aten.squeeze.dim(relu_11, 3);  relu_11 = None
        squeeze_3: "f32[1, 8]" = torch.ops.aten.squeeze.dim(squeeze_2, 2);  squeeze_2 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_135: "f32[1, 8, 1]" = torch.ops.aten.unsqueeze.default(squeeze_3, 2);  squeeze_3 = None
        unsqueeze_136: "f32[1, 8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_135, 3);  unsqueeze_135 = None
        view_11: "f32[1, 8]" = torch.ops.aten.reshape.default(unsqueeze_136, [1, 8]);  unsqueeze_136 = None
        unsqueeze_137: "f32[1, 1, 8]" = torch.ops.aten.unsqueeze.default(view_11, 1);  view_11 = None
        view_10: "f32[96, 8]" = torch.ops.aten.reshape.default(arg77_1, [96, 8]);  arg77_1 = None
        mul_32: "f32[1, 96, 8]" = torch.ops.aten.mul.Tensor(unsqueeze_137, view_10);  unsqueeze_137 = view_10 = None
        sum_4: "f32[1, 96]" = torch.ops.aten.sum.dim_IntList(mul_32, [-1]);  mul_32 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_32: "f32[1, 96]" = torch.ops.aten.add.Tensor(sum_4, arg78_1);  sum_4 = arg78_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_138: "f32[1, 96, 1]" = torch.ops.aten.unsqueeze.default(add_32, 2);  add_32 = None
        unsqueeze_139: "f32[1, 96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_138, 3);  unsqueeze_138 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:83 in forward, code: return x * self.gate(x_se)
        sigmoid_1: "f32[1, 96, 1, 1]" = torch.ops.aten.sigmoid.default(unsqueeze_139);  unsqueeze_139 = None
        mul_33: "f32[1, 96, 28, 28]" = torch.ops.aten.mul.Tensor(relu_10, sigmoid_1);  relu_10 = sigmoid_1 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:335 in forward, code: x = self.conv_pwl(x)
        convolution_14: "f32[1, 32, 28, 28]" = torch.ops.aten.convolution.default(mul_33, arg79_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_33 = arg79_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_140: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg80_1, -1);  arg80_1 = None
        unsqueeze_141: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_140, -1);  unsqueeze_140 = None
        sub_14: "f32[1, 32, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_14, unsqueeze_141);  convolution_14 = unsqueeze_141 = None
        add_33: "f32[32]" = torch.ops.aten.add.Tensor(arg81_1, 1e-05);  arg81_1 = None
        rsqrt_14: "f32[32]" = torch.ops.aten.rsqrt.default(add_33);  add_33 = None
        unsqueeze_142: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_14, -1);  rsqrt_14 = None
        unsqueeze_143: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_142, -1);  unsqueeze_142 = None
        mul_34: "f32[1, 32, 28, 28]" = torch.ops.aten.mul.Tensor(sub_14, unsqueeze_143);  sub_14 = unsqueeze_143 = None
        unsqueeze_144: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg82_1, -1);  arg82_1 = None
        unsqueeze_145: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_144, -1);  unsqueeze_144 = None
        mul_35: "f32[1, 32, 28, 28]" = torch.ops.aten.mul.Tensor(mul_34, unsqueeze_145);  mul_34 = unsqueeze_145 = None
        unsqueeze_146: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg83_1, -1);  arg83_1 = None
        unsqueeze_147: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_146, -1);  unsqueeze_146 = None
        add_34: "f32[1, 32, 28, 28]" = torch.ops.aten.add.Tensor(mul_35, unsqueeze_147);  mul_35 = unsqueeze_147 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:338 in forward, code: x = self.drop_path(x) + shortcut
        add_35: "f32[1, 32, 28, 28]" = torch.ops.aten.add.Tensor(add_34, add_26);  add_34 = add_26 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:329 in forward, code: x = self.conv_pw(x)
        convolution_15: "f32[1, 96, 28, 28]" = torch.ops.aten.convolution.default(add_35, arg84_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg84_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_148: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg85_1, -1);  arg85_1 = None
        unsqueeze_149: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_148, -1);  unsqueeze_148 = None
        sub_15: "f32[1, 96, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_15, unsqueeze_149);  convolution_15 = unsqueeze_149 = None
        add_36: "f32[96]" = torch.ops.aten.add.Tensor(arg86_1, 1e-05);  arg86_1 = None
        rsqrt_15: "f32[96]" = torch.ops.aten.rsqrt.default(add_36);  add_36 = None
        unsqueeze_150: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_15, -1);  rsqrt_15 = None
        unsqueeze_151: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_150, -1);  unsqueeze_150 = None
        mul_36: "f32[1, 96, 28, 28]" = torch.ops.aten.mul.Tensor(sub_15, unsqueeze_151);  sub_15 = unsqueeze_151 = None
        unsqueeze_152: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg87_1, -1);  arg87_1 = None
        unsqueeze_153: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_152, -1);  unsqueeze_152 = None
        mul_37: "f32[1, 96, 28, 28]" = torch.ops.aten.mul.Tensor(mul_36, unsqueeze_153);  mul_36 = unsqueeze_153 = None
        unsqueeze_154: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg88_1, -1);  arg88_1 = None
        unsqueeze_155: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_154, -1);  unsqueeze_154 = None
        add_37: "f32[1, 96, 28, 28]" = torch.ops.aten.add.Tensor(mul_37, unsqueeze_155);  mul_37 = unsqueeze_155 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        relu_12: "f32[1, 96, 28, 28]" = torch.ops.aten.relu.default(add_37);  add_37 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:331 in forward, code: x = self.conv_dw(x)
        convolution_16: "f32[1, 96, 28, 28]" = torch.ops.aten.convolution.default(relu_12, arg89_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 96);  relu_12 = arg89_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_156: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg90_1, -1);  arg90_1 = None
        unsqueeze_157: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_156, -1);  unsqueeze_156 = None
        sub_16: "f32[1, 96, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_16, unsqueeze_157);  convolution_16 = unsqueeze_157 = None
        add_38: "f32[96]" = torch.ops.aten.add.Tensor(arg91_1, 1e-05);  arg91_1 = None
        rsqrt_16: "f32[96]" = torch.ops.aten.rsqrt.default(add_38);  add_38 = None
        unsqueeze_158: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_16, -1);  rsqrt_16 = None
        unsqueeze_159: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_158, -1);  unsqueeze_158 = None
        mul_38: "f32[1, 96, 28, 28]" = torch.ops.aten.mul.Tensor(sub_16, unsqueeze_159);  sub_16 = unsqueeze_159 = None
        unsqueeze_160: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg92_1, -1);  arg92_1 = None
        unsqueeze_161: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_160, -1);  unsqueeze_160 = None
        mul_39: "f32[1, 96, 28, 28]" = torch.ops.aten.mul.Tensor(mul_38, unsqueeze_161);  mul_38 = unsqueeze_161 = None
        unsqueeze_162: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg93_1, -1);  arg93_1 = None
        unsqueeze_163: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_162, -1);  unsqueeze_162 = None
        add_39: "f32[1, 96, 28, 28]" = torch.ops.aten.add.Tensor(mul_39, unsqueeze_163);  mul_39 = unsqueeze_163 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        relu_13: "f32[1, 96, 28, 28]" = torch.ops.aten.relu.default(add_39);  add_39 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:79 in forward, code: x_se = x.mean((2, 3), keepdim=True)
        mean_2: "f32[1, 96, 1, 1]" = torch.ops.aten.mean.dim(relu_13, [2, 3], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_12: "f32[1, 96]" = torch.ops.aten.reshape.default(mean_2, [1, 96]);  mean_2 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_164: "f32[1, 1, 96]" = torch.ops.aten.unsqueeze.default(view_12, 1);  view_12 = None
        view_13: "f32[8, 96]" = torch.ops.aten.reshape.default(arg94_1, [8, 96]);  arg94_1 = None
        mul_40: "f32[1, 8, 96]" = torch.ops.aten.mul.Tensor(unsqueeze_164, view_13);  unsqueeze_164 = view_13 = None
        sum_5: "f32[1, 8]" = torch.ops.aten.sum.dim_IntList(mul_40, [-1]);  mul_40 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_40: "f32[1, 8]" = torch.ops.aten.add.Tensor(sum_5, arg95_1);  sum_5 = arg95_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_165: "f32[1, 8, 1]" = torch.ops.aten.unsqueeze.default(add_40, 2);  add_40 = None
        unsqueeze_166: "f32[1, 8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_165, 3);  unsqueeze_165 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:81 in forward, code: x_se = self.act1(x_se)
        relu_14: "f32[1, 8, 1, 1]" = torch.ops.aten.relu.default(unsqueeze_166);  unsqueeze_166 = None
        squeeze_4: "f32[1, 8, 1]" = torch.ops.aten.squeeze.dim(relu_14, 3);  relu_14 = None
        squeeze_5: "f32[1, 8]" = torch.ops.aten.squeeze.dim(squeeze_4, 2);  squeeze_4 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_173: "f32[1, 8, 1]" = torch.ops.aten.unsqueeze.default(squeeze_5, 2);  squeeze_5 = None
        unsqueeze_174: "f32[1, 8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_173, 3);  unsqueeze_173 = None
        view_17: "f32[1, 8]" = torch.ops.aten.reshape.default(unsqueeze_174, [1, 8]);  unsqueeze_174 = None
        unsqueeze_175: "f32[1, 1, 8]" = torch.ops.aten.unsqueeze.default(view_17, 1);  view_17 = None
        view_16: "f32[96, 8]" = torch.ops.aten.reshape.default(arg96_1, [96, 8]);  arg96_1 = None
        mul_41: "f32[1, 96, 8]" = torch.ops.aten.mul.Tensor(unsqueeze_175, view_16);  unsqueeze_175 = view_16 = None
        sum_6: "f32[1, 96]" = torch.ops.aten.sum.dim_IntList(mul_41, [-1]);  mul_41 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_41: "f32[1, 96]" = torch.ops.aten.add.Tensor(sum_6, arg97_1);  sum_6 = arg97_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_176: "f32[1, 96, 1]" = torch.ops.aten.unsqueeze.default(add_41, 2);  add_41 = None
        unsqueeze_177: "f32[1, 96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_176, 3);  unsqueeze_176 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:83 in forward, code: return x * self.gate(x_se)
        sigmoid_2: "f32[1, 96, 1, 1]" = torch.ops.aten.sigmoid.default(unsqueeze_177);  unsqueeze_177 = None
        mul_42: "f32[1, 96, 28, 28]" = torch.ops.aten.mul.Tensor(relu_13, sigmoid_2);  relu_13 = sigmoid_2 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:335 in forward, code: x = self.conv_pwl(x)
        convolution_17: "f32[1, 32, 28, 28]" = torch.ops.aten.convolution.default(mul_42, arg98_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_42 = arg98_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_178: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg99_1, -1);  arg99_1 = None
        unsqueeze_179: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_178, -1);  unsqueeze_178 = None
        sub_17: "f32[1, 32, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_17, unsqueeze_179);  convolution_17 = unsqueeze_179 = None
        add_42: "f32[32]" = torch.ops.aten.add.Tensor(arg100_1, 1e-05);  arg100_1 = None
        rsqrt_17: "f32[32]" = torch.ops.aten.rsqrt.default(add_42);  add_42 = None
        unsqueeze_180: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_17, -1);  rsqrt_17 = None
        unsqueeze_181: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_180, -1);  unsqueeze_180 = None
        mul_43: "f32[1, 32, 28, 28]" = torch.ops.aten.mul.Tensor(sub_17, unsqueeze_181);  sub_17 = unsqueeze_181 = None
        unsqueeze_182: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg101_1, -1);  arg101_1 = None
        unsqueeze_183: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_182, -1);  unsqueeze_182 = None
        mul_44: "f32[1, 32, 28, 28]" = torch.ops.aten.mul.Tensor(mul_43, unsqueeze_183);  mul_43 = unsqueeze_183 = None
        unsqueeze_184: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg102_1, -1);  arg102_1 = None
        unsqueeze_185: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_184, -1);  unsqueeze_184 = None
        add_43: "f32[1, 32, 28, 28]" = torch.ops.aten.add.Tensor(mul_44, unsqueeze_185);  mul_44 = unsqueeze_185 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:338 in forward, code: x = self.drop_path(x) + shortcut
        add_44: "f32[1, 32, 28, 28]" = torch.ops.aten.add.Tensor(add_43, add_35);  add_43 = add_35 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:329 in forward, code: x = self.conv_pw(x)
        convolution_18: "f32[1, 192, 28, 28]" = torch.ops.aten.convolution.default(add_44, arg103_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_44 = arg103_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_186: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg104_1, -1);  arg104_1 = None
        unsqueeze_187: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_186, -1);  unsqueeze_186 = None
        sub_18: "f32[1, 192, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_18, unsqueeze_187);  convolution_18 = unsqueeze_187 = None
        add_45: "f32[192]" = torch.ops.aten.add.Tensor(arg105_1, 1e-05);  arg105_1 = None
        rsqrt_18: "f32[192]" = torch.ops.aten.rsqrt.default(add_45);  add_45 = None
        unsqueeze_188: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_18, -1);  rsqrt_18 = None
        unsqueeze_189: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_188, -1);  unsqueeze_188 = None
        mul_45: "f32[1, 192, 28, 28]" = torch.ops.aten.mul.Tensor(sub_18, unsqueeze_189);  sub_18 = unsqueeze_189 = None
        unsqueeze_190: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg106_1, -1);  arg106_1 = None
        unsqueeze_191: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_190, -1);  unsqueeze_190 = None
        mul_46: "f32[1, 192, 28, 28]" = torch.ops.aten.mul.Tensor(mul_45, unsqueeze_191);  mul_45 = unsqueeze_191 = None
        unsqueeze_192: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg107_1, -1);  arg107_1 = None
        unsqueeze_193: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_192, -1);  unsqueeze_192 = None
        add_46: "f32[1, 192, 28, 28]" = torch.ops.aten.add.Tensor(mul_46, unsqueeze_193);  mul_46 = unsqueeze_193 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        relu_15: "f32[1, 192, 28, 28]" = torch.ops.aten.relu.default(add_46);  add_46 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:331 in forward, code: x = self.conv_dw(x)
        convolution_19: "f32[1, 192, 14, 14]" = torch.ops.aten.convolution.default(relu_15, arg108_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 192);  relu_15 = arg108_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_194: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg109_1, -1);  arg109_1 = None
        unsqueeze_195: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_194, -1);  unsqueeze_194 = None
        sub_19: "f32[1, 192, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_19, unsqueeze_195);  convolution_19 = unsqueeze_195 = None
        add_47: "f32[192]" = torch.ops.aten.add.Tensor(arg110_1, 1e-05);  arg110_1 = None
        rsqrt_19: "f32[192]" = torch.ops.aten.rsqrt.default(add_47);  add_47 = None
        unsqueeze_196: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_19, -1);  rsqrt_19 = None
        unsqueeze_197: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_196, -1);  unsqueeze_196 = None
        mul_47: "f32[1, 192, 14, 14]" = torch.ops.aten.mul.Tensor(sub_19, unsqueeze_197);  sub_19 = unsqueeze_197 = None
        unsqueeze_198: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg111_1, -1);  arg111_1 = None
        unsqueeze_199: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_198, -1);  unsqueeze_198 = None
        mul_48: "f32[1, 192, 14, 14]" = torch.ops.aten.mul.Tensor(mul_47, unsqueeze_199);  mul_47 = unsqueeze_199 = None
        unsqueeze_200: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg112_1, -1);  arg112_1 = None
        unsqueeze_201: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_200, -1);  unsqueeze_200 = None
        add_48: "f32[1, 192, 14, 14]" = torch.ops.aten.add.Tensor(mul_48, unsqueeze_201);  mul_48 = unsqueeze_201 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        relu_16: "f32[1, 192, 14, 14]" = torch.ops.aten.relu.default(add_48);  add_48 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:335 in forward, code: x = self.conv_pwl(x)
        convolution_20: "f32[1, 64, 14, 14]" = torch.ops.aten.convolution.default(relu_16, arg113_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_16 = arg113_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_202: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg114_1, -1);  arg114_1 = None
        unsqueeze_203: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_202, -1);  unsqueeze_202 = None
        sub_20: "f32[1, 64, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_20, unsqueeze_203);  convolution_20 = unsqueeze_203 = None
        add_49: "f32[64]" = torch.ops.aten.add.Tensor(arg115_1, 1e-05);  arg115_1 = None
        rsqrt_20: "f32[64]" = torch.ops.aten.rsqrt.default(add_49);  add_49 = None
        unsqueeze_204: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_20, -1);  rsqrt_20 = None
        unsqueeze_205: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_204, -1);  unsqueeze_204 = None
        mul_49: "f32[1, 64, 14, 14]" = torch.ops.aten.mul.Tensor(sub_20, unsqueeze_205);  sub_20 = unsqueeze_205 = None
        unsqueeze_206: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg116_1, -1);  arg116_1 = None
        unsqueeze_207: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_206, -1);  unsqueeze_206 = None
        mul_50: "f32[1, 64, 14, 14]" = torch.ops.aten.mul.Tensor(mul_49, unsqueeze_207);  mul_49 = unsqueeze_207 = None
        unsqueeze_208: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg117_1, -1);  arg117_1 = None
        unsqueeze_209: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_208, -1);  unsqueeze_208 = None
        add_50: "f32[1, 64, 14, 14]" = torch.ops.aten.add.Tensor(mul_50, unsqueeze_209);  mul_50 = unsqueeze_209 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:329 in forward, code: x = self.conv_pw(x)
        convolution_21: "f32[1, 384, 14, 14]" = torch.ops.aten.convolution.default(add_50, arg118_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg118_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_210: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg119_1, -1);  arg119_1 = None
        unsqueeze_211: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_210, -1);  unsqueeze_210 = None
        sub_21: "f32[1, 384, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_21, unsqueeze_211);  convolution_21 = unsqueeze_211 = None
        add_51: "f32[384]" = torch.ops.aten.add.Tensor(arg120_1, 1e-05);  arg120_1 = None
        rsqrt_21: "f32[384]" = torch.ops.aten.rsqrt.default(add_51);  add_51 = None
        unsqueeze_212: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_21, -1);  rsqrt_21 = None
        unsqueeze_213: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_212, -1);  unsqueeze_212 = None
        mul_51: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(sub_21, unsqueeze_213);  sub_21 = unsqueeze_213 = None
        unsqueeze_214: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg121_1, -1);  arg121_1 = None
        unsqueeze_215: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_214, -1);  unsqueeze_214 = None
        mul_52: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(mul_51, unsqueeze_215);  mul_51 = unsqueeze_215 = None
        unsqueeze_216: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg122_1, -1);  arg122_1 = None
        unsqueeze_217: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_216, -1);  unsqueeze_216 = None
        add_52: "f32[1, 384, 14, 14]" = torch.ops.aten.add.Tensor(mul_52, unsqueeze_217);  mul_52 = unsqueeze_217 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        relu_17: "f32[1, 384, 14, 14]" = torch.ops.aten.relu.default(add_52);  add_52 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:331 in forward, code: x = self.conv_dw(x)
        convolution_22: "f32[1, 384, 14, 14]" = torch.ops.aten.convolution.default(relu_17, arg123_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 384);  relu_17 = arg123_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_218: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg124_1, -1);  arg124_1 = None
        unsqueeze_219: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_218, -1);  unsqueeze_218 = None
        sub_22: "f32[1, 384, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_22, unsqueeze_219);  convolution_22 = unsqueeze_219 = None
        add_53: "f32[384]" = torch.ops.aten.add.Tensor(arg125_1, 1e-05);  arg125_1 = None
        rsqrt_22: "f32[384]" = torch.ops.aten.rsqrt.default(add_53);  add_53 = None
        unsqueeze_220: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_22, -1);  rsqrt_22 = None
        unsqueeze_221: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_220, -1);  unsqueeze_220 = None
        mul_53: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(sub_22, unsqueeze_221);  sub_22 = unsqueeze_221 = None
        unsqueeze_222: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg126_1, -1);  arg126_1 = None
        unsqueeze_223: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_222, -1);  unsqueeze_222 = None
        mul_54: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(mul_53, unsqueeze_223);  mul_53 = unsqueeze_223 = None
        unsqueeze_224: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg127_1, -1);  arg127_1 = None
        unsqueeze_225: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_224, -1);  unsqueeze_224 = None
        add_54: "f32[1, 384, 14, 14]" = torch.ops.aten.add.Tensor(mul_54, unsqueeze_225);  mul_54 = unsqueeze_225 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        relu_18: "f32[1, 384, 14, 14]" = torch.ops.aten.relu.default(add_54);  add_54 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:335 in forward, code: x = self.conv_pwl(x)
        convolution_23: "f32[1, 64, 14, 14]" = torch.ops.aten.convolution.default(relu_18, arg128_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_18 = arg128_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_226: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg129_1, -1);  arg129_1 = None
        unsqueeze_227: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_226, -1);  unsqueeze_226 = None
        sub_23: "f32[1, 64, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_23, unsqueeze_227);  convolution_23 = unsqueeze_227 = None
        add_55: "f32[64]" = torch.ops.aten.add.Tensor(arg130_1, 1e-05);  arg130_1 = None
        rsqrt_23: "f32[64]" = torch.ops.aten.rsqrt.default(add_55);  add_55 = None
        unsqueeze_228: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_23, -1);  rsqrt_23 = None
        unsqueeze_229: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_228, -1);  unsqueeze_228 = None
        mul_55: "f32[1, 64, 14, 14]" = torch.ops.aten.mul.Tensor(sub_23, unsqueeze_229);  sub_23 = unsqueeze_229 = None
        unsqueeze_230: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg131_1, -1);  arg131_1 = None
        unsqueeze_231: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_230, -1);  unsqueeze_230 = None
        mul_56: "f32[1, 64, 14, 14]" = torch.ops.aten.mul.Tensor(mul_55, unsqueeze_231);  mul_55 = unsqueeze_231 = None
        unsqueeze_232: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg132_1, -1);  arg132_1 = None
        unsqueeze_233: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_232, -1);  unsqueeze_232 = None
        add_56: "f32[1, 64, 14, 14]" = torch.ops.aten.add.Tensor(mul_56, unsqueeze_233);  mul_56 = unsqueeze_233 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:338 in forward, code: x = self.drop_path(x) + shortcut
        add_57: "f32[1, 64, 14, 14]" = torch.ops.aten.add.Tensor(add_56, add_50);  add_56 = add_50 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:329 in forward, code: x = self.conv_pw(x)
        convolution_24: "f32[1, 384, 14, 14]" = torch.ops.aten.convolution.default(add_57, arg133_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg133_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_234: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg134_1, -1);  arg134_1 = None
        unsqueeze_235: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_234, -1);  unsqueeze_234 = None
        sub_24: "f32[1, 384, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_24, unsqueeze_235);  convolution_24 = unsqueeze_235 = None
        add_58: "f32[384]" = torch.ops.aten.add.Tensor(arg135_1, 1e-05);  arg135_1 = None
        rsqrt_24: "f32[384]" = torch.ops.aten.rsqrt.default(add_58);  add_58 = None
        unsqueeze_236: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_24, -1);  rsqrt_24 = None
        unsqueeze_237: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_236, -1);  unsqueeze_236 = None
        mul_57: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(sub_24, unsqueeze_237);  sub_24 = unsqueeze_237 = None
        unsqueeze_238: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg136_1, -1);  arg136_1 = None
        unsqueeze_239: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_238, -1);  unsqueeze_238 = None
        mul_58: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(mul_57, unsqueeze_239);  mul_57 = unsqueeze_239 = None
        unsqueeze_240: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg137_1, -1);  arg137_1 = None
        unsqueeze_241: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_240, -1);  unsqueeze_240 = None
        add_59: "f32[1, 384, 14, 14]" = torch.ops.aten.add.Tensor(mul_58, unsqueeze_241);  mul_58 = unsqueeze_241 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        relu_19: "f32[1, 384, 14, 14]" = torch.ops.aten.relu.default(add_59);  add_59 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:331 in forward, code: x = self.conv_dw(x)
        convolution_25: "f32[1, 384, 14, 14]" = torch.ops.aten.convolution.default(relu_19, arg138_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 384);  relu_19 = arg138_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_242: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg139_1, -1);  arg139_1 = None
        unsqueeze_243: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_242, -1);  unsqueeze_242 = None
        sub_25: "f32[1, 384, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_25, unsqueeze_243);  convolution_25 = unsqueeze_243 = None
        add_60: "f32[384]" = torch.ops.aten.add.Tensor(arg140_1, 1e-05);  arg140_1 = None
        rsqrt_25: "f32[384]" = torch.ops.aten.rsqrt.default(add_60);  add_60 = None
        unsqueeze_244: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_25, -1);  rsqrt_25 = None
        unsqueeze_245: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_244, -1);  unsqueeze_244 = None
        mul_59: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(sub_25, unsqueeze_245);  sub_25 = unsqueeze_245 = None
        unsqueeze_246: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg141_1, -1);  arg141_1 = None
        unsqueeze_247: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_246, -1);  unsqueeze_246 = None
        mul_60: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(mul_59, unsqueeze_247);  mul_59 = unsqueeze_247 = None
        unsqueeze_248: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg142_1, -1);  arg142_1 = None
        unsqueeze_249: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_248, -1);  unsqueeze_248 = None
        add_61: "f32[1, 384, 14, 14]" = torch.ops.aten.add.Tensor(mul_60, unsqueeze_249);  mul_60 = unsqueeze_249 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        relu_20: "f32[1, 384, 14, 14]" = torch.ops.aten.relu.default(add_61);  add_61 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:335 in forward, code: x = self.conv_pwl(x)
        convolution_26: "f32[1, 64, 14, 14]" = torch.ops.aten.convolution.default(relu_20, arg143_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_20 = arg143_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_250: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg144_1, -1);  arg144_1 = None
        unsqueeze_251: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_250, -1);  unsqueeze_250 = None
        sub_26: "f32[1, 64, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_26, unsqueeze_251);  convolution_26 = unsqueeze_251 = None
        add_62: "f32[64]" = torch.ops.aten.add.Tensor(arg145_1, 1e-05);  arg145_1 = None
        rsqrt_26: "f32[64]" = torch.ops.aten.rsqrt.default(add_62);  add_62 = None
        unsqueeze_252: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_26, -1);  rsqrt_26 = None
        unsqueeze_253: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_252, -1);  unsqueeze_252 = None
        mul_61: "f32[1, 64, 14, 14]" = torch.ops.aten.mul.Tensor(sub_26, unsqueeze_253);  sub_26 = unsqueeze_253 = None
        unsqueeze_254: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg146_1, -1);  arg146_1 = None
        unsqueeze_255: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_254, -1);  unsqueeze_254 = None
        mul_62: "f32[1, 64, 14, 14]" = torch.ops.aten.mul.Tensor(mul_61, unsqueeze_255);  mul_61 = unsqueeze_255 = None
        unsqueeze_256: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg147_1, -1);  arg147_1 = None
        unsqueeze_257: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_256, -1);  unsqueeze_256 = None
        add_63: "f32[1, 64, 14, 14]" = torch.ops.aten.add.Tensor(mul_62, unsqueeze_257);  mul_62 = unsqueeze_257 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:338 in forward, code: x = self.drop_path(x) + shortcut
        add_64: "f32[1, 64, 14, 14]" = torch.ops.aten.add.Tensor(add_63, add_57);  add_63 = add_57 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:329 in forward, code: x = self.conv_pw(x)
        convolution_27: "f32[1, 384, 14, 14]" = torch.ops.aten.convolution.default(add_64, arg148_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg148_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_258: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg149_1, -1);  arg149_1 = None
        unsqueeze_259: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_258, -1);  unsqueeze_258 = None
        sub_27: "f32[1, 384, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_27, unsqueeze_259);  convolution_27 = unsqueeze_259 = None
        add_65: "f32[384]" = torch.ops.aten.add.Tensor(arg150_1, 1e-05);  arg150_1 = None
        rsqrt_27: "f32[384]" = torch.ops.aten.rsqrt.default(add_65);  add_65 = None
        unsqueeze_260: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_27, -1);  rsqrt_27 = None
        unsqueeze_261: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_260, -1);  unsqueeze_260 = None
        mul_63: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(sub_27, unsqueeze_261);  sub_27 = unsqueeze_261 = None
        unsqueeze_262: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg151_1, -1);  arg151_1 = None
        unsqueeze_263: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_262, -1);  unsqueeze_262 = None
        mul_64: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(mul_63, unsqueeze_263);  mul_63 = unsqueeze_263 = None
        unsqueeze_264: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg152_1, -1);  arg152_1 = None
        unsqueeze_265: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_264, -1);  unsqueeze_264 = None
        add_66: "f32[1, 384, 14, 14]" = torch.ops.aten.add.Tensor(mul_64, unsqueeze_265);  mul_64 = unsqueeze_265 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        relu_21: "f32[1, 384, 14, 14]" = torch.ops.aten.relu.default(add_66);  add_66 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:331 in forward, code: x = self.conv_dw(x)
        convolution_28: "f32[1, 384, 14, 14]" = torch.ops.aten.convolution.default(relu_21, arg153_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 384);  relu_21 = arg153_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_266: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg154_1, -1);  arg154_1 = None
        unsqueeze_267: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_266, -1);  unsqueeze_266 = None
        sub_28: "f32[1, 384, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_28, unsqueeze_267);  convolution_28 = unsqueeze_267 = None
        add_67: "f32[384]" = torch.ops.aten.add.Tensor(arg155_1, 1e-05);  arg155_1 = None
        rsqrt_28: "f32[384]" = torch.ops.aten.rsqrt.default(add_67);  add_67 = None
        unsqueeze_268: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_28, -1);  rsqrt_28 = None
        unsqueeze_269: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_268, -1);  unsqueeze_268 = None
        mul_65: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(sub_28, unsqueeze_269);  sub_28 = unsqueeze_269 = None
        unsqueeze_270: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg156_1, -1);  arg156_1 = None
        unsqueeze_271: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_270, -1);  unsqueeze_270 = None
        mul_66: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(mul_65, unsqueeze_271);  mul_65 = unsqueeze_271 = None
        unsqueeze_272: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg157_1, -1);  arg157_1 = None
        unsqueeze_273: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_272, -1);  unsqueeze_272 = None
        add_68: "f32[1, 384, 14, 14]" = torch.ops.aten.add.Tensor(mul_66, unsqueeze_273);  mul_66 = unsqueeze_273 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        relu_22: "f32[1, 384, 14, 14]" = torch.ops.aten.relu.default(add_68);  add_68 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:335 in forward, code: x = self.conv_pwl(x)
        convolution_29: "f32[1, 64, 14, 14]" = torch.ops.aten.convolution.default(relu_22, arg158_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_22 = arg158_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_274: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg159_1, -1);  arg159_1 = None
        unsqueeze_275: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_274, -1);  unsqueeze_274 = None
        sub_29: "f32[1, 64, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_29, unsqueeze_275);  convolution_29 = unsqueeze_275 = None
        add_69: "f32[64]" = torch.ops.aten.add.Tensor(arg160_1, 1e-05);  arg160_1 = None
        rsqrt_29: "f32[64]" = torch.ops.aten.rsqrt.default(add_69);  add_69 = None
        unsqueeze_276: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_29, -1);  rsqrt_29 = None
        unsqueeze_277: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_276, -1);  unsqueeze_276 = None
        mul_67: "f32[1, 64, 14, 14]" = torch.ops.aten.mul.Tensor(sub_29, unsqueeze_277);  sub_29 = unsqueeze_277 = None
        unsqueeze_278: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg161_1, -1);  arg161_1 = None
        unsqueeze_279: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_278, -1);  unsqueeze_278 = None
        mul_68: "f32[1, 64, 14, 14]" = torch.ops.aten.mul.Tensor(mul_67, unsqueeze_279);  mul_67 = unsqueeze_279 = None
        unsqueeze_280: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg162_1, -1);  arg162_1 = None
        unsqueeze_281: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_280, -1);  unsqueeze_280 = None
        add_70: "f32[1, 64, 14, 14]" = torch.ops.aten.add.Tensor(mul_68, unsqueeze_281);  mul_68 = unsqueeze_281 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:338 in forward, code: x = self.drop_path(x) + shortcut
        add_71: "f32[1, 64, 14, 14]" = torch.ops.aten.add.Tensor(add_70, add_64);  add_70 = add_64 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:329 in forward, code: x = self.conv_pw(x)
        convolution_30: "f32[1, 384, 14, 14]" = torch.ops.aten.convolution.default(add_71, arg163_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_71 = arg163_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_282: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg164_1, -1);  arg164_1 = None
        unsqueeze_283: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_282, -1);  unsqueeze_282 = None
        sub_30: "f32[1, 384, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_30, unsqueeze_283);  convolution_30 = unsqueeze_283 = None
        add_72: "f32[384]" = torch.ops.aten.add.Tensor(arg165_1, 1e-05);  arg165_1 = None
        rsqrt_30: "f32[384]" = torch.ops.aten.rsqrt.default(add_72);  add_72 = None
        unsqueeze_284: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_30, -1);  rsqrt_30 = None
        unsqueeze_285: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_284, -1);  unsqueeze_284 = None
        mul_69: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(sub_30, unsqueeze_285);  sub_30 = unsqueeze_285 = None
        unsqueeze_286: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg166_1, -1);  arg166_1 = None
        unsqueeze_287: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_286, -1);  unsqueeze_286 = None
        mul_70: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(mul_69, unsqueeze_287);  mul_69 = unsqueeze_287 = None
        unsqueeze_288: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg167_1, -1);  arg167_1 = None
        unsqueeze_289: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_288, -1);  unsqueeze_288 = None
        add_73: "f32[1, 384, 14, 14]" = torch.ops.aten.add.Tensor(mul_70, unsqueeze_289);  mul_70 = unsqueeze_289 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        relu_23: "f32[1, 384, 14, 14]" = torch.ops.aten.relu.default(add_73);  add_73 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:331 in forward, code: x = self.conv_dw(x)
        convolution_31: "f32[1, 384, 14, 14]" = torch.ops.aten.convolution.default(relu_23, arg168_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 384);  relu_23 = arg168_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_290: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg169_1, -1);  arg169_1 = None
        unsqueeze_291: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_290, -1);  unsqueeze_290 = None
        sub_31: "f32[1, 384, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_31, unsqueeze_291);  convolution_31 = unsqueeze_291 = None
        add_74: "f32[384]" = torch.ops.aten.add.Tensor(arg170_1, 1e-05);  arg170_1 = None
        rsqrt_31: "f32[384]" = torch.ops.aten.rsqrt.default(add_74);  add_74 = None
        unsqueeze_292: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_31, -1);  rsqrt_31 = None
        unsqueeze_293: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_292, -1);  unsqueeze_292 = None
        mul_71: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(sub_31, unsqueeze_293);  sub_31 = unsqueeze_293 = None
        unsqueeze_294: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg171_1, -1);  arg171_1 = None
        unsqueeze_295: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_294, -1);  unsqueeze_294 = None
        mul_72: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(mul_71, unsqueeze_295);  mul_71 = unsqueeze_295 = None
        unsqueeze_296: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg172_1, -1);  arg172_1 = None
        unsqueeze_297: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_296, -1);  unsqueeze_296 = None
        add_75: "f32[1, 384, 14, 14]" = torch.ops.aten.add.Tensor(mul_72, unsqueeze_297);  mul_72 = unsqueeze_297 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        relu_24: "f32[1, 384, 14, 14]" = torch.ops.aten.relu.default(add_75);  add_75 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:79 in forward, code: x_se = x.mean((2, 3), keepdim=True)
        mean_3: "f32[1, 384, 1, 1]" = torch.ops.aten.mean.dim(relu_24, [2, 3], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_18: "f32[1, 384]" = torch.ops.aten.reshape.default(mean_3, [1, 384]);  mean_3 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_298: "f32[1, 1, 384]" = torch.ops.aten.unsqueeze.default(view_18, 1);  view_18 = None
        view_19: "f32[16, 384]" = torch.ops.aten.reshape.default(arg173_1, [16, 384]);  arg173_1 = None
        mul_73: "f32[1, 16, 384]" = torch.ops.aten.mul.Tensor(unsqueeze_298, view_19);  unsqueeze_298 = view_19 = None
        sum_7: "f32[1, 16]" = torch.ops.aten.sum.dim_IntList(mul_73, [-1]);  mul_73 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_76: "f32[1, 16]" = torch.ops.aten.add.Tensor(sum_7, arg174_1);  sum_7 = arg174_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_299: "f32[1, 16, 1]" = torch.ops.aten.unsqueeze.default(add_76, 2);  add_76 = None
        unsqueeze_300: "f32[1, 16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_299, 3);  unsqueeze_299 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:81 in forward, code: x_se = self.act1(x_se)
        relu_25: "f32[1, 16, 1, 1]" = torch.ops.aten.relu.default(unsqueeze_300);  unsqueeze_300 = None
        squeeze_6: "f32[1, 16, 1]" = torch.ops.aten.squeeze.dim(relu_25, 3);  relu_25 = None
        squeeze_7: "f32[1, 16]" = torch.ops.aten.squeeze.dim(squeeze_6, 2);  squeeze_6 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_307: "f32[1, 16, 1]" = torch.ops.aten.unsqueeze.default(squeeze_7, 2);  squeeze_7 = None
        unsqueeze_308: "f32[1, 16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_307, 3);  unsqueeze_307 = None
        view_23: "f32[1, 16]" = torch.ops.aten.reshape.default(unsqueeze_308, [1, 16]);  unsqueeze_308 = None
        unsqueeze_309: "f32[1, 1, 16]" = torch.ops.aten.unsqueeze.default(view_23, 1);  view_23 = None
        view_22: "f32[384, 16]" = torch.ops.aten.reshape.default(arg175_1, [384, 16]);  arg175_1 = None
        mul_74: "f32[1, 384, 16]" = torch.ops.aten.mul.Tensor(unsqueeze_309, view_22);  unsqueeze_309 = view_22 = None
        sum_8: "f32[1, 384]" = torch.ops.aten.sum.dim_IntList(mul_74, [-1]);  mul_74 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_77: "f32[1, 384]" = torch.ops.aten.add.Tensor(sum_8, arg176_1);  sum_8 = arg176_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_310: "f32[1, 384, 1]" = torch.ops.aten.unsqueeze.default(add_77, 2);  add_77 = None
        unsqueeze_311: "f32[1, 384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_310, 3);  unsqueeze_310 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:83 in forward, code: return x * self.gate(x_se)
        sigmoid_3: "f32[1, 384, 1, 1]" = torch.ops.aten.sigmoid.default(unsqueeze_311);  unsqueeze_311 = None
        mul_75: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(relu_24, sigmoid_3);  relu_24 = sigmoid_3 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:335 in forward, code: x = self.conv_pwl(x)
        convolution_32: "f32[1, 88, 14, 14]" = torch.ops.aten.convolution.default(mul_75, arg177_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_75 = arg177_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_312: "f32[88, 1]" = torch.ops.aten.unsqueeze.default(arg178_1, -1);  arg178_1 = None
        unsqueeze_313: "f32[88, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_312, -1);  unsqueeze_312 = None
        sub_32: "f32[1, 88, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_32, unsqueeze_313);  convolution_32 = unsqueeze_313 = None
        add_78: "f32[88]" = torch.ops.aten.add.Tensor(arg179_1, 1e-05);  arg179_1 = None
        rsqrt_32: "f32[88]" = torch.ops.aten.rsqrt.default(add_78);  add_78 = None
        unsqueeze_314: "f32[88, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_32, -1);  rsqrt_32 = None
        unsqueeze_315: "f32[88, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_314, -1);  unsqueeze_314 = None
        mul_76: "f32[1, 88, 14, 14]" = torch.ops.aten.mul.Tensor(sub_32, unsqueeze_315);  sub_32 = unsqueeze_315 = None
        unsqueeze_316: "f32[88, 1]" = torch.ops.aten.unsqueeze.default(arg180_1, -1);  arg180_1 = None
        unsqueeze_317: "f32[88, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_316, -1);  unsqueeze_316 = None
        mul_77: "f32[1, 88, 14, 14]" = torch.ops.aten.mul.Tensor(mul_76, unsqueeze_317);  mul_76 = unsqueeze_317 = None
        unsqueeze_318: "f32[88, 1]" = torch.ops.aten.unsqueeze.default(arg181_1, -1);  arg181_1 = None
        unsqueeze_319: "f32[88, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_318, -1);  unsqueeze_318 = None
        add_79: "f32[1, 88, 14, 14]" = torch.ops.aten.add.Tensor(mul_77, unsqueeze_319);  mul_77 = unsqueeze_319 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:329 in forward, code: x = self.conv_pw(x)
        convolution_33: "f32[1, 528, 14, 14]" = torch.ops.aten.convolution.default(add_79, arg182_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg182_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_320: "f32[528, 1]" = torch.ops.aten.unsqueeze.default(arg183_1, -1);  arg183_1 = None
        unsqueeze_321: "f32[528, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_320, -1);  unsqueeze_320 = None
        sub_33: "f32[1, 528, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_33, unsqueeze_321);  convolution_33 = unsqueeze_321 = None
        add_80: "f32[528]" = torch.ops.aten.add.Tensor(arg184_1, 1e-05);  arg184_1 = None
        rsqrt_33: "f32[528]" = torch.ops.aten.rsqrt.default(add_80);  add_80 = None
        unsqueeze_322: "f32[528, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_33, -1);  rsqrt_33 = None
        unsqueeze_323: "f32[528, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_322, -1);  unsqueeze_322 = None
        mul_78: "f32[1, 528, 14, 14]" = torch.ops.aten.mul.Tensor(sub_33, unsqueeze_323);  sub_33 = unsqueeze_323 = None
        unsqueeze_324: "f32[528, 1]" = torch.ops.aten.unsqueeze.default(arg185_1, -1);  arg185_1 = None
        unsqueeze_325: "f32[528, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_324, -1);  unsqueeze_324 = None
        mul_79: "f32[1, 528, 14, 14]" = torch.ops.aten.mul.Tensor(mul_78, unsqueeze_325);  mul_78 = unsqueeze_325 = None
        unsqueeze_326: "f32[528, 1]" = torch.ops.aten.unsqueeze.default(arg186_1, -1);  arg186_1 = None
        unsqueeze_327: "f32[528, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_326, -1);  unsqueeze_326 = None
        add_81: "f32[1, 528, 14, 14]" = torch.ops.aten.add.Tensor(mul_79, unsqueeze_327);  mul_79 = unsqueeze_327 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        relu_26: "f32[1, 528, 14, 14]" = torch.ops.aten.relu.default(add_81);  add_81 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:331 in forward, code: x = self.conv_dw(x)
        convolution_34: "f32[1, 528, 14, 14]" = torch.ops.aten.convolution.default(relu_26, arg187_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 528);  relu_26 = arg187_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_328: "f32[528, 1]" = torch.ops.aten.unsqueeze.default(arg188_1, -1);  arg188_1 = None
        unsqueeze_329: "f32[528, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_328, -1);  unsqueeze_328 = None
        sub_34: "f32[1, 528, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_34, unsqueeze_329);  convolution_34 = unsqueeze_329 = None
        add_82: "f32[528]" = torch.ops.aten.add.Tensor(arg189_1, 1e-05);  arg189_1 = None
        rsqrt_34: "f32[528]" = torch.ops.aten.rsqrt.default(add_82);  add_82 = None
        unsqueeze_330: "f32[528, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_34, -1);  rsqrt_34 = None
        unsqueeze_331: "f32[528, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_330, -1);  unsqueeze_330 = None
        mul_80: "f32[1, 528, 14, 14]" = torch.ops.aten.mul.Tensor(sub_34, unsqueeze_331);  sub_34 = unsqueeze_331 = None
        unsqueeze_332: "f32[528, 1]" = torch.ops.aten.unsqueeze.default(arg190_1, -1);  arg190_1 = None
        unsqueeze_333: "f32[528, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_332, -1);  unsqueeze_332 = None
        mul_81: "f32[1, 528, 14, 14]" = torch.ops.aten.mul.Tensor(mul_80, unsqueeze_333);  mul_80 = unsqueeze_333 = None
        unsqueeze_334: "f32[528, 1]" = torch.ops.aten.unsqueeze.default(arg191_1, -1);  arg191_1 = None
        unsqueeze_335: "f32[528, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_334, -1);  unsqueeze_334 = None
        add_83: "f32[1, 528, 14, 14]" = torch.ops.aten.add.Tensor(mul_81, unsqueeze_335);  mul_81 = unsqueeze_335 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        relu_27: "f32[1, 528, 14, 14]" = torch.ops.aten.relu.default(add_83);  add_83 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:79 in forward, code: x_se = x.mean((2, 3), keepdim=True)
        mean_4: "f32[1, 528, 1, 1]" = torch.ops.aten.mean.dim(relu_27, [2, 3], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_24: "f32[1, 528]" = torch.ops.aten.reshape.default(mean_4, [1, 528]);  mean_4 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_336: "f32[1, 1, 528]" = torch.ops.aten.unsqueeze.default(view_24, 1);  view_24 = None
        view_25: "f32[22, 528]" = torch.ops.aten.reshape.default(arg192_1, [22, 528]);  arg192_1 = None
        mul_82: "f32[1, 22, 528]" = torch.ops.aten.mul.Tensor(unsqueeze_336, view_25);  unsqueeze_336 = view_25 = None
        sum_9: "f32[1, 22]" = torch.ops.aten.sum.dim_IntList(mul_82, [-1]);  mul_82 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_84: "f32[1, 22]" = torch.ops.aten.add.Tensor(sum_9, arg193_1);  sum_9 = arg193_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_337: "f32[1, 22, 1]" = torch.ops.aten.unsqueeze.default(add_84, 2);  add_84 = None
        unsqueeze_338: "f32[1, 22, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_337, 3);  unsqueeze_337 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:81 in forward, code: x_se = self.act1(x_se)
        relu_28: "f32[1, 22, 1, 1]" = torch.ops.aten.relu.default(unsqueeze_338);  unsqueeze_338 = None
        squeeze_8: "f32[1, 22, 1]" = torch.ops.aten.squeeze.dim(relu_28, 3);  relu_28 = None
        squeeze_9: "f32[1, 22]" = torch.ops.aten.squeeze.dim(squeeze_8, 2);  squeeze_8 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_345: "f32[1, 22, 1]" = torch.ops.aten.unsqueeze.default(squeeze_9, 2);  squeeze_9 = None
        unsqueeze_346: "f32[1, 22, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_345, 3);  unsqueeze_345 = None
        view_29: "f32[1, 22]" = torch.ops.aten.reshape.default(unsqueeze_346, [1, 22]);  unsqueeze_346 = None
        unsqueeze_347: "f32[1, 1, 22]" = torch.ops.aten.unsqueeze.default(view_29, 1);  view_29 = None
        view_28: "f32[528, 22]" = torch.ops.aten.reshape.default(arg194_1, [528, 22]);  arg194_1 = None
        mul_83: "f32[1, 528, 22]" = torch.ops.aten.mul.Tensor(unsqueeze_347, view_28);  unsqueeze_347 = view_28 = None
        sum_10: "f32[1, 528]" = torch.ops.aten.sum.dim_IntList(mul_83, [-1]);  mul_83 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_85: "f32[1, 528]" = torch.ops.aten.add.Tensor(sum_10, arg195_1);  sum_10 = arg195_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_348: "f32[1, 528, 1]" = torch.ops.aten.unsqueeze.default(add_85, 2);  add_85 = None
        unsqueeze_349: "f32[1, 528, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_348, 3);  unsqueeze_348 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:83 in forward, code: return x * self.gate(x_se)
        sigmoid_4: "f32[1, 528, 1, 1]" = torch.ops.aten.sigmoid.default(unsqueeze_349);  unsqueeze_349 = None
        mul_84: "f32[1, 528, 14, 14]" = torch.ops.aten.mul.Tensor(relu_27, sigmoid_4);  relu_27 = sigmoid_4 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:335 in forward, code: x = self.conv_pwl(x)
        convolution_35: "f32[1, 88, 14, 14]" = torch.ops.aten.convolution.default(mul_84, arg196_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_84 = arg196_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_350: "f32[88, 1]" = torch.ops.aten.unsqueeze.default(arg197_1, -1);  arg197_1 = None
        unsqueeze_351: "f32[88, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_350, -1);  unsqueeze_350 = None
        sub_35: "f32[1, 88, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_35, unsqueeze_351);  convolution_35 = unsqueeze_351 = None
        add_86: "f32[88]" = torch.ops.aten.add.Tensor(arg198_1, 1e-05);  arg198_1 = None
        rsqrt_35: "f32[88]" = torch.ops.aten.rsqrt.default(add_86);  add_86 = None
        unsqueeze_352: "f32[88, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_35, -1);  rsqrt_35 = None
        unsqueeze_353: "f32[88, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_352, -1);  unsqueeze_352 = None
        mul_85: "f32[1, 88, 14, 14]" = torch.ops.aten.mul.Tensor(sub_35, unsqueeze_353);  sub_35 = unsqueeze_353 = None
        unsqueeze_354: "f32[88, 1]" = torch.ops.aten.unsqueeze.default(arg199_1, -1);  arg199_1 = None
        unsqueeze_355: "f32[88, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_354, -1);  unsqueeze_354 = None
        mul_86: "f32[1, 88, 14, 14]" = torch.ops.aten.mul.Tensor(mul_85, unsqueeze_355);  mul_85 = unsqueeze_355 = None
        unsqueeze_356: "f32[88, 1]" = torch.ops.aten.unsqueeze.default(arg200_1, -1);  arg200_1 = None
        unsqueeze_357: "f32[88, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_356, -1);  unsqueeze_356 = None
        add_87: "f32[1, 88, 14, 14]" = torch.ops.aten.add.Tensor(mul_86, unsqueeze_357);  mul_86 = unsqueeze_357 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:338 in forward, code: x = self.drop_path(x) + shortcut
        add_88: "f32[1, 88, 14, 14]" = torch.ops.aten.add.Tensor(add_87, add_79);  add_87 = add_79 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:329 in forward, code: x = self.conv_pw(x)
        convolution_36: "f32[1, 528, 14, 14]" = torch.ops.aten.convolution.default(add_88, arg201_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_88 = arg201_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_358: "f32[528, 1]" = torch.ops.aten.unsqueeze.default(arg202_1, -1);  arg202_1 = None
        unsqueeze_359: "f32[528, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_358, -1);  unsqueeze_358 = None
        sub_36: "f32[1, 528, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_36, unsqueeze_359);  convolution_36 = unsqueeze_359 = None
        add_89: "f32[528]" = torch.ops.aten.add.Tensor(arg203_1, 1e-05);  arg203_1 = None
        rsqrt_36: "f32[528]" = torch.ops.aten.rsqrt.default(add_89);  add_89 = None
        unsqueeze_360: "f32[528, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_36, -1);  rsqrt_36 = None
        unsqueeze_361: "f32[528, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_360, -1);  unsqueeze_360 = None
        mul_87: "f32[1, 528, 14, 14]" = torch.ops.aten.mul.Tensor(sub_36, unsqueeze_361);  sub_36 = unsqueeze_361 = None
        unsqueeze_362: "f32[528, 1]" = torch.ops.aten.unsqueeze.default(arg204_1, -1);  arg204_1 = None
        unsqueeze_363: "f32[528, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_362, -1);  unsqueeze_362 = None
        mul_88: "f32[1, 528, 14, 14]" = torch.ops.aten.mul.Tensor(mul_87, unsqueeze_363);  mul_87 = unsqueeze_363 = None
        unsqueeze_364: "f32[528, 1]" = torch.ops.aten.unsqueeze.default(arg205_1, -1);  arg205_1 = None
        unsqueeze_365: "f32[528, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_364, -1);  unsqueeze_364 = None
        add_90: "f32[1, 528, 14, 14]" = torch.ops.aten.add.Tensor(mul_88, unsqueeze_365);  mul_88 = unsqueeze_365 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        relu_29: "f32[1, 528, 14, 14]" = torch.ops.aten.relu.default(add_90);  add_90 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:331 in forward, code: x = self.conv_dw(x)
        convolution_37: "f32[1, 528, 7, 7]" = torch.ops.aten.convolution.default(relu_29, arg206_1, None, [2, 2], [2, 2], [1, 1], False, [0, 0], 528);  relu_29 = arg206_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_366: "f32[528, 1]" = torch.ops.aten.unsqueeze.default(arg207_1, -1);  arg207_1 = None
        unsqueeze_367: "f32[528, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_366, -1);  unsqueeze_366 = None
        sub_37: "f32[1, 528, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_37, unsqueeze_367);  convolution_37 = unsqueeze_367 = None
        add_91: "f32[528]" = torch.ops.aten.add.Tensor(arg208_1, 1e-05);  arg208_1 = None
        rsqrt_37: "f32[528]" = torch.ops.aten.rsqrt.default(add_91);  add_91 = None
        unsqueeze_368: "f32[528, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_37, -1);  rsqrt_37 = None
        unsqueeze_369: "f32[528, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_368, -1);  unsqueeze_368 = None
        mul_89: "f32[1, 528, 7, 7]" = torch.ops.aten.mul.Tensor(sub_37, unsqueeze_369);  sub_37 = unsqueeze_369 = None
        unsqueeze_370: "f32[528, 1]" = torch.ops.aten.unsqueeze.default(arg209_1, -1);  arg209_1 = None
        unsqueeze_371: "f32[528, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_370, -1);  unsqueeze_370 = None
        mul_90: "f32[1, 528, 7, 7]" = torch.ops.aten.mul.Tensor(mul_89, unsqueeze_371);  mul_89 = unsqueeze_371 = None
        unsqueeze_372: "f32[528, 1]" = torch.ops.aten.unsqueeze.default(arg210_1, -1);  arg210_1 = None
        unsqueeze_373: "f32[528, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_372, -1);  unsqueeze_372 = None
        add_92: "f32[1, 528, 7, 7]" = torch.ops.aten.add.Tensor(mul_90, unsqueeze_373);  mul_90 = unsqueeze_373 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        relu_30: "f32[1, 528, 7, 7]" = torch.ops.aten.relu.default(add_92);  add_92 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:79 in forward, code: x_se = x.mean((2, 3), keepdim=True)
        mean_5: "f32[1, 528, 1, 1]" = torch.ops.aten.mean.dim(relu_30, [2, 3], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_30: "f32[1, 528]" = torch.ops.aten.reshape.default(mean_5, [1, 528]);  mean_5 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_374: "f32[1, 1, 528]" = torch.ops.aten.unsqueeze.default(view_30, 1);  view_30 = None
        view_31: "f32[22, 528]" = torch.ops.aten.reshape.default(arg211_1, [22, 528]);  arg211_1 = None
        mul_91: "f32[1, 22, 528]" = torch.ops.aten.mul.Tensor(unsqueeze_374, view_31);  unsqueeze_374 = view_31 = None
        sum_11: "f32[1, 22]" = torch.ops.aten.sum.dim_IntList(mul_91, [-1]);  mul_91 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_93: "f32[1, 22]" = torch.ops.aten.add.Tensor(sum_11, arg212_1);  sum_11 = arg212_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_375: "f32[1, 22, 1]" = torch.ops.aten.unsqueeze.default(add_93, 2);  add_93 = None
        unsqueeze_376: "f32[1, 22, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_375, 3);  unsqueeze_375 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:81 in forward, code: x_se = self.act1(x_se)
        relu_31: "f32[1, 22, 1, 1]" = torch.ops.aten.relu.default(unsqueeze_376);  unsqueeze_376 = None
        squeeze_10: "f32[1, 22, 1]" = torch.ops.aten.squeeze.dim(relu_31, 3);  relu_31 = None
        squeeze_11: "f32[1, 22]" = torch.ops.aten.squeeze.dim(squeeze_10, 2);  squeeze_10 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_383: "f32[1, 22, 1]" = torch.ops.aten.unsqueeze.default(squeeze_11, 2);  squeeze_11 = None
        unsqueeze_384: "f32[1, 22, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_383, 3);  unsqueeze_383 = None
        view_35: "f32[1, 22]" = torch.ops.aten.reshape.default(unsqueeze_384, [1, 22]);  unsqueeze_384 = None
        unsqueeze_385: "f32[1, 1, 22]" = torch.ops.aten.unsqueeze.default(view_35, 1);  view_35 = None
        view_34: "f32[528, 22]" = torch.ops.aten.reshape.default(arg213_1, [528, 22]);  arg213_1 = None
        mul_92: "f32[1, 528, 22]" = torch.ops.aten.mul.Tensor(unsqueeze_385, view_34);  unsqueeze_385 = view_34 = None
        sum_12: "f32[1, 528]" = torch.ops.aten.sum.dim_IntList(mul_92, [-1]);  mul_92 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_94: "f32[1, 528]" = torch.ops.aten.add.Tensor(sum_12, arg214_1);  sum_12 = arg214_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_386: "f32[1, 528, 1]" = torch.ops.aten.unsqueeze.default(add_94, 2);  add_94 = None
        unsqueeze_387: "f32[1, 528, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_386, 3);  unsqueeze_386 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:83 in forward, code: return x * self.gate(x_se)
        sigmoid_5: "f32[1, 528, 1, 1]" = torch.ops.aten.sigmoid.default(unsqueeze_387);  unsqueeze_387 = None
        mul_93: "f32[1, 528, 7, 7]" = torch.ops.aten.mul.Tensor(relu_30, sigmoid_5);  relu_30 = sigmoid_5 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:335 in forward, code: x = self.conv_pwl(x)
        convolution_38: "f32[1, 120, 7, 7]" = torch.ops.aten.convolution.default(mul_93, arg215_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_93 = arg215_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_388: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(arg216_1, -1);  arg216_1 = None
        unsqueeze_389: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_388, -1);  unsqueeze_388 = None
        sub_38: "f32[1, 120, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_38, unsqueeze_389);  convolution_38 = unsqueeze_389 = None
        add_95: "f32[120]" = torch.ops.aten.add.Tensor(arg217_1, 1e-05);  arg217_1 = None
        rsqrt_38: "f32[120]" = torch.ops.aten.rsqrt.default(add_95);  add_95 = None
        unsqueeze_390: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_38, -1);  rsqrt_38 = None
        unsqueeze_391: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_390, -1);  unsqueeze_390 = None
        mul_94: "f32[1, 120, 7, 7]" = torch.ops.aten.mul.Tensor(sub_38, unsqueeze_391);  sub_38 = unsqueeze_391 = None
        unsqueeze_392: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(arg218_1, -1);  arg218_1 = None
        unsqueeze_393: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_392, -1);  unsqueeze_392 = None
        mul_95: "f32[1, 120, 7, 7]" = torch.ops.aten.mul.Tensor(mul_94, unsqueeze_393);  mul_94 = unsqueeze_393 = None
        unsqueeze_394: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(arg219_1, -1);  arg219_1 = None
        unsqueeze_395: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_394, -1);  unsqueeze_394 = None
        add_96: "f32[1, 120, 7, 7]" = torch.ops.aten.add.Tensor(mul_95, unsqueeze_395);  mul_95 = unsqueeze_395 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:329 in forward, code: x = self.conv_pw(x)
        convolution_39: "f32[1, 720, 7, 7]" = torch.ops.aten.convolution.default(add_96, arg220_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg220_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_396: "f32[720, 1]" = torch.ops.aten.unsqueeze.default(arg221_1, -1);  arg221_1 = None
        unsqueeze_397: "f32[720, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_396, -1);  unsqueeze_396 = None
        sub_39: "f32[1, 720, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_39, unsqueeze_397);  convolution_39 = unsqueeze_397 = None
        add_97: "f32[720]" = torch.ops.aten.add.Tensor(arg222_1, 1e-05);  arg222_1 = None
        rsqrt_39: "f32[720]" = torch.ops.aten.rsqrt.default(add_97);  add_97 = None
        unsqueeze_398: "f32[720, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_39, -1);  rsqrt_39 = None
        unsqueeze_399: "f32[720, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_398, -1);  unsqueeze_398 = None
        mul_96: "f32[1, 720, 7, 7]" = torch.ops.aten.mul.Tensor(sub_39, unsqueeze_399);  sub_39 = unsqueeze_399 = None
        unsqueeze_400: "f32[720, 1]" = torch.ops.aten.unsqueeze.default(arg223_1, -1);  arg223_1 = None
        unsqueeze_401: "f32[720, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_400, -1);  unsqueeze_400 = None
        mul_97: "f32[1, 720, 7, 7]" = torch.ops.aten.mul.Tensor(mul_96, unsqueeze_401);  mul_96 = unsqueeze_401 = None
        unsqueeze_402: "f32[720, 1]" = torch.ops.aten.unsqueeze.default(arg224_1, -1);  arg224_1 = None
        unsqueeze_403: "f32[720, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_402, -1);  unsqueeze_402 = None
        add_98: "f32[1, 720, 7, 7]" = torch.ops.aten.add.Tensor(mul_97, unsqueeze_403);  mul_97 = unsqueeze_403 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        relu_32: "f32[1, 720, 7, 7]" = torch.ops.aten.relu.default(add_98);  add_98 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:331 in forward, code: x = self.conv_dw(x)
        convolution_40: "f32[1, 720, 7, 7]" = torch.ops.aten.convolution.default(relu_32, arg225_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 720);  relu_32 = arg225_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_404: "f32[720, 1]" = torch.ops.aten.unsqueeze.default(arg226_1, -1);  arg226_1 = None
        unsqueeze_405: "f32[720, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_404, -1);  unsqueeze_404 = None
        sub_40: "f32[1, 720, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_40, unsqueeze_405);  convolution_40 = unsqueeze_405 = None
        add_99: "f32[720]" = torch.ops.aten.add.Tensor(arg227_1, 1e-05);  arg227_1 = None
        rsqrt_40: "f32[720]" = torch.ops.aten.rsqrt.default(add_99);  add_99 = None
        unsqueeze_406: "f32[720, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_40, -1);  rsqrt_40 = None
        unsqueeze_407: "f32[720, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_406, -1);  unsqueeze_406 = None
        mul_98: "f32[1, 720, 7, 7]" = torch.ops.aten.mul.Tensor(sub_40, unsqueeze_407);  sub_40 = unsqueeze_407 = None
        unsqueeze_408: "f32[720, 1]" = torch.ops.aten.unsqueeze.default(arg228_1, -1);  arg228_1 = None
        unsqueeze_409: "f32[720, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_408, -1);  unsqueeze_408 = None
        mul_99: "f32[1, 720, 7, 7]" = torch.ops.aten.mul.Tensor(mul_98, unsqueeze_409);  mul_98 = unsqueeze_409 = None
        unsqueeze_410: "f32[720, 1]" = torch.ops.aten.unsqueeze.default(arg229_1, -1);  arg229_1 = None
        unsqueeze_411: "f32[720, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_410, -1);  unsqueeze_410 = None
        add_100: "f32[1, 720, 7, 7]" = torch.ops.aten.add.Tensor(mul_99, unsqueeze_411);  mul_99 = unsqueeze_411 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        relu_33: "f32[1, 720, 7, 7]" = torch.ops.aten.relu.default(add_100);  add_100 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:79 in forward, code: x_se = x.mean((2, 3), keepdim=True)
        mean_6: "f32[1, 720, 1, 1]" = torch.ops.aten.mean.dim(relu_33, [2, 3], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_36: "f32[1, 720]" = torch.ops.aten.reshape.default(mean_6, [1, 720]);  mean_6 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_412: "f32[1, 1, 720]" = torch.ops.aten.unsqueeze.default(view_36, 1);  view_36 = None
        view_37: "f32[30, 720]" = torch.ops.aten.reshape.default(arg230_1, [30, 720]);  arg230_1 = None
        mul_100: "f32[1, 30, 720]" = torch.ops.aten.mul.Tensor(unsqueeze_412, view_37);  unsqueeze_412 = view_37 = None
        sum_13: "f32[1, 30]" = torch.ops.aten.sum.dim_IntList(mul_100, [-1]);  mul_100 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_101: "f32[1, 30]" = torch.ops.aten.add.Tensor(sum_13, arg231_1);  sum_13 = arg231_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_413: "f32[1, 30, 1]" = torch.ops.aten.unsqueeze.default(add_101, 2);  add_101 = None
        unsqueeze_414: "f32[1, 30, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_413, 3);  unsqueeze_413 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:81 in forward, code: x_se = self.act1(x_se)
        relu_34: "f32[1, 30, 1, 1]" = torch.ops.aten.relu.default(unsqueeze_414);  unsqueeze_414 = None
        squeeze_12: "f32[1, 30, 1]" = torch.ops.aten.squeeze.dim(relu_34, 3);  relu_34 = None
        squeeze_13: "f32[1, 30]" = torch.ops.aten.squeeze.dim(squeeze_12, 2);  squeeze_12 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_421: "f32[1, 30, 1]" = torch.ops.aten.unsqueeze.default(squeeze_13, 2);  squeeze_13 = None
        unsqueeze_422: "f32[1, 30, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_421, 3);  unsqueeze_421 = None
        view_41: "f32[1, 30]" = torch.ops.aten.reshape.default(unsqueeze_422, [1, 30]);  unsqueeze_422 = None
        unsqueeze_423: "f32[1, 1, 30]" = torch.ops.aten.unsqueeze.default(view_41, 1);  view_41 = None
        view_40: "f32[720, 30]" = torch.ops.aten.reshape.default(arg232_1, [720, 30]);  arg232_1 = None
        mul_101: "f32[1, 720, 30]" = torch.ops.aten.mul.Tensor(unsqueeze_423, view_40);  unsqueeze_423 = view_40 = None
        sum_14: "f32[1, 720]" = torch.ops.aten.sum.dim_IntList(mul_101, [-1]);  mul_101 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_102: "f32[1, 720]" = torch.ops.aten.add.Tensor(sum_14, arg233_1);  sum_14 = arg233_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_424: "f32[1, 720, 1]" = torch.ops.aten.unsqueeze.default(add_102, 2);  add_102 = None
        unsqueeze_425: "f32[1, 720, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_424, 3);  unsqueeze_424 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:83 in forward, code: return x * self.gate(x_se)
        sigmoid_6: "f32[1, 720, 1, 1]" = torch.ops.aten.sigmoid.default(unsqueeze_425);  unsqueeze_425 = None
        mul_102: "f32[1, 720, 7, 7]" = torch.ops.aten.mul.Tensor(relu_33, sigmoid_6);  relu_33 = sigmoid_6 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:335 in forward, code: x = self.conv_pwl(x)
        convolution_41: "f32[1, 120, 7, 7]" = torch.ops.aten.convolution.default(mul_102, arg234_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_102 = arg234_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_426: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(arg235_1, -1);  arg235_1 = None
        unsqueeze_427: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_426, -1);  unsqueeze_426 = None
        sub_41: "f32[1, 120, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_41, unsqueeze_427);  convolution_41 = unsqueeze_427 = None
        add_103: "f32[120]" = torch.ops.aten.add.Tensor(arg236_1, 1e-05);  arg236_1 = None
        rsqrt_41: "f32[120]" = torch.ops.aten.rsqrt.default(add_103);  add_103 = None
        unsqueeze_428: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_41, -1);  rsqrt_41 = None
        unsqueeze_429: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_428, -1);  unsqueeze_428 = None
        mul_103: "f32[1, 120, 7, 7]" = torch.ops.aten.mul.Tensor(sub_41, unsqueeze_429);  sub_41 = unsqueeze_429 = None
        unsqueeze_430: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(arg237_1, -1);  arg237_1 = None
        unsqueeze_431: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_430, -1);  unsqueeze_430 = None
        mul_104: "f32[1, 120, 7, 7]" = torch.ops.aten.mul.Tensor(mul_103, unsqueeze_431);  mul_103 = unsqueeze_431 = None
        unsqueeze_432: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(arg238_1, -1);  arg238_1 = None
        unsqueeze_433: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_432, -1);  unsqueeze_432 = None
        add_104: "f32[1, 120, 7, 7]" = torch.ops.aten.add.Tensor(mul_104, unsqueeze_433);  mul_104 = unsqueeze_433 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:338 in forward, code: x = self.drop_path(x) + shortcut
        add_105: "f32[1, 120, 7, 7]" = torch.ops.aten.add.Tensor(add_104, add_96);  add_104 = add_96 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:329 in forward, code: x = self.conv_pw(x)
        convolution_42: "f32[1, 720, 7, 7]" = torch.ops.aten.convolution.default(add_105, arg239_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg239_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_434: "f32[720, 1]" = torch.ops.aten.unsqueeze.default(arg240_1, -1);  arg240_1 = None
        unsqueeze_435: "f32[720, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_434, -1);  unsqueeze_434 = None
        sub_42: "f32[1, 720, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_42, unsqueeze_435);  convolution_42 = unsqueeze_435 = None
        add_106: "f32[720]" = torch.ops.aten.add.Tensor(arg241_1, 1e-05);  arg241_1 = None
        rsqrt_42: "f32[720]" = torch.ops.aten.rsqrt.default(add_106);  add_106 = None
        unsqueeze_436: "f32[720, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_42, -1);  rsqrt_42 = None
        unsqueeze_437: "f32[720, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_436, -1);  unsqueeze_436 = None
        mul_105: "f32[1, 720, 7, 7]" = torch.ops.aten.mul.Tensor(sub_42, unsqueeze_437);  sub_42 = unsqueeze_437 = None
        unsqueeze_438: "f32[720, 1]" = torch.ops.aten.unsqueeze.default(arg242_1, -1);  arg242_1 = None
        unsqueeze_439: "f32[720, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_438, -1);  unsqueeze_438 = None
        mul_106: "f32[1, 720, 7, 7]" = torch.ops.aten.mul.Tensor(mul_105, unsqueeze_439);  mul_105 = unsqueeze_439 = None
        unsqueeze_440: "f32[720, 1]" = torch.ops.aten.unsqueeze.default(arg243_1, -1);  arg243_1 = None
        unsqueeze_441: "f32[720, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_440, -1);  unsqueeze_440 = None
        add_107: "f32[1, 720, 7, 7]" = torch.ops.aten.add.Tensor(mul_106, unsqueeze_441);  mul_106 = unsqueeze_441 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        relu_35: "f32[1, 720, 7, 7]" = torch.ops.aten.relu.default(add_107);  add_107 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:331 in forward, code: x = self.conv_dw(x)
        convolution_43: "f32[1, 720, 7, 7]" = torch.ops.aten.convolution.default(relu_35, arg244_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 720);  relu_35 = arg244_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_442: "f32[720, 1]" = torch.ops.aten.unsqueeze.default(arg245_1, -1);  arg245_1 = None
        unsqueeze_443: "f32[720, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_442, -1);  unsqueeze_442 = None
        sub_43: "f32[1, 720, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_43, unsqueeze_443);  convolution_43 = unsqueeze_443 = None
        add_108: "f32[720]" = torch.ops.aten.add.Tensor(arg246_1, 1e-05);  arg246_1 = None
        rsqrt_43: "f32[720]" = torch.ops.aten.rsqrt.default(add_108);  add_108 = None
        unsqueeze_444: "f32[720, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_43, -1);  rsqrt_43 = None
        unsqueeze_445: "f32[720, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_444, -1);  unsqueeze_444 = None
        mul_107: "f32[1, 720, 7, 7]" = torch.ops.aten.mul.Tensor(sub_43, unsqueeze_445);  sub_43 = unsqueeze_445 = None
        unsqueeze_446: "f32[720, 1]" = torch.ops.aten.unsqueeze.default(arg247_1, -1);  arg247_1 = None
        unsqueeze_447: "f32[720, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_446, -1);  unsqueeze_446 = None
        mul_108: "f32[1, 720, 7, 7]" = torch.ops.aten.mul.Tensor(mul_107, unsqueeze_447);  mul_107 = unsqueeze_447 = None
        unsqueeze_448: "f32[720, 1]" = torch.ops.aten.unsqueeze.default(arg248_1, -1);  arg248_1 = None
        unsqueeze_449: "f32[720, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_448, -1);  unsqueeze_448 = None
        add_109: "f32[1, 720, 7, 7]" = torch.ops.aten.add.Tensor(mul_108, unsqueeze_449);  mul_108 = unsqueeze_449 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        relu_36: "f32[1, 720, 7, 7]" = torch.ops.aten.relu.default(add_109);  add_109 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:79 in forward, code: x_se = x.mean((2, 3), keepdim=True)
        mean_7: "f32[1, 720, 1, 1]" = torch.ops.aten.mean.dim(relu_36, [2, 3], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_42: "f32[1, 720]" = torch.ops.aten.reshape.default(mean_7, [1, 720]);  mean_7 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_450: "f32[1, 1, 720]" = torch.ops.aten.unsqueeze.default(view_42, 1);  view_42 = None
        view_43: "f32[30, 720]" = torch.ops.aten.reshape.default(arg249_1, [30, 720]);  arg249_1 = None
        mul_109: "f32[1, 30, 720]" = torch.ops.aten.mul.Tensor(unsqueeze_450, view_43);  unsqueeze_450 = view_43 = None
        sum_15: "f32[1, 30]" = torch.ops.aten.sum.dim_IntList(mul_109, [-1]);  mul_109 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_110: "f32[1, 30]" = torch.ops.aten.add.Tensor(sum_15, arg250_1);  sum_15 = arg250_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_451: "f32[1, 30, 1]" = torch.ops.aten.unsqueeze.default(add_110, 2);  add_110 = None
        unsqueeze_452: "f32[1, 30, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_451, 3);  unsqueeze_451 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:81 in forward, code: x_se = self.act1(x_se)
        relu_37: "f32[1, 30, 1, 1]" = torch.ops.aten.relu.default(unsqueeze_452);  unsqueeze_452 = None
        squeeze_14: "f32[1, 30, 1]" = torch.ops.aten.squeeze.dim(relu_37, 3);  relu_37 = None
        squeeze_15: "f32[1, 30]" = torch.ops.aten.squeeze.dim(squeeze_14, 2);  squeeze_14 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_459: "f32[1, 30, 1]" = torch.ops.aten.unsqueeze.default(squeeze_15, 2);  squeeze_15 = None
        unsqueeze_460: "f32[1, 30, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_459, 3);  unsqueeze_459 = None
        view_47: "f32[1, 30]" = torch.ops.aten.reshape.default(unsqueeze_460, [1, 30]);  unsqueeze_460 = None
        unsqueeze_461: "f32[1, 1, 30]" = torch.ops.aten.unsqueeze.default(view_47, 1);  view_47 = None
        view_46: "f32[720, 30]" = torch.ops.aten.reshape.default(arg251_1, [720, 30]);  arg251_1 = None
        mul_110: "f32[1, 720, 30]" = torch.ops.aten.mul.Tensor(unsqueeze_461, view_46);  unsqueeze_461 = view_46 = None
        sum_16: "f32[1, 720]" = torch.ops.aten.sum.dim_IntList(mul_110, [-1]);  mul_110 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_111: "f32[1, 720]" = torch.ops.aten.add.Tensor(sum_16, arg252_1);  sum_16 = arg252_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_462: "f32[1, 720, 1]" = torch.ops.aten.unsqueeze.default(add_111, 2);  add_111 = None
        unsqueeze_463: "f32[1, 720, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_462, 3);  unsqueeze_462 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:83 in forward, code: return x * self.gate(x_se)
        sigmoid_7: "f32[1, 720, 1, 1]" = torch.ops.aten.sigmoid.default(unsqueeze_463);  unsqueeze_463 = None
        mul_111: "f32[1, 720, 7, 7]" = torch.ops.aten.mul.Tensor(relu_36, sigmoid_7);  relu_36 = sigmoid_7 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:335 in forward, code: x = self.conv_pwl(x)
        convolution_44: "f32[1, 120, 7, 7]" = torch.ops.aten.convolution.default(mul_111, arg253_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_111 = arg253_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_464: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(arg254_1, -1);  arg254_1 = None
        unsqueeze_465: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_464, -1);  unsqueeze_464 = None
        sub_44: "f32[1, 120, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_44, unsqueeze_465);  convolution_44 = unsqueeze_465 = None
        add_112: "f32[120]" = torch.ops.aten.add.Tensor(arg255_1, 1e-05);  arg255_1 = None
        rsqrt_44: "f32[120]" = torch.ops.aten.rsqrt.default(add_112);  add_112 = None
        unsqueeze_466: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_44, -1);  rsqrt_44 = None
        unsqueeze_467: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_466, -1);  unsqueeze_466 = None
        mul_112: "f32[1, 120, 7, 7]" = torch.ops.aten.mul.Tensor(sub_44, unsqueeze_467);  sub_44 = unsqueeze_467 = None
        unsqueeze_468: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(arg256_1, -1);  arg256_1 = None
        unsqueeze_469: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_468, -1);  unsqueeze_468 = None
        mul_113: "f32[1, 120, 7, 7]" = torch.ops.aten.mul.Tensor(mul_112, unsqueeze_469);  mul_112 = unsqueeze_469 = None
        unsqueeze_470: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(arg257_1, -1);  arg257_1 = None
        unsqueeze_471: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_470, -1);  unsqueeze_470 = None
        add_113: "f32[1, 120, 7, 7]" = torch.ops.aten.add.Tensor(mul_113, unsqueeze_471);  mul_113 = unsqueeze_471 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:338 in forward, code: x = self.drop_path(x) + shortcut
        add_114: "f32[1, 120, 7, 7]" = torch.ops.aten.add.Tensor(add_113, add_105);  add_113 = add_105 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:329 in forward, code: x = self.conv_pw(x)
        convolution_45: "f32[1, 720, 7, 7]" = torch.ops.aten.convolution.default(add_114, arg258_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_114 = arg258_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_472: "f32[720, 1]" = torch.ops.aten.unsqueeze.default(arg259_1, -1);  arg259_1 = None
        unsqueeze_473: "f32[720, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_472, -1);  unsqueeze_472 = None
        sub_45: "f32[1, 720, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_45, unsqueeze_473);  convolution_45 = unsqueeze_473 = None
        add_115: "f32[720]" = torch.ops.aten.add.Tensor(arg260_1, 1e-05);  arg260_1 = None
        rsqrt_45: "f32[720]" = torch.ops.aten.rsqrt.default(add_115);  add_115 = None
        unsqueeze_474: "f32[720, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_45, -1);  rsqrt_45 = None
        unsqueeze_475: "f32[720, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_474, -1);  unsqueeze_474 = None
        mul_114: "f32[1, 720, 7, 7]" = torch.ops.aten.mul.Tensor(sub_45, unsqueeze_475);  sub_45 = unsqueeze_475 = None
        unsqueeze_476: "f32[720, 1]" = torch.ops.aten.unsqueeze.default(arg261_1, -1);  arg261_1 = None
        unsqueeze_477: "f32[720, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_476, -1);  unsqueeze_476 = None
        mul_115: "f32[1, 720, 7, 7]" = torch.ops.aten.mul.Tensor(mul_114, unsqueeze_477);  mul_114 = unsqueeze_477 = None
        unsqueeze_478: "f32[720, 1]" = torch.ops.aten.unsqueeze.default(arg262_1, -1);  arg262_1 = None
        unsqueeze_479: "f32[720, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_478, -1);  unsqueeze_478 = None
        add_116: "f32[1, 720, 7, 7]" = torch.ops.aten.add.Tensor(mul_115, unsqueeze_479);  mul_115 = unsqueeze_479 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        relu_38: "f32[1, 720, 7, 7]" = torch.ops.aten.relu.default(add_116);  add_116 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:331 in forward, code: x = self.conv_dw(x)
        convolution_46: "f32[1, 720, 7, 7]" = torch.ops.aten.convolution.default(relu_38, arg263_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 720);  relu_38 = arg263_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_480: "f32[720, 1]" = torch.ops.aten.unsqueeze.default(arg264_1, -1);  arg264_1 = None
        unsqueeze_481: "f32[720, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_480, -1);  unsqueeze_480 = None
        sub_46: "f32[1, 720, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_46, unsqueeze_481);  convolution_46 = unsqueeze_481 = None
        add_117: "f32[720]" = torch.ops.aten.add.Tensor(arg265_1, 1e-05);  arg265_1 = None
        rsqrt_46: "f32[720]" = torch.ops.aten.rsqrt.default(add_117);  add_117 = None
        unsqueeze_482: "f32[720, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_46, -1);  rsqrt_46 = None
        unsqueeze_483: "f32[720, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_482, -1);  unsqueeze_482 = None
        mul_116: "f32[1, 720, 7, 7]" = torch.ops.aten.mul.Tensor(sub_46, unsqueeze_483);  sub_46 = unsqueeze_483 = None
        unsqueeze_484: "f32[720, 1]" = torch.ops.aten.unsqueeze.default(arg266_1, -1);  arg266_1 = None
        unsqueeze_485: "f32[720, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_484, -1);  unsqueeze_484 = None
        mul_117: "f32[1, 720, 7, 7]" = torch.ops.aten.mul.Tensor(mul_116, unsqueeze_485);  mul_116 = unsqueeze_485 = None
        unsqueeze_486: "f32[720, 1]" = torch.ops.aten.unsqueeze.default(arg267_1, -1);  arg267_1 = None
        unsqueeze_487: "f32[720, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_486, -1);  unsqueeze_486 = None
        add_118: "f32[1, 720, 7, 7]" = torch.ops.aten.add.Tensor(mul_117, unsqueeze_487);  mul_117 = unsqueeze_487 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        relu_39: "f32[1, 720, 7, 7]" = torch.ops.aten.relu.default(add_118);  add_118 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:335 in forward, code: x = self.conv_pwl(x)
        convolution_47: "f32[1, 240, 7, 7]" = torch.ops.aten.convolution.default(relu_39, arg268_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_39 = arg268_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_488: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg269_1, -1);  arg269_1 = None
        unsqueeze_489: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_488, -1);  unsqueeze_488 = None
        sub_47: "f32[1, 240, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_47, unsqueeze_489);  convolution_47 = unsqueeze_489 = None
        add_119: "f32[240]" = torch.ops.aten.add.Tensor(arg270_1, 1e-05);  arg270_1 = None
        rsqrt_47: "f32[240]" = torch.ops.aten.rsqrt.default(add_119);  add_119 = None
        unsqueeze_490: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_47, -1);  rsqrt_47 = None
        unsqueeze_491: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_490, -1);  unsqueeze_490 = None
        mul_118: "f32[1, 240, 7, 7]" = torch.ops.aten.mul.Tensor(sub_47, unsqueeze_491);  sub_47 = unsqueeze_491 = None
        unsqueeze_492: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg271_1, -1);  arg271_1 = None
        unsqueeze_493: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_492, -1);  unsqueeze_492 = None
        mul_119: "f32[1, 240, 7, 7]" = torch.ops.aten.mul.Tensor(mul_118, unsqueeze_493);  mul_118 = unsqueeze_493 = None
        unsqueeze_494: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg272_1, -1);  arg272_1 = None
        unsqueeze_495: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_494, -1);  unsqueeze_494 = None
        add_120: "f32[1, 240, 7, 7]" = torch.ops.aten.add.Tensor(mul_119, unsqueeze_495);  mul_119 = unsqueeze_495 = None

        # File: /workspace/work/survey/deps/timm/models/efficientnet.py:359 in forward_features, code: x = self.conv_head(x)
        convolution_48: "f32[1, 1280, 7, 7]" = torch.ops.aten.convolution.default(add_120, arg273_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_120 = arg273_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_496: "f32[1280, 1]" = torch.ops.aten.unsqueeze.default(arg274_1, -1);  arg274_1 = None
        unsqueeze_497: "f32[1280, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_496, -1);  unsqueeze_496 = None
        sub_48: "f32[1, 1280, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_48, unsqueeze_497);  convolution_48 = unsqueeze_497 = None
        add_121: "f32[1280]" = torch.ops.aten.add.Tensor(arg275_1, 1e-05);  arg275_1 = None
        rsqrt_48: "f32[1280]" = torch.ops.aten.rsqrt.default(add_121);  add_121 = None
        unsqueeze_498: "f32[1280, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_48, -1);  rsqrt_48 = None
        unsqueeze_499: "f32[1280, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_498, -1);  unsqueeze_498 = None
        mul_120: "f32[1, 1280, 7, 7]" = torch.ops.aten.mul.Tensor(sub_48, unsqueeze_499);  sub_48 = unsqueeze_499 = None
        unsqueeze_500: "f32[1280, 1]" = torch.ops.aten.unsqueeze.default(arg276_1, -1);  arg276_1 = None
        unsqueeze_501: "f32[1280, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_500, -1);  unsqueeze_500 = None
        mul_121: "f32[1, 1280, 7, 7]" = torch.ops.aten.mul.Tensor(mul_120, unsqueeze_501);  mul_120 = unsqueeze_501 = None
        unsqueeze_502: "f32[1280, 1]" = torch.ops.aten.unsqueeze.default(arg277_1, -1);  arg277_1 = None
        unsqueeze_503: "f32[1280, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_502, -1);  unsqueeze_502 = None
        add_122: "f32[1, 1280, 7, 7]" = torch.ops.aten.add.Tensor(mul_121, unsqueeze_503);  mul_121 = unsqueeze_503 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        relu_40: "f32[1, 1280, 7, 7]" = torch.ops.aten.relu.default(add_122);  add_122 = None

        # File: /workspace/work/survey/deps/timm/layers/adaptive_avgmax_pool.py:172 in forward, code: x = self.pool(x)
        mean_8: "f32[1, 1280, 1, 1]" = torch.ops.aten.mean.dim(relu_40, [-1, -2], True);  relu_40 = None

        # File: /workspace/work/survey/deps/timm/layers/adaptive_avgmax_pool.py:173 in forward, code: x = self.flatten(x)
        view_48: "f32[1, 1280]" = torch.ops.aten.reshape.default(mean_8, [1, 1280]);  mean_8 = None

        # File: /workspace/work/survey/deps/timm/models/efficientnet.py:376 in forward_head, code: return x if pre_logits else self.classifier(x)
        permute: "f32[1280, 1000]" = torch.ops.aten.permute.default(arg278_1, [1, 0]);  arg278_1 = None
        addmm: "f32[1, 1000]" = torch.ops.aten.addmm.default(arg279_1, view_48, permute);  arg279_1 = view_48 = permute = None
        return (addmm,)

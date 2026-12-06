class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[32, 3, 3, 3]", arg1_1: "f32[1, 3, 224, 224]", arg2_1: "f32[32]", arg3_1: "f32[32]", arg4_1: "f32[32]", arg5_1: "f32[32]", arg6_1: "f32[64, 32, 3, 3]", arg7_1: "f32[64]", arg8_1: "f32[64]", arg9_1: "f32[64]", arg10_1: "f32[64]", arg11_1: "f32[256, 64, 1, 1]", arg12_1: "f32[256]", arg13_1: "f32[256]", arg14_1: "f32[256]", arg15_1: "f32[256]", arg16_1: "f32[256, 1, 3, 3]", arg17_1: "f32[256]", arg18_1: "f32[256]", arg19_1: "f32[256]", arg20_1: "f32[256]", arg21_1: "f32[64, 256, 1, 1]", arg22_1: "f32[64]", arg23_1: "f32[64]", arg24_1: "f32[64]", arg25_1: "f32[64]", arg26_1: "f32[256, 64, 1, 1]", arg27_1: "f32[256]", arg28_1: "f32[256]", arg29_1: "f32[256]", arg30_1: "f32[256]", arg31_1: "f32[256, 1, 3, 3]", arg32_1: "f32[256]", arg33_1: "f32[256]", arg34_1: "f32[256]", arg35_1: "f32[256]", arg36_1: "f32[64, 256, 1, 1]", arg37_1: "f32[64]", arg38_1: "f32[64]", arg39_1: "f32[64]", arg40_1: "f32[64]", arg41_1: "f32[128, 64, 1, 1]", arg42_1: "f32[128]", arg43_1: "f32[128]", arg44_1: "f32[128]", arg45_1: "f32[128]", arg46_1: "f32[128, 1, 3, 3]", arg47_1: "f32[128]", arg48_1: "f32[128]", arg49_1: "f32[128]", arg50_1: "f32[128]", arg51_1: "f32[128, 128, 1, 1]", arg52_1: "f32[128]", arg53_1: "f32[128]", arg54_1: "f32[128]", arg55_1: "f32[128]", arg56_1: "f32[4, 49, 49]", arg57_1: "f32[128]", arg58_1: "f32[128]", arg59_1: "f32[384, 128]", arg60_1: "f32[384]", arg61_1: "f32[128, 128]", arg62_1: "f32[128]", arg63_1: "f32[128, 1, 3, 3]", arg64_1: "f32[128]", arg65_1: "f32[128]", arg66_1: "f32[128]", arg67_1: "f32[128]", arg68_1: "f32[128]", arg69_1: "f32[128]", arg70_1: "f32[512, 128]", arg71_1: "f32[512]", arg72_1: "f32[128, 512]", arg73_1: "f32[128]", arg74_1: "f32[4, 49, 49]", arg75_1: "f32[128]", arg76_1: "f32[128]", arg77_1: "f32[384, 128]", arg78_1: "f32[384]", arg79_1: "f32[128, 128]", arg80_1: "f32[128]", arg81_1: "f32[128, 1, 3, 3]", arg82_1: "f32[128]", arg83_1: "f32[128]", arg84_1: "f32[128]", arg85_1: "f32[128]", arg86_1: "f32[128]", arg87_1: "f32[128]", arg88_1: "f32[512, 128]", arg89_1: "f32[512]", arg90_1: "f32[128, 512]", arg91_1: "f32[128]", arg92_1: "f32[160, 128, 1, 1]", arg93_1: "f32[160]", arg94_1: "f32[160]", arg95_1: "f32[160]", arg96_1: "f32[160]", arg97_1: "f32[160, 1, 3, 3]", arg98_1: "f32[160]", arg99_1: "f32[160]", arg100_1: "f32[160]", arg101_1: "f32[160]", arg102_1: "f32[160, 160, 1, 1]", arg103_1: "f32[160]", arg104_1: "f32[160]", arg105_1: "f32[160]", arg106_1: "f32[160]", arg107_1: "f32[5, 196, 196]", arg108_1: "f32[160]", arg109_1: "f32[160]", arg110_1: "f32[480, 160]", arg111_1: "f32[480]", arg112_1: "f32[160, 160]", arg113_1: "f32[160]", arg114_1: "f32[160, 1, 3, 3]", arg115_1: "f32[160]", arg116_1: "f32[160]", arg117_1: "f32[160]", arg118_1: "f32[160]", arg119_1: "f32[160]", arg120_1: "f32[160]", arg121_1: "f32[640, 160]", arg122_1: "f32[640]", arg123_1: "f32[160, 640]", arg124_1: "f32[160]", arg125_1: "f32[5, 196, 196]", arg126_1: "f32[160]", arg127_1: "f32[160]", arg128_1: "f32[480, 160]", arg129_1: "f32[480]", arg130_1: "f32[160, 160]", arg131_1: "f32[160]", arg132_1: "f32[160, 1, 3, 3]", arg133_1: "f32[160]", arg134_1: "f32[160]", arg135_1: "f32[160]", arg136_1: "f32[160]", arg137_1: "f32[160]", arg138_1: "f32[160]", arg139_1: "f32[640, 160]", arg140_1: "f32[640]", arg141_1: "f32[160, 640]", arg142_1: "f32[160]", arg143_1: "f32[5, 196, 196]", arg144_1: "f32[160]", arg145_1: "f32[160]", arg146_1: "f32[480, 160]", arg147_1: "f32[480]", arg148_1: "f32[160, 160]", arg149_1: "f32[160]", arg150_1: "f32[160, 1, 3, 3]", arg151_1: "f32[160]", arg152_1: "f32[160]", arg153_1: "f32[160]", arg154_1: "f32[160]", arg155_1: "f32[160]", arg156_1: "f32[160]", arg157_1: "f32[640, 160]", arg158_1: "f32[640]", arg159_1: "f32[160, 640]", arg160_1: "f32[160]", arg161_1: "f32[5, 196, 196]", arg162_1: "f32[160]", arg163_1: "f32[160]", arg164_1: "f32[480, 160]", arg165_1: "f32[480]", arg166_1: "f32[160, 160]", arg167_1: "f32[160]", arg168_1: "f32[160, 1, 3, 3]", arg169_1: "f32[160]", arg170_1: "f32[160]", arg171_1: "f32[160]", arg172_1: "f32[160]", arg173_1: "f32[160]", arg174_1: "f32[160]", arg175_1: "f32[640, 160]", arg176_1: "f32[640]", arg177_1: "f32[160, 640]", arg178_1: "f32[160]", arg179_1: "f32[5, 196, 196]", arg180_1: "f32[160]", arg181_1: "f32[160]", arg182_1: "f32[480, 160]", arg183_1: "f32[480]", arg184_1: "f32[160, 160]", arg185_1: "f32[160]", arg186_1: "f32[160, 1, 3, 3]", arg187_1: "f32[160]", arg188_1: "f32[160]", arg189_1: "f32[160]", arg190_1: "f32[160]", arg191_1: "f32[160]", arg192_1: "f32[160]", arg193_1: "f32[640, 160]", arg194_1: "f32[640]", arg195_1: "f32[160, 640]", arg196_1: "f32[160]", arg197_1: "f32[5, 196, 196]", arg198_1: "f32[160]", arg199_1: "f32[160]", arg200_1: "f32[480, 160]", arg201_1: "f32[480]", arg202_1: "f32[160, 160]", arg203_1: "f32[160]", arg204_1: "f32[160, 1, 3, 3]", arg205_1: "f32[160]", arg206_1: "f32[160]", arg207_1: "f32[160]", arg208_1: "f32[160]", arg209_1: "f32[160]", arg210_1: "f32[160]", arg211_1: "f32[640, 160]", arg212_1: "f32[640]", arg213_1: "f32[160, 640]", arg214_1: "f32[160]", arg215_1: "f32[320, 160, 1, 1]", arg216_1: "f32[320]", arg217_1: "f32[320]", arg218_1: "f32[320]", arg219_1: "f32[320]", arg220_1: "f32[320, 1, 3, 3]", arg221_1: "f32[320]", arg222_1: "f32[320]", arg223_1: "f32[320]", arg224_1: "f32[320]", arg225_1: "f32[320, 320, 1, 1]", arg226_1: "f32[320]", arg227_1: "f32[320]", arg228_1: "f32[320]", arg229_1: "f32[320]", arg230_1: "f32[10, 49, 49]", arg231_1: "f32[320]", arg232_1: "f32[320]", arg233_1: "f32[960, 320]", arg234_1: "f32[960]", arg235_1: "f32[320, 320]", arg236_1: "f32[320]", arg237_1: "f32[320, 1, 3, 3]", arg238_1: "f32[320]", arg239_1: "f32[320]", arg240_1: "f32[320]", arg241_1: "f32[320]", arg242_1: "f32[320]", arg243_1: "f32[320]", arg244_1: "f32[1280, 320]", arg245_1: "f32[1280]", arg246_1: "f32[320, 1280]", arg247_1: "f32[320]", arg248_1: "f32[10, 49, 49]", arg249_1: "f32[320]", arg250_1: "f32[320]", arg251_1: "f32[960, 320]", arg252_1: "f32[960]", arg253_1: "f32[320, 320]", arg254_1: "f32[320]", arg255_1: "f32[320, 1, 3, 3]", arg256_1: "f32[320]", arg257_1: "f32[320]", arg258_1: "f32[320]", arg259_1: "f32[320]", arg260_1: "f32[320]", arg261_1: "f32[320]", arg262_1: "f32[1280, 320]", arg263_1: "f32[1280]", arg264_1: "f32[320, 1280]", arg265_1: "f32[320]", arg266_1: "f32[320]", arg267_1: "f32[320]", arg268_1: "f32[1000, 320]", arg269_1: "f32[1000]"):
        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:82 in forward, code: x = self.conv1(x)
        convolution: "f32[1, 32, 112, 112]" = torch.ops.aten.convolution.default(arg1_1, arg0_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 1);  arg1_1 = arg0_1 = None
        unsqueeze: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg2_1, -1);  arg2_1 = None
        unsqueeze_1: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze, -1);  unsqueeze = None
        sub: "f32[1, 32, 112, 112]" = torch.ops.aten.sub.Tensor(convolution, unsqueeze_1);  convolution = unsqueeze_1 = None
        add: "f32[32]" = torch.ops.aten.add.Tensor(arg3_1, 1e-05);  arg3_1 = None
        rsqrt: "f32[32]" = torch.ops.aten.rsqrt.default(add);  add = None
        unsqueeze_2: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(rsqrt, -1);  rsqrt = None
        unsqueeze_3: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_2, -1);  unsqueeze_2 = None
        mul: "f32[1, 32, 112, 112]" = torch.ops.aten.mul.Tensor(sub, unsqueeze_3);  sub = unsqueeze_3 = None
        unsqueeze_4: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg4_1, -1);  arg4_1 = None
        unsqueeze_5: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_4, -1);  unsqueeze_4 = None
        mul_1: "f32[1, 32, 112, 112]" = torch.ops.aten.mul.Tensor(mul, unsqueeze_5);  mul = unsqueeze_5 = None
        unsqueeze_6: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg5_1, -1);  arg5_1 = None
        unsqueeze_7: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_6, -1);  unsqueeze_6 = None
        add_1: "f32[1, 32, 112, 112]" = torch.ops.aten.add.Tensor(mul_1, unsqueeze_7);  mul_1 = unsqueeze_7 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:83 in forward, code: x = self.act(x)
        mul_2: "f32[1, 32, 112, 112]" = torch.ops.aten.mul.Tensor(add_1, 0.5)
        mul_3: "f32[1, 32, 112, 112]" = torch.ops.aten.mul.Tensor(add_1, 0.7071067811865476);  add_1 = None
        erf: "f32[1, 32, 112, 112]" = torch.ops.aten.erf.default(mul_3);  mul_3 = None
        add_2: "f32[1, 32, 112, 112]" = torch.ops.aten.add.Tensor(erf, 1);  erf = None
        mul_4: "f32[1, 32, 112, 112]" = torch.ops.aten.mul.Tensor(mul_2, add_2);  mul_2 = add_2 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:84 in forward, code: x = self.conv2(x)
        convolution_1: "f32[1, 64, 56, 56]" = torch.ops.aten.convolution.default(mul_4, arg6_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 1);  mul_4 = arg6_1 = None
        unsqueeze_8: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg7_1, -1);  arg7_1 = None
        unsqueeze_9: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_8, -1);  unsqueeze_8 = None
        sub_1: "f32[1, 64, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_1, unsqueeze_9);  convolution_1 = unsqueeze_9 = None
        add_3: "f32[64]" = torch.ops.aten.add.Tensor(arg8_1, 1e-05);  arg8_1 = None
        rsqrt_1: "f32[64]" = torch.ops.aten.rsqrt.default(add_3);  add_3 = None
        unsqueeze_10: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_1, -1);  rsqrt_1 = None
        unsqueeze_11: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_10, -1);  unsqueeze_10 = None
        mul_5: "f32[1, 64, 56, 56]" = torch.ops.aten.mul.Tensor(sub_1, unsqueeze_11);  sub_1 = unsqueeze_11 = None
        unsqueeze_12: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg9_1, -1);  arg9_1 = None
        unsqueeze_13: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_12, -1);  unsqueeze_12 = None
        mul_6: "f32[1, 64, 56, 56]" = torch.ops.aten.mul.Tensor(mul_5, unsqueeze_13);  mul_5 = unsqueeze_13 = None
        unsqueeze_14: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg10_1, -1);  arg10_1 = None
        unsqueeze_15: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_14, -1);  unsqueeze_14 = None
        add_4: "f32[1, 64, 56, 56]" = torch.ops.aten.add.Tensor(mul_6, unsqueeze_15);  mul_6 = unsqueeze_15 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:112 in forward, code: x = self.conv1(x)
        convolution_2: "f32[1, 256, 56, 56]" = torch.ops.aten.convolution.default(add_4, arg11_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg11_1 = None
        unsqueeze_16: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg12_1, -1);  arg12_1 = None
        unsqueeze_17: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_16, -1);  unsqueeze_16 = None
        sub_2: "f32[1, 256, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_2, unsqueeze_17);  convolution_2 = unsqueeze_17 = None
        add_5: "f32[256]" = torch.ops.aten.add.Tensor(arg13_1, 1e-05);  arg13_1 = None
        rsqrt_2: "f32[256]" = torch.ops.aten.rsqrt.default(add_5);  add_5 = None
        unsqueeze_18: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_2, -1);  rsqrt_2 = None
        unsqueeze_19: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_18, -1);  unsqueeze_18 = None
        mul_7: "f32[1, 256, 56, 56]" = torch.ops.aten.mul.Tensor(sub_2, unsqueeze_19);  sub_2 = unsqueeze_19 = None
        unsqueeze_20: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg14_1, -1);  arg14_1 = None
        unsqueeze_21: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_20, -1);  unsqueeze_20 = None
        mul_8: "f32[1, 256, 56, 56]" = torch.ops.aten.mul.Tensor(mul_7, unsqueeze_21);  mul_7 = unsqueeze_21 = None
        unsqueeze_22: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg15_1, -1);  arg15_1 = None
        unsqueeze_23: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_22, -1);  unsqueeze_22 = None
        add_6: "f32[1, 256, 56, 56]" = torch.ops.aten.add.Tensor(mul_8, unsqueeze_23);  mul_8 = unsqueeze_23 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:113 in forward, code: x = self.act1(x)
        mul_9: "f32[1, 256, 56, 56]" = torch.ops.aten.mul.Tensor(add_6, 0.5)
        mul_10: "f32[1, 256, 56, 56]" = torch.ops.aten.mul.Tensor(add_6, 0.7071067811865476);  add_6 = None
        erf_1: "f32[1, 256, 56, 56]" = torch.ops.aten.erf.default(mul_10);  mul_10 = None
        add_7: "f32[1, 256, 56, 56]" = torch.ops.aten.add.Tensor(erf_1, 1);  erf_1 = None
        mul_11: "f32[1, 256, 56, 56]" = torch.ops.aten.mul.Tensor(mul_9, add_7);  mul_9 = add_7 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:114 in forward, code: x = self.conv2(x)
        convolution_3: "f32[1, 256, 56, 56]" = torch.ops.aten.convolution.default(mul_11, arg16_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 256);  mul_11 = arg16_1 = None
        unsqueeze_24: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg17_1, -1);  arg17_1 = None
        unsqueeze_25: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_24, -1);  unsqueeze_24 = None
        sub_3: "f32[1, 256, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_3, unsqueeze_25);  convolution_3 = unsqueeze_25 = None
        add_8: "f32[256]" = torch.ops.aten.add.Tensor(arg18_1, 1e-05);  arg18_1 = None
        rsqrt_3: "f32[256]" = torch.ops.aten.rsqrt.default(add_8);  add_8 = None
        unsqueeze_26: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_3, -1);  rsqrt_3 = None
        unsqueeze_27: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_26, -1);  unsqueeze_26 = None
        mul_12: "f32[1, 256, 56, 56]" = torch.ops.aten.mul.Tensor(sub_3, unsqueeze_27);  sub_3 = unsqueeze_27 = None
        unsqueeze_28: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg19_1, -1);  arg19_1 = None
        unsqueeze_29: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_28, -1);  unsqueeze_28 = None
        mul_13: "f32[1, 256, 56, 56]" = torch.ops.aten.mul.Tensor(mul_12, unsqueeze_29);  mul_12 = unsqueeze_29 = None
        unsqueeze_30: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg20_1, -1);  arg20_1 = None
        unsqueeze_31: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_30, -1);  unsqueeze_30 = None
        add_9: "f32[1, 256, 56, 56]" = torch.ops.aten.add.Tensor(mul_13, unsqueeze_31);  mul_13 = unsqueeze_31 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:115 in forward, code: x = self.act2(x)
        mul_14: "f32[1, 256, 56, 56]" = torch.ops.aten.mul.Tensor(add_9, 0.5)
        mul_15: "f32[1, 256, 56, 56]" = torch.ops.aten.mul.Tensor(add_9, 0.7071067811865476);  add_9 = None
        erf_2: "f32[1, 256, 56, 56]" = torch.ops.aten.erf.default(mul_15);  mul_15 = None
        add_10: "f32[1, 256, 56, 56]" = torch.ops.aten.add.Tensor(erf_2, 1);  erf_2 = None
        mul_16: "f32[1, 256, 56, 56]" = torch.ops.aten.mul.Tensor(mul_14, add_10);  mul_14 = add_10 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:116 in forward, code: x = self.conv3(x)
        convolution_4: "f32[1, 64, 56, 56]" = torch.ops.aten.convolution.default(mul_16, arg21_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_16 = arg21_1 = None
        unsqueeze_32: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg22_1, -1);  arg22_1 = None
        unsqueeze_33: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_32, -1);  unsqueeze_32 = None
        sub_4: "f32[1, 64, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_4, unsqueeze_33);  convolution_4 = unsqueeze_33 = None
        add_11: "f32[64]" = torch.ops.aten.add.Tensor(arg23_1, 1e-05);  arg23_1 = None
        rsqrt_4: "f32[64]" = torch.ops.aten.rsqrt.default(add_11);  add_11 = None
        unsqueeze_34: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_4, -1);  rsqrt_4 = None
        unsqueeze_35: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_34, -1);  unsqueeze_34 = None
        mul_17: "f32[1, 64, 56, 56]" = torch.ops.aten.mul.Tensor(sub_4, unsqueeze_35);  sub_4 = unsqueeze_35 = None
        unsqueeze_36: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg24_1, -1);  arg24_1 = None
        unsqueeze_37: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_36, -1);  unsqueeze_36 = None
        mul_18: "f32[1, 64, 56, 56]" = torch.ops.aten.mul.Tensor(mul_17, unsqueeze_37);  mul_17 = unsqueeze_37 = None
        unsqueeze_38: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg25_1, -1);  arg25_1 = None
        unsqueeze_39: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_38, -1);  unsqueeze_38 = None
        add_12: "f32[1, 64, 56, 56]" = torch.ops.aten.add.Tensor(mul_18, unsqueeze_39);  mul_18 = unsqueeze_39 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:118 in forward, code: x += shortcut
        add_13: "f32[1, 64, 56, 56]" = torch.ops.aten.add.Tensor(add_12, add_4);  add_12 = add_4 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:119 in forward, code: x = self.act3(x)
        mul_19: "f32[1, 64, 56, 56]" = torch.ops.aten.mul.Tensor(add_13, 0.5)
        mul_20: "f32[1, 64, 56, 56]" = torch.ops.aten.mul.Tensor(add_13, 0.7071067811865476);  add_13 = None
        erf_3: "f32[1, 64, 56, 56]" = torch.ops.aten.erf.default(mul_20);  mul_20 = None
        add_14: "f32[1, 64, 56, 56]" = torch.ops.aten.add.Tensor(erf_3, 1);  erf_3 = None
        mul_21: "f32[1, 64, 56, 56]" = torch.ops.aten.mul.Tensor(mul_19, add_14);  mul_19 = add_14 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:112 in forward, code: x = self.conv1(x)
        convolution_5: "f32[1, 256, 56, 56]" = torch.ops.aten.convolution.default(mul_21, arg26_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg26_1 = None
        unsqueeze_40: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg27_1, -1);  arg27_1 = None
        unsqueeze_41: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_40, -1);  unsqueeze_40 = None
        sub_5: "f32[1, 256, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_5, unsqueeze_41);  convolution_5 = unsqueeze_41 = None
        add_15: "f32[256]" = torch.ops.aten.add.Tensor(arg28_1, 1e-05);  arg28_1 = None
        rsqrt_5: "f32[256]" = torch.ops.aten.rsqrt.default(add_15);  add_15 = None
        unsqueeze_42: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_5, -1);  rsqrt_5 = None
        unsqueeze_43: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_42, -1);  unsqueeze_42 = None
        mul_22: "f32[1, 256, 56, 56]" = torch.ops.aten.mul.Tensor(sub_5, unsqueeze_43);  sub_5 = unsqueeze_43 = None
        unsqueeze_44: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg29_1, -1);  arg29_1 = None
        unsqueeze_45: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_44, -1);  unsqueeze_44 = None
        mul_23: "f32[1, 256, 56, 56]" = torch.ops.aten.mul.Tensor(mul_22, unsqueeze_45);  mul_22 = unsqueeze_45 = None
        unsqueeze_46: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg30_1, -1);  arg30_1 = None
        unsqueeze_47: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_46, -1);  unsqueeze_46 = None
        add_16: "f32[1, 256, 56, 56]" = torch.ops.aten.add.Tensor(mul_23, unsqueeze_47);  mul_23 = unsqueeze_47 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:113 in forward, code: x = self.act1(x)
        mul_24: "f32[1, 256, 56, 56]" = torch.ops.aten.mul.Tensor(add_16, 0.5)
        mul_25: "f32[1, 256, 56, 56]" = torch.ops.aten.mul.Tensor(add_16, 0.7071067811865476);  add_16 = None
        erf_4: "f32[1, 256, 56, 56]" = torch.ops.aten.erf.default(mul_25);  mul_25 = None
        add_17: "f32[1, 256, 56, 56]" = torch.ops.aten.add.Tensor(erf_4, 1);  erf_4 = None
        mul_26: "f32[1, 256, 56, 56]" = torch.ops.aten.mul.Tensor(mul_24, add_17);  mul_24 = add_17 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:114 in forward, code: x = self.conv2(x)
        convolution_6: "f32[1, 256, 56, 56]" = torch.ops.aten.convolution.default(mul_26, arg31_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 256);  mul_26 = arg31_1 = None
        unsqueeze_48: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg32_1, -1);  arg32_1 = None
        unsqueeze_49: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_48, -1);  unsqueeze_48 = None
        sub_6: "f32[1, 256, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_6, unsqueeze_49);  convolution_6 = unsqueeze_49 = None
        add_18: "f32[256]" = torch.ops.aten.add.Tensor(arg33_1, 1e-05);  arg33_1 = None
        rsqrt_6: "f32[256]" = torch.ops.aten.rsqrt.default(add_18);  add_18 = None
        unsqueeze_50: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_6, -1);  rsqrt_6 = None
        unsqueeze_51: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_50, -1);  unsqueeze_50 = None
        mul_27: "f32[1, 256, 56, 56]" = torch.ops.aten.mul.Tensor(sub_6, unsqueeze_51);  sub_6 = unsqueeze_51 = None
        unsqueeze_52: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg34_1, -1);  arg34_1 = None
        unsqueeze_53: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_52, -1);  unsqueeze_52 = None
        mul_28: "f32[1, 256, 56, 56]" = torch.ops.aten.mul.Tensor(mul_27, unsqueeze_53);  mul_27 = unsqueeze_53 = None
        unsqueeze_54: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg35_1, -1);  arg35_1 = None
        unsqueeze_55: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_54, -1);  unsqueeze_54 = None
        add_19: "f32[1, 256, 56, 56]" = torch.ops.aten.add.Tensor(mul_28, unsqueeze_55);  mul_28 = unsqueeze_55 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:115 in forward, code: x = self.act2(x)
        mul_29: "f32[1, 256, 56, 56]" = torch.ops.aten.mul.Tensor(add_19, 0.5)
        mul_30: "f32[1, 256, 56, 56]" = torch.ops.aten.mul.Tensor(add_19, 0.7071067811865476);  add_19 = None
        erf_5: "f32[1, 256, 56, 56]" = torch.ops.aten.erf.default(mul_30);  mul_30 = None
        add_20: "f32[1, 256, 56, 56]" = torch.ops.aten.add.Tensor(erf_5, 1);  erf_5 = None
        mul_31: "f32[1, 256, 56, 56]" = torch.ops.aten.mul.Tensor(mul_29, add_20);  mul_29 = add_20 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:116 in forward, code: x = self.conv3(x)
        convolution_7: "f32[1, 64, 56, 56]" = torch.ops.aten.convolution.default(mul_31, arg36_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_31 = arg36_1 = None
        unsqueeze_56: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg37_1, -1);  arg37_1 = None
        unsqueeze_57: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_56, -1);  unsqueeze_56 = None
        sub_7: "f32[1, 64, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_7, unsqueeze_57);  convolution_7 = unsqueeze_57 = None
        add_21: "f32[64]" = torch.ops.aten.add.Tensor(arg38_1, 1e-05);  arg38_1 = None
        rsqrt_7: "f32[64]" = torch.ops.aten.rsqrt.default(add_21);  add_21 = None
        unsqueeze_58: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_7, -1);  rsqrt_7 = None
        unsqueeze_59: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_58, -1);  unsqueeze_58 = None
        mul_32: "f32[1, 64, 56, 56]" = torch.ops.aten.mul.Tensor(sub_7, unsqueeze_59);  sub_7 = unsqueeze_59 = None
        unsqueeze_60: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg39_1, -1);  arg39_1 = None
        unsqueeze_61: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_60, -1);  unsqueeze_60 = None
        mul_33: "f32[1, 64, 56, 56]" = torch.ops.aten.mul.Tensor(mul_32, unsqueeze_61);  mul_32 = unsqueeze_61 = None
        unsqueeze_62: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg40_1, -1);  arg40_1 = None
        unsqueeze_63: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_62, -1);  unsqueeze_62 = None
        add_22: "f32[1, 64, 56, 56]" = torch.ops.aten.add.Tensor(mul_33, unsqueeze_63);  mul_33 = unsqueeze_63 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:118 in forward, code: x += shortcut
        add_23: "f32[1, 64, 56, 56]" = torch.ops.aten.add.Tensor(add_22, mul_21);  add_22 = mul_21 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:119 in forward, code: x = self.act3(x)
        mul_34: "f32[1, 64, 56, 56]" = torch.ops.aten.mul.Tensor(add_23, 0.5)
        mul_35: "f32[1, 64, 56, 56]" = torch.ops.aten.mul.Tensor(add_23, 0.7071067811865476);  add_23 = None
        erf_6: "f32[1, 64, 56, 56]" = torch.ops.aten.erf.default(mul_35);  mul_35 = None
        add_24: "f32[1, 64, 56, 56]" = torch.ops.aten.add.Tensor(erf_6, 1);  erf_6 = None
        mul_36: "f32[1, 64, 56, 56]" = torch.ops.aten.mul.Tensor(mul_34, add_24);  mul_34 = add_24 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:141 in forward, code: x = self.conv1(x)
        convolution_8: "f32[1, 128, 56, 56]" = torch.ops.aten.convolution.default(mul_36, arg41_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_36 = arg41_1 = None
        unsqueeze_64: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg42_1, -1);  arg42_1 = None
        unsqueeze_65: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_64, -1);  unsqueeze_64 = None
        sub_8: "f32[1, 128, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_8, unsqueeze_65);  convolution_8 = unsqueeze_65 = None
        add_25: "f32[128]" = torch.ops.aten.add.Tensor(arg43_1, 1e-05);  arg43_1 = None
        rsqrt_8: "f32[128]" = torch.ops.aten.rsqrt.default(add_25);  add_25 = None
        unsqueeze_66: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_8, -1);  rsqrt_8 = None
        unsqueeze_67: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_66, -1);  unsqueeze_66 = None
        mul_37: "f32[1, 128, 56, 56]" = torch.ops.aten.mul.Tensor(sub_8, unsqueeze_67);  sub_8 = unsqueeze_67 = None
        unsqueeze_68: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg44_1, -1);  arg44_1 = None
        unsqueeze_69: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_68, -1);  unsqueeze_68 = None
        mul_38: "f32[1, 128, 56, 56]" = torch.ops.aten.mul.Tensor(mul_37, unsqueeze_69);  mul_37 = unsqueeze_69 = None
        unsqueeze_70: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg45_1, -1);  arg45_1 = None
        unsqueeze_71: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_70, -1);  unsqueeze_70 = None
        add_26: "f32[1, 128, 56, 56]" = torch.ops.aten.add.Tensor(mul_38, unsqueeze_71);  mul_38 = unsqueeze_71 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:142 in forward, code: x = self.act1(x)
        mul_39: "f32[1, 128, 56, 56]" = torch.ops.aten.mul.Tensor(add_26, 0.5)
        mul_40: "f32[1, 128, 56, 56]" = torch.ops.aten.mul.Tensor(add_26, 0.7071067811865476);  add_26 = None
        erf_7: "f32[1, 128, 56, 56]" = torch.ops.aten.erf.default(mul_40);  mul_40 = None
        add_27: "f32[1, 128, 56, 56]" = torch.ops.aten.add.Tensor(erf_7, 1);  erf_7 = None
        mul_41: "f32[1, 128, 56, 56]" = torch.ops.aten.mul.Tensor(mul_39, add_27);  mul_39 = add_27 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:143 in forward, code: x = self.conv2(x)
        convolution_9: "f32[1, 128, 28, 28]" = torch.ops.aten.convolution.default(mul_41, arg46_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 128);  mul_41 = arg46_1 = None
        unsqueeze_72: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg47_1, -1);  arg47_1 = None
        unsqueeze_73: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_72, -1);  unsqueeze_72 = None
        sub_9: "f32[1, 128, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_9, unsqueeze_73);  convolution_9 = unsqueeze_73 = None
        add_28: "f32[128]" = torch.ops.aten.add.Tensor(arg48_1, 1e-05);  arg48_1 = None
        rsqrt_9: "f32[128]" = torch.ops.aten.rsqrt.default(add_28);  add_28 = None
        unsqueeze_74: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_9, -1);  rsqrt_9 = None
        unsqueeze_75: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_74, -1);  unsqueeze_74 = None
        mul_42: "f32[1, 128, 28, 28]" = torch.ops.aten.mul.Tensor(sub_9, unsqueeze_75);  sub_9 = unsqueeze_75 = None
        unsqueeze_76: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg49_1, -1);  arg49_1 = None
        unsqueeze_77: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_76, -1);  unsqueeze_76 = None
        mul_43: "f32[1, 128, 28, 28]" = torch.ops.aten.mul.Tensor(mul_42, unsqueeze_77);  mul_42 = unsqueeze_77 = None
        unsqueeze_78: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg50_1, -1);  arg50_1 = None
        unsqueeze_79: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_78, -1);  unsqueeze_78 = None
        add_29: "f32[1, 128, 28, 28]" = torch.ops.aten.add.Tensor(mul_43, unsqueeze_79);  mul_43 = unsqueeze_79 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:144 in forward, code: x = self.act2(x)
        mul_44: "f32[1, 128, 28, 28]" = torch.ops.aten.mul.Tensor(add_29, 0.5)
        mul_45: "f32[1, 128, 28, 28]" = torch.ops.aten.mul.Tensor(add_29, 0.7071067811865476);  add_29 = None
        erf_8: "f32[1, 128, 28, 28]" = torch.ops.aten.erf.default(mul_45);  mul_45 = None
        add_30: "f32[1, 128, 28, 28]" = torch.ops.aten.add.Tensor(erf_8, 1);  erf_8 = None
        mul_46: "f32[1, 128, 28, 28]" = torch.ops.aten.mul.Tensor(mul_44, add_30);  mul_44 = add_30 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:145 in forward, code: x = self.conv3(x)
        convolution_10: "f32[1, 128, 28, 28]" = torch.ops.aten.convolution.default(mul_46, arg51_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_46 = arg51_1 = None
        unsqueeze_80: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg52_1, -1);  arg52_1 = None
        unsqueeze_81: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_80, -1);  unsqueeze_80 = None
        sub_10: "f32[1, 128, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_10, unsqueeze_81);  convolution_10 = unsqueeze_81 = None
        add_31: "f32[128]" = torch.ops.aten.add.Tensor(arg53_1, 1e-05);  arg53_1 = None
        rsqrt_10: "f32[128]" = torch.ops.aten.rsqrt.default(add_31);  add_31 = None
        unsqueeze_82: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_10, -1);  rsqrt_10 = None
        unsqueeze_83: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_82, -1);  unsqueeze_82 = None
        mul_47: "f32[1, 128, 28, 28]" = torch.ops.aten.mul.Tensor(sub_10, unsqueeze_83);  sub_10 = unsqueeze_83 = None
        unsqueeze_84: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg54_1, -1);  arg54_1 = None
        unsqueeze_85: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_84, -1);  unsqueeze_84 = None
        mul_48: "f32[1, 128, 28, 28]" = torch.ops.aten.mul.Tensor(mul_47, unsqueeze_85);  mul_47 = unsqueeze_85 = None
        unsqueeze_86: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg55_1, -1);  arg55_1 = None
        unsqueeze_87: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_86, -1);  unsqueeze_86 = None
        add_32: "f32[1, 128, 28, 28]" = torch.ops.aten.add.Tensor(mul_48, unsqueeze_87);  mul_48 = unsqueeze_87 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:504 in forward, code: x = x.permute(0, 2, 3, 1)  # BCHW -> BHWC
        permute: "f32[1, 28, 28, 128]" = torch.ops.aten.permute.default(add_32, [0, 2, 3, 1]);  add_32 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:409 in forward, code: x = x.view(B, nH, self.window_size, nW, self.window_size, C).transpose(2, 3).reshape(
        view: "f32[1, 4, 7, 4, 7, 128]" = torch.ops.aten.reshape.default(permute, [1, 4, 7, 4, 7, 128])
        permute_1: "f32[1, 4, 4, 7, 7, 128]" = torch.ops.aten.permute.default(view, [0, 1, 3, 2, 4, 5]);  view = None
        clone: "f32[1, 4, 4, 7, 7, 128]" = torch.ops.aten.clone.default(permute_1, memory_format = torch.contiguous_format);  permute_1 = None
        view_1: "f32[16, 49, 128]" = torch.ops.aten.reshape.default(clone, [16, 49, 128]);  clone = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:280 in forward, code: x = self.norm(x)
        var_mean = torch.ops.aten.var_mean.correction(view_1, [2], correction = 0, keepdim = True)
        getitem: "f32[16, 49, 1]" = var_mean[0]
        getitem_1: "f32[16, 49, 1]" = var_mean[1];  var_mean = None
        sub_11: "f32[16, 49, 128]" = torch.ops.aten.sub.Tensor(view_1, getitem_1);  view_1 = getitem_1 = None
        add_33: "f32[16, 49, 1]" = torch.ops.aten.add.Tensor(getitem, 1e-05);  getitem = None
        rsqrt_11: "f32[16, 49, 1]" = torch.ops.aten.rsqrt.default(add_33);  add_33 = None
        mul_49: "f32[16, 49, 128]" = torch.ops.aten.mul.Tensor(sub_11, rsqrt_11);  sub_11 = rsqrt_11 = None
        mul_50: "f32[16, 49, 128]" = torch.ops.aten.mul.Tensor(mul_49, arg57_1);  mul_49 = arg57_1 = None
        add_34: "f32[16, 49, 128]" = torch.ops.aten.add.Tensor(mul_50, arg58_1);  mul_50 = arg58_1 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:281 in forward, code: qkv = self.qkv(x)
        view_2: "f32[784, 128]" = torch.ops.aten.reshape.default(add_34, [784, 128]);  add_34 = None
        permute_2: "f32[128, 384]" = torch.ops.aten.permute.default(arg59_1, [1, 0]);  arg59_1 = None
        addmm: "f32[784, 384]" = torch.ops.aten.addmm.default(arg60_1, view_2, permute_2);  arg60_1 = view_2 = permute_2 = None
        view_3: "f32[16, 49, 384]" = torch.ops.aten.reshape.default(addmm, [16, 49, 384]);  addmm = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:283 in forward, code: q, k, v = qkv.view(B, N, self.num_heads, -1).split([self.key_dim, self.key_dim, self.val_dim], dim=3)
        view_4: "f32[16, 49, 4, 96]" = torch.ops.aten.reshape.default(view_3, [16, 49, 4, -1]);  view_3 = None
        split_with_sizes = torch.ops.aten.split_with_sizes.default(view_4, [32, 32, 32], 3);  view_4 = None
        getitem_2: "f32[16, 49, 4, 32]" = split_with_sizes[0]
        getitem_3: "f32[16, 49, 4, 32]" = split_with_sizes[1]
        getitem_4: "f32[16, 49, 4, 32]" = split_with_sizes[2];  split_with_sizes = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:285 in forward, code: q = q.permute(0, 2, 1, 3)
        permute_3: "f32[16, 4, 49, 32]" = torch.ops.aten.permute.default(getitem_2, [0, 2, 1, 3]);  getitem_2 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:286 in forward, code: k = k.permute(0, 2, 1, 3)
        permute_4: "f32[16, 4, 49, 32]" = torch.ops.aten.permute.default(getitem_3, [0, 2, 1, 3]);  getitem_3 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:287 in forward, code: v = v.permute(0, 2, 1, 3)
        permute_5: "f32[16, 4, 49, 32]" = torch.ops.aten.permute.default(getitem_4, [0, 2, 1, 3]);  getitem_4 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:290 in forward, code: x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        constant_pad_nd: "f32[4, 49, 56]" = torch.ops.aten.constant_pad_nd.default(arg56_1, [0, 7], 0.0);  arg56_1 = None
        slice_1: "f32[4, 49, 49]" = torch.ops.aten.slice.Tensor(constant_pad_nd, -1, 0, 49);  constant_pad_nd = None
        expand: "f32[16, 4, 49, 49]" = torch.ops.aten.expand.default(slice_1, [16, 4, 49, 49]);  slice_1 = None
        _scaled_dot_product_efficient_attention = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_3, permute_4, permute_5, expand, False);  permute_3 = permute_4 = permute_5 = expand = None
        getitem_5: "f32[16, 4, 49, 32]" = _scaled_dot_product_efficient_attention[0];  _scaled_dot_product_efficient_attention = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:297 in forward, code: x = x.transpose(1, 2).reshape(B, N, self.out_dim)
        permute_6: "f32[16, 49, 4, 32]" = torch.ops.aten.permute.default(getitem_5, [0, 2, 1, 3]);  getitem_5 = None
        view_5: "f32[16, 49, 128]" = torch.ops.aten.reshape.default(permute_6, [16, 49, 128]);  permute_6 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:298 in forward, code: x = self.proj(x)
        view_6: "f32[784, 128]" = torch.ops.aten.reshape.default(view_5, [784, 128]);  view_5 = None
        permute_7: "f32[128, 128]" = torch.ops.aten.permute.default(arg61_1, [1, 0]);  arg61_1 = None
        mm_default_29: "f32[784, 128]" = torch.ops.aten.mm.default(view_6, permute_7);  view_6 = permute_7 = None
        add_tensor_29: "f32[784, 128]" = torch.ops.aten.add.Tensor(arg62_1, mm_default_29);  arg62_1 = mm_default_29 = None
        view_7: "f32[16, 49, 128]" = torch.ops.aten.reshape.default(add_tensor_29, [16, 49, 128]);  add_tensor_29 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:416 in forward, code: x = x.view(B, nH, nW, self.window_size, self.window_size, C).transpose(2, 3).reshape(B, pH, pW, C)
        view_8: "f32[1, 4, 4, 7, 7, 128]" = torch.ops.aten.reshape.default(view_7, [1, 4, 4, 7, 7, 128]);  view_7 = None
        permute_8: "f32[1, 4, 7, 4, 7, 128]" = torch.ops.aten.permute.default(view_8, [0, 1, 3, 2, 4, 5]);  view_8 = None
        clone_1: "f32[1, 4, 7, 4, 7, 128]" = torch.ops.aten.clone.default(permute_8, memory_format = torch.contiguous_format);  permute_8 = None
        view_9: "f32[1, 28, 28, 128]" = torch.ops.aten.reshape.default(clone_1, [1, 28, 28, 128]);  clone_1 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:420 in forward, code: x = shortcut + self.drop_path1(x)
        add_35: "f32[1, 28, 28, 128]" = torch.ops.aten.add.Tensor(permute, view_9);  permute = view_9 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:422 in forward, code: x = x.permute(0, 3, 1, 2)
        permute_9: "f32[1, 128, 28, 28]" = torch.ops.aten.permute.default(add_35, [0, 3, 1, 2]);  add_35 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:423 in forward, code: x = self.local_conv(x)
        convolution_11: "f32[1, 128, 28, 28]" = torch.ops.aten.convolution.default(permute_9, arg63_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 128);  permute_9 = arg63_1 = None
        unsqueeze_88: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg64_1, -1);  arg64_1 = None
        unsqueeze_89: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_88, -1);  unsqueeze_88 = None
        sub_12: "f32[1, 128, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_11, unsqueeze_89);  convolution_11 = unsqueeze_89 = None
        add_36: "f32[128]" = torch.ops.aten.add.Tensor(arg65_1, 1e-05);  arg65_1 = None
        rsqrt_12: "f32[128]" = torch.ops.aten.rsqrt.default(add_36);  add_36 = None
        unsqueeze_90: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_12, -1);  rsqrt_12 = None
        unsqueeze_91: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_90, -1);  unsqueeze_90 = None
        mul_51: "f32[1, 128, 28, 28]" = torch.ops.aten.mul.Tensor(sub_12, unsqueeze_91);  sub_12 = unsqueeze_91 = None
        unsqueeze_92: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg66_1, -1);  arg66_1 = None
        unsqueeze_93: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_92, -1);  unsqueeze_92 = None
        mul_52: "f32[1, 128, 28, 28]" = torch.ops.aten.mul.Tensor(mul_51, unsqueeze_93);  mul_51 = unsqueeze_93 = None
        unsqueeze_94: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg67_1, -1);  arg67_1 = None
        unsqueeze_95: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_94, -1);  unsqueeze_94 = None
        add_37: "f32[1, 128, 28, 28]" = torch.ops.aten.add.Tensor(mul_52, unsqueeze_95);  mul_52 = unsqueeze_95 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:424 in forward, code: x = x.reshape(B, C, L).transpose(1, 2)
        view_10: "f32[1, 128, 784]" = torch.ops.aten.reshape.default(add_37, [1, 128, 784]);  add_37 = None
        permute_10: "f32[1, 784, 128]" = torch.ops.aten.permute.default(view_10, [0, 2, 1]);  view_10 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:205 in forward, code: x = self.norm(x)
        clone_2: "f32[1, 784, 128]" = torch.ops.aten.clone.default(permute_10, memory_format = torch.contiguous_format)
        var_mean_1 = torch.ops.aten.var_mean.correction(clone_2, [2], correction = 0, keepdim = True)
        getitem_9: "f32[1, 784, 1]" = var_mean_1[0]
        getitem_10: "f32[1, 784, 1]" = var_mean_1[1];  var_mean_1 = None
        sub_13: "f32[1, 784, 128]" = torch.ops.aten.sub.Tensor(clone_2, getitem_10);  clone_2 = getitem_10 = None
        add_38: "f32[1, 784, 1]" = torch.ops.aten.add.Tensor(getitem_9, 1e-05);  getitem_9 = None
        rsqrt_13: "f32[1, 784, 1]" = torch.ops.aten.rsqrt.default(add_38);  add_38 = None
        mul_53: "f32[1, 784, 128]" = torch.ops.aten.mul.Tensor(sub_13, rsqrt_13);  sub_13 = rsqrt_13 = None
        mul_54: "f32[1, 784, 128]" = torch.ops.aten.mul.Tensor(mul_53, arg68_1);  mul_53 = arg68_1 = None
        add_39: "f32[1, 784, 128]" = torch.ops.aten.add.Tensor(mul_54, arg69_1);  mul_54 = arg69_1 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:206 in forward, code: x = self.fc1(x)
        view_11: "f32[784, 128]" = torch.ops.aten.reshape.default(add_39, [784, 128]);  add_39 = None
        permute_11: "f32[128, 512]" = torch.ops.aten.permute.default(arg70_1, [1, 0]);  arg70_1 = None
        mm_default_28: "f32[784, 512]" = torch.ops.aten.mm.default(view_11, permute_11);  view_11 = permute_11 = None
        add_tensor_28: "f32[784, 512]" = torch.ops.aten.add.Tensor(arg71_1, mm_default_28);  arg71_1 = mm_default_28 = None
        view_12: "f32[1, 784, 512]" = torch.ops.aten.reshape.default(add_tensor_28, [1, 784, 512]);  add_tensor_28 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:207 in forward, code: x = self.act(x)
        mul_55: "f32[1, 784, 512]" = torch.ops.aten.mul.Tensor(view_12, 0.5)
        mul_56: "f32[1, 784, 512]" = torch.ops.aten.mul.Tensor(view_12, 0.7071067811865476);  view_12 = None
        erf_9: "f32[1, 784, 512]" = torch.ops.aten.erf.default(mul_56);  mul_56 = None
        add_40: "f32[1, 784, 512]" = torch.ops.aten.add.Tensor(erf_9, 1);  erf_9 = None
        mul_57: "f32[1, 784, 512]" = torch.ops.aten.mul.Tensor(mul_55, add_40);  mul_55 = add_40 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:209 in forward, code: x = self.fc2(x)
        view_13: "f32[784, 512]" = torch.ops.aten.reshape.default(mul_57, [784, 512]);  mul_57 = None
        permute_12: "f32[512, 128]" = torch.ops.aten.permute.default(arg72_1, [1, 0]);  arg72_1 = None
        mm_default_27: "f32[784, 128]" = torch.ops.aten.mm.default(view_13, permute_12);  view_13 = permute_12 = None
        add_tensor_27: "f32[784, 128]" = torch.ops.aten.add.Tensor(arg73_1, mm_default_27);  arg73_1 = mm_default_27 = None
        view_14: "f32[1, 784, 128]" = torch.ops.aten.reshape.default(add_tensor_27, [1, 784, 128]);  add_tensor_27 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:426 in forward, code: x = x + self.drop_path2(self.mlp(x))
        add_41: "f32[1, 784, 128]" = torch.ops.aten.add.Tensor(permute_10, view_14);  permute_10 = view_14 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:427 in forward, code: return x.view(B, H, W, C)
        view_15: "f32[1, 28, 28, 128]" = torch.ops.aten.reshape.default(add_41, [1, 28, 28, 128]);  add_41 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:409 in forward, code: x = x.view(B, nH, self.window_size, nW, self.window_size, C).transpose(2, 3).reshape(
        view_16: "f32[1, 4, 7, 4, 7, 128]" = torch.ops.aten.reshape.default(view_15, [1, 4, 7, 4, 7, 128])
        permute_13: "f32[1, 4, 4, 7, 7, 128]" = torch.ops.aten.permute.default(view_16, [0, 1, 3, 2, 4, 5]);  view_16 = None
        clone_3: "f32[1, 4, 4, 7, 7, 128]" = torch.ops.aten.clone.default(permute_13, memory_format = torch.contiguous_format);  permute_13 = None
        view_17: "f32[16, 49, 128]" = torch.ops.aten.reshape.default(clone_3, [16, 49, 128]);  clone_3 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:280 in forward, code: x = self.norm(x)
        var_mean_2 = torch.ops.aten.var_mean.correction(view_17, [2], correction = 0, keepdim = True)
        getitem_11: "f32[16, 49, 1]" = var_mean_2[0]
        getitem_12: "f32[16, 49, 1]" = var_mean_2[1];  var_mean_2 = None
        sub_14: "f32[16, 49, 128]" = torch.ops.aten.sub.Tensor(view_17, getitem_12);  view_17 = getitem_12 = None
        add_42: "f32[16, 49, 1]" = torch.ops.aten.add.Tensor(getitem_11, 1e-05);  getitem_11 = None
        rsqrt_14: "f32[16, 49, 1]" = torch.ops.aten.rsqrt.default(add_42);  add_42 = None
        mul_58: "f32[16, 49, 128]" = torch.ops.aten.mul.Tensor(sub_14, rsqrt_14);  sub_14 = rsqrt_14 = None
        mul_59: "f32[16, 49, 128]" = torch.ops.aten.mul.Tensor(mul_58, arg75_1);  mul_58 = arg75_1 = None
        add_43: "f32[16, 49, 128]" = torch.ops.aten.add.Tensor(mul_59, arg76_1);  mul_59 = arg76_1 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:281 in forward, code: qkv = self.qkv(x)
        view_18: "f32[784, 128]" = torch.ops.aten.reshape.default(add_43, [784, 128]);  add_43 = None
        permute_14: "f32[128, 384]" = torch.ops.aten.permute.default(arg77_1, [1, 0]);  arg77_1 = None
        addmm_4: "f32[784, 384]" = torch.ops.aten.addmm.default(arg78_1, view_18, permute_14);  arg78_1 = view_18 = permute_14 = None
        view_19: "f32[16, 49, 384]" = torch.ops.aten.reshape.default(addmm_4, [16, 49, 384]);  addmm_4 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:283 in forward, code: q, k, v = qkv.view(B, N, self.num_heads, -1).split([self.key_dim, self.key_dim, self.val_dim], dim=3)
        view_20: "f32[16, 49, 4, 96]" = torch.ops.aten.reshape.default(view_19, [16, 49, 4, -1]);  view_19 = None
        split_with_sizes_1 = torch.ops.aten.split_with_sizes.default(view_20, [32, 32, 32], 3);  view_20 = None
        getitem_13: "f32[16, 49, 4, 32]" = split_with_sizes_1[0]
        getitem_14: "f32[16, 49, 4, 32]" = split_with_sizes_1[1]
        getitem_15: "f32[16, 49, 4, 32]" = split_with_sizes_1[2];  split_with_sizes_1 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:285 in forward, code: q = q.permute(0, 2, 1, 3)
        permute_15: "f32[16, 4, 49, 32]" = torch.ops.aten.permute.default(getitem_13, [0, 2, 1, 3]);  getitem_13 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:286 in forward, code: k = k.permute(0, 2, 1, 3)
        permute_16: "f32[16, 4, 49, 32]" = torch.ops.aten.permute.default(getitem_14, [0, 2, 1, 3]);  getitem_14 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:287 in forward, code: v = v.permute(0, 2, 1, 3)
        permute_17: "f32[16, 4, 49, 32]" = torch.ops.aten.permute.default(getitem_15, [0, 2, 1, 3]);  getitem_15 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:290 in forward, code: x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        constant_pad_nd_1: "f32[4, 49, 56]" = torch.ops.aten.constant_pad_nd.default(arg74_1, [0, 7], 0.0);  arg74_1 = None
        slice_2: "f32[4, 49, 49]" = torch.ops.aten.slice.Tensor(constant_pad_nd_1, -1, 0, 49);  constant_pad_nd_1 = None
        expand_1: "f32[16, 4, 49, 49]" = torch.ops.aten.expand.default(slice_2, [16, 4, 49, 49]);  slice_2 = None
        _scaled_dot_product_efficient_attention_1 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_15, permute_16, permute_17, expand_1, False);  permute_15 = permute_16 = permute_17 = expand_1 = None
        getitem_16: "f32[16, 4, 49, 32]" = _scaled_dot_product_efficient_attention_1[0];  _scaled_dot_product_efficient_attention_1 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:297 in forward, code: x = x.transpose(1, 2).reshape(B, N, self.out_dim)
        permute_18: "f32[16, 49, 4, 32]" = torch.ops.aten.permute.default(getitem_16, [0, 2, 1, 3]);  getitem_16 = None
        view_21: "f32[16, 49, 128]" = torch.ops.aten.reshape.default(permute_18, [16, 49, 128]);  permute_18 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:298 in forward, code: x = self.proj(x)
        view_22: "f32[784, 128]" = torch.ops.aten.reshape.default(view_21, [784, 128]);  view_21 = None
        permute_19: "f32[128, 128]" = torch.ops.aten.permute.default(arg79_1, [1, 0]);  arg79_1 = None
        mm_default_26: "f32[784, 128]" = torch.ops.aten.mm.default(view_22, permute_19);  view_22 = permute_19 = None
        add_tensor_26: "f32[784, 128]" = torch.ops.aten.add.Tensor(arg80_1, mm_default_26);  arg80_1 = mm_default_26 = None
        view_23: "f32[16, 49, 128]" = torch.ops.aten.reshape.default(add_tensor_26, [16, 49, 128]);  add_tensor_26 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:416 in forward, code: x = x.view(B, nH, nW, self.window_size, self.window_size, C).transpose(2, 3).reshape(B, pH, pW, C)
        view_24: "f32[1, 4, 4, 7, 7, 128]" = torch.ops.aten.reshape.default(view_23, [1, 4, 4, 7, 7, 128]);  view_23 = None
        permute_20: "f32[1, 4, 7, 4, 7, 128]" = torch.ops.aten.permute.default(view_24, [0, 1, 3, 2, 4, 5]);  view_24 = None
        clone_4: "f32[1, 4, 7, 4, 7, 128]" = torch.ops.aten.clone.default(permute_20, memory_format = torch.contiguous_format);  permute_20 = None
        view_25: "f32[1, 28, 28, 128]" = torch.ops.aten.reshape.default(clone_4, [1, 28, 28, 128]);  clone_4 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:420 in forward, code: x = shortcut + self.drop_path1(x)
        add_44: "f32[1, 28, 28, 128]" = torch.ops.aten.add.Tensor(view_15, view_25);  view_15 = view_25 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:422 in forward, code: x = x.permute(0, 3, 1, 2)
        permute_21: "f32[1, 128, 28, 28]" = torch.ops.aten.permute.default(add_44, [0, 3, 1, 2]);  add_44 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:423 in forward, code: x = self.local_conv(x)
        convolution_12: "f32[1, 128, 28, 28]" = torch.ops.aten.convolution.default(permute_21, arg81_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 128);  permute_21 = arg81_1 = None
        unsqueeze_96: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg82_1, -1);  arg82_1 = None
        unsqueeze_97: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_96, -1);  unsqueeze_96 = None
        sub_15: "f32[1, 128, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_12, unsqueeze_97);  convolution_12 = unsqueeze_97 = None
        add_45: "f32[128]" = torch.ops.aten.add.Tensor(arg83_1, 1e-05);  arg83_1 = None
        rsqrt_15: "f32[128]" = torch.ops.aten.rsqrt.default(add_45);  add_45 = None
        unsqueeze_98: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_15, -1);  rsqrt_15 = None
        unsqueeze_99: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_98, -1);  unsqueeze_98 = None
        mul_60: "f32[1, 128, 28, 28]" = torch.ops.aten.mul.Tensor(sub_15, unsqueeze_99);  sub_15 = unsqueeze_99 = None
        unsqueeze_100: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg84_1, -1);  arg84_1 = None
        unsqueeze_101: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_100, -1);  unsqueeze_100 = None
        mul_61: "f32[1, 128, 28, 28]" = torch.ops.aten.mul.Tensor(mul_60, unsqueeze_101);  mul_60 = unsqueeze_101 = None
        unsqueeze_102: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg85_1, -1);  arg85_1 = None
        unsqueeze_103: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_102, -1);  unsqueeze_102 = None
        add_46: "f32[1, 128, 28, 28]" = torch.ops.aten.add.Tensor(mul_61, unsqueeze_103);  mul_61 = unsqueeze_103 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:424 in forward, code: x = x.reshape(B, C, L).transpose(1, 2)
        view_26: "f32[1, 128, 784]" = torch.ops.aten.reshape.default(add_46, [1, 128, 784]);  add_46 = None
        permute_22: "f32[1, 784, 128]" = torch.ops.aten.permute.default(view_26, [0, 2, 1]);  view_26 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:205 in forward, code: x = self.norm(x)
        clone_5: "f32[1, 784, 128]" = torch.ops.aten.clone.default(permute_22, memory_format = torch.contiguous_format)
        var_mean_3 = torch.ops.aten.var_mean.correction(clone_5, [2], correction = 0, keepdim = True)
        getitem_20: "f32[1, 784, 1]" = var_mean_3[0]
        getitem_21: "f32[1, 784, 1]" = var_mean_3[1];  var_mean_3 = None
        sub_16: "f32[1, 784, 128]" = torch.ops.aten.sub.Tensor(clone_5, getitem_21);  clone_5 = getitem_21 = None
        add_47: "f32[1, 784, 1]" = torch.ops.aten.add.Tensor(getitem_20, 1e-05);  getitem_20 = None
        rsqrt_16: "f32[1, 784, 1]" = torch.ops.aten.rsqrt.default(add_47);  add_47 = None
        mul_62: "f32[1, 784, 128]" = torch.ops.aten.mul.Tensor(sub_16, rsqrt_16);  sub_16 = rsqrt_16 = None
        mul_63: "f32[1, 784, 128]" = torch.ops.aten.mul.Tensor(mul_62, arg86_1);  mul_62 = arg86_1 = None
        add_48: "f32[1, 784, 128]" = torch.ops.aten.add.Tensor(mul_63, arg87_1);  mul_63 = arg87_1 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:206 in forward, code: x = self.fc1(x)
        view_27: "f32[784, 128]" = torch.ops.aten.reshape.default(add_48, [784, 128]);  add_48 = None
        permute_23: "f32[128, 512]" = torch.ops.aten.permute.default(arg88_1, [1, 0]);  arg88_1 = None
        mm_default_25: "f32[784, 512]" = torch.ops.aten.mm.default(view_27, permute_23);  view_27 = permute_23 = None
        add_tensor_25: "f32[784, 512]" = torch.ops.aten.add.Tensor(arg89_1, mm_default_25);  arg89_1 = mm_default_25 = None
        view_28: "f32[1, 784, 512]" = torch.ops.aten.reshape.default(add_tensor_25, [1, 784, 512]);  add_tensor_25 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:207 in forward, code: x = self.act(x)
        mul_64: "f32[1, 784, 512]" = torch.ops.aten.mul.Tensor(view_28, 0.5)
        mul_65: "f32[1, 784, 512]" = torch.ops.aten.mul.Tensor(view_28, 0.7071067811865476);  view_28 = None
        erf_10: "f32[1, 784, 512]" = torch.ops.aten.erf.default(mul_65);  mul_65 = None
        add_49: "f32[1, 784, 512]" = torch.ops.aten.add.Tensor(erf_10, 1);  erf_10 = None
        mul_66: "f32[1, 784, 512]" = torch.ops.aten.mul.Tensor(mul_64, add_49);  mul_64 = add_49 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:209 in forward, code: x = self.fc2(x)
        view_29: "f32[784, 512]" = torch.ops.aten.reshape.default(mul_66, [784, 512]);  mul_66 = None
        permute_24: "f32[512, 128]" = torch.ops.aten.permute.default(arg90_1, [1, 0]);  arg90_1 = None
        mm_default_24: "f32[784, 128]" = torch.ops.aten.mm.default(view_29, permute_24);  view_29 = permute_24 = None
        add_tensor_24: "f32[784, 128]" = torch.ops.aten.add.Tensor(arg91_1, mm_default_24);  arg91_1 = mm_default_24 = None
        view_30: "f32[1, 784, 128]" = torch.ops.aten.reshape.default(add_tensor_24, [1, 784, 128]);  add_tensor_24 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:426 in forward, code: x = x + self.drop_path2(self.mlp(x))
        add_50: "f32[1, 784, 128]" = torch.ops.aten.add.Tensor(permute_22, view_30);  permute_22 = view_30 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:427 in forward, code: return x.view(B, H, W, C)
        view_31: "f32[1, 28, 28, 128]" = torch.ops.aten.reshape.default(add_50, [1, 28, 28, 128]);  add_50 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:506 in forward, code: x = x.permute(0, 3, 1, 2)  # BHWC -> BCHW
        permute_25: "f32[1, 128, 28, 28]" = torch.ops.aten.permute.default(view_31, [0, 3, 1, 2]);  view_31 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:141 in forward, code: x = self.conv1(x)
        convolution_13: "f32[1, 160, 28, 28]" = torch.ops.aten.convolution.default(permute_25, arg92_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  permute_25 = arg92_1 = None
        unsqueeze_104: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg93_1, -1);  arg93_1 = None
        unsqueeze_105: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_104, -1);  unsqueeze_104 = None
        sub_17: "f32[1, 160, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_13, unsqueeze_105);  convolution_13 = unsqueeze_105 = None
        add_51: "f32[160]" = torch.ops.aten.add.Tensor(arg94_1, 1e-05);  arg94_1 = None
        rsqrt_17: "f32[160]" = torch.ops.aten.rsqrt.default(add_51);  add_51 = None
        unsqueeze_106: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_17, -1);  rsqrt_17 = None
        unsqueeze_107: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_106, -1);  unsqueeze_106 = None
        mul_67: "f32[1, 160, 28, 28]" = torch.ops.aten.mul.Tensor(sub_17, unsqueeze_107);  sub_17 = unsqueeze_107 = None
        unsqueeze_108: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg95_1, -1);  arg95_1 = None
        unsqueeze_109: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_108, -1);  unsqueeze_108 = None
        mul_68: "f32[1, 160, 28, 28]" = torch.ops.aten.mul.Tensor(mul_67, unsqueeze_109);  mul_67 = unsqueeze_109 = None
        unsqueeze_110: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg96_1, -1);  arg96_1 = None
        unsqueeze_111: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_110, -1);  unsqueeze_110 = None
        add_52: "f32[1, 160, 28, 28]" = torch.ops.aten.add.Tensor(mul_68, unsqueeze_111);  mul_68 = unsqueeze_111 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:142 in forward, code: x = self.act1(x)
        mul_69: "f32[1, 160, 28, 28]" = torch.ops.aten.mul.Tensor(add_52, 0.5)
        mul_70: "f32[1, 160, 28, 28]" = torch.ops.aten.mul.Tensor(add_52, 0.7071067811865476);  add_52 = None
        erf_11: "f32[1, 160, 28, 28]" = torch.ops.aten.erf.default(mul_70);  mul_70 = None
        add_53: "f32[1, 160, 28, 28]" = torch.ops.aten.add.Tensor(erf_11, 1);  erf_11 = None
        mul_71: "f32[1, 160, 28, 28]" = torch.ops.aten.mul.Tensor(mul_69, add_53);  mul_69 = add_53 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:143 in forward, code: x = self.conv2(x)
        convolution_14: "f32[1, 160, 14, 14]" = torch.ops.aten.convolution.default(mul_71, arg97_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 160);  mul_71 = arg97_1 = None
        unsqueeze_112: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg98_1, -1);  arg98_1 = None
        unsqueeze_113: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_112, -1);  unsqueeze_112 = None
        sub_18: "f32[1, 160, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_14, unsqueeze_113);  convolution_14 = unsqueeze_113 = None
        add_54: "f32[160]" = torch.ops.aten.add.Tensor(arg99_1, 1e-05);  arg99_1 = None
        rsqrt_18: "f32[160]" = torch.ops.aten.rsqrt.default(add_54);  add_54 = None
        unsqueeze_114: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_18, -1);  rsqrt_18 = None
        unsqueeze_115: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_114, -1);  unsqueeze_114 = None
        mul_72: "f32[1, 160, 14, 14]" = torch.ops.aten.mul.Tensor(sub_18, unsqueeze_115);  sub_18 = unsqueeze_115 = None
        unsqueeze_116: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg100_1, -1);  arg100_1 = None
        unsqueeze_117: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_116, -1);  unsqueeze_116 = None
        mul_73: "f32[1, 160, 14, 14]" = torch.ops.aten.mul.Tensor(mul_72, unsqueeze_117);  mul_72 = unsqueeze_117 = None
        unsqueeze_118: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg101_1, -1);  arg101_1 = None
        unsqueeze_119: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_118, -1);  unsqueeze_118 = None
        add_55: "f32[1, 160, 14, 14]" = torch.ops.aten.add.Tensor(mul_73, unsqueeze_119);  mul_73 = unsqueeze_119 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:144 in forward, code: x = self.act2(x)
        mul_74: "f32[1, 160, 14, 14]" = torch.ops.aten.mul.Tensor(add_55, 0.5)
        mul_75: "f32[1, 160, 14, 14]" = torch.ops.aten.mul.Tensor(add_55, 0.7071067811865476);  add_55 = None
        erf_12: "f32[1, 160, 14, 14]" = torch.ops.aten.erf.default(mul_75);  mul_75 = None
        add_56: "f32[1, 160, 14, 14]" = torch.ops.aten.add.Tensor(erf_12, 1);  erf_12 = None
        mul_76: "f32[1, 160, 14, 14]" = torch.ops.aten.mul.Tensor(mul_74, add_56);  mul_74 = add_56 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:145 in forward, code: x = self.conv3(x)
        convolution_15: "f32[1, 160, 14, 14]" = torch.ops.aten.convolution.default(mul_76, arg102_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_76 = arg102_1 = None
        unsqueeze_120: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg103_1, -1);  arg103_1 = None
        unsqueeze_121: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_120, -1);  unsqueeze_120 = None
        sub_19: "f32[1, 160, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_15, unsqueeze_121);  convolution_15 = unsqueeze_121 = None
        add_57: "f32[160]" = torch.ops.aten.add.Tensor(arg104_1, 1e-05);  arg104_1 = None
        rsqrt_19: "f32[160]" = torch.ops.aten.rsqrt.default(add_57);  add_57 = None
        unsqueeze_122: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_19, -1);  rsqrt_19 = None
        unsqueeze_123: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_122, -1);  unsqueeze_122 = None
        mul_77: "f32[1, 160, 14, 14]" = torch.ops.aten.mul.Tensor(sub_19, unsqueeze_123);  sub_19 = unsqueeze_123 = None
        unsqueeze_124: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg105_1, -1);  arg105_1 = None
        unsqueeze_125: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_124, -1);  unsqueeze_124 = None
        mul_78: "f32[1, 160, 14, 14]" = torch.ops.aten.mul.Tensor(mul_77, unsqueeze_125);  mul_77 = unsqueeze_125 = None
        unsqueeze_126: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg106_1, -1);  arg106_1 = None
        unsqueeze_127: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_126, -1);  unsqueeze_126 = None
        add_58: "f32[1, 160, 14, 14]" = torch.ops.aten.add.Tensor(mul_78, unsqueeze_127);  mul_78 = unsqueeze_127 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:504 in forward, code: x = x.permute(0, 2, 3, 1)  # BCHW -> BHWC
        permute_26: "f32[1, 14, 14, 160]" = torch.ops.aten.permute.default(add_58, [0, 2, 3, 1]);  add_58 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:395 in forward, code: x = x.reshape(B, L, C)
        view_32: "f32[1, 196, 160]" = torch.ops.aten.reshape.default(permute_26, [1, 196, 160])

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:280 in forward, code: x = self.norm(x)
        clone_6: "f32[1, 196, 160]" = torch.ops.aten.clone.default(view_32, memory_format = torch.contiguous_format);  view_32 = None
        var_mean_4 = torch.ops.aten.var_mean.correction(clone_6, [2], correction = 0, keepdim = True)
        getitem_22: "f32[1, 196, 1]" = var_mean_4[0]
        getitem_23: "f32[1, 196, 1]" = var_mean_4[1];  var_mean_4 = None
        sub_20: "f32[1, 196, 160]" = torch.ops.aten.sub.Tensor(clone_6, getitem_23);  clone_6 = getitem_23 = None
        add_59: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_22, 1e-05);  getitem_22 = None
        rsqrt_20: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_59);  add_59 = None
        mul_79: "f32[1, 196, 160]" = torch.ops.aten.mul.Tensor(sub_20, rsqrt_20);  sub_20 = rsqrt_20 = None
        mul_80: "f32[1, 196, 160]" = torch.ops.aten.mul.Tensor(mul_79, arg108_1);  mul_79 = arg108_1 = None
        add_60: "f32[1, 196, 160]" = torch.ops.aten.add.Tensor(mul_80, arg109_1);  mul_80 = arg109_1 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:281 in forward, code: qkv = self.qkv(x)
        view_33: "f32[196, 160]" = torch.ops.aten.reshape.default(add_60, [196, 160]);  add_60 = None
        permute_27: "f32[160, 480]" = torch.ops.aten.permute.default(arg110_1, [1, 0]);  arg110_1 = None
        addmm_8: "f32[196, 480]" = torch.ops.aten.addmm.default(arg111_1, view_33, permute_27);  arg111_1 = view_33 = permute_27 = None
        view_34: "f32[1, 196, 480]" = torch.ops.aten.reshape.default(addmm_8, [1, 196, 480]);  addmm_8 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:283 in forward, code: q, k, v = qkv.view(B, N, self.num_heads, -1).split([self.key_dim, self.key_dim, self.val_dim], dim=3)
        view_35: "f32[1, 196, 5, 96]" = torch.ops.aten.reshape.default(view_34, [1, 196, 5, -1]);  view_34 = None
        split_with_sizes_2 = torch.ops.aten.split_with_sizes.default(view_35, [32, 32, 32], 3);  view_35 = None
        getitem_24: "f32[1, 196, 5, 32]" = split_with_sizes_2[0]
        getitem_25: "f32[1, 196, 5, 32]" = split_with_sizes_2[1]
        getitem_26: "f32[1, 196, 5, 32]" = split_with_sizes_2[2];  split_with_sizes_2 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:285 in forward, code: q = q.permute(0, 2, 1, 3)
        permute_28: "f32[1, 5, 196, 32]" = torch.ops.aten.permute.default(getitem_24, [0, 2, 1, 3]);  getitem_24 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:286 in forward, code: k = k.permute(0, 2, 1, 3)
        permute_29: "f32[1, 5, 196, 32]" = torch.ops.aten.permute.default(getitem_25, [0, 2, 1, 3]);  getitem_25 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:287 in forward, code: v = v.permute(0, 2, 1, 3)
        permute_30: "f32[1, 5, 196, 32]" = torch.ops.aten.permute.default(getitem_26, [0, 2, 1, 3]);  getitem_26 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:290 in forward, code: x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        constant_pad_nd_2: "f32[5, 196, 200]" = torch.ops.aten.constant_pad_nd.default(arg107_1, [0, 4], 0.0);  arg107_1 = None
        slice_3: "f32[5, 196, 196]" = torch.ops.aten.slice.Tensor(constant_pad_nd_2, -1, 0, 196);  constant_pad_nd_2 = None
        expand_2: "f32[1, 5, 196, 196]" = torch.ops.aten.expand.default(slice_3, [1, 5, 196, 196]);  slice_3 = None
        _scaled_dot_product_efficient_attention_2 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_28, permute_29, permute_30, expand_2, False);  permute_28 = permute_29 = permute_30 = expand_2 = None
        getitem_27: "f32[1, 5, 196, 32]" = _scaled_dot_product_efficient_attention_2[0];  _scaled_dot_product_efficient_attention_2 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:297 in forward, code: x = x.transpose(1, 2).reshape(B, N, self.out_dim)
        permute_31: "f32[1, 196, 5, 32]" = torch.ops.aten.permute.default(getitem_27, [0, 2, 1, 3]);  getitem_27 = None
        view_36: "f32[1, 196, 160]" = torch.ops.aten.reshape.default(permute_31, [1, 196, 160]);  permute_31 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:298 in forward, code: x = self.proj(x)
        view_37: "f32[196, 160]" = torch.ops.aten.reshape.default(view_36, [196, 160]);  view_36 = None
        permute_32: "f32[160, 160]" = torch.ops.aten.permute.default(arg112_1, [1, 0]);  arg112_1 = None
        mm_default_23: "f32[196, 160]" = torch.ops.aten.mm.default(view_37, permute_32);  view_37 = permute_32 = None
        add_tensor_23: "f32[196, 160]" = torch.ops.aten.add.Tensor(arg113_1, mm_default_23);  arg113_1 = mm_default_23 = None
        view_38: "f32[1, 196, 160]" = torch.ops.aten.reshape.default(add_tensor_23, [1, 196, 160]);  add_tensor_23 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:397 in forward, code: x = x.view(B, H, W, C)
        view_39: "f32[1, 14, 14, 160]" = torch.ops.aten.reshape.default(view_38, [1, 14, 14, 160]);  view_38 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:420 in forward, code: x = shortcut + self.drop_path1(x)
        add_61: "f32[1, 14, 14, 160]" = torch.ops.aten.add.Tensor(permute_26, view_39);  permute_26 = view_39 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:422 in forward, code: x = x.permute(0, 3, 1, 2)
        permute_33: "f32[1, 160, 14, 14]" = torch.ops.aten.permute.default(add_61, [0, 3, 1, 2]);  add_61 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:423 in forward, code: x = self.local_conv(x)
        convolution_16: "f32[1, 160, 14, 14]" = torch.ops.aten.convolution.default(permute_33, arg114_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 160);  permute_33 = arg114_1 = None
        unsqueeze_128: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg115_1, -1);  arg115_1 = None
        unsqueeze_129: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_128, -1);  unsqueeze_128 = None
        sub_21: "f32[1, 160, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_16, unsqueeze_129);  convolution_16 = unsqueeze_129 = None
        add_62: "f32[160]" = torch.ops.aten.add.Tensor(arg116_1, 1e-05);  arg116_1 = None
        rsqrt_21: "f32[160]" = torch.ops.aten.rsqrt.default(add_62);  add_62 = None
        unsqueeze_130: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_21, -1);  rsqrt_21 = None
        unsqueeze_131: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_130, -1);  unsqueeze_130 = None
        mul_81: "f32[1, 160, 14, 14]" = torch.ops.aten.mul.Tensor(sub_21, unsqueeze_131);  sub_21 = unsqueeze_131 = None
        unsqueeze_132: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg117_1, -1);  arg117_1 = None
        unsqueeze_133: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_132, -1);  unsqueeze_132 = None
        mul_82: "f32[1, 160, 14, 14]" = torch.ops.aten.mul.Tensor(mul_81, unsqueeze_133);  mul_81 = unsqueeze_133 = None
        unsqueeze_134: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg118_1, -1);  arg118_1 = None
        unsqueeze_135: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_134, -1);  unsqueeze_134 = None
        add_63: "f32[1, 160, 14, 14]" = torch.ops.aten.add.Tensor(mul_82, unsqueeze_135);  mul_82 = unsqueeze_135 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:424 in forward, code: x = x.reshape(B, C, L).transpose(1, 2)
        view_40: "f32[1, 160, 196]" = torch.ops.aten.reshape.default(add_63, [1, 160, 196]);  add_63 = None
        permute_34: "f32[1, 196, 160]" = torch.ops.aten.permute.default(view_40, [0, 2, 1]);  view_40 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:205 in forward, code: x = self.norm(x)
        clone_7: "f32[1, 196, 160]" = torch.ops.aten.clone.default(permute_34, memory_format = torch.contiguous_format)
        var_mean_5 = torch.ops.aten.var_mean.correction(clone_7, [2], correction = 0, keepdim = True)
        getitem_31: "f32[1, 196, 1]" = var_mean_5[0]
        getitem_32: "f32[1, 196, 1]" = var_mean_5[1];  var_mean_5 = None
        sub_22: "f32[1, 196, 160]" = torch.ops.aten.sub.Tensor(clone_7, getitem_32);  clone_7 = getitem_32 = None
        add_64: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_31, 1e-05);  getitem_31 = None
        rsqrt_22: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_64);  add_64 = None
        mul_83: "f32[1, 196, 160]" = torch.ops.aten.mul.Tensor(sub_22, rsqrt_22);  sub_22 = rsqrt_22 = None
        mul_84: "f32[1, 196, 160]" = torch.ops.aten.mul.Tensor(mul_83, arg119_1);  mul_83 = arg119_1 = None
        add_65: "f32[1, 196, 160]" = torch.ops.aten.add.Tensor(mul_84, arg120_1);  mul_84 = arg120_1 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:206 in forward, code: x = self.fc1(x)
        view_41: "f32[196, 160]" = torch.ops.aten.reshape.default(add_65, [196, 160]);  add_65 = None
        permute_35: "f32[160, 640]" = torch.ops.aten.permute.default(arg121_1, [1, 0]);  arg121_1 = None
        mm_default_22: "f32[196, 640]" = torch.ops.aten.mm.default(view_41, permute_35);  view_41 = permute_35 = None
        add_tensor_22: "f32[196, 640]" = torch.ops.aten.add.Tensor(arg122_1, mm_default_22);  arg122_1 = mm_default_22 = None
        view_42: "f32[1, 196, 640]" = torch.ops.aten.reshape.default(add_tensor_22, [1, 196, 640]);  add_tensor_22 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:207 in forward, code: x = self.act(x)
        mul_85: "f32[1, 196, 640]" = torch.ops.aten.mul.Tensor(view_42, 0.5)
        mul_86: "f32[1, 196, 640]" = torch.ops.aten.mul.Tensor(view_42, 0.7071067811865476);  view_42 = None
        erf_13: "f32[1, 196, 640]" = torch.ops.aten.erf.default(mul_86);  mul_86 = None
        add_66: "f32[1, 196, 640]" = torch.ops.aten.add.Tensor(erf_13, 1);  erf_13 = None
        mul_87: "f32[1, 196, 640]" = torch.ops.aten.mul.Tensor(mul_85, add_66);  mul_85 = add_66 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:209 in forward, code: x = self.fc2(x)
        view_43: "f32[196, 640]" = torch.ops.aten.reshape.default(mul_87, [196, 640]);  mul_87 = None
        permute_36: "f32[640, 160]" = torch.ops.aten.permute.default(arg123_1, [1, 0]);  arg123_1 = None
        mm_default_21: "f32[196, 160]" = torch.ops.aten.mm.default(view_43, permute_36);  view_43 = permute_36 = None
        add_tensor_21: "f32[196, 160]" = torch.ops.aten.add.Tensor(arg124_1, mm_default_21);  arg124_1 = mm_default_21 = None
        view_44: "f32[1, 196, 160]" = torch.ops.aten.reshape.default(add_tensor_21, [1, 196, 160]);  add_tensor_21 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:426 in forward, code: x = x + self.drop_path2(self.mlp(x))
        add_67: "f32[1, 196, 160]" = torch.ops.aten.add.Tensor(permute_34, view_44);  permute_34 = view_44 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:427 in forward, code: return x.view(B, H, W, C)
        view_45: "f32[1, 14, 14, 160]" = torch.ops.aten.reshape.default(add_67, [1, 14, 14, 160]);  add_67 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:395 in forward, code: x = x.reshape(B, L, C)
        view_46: "f32[1, 196, 160]" = torch.ops.aten.reshape.default(view_45, [1, 196, 160])

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:280 in forward, code: x = self.norm(x)
        clone_8: "f32[1, 196, 160]" = torch.ops.aten.clone.default(view_46, memory_format = torch.contiguous_format);  view_46 = None
        var_mean_6 = torch.ops.aten.var_mean.correction(clone_8, [2], correction = 0, keepdim = True)
        getitem_33: "f32[1, 196, 1]" = var_mean_6[0]
        getitem_34: "f32[1, 196, 1]" = var_mean_6[1];  var_mean_6 = None
        sub_23: "f32[1, 196, 160]" = torch.ops.aten.sub.Tensor(clone_8, getitem_34);  clone_8 = getitem_34 = None
        add_68: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_33, 1e-05);  getitem_33 = None
        rsqrt_23: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_68);  add_68 = None
        mul_88: "f32[1, 196, 160]" = torch.ops.aten.mul.Tensor(sub_23, rsqrt_23);  sub_23 = rsqrt_23 = None
        mul_89: "f32[1, 196, 160]" = torch.ops.aten.mul.Tensor(mul_88, arg126_1);  mul_88 = arg126_1 = None
        add_69: "f32[1, 196, 160]" = torch.ops.aten.add.Tensor(mul_89, arg127_1);  mul_89 = arg127_1 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:281 in forward, code: qkv = self.qkv(x)
        view_47: "f32[196, 160]" = torch.ops.aten.reshape.default(add_69, [196, 160]);  add_69 = None
        permute_37: "f32[160, 480]" = torch.ops.aten.permute.default(arg128_1, [1, 0]);  arg128_1 = None
        addmm_12: "f32[196, 480]" = torch.ops.aten.addmm.default(arg129_1, view_47, permute_37);  arg129_1 = view_47 = permute_37 = None
        view_48: "f32[1, 196, 480]" = torch.ops.aten.reshape.default(addmm_12, [1, 196, 480]);  addmm_12 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:283 in forward, code: q, k, v = qkv.view(B, N, self.num_heads, -1).split([self.key_dim, self.key_dim, self.val_dim], dim=3)
        view_49: "f32[1, 196, 5, 96]" = torch.ops.aten.reshape.default(view_48, [1, 196, 5, -1]);  view_48 = None
        split_with_sizes_3 = torch.ops.aten.split_with_sizes.default(view_49, [32, 32, 32], 3);  view_49 = None
        getitem_35: "f32[1, 196, 5, 32]" = split_with_sizes_3[0]
        getitem_36: "f32[1, 196, 5, 32]" = split_with_sizes_3[1]
        getitem_37: "f32[1, 196, 5, 32]" = split_with_sizes_3[2];  split_with_sizes_3 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:285 in forward, code: q = q.permute(0, 2, 1, 3)
        permute_38: "f32[1, 5, 196, 32]" = torch.ops.aten.permute.default(getitem_35, [0, 2, 1, 3]);  getitem_35 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:286 in forward, code: k = k.permute(0, 2, 1, 3)
        permute_39: "f32[1, 5, 196, 32]" = torch.ops.aten.permute.default(getitem_36, [0, 2, 1, 3]);  getitem_36 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:287 in forward, code: v = v.permute(0, 2, 1, 3)
        permute_40: "f32[1, 5, 196, 32]" = torch.ops.aten.permute.default(getitem_37, [0, 2, 1, 3]);  getitem_37 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:290 in forward, code: x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        constant_pad_nd_3: "f32[5, 196, 200]" = torch.ops.aten.constant_pad_nd.default(arg125_1, [0, 4], 0.0);  arg125_1 = None
        slice_4: "f32[5, 196, 196]" = torch.ops.aten.slice.Tensor(constant_pad_nd_3, -1, 0, 196);  constant_pad_nd_3 = None
        expand_3: "f32[1, 5, 196, 196]" = torch.ops.aten.expand.default(slice_4, [1, 5, 196, 196]);  slice_4 = None
        _scaled_dot_product_efficient_attention_3 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_38, permute_39, permute_40, expand_3, False);  permute_38 = permute_39 = permute_40 = expand_3 = None
        getitem_38: "f32[1, 5, 196, 32]" = _scaled_dot_product_efficient_attention_3[0];  _scaled_dot_product_efficient_attention_3 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:297 in forward, code: x = x.transpose(1, 2).reshape(B, N, self.out_dim)
        permute_41: "f32[1, 196, 5, 32]" = torch.ops.aten.permute.default(getitem_38, [0, 2, 1, 3]);  getitem_38 = None
        view_50: "f32[1, 196, 160]" = torch.ops.aten.reshape.default(permute_41, [1, 196, 160]);  permute_41 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:298 in forward, code: x = self.proj(x)
        view_51: "f32[196, 160]" = torch.ops.aten.reshape.default(view_50, [196, 160]);  view_50 = None
        permute_42: "f32[160, 160]" = torch.ops.aten.permute.default(arg130_1, [1, 0]);  arg130_1 = None
        mm_default_20: "f32[196, 160]" = torch.ops.aten.mm.default(view_51, permute_42);  view_51 = permute_42 = None
        add_tensor_20: "f32[196, 160]" = torch.ops.aten.add.Tensor(arg131_1, mm_default_20);  arg131_1 = mm_default_20 = None
        view_52: "f32[1, 196, 160]" = torch.ops.aten.reshape.default(add_tensor_20, [1, 196, 160]);  add_tensor_20 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:397 in forward, code: x = x.view(B, H, W, C)
        view_53: "f32[1, 14, 14, 160]" = torch.ops.aten.reshape.default(view_52, [1, 14, 14, 160]);  view_52 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:420 in forward, code: x = shortcut + self.drop_path1(x)
        add_70: "f32[1, 14, 14, 160]" = torch.ops.aten.add.Tensor(view_45, view_53);  view_45 = view_53 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:422 in forward, code: x = x.permute(0, 3, 1, 2)
        permute_43: "f32[1, 160, 14, 14]" = torch.ops.aten.permute.default(add_70, [0, 3, 1, 2]);  add_70 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:423 in forward, code: x = self.local_conv(x)
        convolution_17: "f32[1, 160, 14, 14]" = torch.ops.aten.convolution.default(permute_43, arg132_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 160);  permute_43 = arg132_1 = None
        unsqueeze_136: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg133_1, -1);  arg133_1 = None
        unsqueeze_137: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_136, -1);  unsqueeze_136 = None
        sub_24: "f32[1, 160, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_17, unsqueeze_137);  convolution_17 = unsqueeze_137 = None
        add_71: "f32[160]" = torch.ops.aten.add.Tensor(arg134_1, 1e-05);  arg134_1 = None
        rsqrt_24: "f32[160]" = torch.ops.aten.rsqrt.default(add_71);  add_71 = None
        unsqueeze_138: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_24, -1);  rsqrt_24 = None
        unsqueeze_139: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_138, -1);  unsqueeze_138 = None
        mul_90: "f32[1, 160, 14, 14]" = torch.ops.aten.mul.Tensor(sub_24, unsqueeze_139);  sub_24 = unsqueeze_139 = None
        unsqueeze_140: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg135_1, -1);  arg135_1 = None
        unsqueeze_141: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_140, -1);  unsqueeze_140 = None
        mul_91: "f32[1, 160, 14, 14]" = torch.ops.aten.mul.Tensor(mul_90, unsqueeze_141);  mul_90 = unsqueeze_141 = None
        unsqueeze_142: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg136_1, -1);  arg136_1 = None
        unsqueeze_143: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_142, -1);  unsqueeze_142 = None
        add_72: "f32[1, 160, 14, 14]" = torch.ops.aten.add.Tensor(mul_91, unsqueeze_143);  mul_91 = unsqueeze_143 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:424 in forward, code: x = x.reshape(B, C, L).transpose(1, 2)
        view_54: "f32[1, 160, 196]" = torch.ops.aten.reshape.default(add_72, [1, 160, 196]);  add_72 = None
        permute_44: "f32[1, 196, 160]" = torch.ops.aten.permute.default(view_54, [0, 2, 1]);  view_54 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:205 in forward, code: x = self.norm(x)
        clone_9: "f32[1, 196, 160]" = torch.ops.aten.clone.default(permute_44, memory_format = torch.contiguous_format)
        var_mean_7 = torch.ops.aten.var_mean.correction(clone_9, [2], correction = 0, keepdim = True)
        getitem_42: "f32[1, 196, 1]" = var_mean_7[0]
        getitem_43: "f32[1, 196, 1]" = var_mean_7[1];  var_mean_7 = None
        sub_25: "f32[1, 196, 160]" = torch.ops.aten.sub.Tensor(clone_9, getitem_43);  clone_9 = getitem_43 = None
        add_73: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_42, 1e-05);  getitem_42 = None
        rsqrt_25: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_73);  add_73 = None
        mul_92: "f32[1, 196, 160]" = torch.ops.aten.mul.Tensor(sub_25, rsqrt_25);  sub_25 = rsqrt_25 = None
        mul_93: "f32[1, 196, 160]" = torch.ops.aten.mul.Tensor(mul_92, arg137_1);  mul_92 = arg137_1 = None
        add_74: "f32[1, 196, 160]" = torch.ops.aten.add.Tensor(mul_93, arg138_1);  mul_93 = arg138_1 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:206 in forward, code: x = self.fc1(x)
        view_55: "f32[196, 160]" = torch.ops.aten.reshape.default(add_74, [196, 160]);  add_74 = None
        permute_45: "f32[160, 640]" = torch.ops.aten.permute.default(arg139_1, [1, 0]);  arg139_1 = None
        mm_default_19: "f32[196, 640]" = torch.ops.aten.mm.default(view_55, permute_45);  view_55 = permute_45 = None
        add_tensor_19: "f32[196, 640]" = torch.ops.aten.add.Tensor(arg140_1, mm_default_19);  arg140_1 = mm_default_19 = None
        view_56: "f32[1, 196, 640]" = torch.ops.aten.reshape.default(add_tensor_19, [1, 196, 640]);  add_tensor_19 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:207 in forward, code: x = self.act(x)
        mul_94: "f32[1, 196, 640]" = torch.ops.aten.mul.Tensor(view_56, 0.5)
        mul_95: "f32[1, 196, 640]" = torch.ops.aten.mul.Tensor(view_56, 0.7071067811865476);  view_56 = None
        erf_14: "f32[1, 196, 640]" = torch.ops.aten.erf.default(mul_95);  mul_95 = None
        add_75: "f32[1, 196, 640]" = torch.ops.aten.add.Tensor(erf_14, 1);  erf_14 = None
        mul_96: "f32[1, 196, 640]" = torch.ops.aten.mul.Tensor(mul_94, add_75);  mul_94 = add_75 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:209 in forward, code: x = self.fc2(x)
        view_57: "f32[196, 640]" = torch.ops.aten.reshape.default(mul_96, [196, 640]);  mul_96 = None
        permute_46: "f32[640, 160]" = torch.ops.aten.permute.default(arg141_1, [1, 0]);  arg141_1 = None
        mm_default_18: "f32[196, 160]" = torch.ops.aten.mm.default(view_57, permute_46);  view_57 = permute_46 = None
        add_tensor_18: "f32[196, 160]" = torch.ops.aten.add.Tensor(arg142_1, mm_default_18);  arg142_1 = mm_default_18 = None
        view_58: "f32[1, 196, 160]" = torch.ops.aten.reshape.default(add_tensor_18, [1, 196, 160]);  add_tensor_18 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:426 in forward, code: x = x + self.drop_path2(self.mlp(x))
        add_76: "f32[1, 196, 160]" = torch.ops.aten.add.Tensor(permute_44, view_58);  permute_44 = view_58 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:427 in forward, code: return x.view(B, H, W, C)
        view_59: "f32[1, 14, 14, 160]" = torch.ops.aten.reshape.default(add_76, [1, 14, 14, 160]);  add_76 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:395 in forward, code: x = x.reshape(B, L, C)
        view_60: "f32[1, 196, 160]" = torch.ops.aten.reshape.default(view_59, [1, 196, 160])

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:280 in forward, code: x = self.norm(x)
        clone_10: "f32[1, 196, 160]" = torch.ops.aten.clone.default(view_60, memory_format = torch.contiguous_format);  view_60 = None
        var_mean_8 = torch.ops.aten.var_mean.correction(clone_10, [2], correction = 0, keepdim = True)
        getitem_44: "f32[1, 196, 1]" = var_mean_8[0]
        getitem_45: "f32[1, 196, 1]" = var_mean_8[1];  var_mean_8 = None
        sub_26: "f32[1, 196, 160]" = torch.ops.aten.sub.Tensor(clone_10, getitem_45);  clone_10 = getitem_45 = None
        add_77: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_44, 1e-05);  getitem_44 = None
        rsqrt_26: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_77);  add_77 = None
        mul_97: "f32[1, 196, 160]" = torch.ops.aten.mul.Tensor(sub_26, rsqrt_26);  sub_26 = rsqrt_26 = None
        mul_98: "f32[1, 196, 160]" = torch.ops.aten.mul.Tensor(mul_97, arg144_1);  mul_97 = arg144_1 = None
        add_78: "f32[1, 196, 160]" = torch.ops.aten.add.Tensor(mul_98, arg145_1);  mul_98 = arg145_1 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:281 in forward, code: qkv = self.qkv(x)
        view_61: "f32[196, 160]" = torch.ops.aten.reshape.default(add_78, [196, 160]);  add_78 = None
        permute_47: "f32[160, 480]" = torch.ops.aten.permute.default(arg146_1, [1, 0]);  arg146_1 = None
        addmm_16: "f32[196, 480]" = torch.ops.aten.addmm.default(arg147_1, view_61, permute_47);  arg147_1 = view_61 = permute_47 = None
        view_62: "f32[1, 196, 480]" = torch.ops.aten.reshape.default(addmm_16, [1, 196, 480]);  addmm_16 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:283 in forward, code: q, k, v = qkv.view(B, N, self.num_heads, -1).split([self.key_dim, self.key_dim, self.val_dim], dim=3)
        view_63: "f32[1, 196, 5, 96]" = torch.ops.aten.reshape.default(view_62, [1, 196, 5, -1]);  view_62 = None
        split_with_sizes_4 = torch.ops.aten.split_with_sizes.default(view_63, [32, 32, 32], 3);  view_63 = None
        getitem_46: "f32[1, 196, 5, 32]" = split_with_sizes_4[0]
        getitem_47: "f32[1, 196, 5, 32]" = split_with_sizes_4[1]
        getitem_48: "f32[1, 196, 5, 32]" = split_with_sizes_4[2];  split_with_sizes_4 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:285 in forward, code: q = q.permute(0, 2, 1, 3)
        permute_48: "f32[1, 5, 196, 32]" = torch.ops.aten.permute.default(getitem_46, [0, 2, 1, 3]);  getitem_46 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:286 in forward, code: k = k.permute(0, 2, 1, 3)
        permute_49: "f32[1, 5, 196, 32]" = torch.ops.aten.permute.default(getitem_47, [0, 2, 1, 3]);  getitem_47 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:287 in forward, code: v = v.permute(0, 2, 1, 3)
        permute_50: "f32[1, 5, 196, 32]" = torch.ops.aten.permute.default(getitem_48, [0, 2, 1, 3]);  getitem_48 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:290 in forward, code: x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        constant_pad_nd_4: "f32[5, 196, 200]" = torch.ops.aten.constant_pad_nd.default(arg143_1, [0, 4], 0.0);  arg143_1 = None
        slice_5: "f32[5, 196, 196]" = torch.ops.aten.slice.Tensor(constant_pad_nd_4, -1, 0, 196);  constant_pad_nd_4 = None
        expand_4: "f32[1, 5, 196, 196]" = torch.ops.aten.expand.default(slice_5, [1, 5, 196, 196]);  slice_5 = None
        _scaled_dot_product_efficient_attention_4 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_48, permute_49, permute_50, expand_4, False);  permute_48 = permute_49 = permute_50 = expand_4 = None
        getitem_49: "f32[1, 5, 196, 32]" = _scaled_dot_product_efficient_attention_4[0];  _scaled_dot_product_efficient_attention_4 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:297 in forward, code: x = x.transpose(1, 2).reshape(B, N, self.out_dim)
        permute_51: "f32[1, 196, 5, 32]" = torch.ops.aten.permute.default(getitem_49, [0, 2, 1, 3]);  getitem_49 = None
        view_64: "f32[1, 196, 160]" = torch.ops.aten.reshape.default(permute_51, [1, 196, 160]);  permute_51 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:298 in forward, code: x = self.proj(x)
        view_65: "f32[196, 160]" = torch.ops.aten.reshape.default(view_64, [196, 160]);  view_64 = None
        permute_52: "f32[160, 160]" = torch.ops.aten.permute.default(arg148_1, [1, 0]);  arg148_1 = None
        mm_default_17: "f32[196, 160]" = torch.ops.aten.mm.default(view_65, permute_52);  view_65 = permute_52 = None
        add_tensor_17: "f32[196, 160]" = torch.ops.aten.add.Tensor(arg149_1, mm_default_17);  arg149_1 = mm_default_17 = None
        view_66: "f32[1, 196, 160]" = torch.ops.aten.reshape.default(add_tensor_17, [1, 196, 160]);  add_tensor_17 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:397 in forward, code: x = x.view(B, H, W, C)
        view_67: "f32[1, 14, 14, 160]" = torch.ops.aten.reshape.default(view_66, [1, 14, 14, 160]);  view_66 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:420 in forward, code: x = shortcut + self.drop_path1(x)
        add_79: "f32[1, 14, 14, 160]" = torch.ops.aten.add.Tensor(view_59, view_67);  view_59 = view_67 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:422 in forward, code: x = x.permute(0, 3, 1, 2)
        permute_53: "f32[1, 160, 14, 14]" = torch.ops.aten.permute.default(add_79, [0, 3, 1, 2]);  add_79 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:423 in forward, code: x = self.local_conv(x)
        convolution_18: "f32[1, 160, 14, 14]" = torch.ops.aten.convolution.default(permute_53, arg150_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 160);  permute_53 = arg150_1 = None
        unsqueeze_144: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg151_1, -1);  arg151_1 = None
        unsqueeze_145: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_144, -1);  unsqueeze_144 = None
        sub_27: "f32[1, 160, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_18, unsqueeze_145);  convolution_18 = unsqueeze_145 = None
        add_80: "f32[160]" = torch.ops.aten.add.Tensor(arg152_1, 1e-05);  arg152_1 = None
        rsqrt_27: "f32[160]" = torch.ops.aten.rsqrt.default(add_80);  add_80 = None
        unsqueeze_146: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_27, -1);  rsqrt_27 = None
        unsqueeze_147: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_146, -1);  unsqueeze_146 = None
        mul_99: "f32[1, 160, 14, 14]" = torch.ops.aten.mul.Tensor(sub_27, unsqueeze_147);  sub_27 = unsqueeze_147 = None
        unsqueeze_148: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg153_1, -1);  arg153_1 = None
        unsqueeze_149: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_148, -1);  unsqueeze_148 = None
        mul_100: "f32[1, 160, 14, 14]" = torch.ops.aten.mul.Tensor(mul_99, unsqueeze_149);  mul_99 = unsqueeze_149 = None
        unsqueeze_150: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg154_1, -1);  arg154_1 = None
        unsqueeze_151: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_150, -1);  unsqueeze_150 = None
        add_81: "f32[1, 160, 14, 14]" = torch.ops.aten.add.Tensor(mul_100, unsqueeze_151);  mul_100 = unsqueeze_151 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:424 in forward, code: x = x.reshape(B, C, L).transpose(1, 2)
        view_68: "f32[1, 160, 196]" = torch.ops.aten.reshape.default(add_81, [1, 160, 196]);  add_81 = None
        permute_54: "f32[1, 196, 160]" = torch.ops.aten.permute.default(view_68, [0, 2, 1]);  view_68 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:205 in forward, code: x = self.norm(x)
        clone_11: "f32[1, 196, 160]" = torch.ops.aten.clone.default(permute_54, memory_format = torch.contiguous_format)
        var_mean_9 = torch.ops.aten.var_mean.correction(clone_11, [2], correction = 0, keepdim = True)
        getitem_53: "f32[1, 196, 1]" = var_mean_9[0]
        getitem_54: "f32[1, 196, 1]" = var_mean_9[1];  var_mean_9 = None
        sub_28: "f32[1, 196, 160]" = torch.ops.aten.sub.Tensor(clone_11, getitem_54);  clone_11 = getitem_54 = None
        add_82: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_53, 1e-05);  getitem_53 = None
        rsqrt_28: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_82);  add_82 = None
        mul_101: "f32[1, 196, 160]" = torch.ops.aten.mul.Tensor(sub_28, rsqrt_28);  sub_28 = rsqrt_28 = None
        mul_102: "f32[1, 196, 160]" = torch.ops.aten.mul.Tensor(mul_101, arg155_1);  mul_101 = arg155_1 = None
        add_83: "f32[1, 196, 160]" = torch.ops.aten.add.Tensor(mul_102, arg156_1);  mul_102 = arg156_1 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:206 in forward, code: x = self.fc1(x)
        view_69: "f32[196, 160]" = torch.ops.aten.reshape.default(add_83, [196, 160]);  add_83 = None
        permute_55: "f32[160, 640]" = torch.ops.aten.permute.default(arg157_1, [1, 0]);  arg157_1 = None
        mm_default_16: "f32[196, 640]" = torch.ops.aten.mm.default(view_69, permute_55);  view_69 = permute_55 = None
        add_tensor_16: "f32[196, 640]" = torch.ops.aten.add.Tensor(arg158_1, mm_default_16);  arg158_1 = mm_default_16 = None
        view_70: "f32[1, 196, 640]" = torch.ops.aten.reshape.default(add_tensor_16, [1, 196, 640]);  add_tensor_16 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:207 in forward, code: x = self.act(x)
        mul_103: "f32[1, 196, 640]" = torch.ops.aten.mul.Tensor(view_70, 0.5)
        mul_104: "f32[1, 196, 640]" = torch.ops.aten.mul.Tensor(view_70, 0.7071067811865476);  view_70 = None
        erf_15: "f32[1, 196, 640]" = torch.ops.aten.erf.default(mul_104);  mul_104 = None
        add_84: "f32[1, 196, 640]" = torch.ops.aten.add.Tensor(erf_15, 1);  erf_15 = None
        mul_105: "f32[1, 196, 640]" = torch.ops.aten.mul.Tensor(mul_103, add_84);  mul_103 = add_84 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:209 in forward, code: x = self.fc2(x)
        view_71: "f32[196, 640]" = torch.ops.aten.reshape.default(mul_105, [196, 640]);  mul_105 = None
        permute_56: "f32[640, 160]" = torch.ops.aten.permute.default(arg159_1, [1, 0]);  arg159_1 = None
        mm_default_15: "f32[196, 160]" = torch.ops.aten.mm.default(view_71, permute_56);  view_71 = permute_56 = None
        add_tensor_15: "f32[196, 160]" = torch.ops.aten.add.Tensor(arg160_1, mm_default_15);  arg160_1 = mm_default_15 = None
        view_72: "f32[1, 196, 160]" = torch.ops.aten.reshape.default(add_tensor_15, [1, 196, 160]);  add_tensor_15 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:426 in forward, code: x = x + self.drop_path2(self.mlp(x))
        add_85: "f32[1, 196, 160]" = torch.ops.aten.add.Tensor(permute_54, view_72);  permute_54 = view_72 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:427 in forward, code: return x.view(B, H, W, C)
        view_73: "f32[1, 14, 14, 160]" = torch.ops.aten.reshape.default(add_85, [1, 14, 14, 160]);  add_85 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:395 in forward, code: x = x.reshape(B, L, C)
        view_74: "f32[1, 196, 160]" = torch.ops.aten.reshape.default(view_73, [1, 196, 160])

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:280 in forward, code: x = self.norm(x)
        clone_12: "f32[1, 196, 160]" = torch.ops.aten.clone.default(view_74, memory_format = torch.contiguous_format);  view_74 = None
        var_mean_10 = torch.ops.aten.var_mean.correction(clone_12, [2], correction = 0, keepdim = True)
        getitem_55: "f32[1, 196, 1]" = var_mean_10[0]
        getitem_56: "f32[1, 196, 1]" = var_mean_10[1];  var_mean_10 = None
        sub_29: "f32[1, 196, 160]" = torch.ops.aten.sub.Tensor(clone_12, getitem_56);  clone_12 = getitem_56 = None
        add_86: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_55, 1e-05);  getitem_55 = None
        rsqrt_29: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_86);  add_86 = None
        mul_106: "f32[1, 196, 160]" = torch.ops.aten.mul.Tensor(sub_29, rsqrt_29);  sub_29 = rsqrt_29 = None
        mul_107: "f32[1, 196, 160]" = torch.ops.aten.mul.Tensor(mul_106, arg162_1);  mul_106 = arg162_1 = None
        add_87: "f32[1, 196, 160]" = torch.ops.aten.add.Tensor(mul_107, arg163_1);  mul_107 = arg163_1 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:281 in forward, code: qkv = self.qkv(x)
        view_75: "f32[196, 160]" = torch.ops.aten.reshape.default(add_87, [196, 160]);  add_87 = None
        permute_57: "f32[160, 480]" = torch.ops.aten.permute.default(arg164_1, [1, 0]);  arg164_1 = None
        addmm_20: "f32[196, 480]" = torch.ops.aten.addmm.default(arg165_1, view_75, permute_57);  arg165_1 = view_75 = permute_57 = None
        view_76: "f32[1, 196, 480]" = torch.ops.aten.reshape.default(addmm_20, [1, 196, 480]);  addmm_20 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:283 in forward, code: q, k, v = qkv.view(B, N, self.num_heads, -1).split([self.key_dim, self.key_dim, self.val_dim], dim=3)
        view_77: "f32[1, 196, 5, 96]" = torch.ops.aten.reshape.default(view_76, [1, 196, 5, -1]);  view_76 = None
        split_with_sizes_5 = torch.ops.aten.split_with_sizes.default(view_77, [32, 32, 32], 3);  view_77 = None
        getitem_57: "f32[1, 196, 5, 32]" = split_with_sizes_5[0]
        getitem_58: "f32[1, 196, 5, 32]" = split_with_sizes_5[1]
        getitem_59: "f32[1, 196, 5, 32]" = split_with_sizes_5[2];  split_with_sizes_5 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:285 in forward, code: q = q.permute(0, 2, 1, 3)
        permute_58: "f32[1, 5, 196, 32]" = torch.ops.aten.permute.default(getitem_57, [0, 2, 1, 3]);  getitem_57 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:286 in forward, code: k = k.permute(0, 2, 1, 3)
        permute_59: "f32[1, 5, 196, 32]" = torch.ops.aten.permute.default(getitem_58, [0, 2, 1, 3]);  getitem_58 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:287 in forward, code: v = v.permute(0, 2, 1, 3)
        permute_60: "f32[1, 5, 196, 32]" = torch.ops.aten.permute.default(getitem_59, [0, 2, 1, 3]);  getitem_59 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:290 in forward, code: x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        constant_pad_nd_5: "f32[5, 196, 200]" = torch.ops.aten.constant_pad_nd.default(arg161_1, [0, 4], 0.0);  arg161_1 = None
        slice_6: "f32[5, 196, 196]" = torch.ops.aten.slice.Tensor(constant_pad_nd_5, -1, 0, 196);  constant_pad_nd_5 = None
        expand_5: "f32[1, 5, 196, 196]" = torch.ops.aten.expand.default(slice_6, [1, 5, 196, 196]);  slice_6 = None
        _scaled_dot_product_efficient_attention_5 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_58, permute_59, permute_60, expand_5, False);  permute_58 = permute_59 = permute_60 = expand_5 = None
        getitem_60: "f32[1, 5, 196, 32]" = _scaled_dot_product_efficient_attention_5[0];  _scaled_dot_product_efficient_attention_5 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:297 in forward, code: x = x.transpose(1, 2).reshape(B, N, self.out_dim)
        permute_61: "f32[1, 196, 5, 32]" = torch.ops.aten.permute.default(getitem_60, [0, 2, 1, 3]);  getitem_60 = None
        view_78: "f32[1, 196, 160]" = torch.ops.aten.reshape.default(permute_61, [1, 196, 160]);  permute_61 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:298 in forward, code: x = self.proj(x)
        view_79: "f32[196, 160]" = torch.ops.aten.reshape.default(view_78, [196, 160]);  view_78 = None
        permute_62: "f32[160, 160]" = torch.ops.aten.permute.default(arg166_1, [1, 0]);  arg166_1 = None
        mm_default_14: "f32[196, 160]" = torch.ops.aten.mm.default(view_79, permute_62);  view_79 = permute_62 = None
        add_tensor_14: "f32[196, 160]" = torch.ops.aten.add.Tensor(arg167_1, mm_default_14);  arg167_1 = mm_default_14 = None
        view_80: "f32[1, 196, 160]" = torch.ops.aten.reshape.default(add_tensor_14, [1, 196, 160]);  add_tensor_14 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:397 in forward, code: x = x.view(B, H, W, C)
        view_81: "f32[1, 14, 14, 160]" = torch.ops.aten.reshape.default(view_80, [1, 14, 14, 160]);  view_80 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:420 in forward, code: x = shortcut + self.drop_path1(x)
        add_88: "f32[1, 14, 14, 160]" = torch.ops.aten.add.Tensor(view_73, view_81);  view_73 = view_81 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:422 in forward, code: x = x.permute(0, 3, 1, 2)
        permute_63: "f32[1, 160, 14, 14]" = torch.ops.aten.permute.default(add_88, [0, 3, 1, 2]);  add_88 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:423 in forward, code: x = self.local_conv(x)
        convolution_19: "f32[1, 160, 14, 14]" = torch.ops.aten.convolution.default(permute_63, arg168_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 160);  permute_63 = arg168_1 = None
        unsqueeze_152: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg169_1, -1);  arg169_1 = None
        unsqueeze_153: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_152, -1);  unsqueeze_152 = None
        sub_30: "f32[1, 160, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_19, unsqueeze_153);  convolution_19 = unsqueeze_153 = None
        add_89: "f32[160]" = torch.ops.aten.add.Tensor(arg170_1, 1e-05);  arg170_1 = None
        rsqrt_30: "f32[160]" = torch.ops.aten.rsqrt.default(add_89);  add_89 = None
        unsqueeze_154: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_30, -1);  rsqrt_30 = None
        unsqueeze_155: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_154, -1);  unsqueeze_154 = None
        mul_108: "f32[1, 160, 14, 14]" = torch.ops.aten.mul.Tensor(sub_30, unsqueeze_155);  sub_30 = unsqueeze_155 = None
        unsqueeze_156: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg171_1, -1);  arg171_1 = None
        unsqueeze_157: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_156, -1);  unsqueeze_156 = None
        mul_109: "f32[1, 160, 14, 14]" = torch.ops.aten.mul.Tensor(mul_108, unsqueeze_157);  mul_108 = unsqueeze_157 = None
        unsqueeze_158: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg172_1, -1);  arg172_1 = None
        unsqueeze_159: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_158, -1);  unsqueeze_158 = None
        add_90: "f32[1, 160, 14, 14]" = torch.ops.aten.add.Tensor(mul_109, unsqueeze_159);  mul_109 = unsqueeze_159 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:424 in forward, code: x = x.reshape(B, C, L).transpose(1, 2)
        view_82: "f32[1, 160, 196]" = torch.ops.aten.reshape.default(add_90, [1, 160, 196]);  add_90 = None
        permute_64: "f32[1, 196, 160]" = torch.ops.aten.permute.default(view_82, [0, 2, 1]);  view_82 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:205 in forward, code: x = self.norm(x)
        clone_13: "f32[1, 196, 160]" = torch.ops.aten.clone.default(permute_64, memory_format = torch.contiguous_format)
        var_mean_11 = torch.ops.aten.var_mean.correction(clone_13, [2], correction = 0, keepdim = True)
        getitem_64: "f32[1, 196, 1]" = var_mean_11[0]
        getitem_65: "f32[1, 196, 1]" = var_mean_11[1];  var_mean_11 = None
        sub_31: "f32[1, 196, 160]" = torch.ops.aten.sub.Tensor(clone_13, getitem_65);  clone_13 = getitem_65 = None
        add_91: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_64, 1e-05);  getitem_64 = None
        rsqrt_31: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_91);  add_91 = None
        mul_110: "f32[1, 196, 160]" = torch.ops.aten.mul.Tensor(sub_31, rsqrt_31);  sub_31 = rsqrt_31 = None
        mul_111: "f32[1, 196, 160]" = torch.ops.aten.mul.Tensor(mul_110, arg173_1);  mul_110 = arg173_1 = None
        add_92: "f32[1, 196, 160]" = torch.ops.aten.add.Tensor(mul_111, arg174_1);  mul_111 = arg174_1 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:206 in forward, code: x = self.fc1(x)
        view_83: "f32[196, 160]" = torch.ops.aten.reshape.default(add_92, [196, 160]);  add_92 = None
        permute_65: "f32[160, 640]" = torch.ops.aten.permute.default(arg175_1, [1, 0]);  arg175_1 = None
        mm_default_13: "f32[196, 640]" = torch.ops.aten.mm.default(view_83, permute_65);  view_83 = permute_65 = None
        add_tensor_13: "f32[196, 640]" = torch.ops.aten.add.Tensor(arg176_1, mm_default_13);  arg176_1 = mm_default_13 = None
        view_84: "f32[1, 196, 640]" = torch.ops.aten.reshape.default(add_tensor_13, [1, 196, 640]);  add_tensor_13 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:207 in forward, code: x = self.act(x)
        mul_112: "f32[1, 196, 640]" = torch.ops.aten.mul.Tensor(view_84, 0.5)
        mul_113: "f32[1, 196, 640]" = torch.ops.aten.mul.Tensor(view_84, 0.7071067811865476);  view_84 = None
        erf_16: "f32[1, 196, 640]" = torch.ops.aten.erf.default(mul_113);  mul_113 = None
        add_93: "f32[1, 196, 640]" = torch.ops.aten.add.Tensor(erf_16, 1);  erf_16 = None
        mul_114: "f32[1, 196, 640]" = torch.ops.aten.mul.Tensor(mul_112, add_93);  mul_112 = add_93 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:209 in forward, code: x = self.fc2(x)
        view_85: "f32[196, 640]" = torch.ops.aten.reshape.default(mul_114, [196, 640]);  mul_114 = None
        permute_66: "f32[640, 160]" = torch.ops.aten.permute.default(arg177_1, [1, 0]);  arg177_1 = None
        mm_default_12: "f32[196, 160]" = torch.ops.aten.mm.default(view_85, permute_66);  view_85 = permute_66 = None
        add_tensor_12: "f32[196, 160]" = torch.ops.aten.add.Tensor(arg178_1, mm_default_12);  arg178_1 = mm_default_12 = None
        view_86: "f32[1, 196, 160]" = torch.ops.aten.reshape.default(add_tensor_12, [1, 196, 160]);  add_tensor_12 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:426 in forward, code: x = x + self.drop_path2(self.mlp(x))
        add_94: "f32[1, 196, 160]" = torch.ops.aten.add.Tensor(permute_64, view_86);  permute_64 = view_86 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:427 in forward, code: return x.view(B, H, W, C)
        view_87: "f32[1, 14, 14, 160]" = torch.ops.aten.reshape.default(add_94, [1, 14, 14, 160]);  add_94 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:395 in forward, code: x = x.reshape(B, L, C)
        view_88: "f32[1, 196, 160]" = torch.ops.aten.reshape.default(view_87, [1, 196, 160])

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:280 in forward, code: x = self.norm(x)
        clone_14: "f32[1, 196, 160]" = torch.ops.aten.clone.default(view_88, memory_format = torch.contiguous_format);  view_88 = None
        var_mean_12 = torch.ops.aten.var_mean.correction(clone_14, [2], correction = 0, keepdim = True)
        getitem_66: "f32[1, 196, 1]" = var_mean_12[0]
        getitem_67: "f32[1, 196, 1]" = var_mean_12[1];  var_mean_12 = None
        sub_32: "f32[1, 196, 160]" = torch.ops.aten.sub.Tensor(clone_14, getitem_67);  clone_14 = getitem_67 = None
        add_95: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_66, 1e-05);  getitem_66 = None
        rsqrt_32: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_95);  add_95 = None
        mul_115: "f32[1, 196, 160]" = torch.ops.aten.mul.Tensor(sub_32, rsqrt_32);  sub_32 = rsqrt_32 = None
        mul_116: "f32[1, 196, 160]" = torch.ops.aten.mul.Tensor(mul_115, arg180_1);  mul_115 = arg180_1 = None
        add_96: "f32[1, 196, 160]" = torch.ops.aten.add.Tensor(mul_116, arg181_1);  mul_116 = arg181_1 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:281 in forward, code: qkv = self.qkv(x)
        view_89: "f32[196, 160]" = torch.ops.aten.reshape.default(add_96, [196, 160]);  add_96 = None
        permute_67: "f32[160, 480]" = torch.ops.aten.permute.default(arg182_1, [1, 0]);  arg182_1 = None
        addmm_24: "f32[196, 480]" = torch.ops.aten.addmm.default(arg183_1, view_89, permute_67);  arg183_1 = view_89 = permute_67 = None
        view_90: "f32[1, 196, 480]" = torch.ops.aten.reshape.default(addmm_24, [1, 196, 480]);  addmm_24 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:283 in forward, code: q, k, v = qkv.view(B, N, self.num_heads, -1).split([self.key_dim, self.key_dim, self.val_dim], dim=3)
        view_91: "f32[1, 196, 5, 96]" = torch.ops.aten.reshape.default(view_90, [1, 196, 5, -1]);  view_90 = None
        split_with_sizes_6 = torch.ops.aten.split_with_sizes.default(view_91, [32, 32, 32], 3);  view_91 = None
        getitem_68: "f32[1, 196, 5, 32]" = split_with_sizes_6[0]
        getitem_69: "f32[1, 196, 5, 32]" = split_with_sizes_6[1]
        getitem_70: "f32[1, 196, 5, 32]" = split_with_sizes_6[2];  split_with_sizes_6 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:285 in forward, code: q = q.permute(0, 2, 1, 3)
        permute_68: "f32[1, 5, 196, 32]" = torch.ops.aten.permute.default(getitem_68, [0, 2, 1, 3]);  getitem_68 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:286 in forward, code: k = k.permute(0, 2, 1, 3)
        permute_69: "f32[1, 5, 196, 32]" = torch.ops.aten.permute.default(getitem_69, [0, 2, 1, 3]);  getitem_69 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:287 in forward, code: v = v.permute(0, 2, 1, 3)
        permute_70: "f32[1, 5, 196, 32]" = torch.ops.aten.permute.default(getitem_70, [0, 2, 1, 3]);  getitem_70 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:290 in forward, code: x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        constant_pad_nd_6: "f32[5, 196, 200]" = torch.ops.aten.constant_pad_nd.default(arg179_1, [0, 4], 0.0);  arg179_1 = None
        slice_7: "f32[5, 196, 196]" = torch.ops.aten.slice.Tensor(constant_pad_nd_6, -1, 0, 196);  constant_pad_nd_6 = None
        expand_6: "f32[1, 5, 196, 196]" = torch.ops.aten.expand.default(slice_7, [1, 5, 196, 196]);  slice_7 = None
        _scaled_dot_product_efficient_attention_6 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_68, permute_69, permute_70, expand_6, False);  permute_68 = permute_69 = permute_70 = expand_6 = None
        getitem_71: "f32[1, 5, 196, 32]" = _scaled_dot_product_efficient_attention_6[0];  _scaled_dot_product_efficient_attention_6 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:297 in forward, code: x = x.transpose(1, 2).reshape(B, N, self.out_dim)
        permute_71: "f32[1, 196, 5, 32]" = torch.ops.aten.permute.default(getitem_71, [0, 2, 1, 3]);  getitem_71 = None
        view_92: "f32[1, 196, 160]" = torch.ops.aten.reshape.default(permute_71, [1, 196, 160]);  permute_71 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:298 in forward, code: x = self.proj(x)
        view_93: "f32[196, 160]" = torch.ops.aten.reshape.default(view_92, [196, 160]);  view_92 = None
        permute_72: "f32[160, 160]" = torch.ops.aten.permute.default(arg184_1, [1, 0]);  arg184_1 = None
        mm_default_11: "f32[196, 160]" = torch.ops.aten.mm.default(view_93, permute_72);  view_93 = permute_72 = None
        add_tensor_11: "f32[196, 160]" = torch.ops.aten.add.Tensor(arg185_1, mm_default_11);  arg185_1 = mm_default_11 = None
        view_94: "f32[1, 196, 160]" = torch.ops.aten.reshape.default(add_tensor_11, [1, 196, 160]);  add_tensor_11 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:397 in forward, code: x = x.view(B, H, W, C)
        view_95: "f32[1, 14, 14, 160]" = torch.ops.aten.reshape.default(view_94, [1, 14, 14, 160]);  view_94 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:420 in forward, code: x = shortcut + self.drop_path1(x)
        add_97: "f32[1, 14, 14, 160]" = torch.ops.aten.add.Tensor(view_87, view_95);  view_87 = view_95 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:422 in forward, code: x = x.permute(0, 3, 1, 2)
        permute_73: "f32[1, 160, 14, 14]" = torch.ops.aten.permute.default(add_97, [0, 3, 1, 2]);  add_97 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:423 in forward, code: x = self.local_conv(x)
        convolution_20: "f32[1, 160, 14, 14]" = torch.ops.aten.convolution.default(permute_73, arg186_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 160);  permute_73 = arg186_1 = None
        unsqueeze_160: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg187_1, -1);  arg187_1 = None
        unsqueeze_161: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_160, -1);  unsqueeze_160 = None
        sub_33: "f32[1, 160, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_20, unsqueeze_161);  convolution_20 = unsqueeze_161 = None
        add_98: "f32[160]" = torch.ops.aten.add.Tensor(arg188_1, 1e-05);  arg188_1 = None
        rsqrt_33: "f32[160]" = torch.ops.aten.rsqrt.default(add_98);  add_98 = None
        unsqueeze_162: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_33, -1);  rsqrt_33 = None
        unsqueeze_163: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_162, -1);  unsqueeze_162 = None
        mul_117: "f32[1, 160, 14, 14]" = torch.ops.aten.mul.Tensor(sub_33, unsqueeze_163);  sub_33 = unsqueeze_163 = None
        unsqueeze_164: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg189_1, -1);  arg189_1 = None
        unsqueeze_165: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_164, -1);  unsqueeze_164 = None
        mul_118: "f32[1, 160, 14, 14]" = torch.ops.aten.mul.Tensor(mul_117, unsqueeze_165);  mul_117 = unsqueeze_165 = None
        unsqueeze_166: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg190_1, -1);  arg190_1 = None
        unsqueeze_167: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_166, -1);  unsqueeze_166 = None
        add_99: "f32[1, 160, 14, 14]" = torch.ops.aten.add.Tensor(mul_118, unsqueeze_167);  mul_118 = unsqueeze_167 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:424 in forward, code: x = x.reshape(B, C, L).transpose(1, 2)
        view_96: "f32[1, 160, 196]" = torch.ops.aten.reshape.default(add_99, [1, 160, 196]);  add_99 = None
        permute_74: "f32[1, 196, 160]" = torch.ops.aten.permute.default(view_96, [0, 2, 1]);  view_96 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:205 in forward, code: x = self.norm(x)
        clone_15: "f32[1, 196, 160]" = torch.ops.aten.clone.default(permute_74, memory_format = torch.contiguous_format)
        var_mean_13 = torch.ops.aten.var_mean.correction(clone_15, [2], correction = 0, keepdim = True)
        getitem_75: "f32[1, 196, 1]" = var_mean_13[0]
        getitem_76: "f32[1, 196, 1]" = var_mean_13[1];  var_mean_13 = None
        sub_34: "f32[1, 196, 160]" = torch.ops.aten.sub.Tensor(clone_15, getitem_76);  clone_15 = getitem_76 = None
        add_100: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_75, 1e-05);  getitem_75 = None
        rsqrt_34: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_100);  add_100 = None
        mul_119: "f32[1, 196, 160]" = torch.ops.aten.mul.Tensor(sub_34, rsqrt_34);  sub_34 = rsqrt_34 = None
        mul_120: "f32[1, 196, 160]" = torch.ops.aten.mul.Tensor(mul_119, arg191_1);  mul_119 = arg191_1 = None
        add_101: "f32[1, 196, 160]" = torch.ops.aten.add.Tensor(mul_120, arg192_1);  mul_120 = arg192_1 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:206 in forward, code: x = self.fc1(x)
        view_97: "f32[196, 160]" = torch.ops.aten.reshape.default(add_101, [196, 160]);  add_101 = None
        permute_75: "f32[160, 640]" = torch.ops.aten.permute.default(arg193_1, [1, 0]);  arg193_1 = None
        mm_default_10: "f32[196, 640]" = torch.ops.aten.mm.default(view_97, permute_75);  view_97 = permute_75 = None
        add_tensor_10: "f32[196, 640]" = torch.ops.aten.add.Tensor(arg194_1, mm_default_10);  arg194_1 = mm_default_10 = None
        view_98: "f32[1, 196, 640]" = torch.ops.aten.reshape.default(add_tensor_10, [1, 196, 640]);  add_tensor_10 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:207 in forward, code: x = self.act(x)
        mul_121: "f32[1, 196, 640]" = torch.ops.aten.mul.Tensor(view_98, 0.5)
        mul_122: "f32[1, 196, 640]" = torch.ops.aten.mul.Tensor(view_98, 0.7071067811865476);  view_98 = None
        erf_17: "f32[1, 196, 640]" = torch.ops.aten.erf.default(mul_122);  mul_122 = None
        add_102: "f32[1, 196, 640]" = torch.ops.aten.add.Tensor(erf_17, 1);  erf_17 = None
        mul_123: "f32[1, 196, 640]" = torch.ops.aten.mul.Tensor(mul_121, add_102);  mul_121 = add_102 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:209 in forward, code: x = self.fc2(x)
        view_99: "f32[196, 640]" = torch.ops.aten.reshape.default(mul_123, [196, 640]);  mul_123 = None
        permute_76: "f32[640, 160]" = torch.ops.aten.permute.default(arg195_1, [1, 0]);  arg195_1 = None
        mm_default_9: "f32[196, 160]" = torch.ops.aten.mm.default(view_99, permute_76);  view_99 = permute_76 = None
        add_tensor_9: "f32[196, 160]" = torch.ops.aten.add.Tensor(arg196_1, mm_default_9);  arg196_1 = mm_default_9 = None
        view_100: "f32[1, 196, 160]" = torch.ops.aten.reshape.default(add_tensor_9, [1, 196, 160]);  add_tensor_9 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:426 in forward, code: x = x + self.drop_path2(self.mlp(x))
        add_103: "f32[1, 196, 160]" = torch.ops.aten.add.Tensor(permute_74, view_100);  permute_74 = view_100 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:427 in forward, code: return x.view(B, H, W, C)
        view_101: "f32[1, 14, 14, 160]" = torch.ops.aten.reshape.default(add_103, [1, 14, 14, 160]);  add_103 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:395 in forward, code: x = x.reshape(B, L, C)
        view_102: "f32[1, 196, 160]" = torch.ops.aten.reshape.default(view_101, [1, 196, 160])

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:280 in forward, code: x = self.norm(x)
        clone_16: "f32[1, 196, 160]" = torch.ops.aten.clone.default(view_102, memory_format = torch.contiguous_format);  view_102 = None
        var_mean_14 = torch.ops.aten.var_mean.correction(clone_16, [2], correction = 0, keepdim = True)
        getitem_77: "f32[1, 196, 1]" = var_mean_14[0]
        getitem_78: "f32[1, 196, 1]" = var_mean_14[1];  var_mean_14 = None
        sub_35: "f32[1, 196, 160]" = torch.ops.aten.sub.Tensor(clone_16, getitem_78);  clone_16 = getitem_78 = None
        add_104: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_77, 1e-05);  getitem_77 = None
        rsqrt_35: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_104);  add_104 = None
        mul_124: "f32[1, 196, 160]" = torch.ops.aten.mul.Tensor(sub_35, rsqrt_35);  sub_35 = rsqrt_35 = None
        mul_125: "f32[1, 196, 160]" = torch.ops.aten.mul.Tensor(mul_124, arg198_1);  mul_124 = arg198_1 = None
        add_105: "f32[1, 196, 160]" = torch.ops.aten.add.Tensor(mul_125, arg199_1);  mul_125 = arg199_1 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:281 in forward, code: qkv = self.qkv(x)
        view_103: "f32[196, 160]" = torch.ops.aten.reshape.default(add_105, [196, 160]);  add_105 = None
        permute_77: "f32[160, 480]" = torch.ops.aten.permute.default(arg200_1, [1, 0]);  arg200_1 = None
        addmm_28: "f32[196, 480]" = torch.ops.aten.addmm.default(arg201_1, view_103, permute_77);  arg201_1 = view_103 = permute_77 = None
        view_104: "f32[1, 196, 480]" = torch.ops.aten.reshape.default(addmm_28, [1, 196, 480]);  addmm_28 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:283 in forward, code: q, k, v = qkv.view(B, N, self.num_heads, -1).split([self.key_dim, self.key_dim, self.val_dim], dim=3)
        view_105: "f32[1, 196, 5, 96]" = torch.ops.aten.reshape.default(view_104, [1, 196, 5, -1]);  view_104 = None
        split_with_sizes_7 = torch.ops.aten.split_with_sizes.default(view_105, [32, 32, 32], 3);  view_105 = None
        getitem_79: "f32[1, 196, 5, 32]" = split_with_sizes_7[0]
        getitem_80: "f32[1, 196, 5, 32]" = split_with_sizes_7[1]
        getitem_81: "f32[1, 196, 5, 32]" = split_with_sizes_7[2];  split_with_sizes_7 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:285 in forward, code: q = q.permute(0, 2, 1, 3)
        permute_78: "f32[1, 5, 196, 32]" = torch.ops.aten.permute.default(getitem_79, [0, 2, 1, 3]);  getitem_79 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:286 in forward, code: k = k.permute(0, 2, 1, 3)
        permute_79: "f32[1, 5, 196, 32]" = torch.ops.aten.permute.default(getitem_80, [0, 2, 1, 3]);  getitem_80 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:287 in forward, code: v = v.permute(0, 2, 1, 3)
        permute_80: "f32[1, 5, 196, 32]" = torch.ops.aten.permute.default(getitem_81, [0, 2, 1, 3]);  getitem_81 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:290 in forward, code: x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        constant_pad_nd_7: "f32[5, 196, 200]" = torch.ops.aten.constant_pad_nd.default(arg197_1, [0, 4], 0.0);  arg197_1 = None
        slice_8: "f32[5, 196, 196]" = torch.ops.aten.slice.Tensor(constant_pad_nd_7, -1, 0, 196);  constant_pad_nd_7 = None
        expand_7: "f32[1, 5, 196, 196]" = torch.ops.aten.expand.default(slice_8, [1, 5, 196, 196]);  slice_8 = None
        _scaled_dot_product_efficient_attention_7 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_78, permute_79, permute_80, expand_7, False);  permute_78 = permute_79 = permute_80 = expand_7 = None
        getitem_82: "f32[1, 5, 196, 32]" = _scaled_dot_product_efficient_attention_7[0];  _scaled_dot_product_efficient_attention_7 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:297 in forward, code: x = x.transpose(1, 2).reshape(B, N, self.out_dim)
        permute_81: "f32[1, 196, 5, 32]" = torch.ops.aten.permute.default(getitem_82, [0, 2, 1, 3]);  getitem_82 = None
        view_106: "f32[1, 196, 160]" = torch.ops.aten.reshape.default(permute_81, [1, 196, 160]);  permute_81 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:298 in forward, code: x = self.proj(x)
        view_107: "f32[196, 160]" = torch.ops.aten.reshape.default(view_106, [196, 160]);  view_106 = None
        permute_82: "f32[160, 160]" = torch.ops.aten.permute.default(arg202_1, [1, 0]);  arg202_1 = None
        mm_default_8: "f32[196, 160]" = torch.ops.aten.mm.default(view_107, permute_82);  view_107 = permute_82 = None
        add_tensor_8: "f32[196, 160]" = torch.ops.aten.add.Tensor(arg203_1, mm_default_8);  arg203_1 = mm_default_8 = None
        view_108: "f32[1, 196, 160]" = torch.ops.aten.reshape.default(add_tensor_8, [1, 196, 160]);  add_tensor_8 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:397 in forward, code: x = x.view(B, H, W, C)
        view_109: "f32[1, 14, 14, 160]" = torch.ops.aten.reshape.default(view_108, [1, 14, 14, 160]);  view_108 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:420 in forward, code: x = shortcut + self.drop_path1(x)
        add_106: "f32[1, 14, 14, 160]" = torch.ops.aten.add.Tensor(view_101, view_109);  view_101 = view_109 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:422 in forward, code: x = x.permute(0, 3, 1, 2)
        permute_83: "f32[1, 160, 14, 14]" = torch.ops.aten.permute.default(add_106, [0, 3, 1, 2]);  add_106 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:423 in forward, code: x = self.local_conv(x)
        convolution_21: "f32[1, 160, 14, 14]" = torch.ops.aten.convolution.default(permute_83, arg204_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 160);  permute_83 = arg204_1 = None
        unsqueeze_168: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg205_1, -1);  arg205_1 = None
        unsqueeze_169: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_168, -1);  unsqueeze_168 = None
        sub_36: "f32[1, 160, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_21, unsqueeze_169);  convolution_21 = unsqueeze_169 = None
        add_107: "f32[160]" = torch.ops.aten.add.Tensor(arg206_1, 1e-05);  arg206_1 = None
        rsqrt_36: "f32[160]" = torch.ops.aten.rsqrt.default(add_107);  add_107 = None
        unsqueeze_170: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_36, -1);  rsqrt_36 = None
        unsqueeze_171: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_170, -1);  unsqueeze_170 = None
        mul_126: "f32[1, 160, 14, 14]" = torch.ops.aten.mul.Tensor(sub_36, unsqueeze_171);  sub_36 = unsqueeze_171 = None
        unsqueeze_172: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg207_1, -1);  arg207_1 = None
        unsqueeze_173: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_172, -1);  unsqueeze_172 = None
        mul_127: "f32[1, 160, 14, 14]" = torch.ops.aten.mul.Tensor(mul_126, unsqueeze_173);  mul_126 = unsqueeze_173 = None
        unsqueeze_174: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg208_1, -1);  arg208_1 = None
        unsqueeze_175: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_174, -1);  unsqueeze_174 = None
        add_108: "f32[1, 160, 14, 14]" = torch.ops.aten.add.Tensor(mul_127, unsqueeze_175);  mul_127 = unsqueeze_175 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:424 in forward, code: x = x.reshape(B, C, L).transpose(1, 2)
        view_110: "f32[1, 160, 196]" = torch.ops.aten.reshape.default(add_108, [1, 160, 196]);  add_108 = None
        permute_84: "f32[1, 196, 160]" = torch.ops.aten.permute.default(view_110, [0, 2, 1]);  view_110 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:205 in forward, code: x = self.norm(x)
        clone_17: "f32[1, 196, 160]" = torch.ops.aten.clone.default(permute_84, memory_format = torch.contiguous_format)
        var_mean_15 = torch.ops.aten.var_mean.correction(clone_17, [2], correction = 0, keepdim = True)
        getitem_86: "f32[1, 196, 1]" = var_mean_15[0]
        getitem_87: "f32[1, 196, 1]" = var_mean_15[1];  var_mean_15 = None
        sub_37: "f32[1, 196, 160]" = torch.ops.aten.sub.Tensor(clone_17, getitem_87);  clone_17 = getitem_87 = None
        add_109: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_86, 1e-05);  getitem_86 = None
        rsqrt_37: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_109);  add_109 = None
        mul_128: "f32[1, 196, 160]" = torch.ops.aten.mul.Tensor(sub_37, rsqrt_37);  sub_37 = rsqrt_37 = None
        mul_129: "f32[1, 196, 160]" = torch.ops.aten.mul.Tensor(mul_128, arg209_1);  mul_128 = arg209_1 = None
        add_110: "f32[1, 196, 160]" = torch.ops.aten.add.Tensor(mul_129, arg210_1);  mul_129 = arg210_1 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:206 in forward, code: x = self.fc1(x)
        view_111: "f32[196, 160]" = torch.ops.aten.reshape.default(add_110, [196, 160]);  add_110 = None
        permute_85: "f32[160, 640]" = torch.ops.aten.permute.default(arg211_1, [1, 0]);  arg211_1 = None
        mm_default_7: "f32[196, 640]" = torch.ops.aten.mm.default(view_111, permute_85);  view_111 = permute_85 = None
        add_tensor_7: "f32[196, 640]" = torch.ops.aten.add.Tensor(arg212_1, mm_default_7);  arg212_1 = mm_default_7 = None
        view_112: "f32[1, 196, 640]" = torch.ops.aten.reshape.default(add_tensor_7, [1, 196, 640]);  add_tensor_7 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:207 in forward, code: x = self.act(x)
        mul_130: "f32[1, 196, 640]" = torch.ops.aten.mul.Tensor(view_112, 0.5)
        mul_131: "f32[1, 196, 640]" = torch.ops.aten.mul.Tensor(view_112, 0.7071067811865476);  view_112 = None
        erf_18: "f32[1, 196, 640]" = torch.ops.aten.erf.default(mul_131);  mul_131 = None
        add_111: "f32[1, 196, 640]" = torch.ops.aten.add.Tensor(erf_18, 1);  erf_18 = None
        mul_132: "f32[1, 196, 640]" = torch.ops.aten.mul.Tensor(mul_130, add_111);  mul_130 = add_111 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:209 in forward, code: x = self.fc2(x)
        view_113: "f32[196, 640]" = torch.ops.aten.reshape.default(mul_132, [196, 640]);  mul_132 = None
        permute_86: "f32[640, 160]" = torch.ops.aten.permute.default(arg213_1, [1, 0]);  arg213_1 = None
        mm_default_6: "f32[196, 160]" = torch.ops.aten.mm.default(view_113, permute_86);  view_113 = permute_86 = None
        add_tensor_6: "f32[196, 160]" = torch.ops.aten.add.Tensor(arg214_1, mm_default_6);  arg214_1 = mm_default_6 = None
        view_114: "f32[1, 196, 160]" = torch.ops.aten.reshape.default(add_tensor_6, [1, 196, 160]);  add_tensor_6 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:426 in forward, code: x = x + self.drop_path2(self.mlp(x))
        add_112: "f32[1, 196, 160]" = torch.ops.aten.add.Tensor(permute_84, view_114);  permute_84 = view_114 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:427 in forward, code: return x.view(B, H, W, C)
        view_115: "f32[1, 14, 14, 160]" = torch.ops.aten.reshape.default(add_112, [1, 14, 14, 160]);  add_112 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:506 in forward, code: x = x.permute(0, 3, 1, 2)  # BHWC -> BCHW
        permute_87: "f32[1, 160, 14, 14]" = torch.ops.aten.permute.default(view_115, [0, 3, 1, 2]);  view_115 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:141 in forward, code: x = self.conv1(x)
        convolution_22: "f32[1, 320, 14, 14]" = torch.ops.aten.convolution.default(permute_87, arg215_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  permute_87 = arg215_1 = None
        unsqueeze_176: "f32[320, 1]" = torch.ops.aten.unsqueeze.default(arg216_1, -1);  arg216_1 = None
        unsqueeze_177: "f32[320, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_176, -1);  unsqueeze_176 = None
        sub_38: "f32[1, 320, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_22, unsqueeze_177);  convolution_22 = unsqueeze_177 = None
        add_113: "f32[320]" = torch.ops.aten.add.Tensor(arg217_1, 1e-05);  arg217_1 = None
        rsqrt_38: "f32[320]" = torch.ops.aten.rsqrt.default(add_113);  add_113 = None
        unsqueeze_178: "f32[320, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_38, -1);  rsqrt_38 = None
        unsqueeze_179: "f32[320, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_178, -1);  unsqueeze_178 = None
        mul_133: "f32[1, 320, 14, 14]" = torch.ops.aten.mul.Tensor(sub_38, unsqueeze_179);  sub_38 = unsqueeze_179 = None
        unsqueeze_180: "f32[320, 1]" = torch.ops.aten.unsqueeze.default(arg218_1, -1);  arg218_1 = None
        unsqueeze_181: "f32[320, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_180, -1);  unsqueeze_180 = None
        mul_134: "f32[1, 320, 14, 14]" = torch.ops.aten.mul.Tensor(mul_133, unsqueeze_181);  mul_133 = unsqueeze_181 = None
        unsqueeze_182: "f32[320, 1]" = torch.ops.aten.unsqueeze.default(arg219_1, -1);  arg219_1 = None
        unsqueeze_183: "f32[320, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_182, -1);  unsqueeze_182 = None
        add_114: "f32[1, 320, 14, 14]" = torch.ops.aten.add.Tensor(mul_134, unsqueeze_183);  mul_134 = unsqueeze_183 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:142 in forward, code: x = self.act1(x)
        mul_135: "f32[1, 320, 14, 14]" = torch.ops.aten.mul.Tensor(add_114, 0.5)
        mul_136: "f32[1, 320, 14, 14]" = torch.ops.aten.mul.Tensor(add_114, 0.7071067811865476);  add_114 = None
        erf_19: "f32[1, 320, 14, 14]" = torch.ops.aten.erf.default(mul_136);  mul_136 = None
        add_115: "f32[1, 320, 14, 14]" = torch.ops.aten.add.Tensor(erf_19, 1);  erf_19 = None
        mul_137: "f32[1, 320, 14, 14]" = torch.ops.aten.mul.Tensor(mul_135, add_115);  mul_135 = add_115 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:143 in forward, code: x = self.conv2(x)
        convolution_23: "f32[1, 320, 7, 7]" = torch.ops.aten.convolution.default(mul_137, arg220_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 320);  mul_137 = arg220_1 = None
        unsqueeze_184: "f32[320, 1]" = torch.ops.aten.unsqueeze.default(arg221_1, -1);  arg221_1 = None
        unsqueeze_185: "f32[320, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_184, -1);  unsqueeze_184 = None
        sub_39: "f32[1, 320, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_23, unsqueeze_185);  convolution_23 = unsqueeze_185 = None
        add_116: "f32[320]" = torch.ops.aten.add.Tensor(arg222_1, 1e-05);  arg222_1 = None
        rsqrt_39: "f32[320]" = torch.ops.aten.rsqrt.default(add_116);  add_116 = None
        unsqueeze_186: "f32[320, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_39, -1);  rsqrt_39 = None
        unsqueeze_187: "f32[320, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_186, -1);  unsqueeze_186 = None
        mul_138: "f32[1, 320, 7, 7]" = torch.ops.aten.mul.Tensor(sub_39, unsqueeze_187);  sub_39 = unsqueeze_187 = None
        unsqueeze_188: "f32[320, 1]" = torch.ops.aten.unsqueeze.default(arg223_1, -1);  arg223_1 = None
        unsqueeze_189: "f32[320, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_188, -1);  unsqueeze_188 = None
        mul_139: "f32[1, 320, 7, 7]" = torch.ops.aten.mul.Tensor(mul_138, unsqueeze_189);  mul_138 = unsqueeze_189 = None
        unsqueeze_190: "f32[320, 1]" = torch.ops.aten.unsqueeze.default(arg224_1, -1);  arg224_1 = None
        unsqueeze_191: "f32[320, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_190, -1);  unsqueeze_190 = None
        add_117: "f32[1, 320, 7, 7]" = torch.ops.aten.add.Tensor(mul_139, unsqueeze_191);  mul_139 = unsqueeze_191 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:144 in forward, code: x = self.act2(x)
        mul_140: "f32[1, 320, 7, 7]" = torch.ops.aten.mul.Tensor(add_117, 0.5)
        mul_141: "f32[1, 320, 7, 7]" = torch.ops.aten.mul.Tensor(add_117, 0.7071067811865476);  add_117 = None
        erf_20: "f32[1, 320, 7, 7]" = torch.ops.aten.erf.default(mul_141);  mul_141 = None
        add_118: "f32[1, 320, 7, 7]" = torch.ops.aten.add.Tensor(erf_20, 1);  erf_20 = None
        mul_142: "f32[1, 320, 7, 7]" = torch.ops.aten.mul.Tensor(mul_140, add_118);  mul_140 = add_118 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:145 in forward, code: x = self.conv3(x)
        convolution_24: "f32[1, 320, 7, 7]" = torch.ops.aten.convolution.default(mul_142, arg225_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_142 = arg225_1 = None
        unsqueeze_192: "f32[320, 1]" = torch.ops.aten.unsqueeze.default(arg226_1, -1);  arg226_1 = None
        unsqueeze_193: "f32[320, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_192, -1);  unsqueeze_192 = None
        sub_40: "f32[1, 320, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_24, unsqueeze_193);  convolution_24 = unsqueeze_193 = None
        add_119: "f32[320]" = torch.ops.aten.add.Tensor(arg227_1, 1e-05);  arg227_1 = None
        rsqrt_40: "f32[320]" = torch.ops.aten.rsqrt.default(add_119);  add_119 = None
        unsqueeze_194: "f32[320, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_40, -1);  rsqrt_40 = None
        unsqueeze_195: "f32[320, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_194, -1);  unsqueeze_194 = None
        mul_143: "f32[1, 320, 7, 7]" = torch.ops.aten.mul.Tensor(sub_40, unsqueeze_195);  sub_40 = unsqueeze_195 = None
        unsqueeze_196: "f32[320, 1]" = torch.ops.aten.unsqueeze.default(arg228_1, -1);  arg228_1 = None
        unsqueeze_197: "f32[320, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_196, -1);  unsqueeze_196 = None
        mul_144: "f32[1, 320, 7, 7]" = torch.ops.aten.mul.Tensor(mul_143, unsqueeze_197);  mul_143 = unsqueeze_197 = None
        unsqueeze_198: "f32[320, 1]" = torch.ops.aten.unsqueeze.default(arg229_1, -1);  arg229_1 = None
        unsqueeze_199: "f32[320, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_198, -1);  unsqueeze_198 = None
        add_120: "f32[1, 320, 7, 7]" = torch.ops.aten.add.Tensor(mul_144, unsqueeze_199);  mul_144 = unsqueeze_199 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:504 in forward, code: x = x.permute(0, 2, 3, 1)  # BCHW -> BHWC
        permute_88: "f32[1, 7, 7, 320]" = torch.ops.aten.permute.default(add_120, [0, 2, 3, 1]);  add_120 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:395 in forward, code: x = x.reshape(B, L, C)
        view_116: "f32[1, 49, 320]" = torch.ops.aten.reshape.default(permute_88, [1, 49, 320])

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:280 in forward, code: x = self.norm(x)
        clone_18: "f32[1, 49, 320]" = torch.ops.aten.clone.default(view_116, memory_format = torch.contiguous_format);  view_116 = None
        var_mean_16 = torch.ops.aten.var_mean.correction(clone_18, [2], correction = 0, keepdim = True)
        getitem_88: "f32[1, 49, 1]" = var_mean_16[0]
        getitem_89: "f32[1, 49, 1]" = var_mean_16[1];  var_mean_16 = None
        sub_41: "f32[1, 49, 320]" = torch.ops.aten.sub.Tensor(clone_18, getitem_89);  clone_18 = getitem_89 = None
        add_121: "f32[1, 49, 1]" = torch.ops.aten.add.Tensor(getitem_88, 1e-05);  getitem_88 = None
        rsqrt_41: "f32[1, 49, 1]" = torch.ops.aten.rsqrt.default(add_121);  add_121 = None
        mul_145: "f32[1, 49, 320]" = torch.ops.aten.mul.Tensor(sub_41, rsqrt_41);  sub_41 = rsqrt_41 = None
        mul_146: "f32[1, 49, 320]" = torch.ops.aten.mul.Tensor(mul_145, arg231_1);  mul_145 = arg231_1 = None
        add_122: "f32[1, 49, 320]" = torch.ops.aten.add.Tensor(mul_146, arg232_1);  mul_146 = arg232_1 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:281 in forward, code: qkv = self.qkv(x)
        view_117: "f32[49, 320]" = torch.ops.aten.reshape.default(add_122, [49, 320]);  add_122 = None
        permute_89: "f32[320, 960]" = torch.ops.aten.permute.default(arg233_1, [1, 0]);  arg233_1 = None
        addmm_32: "f32[49, 960]" = torch.ops.aten.addmm.default(arg234_1, view_117, permute_89);  arg234_1 = view_117 = permute_89 = None
        view_118: "f32[1, 49, 960]" = torch.ops.aten.reshape.default(addmm_32, [1, 49, 960]);  addmm_32 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:283 in forward, code: q, k, v = qkv.view(B, N, self.num_heads, -1).split([self.key_dim, self.key_dim, self.val_dim], dim=3)
        view_119: "f32[1, 49, 10, 96]" = torch.ops.aten.reshape.default(view_118, [1, 49, 10, -1]);  view_118 = None
        split_with_sizes_8 = torch.ops.aten.split_with_sizes.default(view_119, [32, 32, 32], 3);  view_119 = None
        getitem_90: "f32[1, 49, 10, 32]" = split_with_sizes_8[0]
        getitem_91: "f32[1, 49, 10, 32]" = split_with_sizes_8[1]
        getitem_92: "f32[1, 49, 10, 32]" = split_with_sizes_8[2];  split_with_sizes_8 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:285 in forward, code: q = q.permute(0, 2, 1, 3)
        permute_90: "f32[1, 10, 49, 32]" = torch.ops.aten.permute.default(getitem_90, [0, 2, 1, 3]);  getitem_90 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:286 in forward, code: k = k.permute(0, 2, 1, 3)
        permute_91: "f32[1, 10, 49, 32]" = torch.ops.aten.permute.default(getitem_91, [0, 2, 1, 3]);  getitem_91 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:287 in forward, code: v = v.permute(0, 2, 1, 3)
        permute_92: "f32[1, 10, 49, 32]" = torch.ops.aten.permute.default(getitem_92, [0, 2, 1, 3]);  getitem_92 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:290 in forward, code: x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        constant_pad_nd_8: "f32[10, 49, 56]" = torch.ops.aten.constant_pad_nd.default(arg230_1, [0, 7], 0.0);  arg230_1 = None
        slice_9: "f32[10, 49, 49]" = torch.ops.aten.slice.Tensor(constant_pad_nd_8, -1, 0, 49);  constant_pad_nd_8 = None
        expand_8: "f32[1, 10, 49, 49]" = torch.ops.aten.expand.default(slice_9, [1, 10, 49, 49]);  slice_9 = None
        _scaled_dot_product_efficient_attention_8 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_90, permute_91, permute_92, expand_8, False);  permute_90 = permute_91 = permute_92 = expand_8 = None
        getitem_93: "f32[1, 10, 49, 32]" = _scaled_dot_product_efficient_attention_8[0];  _scaled_dot_product_efficient_attention_8 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:297 in forward, code: x = x.transpose(1, 2).reshape(B, N, self.out_dim)
        permute_93: "f32[1, 49, 10, 32]" = torch.ops.aten.permute.default(getitem_93, [0, 2, 1, 3]);  getitem_93 = None
        view_120: "f32[1, 49, 320]" = torch.ops.aten.reshape.default(permute_93, [1, 49, 320]);  permute_93 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:298 in forward, code: x = self.proj(x)
        view_121: "f32[49, 320]" = torch.ops.aten.reshape.default(view_120, [49, 320]);  view_120 = None
        permute_94: "f32[320, 320]" = torch.ops.aten.permute.default(arg235_1, [1, 0]);  arg235_1 = None
        mm_default_5: "f32[49, 320]" = torch.ops.aten.mm.default(view_121, permute_94);  view_121 = permute_94 = None
        add_tensor_5: "f32[49, 320]" = torch.ops.aten.add.Tensor(arg236_1, mm_default_5);  arg236_1 = mm_default_5 = None
        view_122: "f32[1, 49, 320]" = torch.ops.aten.reshape.default(add_tensor_5, [1, 49, 320]);  add_tensor_5 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:397 in forward, code: x = x.view(B, H, W, C)
        view_123: "f32[1, 7, 7, 320]" = torch.ops.aten.reshape.default(view_122, [1, 7, 7, 320]);  view_122 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:420 in forward, code: x = shortcut + self.drop_path1(x)
        add_123: "f32[1, 7, 7, 320]" = torch.ops.aten.add.Tensor(permute_88, view_123);  permute_88 = view_123 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:422 in forward, code: x = x.permute(0, 3, 1, 2)
        permute_95: "f32[1, 320, 7, 7]" = torch.ops.aten.permute.default(add_123, [0, 3, 1, 2]);  add_123 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:423 in forward, code: x = self.local_conv(x)
        convolution_25: "f32[1, 320, 7, 7]" = torch.ops.aten.convolution.default(permute_95, arg237_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 320);  permute_95 = arg237_1 = None
        unsqueeze_200: "f32[320, 1]" = torch.ops.aten.unsqueeze.default(arg238_1, -1);  arg238_1 = None
        unsqueeze_201: "f32[320, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_200, -1);  unsqueeze_200 = None
        sub_42: "f32[1, 320, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_25, unsqueeze_201);  convolution_25 = unsqueeze_201 = None
        add_124: "f32[320]" = torch.ops.aten.add.Tensor(arg239_1, 1e-05);  arg239_1 = None
        rsqrt_42: "f32[320]" = torch.ops.aten.rsqrt.default(add_124);  add_124 = None
        unsqueeze_202: "f32[320, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_42, -1);  rsqrt_42 = None
        unsqueeze_203: "f32[320, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_202, -1);  unsqueeze_202 = None
        mul_147: "f32[1, 320, 7, 7]" = torch.ops.aten.mul.Tensor(sub_42, unsqueeze_203);  sub_42 = unsqueeze_203 = None
        unsqueeze_204: "f32[320, 1]" = torch.ops.aten.unsqueeze.default(arg240_1, -1);  arg240_1 = None
        unsqueeze_205: "f32[320, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_204, -1);  unsqueeze_204 = None
        mul_148: "f32[1, 320, 7, 7]" = torch.ops.aten.mul.Tensor(mul_147, unsqueeze_205);  mul_147 = unsqueeze_205 = None
        unsqueeze_206: "f32[320, 1]" = torch.ops.aten.unsqueeze.default(arg241_1, -1);  arg241_1 = None
        unsqueeze_207: "f32[320, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_206, -1);  unsqueeze_206 = None
        add_125: "f32[1, 320, 7, 7]" = torch.ops.aten.add.Tensor(mul_148, unsqueeze_207);  mul_148 = unsqueeze_207 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:424 in forward, code: x = x.reshape(B, C, L).transpose(1, 2)
        view_124: "f32[1, 320, 49]" = torch.ops.aten.reshape.default(add_125, [1, 320, 49]);  add_125 = None
        permute_96: "f32[1, 49, 320]" = torch.ops.aten.permute.default(view_124, [0, 2, 1]);  view_124 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:205 in forward, code: x = self.norm(x)
        clone_19: "f32[1, 49, 320]" = torch.ops.aten.clone.default(permute_96, memory_format = torch.contiguous_format)
        var_mean_17 = torch.ops.aten.var_mean.correction(clone_19, [2], correction = 0, keepdim = True)
        getitem_97: "f32[1, 49, 1]" = var_mean_17[0]
        getitem_98: "f32[1, 49, 1]" = var_mean_17[1];  var_mean_17 = None
        sub_43: "f32[1, 49, 320]" = torch.ops.aten.sub.Tensor(clone_19, getitem_98);  clone_19 = getitem_98 = None
        add_126: "f32[1, 49, 1]" = torch.ops.aten.add.Tensor(getitem_97, 1e-05);  getitem_97 = None
        rsqrt_43: "f32[1, 49, 1]" = torch.ops.aten.rsqrt.default(add_126);  add_126 = None
        mul_149: "f32[1, 49, 320]" = torch.ops.aten.mul.Tensor(sub_43, rsqrt_43);  sub_43 = rsqrt_43 = None
        mul_150: "f32[1, 49, 320]" = torch.ops.aten.mul.Tensor(mul_149, arg242_1);  mul_149 = arg242_1 = None
        add_127: "f32[1, 49, 320]" = torch.ops.aten.add.Tensor(mul_150, arg243_1);  mul_150 = arg243_1 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:206 in forward, code: x = self.fc1(x)
        view_125: "f32[49, 320]" = torch.ops.aten.reshape.default(add_127, [49, 320]);  add_127 = None
        permute_97: "f32[320, 1280]" = torch.ops.aten.permute.default(arg244_1, [1, 0]);  arg244_1 = None
        mm_default_4: "f32[49, 1280]" = torch.ops.aten.mm.default(view_125, permute_97);  view_125 = permute_97 = None
        add_tensor_4: "f32[49, 1280]" = torch.ops.aten.add.Tensor(arg245_1, mm_default_4);  arg245_1 = mm_default_4 = None
        view_126: "f32[1, 49, 1280]" = torch.ops.aten.reshape.default(add_tensor_4, [1, 49, 1280]);  add_tensor_4 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:207 in forward, code: x = self.act(x)
        mul_151: "f32[1, 49, 1280]" = torch.ops.aten.mul.Tensor(view_126, 0.5)
        mul_152: "f32[1, 49, 1280]" = torch.ops.aten.mul.Tensor(view_126, 0.7071067811865476);  view_126 = None
        erf_21: "f32[1, 49, 1280]" = torch.ops.aten.erf.default(mul_152);  mul_152 = None
        add_128: "f32[1, 49, 1280]" = torch.ops.aten.add.Tensor(erf_21, 1);  erf_21 = None
        mul_153: "f32[1, 49, 1280]" = torch.ops.aten.mul.Tensor(mul_151, add_128);  mul_151 = add_128 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:209 in forward, code: x = self.fc2(x)
        view_127: "f32[49, 1280]" = torch.ops.aten.reshape.default(mul_153, [49, 1280]);  mul_153 = None
        permute_98: "f32[1280, 320]" = torch.ops.aten.permute.default(arg246_1, [1, 0]);  arg246_1 = None
        mm_default_3: "f32[49, 320]" = torch.ops.aten.mm.default(view_127, permute_98);  view_127 = permute_98 = None
        add_tensor_3: "f32[49, 320]" = torch.ops.aten.add.Tensor(arg247_1, mm_default_3);  arg247_1 = mm_default_3 = None
        view_128: "f32[1, 49, 320]" = torch.ops.aten.reshape.default(add_tensor_3, [1, 49, 320]);  add_tensor_3 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:426 in forward, code: x = x + self.drop_path2(self.mlp(x))
        add_129: "f32[1, 49, 320]" = torch.ops.aten.add.Tensor(permute_96, view_128);  permute_96 = view_128 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:427 in forward, code: return x.view(B, H, W, C)
        view_129: "f32[1, 7, 7, 320]" = torch.ops.aten.reshape.default(add_129, [1, 7, 7, 320]);  add_129 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:395 in forward, code: x = x.reshape(B, L, C)
        view_130: "f32[1, 49, 320]" = torch.ops.aten.reshape.default(view_129, [1, 49, 320])

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:280 in forward, code: x = self.norm(x)
        clone_20: "f32[1, 49, 320]" = torch.ops.aten.clone.default(view_130, memory_format = torch.contiguous_format);  view_130 = None
        var_mean_18 = torch.ops.aten.var_mean.correction(clone_20, [2], correction = 0, keepdim = True)
        getitem_99: "f32[1, 49, 1]" = var_mean_18[0]
        getitem_100: "f32[1, 49, 1]" = var_mean_18[1];  var_mean_18 = None
        sub_44: "f32[1, 49, 320]" = torch.ops.aten.sub.Tensor(clone_20, getitem_100);  clone_20 = getitem_100 = None
        add_130: "f32[1, 49, 1]" = torch.ops.aten.add.Tensor(getitem_99, 1e-05);  getitem_99 = None
        rsqrt_44: "f32[1, 49, 1]" = torch.ops.aten.rsqrt.default(add_130);  add_130 = None
        mul_154: "f32[1, 49, 320]" = torch.ops.aten.mul.Tensor(sub_44, rsqrt_44);  sub_44 = rsqrt_44 = None
        mul_155: "f32[1, 49, 320]" = torch.ops.aten.mul.Tensor(mul_154, arg249_1);  mul_154 = arg249_1 = None
        add_131: "f32[1, 49, 320]" = torch.ops.aten.add.Tensor(mul_155, arg250_1);  mul_155 = arg250_1 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:281 in forward, code: qkv = self.qkv(x)
        view_131: "f32[49, 320]" = torch.ops.aten.reshape.default(add_131, [49, 320]);  add_131 = None
        permute_99: "f32[320, 960]" = torch.ops.aten.permute.default(arg251_1, [1, 0]);  arg251_1 = None
        addmm_36: "f32[49, 960]" = torch.ops.aten.addmm.default(arg252_1, view_131, permute_99);  arg252_1 = view_131 = permute_99 = None
        view_132: "f32[1, 49, 960]" = torch.ops.aten.reshape.default(addmm_36, [1, 49, 960]);  addmm_36 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:283 in forward, code: q, k, v = qkv.view(B, N, self.num_heads, -1).split([self.key_dim, self.key_dim, self.val_dim], dim=3)
        view_133: "f32[1, 49, 10, 96]" = torch.ops.aten.reshape.default(view_132, [1, 49, 10, -1]);  view_132 = None
        split_with_sizes_9 = torch.ops.aten.split_with_sizes.default(view_133, [32, 32, 32], 3);  view_133 = None
        getitem_101: "f32[1, 49, 10, 32]" = split_with_sizes_9[0]
        getitem_102: "f32[1, 49, 10, 32]" = split_with_sizes_9[1]
        getitem_103: "f32[1, 49, 10, 32]" = split_with_sizes_9[2];  split_with_sizes_9 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:285 in forward, code: q = q.permute(0, 2, 1, 3)
        permute_100: "f32[1, 10, 49, 32]" = torch.ops.aten.permute.default(getitem_101, [0, 2, 1, 3]);  getitem_101 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:286 in forward, code: k = k.permute(0, 2, 1, 3)
        permute_101: "f32[1, 10, 49, 32]" = torch.ops.aten.permute.default(getitem_102, [0, 2, 1, 3]);  getitem_102 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:287 in forward, code: v = v.permute(0, 2, 1, 3)
        permute_102: "f32[1, 10, 49, 32]" = torch.ops.aten.permute.default(getitem_103, [0, 2, 1, 3]);  getitem_103 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:290 in forward, code: x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        constant_pad_nd_9: "f32[10, 49, 56]" = torch.ops.aten.constant_pad_nd.default(arg248_1, [0, 7], 0.0);  arg248_1 = None
        slice_10: "f32[10, 49, 49]" = torch.ops.aten.slice.Tensor(constant_pad_nd_9, -1, 0, 49);  constant_pad_nd_9 = None
        expand_9: "f32[1, 10, 49, 49]" = torch.ops.aten.expand.default(slice_10, [1, 10, 49, 49]);  slice_10 = None
        _scaled_dot_product_efficient_attention_9 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_100, permute_101, permute_102, expand_9, False);  permute_100 = permute_101 = permute_102 = expand_9 = None
        getitem_104: "f32[1, 10, 49, 32]" = _scaled_dot_product_efficient_attention_9[0];  _scaled_dot_product_efficient_attention_9 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:297 in forward, code: x = x.transpose(1, 2).reshape(B, N, self.out_dim)
        permute_103: "f32[1, 49, 10, 32]" = torch.ops.aten.permute.default(getitem_104, [0, 2, 1, 3]);  getitem_104 = None
        view_134: "f32[1, 49, 320]" = torch.ops.aten.reshape.default(permute_103, [1, 49, 320]);  permute_103 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:298 in forward, code: x = self.proj(x)
        view_135: "f32[49, 320]" = torch.ops.aten.reshape.default(view_134, [49, 320]);  view_134 = None
        permute_104: "f32[320, 320]" = torch.ops.aten.permute.default(arg253_1, [1, 0]);  arg253_1 = None
        mm_default_2: "f32[49, 320]" = torch.ops.aten.mm.default(view_135, permute_104);  view_135 = permute_104 = None
        add_tensor_2: "f32[49, 320]" = torch.ops.aten.add.Tensor(arg254_1, mm_default_2);  arg254_1 = mm_default_2 = None
        view_136: "f32[1, 49, 320]" = torch.ops.aten.reshape.default(add_tensor_2, [1, 49, 320]);  add_tensor_2 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:397 in forward, code: x = x.view(B, H, W, C)
        view_137: "f32[1, 7, 7, 320]" = torch.ops.aten.reshape.default(view_136, [1, 7, 7, 320]);  view_136 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:420 in forward, code: x = shortcut + self.drop_path1(x)
        add_132: "f32[1, 7, 7, 320]" = torch.ops.aten.add.Tensor(view_129, view_137);  view_129 = view_137 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:422 in forward, code: x = x.permute(0, 3, 1, 2)
        permute_105: "f32[1, 320, 7, 7]" = torch.ops.aten.permute.default(add_132, [0, 3, 1, 2]);  add_132 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:423 in forward, code: x = self.local_conv(x)
        convolution_26: "f32[1, 320, 7, 7]" = torch.ops.aten.convolution.default(permute_105, arg255_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 320);  permute_105 = arg255_1 = None
        unsqueeze_208: "f32[320, 1]" = torch.ops.aten.unsqueeze.default(arg256_1, -1);  arg256_1 = None
        unsqueeze_209: "f32[320, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_208, -1);  unsqueeze_208 = None
        sub_45: "f32[1, 320, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_26, unsqueeze_209);  convolution_26 = unsqueeze_209 = None
        add_133: "f32[320]" = torch.ops.aten.add.Tensor(arg257_1, 1e-05);  arg257_1 = None
        rsqrt_45: "f32[320]" = torch.ops.aten.rsqrt.default(add_133);  add_133 = None
        unsqueeze_210: "f32[320, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_45, -1);  rsqrt_45 = None
        unsqueeze_211: "f32[320, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_210, -1);  unsqueeze_210 = None
        mul_156: "f32[1, 320, 7, 7]" = torch.ops.aten.mul.Tensor(sub_45, unsqueeze_211);  sub_45 = unsqueeze_211 = None
        unsqueeze_212: "f32[320, 1]" = torch.ops.aten.unsqueeze.default(arg258_1, -1);  arg258_1 = None
        unsqueeze_213: "f32[320, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_212, -1);  unsqueeze_212 = None
        mul_157: "f32[1, 320, 7, 7]" = torch.ops.aten.mul.Tensor(mul_156, unsqueeze_213);  mul_156 = unsqueeze_213 = None
        unsqueeze_214: "f32[320, 1]" = torch.ops.aten.unsqueeze.default(arg259_1, -1);  arg259_1 = None
        unsqueeze_215: "f32[320, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_214, -1);  unsqueeze_214 = None
        add_134: "f32[1, 320, 7, 7]" = torch.ops.aten.add.Tensor(mul_157, unsqueeze_215);  mul_157 = unsqueeze_215 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:424 in forward, code: x = x.reshape(B, C, L).transpose(1, 2)
        view_138: "f32[1, 320, 49]" = torch.ops.aten.reshape.default(add_134, [1, 320, 49]);  add_134 = None
        permute_106: "f32[1, 49, 320]" = torch.ops.aten.permute.default(view_138, [0, 2, 1]);  view_138 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:205 in forward, code: x = self.norm(x)
        clone_21: "f32[1, 49, 320]" = torch.ops.aten.clone.default(permute_106, memory_format = torch.contiguous_format)
        var_mean_19 = torch.ops.aten.var_mean.correction(clone_21, [2], correction = 0, keepdim = True)
        getitem_108: "f32[1, 49, 1]" = var_mean_19[0]
        getitem_109: "f32[1, 49, 1]" = var_mean_19[1];  var_mean_19 = None
        sub_46: "f32[1, 49, 320]" = torch.ops.aten.sub.Tensor(clone_21, getitem_109);  clone_21 = getitem_109 = None
        add_135: "f32[1, 49, 1]" = torch.ops.aten.add.Tensor(getitem_108, 1e-05);  getitem_108 = None
        rsqrt_46: "f32[1, 49, 1]" = torch.ops.aten.rsqrt.default(add_135);  add_135 = None
        mul_158: "f32[1, 49, 320]" = torch.ops.aten.mul.Tensor(sub_46, rsqrt_46);  sub_46 = rsqrt_46 = None
        mul_159: "f32[1, 49, 320]" = torch.ops.aten.mul.Tensor(mul_158, arg260_1);  mul_158 = arg260_1 = None
        add_136: "f32[1, 49, 320]" = torch.ops.aten.add.Tensor(mul_159, arg261_1);  mul_159 = arg261_1 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:206 in forward, code: x = self.fc1(x)
        view_139: "f32[49, 320]" = torch.ops.aten.reshape.default(add_136, [49, 320]);  add_136 = None
        permute_107: "f32[320, 1280]" = torch.ops.aten.permute.default(arg262_1, [1, 0]);  arg262_1 = None
        mm_default_1: "f32[49, 1280]" = torch.ops.aten.mm.default(view_139, permute_107);  view_139 = permute_107 = None
        add_tensor_1: "f32[49, 1280]" = torch.ops.aten.add.Tensor(arg263_1, mm_default_1);  arg263_1 = mm_default_1 = None
        view_140: "f32[1, 49, 1280]" = torch.ops.aten.reshape.default(add_tensor_1, [1, 49, 1280]);  add_tensor_1 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:207 in forward, code: x = self.act(x)
        mul_160: "f32[1, 49, 1280]" = torch.ops.aten.mul.Tensor(view_140, 0.5)
        mul_161: "f32[1, 49, 1280]" = torch.ops.aten.mul.Tensor(view_140, 0.7071067811865476);  view_140 = None
        erf_22: "f32[1, 49, 1280]" = torch.ops.aten.erf.default(mul_161);  mul_161 = None
        add_137: "f32[1, 49, 1280]" = torch.ops.aten.add.Tensor(erf_22, 1);  erf_22 = None
        mul_162: "f32[1, 49, 1280]" = torch.ops.aten.mul.Tensor(mul_160, add_137);  mul_160 = add_137 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:209 in forward, code: x = self.fc2(x)
        view_141: "f32[49, 1280]" = torch.ops.aten.reshape.default(mul_162, [49, 1280]);  mul_162 = None
        permute_108: "f32[1280, 320]" = torch.ops.aten.permute.default(arg264_1, [1, 0]);  arg264_1 = None
        mm_default: "f32[49, 320]" = torch.ops.aten.mm.default(view_141, permute_108);  view_141 = permute_108 = None
        add_tensor: "f32[49, 320]" = torch.ops.aten.add.Tensor(arg265_1, mm_default);  arg265_1 = mm_default = None
        view_142: "f32[1, 49, 320]" = torch.ops.aten.reshape.default(add_tensor, [1, 49, 320]);  add_tensor = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:426 in forward, code: x = x + self.drop_path2(self.mlp(x))
        add_138: "f32[1, 49, 320]" = torch.ops.aten.add.Tensor(permute_106, view_142);  permute_106 = view_142 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:427 in forward, code: return x.view(B, H, W, C)
        view_143: "f32[1, 7, 7, 320]" = torch.ops.aten.reshape.default(add_138, [1, 7, 7, 320]);  add_138 = None

        # File: /workspace/work/survey/deps/timm/models/tiny_vit.py:506 in forward, code: x = x.permute(0, 3, 1, 2)  # BHWC -> BCHW
        permute_109: "f32[1, 320, 7, 7]" = torch.ops.aten.permute.default(view_143, [0, 3, 1, 2]);  view_143 = None

        # File: /workspace/work/survey/deps/timm/layers/adaptive_avgmax_pool.py:172 in forward, code: x = self.pool(x)
        mean: "f32[1, 320, 1, 1]" = torch.ops.aten.mean.dim(permute_109, [-1, -2], True);  permute_109 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:128 in forward, code: x = x.permute(0, 2, 3, 1)
        permute_110: "f32[1, 1, 1, 320]" = torch.ops.aten.permute.default(mean, [0, 2, 3, 1]);  mean = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:132 in forward, code: x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        var_mean_20 = torch.ops.aten.var_mean.correction(permute_110, [3], correction = 0, keepdim = True)
        getitem_110: "f32[1, 1, 1, 1]" = var_mean_20[0]
        getitem_111: "f32[1, 1, 1, 1]" = var_mean_20[1];  var_mean_20 = None
        sub_47: "f32[1, 1, 1, 320]" = torch.ops.aten.sub.Tensor(permute_110, getitem_111);  permute_110 = getitem_111 = None
        add_139: "f32[1, 1, 1, 1]" = torch.ops.aten.add.Tensor(getitem_110, 1e-05);  getitem_110 = None
        rsqrt_47: "f32[1, 1, 1, 1]" = torch.ops.aten.rsqrt.default(add_139);  add_139 = None
        mul_163: "f32[1, 1, 1, 320]" = torch.ops.aten.mul.Tensor(sub_47, rsqrt_47);  sub_47 = rsqrt_47 = None
        mul_164: "f32[1, 1, 1, 320]" = torch.ops.aten.mul.Tensor(mul_163, arg266_1);  mul_163 = arg266_1 = None
        add_140: "f32[1, 1, 1, 320]" = torch.ops.aten.add.Tensor(mul_164, arg267_1);  mul_164 = arg267_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:133 in forward, code: x = x.permute(0, 3, 1, 2)
        permute_111: "f32[1, 320, 1, 1]" = torch.ops.aten.permute.default(add_140, [0, 3, 1, 2]);  add_140 = None

        # File: /workspace/work/survey/deps/timm/layers/classifier.py:269 in forward, code: x = self.flatten(x)
        view_144: "f32[1, 320]" = torch.ops.aten.reshape.default(permute_111, [1, 320]);  permute_111 = None

        # File: /workspace/work/survey/deps/timm/layers/classifier.py:274 in forward, code: x = self.fc(x)
        permute_112: "f32[320, 1000]" = torch.ops.aten.permute.default(arg268_1, [1, 0]);  arg268_1 = None
        addmm_40: "f32[1, 1000]" = torch.ops.aten.addmm.default(arg269_1, view_144, permute_112);  arg269_1 = view_144 = permute_112 = None
        return (addmm_40,)

class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[16, 3, 3, 3]", arg1_1: "f32[4, 3, 224, 224]", arg2_1: "f32[16]", arg3_1: "f32[16]", arg4_1: "f32[16]", arg5_1: "f32[16]", arg6_1: "f32[16, 1, 3, 3]", arg7_1: "f32[16]", arg8_1: "f32[16]", arg9_1: "f32[16]", arg10_1: "f32[16]", arg11_1: "f32[16, 16, 1, 1]", arg12_1: "f32[16]", arg13_1: "f32[16]", arg14_1: "f32[16]", arg15_1: "f32[16]", arg16_1: "f32[64, 16, 1, 1]", arg17_1: "f32[64]", arg18_1: "f32[64]", arg19_1: "f32[64]", arg20_1: "f32[64]", arg21_1: "f32[64, 1, 3, 3]", arg22_1: "f32[64]", arg23_1: "f32[64]", arg24_1: "f32[64]", arg25_1: "f32[64]", arg26_1: "f32[24, 64, 1, 1]", arg27_1: "f32[24]", arg28_1: "f32[24]", arg29_1: "f32[24]", arg30_1: "f32[24]", arg31_1: "f32[72, 24, 1, 1]", arg32_1: "f32[72]", arg33_1: "f32[72]", arg34_1: "f32[72]", arg35_1: "f32[72]", arg36_1: "f32[72, 1, 3, 3]", arg37_1: "f32[72]", arg38_1: "f32[72]", arg39_1: "f32[72]", arg40_1: "f32[72]", arg41_1: "f32[24, 72, 1, 1]", arg42_1: "f32[24]", arg43_1: "f32[24]", arg44_1: "f32[24]", arg45_1: "f32[24]", arg46_1: "f32[72, 24, 1, 1]", arg47_1: "f32[72]", arg48_1: "f32[72]", arg49_1: "f32[72]", arg50_1: "f32[72]", arg51_1: "f32[72, 1, 5, 5]", arg52_1: "f32[72]", arg53_1: "f32[72]", arg54_1: "f32[72]", arg55_1: "f32[72]", arg56_1: "f32[24, 72, 1, 1]", arg57_1: "f32[24]", arg58_1: "f32[72, 24, 1, 1]", arg59_1: "f32[72]", arg60_1: "f32[40, 72, 1, 1]", arg61_1: "f32[40]", arg62_1: "f32[40]", arg63_1: "f32[40]", arg64_1: "f32[40]", arg65_1: "f32[120, 40, 1, 1]", arg66_1: "f32[120]", arg67_1: "f32[120]", arg68_1: "f32[120]", arg69_1: "f32[120]", arg70_1: "f32[120, 1, 5, 5]", arg71_1: "f32[120]", arg72_1: "f32[120]", arg73_1: "f32[120]", arg74_1: "f32[120]", arg75_1: "f32[32, 120, 1, 1]", arg76_1: "f32[32]", arg77_1: "f32[120, 32, 1, 1]", arg78_1: "f32[120]", arg79_1: "f32[40, 120, 1, 1]", arg80_1: "f32[40]", arg81_1: "f32[40]", arg82_1: "f32[40]", arg83_1: "f32[40]", arg84_1: "f32[120, 40, 1, 1]", arg85_1: "f32[120]", arg86_1: "f32[120]", arg87_1: "f32[120]", arg88_1: "f32[120]", arg89_1: "f32[120, 1, 5, 5]", arg90_1: "f32[120]", arg91_1: "f32[120]", arg92_1: "f32[120]", arg93_1: "f32[120]", arg94_1: "f32[32, 120, 1, 1]", arg95_1: "f32[32]", arg96_1: "f32[120, 32, 1, 1]", arg97_1: "f32[120]", arg98_1: "f32[40, 120, 1, 1]", arg99_1: "f32[40]", arg100_1: "f32[40]", arg101_1: "f32[40]", arg102_1: "f32[40]", arg103_1: "f32[240, 40, 1, 1]", arg104_1: "f32[240]", arg105_1: "f32[240]", arg106_1: "f32[240]", arg107_1: "f32[240]", arg108_1: "f32[240, 1, 3, 3]", arg109_1: "f32[240]", arg110_1: "f32[240]", arg111_1: "f32[240]", arg112_1: "f32[240]", arg113_1: "f32[80, 240, 1, 1]", arg114_1: "f32[80]", arg115_1: "f32[80]", arg116_1: "f32[80]", arg117_1: "f32[80]", arg118_1: "f32[200, 80, 1, 1]", arg119_1: "f32[200]", arg120_1: "f32[200]", arg121_1: "f32[200]", arg122_1: "f32[200]", arg123_1: "f32[200, 1, 3, 3]", arg124_1: "f32[200]", arg125_1: "f32[200]", arg126_1: "f32[200]", arg127_1: "f32[200]", arg128_1: "f32[80, 200, 1, 1]", arg129_1: "f32[80]", arg130_1: "f32[80]", arg131_1: "f32[80]", arg132_1: "f32[80]", arg133_1: "f32[184, 80, 1, 1]", arg134_1: "f32[184]", arg135_1: "f32[184]", arg136_1: "f32[184]", arg137_1: "f32[184]", arg138_1: "f32[184, 1, 3, 3]", arg139_1: "f32[184]", arg140_1: "f32[184]", arg141_1: "f32[184]", arg142_1: "f32[184]", arg143_1: "f32[80, 184, 1, 1]", arg144_1: "f32[80]", arg145_1: "f32[80]", arg146_1: "f32[80]", arg147_1: "f32[80]", arg148_1: "f32[184, 80, 1, 1]", arg149_1: "f32[184]", arg150_1: "f32[184]", arg151_1: "f32[184]", arg152_1: "f32[184]", arg153_1: "f32[184, 1, 3, 3]", arg154_1: "f32[184]", arg155_1: "f32[184]", arg156_1: "f32[184]", arg157_1: "f32[184]", arg158_1: "f32[80, 184, 1, 1]", arg159_1: "f32[80]", arg160_1: "f32[80]", arg161_1: "f32[80]", arg162_1: "f32[80]", arg163_1: "f32[480, 80, 1, 1]", arg164_1: "f32[480]", arg165_1: "f32[480]", arg166_1: "f32[480]", arg167_1: "f32[480]", arg168_1: "f32[480, 1, 3, 3]", arg169_1: "f32[480]", arg170_1: "f32[480]", arg171_1: "f32[480]", arg172_1: "f32[480]", arg173_1: "f32[120, 480, 1, 1]", arg174_1: "f32[120]", arg175_1: "f32[480, 120, 1, 1]", arg176_1: "f32[480]", arg177_1: "f32[112, 480, 1, 1]", arg178_1: "f32[112]", arg179_1: "f32[112]", arg180_1: "f32[112]", arg181_1: "f32[112]", arg182_1: "f32[672, 112, 1, 1]", arg183_1: "f32[672]", arg184_1: "f32[672]", arg185_1: "f32[672]", arg186_1: "f32[672]", arg187_1: "f32[672, 1, 3, 3]", arg188_1: "f32[672]", arg189_1: "f32[672]", arg190_1: "f32[672]", arg191_1: "f32[672]", arg192_1: "f32[168, 672, 1, 1]", arg193_1: "f32[168]", arg194_1: "f32[672, 168, 1, 1]", arg195_1: "f32[672]", arg196_1: "f32[112, 672, 1, 1]", arg197_1: "f32[112]", arg198_1: "f32[112]", arg199_1: "f32[112]", arg200_1: "f32[112]", arg201_1: "f32[672, 112, 1, 1]", arg202_1: "f32[672]", arg203_1: "f32[672]", arg204_1: "f32[672]", arg205_1: "f32[672]", arg206_1: "f32[672, 1, 5, 5]", arg207_1: "f32[672]", arg208_1: "f32[672]", arg209_1: "f32[672]", arg210_1: "f32[672]", arg211_1: "f32[168, 672, 1, 1]", arg212_1: "f32[168]", arg213_1: "f32[672, 168, 1, 1]", arg214_1: "f32[672]", arg215_1: "f32[160, 672, 1, 1]", arg216_1: "f32[160]", arg217_1: "f32[160]", arg218_1: "f32[160]", arg219_1: "f32[160]", arg220_1: "f32[960, 160, 1, 1]", arg221_1: "f32[960]", arg222_1: "f32[960]", arg223_1: "f32[960]", arg224_1: "f32[960]", arg225_1: "f32[960, 1, 5, 5]", arg226_1: "f32[960]", arg227_1: "f32[960]", arg228_1: "f32[960]", arg229_1: "f32[960]", arg230_1: "f32[240, 960, 1, 1]", arg231_1: "f32[240]", arg232_1: "f32[960, 240, 1, 1]", arg233_1: "f32[960]", arg234_1: "f32[160, 960, 1, 1]", arg235_1: "f32[160]", arg236_1: "f32[160]", arg237_1: "f32[160]", arg238_1: "f32[160]", arg239_1: "f32[960, 160, 1, 1]", arg240_1: "f32[960]", arg241_1: "f32[960]", arg242_1: "f32[960]", arg243_1: "f32[960]", arg244_1: "f32[960, 1, 5, 5]", arg245_1: "f32[960]", arg246_1: "f32[960]", arg247_1: "f32[960]", arg248_1: "f32[960]", arg249_1: "f32[240, 960, 1, 1]", arg250_1: "f32[240]", arg251_1: "f32[960, 240, 1, 1]", arg252_1: "f32[960]", arg253_1: "f32[160, 960, 1, 1]", arg254_1: "f32[160]", arg255_1: "f32[160]", arg256_1: "f32[160]", arg257_1: "f32[160]", arg258_1: "f32[960, 160, 1, 1]", arg259_1: "f32[960]", arg260_1: "f32[960]", arg261_1: "f32[960]", arg262_1: "f32[960]", arg263_1: "f32[1280, 960]", arg264_1: "f32[1280]", arg265_1: "f32[1000, 1280]", arg266_1: "f32[1000]"):
        # File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:211 in _forward_impl, code: x = self.features(x)
        convolution: "f32[4, 16, 112, 112]" = torch.ops.aten.convolution.default(arg1_1, arg0_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 1);  arg1_1 = arg0_1 = None
        unsqueeze: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg2_1, -1);  arg2_1 = None
        unsqueeze_1: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze, -1);  unsqueeze = None
        sub: "f32[4, 16, 112, 112]" = torch.ops.aten.sub.Tensor(convolution, unsqueeze_1);  convolution = unsqueeze_1 = None
        add: "f32[16]" = torch.ops.aten.add.Tensor(arg3_1, 0.001);  arg3_1 = None
        rsqrt: "f32[16]" = torch.ops.aten.rsqrt.default(add);  add = None
        unsqueeze_2: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(rsqrt, -1);  rsqrt = None
        unsqueeze_3: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_2, -1);  unsqueeze_2 = None
        mul: "f32[4, 16, 112, 112]" = torch.ops.aten.mul.Tensor(sub, unsqueeze_3);  sub = unsqueeze_3 = None
        unsqueeze_4: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg4_1, -1);  arg4_1 = None
        unsqueeze_5: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_4, -1);  unsqueeze_4 = None
        mul_1: "f32[4, 16, 112, 112]" = torch.ops.aten.mul.Tensor(mul, unsqueeze_5);  mul = unsqueeze_5 = None
        unsqueeze_6: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg5_1, -1);  arg5_1 = None
        unsqueeze_7: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_6, -1);  unsqueeze_6 = None
        add_1: "f32[4, 16, 112, 112]" = torch.ops.aten.add.Tensor(mul_1, unsqueeze_7);  mul_1 = unsqueeze_7 = None
        add_2: "f32[4, 16, 112, 112]" = torch.ops.aten.add.Tensor(add_1, 3)
        clamp_min: "f32[4, 16, 112, 112]" = torch.ops.aten.clamp_min.default(add_2, 0);  add_2 = None
        clamp_max: "f32[4, 16, 112, 112]" = torch.ops.aten.clamp_max.default(clamp_min, 6);  clamp_min = None
        mul_2: "f32[4, 16, 112, 112]" = torch.ops.aten.mul.Tensor(add_1, clamp_max);  add_1 = clamp_max = None
        div: "f32[4, 16, 112, 112]" = torch.ops.aten.div.Tensor(mul_2, 6);  mul_2 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        convolution_1: "f32[4, 16, 112, 112]" = torch.ops.aten.convolution.default(div, arg6_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 16);  arg6_1 = None
        unsqueeze_8: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg7_1, -1);  arg7_1 = None
        unsqueeze_9: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_8, -1);  unsqueeze_8 = None
        sub_1: "f32[4, 16, 112, 112]" = torch.ops.aten.sub.Tensor(convolution_1, unsqueeze_9);  convolution_1 = unsqueeze_9 = None
        add_3: "f32[16]" = torch.ops.aten.add.Tensor(arg8_1, 0.001);  arg8_1 = None
        rsqrt_1: "f32[16]" = torch.ops.aten.rsqrt.default(add_3);  add_3 = None
        unsqueeze_10: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_1, -1);  rsqrt_1 = None
        unsqueeze_11: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_10, -1);  unsqueeze_10 = None
        mul_3: "f32[4, 16, 112, 112]" = torch.ops.aten.mul.Tensor(sub_1, unsqueeze_11);  sub_1 = unsqueeze_11 = None
        unsqueeze_12: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg9_1, -1);  arg9_1 = None
        unsqueeze_13: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_12, -1);  unsqueeze_12 = None
        mul_4: "f32[4, 16, 112, 112]" = torch.ops.aten.mul.Tensor(mul_3, unsqueeze_13);  mul_3 = unsqueeze_13 = None
        unsqueeze_14: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg10_1, -1);  arg10_1 = None
        unsqueeze_15: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_14, -1);  unsqueeze_14 = None
        add_4: "f32[4, 16, 112, 112]" = torch.ops.aten.add.Tensor(mul_4, unsqueeze_15);  mul_4 = unsqueeze_15 = None
        relu: "f32[4, 16, 112, 112]" = torch.ops.aten.relu.default(add_4);  add_4 = None
        convolution_2: "f32[4, 16, 112, 112]" = torch.ops.aten.convolution.default(relu, arg11_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu = arg11_1 = None
        unsqueeze_16: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg12_1, -1);  arg12_1 = None
        unsqueeze_17: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_16, -1);  unsqueeze_16 = None
        sub_2: "f32[4, 16, 112, 112]" = torch.ops.aten.sub.Tensor(convolution_2, unsqueeze_17);  convolution_2 = unsqueeze_17 = None
        add_5: "f32[16]" = torch.ops.aten.add.Tensor(arg13_1, 0.001);  arg13_1 = None
        rsqrt_2: "f32[16]" = torch.ops.aten.rsqrt.default(add_5);  add_5 = None
        unsqueeze_18: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_2, -1);  rsqrt_2 = None
        unsqueeze_19: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_18, -1);  unsqueeze_18 = None
        mul_5: "f32[4, 16, 112, 112]" = torch.ops.aten.mul.Tensor(sub_2, unsqueeze_19);  sub_2 = unsqueeze_19 = None
        unsqueeze_20: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg14_1, -1);  arg14_1 = None
        unsqueeze_21: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_20, -1);  unsqueeze_20 = None
        mul_6: "f32[4, 16, 112, 112]" = torch.ops.aten.mul.Tensor(mul_5, unsqueeze_21);  mul_5 = unsqueeze_21 = None
        unsqueeze_22: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg15_1, -1);  arg15_1 = None
        unsqueeze_23: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_22, -1);  unsqueeze_22 = None
        add_6: "f32[4, 16, 112, 112]" = torch.ops.aten.add.Tensor(mul_6, unsqueeze_23);  mul_6 = unsqueeze_23 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:114 in forward, code: result += input
        add_7: "f32[4, 16, 112, 112]" = torch.ops.aten.add.Tensor(add_6, div);  add_6 = div = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        convolution_3: "f32[4, 64, 112, 112]" = torch.ops.aten.convolution.default(add_7, arg16_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_7 = arg16_1 = None
        unsqueeze_24: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg17_1, -1);  arg17_1 = None
        unsqueeze_25: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_24, -1);  unsqueeze_24 = None
        sub_3: "f32[4, 64, 112, 112]" = torch.ops.aten.sub.Tensor(convolution_3, unsqueeze_25);  convolution_3 = unsqueeze_25 = None
        add_8: "f32[64]" = torch.ops.aten.add.Tensor(arg18_1, 0.001);  arg18_1 = None
        rsqrt_3: "f32[64]" = torch.ops.aten.rsqrt.default(add_8);  add_8 = None
        unsqueeze_26: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_3, -1);  rsqrt_3 = None
        unsqueeze_27: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_26, -1);  unsqueeze_26 = None
        mul_7: "f32[4, 64, 112, 112]" = torch.ops.aten.mul.Tensor(sub_3, unsqueeze_27);  sub_3 = unsqueeze_27 = None
        unsqueeze_28: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg19_1, -1);  arg19_1 = None
        unsqueeze_29: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_28, -1);  unsqueeze_28 = None
        mul_8: "f32[4, 64, 112, 112]" = torch.ops.aten.mul.Tensor(mul_7, unsqueeze_29);  mul_7 = unsqueeze_29 = None
        unsqueeze_30: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg20_1, -1);  arg20_1 = None
        unsqueeze_31: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_30, -1);  unsqueeze_30 = None
        add_9: "f32[4, 64, 112, 112]" = torch.ops.aten.add.Tensor(mul_8, unsqueeze_31);  mul_8 = unsqueeze_31 = None
        relu_1: "f32[4, 64, 112, 112]" = torch.ops.aten.relu.default(add_9);  add_9 = None
        convolution_4: "f32[4, 64, 56, 56]" = torch.ops.aten.convolution.default(relu_1, arg21_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 64);  relu_1 = arg21_1 = None
        unsqueeze_32: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg22_1, -1);  arg22_1 = None
        unsqueeze_33: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_32, -1);  unsqueeze_32 = None
        sub_4: "f32[4, 64, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_4, unsqueeze_33);  convolution_4 = unsqueeze_33 = None
        add_10: "f32[64]" = torch.ops.aten.add.Tensor(arg23_1, 0.001);  arg23_1 = None
        rsqrt_4: "f32[64]" = torch.ops.aten.rsqrt.default(add_10);  add_10 = None
        unsqueeze_34: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_4, -1);  rsqrt_4 = None
        unsqueeze_35: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_34, -1);  unsqueeze_34 = None
        mul_9: "f32[4, 64, 56, 56]" = torch.ops.aten.mul.Tensor(sub_4, unsqueeze_35);  sub_4 = unsqueeze_35 = None
        unsqueeze_36: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg24_1, -1);  arg24_1 = None
        unsqueeze_37: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_36, -1);  unsqueeze_36 = None
        mul_10: "f32[4, 64, 56, 56]" = torch.ops.aten.mul.Tensor(mul_9, unsqueeze_37);  mul_9 = unsqueeze_37 = None
        unsqueeze_38: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg25_1, -1);  arg25_1 = None
        unsqueeze_39: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_38, -1);  unsqueeze_38 = None
        add_11: "f32[4, 64, 56, 56]" = torch.ops.aten.add.Tensor(mul_10, unsqueeze_39);  mul_10 = unsqueeze_39 = None
        relu_2: "f32[4, 64, 56, 56]" = torch.ops.aten.relu.default(add_11);  add_11 = None
        convolution_5: "f32[4, 24, 56, 56]" = torch.ops.aten.convolution.default(relu_2, arg26_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_2 = arg26_1 = None
        unsqueeze_40: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg27_1, -1);  arg27_1 = None
        unsqueeze_41: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_40, -1);  unsqueeze_40 = None
        sub_5: "f32[4, 24, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_5, unsqueeze_41);  convolution_5 = unsqueeze_41 = None
        add_12: "f32[24]" = torch.ops.aten.add.Tensor(arg28_1, 0.001);  arg28_1 = None
        rsqrt_5: "f32[24]" = torch.ops.aten.rsqrt.default(add_12);  add_12 = None
        unsqueeze_42: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_5, -1);  rsqrt_5 = None
        unsqueeze_43: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_42, -1);  unsqueeze_42 = None
        mul_11: "f32[4, 24, 56, 56]" = torch.ops.aten.mul.Tensor(sub_5, unsqueeze_43);  sub_5 = unsqueeze_43 = None
        unsqueeze_44: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg29_1, -1);  arg29_1 = None
        unsqueeze_45: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_44, -1);  unsqueeze_44 = None
        mul_12: "f32[4, 24, 56, 56]" = torch.ops.aten.mul.Tensor(mul_11, unsqueeze_45);  mul_11 = unsqueeze_45 = None
        unsqueeze_46: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg30_1, -1);  arg30_1 = None
        unsqueeze_47: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_46, -1);  unsqueeze_46 = None
        add_13: "f32[4, 24, 56, 56]" = torch.ops.aten.add.Tensor(mul_12, unsqueeze_47);  mul_12 = unsqueeze_47 = None
        convolution_6: "f32[4, 72, 56, 56]" = torch.ops.aten.convolution.default(add_13, arg31_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg31_1 = None
        unsqueeze_48: "f32[72, 1]" = torch.ops.aten.unsqueeze.default(arg32_1, -1);  arg32_1 = None
        unsqueeze_49: "f32[72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_48, -1);  unsqueeze_48 = None
        sub_6: "f32[4, 72, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_6, unsqueeze_49);  convolution_6 = unsqueeze_49 = None
        add_14: "f32[72]" = torch.ops.aten.add.Tensor(arg33_1, 0.001);  arg33_1 = None
        rsqrt_6: "f32[72]" = torch.ops.aten.rsqrt.default(add_14);  add_14 = None
        unsqueeze_50: "f32[72, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_6, -1);  rsqrt_6 = None
        unsqueeze_51: "f32[72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_50, -1);  unsqueeze_50 = None
        mul_13: "f32[4, 72, 56, 56]" = torch.ops.aten.mul.Tensor(sub_6, unsqueeze_51);  sub_6 = unsqueeze_51 = None
        unsqueeze_52: "f32[72, 1]" = torch.ops.aten.unsqueeze.default(arg34_1, -1);  arg34_1 = None
        unsqueeze_53: "f32[72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_52, -1);  unsqueeze_52 = None
        mul_14: "f32[4, 72, 56, 56]" = torch.ops.aten.mul.Tensor(mul_13, unsqueeze_53);  mul_13 = unsqueeze_53 = None
        unsqueeze_54: "f32[72, 1]" = torch.ops.aten.unsqueeze.default(arg35_1, -1);  arg35_1 = None
        unsqueeze_55: "f32[72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_54, -1);  unsqueeze_54 = None
        add_15: "f32[4, 72, 56, 56]" = torch.ops.aten.add.Tensor(mul_14, unsqueeze_55);  mul_14 = unsqueeze_55 = None
        relu_3: "f32[4, 72, 56, 56]" = torch.ops.aten.relu.default(add_15);  add_15 = None
        convolution_7: "f32[4, 72, 56, 56]" = torch.ops.aten.convolution.default(relu_3, arg36_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 72);  relu_3 = arg36_1 = None
        unsqueeze_56: "f32[72, 1]" = torch.ops.aten.unsqueeze.default(arg37_1, -1);  arg37_1 = None
        unsqueeze_57: "f32[72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_56, -1);  unsqueeze_56 = None
        sub_7: "f32[4, 72, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_7, unsqueeze_57);  convolution_7 = unsqueeze_57 = None
        add_16: "f32[72]" = torch.ops.aten.add.Tensor(arg38_1, 0.001);  arg38_1 = None
        rsqrt_7: "f32[72]" = torch.ops.aten.rsqrt.default(add_16);  add_16 = None
        unsqueeze_58: "f32[72, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_7, -1);  rsqrt_7 = None
        unsqueeze_59: "f32[72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_58, -1);  unsqueeze_58 = None
        mul_15: "f32[4, 72, 56, 56]" = torch.ops.aten.mul.Tensor(sub_7, unsqueeze_59);  sub_7 = unsqueeze_59 = None
        unsqueeze_60: "f32[72, 1]" = torch.ops.aten.unsqueeze.default(arg39_1, -1);  arg39_1 = None
        unsqueeze_61: "f32[72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_60, -1);  unsqueeze_60 = None
        mul_16: "f32[4, 72, 56, 56]" = torch.ops.aten.mul.Tensor(mul_15, unsqueeze_61);  mul_15 = unsqueeze_61 = None
        unsqueeze_62: "f32[72, 1]" = torch.ops.aten.unsqueeze.default(arg40_1, -1);  arg40_1 = None
        unsqueeze_63: "f32[72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_62, -1);  unsqueeze_62 = None
        add_17: "f32[4, 72, 56, 56]" = torch.ops.aten.add.Tensor(mul_16, unsqueeze_63);  mul_16 = unsqueeze_63 = None
        relu_4: "f32[4, 72, 56, 56]" = torch.ops.aten.relu.default(add_17);  add_17 = None
        convolution_8: "f32[4, 24, 56, 56]" = torch.ops.aten.convolution.default(relu_4, arg41_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_4 = arg41_1 = None
        unsqueeze_64: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg42_1, -1);  arg42_1 = None
        unsqueeze_65: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_64, -1);  unsqueeze_64 = None
        sub_8: "f32[4, 24, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_8, unsqueeze_65);  convolution_8 = unsqueeze_65 = None
        add_18: "f32[24]" = torch.ops.aten.add.Tensor(arg43_1, 0.001);  arg43_1 = None
        rsqrt_8: "f32[24]" = torch.ops.aten.rsqrt.default(add_18);  add_18 = None
        unsqueeze_66: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_8, -1);  rsqrt_8 = None
        unsqueeze_67: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_66, -1);  unsqueeze_66 = None
        mul_17: "f32[4, 24, 56, 56]" = torch.ops.aten.mul.Tensor(sub_8, unsqueeze_67);  sub_8 = unsqueeze_67 = None
        unsqueeze_68: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg44_1, -1);  arg44_1 = None
        unsqueeze_69: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_68, -1);  unsqueeze_68 = None
        mul_18: "f32[4, 24, 56, 56]" = torch.ops.aten.mul.Tensor(mul_17, unsqueeze_69);  mul_17 = unsqueeze_69 = None
        unsqueeze_70: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg45_1, -1);  arg45_1 = None
        unsqueeze_71: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_70, -1);  unsqueeze_70 = None
        add_19: "f32[4, 24, 56, 56]" = torch.ops.aten.add.Tensor(mul_18, unsqueeze_71);  mul_18 = unsqueeze_71 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:114 in forward, code: result += input
        add_20: "f32[4, 24, 56, 56]" = torch.ops.aten.add.Tensor(add_19, add_13);  add_19 = add_13 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        convolution_9: "f32[4, 72, 56, 56]" = torch.ops.aten.convolution.default(add_20, arg46_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_20 = arg46_1 = None
        unsqueeze_72: "f32[72, 1]" = torch.ops.aten.unsqueeze.default(arg47_1, -1);  arg47_1 = None
        unsqueeze_73: "f32[72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_72, -1);  unsqueeze_72 = None
        sub_9: "f32[4, 72, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_9, unsqueeze_73);  convolution_9 = unsqueeze_73 = None
        add_21: "f32[72]" = torch.ops.aten.add.Tensor(arg48_1, 0.001);  arg48_1 = None
        rsqrt_9: "f32[72]" = torch.ops.aten.rsqrt.default(add_21);  add_21 = None
        unsqueeze_74: "f32[72, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_9, -1);  rsqrt_9 = None
        unsqueeze_75: "f32[72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_74, -1);  unsqueeze_74 = None
        mul_19: "f32[4, 72, 56, 56]" = torch.ops.aten.mul.Tensor(sub_9, unsqueeze_75);  sub_9 = unsqueeze_75 = None
        unsqueeze_76: "f32[72, 1]" = torch.ops.aten.unsqueeze.default(arg49_1, -1);  arg49_1 = None
        unsqueeze_77: "f32[72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_76, -1);  unsqueeze_76 = None
        mul_20: "f32[4, 72, 56, 56]" = torch.ops.aten.mul.Tensor(mul_19, unsqueeze_77);  mul_19 = unsqueeze_77 = None
        unsqueeze_78: "f32[72, 1]" = torch.ops.aten.unsqueeze.default(arg50_1, -1);  arg50_1 = None
        unsqueeze_79: "f32[72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_78, -1);  unsqueeze_78 = None
        add_22: "f32[4, 72, 56, 56]" = torch.ops.aten.add.Tensor(mul_20, unsqueeze_79);  mul_20 = unsqueeze_79 = None
        relu_5: "f32[4, 72, 56, 56]" = torch.ops.aten.relu.default(add_22);  add_22 = None
        convolution_10: "f32[4, 72, 28, 28]" = torch.ops.aten.convolution.default(relu_5, arg51_1, None, [2, 2], [2, 2], [1, 1], False, [0, 0], 72);  relu_5 = arg51_1 = None
        unsqueeze_80: "f32[72, 1]" = torch.ops.aten.unsqueeze.default(arg52_1, -1);  arg52_1 = None
        unsqueeze_81: "f32[72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_80, -1);  unsqueeze_80 = None
        sub_10: "f32[4, 72, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_10, unsqueeze_81);  convolution_10 = unsqueeze_81 = None
        add_23: "f32[72]" = torch.ops.aten.add.Tensor(arg53_1, 0.001);  arg53_1 = None
        rsqrt_10: "f32[72]" = torch.ops.aten.rsqrt.default(add_23);  add_23 = None
        unsqueeze_82: "f32[72, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_10, -1);  rsqrt_10 = None
        unsqueeze_83: "f32[72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_82, -1);  unsqueeze_82 = None
        mul_21: "f32[4, 72, 28, 28]" = torch.ops.aten.mul.Tensor(sub_10, unsqueeze_83);  sub_10 = unsqueeze_83 = None
        unsqueeze_84: "f32[72, 1]" = torch.ops.aten.unsqueeze.default(arg54_1, -1);  arg54_1 = None
        unsqueeze_85: "f32[72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_84, -1);  unsqueeze_84 = None
        mul_22: "f32[4, 72, 28, 28]" = torch.ops.aten.mul.Tensor(mul_21, unsqueeze_85);  mul_21 = unsqueeze_85 = None
        unsqueeze_86: "f32[72, 1]" = torch.ops.aten.unsqueeze.default(arg55_1, -1);  arg55_1 = None
        unsqueeze_87: "f32[72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_86, -1);  unsqueeze_86 = None
        add_24: "f32[4, 72, 28, 28]" = torch.ops.aten.add.Tensor(mul_22, unsqueeze_87);  mul_22 = unsqueeze_87 = None
        relu_6: "f32[4, 72, 28, 28]" = torch.ops.aten.relu.default(add_24);  add_24 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean: "f32[4, 72, 1, 1]" = torch.ops.aten.mean.dim(relu_6, [-1, -2], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view: "f32[4, 72]" = torch.ops.aten.reshape.default(mean, [4, 72]);  mean = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_88: "f32[4, 1, 72]" = torch.ops.aten.unsqueeze.default(view, 1);  view = None
        view_1: "f32[24, 72]" = torch.ops.aten.reshape.default(arg56_1, [24, 72]);  arg56_1 = None
        mul_23: "f32[4, 24, 72]" = torch.ops.aten.mul.Tensor(unsqueeze_88, view_1);  unsqueeze_88 = view_1 = None
        sum_1: "f32[4, 24]" = torch.ops.aten.sum.dim_IntList(mul_23, [-1]);  mul_23 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_25: "f32[4, 24]" = torch.ops.aten.add.Tensor(sum_1, arg57_1);  sum_1 = arg57_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_89: "f32[4, 24, 1]" = torch.ops.aten.unsqueeze.default(add_25, 2);  add_25 = None
        unsqueeze_90: "f32[4, 24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_89, 3);  unsqueeze_89 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        relu_7: "f32[4, 24, 1, 1]" = torch.ops.aten.relu.default(unsqueeze_90);  unsqueeze_90 = None

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_2: "f32[4, 24]" = torch.ops.aten.reshape.default(relu_7, [4, 24]);  relu_7 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_91: "f32[4, 1, 24]" = torch.ops.aten.unsqueeze.default(view_2, 1);  view_2 = None
        view_3: "f32[72, 24]" = torch.ops.aten.reshape.default(arg58_1, [72, 24]);  arg58_1 = None
        mul_24: "f32[4, 72, 24]" = torch.ops.aten.mul.Tensor(unsqueeze_91, view_3);  unsqueeze_91 = view_3 = None
        sum_2: "f32[4, 72]" = torch.ops.aten.sum.dim_IntList(mul_24, [-1]);  mul_24 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_26: "f32[4, 72]" = torch.ops.aten.add.Tensor(sum_2, arg59_1);  sum_2 = arg59_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_92: "f32[4, 72, 1]" = torch.ops.aten.unsqueeze.default(add_26, 2);  add_26 = None
        unsqueeze_93: "f32[4, 72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_92, 3);  unsqueeze_92 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        add_27: "f32[4, 72, 1, 1]" = torch.ops.aten.add.Tensor(unsqueeze_93, 3);  unsqueeze_93 = None
        clamp_min_1: "f32[4, 72, 1, 1]" = torch.ops.aten.clamp_min.default(add_27, 0);  add_27 = None
        clamp_max_1: "f32[4, 72, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_1, 6);  clamp_min_1 = None
        div_1: "f32[4, 72, 1, 1]" = torch.ops.aten.div.Tensor(clamp_max_1, 6);  clamp_max_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_25: "f32[4, 72, 28, 28]" = torch.ops.aten.mul.Tensor(div_1, relu_6);  div_1 = relu_6 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        convolution_11: "f32[4, 40, 28, 28]" = torch.ops.aten.convolution.default(mul_25, arg60_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_25 = arg60_1 = None
        unsqueeze_94: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg61_1, -1);  arg61_1 = None
        unsqueeze_95: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_94, -1);  unsqueeze_94 = None
        sub_11: "f32[4, 40, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_11, unsqueeze_95);  convolution_11 = unsqueeze_95 = None
        add_28: "f32[40]" = torch.ops.aten.add.Tensor(arg62_1, 0.001);  arg62_1 = None
        rsqrt_11: "f32[40]" = torch.ops.aten.rsqrt.default(add_28);  add_28 = None
        unsqueeze_96: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_11, -1);  rsqrt_11 = None
        unsqueeze_97: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_96, -1);  unsqueeze_96 = None
        mul_26: "f32[4, 40, 28, 28]" = torch.ops.aten.mul.Tensor(sub_11, unsqueeze_97);  sub_11 = unsqueeze_97 = None
        unsqueeze_98: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg63_1, -1);  arg63_1 = None
        unsqueeze_99: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_98, -1);  unsqueeze_98 = None
        mul_27: "f32[4, 40, 28, 28]" = torch.ops.aten.mul.Tensor(mul_26, unsqueeze_99);  mul_26 = unsqueeze_99 = None
        unsqueeze_100: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg64_1, -1);  arg64_1 = None
        unsqueeze_101: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_100, -1);  unsqueeze_100 = None
        add_29: "f32[4, 40, 28, 28]" = torch.ops.aten.add.Tensor(mul_27, unsqueeze_101);  mul_27 = unsqueeze_101 = None
        convolution_12: "f32[4, 120, 28, 28]" = torch.ops.aten.convolution.default(add_29, arg65_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg65_1 = None
        unsqueeze_102: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(arg66_1, -1);  arg66_1 = None
        unsqueeze_103: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_102, -1);  unsqueeze_102 = None
        sub_12: "f32[4, 120, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_12, unsqueeze_103);  convolution_12 = unsqueeze_103 = None
        add_30: "f32[120]" = torch.ops.aten.add.Tensor(arg67_1, 0.001);  arg67_1 = None
        rsqrt_12: "f32[120]" = torch.ops.aten.rsqrt.default(add_30);  add_30 = None
        unsqueeze_104: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_12, -1);  rsqrt_12 = None
        unsqueeze_105: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_104, -1);  unsqueeze_104 = None
        mul_28: "f32[4, 120, 28, 28]" = torch.ops.aten.mul.Tensor(sub_12, unsqueeze_105);  sub_12 = unsqueeze_105 = None
        unsqueeze_106: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(arg68_1, -1);  arg68_1 = None
        unsqueeze_107: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_106, -1);  unsqueeze_106 = None
        mul_29: "f32[4, 120, 28, 28]" = torch.ops.aten.mul.Tensor(mul_28, unsqueeze_107);  mul_28 = unsqueeze_107 = None
        unsqueeze_108: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(arg69_1, -1);  arg69_1 = None
        unsqueeze_109: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_108, -1);  unsqueeze_108 = None
        add_31: "f32[4, 120, 28, 28]" = torch.ops.aten.add.Tensor(mul_29, unsqueeze_109);  mul_29 = unsqueeze_109 = None
        relu_8: "f32[4, 120, 28, 28]" = torch.ops.aten.relu.default(add_31);  add_31 = None
        convolution_13: "f32[4, 120, 28, 28]" = torch.ops.aten.convolution.default(relu_8, arg70_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 120);  relu_8 = arg70_1 = None
        unsqueeze_110: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(arg71_1, -1);  arg71_1 = None
        unsqueeze_111: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_110, -1);  unsqueeze_110 = None
        sub_13: "f32[4, 120, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_13, unsqueeze_111);  convolution_13 = unsqueeze_111 = None
        add_32: "f32[120]" = torch.ops.aten.add.Tensor(arg72_1, 0.001);  arg72_1 = None
        rsqrt_13: "f32[120]" = torch.ops.aten.rsqrt.default(add_32);  add_32 = None
        unsqueeze_112: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_13, -1);  rsqrt_13 = None
        unsqueeze_113: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_112, -1);  unsqueeze_112 = None
        mul_30: "f32[4, 120, 28, 28]" = torch.ops.aten.mul.Tensor(sub_13, unsqueeze_113);  sub_13 = unsqueeze_113 = None
        unsqueeze_114: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(arg73_1, -1);  arg73_1 = None
        unsqueeze_115: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_114, -1);  unsqueeze_114 = None
        mul_31: "f32[4, 120, 28, 28]" = torch.ops.aten.mul.Tensor(mul_30, unsqueeze_115);  mul_30 = unsqueeze_115 = None
        unsqueeze_116: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(arg74_1, -1);  arg74_1 = None
        unsqueeze_117: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_116, -1);  unsqueeze_116 = None
        add_33: "f32[4, 120, 28, 28]" = torch.ops.aten.add.Tensor(mul_31, unsqueeze_117);  mul_31 = unsqueeze_117 = None
        relu_9: "f32[4, 120, 28, 28]" = torch.ops.aten.relu.default(add_33);  add_33 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_1: "f32[4, 120, 1, 1]" = torch.ops.aten.mean.dim(relu_9, [-1, -2], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_4: "f32[4, 120]" = torch.ops.aten.reshape.default(mean_1, [4, 120]);  mean_1 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_118: "f32[4, 1, 120]" = torch.ops.aten.unsqueeze.default(view_4, 1);  view_4 = None
        view_5: "f32[32, 120]" = torch.ops.aten.reshape.default(arg75_1, [32, 120]);  arg75_1 = None
        mul_32: "f32[4, 32, 120]" = torch.ops.aten.mul.Tensor(unsqueeze_118, view_5);  unsqueeze_118 = view_5 = None
        sum_3: "f32[4, 32]" = torch.ops.aten.sum.dim_IntList(mul_32, [-1]);  mul_32 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_34: "f32[4, 32]" = torch.ops.aten.add.Tensor(sum_3, arg76_1);  sum_3 = arg76_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_119: "f32[4, 32, 1]" = torch.ops.aten.unsqueeze.default(add_34, 2);  add_34 = None
        unsqueeze_120: "f32[4, 32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_119, 3);  unsqueeze_119 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        relu_10: "f32[4, 32, 1, 1]" = torch.ops.aten.relu.default(unsqueeze_120);  unsqueeze_120 = None

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_6: "f32[4, 32]" = torch.ops.aten.reshape.default(relu_10, [4, 32]);  relu_10 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_121: "f32[4, 1, 32]" = torch.ops.aten.unsqueeze.default(view_6, 1);  view_6 = None
        view_7: "f32[120, 32]" = torch.ops.aten.reshape.default(arg77_1, [120, 32]);  arg77_1 = None
        mul_33: "f32[4, 120, 32]" = torch.ops.aten.mul.Tensor(unsqueeze_121, view_7);  unsqueeze_121 = view_7 = None
        sum_4: "f32[4, 120]" = torch.ops.aten.sum.dim_IntList(mul_33, [-1]);  mul_33 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_35: "f32[4, 120]" = torch.ops.aten.add.Tensor(sum_4, arg78_1);  sum_4 = arg78_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_122: "f32[4, 120, 1]" = torch.ops.aten.unsqueeze.default(add_35, 2);  add_35 = None
        unsqueeze_123: "f32[4, 120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_122, 3);  unsqueeze_122 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        add_36: "f32[4, 120, 1, 1]" = torch.ops.aten.add.Tensor(unsqueeze_123, 3);  unsqueeze_123 = None
        clamp_min_2: "f32[4, 120, 1, 1]" = torch.ops.aten.clamp_min.default(add_36, 0);  add_36 = None
        clamp_max_2: "f32[4, 120, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_2, 6);  clamp_min_2 = None
        div_2: "f32[4, 120, 1, 1]" = torch.ops.aten.div.Tensor(clamp_max_2, 6);  clamp_max_2 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_34: "f32[4, 120, 28, 28]" = torch.ops.aten.mul.Tensor(div_2, relu_9);  div_2 = relu_9 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        convolution_14: "f32[4, 40, 28, 28]" = torch.ops.aten.convolution.default(mul_34, arg79_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_34 = arg79_1 = None
        unsqueeze_124: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg80_1, -1);  arg80_1 = None
        unsqueeze_125: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_124, -1);  unsqueeze_124 = None
        sub_14: "f32[4, 40, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_14, unsqueeze_125);  convolution_14 = unsqueeze_125 = None
        add_37: "f32[40]" = torch.ops.aten.add.Tensor(arg81_1, 0.001);  arg81_1 = None
        rsqrt_14: "f32[40]" = torch.ops.aten.rsqrt.default(add_37);  add_37 = None
        unsqueeze_126: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_14, -1);  rsqrt_14 = None
        unsqueeze_127: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_126, -1);  unsqueeze_126 = None
        mul_35: "f32[4, 40, 28, 28]" = torch.ops.aten.mul.Tensor(sub_14, unsqueeze_127);  sub_14 = unsqueeze_127 = None
        unsqueeze_128: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg82_1, -1);  arg82_1 = None
        unsqueeze_129: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_128, -1);  unsqueeze_128 = None
        mul_36: "f32[4, 40, 28, 28]" = torch.ops.aten.mul.Tensor(mul_35, unsqueeze_129);  mul_35 = unsqueeze_129 = None
        unsqueeze_130: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg83_1, -1);  arg83_1 = None
        unsqueeze_131: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_130, -1);  unsqueeze_130 = None
        add_38: "f32[4, 40, 28, 28]" = torch.ops.aten.add.Tensor(mul_36, unsqueeze_131);  mul_36 = unsqueeze_131 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:114 in forward, code: result += input
        add_39: "f32[4, 40, 28, 28]" = torch.ops.aten.add.Tensor(add_38, add_29);  add_38 = add_29 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        convolution_15: "f32[4, 120, 28, 28]" = torch.ops.aten.convolution.default(add_39, arg84_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg84_1 = None
        unsqueeze_132: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(arg85_1, -1);  arg85_1 = None
        unsqueeze_133: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_132, -1);  unsqueeze_132 = None
        sub_15: "f32[4, 120, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_15, unsqueeze_133);  convolution_15 = unsqueeze_133 = None
        add_40: "f32[120]" = torch.ops.aten.add.Tensor(arg86_1, 0.001);  arg86_1 = None
        rsqrt_15: "f32[120]" = torch.ops.aten.rsqrt.default(add_40);  add_40 = None
        unsqueeze_134: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_15, -1);  rsqrt_15 = None
        unsqueeze_135: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_134, -1);  unsqueeze_134 = None
        mul_37: "f32[4, 120, 28, 28]" = torch.ops.aten.mul.Tensor(sub_15, unsqueeze_135);  sub_15 = unsqueeze_135 = None
        unsqueeze_136: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(arg87_1, -1);  arg87_1 = None
        unsqueeze_137: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_136, -1);  unsqueeze_136 = None
        mul_38: "f32[4, 120, 28, 28]" = torch.ops.aten.mul.Tensor(mul_37, unsqueeze_137);  mul_37 = unsqueeze_137 = None
        unsqueeze_138: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(arg88_1, -1);  arg88_1 = None
        unsqueeze_139: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_138, -1);  unsqueeze_138 = None
        add_41: "f32[4, 120, 28, 28]" = torch.ops.aten.add.Tensor(mul_38, unsqueeze_139);  mul_38 = unsqueeze_139 = None
        relu_11: "f32[4, 120, 28, 28]" = torch.ops.aten.relu.default(add_41);  add_41 = None
        convolution_16: "f32[4, 120, 28, 28]" = torch.ops.aten.convolution.default(relu_11, arg89_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 120);  relu_11 = arg89_1 = None
        unsqueeze_140: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(arg90_1, -1);  arg90_1 = None
        unsqueeze_141: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_140, -1);  unsqueeze_140 = None
        sub_16: "f32[4, 120, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_16, unsqueeze_141);  convolution_16 = unsqueeze_141 = None
        add_42: "f32[120]" = torch.ops.aten.add.Tensor(arg91_1, 0.001);  arg91_1 = None
        rsqrt_16: "f32[120]" = torch.ops.aten.rsqrt.default(add_42);  add_42 = None
        unsqueeze_142: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_16, -1);  rsqrt_16 = None
        unsqueeze_143: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_142, -1);  unsqueeze_142 = None
        mul_39: "f32[4, 120, 28, 28]" = torch.ops.aten.mul.Tensor(sub_16, unsqueeze_143);  sub_16 = unsqueeze_143 = None
        unsqueeze_144: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(arg92_1, -1);  arg92_1 = None
        unsqueeze_145: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_144, -1);  unsqueeze_144 = None
        mul_40: "f32[4, 120, 28, 28]" = torch.ops.aten.mul.Tensor(mul_39, unsqueeze_145);  mul_39 = unsqueeze_145 = None
        unsqueeze_146: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(arg93_1, -1);  arg93_1 = None
        unsqueeze_147: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_146, -1);  unsqueeze_146 = None
        add_43: "f32[4, 120, 28, 28]" = torch.ops.aten.add.Tensor(mul_40, unsqueeze_147);  mul_40 = unsqueeze_147 = None
        relu_12: "f32[4, 120, 28, 28]" = torch.ops.aten.relu.default(add_43);  add_43 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_2: "f32[4, 120, 1, 1]" = torch.ops.aten.mean.dim(relu_12, [-1, -2], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_8: "f32[4, 120]" = torch.ops.aten.reshape.default(mean_2, [4, 120]);  mean_2 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_148: "f32[4, 1, 120]" = torch.ops.aten.unsqueeze.default(view_8, 1);  view_8 = None
        view_9: "f32[32, 120]" = torch.ops.aten.reshape.default(arg94_1, [32, 120]);  arg94_1 = None
        mul_41: "f32[4, 32, 120]" = torch.ops.aten.mul.Tensor(unsqueeze_148, view_9);  unsqueeze_148 = view_9 = None
        sum_5: "f32[4, 32]" = torch.ops.aten.sum.dim_IntList(mul_41, [-1]);  mul_41 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_44: "f32[4, 32]" = torch.ops.aten.add.Tensor(sum_5, arg95_1);  sum_5 = arg95_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_149: "f32[4, 32, 1]" = torch.ops.aten.unsqueeze.default(add_44, 2);  add_44 = None
        unsqueeze_150: "f32[4, 32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_149, 3);  unsqueeze_149 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        relu_13: "f32[4, 32, 1, 1]" = torch.ops.aten.relu.default(unsqueeze_150);  unsqueeze_150 = None

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_10: "f32[4, 32]" = torch.ops.aten.reshape.default(relu_13, [4, 32]);  relu_13 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_151: "f32[4, 1, 32]" = torch.ops.aten.unsqueeze.default(view_10, 1);  view_10 = None
        view_11: "f32[120, 32]" = torch.ops.aten.reshape.default(arg96_1, [120, 32]);  arg96_1 = None
        mul_42: "f32[4, 120, 32]" = torch.ops.aten.mul.Tensor(unsqueeze_151, view_11);  unsqueeze_151 = view_11 = None
        sum_6: "f32[4, 120]" = torch.ops.aten.sum.dim_IntList(mul_42, [-1]);  mul_42 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_45: "f32[4, 120]" = torch.ops.aten.add.Tensor(sum_6, arg97_1);  sum_6 = arg97_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_152: "f32[4, 120, 1]" = torch.ops.aten.unsqueeze.default(add_45, 2);  add_45 = None
        unsqueeze_153: "f32[4, 120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_152, 3);  unsqueeze_152 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        add_46: "f32[4, 120, 1, 1]" = torch.ops.aten.add.Tensor(unsqueeze_153, 3);  unsqueeze_153 = None
        clamp_min_3: "f32[4, 120, 1, 1]" = torch.ops.aten.clamp_min.default(add_46, 0);  add_46 = None
        clamp_max_3: "f32[4, 120, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_3, 6);  clamp_min_3 = None
        div_3: "f32[4, 120, 1, 1]" = torch.ops.aten.div.Tensor(clamp_max_3, 6);  clamp_max_3 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_43: "f32[4, 120, 28, 28]" = torch.ops.aten.mul.Tensor(div_3, relu_12);  div_3 = relu_12 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        convolution_17: "f32[4, 40, 28, 28]" = torch.ops.aten.convolution.default(mul_43, arg98_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_43 = arg98_1 = None
        unsqueeze_154: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg99_1, -1);  arg99_1 = None
        unsqueeze_155: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_154, -1);  unsqueeze_154 = None
        sub_17: "f32[4, 40, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_17, unsqueeze_155);  convolution_17 = unsqueeze_155 = None
        add_47: "f32[40]" = torch.ops.aten.add.Tensor(arg100_1, 0.001);  arg100_1 = None
        rsqrt_17: "f32[40]" = torch.ops.aten.rsqrt.default(add_47);  add_47 = None
        unsqueeze_156: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_17, -1);  rsqrt_17 = None
        unsqueeze_157: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_156, -1);  unsqueeze_156 = None
        mul_44: "f32[4, 40, 28, 28]" = torch.ops.aten.mul.Tensor(sub_17, unsqueeze_157);  sub_17 = unsqueeze_157 = None
        unsqueeze_158: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg101_1, -1);  arg101_1 = None
        unsqueeze_159: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_158, -1);  unsqueeze_158 = None
        mul_45: "f32[4, 40, 28, 28]" = torch.ops.aten.mul.Tensor(mul_44, unsqueeze_159);  mul_44 = unsqueeze_159 = None
        unsqueeze_160: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg102_1, -1);  arg102_1 = None
        unsqueeze_161: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_160, -1);  unsqueeze_160 = None
        add_48: "f32[4, 40, 28, 28]" = torch.ops.aten.add.Tensor(mul_45, unsqueeze_161);  mul_45 = unsqueeze_161 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:114 in forward, code: result += input
        add_49: "f32[4, 40, 28, 28]" = torch.ops.aten.add.Tensor(add_48, add_39);  add_48 = add_39 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        convolution_18: "f32[4, 240, 28, 28]" = torch.ops.aten.convolution.default(add_49, arg103_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_49 = arg103_1 = None
        unsqueeze_162: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg104_1, -1);  arg104_1 = None
        unsqueeze_163: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_162, -1);  unsqueeze_162 = None
        sub_18: "f32[4, 240, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_18, unsqueeze_163);  convolution_18 = unsqueeze_163 = None
        add_50: "f32[240]" = torch.ops.aten.add.Tensor(arg105_1, 0.001);  arg105_1 = None
        rsqrt_18: "f32[240]" = torch.ops.aten.rsqrt.default(add_50);  add_50 = None
        unsqueeze_164: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_18, -1);  rsqrt_18 = None
        unsqueeze_165: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_164, -1);  unsqueeze_164 = None
        mul_46: "f32[4, 240, 28, 28]" = torch.ops.aten.mul.Tensor(sub_18, unsqueeze_165);  sub_18 = unsqueeze_165 = None
        unsqueeze_166: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg106_1, -1);  arg106_1 = None
        unsqueeze_167: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_166, -1);  unsqueeze_166 = None
        mul_47: "f32[4, 240, 28, 28]" = torch.ops.aten.mul.Tensor(mul_46, unsqueeze_167);  mul_46 = unsqueeze_167 = None
        unsqueeze_168: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg107_1, -1);  arg107_1 = None
        unsqueeze_169: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_168, -1);  unsqueeze_168 = None
        add_51: "f32[4, 240, 28, 28]" = torch.ops.aten.add.Tensor(mul_47, unsqueeze_169);  mul_47 = unsqueeze_169 = None
        add_52: "f32[4, 240, 28, 28]" = torch.ops.aten.add.Tensor(add_51, 3)
        clamp_min_4: "f32[4, 240, 28, 28]" = torch.ops.aten.clamp_min.default(add_52, 0);  add_52 = None
        clamp_max_4: "f32[4, 240, 28, 28]" = torch.ops.aten.clamp_max.default(clamp_min_4, 6);  clamp_min_4 = None
        mul_48: "f32[4, 240, 28, 28]" = torch.ops.aten.mul.Tensor(add_51, clamp_max_4);  add_51 = clamp_max_4 = None
        div_4: "f32[4, 240, 28, 28]" = torch.ops.aten.div.Tensor(mul_48, 6);  mul_48 = None
        convolution_19: "f32[4, 240, 14, 14]" = torch.ops.aten.convolution.default(div_4, arg108_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 240);  div_4 = arg108_1 = None
        unsqueeze_170: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg109_1, -1);  arg109_1 = None
        unsqueeze_171: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_170, -1);  unsqueeze_170 = None
        sub_19: "f32[4, 240, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_19, unsqueeze_171);  convolution_19 = unsqueeze_171 = None
        add_53: "f32[240]" = torch.ops.aten.add.Tensor(arg110_1, 0.001);  arg110_1 = None
        rsqrt_19: "f32[240]" = torch.ops.aten.rsqrt.default(add_53);  add_53 = None
        unsqueeze_172: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_19, -1);  rsqrt_19 = None
        unsqueeze_173: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_172, -1);  unsqueeze_172 = None
        mul_49: "f32[4, 240, 14, 14]" = torch.ops.aten.mul.Tensor(sub_19, unsqueeze_173);  sub_19 = unsqueeze_173 = None
        unsqueeze_174: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg111_1, -1);  arg111_1 = None
        unsqueeze_175: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_174, -1);  unsqueeze_174 = None
        mul_50: "f32[4, 240, 14, 14]" = torch.ops.aten.mul.Tensor(mul_49, unsqueeze_175);  mul_49 = unsqueeze_175 = None
        unsqueeze_176: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg112_1, -1);  arg112_1 = None
        unsqueeze_177: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_176, -1);  unsqueeze_176 = None
        add_54: "f32[4, 240, 14, 14]" = torch.ops.aten.add.Tensor(mul_50, unsqueeze_177);  mul_50 = unsqueeze_177 = None
        add_55: "f32[4, 240, 14, 14]" = torch.ops.aten.add.Tensor(add_54, 3)
        clamp_min_5: "f32[4, 240, 14, 14]" = torch.ops.aten.clamp_min.default(add_55, 0);  add_55 = None
        clamp_max_5: "f32[4, 240, 14, 14]" = torch.ops.aten.clamp_max.default(clamp_min_5, 6);  clamp_min_5 = None
        mul_51: "f32[4, 240, 14, 14]" = torch.ops.aten.mul.Tensor(add_54, clamp_max_5);  add_54 = clamp_max_5 = None
        div_5: "f32[4, 240, 14, 14]" = torch.ops.aten.div.Tensor(mul_51, 6);  mul_51 = None
        convolution_20: "f32[4, 80, 14, 14]" = torch.ops.aten.convolution.default(div_5, arg113_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_5 = arg113_1 = None
        unsqueeze_178: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg114_1, -1);  arg114_1 = None
        unsqueeze_179: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_178, -1);  unsqueeze_178 = None
        sub_20: "f32[4, 80, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_20, unsqueeze_179);  convolution_20 = unsqueeze_179 = None
        add_56: "f32[80]" = torch.ops.aten.add.Tensor(arg115_1, 0.001);  arg115_1 = None
        rsqrt_20: "f32[80]" = torch.ops.aten.rsqrt.default(add_56);  add_56 = None
        unsqueeze_180: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_20, -1);  rsqrt_20 = None
        unsqueeze_181: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_180, -1);  unsqueeze_180 = None
        mul_52: "f32[4, 80, 14, 14]" = torch.ops.aten.mul.Tensor(sub_20, unsqueeze_181);  sub_20 = unsqueeze_181 = None
        unsqueeze_182: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg116_1, -1);  arg116_1 = None
        unsqueeze_183: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_182, -1);  unsqueeze_182 = None
        mul_53: "f32[4, 80, 14, 14]" = torch.ops.aten.mul.Tensor(mul_52, unsqueeze_183);  mul_52 = unsqueeze_183 = None
        unsqueeze_184: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg117_1, -1);  arg117_1 = None
        unsqueeze_185: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_184, -1);  unsqueeze_184 = None
        add_57: "f32[4, 80, 14, 14]" = torch.ops.aten.add.Tensor(mul_53, unsqueeze_185);  mul_53 = unsqueeze_185 = None
        convolution_21: "f32[4, 200, 14, 14]" = torch.ops.aten.convolution.default(add_57, arg118_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg118_1 = None
        unsqueeze_186: "f32[200, 1]" = torch.ops.aten.unsqueeze.default(arg119_1, -1);  arg119_1 = None
        unsqueeze_187: "f32[200, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_186, -1);  unsqueeze_186 = None
        sub_21: "f32[4, 200, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_21, unsqueeze_187);  convolution_21 = unsqueeze_187 = None
        add_58: "f32[200]" = torch.ops.aten.add.Tensor(arg120_1, 0.001);  arg120_1 = None
        rsqrt_21: "f32[200]" = torch.ops.aten.rsqrt.default(add_58);  add_58 = None
        unsqueeze_188: "f32[200, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_21, -1);  rsqrt_21 = None
        unsqueeze_189: "f32[200, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_188, -1);  unsqueeze_188 = None
        mul_54: "f32[4, 200, 14, 14]" = torch.ops.aten.mul.Tensor(sub_21, unsqueeze_189);  sub_21 = unsqueeze_189 = None
        unsqueeze_190: "f32[200, 1]" = torch.ops.aten.unsqueeze.default(arg121_1, -1);  arg121_1 = None
        unsqueeze_191: "f32[200, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_190, -1);  unsqueeze_190 = None
        mul_55: "f32[4, 200, 14, 14]" = torch.ops.aten.mul.Tensor(mul_54, unsqueeze_191);  mul_54 = unsqueeze_191 = None
        unsqueeze_192: "f32[200, 1]" = torch.ops.aten.unsqueeze.default(arg122_1, -1);  arg122_1 = None
        unsqueeze_193: "f32[200, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_192, -1);  unsqueeze_192 = None
        add_59: "f32[4, 200, 14, 14]" = torch.ops.aten.add.Tensor(mul_55, unsqueeze_193);  mul_55 = unsqueeze_193 = None
        add_60: "f32[4, 200, 14, 14]" = torch.ops.aten.add.Tensor(add_59, 3)
        clamp_min_6: "f32[4, 200, 14, 14]" = torch.ops.aten.clamp_min.default(add_60, 0);  add_60 = None
        clamp_max_6: "f32[4, 200, 14, 14]" = torch.ops.aten.clamp_max.default(clamp_min_6, 6);  clamp_min_6 = None
        mul_56: "f32[4, 200, 14, 14]" = torch.ops.aten.mul.Tensor(add_59, clamp_max_6);  add_59 = clamp_max_6 = None
        div_6: "f32[4, 200, 14, 14]" = torch.ops.aten.div.Tensor(mul_56, 6);  mul_56 = None
        convolution_22: "f32[4, 200, 14, 14]" = torch.ops.aten.convolution.default(div_6, arg123_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 200);  div_6 = arg123_1 = None
        unsqueeze_194: "f32[200, 1]" = torch.ops.aten.unsqueeze.default(arg124_1, -1);  arg124_1 = None
        unsqueeze_195: "f32[200, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_194, -1);  unsqueeze_194 = None
        sub_22: "f32[4, 200, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_22, unsqueeze_195);  convolution_22 = unsqueeze_195 = None
        add_61: "f32[200]" = torch.ops.aten.add.Tensor(arg125_1, 0.001);  arg125_1 = None
        rsqrt_22: "f32[200]" = torch.ops.aten.rsqrt.default(add_61);  add_61 = None
        unsqueeze_196: "f32[200, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_22, -1);  rsqrt_22 = None
        unsqueeze_197: "f32[200, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_196, -1);  unsqueeze_196 = None
        mul_57: "f32[4, 200, 14, 14]" = torch.ops.aten.mul.Tensor(sub_22, unsqueeze_197);  sub_22 = unsqueeze_197 = None
        unsqueeze_198: "f32[200, 1]" = torch.ops.aten.unsqueeze.default(arg126_1, -1);  arg126_1 = None
        unsqueeze_199: "f32[200, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_198, -1);  unsqueeze_198 = None
        mul_58: "f32[4, 200, 14, 14]" = torch.ops.aten.mul.Tensor(mul_57, unsqueeze_199);  mul_57 = unsqueeze_199 = None
        unsqueeze_200: "f32[200, 1]" = torch.ops.aten.unsqueeze.default(arg127_1, -1);  arg127_1 = None
        unsqueeze_201: "f32[200, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_200, -1);  unsqueeze_200 = None
        add_62: "f32[4, 200, 14, 14]" = torch.ops.aten.add.Tensor(mul_58, unsqueeze_201);  mul_58 = unsqueeze_201 = None
        add_63: "f32[4, 200, 14, 14]" = torch.ops.aten.add.Tensor(add_62, 3)
        clamp_min_7: "f32[4, 200, 14, 14]" = torch.ops.aten.clamp_min.default(add_63, 0);  add_63 = None
        clamp_max_7: "f32[4, 200, 14, 14]" = torch.ops.aten.clamp_max.default(clamp_min_7, 6);  clamp_min_7 = None
        mul_59: "f32[4, 200, 14, 14]" = torch.ops.aten.mul.Tensor(add_62, clamp_max_7);  add_62 = clamp_max_7 = None
        div_7: "f32[4, 200, 14, 14]" = torch.ops.aten.div.Tensor(mul_59, 6);  mul_59 = None
        convolution_23: "f32[4, 80, 14, 14]" = torch.ops.aten.convolution.default(div_7, arg128_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_7 = arg128_1 = None
        unsqueeze_202: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg129_1, -1);  arg129_1 = None
        unsqueeze_203: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_202, -1);  unsqueeze_202 = None
        sub_23: "f32[4, 80, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_23, unsqueeze_203);  convolution_23 = unsqueeze_203 = None
        add_64: "f32[80]" = torch.ops.aten.add.Tensor(arg130_1, 0.001);  arg130_1 = None
        rsqrt_23: "f32[80]" = torch.ops.aten.rsqrt.default(add_64);  add_64 = None
        unsqueeze_204: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_23, -1);  rsqrt_23 = None
        unsqueeze_205: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_204, -1);  unsqueeze_204 = None
        mul_60: "f32[4, 80, 14, 14]" = torch.ops.aten.mul.Tensor(sub_23, unsqueeze_205);  sub_23 = unsqueeze_205 = None
        unsqueeze_206: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg131_1, -1);  arg131_1 = None
        unsqueeze_207: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_206, -1);  unsqueeze_206 = None
        mul_61: "f32[4, 80, 14, 14]" = torch.ops.aten.mul.Tensor(mul_60, unsqueeze_207);  mul_60 = unsqueeze_207 = None
        unsqueeze_208: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg132_1, -1);  arg132_1 = None
        unsqueeze_209: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_208, -1);  unsqueeze_208 = None
        add_65: "f32[4, 80, 14, 14]" = torch.ops.aten.add.Tensor(mul_61, unsqueeze_209);  mul_61 = unsqueeze_209 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:114 in forward, code: result += input
        add_66: "f32[4, 80, 14, 14]" = torch.ops.aten.add.Tensor(add_65, add_57);  add_65 = add_57 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        convolution_24: "f32[4, 184, 14, 14]" = torch.ops.aten.convolution.default(add_66, arg133_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg133_1 = None
        unsqueeze_210: "f32[184, 1]" = torch.ops.aten.unsqueeze.default(arg134_1, -1);  arg134_1 = None
        unsqueeze_211: "f32[184, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_210, -1);  unsqueeze_210 = None
        sub_24: "f32[4, 184, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_24, unsqueeze_211);  convolution_24 = unsqueeze_211 = None
        add_67: "f32[184]" = torch.ops.aten.add.Tensor(arg135_1, 0.001);  arg135_1 = None
        rsqrt_24: "f32[184]" = torch.ops.aten.rsqrt.default(add_67);  add_67 = None
        unsqueeze_212: "f32[184, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_24, -1);  rsqrt_24 = None
        unsqueeze_213: "f32[184, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_212, -1);  unsqueeze_212 = None
        mul_62: "f32[4, 184, 14, 14]" = torch.ops.aten.mul.Tensor(sub_24, unsqueeze_213);  sub_24 = unsqueeze_213 = None
        unsqueeze_214: "f32[184, 1]" = torch.ops.aten.unsqueeze.default(arg136_1, -1);  arg136_1 = None
        unsqueeze_215: "f32[184, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_214, -1);  unsqueeze_214 = None
        mul_63: "f32[4, 184, 14, 14]" = torch.ops.aten.mul.Tensor(mul_62, unsqueeze_215);  mul_62 = unsqueeze_215 = None
        unsqueeze_216: "f32[184, 1]" = torch.ops.aten.unsqueeze.default(arg137_1, -1);  arg137_1 = None
        unsqueeze_217: "f32[184, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_216, -1);  unsqueeze_216 = None
        add_68: "f32[4, 184, 14, 14]" = torch.ops.aten.add.Tensor(mul_63, unsqueeze_217);  mul_63 = unsqueeze_217 = None
        add_69: "f32[4, 184, 14, 14]" = torch.ops.aten.add.Tensor(add_68, 3)
        clamp_min_8: "f32[4, 184, 14, 14]" = torch.ops.aten.clamp_min.default(add_69, 0);  add_69 = None
        clamp_max_8: "f32[4, 184, 14, 14]" = torch.ops.aten.clamp_max.default(clamp_min_8, 6);  clamp_min_8 = None
        mul_64: "f32[4, 184, 14, 14]" = torch.ops.aten.mul.Tensor(add_68, clamp_max_8);  add_68 = clamp_max_8 = None
        div_8: "f32[4, 184, 14, 14]" = torch.ops.aten.div.Tensor(mul_64, 6);  mul_64 = None
        convolution_25: "f32[4, 184, 14, 14]" = torch.ops.aten.convolution.default(div_8, arg138_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 184);  div_8 = arg138_1 = None
        unsqueeze_218: "f32[184, 1]" = torch.ops.aten.unsqueeze.default(arg139_1, -1);  arg139_1 = None
        unsqueeze_219: "f32[184, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_218, -1);  unsqueeze_218 = None
        sub_25: "f32[4, 184, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_25, unsqueeze_219);  convolution_25 = unsqueeze_219 = None
        add_70: "f32[184]" = torch.ops.aten.add.Tensor(arg140_1, 0.001);  arg140_1 = None
        rsqrt_25: "f32[184]" = torch.ops.aten.rsqrt.default(add_70);  add_70 = None
        unsqueeze_220: "f32[184, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_25, -1);  rsqrt_25 = None
        unsqueeze_221: "f32[184, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_220, -1);  unsqueeze_220 = None
        mul_65: "f32[4, 184, 14, 14]" = torch.ops.aten.mul.Tensor(sub_25, unsqueeze_221);  sub_25 = unsqueeze_221 = None
        unsqueeze_222: "f32[184, 1]" = torch.ops.aten.unsqueeze.default(arg141_1, -1);  arg141_1 = None
        unsqueeze_223: "f32[184, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_222, -1);  unsqueeze_222 = None
        mul_66: "f32[4, 184, 14, 14]" = torch.ops.aten.mul.Tensor(mul_65, unsqueeze_223);  mul_65 = unsqueeze_223 = None
        unsqueeze_224: "f32[184, 1]" = torch.ops.aten.unsqueeze.default(arg142_1, -1);  arg142_1 = None
        unsqueeze_225: "f32[184, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_224, -1);  unsqueeze_224 = None
        add_71: "f32[4, 184, 14, 14]" = torch.ops.aten.add.Tensor(mul_66, unsqueeze_225);  mul_66 = unsqueeze_225 = None
        add_72: "f32[4, 184, 14, 14]" = torch.ops.aten.add.Tensor(add_71, 3)
        clamp_min_9: "f32[4, 184, 14, 14]" = torch.ops.aten.clamp_min.default(add_72, 0);  add_72 = None
        clamp_max_9: "f32[4, 184, 14, 14]" = torch.ops.aten.clamp_max.default(clamp_min_9, 6);  clamp_min_9 = None
        mul_67: "f32[4, 184, 14, 14]" = torch.ops.aten.mul.Tensor(add_71, clamp_max_9);  add_71 = clamp_max_9 = None
        div_9: "f32[4, 184, 14, 14]" = torch.ops.aten.div.Tensor(mul_67, 6);  mul_67 = None
        convolution_26: "f32[4, 80, 14, 14]" = torch.ops.aten.convolution.default(div_9, arg143_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_9 = arg143_1 = None
        unsqueeze_226: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg144_1, -1);  arg144_1 = None
        unsqueeze_227: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_226, -1);  unsqueeze_226 = None
        sub_26: "f32[4, 80, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_26, unsqueeze_227);  convolution_26 = unsqueeze_227 = None
        add_73: "f32[80]" = torch.ops.aten.add.Tensor(arg145_1, 0.001);  arg145_1 = None
        rsqrt_26: "f32[80]" = torch.ops.aten.rsqrt.default(add_73);  add_73 = None
        unsqueeze_228: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_26, -1);  rsqrt_26 = None
        unsqueeze_229: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_228, -1);  unsqueeze_228 = None
        mul_68: "f32[4, 80, 14, 14]" = torch.ops.aten.mul.Tensor(sub_26, unsqueeze_229);  sub_26 = unsqueeze_229 = None
        unsqueeze_230: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg146_1, -1);  arg146_1 = None
        unsqueeze_231: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_230, -1);  unsqueeze_230 = None
        mul_69: "f32[4, 80, 14, 14]" = torch.ops.aten.mul.Tensor(mul_68, unsqueeze_231);  mul_68 = unsqueeze_231 = None
        unsqueeze_232: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg147_1, -1);  arg147_1 = None
        unsqueeze_233: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_232, -1);  unsqueeze_232 = None
        add_74: "f32[4, 80, 14, 14]" = torch.ops.aten.add.Tensor(mul_69, unsqueeze_233);  mul_69 = unsqueeze_233 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:114 in forward, code: result += input
        add_75: "f32[4, 80, 14, 14]" = torch.ops.aten.add.Tensor(add_74, add_66);  add_74 = add_66 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        convolution_27: "f32[4, 184, 14, 14]" = torch.ops.aten.convolution.default(add_75, arg148_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg148_1 = None
        unsqueeze_234: "f32[184, 1]" = torch.ops.aten.unsqueeze.default(arg149_1, -1);  arg149_1 = None
        unsqueeze_235: "f32[184, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_234, -1);  unsqueeze_234 = None
        sub_27: "f32[4, 184, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_27, unsqueeze_235);  convolution_27 = unsqueeze_235 = None
        add_76: "f32[184]" = torch.ops.aten.add.Tensor(arg150_1, 0.001);  arg150_1 = None
        rsqrt_27: "f32[184]" = torch.ops.aten.rsqrt.default(add_76);  add_76 = None
        unsqueeze_236: "f32[184, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_27, -1);  rsqrt_27 = None
        unsqueeze_237: "f32[184, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_236, -1);  unsqueeze_236 = None
        mul_70: "f32[4, 184, 14, 14]" = torch.ops.aten.mul.Tensor(sub_27, unsqueeze_237);  sub_27 = unsqueeze_237 = None
        unsqueeze_238: "f32[184, 1]" = torch.ops.aten.unsqueeze.default(arg151_1, -1);  arg151_1 = None
        unsqueeze_239: "f32[184, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_238, -1);  unsqueeze_238 = None
        mul_71: "f32[4, 184, 14, 14]" = torch.ops.aten.mul.Tensor(mul_70, unsqueeze_239);  mul_70 = unsqueeze_239 = None
        unsqueeze_240: "f32[184, 1]" = torch.ops.aten.unsqueeze.default(arg152_1, -1);  arg152_1 = None
        unsqueeze_241: "f32[184, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_240, -1);  unsqueeze_240 = None
        add_77: "f32[4, 184, 14, 14]" = torch.ops.aten.add.Tensor(mul_71, unsqueeze_241);  mul_71 = unsqueeze_241 = None
        add_78: "f32[4, 184, 14, 14]" = torch.ops.aten.add.Tensor(add_77, 3)
        clamp_min_10: "f32[4, 184, 14, 14]" = torch.ops.aten.clamp_min.default(add_78, 0);  add_78 = None
        clamp_max_10: "f32[4, 184, 14, 14]" = torch.ops.aten.clamp_max.default(clamp_min_10, 6);  clamp_min_10 = None
        mul_72: "f32[4, 184, 14, 14]" = torch.ops.aten.mul.Tensor(add_77, clamp_max_10);  add_77 = clamp_max_10 = None
        div_10: "f32[4, 184, 14, 14]" = torch.ops.aten.div.Tensor(mul_72, 6);  mul_72 = None
        convolution_28: "f32[4, 184, 14, 14]" = torch.ops.aten.convolution.default(div_10, arg153_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 184);  div_10 = arg153_1 = None
        unsqueeze_242: "f32[184, 1]" = torch.ops.aten.unsqueeze.default(arg154_1, -1);  arg154_1 = None
        unsqueeze_243: "f32[184, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_242, -1);  unsqueeze_242 = None
        sub_28: "f32[4, 184, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_28, unsqueeze_243);  convolution_28 = unsqueeze_243 = None
        add_79: "f32[184]" = torch.ops.aten.add.Tensor(arg155_1, 0.001);  arg155_1 = None
        rsqrt_28: "f32[184]" = torch.ops.aten.rsqrt.default(add_79);  add_79 = None
        unsqueeze_244: "f32[184, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_28, -1);  rsqrt_28 = None
        unsqueeze_245: "f32[184, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_244, -1);  unsqueeze_244 = None
        mul_73: "f32[4, 184, 14, 14]" = torch.ops.aten.mul.Tensor(sub_28, unsqueeze_245);  sub_28 = unsqueeze_245 = None
        unsqueeze_246: "f32[184, 1]" = torch.ops.aten.unsqueeze.default(arg156_1, -1);  arg156_1 = None
        unsqueeze_247: "f32[184, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_246, -1);  unsqueeze_246 = None
        mul_74: "f32[4, 184, 14, 14]" = torch.ops.aten.mul.Tensor(mul_73, unsqueeze_247);  mul_73 = unsqueeze_247 = None
        unsqueeze_248: "f32[184, 1]" = torch.ops.aten.unsqueeze.default(arg157_1, -1);  arg157_1 = None
        unsqueeze_249: "f32[184, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_248, -1);  unsqueeze_248 = None
        add_80: "f32[4, 184, 14, 14]" = torch.ops.aten.add.Tensor(mul_74, unsqueeze_249);  mul_74 = unsqueeze_249 = None
        add_81: "f32[4, 184, 14, 14]" = torch.ops.aten.add.Tensor(add_80, 3)
        clamp_min_11: "f32[4, 184, 14, 14]" = torch.ops.aten.clamp_min.default(add_81, 0);  add_81 = None
        clamp_max_11: "f32[4, 184, 14, 14]" = torch.ops.aten.clamp_max.default(clamp_min_11, 6);  clamp_min_11 = None
        mul_75: "f32[4, 184, 14, 14]" = torch.ops.aten.mul.Tensor(add_80, clamp_max_11);  add_80 = clamp_max_11 = None
        div_11: "f32[4, 184, 14, 14]" = torch.ops.aten.div.Tensor(mul_75, 6);  mul_75 = None
        convolution_29: "f32[4, 80, 14, 14]" = torch.ops.aten.convolution.default(div_11, arg158_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_11 = arg158_1 = None
        unsqueeze_250: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg159_1, -1);  arg159_1 = None
        unsqueeze_251: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_250, -1);  unsqueeze_250 = None
        sub_29: "f32[4, 80, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_29, unsqueeze_251);  convolution_29 = unsqueeze_251 = None
        add_82: "f32[80]" = torch.ops.aten.add.Tensor(arg160_1, 0.001);  arg160_1 = None
        rsqrt_29: "f32[80]" = torch.ops.aten.rsqrt.default(add_82);  add_82 = None
        unsqueeze_252: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_29, -1);  rsqrt_29 = None
        unsqueeze_253: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_252, -1);  unsqueeze_252 = None
        mul_76: "f32[4, 80, 14, 14]" = torch.ops.aten.mul.Tensor(sub_29, unsqueeze_253);  sub_29 = unsqueeze_253 = None
        unsqueeze_254: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg161_1, -1);  arg161_1 = None
        unsqueeze_255: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_254, -1);  unsqueeze_254 = None
        mul_77: "f32[4, 80, 14, 14]" = torch.ops.aten.mul.Tensor(mul_76, unsqueeze_255);  mul_76 = unsqueeze_255 = None
        unsqueeze_256: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg162_1, -1);  arg162_1 = None
        unsqueeze_257: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_256, -1);  unsqueeze_256 = None
        add_83: "f32[4, 80, 14, 14]" = torch.ops.aten.add.Tensor(mul_77, unsqueeze_257);  mul_77 = unsqueeze_257 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:114 in forward, code: result += input
        add_84: "f32[4, 80, 14, 14]" = torch.ops.aten.add.Tensor(add_83, add_75);  add_83 = add_75 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        convolution_30: "f32[4, 480, 14, 14]" = torch.ops.aten.convolution.default(add_84, arg163_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_84 = arg163_1 = None
        unsqueeze_258: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg164_1, -1);  arg164_1 = None
        unsqueeze_259: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_258, -1);  unsqueeze_258 = None
        sub_30: "f32[4, 480, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_30, unsqueeze_259);  convolution_30 = unsqueeze_259 = None
        add_85: "f32[480]" = torch.ops.aten.add.Tensor(arg165_1, 0.001);  arg165_1 = None
        rsqrt_30: "f32[480]" = torch.ops.aten.rsqrt.default(add_85);  add_85 = None
        unsqueeze_260: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_30, -1);  rsqrt_30 = None
        unsqueeze_261: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_260, -1);  unsqueeze_260 = None
        mul_78: "f32[4, 480, 14, 14]" = torch.ops.aten.mul.Tensor(sub_30, unsqueeze_261);  sub_30 = unsqueeze_261 = None
        unsqueeze_262: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg166_1, -1);  arg166_1 = None
        unsqueeze_263: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_262, -1);  unsqueeze_262 = None
        mul_79: "f32[4, 480, 14, 14]" = torch.ops.aten.mul.Tensor(mul_78, unsqueeze_263);  mul_78 = unsqueeze_263 = None
        unsqueeze_264: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg167_1, -1);  arg167_1 = None
        unsqueeze_265: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_264, -1);  unsqueeze_264 = None
        add_86: "f32[4, 480, 14, 14]" = torch.ops.aten.add.Tensor(mul_79, unsqueeze_265);  mul_79 = unsqueeze_265 = None
        add_87: "f32[4, 480, 14, 14]" = torch.ops.aten.add.Tensor(add_86, 3)
        clamp_min_12: "f32[4, 480, 14, 14]" = torch.ops.aten.clamp_min.default(add_87, 0);  add_87 = None
        clamp_max_12: "f32[4, 480, 14, 14]" = torch.ops.aten.clamp_max.default(clamp_min_12, 6);  clamp_min_12 = None
        mul_80: "f32[4, 480, 14, 14]" = torch.ops.aten.mul.Tensor(add_86, clamp_max_12);  add_86 = clamp_max_12 = None
        div_12: "f32[4, 480, 14, 14]" = torch.ops.aten.div.Tensor(mul_80, 6);  mul_80 = None
        convolution_31: "f32[4, 480, 14, 14]" = torch.ops.aten.convolution.default(div_12, arg168_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 480);  div_12 = arg168_1 = None
        unsqueeze_266: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg169_1, -1);  arg169_1 = None
        unsqueeze_267: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_266, -1);  unsqueeze_266 = None
        sub_31: "f32[4, 480, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_31, unsqueeze_267);  convolution_31 = unsqueeze_267 = None
        add_88: "f32[480]" = torch.ops.aten.add.Tensor(arg170_1, 0.001);  arg170_1 = None
        rsqrt_31: "f32[480]" = torch.ops.aten.rsqrt.default(add_88);  add_88 = None
        unsqueeze_268: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_31, -1);  rsqrt_31 = None
        unsqueeze_269: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_268, -1);  unsqueeze_268 = None
        mul_81: "f32[4, 480, 14, 14]" = torch.ops.aten.mul.Tensor(sub_31, unsqueeze_269);  sub_31 = unsqueeze_269 = None
        unsqueeze_270: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg171_1, -1);  arg171_1 = None
        unsqueeze_271: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_270, -1);  unsqueeze_270 = None
        mul_82: "f32[4, 480, 14, 14]" = torch.ops.aten.mul.Tensor(mul_81, unsqueeze_271);  mul_81 = unsqueeze_271 = None
        unsqueeze_272: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg172_1, -1);  arg172_1 = None
        unsqueeze_273: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_272, -1);  unsqueeze_272 = None
        add_89: "f32[4, 480, 14, 14]" = torch.ops.aten.add.Tensor(mul_82, unsqueeze_273);  mul_82 = unsqueeze_273 = None
        add_90: "f32[4, 480, 14, 14]" = torch.ops.aten.add.Tensor(add_89, 3)
        clamp_min_13: "f32[4, 480, 14, 14]" = torch.ops.aten.clamp_min.default(add_90, 0);  add_90 = None
        clamp_max_13: "f32[4, 480, 14, 14]" = torch.ops.aten.clamp_max.default(clamp_min_13, 6);  clamp_min_13 = None
        mul_83: "f32[4, 480, 14, 14]" = torch.ops.aten.mul.Tensor(add_89, clamp_max_13);  add_89 = clamp_max_13 = None
        div_13: "f32[4, 480, 14, 14]" = torch.ops.aten.div.Tensor(mul_83, 6);  mul_83 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_3: "f32[4, 480, 1, 1]" = torch.ops.aten.mean.dim(div_13, [-1, -2], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_12: "f32[4, 480]" = torch.ops.aten.reshape.default(mean_3, [4, 480]);  mean_3 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_274: "f32[4, 1, 480]" = torch.ops.aten.unsqueeze.default(view_12, 1);  view_12 = None
        view_13: "f32[120, 480]" = torch.ops.aten.reshape.default(arg173_1, [120, 480]);  arg173_1 = None
        mul_84: "f32[4, 120, 480]" = torch.ops.aten.mul.Tensor(unsqueeze_274, view_13);  unsqueeze_274 = view_13 = None
        sum_7: "f32[4, 120]" = torch.ops.aten.sum.dim_IntList(mul_84, [-1]);  mul_84 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_91: "f32[4, 120]" = torch.ops.aten.add.Tensor(sum_7, arg174_1);  sum_7 = arg174_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_275: "f32[4, 120, 1]" = torch.ops.aten.unsqueeze.default(add_91, 2);  add_91 = None
        unsqueeze_276: "f32[4, 120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_275, 3);  unsqueeze_275 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        relu_14: "f32[4, 120, 1, 1]" = torch.ops.aten.relu.default(unsqueeze_276);  unsqueeze_276 = None

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_14: "f32[4, 120]" = torch.ops.aten.reshape.default(relu_14, [4, 120]);  relu_14 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_277: "f32[4, 1, 120]" = torch.ops.aten.unsqueeze.default(view_14, 1);  view_14 = None
        view_15: "f32[480, 120]" = torch.ops.aten.reshape.default(arg175_1, [480, 120]);  arg175_1 = None
        mul_85: "f32[4, 480, 120]" = torch.ops.aten.mul.Tensor(unsqueeze_277, view_15);  unsqueeze_277 = view_15 = None
        sum_8: "f32[4, 480]" = torch.ops.aten.sum.dim_IntList(mul_85, [-1]);  mul_85 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_92: "f32[4, 480]" = torch.ops.aten.add.Tensor(sum_8, arg176_1);  sum_8 = arg176_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_278: "f32[4, 480, 1]" = torch.ops.aten.unsqueeze.default(add_92, 2);  add_92 = None
        unsqueeze_279: "f32[4, 480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_278, 3);  unsqueeze_278 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        add_93: "f32[4, 480, 1, 1]" = torch.ops.aten.add.Tensor(unsqueeze_279, 3);  unsqueeze_279 = None
        clamp_min_14: "f32[4, 480, 1, 1]" = torch.ops.aten.clamp_min.default(add_93, 0);  add_93 = None
        clamp_max_14: "f32[4, 480, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_14, 6);  clamp_min_14 = None
        div_14: "f32[4, 480, 1, 1]" = torch.ops.aten.div.Tensor(clamp_max_14, 6);  clamp_max_14 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_86: "f32[4, 480, 14, 14]" = torch.ops.aten.mul.Tensor(div_14, div_13);  div_14 = div_13 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        convolution_32: "f32[4, 112, 14, 14]" = torch.ops.aten.convolution.default(mul_86, arg177_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_86 = arg177_1 = None
        unsqueeze_280: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(arg178_1, -1);  arg178_1 = None
        unsqueeze_281: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_280, -1);  unsqueeze_280 = None
        sub_32: "f32[4, 112, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_32, unsqueeze_281);  convolution_32 = unsqueeze_281 = None
        add_94: "f32[112]" = torch.ops.aten.add.Tensor(arg179_1, 0.001);  arg179_1 = None
        rsqrt_32: "f32[112]" = torch.ops.aten.rsqrt.default(add_94);  add_94 = None
        unsqueeze_282: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_32, -1);  rsqrt_32 = None
        unsqueeze_283: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_282, -1);  unsqueeze_282 = None
        mul_87: "f32[4, 112, 14, 14]" = torch.ops.aten.mul.Tensor(sub_32, unsqueeze_283);  sub_32 = unsqueeze_283 = None
        unsqueeze_284: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(arg180_1, -1);  arg180_1 = None
        unsqueeze_285: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_284, -1);  unsqueeze_284 = None
        mul_88: "f32[4, 112, 14, 14]" = torch.ops.aten.mul.Tensor(mul_87, unsqueeze_285);  mul_87 = unsqueeze_285 = None
        unsqueeze_286: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(arg181_1, -1);  arg181_1 = None
        unsqueeze_287: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_286, -1);  unsqueeze_286 = None
        add_95: "f32[4, 112, 14, 14]" = torch.ops.aten.add.Tensor(mul_88, unsqueeze_287);  mul_88 = unsqueeze_287 = None
        convolution_33: "f32[4, 672, 14, 14]" = torch.ops.aten.convolution.default(add_95, arg182_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg182_1 = None
        unsqueeze_288: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg183_1, -1);  arg183_1 = None
        unsqueeze_289: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_288, -1);  unsqueeze_288 = None
        sub_33: "f32[4, 672, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_33, unsqueeze_289);  convolution_33 = unsqueeze_289 = None
        add_96: "f32[672]" = torch.ops.aten.add.Tensor(arg184_1, 0.001);  arg184_1 = None
        rsqrt_33: "f32[672]" = torch.ops.aten.rsqrt.default(add_96);  add_96 = None
        unsqueeze_290: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_33, -1);  rsqrt_33 = None
        unsqueeze_291: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_290, -1);  unsqueeze_290 = None
        mul_89: "f32[4, 672, 14, 14]" = torch.ops.aten.mul.Tensor(sub_33, unsqueeze_291);  sub_33 = unsqueeze_291 = None
        unsqueeze_292: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg185_1, -1);  arg185_1 = None
        unsqueeze_293: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_292, -1);  unsqueeze_292 = None
        mul_90: "f32[4, 672, 14, 14]" = torch.ops.aten.mul.Tensor(mul_89, unsqueeze_293);  mul_89 = unsqueeze_293 = None
        unsqueeze_294: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg186_1, -1);  arg186_1 = None
        unsqueeze_295: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_294, -1);  unsqueeze_294 = None
        add_97: "f32[4, 672, 14, 14]" = torch.ops.aten.add.Tensor(mul_90, unsqueeze_295);  mul_90 = unsqueeze_295 = None
        add_98: "f32[4, 672, 14, 14]" = torch.ops.aten.add.Tensor(add_97, 3)
        clamp_min_15: "f32[4, 672, 14, 14]" = torch.ops.aten.clamp_min.default(add_98, 0);  add_98 = None
        clamp_max_15: "f32[4, 672, 14, 14]" = torch.ops.aten.clamp_max.default(clamp_min_15, 6);  clamp_min_15 = None
        mul_91: "f32[4, 672, 14, 14]" = torch.ops.aten.mul.Tensor(add_97, clamp_max_15);  add_97 = clamp_max_15 = None
        div_15: "f32[4, 672, 14, 14]" = torch.ops.aten.div.Tensor(mul_91, 6);  mul_91 = None
        convolution_34: "f32[4, 672, 14, 14]" = torch.ops.aten.convolution.default(div_15, arg187_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 672);  div_15 = arg187_1 = None
        unsqueeze_296: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg188_1, -1);  arg188_1 = None
        unsqueeze_297: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_296, -1);  unsqueeze_296 = None
        sub_34: "f32[4, 672, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_34, unsqueeze_297);  convolution_34 = unsqueeze_297 = None
        add_99: "f32[672]" = torch.ops.aten.add.Tensor(arg189_1, 0.001);  arg189_1 = None
        rsqrt_34: "f32[672]" = torch.ops.aten.rsqrt.default(add_99);  add_99 = None
        unsqueeze_298: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_34, -1);  rsqrt_34 = None
        unsqueeze_299: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_298, -1);  unsqueeze_298 = None
        mul_92: "f32[4, 672, 14, 14]" = torch.ops.aten.mul.Tensor(sub_34, unsqueeze_299);  sub_34 = unsqueeze_299 = None
        unsqueeze_300: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg190_1, -1);  arg190_1 = None
        unsqueeze_301: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_300, -1);  unsqueeze_300 = None
        mul_93: "f32[4, 672, 14, 14]" = torch.ops.aten.mul.Tensor(mul_92, unsqueeze_301);  mul_92 = unsqueeze_301 = None
        unsqueeze_302: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg191_1, -1);  arg191_1 = None
        unsqueeze_303: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_302, -1);  unsqueeze_302 = None
        add_100: "f32[4, 672, 14, 14]" = torch.ops.aten.add.Tensor(mul_93, unsqueeze_303);  mul_93 = unsqueeze_303 = None
        add_101: "f32[4, 672, 14, 14]" = torch.ops.aten.add.Tensor(add_100, 3)
        clamp_min_16: "f32[4, 672, 14, 14]" = torch.ops.aten.clamp_min.default(add_101, 0);  add_101 = None
        clamp_max_16: "f32[4, 672, 14, 14]" = torch.ops.aten.clamp_max.default(clamp_min_16, 6);  clamp_min_16 = None
        mul_94: "f32[4, 672, 14, 14]" = torch.ops.aten.mul.Tensor(add_100, clamp_max_16);  add_100 = clamp_max_16 = None
        div_16: "f32[4, 672, 14, 14]" = torch.ops.aten.div.Tensor(mul_94, 6);  mul_94 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_4: "f32[4, 672, 1, 1]" = torch.ops.aten.mean.dim(div_16, [-1, -2], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_16: "f32[4, 672]" = torch.ops.aten.reshape.default(mean_4, [4, 672]);  mean_4 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_304: "f32[4, 1, 672]" = torch.ops.aten.unsqueeze.default(view_16, 1);  view_16 = None
        view_17: "f32[168, 672]" = torch.ops.aten.reshape.default(arg192_1, [168, 672]);  arg192_1 = None
        mul_95: "f32[4, 168, 672]" = torch.ops.aten.mul.Tensor(unsqueeze_304, view_17);  unsqueeze_304 = view_17 = None
        sum_9: "f32[4, 168]" = torch.ops.aten.sum.dim_IntList(mul_95, [-1]);  mul_95 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_102: "f32[4, 168]" = torch.ops.aten.add.Tensor(sum_9, arg193_1);  sum_9 = arg193_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_305: "f32[4, 168, 1]" = torch.ops.aten.unsqueeze.default(add_102, 2);  add_102 = None
        unsqueeze_306: "f32[4, 168, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_305, 3);  unsqueeze_305 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        relu_15: "f32[4, 168, 1, 1]" = torch.ops.aten.relu.default(unsqueeze_306);  unsqueeze_306 = None

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_18: "f32[4, 168]" = torch.ops.aten.reshape.default(relu_15, [4, 168]);  relu_15 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_307: "f32[4, 1, 168]" = torch.ops.aten.unsqueeze.default(view_18, 1);  view_18 = None
        view_19: "f32[672, 168]" = torch.ops.aten.reshape.default(arg194_1, [672, 168]);  arg194_1 = None
        mul_96: "f32[4, 672, 168]" = torch.ops.aten.mul.Tensor(unsqueeze_307, view_19);  unsqueeze_307 = view_19 = None
        sum_10: "f32[4, 672]" = torch.ops.aten.sum.dim_IntList(mul_96, [-1]);  mul_96 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_103: "f32[4, 672]" = torch.ops.aten.add.Tensor(sum_10, arg195_1);  sum_10 = arg195_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_308: "f32[4, 672, 1]" = torch.ops.aten.unsqueeze.default(add_103, 2);  add_103 = None
        unsqueeze_309: "f32[4, 672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_308, 3);  unsqueeze_308 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        add_104: "f32[4, 672, 1, 1]" = torch.ops.aten.add.Tensor(unsqueeze_309, 3);  unsqueeze_309 = None
        clamp_min_17: "f32[4, 672, 1, 1]" = torch.ops.aten.clamp_min.default(add_104, 0);  add_104 = None
        clamp_max_17: "f32[4, 672, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_17, 6);  clamp_min_17 = None
        div_17: "f32[4, 672, 1, 1]" = torch.ops.aten.div.Tensor(clamp_max_17, 6);  clamp_max_17 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_97: "f32[4, 672, 14, 14]" = torch.ops.aten.mul.Tensor(div_17, div_16);  div_17 = div_16 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        convolution_35: "f32[4, 112, 14, 14]" = torch.ops.aten.convolution.default(mul_97, arg196_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_97 = arg196_1 = None
        unsqueeze_310: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(arg197_1, -1);  arg197_1 = None
        unsqueeze_311: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_310, -1);  unsqueeze_310 = None
        sub_35: "f32[4, 112, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_35, unsqueeze_311);  convolution_35 = unsqueeze_311 = None
        add_105: "f32[112]" = torch.ops.aten.add.Tensor(arg198_1, 0.001);  arg198_1 = None
        rsqrt_35: "f32[112]" = torch.ops.aten.rsqrt.default(add_105);  add_105 = None
        unsqueeze_312: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_35, -1);  rsqrt_35 = None
        unsqueeze_313: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_312, -1);  unsqueeze_312 = None
        mul_98: "f32[4, 112, 14, 14]" = torch.ops.aten.mul.Tensor(sub_35, unsqueeze_313);  sub_35 = unsqueeze_313 = None
        unsqueeze_314: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(arg199_1, -1);  arg199_1 = None
        unsqueeze_315: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_314, -1);  unsqueeze_314 = None
        mul_99: "f32[4, 112, 14, 14]" = torch.ops.aten.mul.Tensor(mul_98, unsqueeze_315);  mul_98 = unsqueeze_315 = None
        unsqueeze_316: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(arg200_1, -1);  arg200_1 = None
        unsqueeze_317: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_316, -1);  unsqueeze_316 = None
        add_106: "f32[4, 112, 14, 14]" = torch.ops.aten.add.Tensor(mul_99, unsqueeze_317);  mul_99 = unsqueeze_317 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:114 in forward, code: result += input
        add_107: "f32[4, 112, 14, 14]" = torch.ops.aten.add.Tensor(add_106, add_95);  add_106 = add_95 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        convolution_36: "f32[4, 672, 14, 14]" = torch.ops.aten.convolution.default(add_107, arg201_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_107 = arg201_1 = None
        unsqueeze_318: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg202_1, -1);  arg202_1 = None
        unsqueeze_319: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_318, -1);  unsqueeze_318 = None
        sub_36: "f32[4, 672, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_36, unsqueeze_319);  convolution_36 = unsqueeze_319 = None
        add_108: "f32[672]" = torch.ops.aten.add.Tensor(arg203_1, 0.001);  arg203_1 = None
        rsqrt_36: "f32[672]" = torch.ops.aten.rsqrt.default(add_108);  add_108 = None
        unsqueeze_320: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_36, -1);  rsqrt_36 = None
        unsqueeze_321: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_320, -1);  unsqueeze_320 = None
        mul_100: "f32[4, 672, 14, 14]" = torch.ops.aten.mul.Tensor(sub_36, unsqueeze_321);  sub_36 = unsqueeze_321 = None
        unsqueeze_322: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg204_1, -1);  arg204_1 = None
        unsqueeze_323: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_322, -1);  unsqueeze_322 = None
        mul_101: "f32[4, 672, 14, 14]" = torch.ops.aten.mul.Tensor(mul_100, unsqueeze_323);  mul_100 = unsqueeze_323 = None
        unsqueeze_324: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg205_1, -1);  arg205_1 = None
        unsqueeze_325: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_324, -1);  unsqueeze_324 = None
        add_109: "f32[4, 672, 14, 14]" = torch.ops.aten.add.Tensor(mul_101, unsqueeze_325);  mul_101 = unsqueeze_325 = None
        add_110: "f32[4, 672, 14, 14]" = torch.ops.aten.add.Tensor(add_109, 3)
        clamp_min_18: "f32[4, 672, 14, 14]" = torch.ops.aten.clamp_min.default(add_110, 0);  add_110 = None
        clamp_max_18: "f32[4, 672, 14, 14]" = torch.ops.aten.clamp_max.default(clamp_min_18, 6);  clamp_min_18 = None
        mul_102: "f32[4, 672, 14, 14]" = torch.ops.aten.mul.Tensor(add_109, clamp_max_18);  add_109 = clamp_max_18 = None
        div_18: "f32[4, 672, 14, 14]" = torch.ops.aten.div.Tensor(mul_102, 6);  mul_102 = None
        convolution_37: "f32[4, 672, 7, 7]" = torch.ops.aten.convolution.default(div_18, arg206_1, None, [2, 2], [2, 2], [1, 1], False, [0, 0], 672);  div_18 = arg206_1 = None
        unsqueeze_326: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg207_1, -1);  arg207_1 = None
        unsqueeze_327: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_326, -1);  unsqueeze_326 = None
        sub_37: "f32[4, 672, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_37, unsqueeze_327);  convolution_37 = unsqueeze_327 = None
        add_111: "f32[672]" = torch.ops.aten.add.Tensor(arg208_1, 0.001);  arg208_1 = None
        rsqrt_37: "f32[672]" = torch.ops.aten.rsqrt.default(add_111);  add_111 = None
        unsqueeze_328: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_37, -1);  rsqrt_37 = None
        unsqueeze_329: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_328, -1);  unsqueeze_328 = None
        mul_103: "f32[4, 672, 7, 7]" = torch.ops.aten.mul.Tensor(sub_37, unsqueeze_329);  sub_37 = unsqueeze_329 = None
        unsqueeze_330: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg209_1, -1);  arg209_1 = None
        unsqueeze_331: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_330, -1);  unsqueeze_330 = None
        mul_104: "f32[4, 672, 7, 7]" = torch.ops.aten.mul.Tensor(mul_103, unsqueeze_331);  mul_103 = unsqueeze_331 = None
        unsqueeze_332: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg210_1, -1);  arg210_1 = None
        unsqueeze_333: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_332, -1);  unsqueeze_332 = None
        add_112: "f32[4, 672, 7, 7]" = torch.ops.aten.add.Tensor(mul_104, unsqueeze_333);  mul_104 = unsqueeze_333 = None
        add_113: "f32[4, 672, 7, 7]" = torch.ops.aten.add.Tensor(add_112, 3)
        clamp_min_19: "f32[4, 672, 7, 7]" = torch.ops.aten.clamp_min.default(add_113, 0);  add_113 = None
        clamp_max_19: "f32[4, 672, 7, 7]" = torch.ops.aten.clamp_max.default(clamp_min_19, 6);  clamp_min_19 = None
        mul_105: "f32[4, 672, 7, 7]" = torch.ops.aten.mul.Tensor(add_112, clamp_max_19);  add_112 = clamp_max_19 = None
        div_19: "f32[4, 672, 7, 7]" = torch.ops.aten.div.Tensor(mul_105, 6);  mul_105 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_5: "f32[4, 672, 1, 1]" = torch.ops.aten.mean.dim(div_19, [-1, -2], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_20: "f32[4, 672]" = torch.ops.aten.reshape.default(mean_5, [4, 672]);  mean_5 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_334: "f32[4, 1, 672]" = torch.ops.aten.unsqueeze.default(view_20, 1);  view_20 = None
        view_21: "f32[168, 672]" = torch.ops.aten.reshape.default(arg211_1, [168, 672]);  arg211_1 = None
        mul_106: "f32[4, 168, 672]" = torch.ops.aten.mul.Tensor(unsqueeze_334, view_21);  unsqueeze_334 = view_21 = None
        sum_11: "f32[4, 168]" = torch.ops.aten.sum.dim_IntList(mul_106, [-1]);  mul_106 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_114: "f32[4, 168]" = torch.ops.aten.add.Tensor(sum_11, arg212_1);  sum_11 = arg212_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_335: "f32[4, 168, 1]" = torch.ops.aten.unsqueeze.default(add_114, 2);  add_114 = None
        unsqueeze_336: "f32[4, 168, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_335, 3);  unsqueeze_335 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        relu_16: "f32[4, 168, 1, 1]" = torch.ops.aten.relu.default(unsqueeze_336);  unsqueeze_336 = None

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_22: "f32[4, 168]" = torch.ops.aten.reshape.default(relu_16, [4, 168]);  relu_16 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_337: "f32[4, 1, 168]" = torch.ops.aten.unsqueeze.default(view_22, 1);  view_22 = None
        view_23: "f32[672, 168]" = torch.ops.aten.reshape.default(arg213_1, [672, 168]);  arg213_1 = None
        mul_107: "f32[4, 672, 168]" = torch.ops.aten.mul.Tensor(unsqueeze_337, view_23);  unsqueeze_337 = view_23 = None
        sum_12: "f32[4, 672]" = torch.ops.aten.sum.dim_IntList(mul_107, [-1]);  mul_107 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_115: "f32[4, 672]" = torch.ops.aten.add.Tensor(sum_12, arg214_1);  sum_12 = arg214_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_338: "f32[4, 672, 1]" = torch.ops.aten.unsqueeze.default(add_115, 2);  add_115 = None
        unsqueeze_339: "f32[4, 672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_338, 3);  unsqueeze_338 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        add_116: "f32[4, 672, 1, 1]" = torch.ops.aten.add.Tensor(unsqueeze_339, 3);  unsqueeze_339 = None
        clamp_min_20: "f32[4, 672, 1, 1]" = torch.ops.aten.clamp_min.default(add_116, 0);  add_116 = None
        clamp_max_20: "f32[4, 672, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_20, 6);  clamp_min_20 = None
        div_20: "f32[4, 672, 1, 1]" = torch.ops.aten.div.Tensor(clamp_max_20, 6);  clamp_max_20 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_108: "f32[4, 672, 7, 7]" = torch.ops.aten.mul.Tensor(div_20, div_19);  div_20 = div_19 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        convolution_38: "f32[4, 160, 7, 7]" = torch.ops.aten.convolution.default(mul_108, arg215_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_108 = arg215_1 = None
        unsqueeze_340: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg216_1, -1);  arg216_1 = None
        unsqueeze_341: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_340, -1);  unsqueeze_340 = None
        sub_38: "f32[4, 160, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_38, unsqueeze_341);  convolution_38 = unsqueeze_341 = None
        add_117: "f32[160]" = torch.ops.aten.add.Tensor(arg217_1, 0.001);  arg217_1 = None
        rsqrt_38: "f32[160]" = torch.ops.aten.rsqrt.default(add_117);  add_117 = None
        unsqueeze_342: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_38, -1);  rsqrt_38 = None
        unsqueeze_343: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_342, -1);  unsqueeze_342 = None
        mul_109: "f32[4, 160, 7, 7]" = torch.ops.aten.mul.Tensor(sub_38, unsqueeze_343);  sub_38 = unsqueeze_343 = None
        unsqueeze_344: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg218_1, -1);  arg218_1 = None
        unsqueeze_345: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_344, -1);  unsqueeze_344 = None
        mul_110: "f32[4, 160, 7, 7]" = torch.ops.aten.mul.Tensor(mul_109, unsqueeze_345);  mul_109 = unsqueeze_345 = None
        unsqueeze_346: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg219_1, -1);  arg219_1 = None
        unsqueeze_347: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_346, -1);  unsqueeze_346 = None
        add_118: "f32[4, 160, 7, 7]" = torch.ops.aten.add.Tensor(mul_110, unsqueeze_347);  mul_110 = unsqueeze_347 = None
        convolution_39: "f32[4, 960, 7, 7]" = torch.ops.aten.convolution.default(add_118, arg220_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg220_1 = None
        unsqueeze_348: "f32[960, 1]" = torch.ops.aten.unsqueeze.default(arg221_1, -1);  arg221_1 = None
        unsqueeze_349: "f32[960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_348, -1);  unsqueeze_348 = None
        sub_39: "f32[4, 960, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_39, unsqueeze_349);  convolution_39 = unsqueeze_349 = None
        add_119: "f32[960]" = torch.ops.aten.add.Tensor(arg222_1, 0.001);  arg222_1 = None
        rsqrt_39: "f32[960]" = torch.ops.aten.rsqrt.default(add_119);  add_119 = None
        unsqueeze_350: "f32[960, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_39, -1);  rsqrt_39 = None
        unsqueeze_351: "f32[960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_350, -1);  unsqueeze_350 = None
        mul_111: "f32[4, 960, 7, 7]" = torch.ops.aten.mul.Tensor(sub_39, unsqueeze_351);  sub_39 = unsqueeze_351 = None
        unsqueeze_352: "f32[960, 1]" = torch.ops.aten.unsqueeze.default(arg223_1, -1);  arg223_1 = None
        unsqueeze_353: "f32[960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_352, -1);  unsqueeze_352 = None
        mul_112: "f32[4, 960, 7, 7]" = torch.ops.aten.mul.Tensor(mul_111, unsqueeze_353);  mul_111 = unsqueeze_353 = None
        unsqueeze_354: "f32[960, 1]" = torch.ops.aten.unsqueeze.default(arg224_1, -1);  arg224_1 = None
        unsqueeze_355: "f32[960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_354, -1);  unsqueeze_354 = None
        add_120: "f32[4, 960, 7, 7]" = torch.ops.aten.add.Tensor(mul_112, unsqueeze_355);  mul_112 = unsqueeze_355 = None
        add_121: "f32[4, 960, 7, 7]" = torch.ops.aten.add.Tensor(add_120, 3)
        clamp_min_21: "f32[4, 960, 7, 7]" = torch.ops.aten.clamp_min.default(add_121, 0);  add_121 = None
        clamp_max_21: "f32[4, 960, 7, 7]" = torch.ops.aten.clamp_max.default(clamp_min_21, 6);  clamp_min_21 = None
        mul_113: "f32[4, 960, 7, 7]" = torch.ops.aten.mul.Tensor(add_120, clamp_max_21);  add_120 = clamp_max_21 = None
        div_21: "f32[4, 960, 7, 7]" = torch.ops.aten.div.Tensor(mul_113, 6);  mul_113 = None
        convolution_40: "f32[4, 960, 7, 7]" = torch.ops.aten.convolution.default(div_21, arg225_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 960);  div_21 = arg225_1 = None
        unsqueeze_356: "f32[960, 1]" = torch.ops.aten.unsqueeze.default(arg226_1, -1);  arg226_1 = None
        unsqueeze_357: "f32[960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_356, -1);  unsqueeze_356 = None
        sub_40: "f32[4, 960, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_40, unsqueeze_357);  convolution_40 = unsqueeze_357 = None
        add_122: "f32[960]" = torch.ops.aten.add.Tensor(arg227_1, 0.001);  arg227_1 = None
        rsqrt_40: "f32[960]" = torch.ops.aten.rsqrt.default(add_122);  add_122 = None
        unsqueeze_358: "f32[960, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_40, -1);  rsqrt_40 = None
        unsqueeze_359: "f32[960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_358, -1);  unsqueeze_358 = None
        mul_114: "f32[4, 960, 7, 7]" = torch.ops.aten.mul.Tensor(sub_40, unsqueeze_359);  sub_40 = unsqueeze_359 = None
        unsqueeze_360: "f32[960, 1]" = torch.ops.aten.unsqueeze.default(arg228_1, -1);  arg228_1 = None
        unsqueeze_361: "f32[960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_360, -1);  unsqueeze_360 = None
        mul_115: "f32[4, 960, 7, 7]" = torch.ops.aten.mul.Tensor(mul_114, unsqueeze_361);  mul_114 = unsqueeze_361 = None
        unsqueeze_362: "f32[960, 1]" = torch.ops.aten.unsqueeze.default(arg229_1, -1);  arg229_1 = None
        unsqueeze_363: "f32[960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_362, -1);  unsqueeze_362 = None
        add_123: "f32[4, 960, 7, 7]" = torch.ops.aten.add.Tensor(mul_115, unsqueeze_363);  mul_115 = unsqueeze_363 = None
        add_124: "f32[4, 960, 7, 7]" = torch.ops.aten.add.Tensor(add_123, 3)
        clamp_min_22: "f32[4, 960, 7, 7]" = torch.ops.aten.clamp_min.default(add_124, 0);  add_124 = None
        clamp_max_22: "f32[4, 960, 7, 7]" = torch.ops.aten.clamp_max.default(clamp_min_22, 6);  clamp_min_22 = None
        mul_116: "f32[4, 960, 7, 7]" = torch.ops.aten.mul.Tensor(add_123, clamp_max_22);  add_123 = clamp_max_22 = None
        div_22: "f32[4, 960, 7, 7]" = torch.ops.aten.div.Tensor(mul_116, 6);  mul_116 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_6: "f32[4, 960, 1, 1]" = torch.ops.aten.mean.dim(div_22, [-1, -2], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_24: "f32[4, 960]" = torch.ops.aten.reshape.default(mean_6, [4, 960]);  mean_6 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_364: "f32[4, 1, 960]" = torch.ops.aten.unsqueeze.default(view_24, 1);  view_24 = None
        view_25: "f32[240, 960]" = torch.ops.aten.reshape.default(arg230_1, [240, 960]);  arg230_1 = None
        mul_117: "f32[4, 240, 960]" = torch.ops.aten.mul.Tensor(unsqueeze_364, view_25);  unsqueeze_364 = view_25 = None
        sum_13: "f32[4, 240]" = torch.ops.aten.sum.dim_IntList(mul_117, [-1]);  mul_117 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_125: "f32[4, 240]" = torch.ops.aten.add.Tensor(sum_13, arg231_1);  sum_13 = arg231_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_365: "f32[4, 240, 1]" = torch.ops.aten.unsqueeze.default(add_125, 2);  add_125 = None
        unsqueeze_366: "f32[4, 240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_365, 3);  unsqueeze_365 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        relu_17: "f32[4, 240, 1, 1]" = torch.ops.aten.relu.default(unsqueeze_366);  unsqueeze_366 = None

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_26: "f32[4, 240]" = torch.ops.aten.reshape.default(relu_17, [4, 240]);  relu_17 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_367: "f32[4, 1, 240]" = torch.ops.aten.unsqueeze.default(view_26, 1);  view_26 = None
        view_27: "f32[960, 240]" = torch.ops.aten.reshape.default(arg232_1, [960, 240]);  arg232_1 = None
        mul_118: "f32[4, 960, 240]" = torch.ops.aten.mul.Tensor(unsqueeze_367, view_27);  unsqueeze_367 = view_27 = None
        sum_14: "f32[4, 960]" = torch.ops.aten.sum.dim_IntList(mul_118, [-1]);  mul_118 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_126: "f32[4, 960]" = torch.ops.aten.add.Tensor(sum_14, arg233_1);  sum_14 = arg233_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_368: "f32[4, 960, 1]" = torch.ops.aten.unsqueeze.default(add_126, 2);  add_126 = None
        unsqueeze_369: "f32[4, 960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_368, 3);  unsqueeze_368 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        add_127: "f32[4, 960, 1, 1]" = torch.ops.aten.add.Tensor(unsqueeze_369, 3);  unsqueeze_369 = None
        clamp_min_23: "f32[4, 960, 1, 1]" = torch.ops.aten.clamp_min.default(add_127, 0);  add_127 = None
        clamp_max_23: "f32[4, 960, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_23, 6);  clamp_min_23 = None
        div_23: "f32[4, 960, 1, 1]" = torch.ops.aten.div.Tensor(clamp_max_23, 6);  clamp_max_23 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_119: "f32[4, 960, 7, 7]" = torch.ops.aten.mul.Tensor(div_23, div_22);  div_23 = div_22 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        convolution_41: "f32[4, 160, 7, 7]" = torch.ops.aten.convolution.default(mul_119, arg234_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_119 = arg234_1 = None
        unsqueeze_370: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg235_1, -1);  arg235_1 = None
        unsqueeze_371: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_370, -1);  unsqueeze_370 = None
        sub_41: "f32[4, 160, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_41, unsqueeze_371);  convolution_41 = unsqueeze_371 = None
        add_128: "f32[160]" = torch.ops.aten.add.Tensor(arg236_1, 0.001);  arg236_1 = None
        rsqrt_41: "f32[160]" = torch.ops.aten.rsqrt.default(add_128);  add_128 = None
        unsqueeze_372: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_41, -1);  rsqrt_41 = None
        unsqueeze_373: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_372, -1);  unsqueeze_372 = None
        mul_120: "f32[4, 160, 7, 7]" = torch.ops.aten.mul.Tensor(sub_41, unsqueeze_373);  sub_41 = unsqueeze_373 = None
        unsqueeze_374: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg237_1, -1);  arg237_1 = None
        unsqueeze_375: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_374, -1);  unsqueeze_374 = None
        mul_121: "f32[4, 160, 7, 7]" = torch.ops.aten.mul.Tensor(mul_120, unsqueeze_375);  mul_120 = unsqueeze_375 = None
        unsqueeze_376: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg238_1, -1);  arg238_1 = None
        unsqueeze_377: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_376, -1);  unsqueeze_376 = None
        add_129: "f32[4, 160, 7, 7]" = torch.ops.aten.add.Tensor(mul_121, unsqueeze_377);  mul_121 = unsqueeze_377 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:114 in forward, code: result += input
        add_130: "f32[4, 160, 7, 7]" = torch.ops.aten.add.Tensor(add_129, add_118);  add_129 = add_118 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        convolution_42: "f32[4, 960, 7, 7]" = torch.ops.aten.convolution.default(add_130, arg239_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg239_1 = None
        unsqueeze_378: "f32[960, 1]" = torch.ops.aten.unsqueeze.default(arg240_1, -1);  arg240_1 = None
        unsqueeze_379: "f32[960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_378, -1);  unsqueeze_378 = None
        sub_42: "f32[4, 960, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_42, unsqueeze_379);  convolution_42 = unsqueeze_379 = None
        add_131: "f32[960]" = torch.ops.aten.add.Tensor(arg241_1, 0.001);  arg241_1 = None
        rsqrt_42: "f32[960]" = torch.ops.aten.rsqrt.default(add_131);  add_131 = None
        unsqueeze_380: "f32[960, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_42, -1);  rsqrt_42 = None
        unsqueeze_381: "f32[960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_380, -1);  unsqueeze_380 = None
        mul_122: "f32[4, 960, 7, 7]" = torch.ops.aten.mul.Tensor(sub_42, unsqueeze_381);  sub_42 = unsqueeze_381 = None
        unsqueeze_382: "f32[960, 1]" = torch.ops.aten.unsqueeze.default(arg242_1, -1);  arg242_1 = None
        unsqueeze_383: "f32[960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_382, -1);  unsqueeze_382 = None
        mul_123: "f32[4, 960, 7, 7]" = torch.ops.aten.mul.Tensor(mul_122, unsqueeze_383);  mul_122 = unsqueeze_383 = None
        unsqueeze_384: "f32[960, 1]" = torch.ops.aten.unsqueeze.default(arg243_1, -1);  arg243_1 = None
        unsqueeze_385: "f32[960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_384, -1);  unsqueeze_384 = None
        add_132: "f32[4, 960, 7, 7]" = torch.ops.aten.add.Tensor(mul_123, unsqueeze_385);  mul_123 = unsqueeze_385 = None
        add_133: "f32[4, 960, 7, 7]" = torch.ops.aten.add.Tensor(add_132, 3)
        clamp_min_24: "f32[4, 960, 7, 7]" = torch.ops.aten.clamp_min.default(add_133, 0);  add_133 = None
        clamp_max_24: "f32[4, 960, 7, 7]" = torch.ops.aten.clamp_max.default(clamp_min_24, 6);  clamp_min_24 = None
        mul_124: "f32[4, 960, 7, 7]" = torch.ops.aten.mul.Tensor(add_132, clamp_max_24);  add_132 = clamp_max_24 = None
        div_24: "f32[4, 960, 7, 7]" = torch.ops.aten.div.Tensor(mul_124, 6);  mul_124 = None
        convolution_43: "f32[4, 960, 7, 7]" = torch.ops.aten.convolution.default(div_24, arg244_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 960);  div_24 = arg244_1 = None
        unsqueeze_386: "f32[960, 1]" = torch.ops.aten.unsqueeze.default(arg245_1, -1);  arg245_1 = None
        unsqueeze_387: "f32[960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_386, -1);  unsqueeze_386 = None
        sub_43: "f32[4, 960, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_43, unsqueeze_387);  convolution_43 = unsqueeze_387 = None
        add_134: "f32[960]" = torch.ops.aten.add.Tensor(arg246_1, 0.001);  arg246_1 = None
        rsqrt_43: "f32[960]" = torch.ops.aten.rsqrt.default(add_134);  add_134 = None
        unsqueeze_388: "f32[960, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_43, -1);  rsqrt_43 = None
        unsqueeze_389: "f32[960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_388, -1);  unsqueeze_388 = None
        mul_125: "f32[4, 960, 7, 7]" = torch.ops.aten.mul.Tensor(sub_43, unsqueeze_389);  sub_43 = unsqueeze_389 = None
        unsqueeze_390: "f32[960, 1]" = torch.ops.aten.unsqueeze.default(arg247_1, -1);  arg247_1 = None
        unsqueeze_391: "f32[960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_390, -1);  unsqueeze_390 = None
        mul_126: "f32[4, 960, 7, 7]" = torch.ops.aten.mul.Tensor(mul_125, unsqueeze_391);  mul_125 = unsqueeze_391 = None
        unsqueeze_392: "f32[960, 1]" = torch.ops.aten.unsqueeze.default(arg248_1, -1);  arg248_1 = None
        unsqueeze_393: "f32[960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_392, -1);  unsqueeze_392 = None
        add_135: "f32[4, 960, 7, 7]" = torch.ops.aten.add.Tensor(mul_126, unsqueeze_393);  mul_126 = unsqueeze_393 = None
        add_136: "f32[4, 960, 7, 7]" = torch.ops.aten.add.Tensor(add_135, 3)
        clamp_min_25: "f32[4, 960, 7, 7]" = torch.ops.aten.clamp_min.default(add_136, 0);  add_136 = None
        clamp_max_25: "f32[4, 960, 7, 7]" = torch.ops.aten.clamp_max.default(clamp_min_25, 6);  clamp_min_25 = None
        mul_127: "f32[4, 960, 7, 7]" = torch.ops.aten.mul.Tensor(add_135, clamp_max_25);  add_135 = clamp_max_25 = None
        div_25: "f32[4, 960, 7, 7]" = torch.ops.aten.div.Tensor(mul_127, 6);  mul_127 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_7: "f32[4, 960, 1, 1]" = torch.ops.aten.mean.dim(div_25, [-1, -2], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_28: "f32[4, 960]" = torch.ops.aten.reshape.default(mean_7, [4, 960]);  mean_7 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_394: "f32[4, 1, 960]" = torch.ops.aten.unsqueeze.default(view_28, 1);  view_28 = None
        view_29: "f32[240, 960]" = torch.ops.aten.reshape.default(arg249_1, [240, 960]);  arg249_1 = None
        mul_128: "f32[4, 240, 960]" = torch.ops.aten.mul.Tensor(unsqueeze_394, view_29);  unsqueeze_394 = view_29 = None
        sum_15: "f32[4, 240]" = torch.ops.aten.sum.dim_IntList(mul_128, [-1]);  mul_128 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_137: "f32[4, 240]" = torch.ops.aten.add.Tensor(sum_15, arg250_1);  sum_15 = arg250_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_395: "f32[4, 240, 1]" = torch.ops.aten.unsqueeze.default(add_137, 2);  add_137 = None
        unsqueeze_396: "f32[4, 240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_395, 3);  unsqueeze_395 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        relu_18: "f32[4, 240, 1, 1]" = torch.ops.aten.relu.default(unsqueeze_396);  unsqueeze_396 = None

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_30: "f32[4, 240]" = torch.ops.aten.reshape.default(relu_18, [4, 240]);  relu_18 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_397: "f32[4, 1, 240]" = torch.ops.aten.unsqueeze.default(view_30, 1);  view_30 = None
        view_31: "f32[960, 240]" = torch.ops.aten.reshape.default(arg251_1, [960, 240]);  arg251_1 = None
        mul_129: "f32[4, 960, 240]" = torch.ops.aten.mul.Tensor(unsqueeze_397, view_31);  unsqueeze_397 = view_31 = None
        sum_16: "f32[4, 960]" = torch.ops.aten.sum.dim_IntList(mul_129, [-1]);  mul_129 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_138: "f32[4, 960]" = torch.ops.aten.add.Tensor(sum_16, arg252_1);  sum_16 = arg252_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_398: "f32[4, 960, 1]" = torch.ops.aten.unsqueeze.default(add_138, 2);  add_138 = None
        unsqueeze_399: "f32[4, 960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_398, 3);  unsqueeze_398 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        add_139: "f32[4, 960, 1, 1]" = torch.ops.aten.add.Tensor(unsqueeze_399, 3);  unsqueeze_399 = None
        clamp_min_26: "f32[4, 960, 1, 1]" = torch.ops.aten.clamp_min.default(add_139, 0);  add_139 = None
        clamp_max_26: "f32[4, 960, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_26, 6);  clamp_min_26 = None
        div_26: "f32[4, 960, 1, 1]" = torch.ops.aten.div.Tensor(clamp_max_26, 6);  clamp_max_26 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_130: "f32[4, 960, 7, 7]" = torch.ops.aten.mul.Tensor(div_26, div_25);  div_26 = div_25 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        convolution_44: "f32[4, 160, 7, 7]" = torch.ops.aten.convolution.default(mul_130, arg253_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_130 = arg253_1 = None
        unsqueeze_400: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg254_1, -1);  arg254_1 = None
        unsqueeze_401: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_400, -1);  unsqueeze_400 = None
        sub_44: "f32[4, 160, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_44, unsqueeze_401);  convolution_44 = unsqueeze_401 = None
        add_140: "f32[160]" = torch.ops.aten.add.Tensor(arg255_1, 0.001);  arg255_1 = None
        rsqrt_44: "f32[160]" = torch.ops.aten.rsqrt.default(add_140);  add_140 = None
        unsqueeze_402: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_44, -1);  rsqrt_44 = None
        unsqueeze_403: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_402, -1);  unsqueeze_402 = None
        mul_131: "f32[4, 160, 7, 7]" = torch.ops.aten.mul.Tensor(sub_44, unsqueeze_403);  sub_44 = unsqueeze_403 = None
        unsqueeze_404: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg256_1, -1);  arg256_1 = None
        unsqueeze_405: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_404, -1);  unsqueeze_404 = None
        mul_132: "f32[4, 160, 7, 7]" = torch.ops.aten.mul.Tensor(mul_131, unsqueeze_405);  mul_131 = unsqueeze_405 = None
        unsqueeze_406: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg257_1, -1);  arg257_1 = None
        unsqueeze_407: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_406, -1);  unsqueeze_406 = None
        add_141: "f32[4, 160, 7, 7]" = torch.ops.aten.add.Tensor(mul_132, unsqueeze_407);  mul_132 = unsqueeze_407 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:114 in forward, code: result += input
        add_142: "f32[4, 160, 7, 7]" = torch.ops.aten.add.Tensor(add_141, add_130);  add_141 = add_130 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:211 in _forward_impl, code: x = self.features(x)
        convolution_45: "f32[4, 960, 7, 7]" = torch.ops.aten.convolution.default(add_142, arg258_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_142 = arg258_1 = None
        unsqueeze_408: "f32[960, 1]" = torch.ops.aten.unsqueeze.default(arg259_1, -1);  arg259_1 = None
        unsqueeze_409: "f32[960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_408, -1);  unsqueeze_408 = None
        sub_45: "f32[4, 960, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_45, unsqueeze_409);  convolution_45 = unsqueeze_409 = None
        add_143: "f32[960]" = torch.ops.aten.add.Tensor(arg260_1, 0.001);  arg260_1 = None
        rsqrt_45: "f32[960]" = torch.ops.aten.rsqrt.default(add_143);  add_143 = None
        unsqueeze_410: "f32[960, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_45, -1);  rsqrt_45 = None
        unsqueeze_411: "f32[960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_410, -1);  unsqueeze_410 = None
        mul_133: "f32[4, 960, 7, 7]" = torch.ops.aten.mul.Tensor(sub_45, unsqueeze_411);  sub_45 = unsqueeze_411 = None
        unsqueeze_412: "f32[960, 1]" = torch.ops.aten.unsqueeze.default(arg261_1, -1);  arg261_1 = None
        unsqueeze_413: "f32[960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_412, -1);  unsqueeze_412 = None
        mul_134: "f32[4, 960, 7, 7]" = torch.ops.aten.mul.Tensor(mul_133, unsqueeze_413);  mul_133 = unsqueeze_413 = None
        unsqueeze_414: "f32[960, 1]" = torch.ops.aten.unsqueeze.default(arg262_1, -1);  arg262_1 = None
        unsqueeze_415: "f32[960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_414, -1);  unsqueeze_414 = None
        add_144: "f32[4, 960, 7, 7]" = torch.ops.aten.add.Tensor(mul_134, unsqueeze_415);  mul_134 = unsqueeze_415 = None
        add_145: "f32[4, 960, 7, 7]" = torch.ops.aten.add.Tensor(add_144, 3)
        clamp_min_27: "f32[4, 960, 7, 7]" = torch.ops.aten.clamp_min.default(add_145, 0);  add_145 = None
        clamp_max_27: "f32[4, 960, 7, 7]" = torch.ops.aten.clamp_max.default(clamp_min_27, 6);  clamp_min_27 = None
        mul_135: "f32[4, 960, 7, 7]" = torch.ops.aten.mul.Tensor(add_144, clamp_max_27);  add_144 = clamp_max_27 = None
        div_27: "f32[4, 960, 7, 7]" = torch.ops.aten.div.Tensor(mul_135, 6);  mul_135 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:213 in _forward_impl, code: x = self.avgpool(x)
        mean_8: "f32[4, 960, 1, 1]" = torch.ops.aten.mean.dim(div_27, [-1, -2], True);  div_27 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:214 in _forward_impl, code: x = torch.flatten(x, 1)
        view_32: "f32[4, 960]" = torch.ops.aten.reshape.default(mean_8, [4, 960]);  mean_8 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/mobilenetv3.py:216 in _forward_impl, code: x = self.classifier(x)
        permute: "f32[960, 1280]" = torch.ops.aten.permute.default(arg263_1, [1, 0]);  arg263_1 = None
        mm_default: "f32[4, 1280]" = torch.ops.aten.mm.default(view_32, permute);  view_32 = permute = None
        add_tensor: "f32[4, 1280]" = torch.ops.aten.add.Tensor(arg264_1, mm_default);  arg264_1 = mm_default = None
        add_146: "f32[4, 1280]" = torch.ops.aten.add.Tensor(add_tensor, 3)
        clamp_min_28: "f32[4, 1280]" = torch.ops.aten.clamp_min.default(add_146, 0);  add_146 = None
        clamp_max_28: "f32[4, 1280]" = torch.ops.aten.clamp_max.default(clamp_min_28, 6);  clamp_min_28 = None
        mul_136: "f32[4, 1280]" = torch.ops.aten.mul.Tensor(add_tensor, clamp_max_28);  add_tensor = clamp_max_28 = None
        div_28: "f32[4, 1280]" = torch.ops.aten.div.Tensor(mul_136, 6);  mul_136 = None
        permute_1: "f32[1280, 1000]" = torch.ops.aten.permute.default(arg265_1, [1, 0]);  arg265_1 = None
        addmm_1: "f32[4, 1000]" = torch.ops.aten.addmm.default(arg266_1, div_28, permute_1);  arg266_1 = div_28 = permute_1 = None
        return (addmm_1,)

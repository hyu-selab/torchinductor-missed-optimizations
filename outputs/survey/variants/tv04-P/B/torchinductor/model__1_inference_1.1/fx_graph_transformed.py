class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[32, 3, 3, 3]", arg1_1: "f32[1, 3, 224, 224]", arg2_1: "f32[32]", arg3_1: "f32[32]", arg4_1: "f32[32]", arg5_1: "f32[32]", arg6_1: "f32[48, 32, 1, 1]", arg7_1: "f32[48]", arg8_1: "f32[48]", arg9_1: "f32[48]", arg10_1: "f32[48]", arg11_1: "f32[48, 32, 1, 1]", arg12_1: "f32[48]", arg13_1: "f32[48]", arg14_1: "f32[48]", arg15_1: "f32[48]", arg16_1: "f32[48, 8, 3, 3]", arg17_1: "f32[48]", arg18_1: "f32[48]", arg19_1: "f32[48]", arg20_1: "f32[48]", arg21_1: "f32[8, 48, 1, 1]", arg22_1: "f32[8]", arg23_1: "f32[48, 8, 1, 1]", arg24_1: "f32[48]", arg25_1: "f32[48, 48, 1, 1]", arg26_1: "f32[48]", arg27_1: "f32[48]", arg28_1: "f32[48]", arg29_1: "f32[48]", arg30_1: "f32[104, 48, 1, 1]", arg31_1: "f32[104]", arg32_1: "f32[104]", arg33_1: "f32[104]", arg34_1: "f32[104]", arg35_1: "f32[104, 48, 1, 1]", arg36_1: "f32[104]", arg37_1: "f32[104]", arg38_1: "f32[104]", arg39_1: "f32[104]", arg40_1: "f32[104, 8, 3, 3]", arg41_1: "f32[104]", arg42_1: "f32[104]", arg43_1: "f32[104]", arg44_1: "f32[104]", arg45_1: "f32[12, 104, 1, 1]", arg46_1: "f32[12]", arg47_1: "f32[104, 12, 1, 1]", arg48_1: "f32[104]", arg49_1: "f32[104, 104, 1, 1]", arg50_1: "f32[104]", arg51_1: "f32[104]", arg52_1: "f32[104]", arg53_1: "f32[104]", arg54_1: "f32[104, 104, 1, 1]", arg55_1: "f32[104]", arg56_1: "f32[104]", arg57_1: "f32[104]", arg58_1: "f32[104]", arg59_1: "f32[104, 8, 3, 3]", arg60_1: "f32[104]", arg61_1: "f32[104]", arg62_1: "f32[104]", arg63_1: "f32[104]", arg64_1: "f32[26, 104, 1, 1]", arg65_1: "f32[26]", arg66_1: "f32[104, 26, 1, 1]", arg67_1: "f32[104]", arg68_1: "f32[104, 104, 1, 1]", arg69_1: "f32[104]", arg70_1: "f32[104]", arg71_1: "f32[104]", arg72_1: "f32[104]", arg73_1: "f32[104, 104, 1, 1]", arg74_1: "f32[104]", arg75_1: "f32[104]", arg76_1: "f32[104]", arg77_1: "f32[104]", arg78_1: "f32[104, 8, 3, 3]", arg79_1: "f32[104]", arg80_1: "f32[104]", arg81_1: "f32[104]", arg82_1: "f32[104]", arg83_1: "f32[26, 104, 1, 1]", arg84_1: "f32[26]", arg85_1: "f32[104, 26, 1, 1]", arg86_1: "f32[104]", arg87_1: "f32[104, 104, 1, 1]", arg88_1: "f32[104]", arg89_1: "f32[104]", arg90_1: "f32[104]", arg91_1: "f32[104]", arg92_1: "f32[208, 104, 1, 1]", arg93_1: "f32[208]", arg94_1: "f32[208]", arg95_1: "f32[208]", arg96_1: "f32[208]", arg97_1: "f32[208, 104, 1, 1]", arg98_1: "f32[208]", arg99_1: "f32[208]", arg100_1: "f32[208]", arg101_1: "f32[208]", arg102_1: "f32[208, 8, 3, 3]", arg103_1: "f32[208]", arg104_1: "f32[208]", arg105_1: "f32[208]", arg106_1: "f32[208]", arg107_1: "f32[26, 208, 1, 1]", arg108_1: "f32[26]", arg109_1: "f32[208, 26, 1, 1]", arg110_1: "f32[208]", arg111_1: "f32[208, 208, 1, 1]", arg112_1: "f32[208]", arg113_1: "f32[208]", arg114_1: "f32[208]", arg115_1: "f32[208]", arg116_1: "f32[208, 208, 1, 1]", arg117_1: "f32[208]", arg118_1: "f32[208]", arg119_1: "f32[208]", arg120_1: "f32[208]", arg121_1: "f32[208, 8, 3, 3]", arg122_1: "f32[208]", arg123_1: "f32[208]", arg124_1: "f32[208]", arg125_1: "f32[208]", arg126_1: "f32[52, 208, 1, 1]", arg127_1: "f32[52]", arg128_1: "f32[208, 52, 1, 1]", arg129_1: "f32[208]", arg130_1: "f32[208, 208, 1, 1]", arg131_1: "f32[208]", arg132_1: "f32[208]", arg133_1: "f32[208]", arg134_1: "f32[208]", arg135_1: "f32[208, 208, 1, 1]", arg136_1: "f32[208]", arg137_1: "f32[208]", arg138_1: "f32[208]", arg139_1: "f32[208]", arg140_1: "f32[208, 8, 3, 3]", arg141_1: "f32[208]", arg142_1: "f32[208]", arg143_1: "f32[208]", arg144_1: "f32[208]", arg145_1: "f32[52, 208, 1, 1]", arg146_1: "f32[52]", arg147_1: "f32[208, 52, 1, 1]", arg148_1: "f32[208]", arg149_1: "f32[208, 208, 1, 1]", arg150_1: "f32[208]", arg151_1: "f32[208]", arg152_1: "f32[208]", arg153_1: "f32[208]", arg154_1: "f32[208, 208, 1, 1]", arg155_1: "f32[208]", arg156_1: "f32[208]", arg157_1: "f32[208]", arg158_1: "f32[208]", arg159_1: "f32[208, 8, 3, 3]", arg160_1: "f32[208]", arg161_1: "f32[208]", arg162_1: "f32[208]", arg163_1: "f32[208]", arg164_1: "f32[52, 208, 1, 1]", arg165_1: "f32[52]", arg166_1: "f32[208, 52, 1, 1]", arg167_1: "f32[208]", arg168_1: "f32[208, 208, 1, 1]", arg169_1: "f32[208]", arg170_1: "f32[208]", arg171_1: "f32[208]", arg172_1: "f32[208]", arg173_1: "f32[208, 208, 1, 1]", arg174_1: "f32[208]", arg175_1: "f32[208]", arg176_1: "f32[208]", arg177_1: "f32[208]", arg178_1: "f32[208, 8, 3, 3]", arg179_1: "f32[208]", arg180_1: "f32[208]", arg181_1: "f32[208]", arg182_1: "f32[208]", arg183_1: "f32[52, 208, 1, 1]", arg184_1: "f32[52]", arg185_1: "f32[208, 52, 1, 1]", arg186_1: "f32[208]", arg187_1: "f32[208, 208, 1, 1]", arg188_1: "f32[208]", arg189_1: "f32[208]", arg190_1: "f32[208]", arg191_1: "f32[208]", arg192_1: "f32[208, 208, 1, 1]", arg193_1: "f32[208]", arg194_1: "f32[208]", arg195_1: "f32[208]", arg196_1: "f32[208]", arg197_1: "f32[208, 8, 3, 3]", arg198_1: "f32[208]", arg199_1: "f32[208]", arg200_1: "f32[208]", arg201_1: "f32[208]", arg202_1: "f32[52, 208, 1, 1]", arg203_1: "f32[52]", arg204_1: "f32[208, 52, 1, 1]", arg205_1: "f32[208]", arg206_1: "f32[208, 208, 1, 1]", arg207_1: "f32[208]", arg208_1: "f32[208]", arg209_1: "f32[208]", arg210_1: "f32[208]", arg211_1: "f32[440, 208, 1, 1]", arg212_1: "f32[440]", arg213_1: "f32[440]", arg214_1: "f32[440]", arg215_1: "f32[440]", arg216_1: "f32[440, 208, 1, 1]", arg217_1: "f32[440]", arg218_1: "f32[440]", arg219_1: "f32[440]", arg220_1: "f32[440]", arg221_1: "f32[440, 8, 3, 3]", arg222_1: "f32[440]", arg223_1: "f32[440]", arg224_1: "f32[440]", arg225_1: "f32[440]", arg226_1: "f32[52, 440, 1, 1]", arg227_1: "f32[52]", arg228_1: "f32[440, 52, 1, 1]", arg229_1: "f32[440]", arg230_1: "f32[440, 440, 1, 1]", arg231_1: "f32[440]", arg232_1: "f32[440]", arg233_1: "f32[440]", arg234_1: "f32[440]", arg235_1: "f32[440, 440, 1, 1]", arg236_1: "f32[440]", arg237_1: "f32[440]", arg238_1: "f32[440]", arg239_1: "f32[440]", arg240_1: "f32[440, 8, 3, 3]", arg241_1: "f32[440]", arg242_1: "f32[440]", arg243_1: "f32[440]", arg244_1: "f32[440]", arg245_1: "f32[110, 440, 1, 1]", arg246_1: "f32[110]", arg247_1: "f32[440, 110, 1, 1]", arg248_1: "f32[440]", arg249_1: "f32[440, 440, 1, 1]", arg250_1: "f32[440]", arg251_1: "f32[440]", arg252_1: "f32[440]", arg253_1: "f32[440]", arg254_1: "f32[440, 440, 1, 1]", arg255_1: "f32[440]", arg256_1: "f32[440]", arg257_1: "f32[440]", arg258_1: "f32[440]", arg259_1: "f32[440, 8, 3, 3]", arg260_1: "f32[440]", arg261_1: "f32[440]", arg262_1: "f32[440]", arg263_1: "f32[440]", arg264_1: "f32[110, 440, 1, 1]", arg265_1: "f32[110]", arg266_1: "f32[440, 110, 1, 1]", arg267_1: "f32[440]", arg268_1: "f32[440, 440, 1, 1]", arg269_1: "f32[440]", arg270_1: "f32[440]", arg271_1: "f32[440]", arg272_1: "f32[440]", arg273_1: "f32[440, 440, 1, 1]", arg274_1: "f32[440]", arg275_1: "f32[440]", arg276_1: "f32[440]", arg277_1: "f32[440]", arg278_1: "f32[440, 8, 3, 3]", arg279_1: "f32[440]", arg280_1: "f32[440]", arg281_1: "f32[440]", arg282_1: "f32[440]", arg283_1: "f32[110, 440, 1, 1]", arg284_1: "f32[110]", arg285_1: "f32[440, 110, 1, 1]", arg286_1: "f32[440]", arg287_1: "f32[440, 440, 1, 1]", arg288_1: "f32[440]", arg289_1: "f32[440]", arg290_1: "f32[440]", arg291_1: "f32[440]", arg292_1: "f32[440, 440, 1, 1]", arg293_1: "f32[440]", arg294_1: "f32[440]", arg295_1: "f32[440]", arg296_1: "f32[440]", arg297_1: "f32[440, 8, 3, 3]", arg298_1: "f32[440]", arg299_1: "f32[440]", arg300_1: "f32[440]", arg301_1: "f32[440]", arg302_1: "f32[110, 440, 1, 1]", arg303_1: "f32[110]", arg304_1: "f32[440, 110, 1, 1]", arg305_1: "f32[440]", arg306_1: "f32[440, 440, 1, 1]", arg307_1: "f32[440]", arg308_1: "f32[440]", arg309_1: "f32[440]", arg310_1: "f32[440]", arg311_1: "f32[440, 440, 1, 1]", arg312_1: "f32[440]", arg313_1: "f32[440]", arg314_1: "f32[440]", arg315_1: "f32[440]", arg316_1: "f32[440, 8, 3, 3]", arg317_1: "f32[440]", arg318_1: "f32[440]", arg319_1: "f32[440]", arg320_1: "f32[440]", arg321_1: "f32[110, 440, 1, 1]", arg322_1: "f32[110]", arg323_1: "f32[440, 110, 1, 1]", arg324_1: "f32[440]", arg325_1: "f32[440, 440, 1, 1]", arg326_1: "f32[440]", arg327_1: "f32[440]", arg328_1: "f32[440]", arg329_1: "f32[440]", arg330_1: "f32[1000, 440]", arg331_1: "f32[1000]"):
        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:377 in forward, code: x = self.stem(x)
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
        relu: "f32[1, 32, 112, 112]" = torch.ops.aten.relu.default(add_1);  add_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:145 in forward, code: x = self.proj(x) + self.f(x)
        convolution_1: "f32[1, 48, 56, 56]" = torch.ops.aten.convolution.default(relu, arg6_1, None, [2, 2], [0, 0], [1, 1], False, [0, 0], 1);  arg6_1 = None
        unsqueeze_8: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg7_1, -1);  arg7_1 = None
        unsqueeze_9: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_8, -1);  unsqueeze_8 = None
        sub_1: "f32[1, 48, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_1, unsqueeze_9);  convolution_1 = unsqueeze_9 = None
        add_2: "f32[48]" = torch.ops.aten.add.Tensor(arg8_1, 1e-05);  arg8_1 = None
        rsqrt_1: "f32[48]" = torch.ops.aten.rsqrt.default(add_2);  add_2 = None
        unsqueeze_10: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_1, -1);  rsqrt_1 = None
        unsqueeze_11: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_10, -1);  unsqueeze_10 = None
        mul_2: "f32[1, 48, 56, 56]" = torch.ops.aten.mul.Tensor(sub_1, unsqueeze_11);  sub_1 = unsqueeze_11 = None
        unsqueeze_12: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg9_1, -1);  arg9_1 = None
        unsqueeze_13: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_12, -1);  unsqueeze_12 = None
        mul_3: "f32[1, 48, 56, 56]" = torch.ops.aten.mul.Tensor(mul_2, unsqueeze_13);  mul_2 = unsqueeze_13 = None
        unsqueeze_14: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg10_1, -1);  arg10_1 = None
        unsqueeze_15: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_14, -1);  unsqueeze_14 = None
        add_3: "f32[1, 48, 56, 56]" = torch.ops.aten.add.Tensor(mul_3, unsqueeze_15);  mul_3 = unsqueeze_15 = None
        convolution_2: "f32[1, 48, 112, 112]" = torch.ops.aten.convolution.default(relu, arg11_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu = arg11_1 = None
        unsqueeze_16: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg12_1, -1);  arg12_1 = None
        unsqueeze_17: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_16, -1);  unsqueeze_16 = None
        sub_2: "f32[1, 48, 112, 112]" = torch.ops.aten.sub.Tensor(convolution_2, unsqueeze_17);  convolution_2 = unsqueeze_17 = None
        add_4: "f32[48]" = torch.ops.aten.add.Tensor(arg13_1, 1e-05);  arg13_1 = None
        rsqrt_2: "f32[48]" = torch.ops.aten.rsqrt.default(add_4);  add_4 = None
        unsqueeze_18: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_2, -1);  rsqrt_2 = None
        unsqueeze_19: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_18, -1);  unsqueeze_18 = None
        mul_4: "f32[1, 48, 112, 112]" = torch.ops.aten.mul.Tensor(sub_2, unsqueeze_19);  sub_2 = unsqueeze_19 = None
        unsqueeze_20: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg14_1, -1);  arg14_1 = None
        unsqueeze_21: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_20, -1);  unsqueeze_20 = None
        mul_5: "f32[1, 48, 112, 112]" = torch.ops.aten.mul.Tensor(mul_4, unsqueeze_21);  mul_4 = unsqueeze_21 = None
        unsqueeze_22: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg15_1, -1);  arg15_1 = None
        unsqueeze_23: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_22, -1);  unsqueeze_22 = None
        add_5: "f32[1, 48, 112, 112]" = torch.ops.aten.add.Tensor(mul_5, unsqueeze_23);  mul_5 = unsqueeze_23 = None
        relu_1: "f32[1, 48, 112, 112]" = torch.ops.aten.relu.default(add_5);  add_5 = None
        convolution_3: "f32[1, 48, 56, 56]" = torch.ops.aten.convolution.default(relu_1, arg16_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 6);  relu_1 = arg16_1 = None
        unsqueeze_24: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg17_1, -1);  arg17_1 = None
        unsqueeze_25: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_24, -1);  unsqueeze_24 = None
        sub_3: "f32[1, 48, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_3, unsqueeze_25);  convolution_3 = unsqueeze_25 = None
        add_6: "f32[48]" = torch.ops.aten.add.Tensor(arg18_1, 1e-05);  arg18_1 = None
        rsqrt_3: "f32[48]" = torch.ops.aten.rsqrt.default(add_6);  add_6 = None
        unsqueeze_26: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_3, -1);  rsqrt_3 = None
        unsqueeze_27: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_26, -1);  unsqueeze_26 = None
        mul_6: "f32[1, 48, 56, 56]" = torch.ops.aten.mul.Tensor(sub_3, unsqueeze_27);  sub_3 = unsqueeze_27 = None
        unsqueeze_28: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg19_1, -1);  arg19_1 = None
        unsqueeze_29: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_28, -1);  unsqueeze_28 = None
        mul_7: "f32[1, 48, 56, 56]" = torch.ops.aten.mul.Tensor(mul_6, unsqueeze_29);  mul_6 = unsqueeze_29 = None
        unsqueeze_30: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg20_1, -1);  arg20_1 = None
        unsqueeze_31: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_30, -1);  unsqueeze_30 = None
        add_7: "f32[1, 48, 56, 56]" = torch.ops.aten.add.Tensor(mul_7, unsqueeze_31);  mul_7 = unsqueeze_31 = None
        relu_2: "f32[1, 48, 56, 56]" = torch.ops.aten.relu.default(add_7);  add_7 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean: "f32[1, 48, 1, 1]" = torch.ops.aten.mean.dim(relu_2, [-1, -2], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view: "f32[1, 48]" = torch.ops.aten.reshape.default(mean, [1, 48]);  mean = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_32: "f32[1, 1, 48]" = torch.ops.aten.unsqueeze.default(view, 1);  view = None
        view_1: "f32[8, 48]" = torch.ops.aten.reshape.default(arg21_1, [8, 48]);  arg21_1 = None
        mul_8: "f32[1, 8, 48]" = torch.ops.aten.mul.Tensor(unsqueeze_32, view_1);  unsqueeze_32 = view_1 = None
        sum_1: "f32[1, 8]" = torch.ops.aten.sum.dim_IntList(mul_8, [-1]);  mul_8 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_8: "f32[1, 8]" = torch.ops.aten.add.Tensor(sum_1, arg22_1);  sum_1 = arg22_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_33: "f32[1, 8, 1]" = torch.ops.aten.unsqueeze.default(add_8, 2);  add_8 = None
        unsqueeze_34: "f32[1, 8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_33, 3);  unsqueeze_33 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        relu_3: "f32[1, 8, 1, 1]" = torch.ops.aten.relu.default(unsqueeze_34);  unsqueeze_34 = None

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_2: "f32[1, 8]" = torch.ops.aten.reshape.default(relu_3, [1, 8]);  relu_3 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_35: "f32[1, 1, 8]" = torch.ops.aten.unsqueeze.default(view_2, 1);  view_2 = None
        view_3: "f32[48, 8]" = torch.ops.aten.reshape.default(arg23_1, [48, 8]);  arg23_1 = None
        mul_9: "f32[1, 48, 8]" = torch.ops.aten.mul.Tensor(unsqueeze_35, view_3);  unsqueeze_35 = view_3 = None
        sum_2: "f32[1, 48]" = torch.ops.aten.sum.dim_IntList(mul_9, [-1]);  mul_9 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_9: "f32[1, 48]" = torch.ops.aten.add.Tensor(sum_2, arg24_1);  sum_2 = arg24_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_36: "f32[1, 48, 1]" = torch.ops.aten.unsqueeze.default(add_9, 2);  add_9 = None
        unsqueeze_37: "f32[1, 48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_36, 3);  unsqueeze_36 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid: "f32[1, 48, 1, 1]" = torch.ops.aten.sigmoid.default(unsqueeze_37);  unsqueeze_37 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_10: "f32[1, 48, 56, 56]" = torch.ops.aten.mul.Tensor(sigmoid, relu_2);  sigmoid = relu_2 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:145 in forward, code: x = self.proj(x) + self.f(x)
        convolution_4: "f32[1, 48, 56, 56]" = torch.ops.aten.convolution.default(mul_10, arg25_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_10 = arg25_1 = None
        unsqueeze_38: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg26_1, -1);  arg26_1 = None
        unsqueeze_39: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_38, -1);  unsqueeze_38 = None
        sub_4: "f32[1, 48, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_4, unsqueeze_39);  convolution_4 = unsqueeze_39 = None
        add_10: "f32[48]" = torch.ops.aten.add.Tensor(arg27_1, 1e-05);  arg27_1 = None
        rsqrt_4: "f32[48]" = torch.ops.aten.rsqrt.default(add_10);  add_10 = None
        unsqueeze_40: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_4, -1);  rsqrt_4 = None
        unsqueeze_41: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_40, -1);  unsqueeze_40 = None
        mul_11: "f32[1, 48, 56, 56]" = torch.ops.aten.mul.Tensor(sub_4, unsqueeze_41);  sub_4 = unsqueeze_41 = None
        unsqueeze_42: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg28_1, -1);  arg28_1 = None
        unsqueeze_43: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_42, -1);  unsqueeze_42 = None
        mul_12: "f32[1, 48, 56, 56]" = torch.ops.aten.mul.Tensor(mul_11, unsqueeze_43);  mul_11 = unsqueeze_43 = None
        unsqueeze_44: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg29_1, -1);  arg29_1 = None
        unsqueeze_45: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_44, -1);  unsqueeze_44 = None
        add_11: "f32[1, 48, 56, 56]" = torch.ops.aten.add.Tensor(mul_12, unsqueeze_45);  mul_12 = unsqueeze_45 = None
        add_12: "f32[1, 48, 56, 56]" = torch.ops.aten.add.Tensor(add_3, add_11);  add_3 = add_11 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:148 in forward, code: return self.activation(x)
        relu_4: "f32[1, 48, 56, 56]" = torch.ops.aten.relu.default(add_12);  add_12 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:145 in forward, code: x = self.proj(x) + self.f(x)
        convolution_5: "f32[1, 104, 28, 28]" = torch.ops.aten.convolution.default(relu_4, arg30_1, None, [2, 2], [0, 0], [1, 1], False, [0, 0], 1);  arg30_1 = None
        unsqueeze_46: "f32[104, 1]" = torch.ops.aten.unsqueeze.default(arg31_1, -1);  arg31_1 = None
        unsqueeze_47: "f32[104, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_46, -1);  unsqueeze_46 = None
        sub_5: "f32[1, 104, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_5, unsqueeze_47);  convolution_5 = unsqueeze_47 = None
        add_13: "f32[104]" = torch.ops.aten.add.Tensor(arg32_1, 1e-05);  arg32_1 = None
        rsqrt_5: "f32[104]" = torch.ops.aten.rsqrt.default(add_13);  add_13 = None
        unsqueeze_48: "f32[104, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_5, -1);  rsqrt_5 = None
        unsqueeze_49: "f32[104, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_48, -1);  unsqueeze_48 = None
        mul_13: "f32[1, 104, 28, 28]" = torch.ops.aten.mul.Tensor(sub_5, unsqueeze_49);  sub_5 = unsqueeze_49 = None
        unsqueeze_50: "f32[104, 1]" = torch.ops.aten.unsqueeze.default(arg33_1, -1);  arg33_1 = None
        unsqueeze_51: "f32[104, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_50, -1);  unsqueeze_50 = None
        mul_14: "f32[1, 104, 28, 28]" = torch.ops.aten.mul.Tensor(mul_13, unsqueeze_51);  mul_13 = unsqueeze_51 = None
        unsqueeze_52: "f32[104, 1]" = torch.ops.aten.unsqueeze.default(arg34_1, -1);  arg34_1 = None
        unsqueeze_53: "f32[104, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_52, -1);  unsqueeze_52 = None
        add_14: "f32[1, 104, 28, 28]" = torch.ops.aten.add.Tensor(mul_14, unsqueeze_53);  mul_14 = unsqueeze_53 = None
        convolution_6: "f32[1, 104, 56, 56]" = torch.ops.aten.convolution.default(relu_4, arg35_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_4 = arg35_1 = None
        unsqueeze_54: "f32[104, 1]" = torch.ops.aten.unsqueeze.default(arg36_1, -1);  arg36_1 = None
        unsqueeze_55: "f32[104, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_54, -1);  unsqueeze_54 = None
        sub_6: "f32[1, 104, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_6, unsqueeze_55);  convolution_6 = unsqueeze_55 = None
        add_15: "f32[104]" = torch.ops.aten.add.Tensor(arg37_1, 1e-05);  arg37_1 = None
        rsqrt_6: "f32[104]" = torch.ops.aten.rsqrt.default(add_15);  add_15 = None
        unsqueeze_56: "f32[104, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_6, -1);  rsqrt_6 = None
        unsqueeze_57: "f32[104, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_56, -1);  unsqueeze_56 = None
        mul_15: "f32[1, 104, 56, 56]" = torch.ops.aten.mul.Tensor(sub_6, unsqueeze_57);  sub_6 = unsqueeze_57 = None
        unsqueeze_58: "f32[104, 1]" = torch.ops.aten.unsqueeze.default(arg38_1, -1);  arg38_1 = None
        unsqueeze_59: "f32[104, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_58, -1);  unsqueeze_58 = None
        mul_16: "f32[1, 104, 56, 56]" = torch.ops.aten.mul.Tensor(mul_15, unsqueeze_59);  mul_15 = unsqueeze_59 = None
        unsqueeze_60: "f32[104, 1]" = torch.ops.aten.unsqueeze.default(arg39_1, -1);  arg39_1 = None
        unsqueeze_61: "f32[104, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_60, -1);  unsqueeze_60 = None
        add_16: "f32[1, 104, 56, 56]" = torch.ops.aten.add.Tensor(mul_16, unsqueeze_61);  mul_16 = unsqueeze_61 = None
        relu_5: "f32[1, 104, 56, 56]" = torch.ops.aten.relu.default(add_16);  add_16 = None
        convolution_7: "f32[1, 104, 28, 28]" = torch.ops.aten.convolution.default(relu_5, arg40_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 13);  relu_5 = arg40_1 = None
        unsqueeze_62: "f32[104, 1]" = torch.ops.aten.unsqueeze.default(arg41_1, -1);  arg41_1 = None
        unsqueeze_63: "f32[104, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_62, -1);  unsqueeze_62 = None
        sub_7: "f32[1, 104, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_7, unsqueeze_63);  convolution_7 = unsqueeze_63 = None
        add_17: "f32[104]" = torch.ops.aten.add.Tensor(arg42_1, 1e-05);  arg42_1 = None
        rsqrt_7: "f32[104]" = torch.ops.aten.rsqrt.default(add_17);  add_17 = None
        unsqueeze_64: "f32[104, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_7, -1);  rsqrt_7 = None
        unsqueeze_65: "f32[104, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_64, -1);  unsqueeze_64 = None
        mul_17: "f32[1, 104, 28, 28]" = torch.ops.aten.mul.Tensor(sub_7, unsqueeze_65);  sub_7 = unsqueeze_65 = None
        unsqueeze_66: "f32[104, 1]" = torch.ops.aten.unsqueeze.default(arg43_1, -1);  arg43_1 = None
        unsqueeze_67: "f32[104, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_66, -1);  unsqueeze_66 = None
        mul_18: "f32[1, 104, 28, 28]" = torch.ops.aten.mul.Tensor(mul_17, unsqueeze_67);  mul_17 = unsqueeze_67 = None
        unsqueeze_68: "f32[104, 1]" = torch.ops.aten.unsqueeze.default(arg44_1, -1);  arg44_1 = None
        unsqueeze_69: "f32[104, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_68, -1);  unsqueeze_68 = None
        add_18: "f32[1, 104, 28, 28]" = torch.ops.aten.add.Tensor(mul_18, unsqueeze_69);  mul_18 = unsqueeze_69 = None
        relu_6: "f32[1, 104, 28, 28]" = torch.ops.aten.relu.default(add_18);  add_18 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_1: "f32[1, 104, 1, 1]" = torch.ops.aten.mean.dim(relu_6, [-1, -2], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_4: "f32[1, 104]" = torch.ops.aten.reshape.default(mean_1, [1, 104]);  mean_1 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_70: "f32[1, 1, 104]" = torch.ops.aten.unsqueeze.default(view_4, 1);  view_4 = None
        view_5: "f32[12, 104]" = torch.ops.aten.reshape.default(arg45_1, [12, 104]);  arg45_1 = None
        mul_19: "f32[1, 12, 104]" = torch.ops.aten.mul.Tensor(unsqueeze_70, view_5);  unsqueeze_70 = view_5 = None
        sum_3: "f32[1, 12]" = torch.ops.aten.sum.dim_IntList(mul_19, [-1]);  mul_19 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_19: "f32[1, 12]" = torch.ops.aten.add.Tensor(sum_3, arg46_1);  sum_3 = arg46_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_71: "f32[1, 12, 1]" = torch.ops.aten.unsqueeze.default(add_19, 2);  add_19 = None
        unsqueeze_72: "f32[1, 12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_71, 3);  unsqueeze_71 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        relu_7: "f32[1, 12, 1, 1]" = torch.ops.aten.relu.default(unsqueeze_72);  unsqueeze_72 = None

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_6: "f32[1, 12]" = torch.ops.aten.reshape.default(relu_7, [1, 12]);  relu_7 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_73: "f32[1, 1, 12]" = torch.ops.aten.unsqueeze.default(view_6, 1);  view_6 = None
        view_7: "f32[104, 12]" = torch.ops.aten.reshape.default(arg47_1, [104, 12]);  arg47_1 = None
        mul_20: "f32[1, 104, 12]" = torch.ops.aten.mul.Tensor(unsqueeze_73, view_7);  unsqueeze_73 = view_7 = None
        sum_4: "f32[1, 104]" = torch.ops.aten.sum.dim_IntList(mul_20, [-1]);  mul_20 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_20: "f32[1, 104]" = torch.ops.aten.add.Tensor(sum_4, arg48_1);  sum_4 = arg48_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_74: "f32[1, 104, 1]" = torch.ops.aten.unsqueeze.default(add_20, 2);  add_20 = None
        unsqueeze_75: "f32[1, 104, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_74, 3);  unsqueeze_74 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_1: "f32[1, 104, 1, 1]" = torch.ops.aten.sigmoid.default(unsqueeze_75);  unsqueeze_75 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_21: "f32[1, 104, 28, 28]" = torch.ops.aten.mul.Tensor(sigmoid_1, relu_6);  sigmoid_1 = relu_6 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:145 in forward, code: x = self.proj(x) + self.f(x)
        convolution_8: "f32[1, 104, 28, 28]" = torch.ops.aten.convolution.default(mul_21, arg49_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_21 = arg49_1 = None
        unsqueeze_76: "f32[104, 1]" = torch.ops.aten.unsqueeze.default(arg50_1, -1);  arg50_1 = None
        unsqueeze_77: "f32[104, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_76, -1);  unsqueeze_76 = None
        sub_8: "f32[1, 104, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_8, unsqueeze_77);  convolution_8 = unsqueeze_77 = None
        add_21: "f32[104]" = torch.ops.aten.add.Tensor(arg51_1, 1e-05);  arg51_1 = None
        rsqrt_8: "f32[104]" = torch.ops.aten.rsqrt.default(add_21);  add_21 = None
        unsqueeze_78: "f32[104, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_8, -1);  rsqrt_8 = None
        unsqueeze_79: "f32[104, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_78, -1);  unsqueeze_78 = None
        mul_22: "f32[1, 104, 28, 28]" = torch.ops.aten.mul.Tensor(sub_8, unsqueeze_79);  sub_8 = unsqueeze_79 = None
        unsqueeze_80: "f32[104, 1]" = torch.ops.aten.unsqueeze.default(arg52_1, -1);  arg52_1 = None
        unsqueeze_81: "f32[104, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_80, -1);  unsqueeze_80 = None
        mul_23: "f32[1, 104, 28, 28]" = torch.ops.aten.mul.Tensor(mul_22, unsqueeze_81);  mul_22 = unsqueeze_81 = None
        unsqueeze_82: "f32[104, 1]" = torch.ops.aten.unsqueeze.default(arg53_1, -1);  arg53_1 = None
        unsqueeze_83: "f32[104, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_82, -1);  unsqueeze_82 = None
        add_22: "f32[1, 104, 28, 28]" = torch.ops.aten.add.Tensor(mul_23, unsqueeze_83);  mul_23 = unsqueeze_83 = None
        add_23: "f32[1, 104, 28, 28]" = torch.ops.aten.add.Tensor(add_14, add_22);  add_14 = add_22 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:148 in forward, code: return self.activation(x)
        relu_8: "f32[1, 104, 28, 28]" = torch.ops.aten.relu.default(add_23);  add_23 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:147 in forward, code: x = x + self.f(x)
        convolution_9: "f32[1, 104, 28, 28]" = torch.ops.aten.convolution.default(relu_8, arg54_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg54_1 = None
        unsqueeze_84: "f32[104, 1]" = torch.ops.aten.unsqueeze.default(arg55_1, -1);  arg55_1 = None
        unsqueeze_85: "f32[104, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_84, -1);  unsqueeze_84 = None
        sub_9: "f32[1, 104, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_9, unsqueeze_85);  convolution_9 = unsqueeze_85 = None
        add_24: "f32[104]" = torch.ops.aten.add.Tensor(arg56_1, 1e-05);  arg56_1 = None
        rsqrt_9: "f32[104]" = torch.ops.aten.rsqrt.default(add_24);  add_24 = None
        unsqueeze_86: "f32[104, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_9, -1);  rsqrt_9 = None
        unsqueeze_87: "f32[104, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_86, -1);  unsqueeze_86 = None
        mul_24: "f32[1, 104, 28, 28]" = torch.ops.aten.mul.Tensor(sub_9, unsqueeze_87);  sub_9 = unsqueeze_87 = None
        unsqueeze_88: "f32[104, 1]" = torch.ops.aten.unsqueeze.default(arg57_1, -1);  arg57_1 = None
        unsqueeze_89: "f32[104, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_88, -1);  unsqueeze_88 = None
        mul_25: "f32[1, 104, 28, 28]" = torch.ops.aten.mul.Tensor(mul_24, unsqueeze_89);  mul_24 = unsqueeze_89 = None
        unsqueeze_90: "f32[104, 1]" = torch.ops.aten.unsqueeze.default(arg58_1, -1);  arg58_1 = None
        unsqueeze_91: "f32[104, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_90, -1);  unsqueeze_90 = None
        add_25: "f32[1, 104, 28, 28]" = torch.ops.aten.add.Tensor(mul_25, unsqueeze_91);  mul_25 = unsqueeze_91 = None
        relu_9: "f32[1, 104, 28, 28]" = torch.ops.aten.relu.default(add_25);  add_25 = None
        convolution_10: "f32[1, 104, 28, 28]" = torch.ops.aten.convolution.default(relu_9, arg59_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 13);  relu_9 = arg59_1 = None
        unsqueeze_92: "f32[104, 1]" = torch.ops.aten.unsqueeze.default(arg60_1, -1);  arg60_1 = None
        unsqueeze_93: "f32[104, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_92, -1);  unsqueeze_92 = None
        sub_10: "f32[1, 104, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_10, unsqueeze_93);  convolution_10 = unsqueeze_93 = None
        add_26: "f32[104]" = torch.ops.aten.add.Tensor(arg61_1, 1e-05);  arg61_1 = None
        rsqrt_10: "f32[104]" = torch.ops.aten.rsqrt.default(add_26);  add_26 = None
        unsqueeze_94: "f32[104, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_10, -1);  rsqrt_10 = None
        unsqueeze_95: "f32[104, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_94, -1);  unsqueeze_94 = None
        mul_26: "f32[1, 104, 28, 28]" = torch.ops.aten.mul.Tensor(sub_10, unsqueeze_95);  sub_10 = unsqueeze_95 = None
        unsqueeze_96: "f32[104, 1]" = torch.ops.aten.unsqueeze.default(arg62_1, -1);  arg62_1 = None
        unsqueeze_97: "f32[104, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_96, -1);  unsqueeze_96 = None
        mul_27: "f32[1, 104, 28, 28]" = torch.ops.aten.mul.Tensor(mul_26, unsqueeze_97);  mul_26 = unsqueeze_97 = None
        unsqueeze_98: "f32[104, 1]" = torch.ops.aten.unsqueeze.default(arg63_1, -1);  arg63_1 = None
        unsqueeze_99: "f32[104, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_98, -1);  unsqueeze_98 = None
        add_27: "f32[1, 104, 28, 28]" = torch.ops.aten.add.Tensor(mul_27, unsqueeze_99);  mul_27 = unsqueeze_99 = None
        relu_10: "f32[1, 104, 28, 28]" = torch.ops.aten.relu.default(add_27);  add_27 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_2: "f32[1, 104, 1, 1]" = torch.ops.aten.mean.dim(relu_10, [-1, -2], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_8: "f32[1, 104]" = torch.ops.aten.reshape.default(mean_2, [1, 104]);  mean_2 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_100: "f32[1, 1, 104]" = torch.ops.aten.unsqueeze.default(view_8, 1);  view_8 = None
        view_9: "f32[26, 104]" = torch.ops.aten.reshape.default(arg64_1, [26, 104]);  arg64_1 = None
        mul_28: "f32[1, 26, 104]" = torch.ops.aten.mul.Tensor(unsqueeze_100, view_9);  unsqueeze_100 = view_9 = None
        sum_5: "f32[1, 26]" = torch.ops.aten.sum.dim_IntList(mul_28, [-1]);  mul_28 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_28: "f32[1, 26]" = torch.ops.aten.add.Tensor(sum_5, arg65_1);  sum_5 = arg65_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_101: "f32[1, 26, 1]" = torch.ops.aten.unsqueeze.default(add_28, 2);  add_28 = None
        unsqueeze_102: "f32[1, 26, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_101, 3);  unsqueeze_101 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        relu_11: "f32[1, 26, 1, 1]" = torch.ops.aten.relu.default(unsqueeze_102);  unsqueeze_102 = None

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_10: "f32[1, 26]" = torch.ops.aten.reshape.default(relu_11, [1, 26]);  relu_11 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_103: "f32[1, 1, 26]" = torch.ops.aten.unsqueeze.default(view_10, 1);  view_10 = None
        view_11: "f32[104, 26]" = torch.ops.aten.reshape.default(arg66_1, [104, 26]);  arg66_1 = None
        mul_29: "f32[1, 104, 26]" = torch.ops.aten.mul.Tensor(unsqueeze_103, view_11);  unsqueeze_103 = view_11 = None
        sum_6: "f32[1, 104]" = torch.ops.aten.sum.dim_IntList(mul_29, [-1]);  mul_29 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_29: "f32[1, 104]" = torch.ops.aten.add.Tensor(sum_6, arg67_1);  sum_6 = arg67_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_104: "f32[1, 104, 1]" = torch.ops.aten.unsqueeze.default(add_29, 2);  add_29 = None
        unsqueeze_105: "f32[1, 104, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_104, 3);  unsqueeze_104 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_2: "f32[1, 104, 1, 1]" = torch.ops.aten.sigmoid.default(unsqueeze_105);  unsqueeze_105 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_30: "f32[1, 104, 28, 28]" = torch.ops.aten.mul.Tensor(sigmoid_2, relu_10);  sigmoid_2 = relu_10 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:147 in forward, code: x = x + self.f(x)
        convolution_11: "f32[1, 104, 28, 28]" = torch.ops.aten.convolution.default(mul_30, arg68_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_30 = arg68_1 = None
        unsqueeze_106: "f32[104, 1]" = torch.ops.aten.unsqueeze.default(arg69_1, -1);  arg69_1 = None
        unsqueeze_107: "f32[104, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_106, -1);  unsqueeze_106 = None
        sub_11: "f32[1, 104, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_11, unsqueeze_107);  convolution_11 = unsqueeze_107 = None
        add_30: "f32[104]" = torch.ops.aten.add.Tensor(arg70_1, 1e-05);  arg70_1 = None
        rsqrt_11: "f32[104]" = torch.ops.aten.rsqrt.default(add_30);  add_30 = None
        unsqueeze_108: "f32[104, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_11, -1);  rsqrt_11 = None
        unsqueeze_109: "f32[104, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_108, -1);  unsqueeze_108 = None
        mul_31: "f32[1, 104, 28, 28]" = torch.ops.aten.mul.Tensor(sub_11, unsqueeze_109);  sub_11 = unsqueeze_109 = None
        unsqueeze_110: "f32[104, 1]" = torch.ops.aten.unsqueeze.default(arg71_1, -1);  arg71_1 = None
        unsqueeze_111: "f32[104, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_110, -1);  unsqueeze_110 = None
        mul_32: "f32[1, 104, 28, 28]" = torch.ops.aten.mul.Tensor(mul_31, unsqueeze_111);  mul_31 = unsqueeze_111 = None
        unsqueeze_112: "f32[104, 1]" = torch.ops.aten.unsqueeze.default(arg72_1, -1);  arg72_1 = None
        unsqueeze_113: "f32[104, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_112, -1);  unsqueeze_112 = None
        add_31: "f32[1, 104, 28, 28]" = torch.ops.aten.add.Tensor(mul_32, unsqueeze_113);  mul_32 = unsqueeze_113 = None
        add_32: "f32[1, 104, 28, 28]" = torch.ops.aten.add.Tensor(relu_8, add_31);  relu_8 = add_31 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:148 in forward, code: return self.activation(x)
        relu_12: "f32[1, 104, 28, 28]" = torch.ops.aten.relu.default(add_32);  add_32 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:147 in forward, code: x = x + self.f(x)
        convolution_12: "f32[1, 104, 28, 28]" = torch.ops.aten.convolution.default(relu_12, arg73_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg73_1 = None
        unsqueeze_114: "f32[104, 1]" = torch.ops.aten.unsqueeze.default(arg74_1, -1);  arg74_1 = None
        unsqueeze_115: "f32[104, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_114, -1);  unsqueeze_114 = None
        sub_12: "f32[1, 104, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_12, unsqueeze_115);  convolution_12 = unsqueeze_115 = None
        add_33: "f32[104]" = torch.ops.aten.add.Tensor(arg75_1, 1e-05);  arg75_1 = None
        rsqrt_12: "f32[104]" = torch.ops.aten.rsqrt.default(add_33);  add_33 = None
        unsqueeze_116: "f32[104, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_12, -1);  rsqrt_12 = None
        unsqueeze_117: "f32[104, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_116, -1);  unsqueeze_116 = None
        mul_33: "f32[1, 104, 28, 28]" = torch.ops.aten.mul.Tensor(sub_12, unsqueeze_117);  sub_12 = unsqueeze_117 = None
        unsqueeze_118: "f32[104, 1]" = torch.ops.aten.unsqueeze.default(arg76_1, -1);  arg76_1 = None
        unsqueeze_119: "f32[104, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_118, -1);  unsqueeze_118 = None
        mul_34: "f32[1, 104, 28, 28]" = torch.ops.aten.mul.Tensor(mul_33, unsqueeze_119);  mul_33 = unsqueeze_119 = None
        unsqueeze_120: "f32[104, 1]" = torch.ops.aten.unsqueeze.default(arg77_1, -1);  arg77_1 = None
        unsqueeze_121: "f32[104, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_120, -1);  unsqueeze_120 = None
        add_34: "f32[1, 104, 28, 28]" = torch.ops.aten.add.Tensor(mul_34, unsqueeze_121);  mul_34 = unsqueeze_121 = None
        relu_13: "f32[1, 104, 28, 28]" = torch.ops.aten.relu.default(add_34);  add_34 = None
        convolution_13: "f32[1, 104, 28, 28]" = torch.ops.aten.convolution.default(relu_13, arg78_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 13);  relu_13 = arg78_1 = None
        unsqueeze_122: "f32[104, 1]" = torch.ops.aten.unsqueeze.default(arg79_1, -1);  arg79_1 = None
        unsqueeze_123: "f32[104, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_122, -1);  unsqueeze_122 = None
        sub_13: "f32[1, 104, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_13, unsqueeze_123);  convolution_13 = unsqueeze_123 = None
        add_35: "f32[104]" = torch.ops.aten.add.Tensor(arg80_1, 1e-05);  arg80_1 = None
        rsqrt_13: "f32[104]" = torch.ops.aten.rsqrt.default(add_35);  add_35 = None
        unsqueeze_124: "f32[104, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_13, -1);  rsqrt_13 = None
        unsqueeze_125: "f32[104, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_124, -1);  unsqueeze_124 = None
        mul_35: "f32[1, 104, 28, 28]" = torch.ops.aten.mul.Tensor(sub_13, unsqueeze_125);  sub_13 = unsqueeze_125 = None
        unsqueeze_126: "f32[104, 1]" = torch.ops.aten.unsqueeze.default(arg81_1, -1);  arg81_1 = None
        unsqueeze_127: "f32[104, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_126, -1);  unsqueeze_126 = None
        mul_36: "f32[1, 104, 28, 28]" = torch.ops.aten.mul.Tensor(mul_35, unsqueeze_127);  mul_35 = unsqueeze_127 = None
        unsqueeze_128: "f32[104, 1]" = torch.ops.aten.unsqueeze.default(arg82_1, -1);  arg82_1 = None
        unsqueeze_129: "f32[104, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_128, -1);  unsqueeze_128 = None
        add_36: "f32[1, 104, 28, 28]" = torch.ops.aten.add.Tensor(mul_36, unsqueeze_129);  mul_36 = unsqueeze_129 = None
        relu_14: "f32[1, 104, 28, 28]" = torch.ops.aten.relu.default(add_36);  add_36 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_3: "f32[1, 104, 1, 1]" = torch.ops.aten.mean.dim(relu_14, [-1, -2], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_12: "f32[1, 104]" = torch.ops.aten.reshape.default(mean_3, [1, 104]);  mean_3 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_130: "f32[1, 1, 104]" = torch.ops.aten.unsqueeze.default(view_12, 1);  view_12 = None
        view_13: "f32[26, 104]" = torch.ops.aten.reshape.default(arg83_1, [26, 104]);  arg83_1 = None
        mul_37: "f32[1, 26, 104]" = torch.ops.aten.mul.Tensor(unsqueeze_130, view_13);  unsqueeze_130 = view_13 = None
        sum_7: "f32[1, 26]" = torch.ops.aten.sum.dim_IntList(mul_37, [-1]);  mul_37 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_37: "f32[1, 26]" = torch.ops.aten.add.Tensor(sum_7, arg84_1);  sum_7 = arg84_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_131: "f32[1, 26, 1]" = torch.ops.aten.unsqueeze.default(add_37, 2);  add_37 = None
        unsqueeze_132: "f32[1, 26, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_131, 3);  unsqueeze_131 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        relu_15: "f32[1, 26, 1, 1]" = torch.ops.aten.relu.default(unsqueeze_132);  unsqueeze_132 = None

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_14: "f32[1, 26]" = torch.ops.aten.reshape.default(relu_15, [1, 26]);  relu_15 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_133: "f32[1, 1, 26]" = torch.ops.aten.unsqueeze.default(view_14, 1);  view_14 = None
        view_15: "f32[104, 26]" = torch.ops.aten.reshape.default(arg85_1, [104, 26]);  arg85_1 = None
        mul_38: "f32[1, 104, 26]" = torch.ops.aten.mul.Tensor(unsqueeze_133, view_15);  unsqueeze_133 = view_15 = None
        sum_8: "f32[1, 104]" = torch.ops.aten.sum.dim_IntList(mul_38, [-1]);  mul_38 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_38: "f32[1, 104]" = torch.ops.aten.add.Tensor(sum_8, arg86_1);  sum_8 = arg86_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_134: "f32[1, 104, 1]" = torch.ops.aten.unsqueeze.default(add_38, 2);  add_38 = None
        unsqueeze_135: "f32[1, 104, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_134, 3);  unsqueeze_134 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_3: "f32[1, 104, 1, 1]" = torch.ops.aten.sigmoid.default(unsqueeze_135);  unsqueeze_135 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_39: "f32[1, 104, 28, 28]" = torch.ops.aten.mul.Tensor(sigmoid_3, relu_14);  sigmoid_3 = relu_14 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:147 in forward, code: x = x + self.f(x)
        convolution_14: "f32[1, 104, 28, 28]" = torch.ops.aten.convolution.default(mul_39, arg87_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_39 = arg87_1 = None
        unsqueeze_136: "f32[104, 1]" = torch.ops.aten.unsqueeze.default(arg88_1, -1);  arg88_1 = None
        unsqueeze_137: "f32[104, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_136, -1);  unsqueeze_136 = None
        sub_14: "f32[1, 104, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_14, unsqueeze_137);  convolution_14 = unsqueeze_137 = None
        add_39: "f32[104]" = torch.ops.aten.add.Tensor(arg89_1, 1e-05);  arg89_1 = None
        rsqrt_14: "f32[104]" = torch.ops.aten.rsqrt.default(add_39);  add_39 = None
        unsqueeze_138: "f32[104, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_14, -1);  rsqrt_14 = None
        unsqueeze_139: "f32[104, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_138, -1);  unsqueeze_138 = None
        mul_40: "f32[1, 104, 28, 28]" = torch.ops.aten.mul.Tensor(sub_14, unsqueeze_139);  sub_14 = unsqueeze_139 = None
        unsqueeze_140: "f32[104, 1]" = torch.ops.aten.unsqueeze.default(arg90_1, -1);  arg90_1 = None
        unsqueeze_141: "f32[104, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_140, -1);  unsqueeze_140 = None
        mul_41: "f32[1, 104, 28, 28]" = torch.ops.aten.mul.Tensor(mul_40, unsqueeze_141);  mul_40 = unsqueeze_141 = None
        unsqueeze_142: "f32[104, 1]" = torch.ops.aten.unsqueeze.default(arg91_1, -1);  arg91_1 = None
        unsqueeze_143: "f32[104, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_142, -1);  unsqueeze_142 = None
        add_40: "f32[1, 104, 28, 28]" = torch.ops.aten.add.Tensor(mul_41, unsqueeze_143);  mul_41 = unsqueeze_143 = None
        add_41: "f32[1, 104, 28, 28]" = torch.ops.aten.add.Tensor(relu_12, add_40);  relu_12 = add_40 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:148 in forward, code: return self.activation(x)
        relu_16: "f32[1, 104, 28, 28]" = torch.ops.aten.relu.default(add_41);  add_41 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:145 in forward, code: x = self.proj(x) + self.f(x)
        convolution_15: "f32[1, 208, 14, 14]" = torch.ops.aten.convolution.default(relu_16, arg92_1, None, [2, 2], [0, 0], [1, 1], False, [0, 0], 1);  arg92_1 = None
        unsqueeze_144: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg93_1, -1);  arg93_1 = None
        unsqueeze_145: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_144, -1);  unsqueeze_144 = None
        sub_15: "f32[1, 208, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_15, unsqueeze_145);  convolution_15 = unsqueeze_145 = None
        add_42: "f32[208]" = torch.ops.aten.add.Tensor(arg94_1, 1e-05);  arg94_1 = None
        rsqrt_15: "f32[208]" = torch.ops.aten.rsqrt.default(add_42);  add_42 = None
        unsqueeze_146: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_15, -1);  rsqrt_15 = None
        unsqueeze_147: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_146, -1);  unsqueeze_146 = None
        mul_42: "f32[1, 208, 14, 14]" = torch.ops.aten.mul.Tensor(sub_15, unsqueeze_147);  sub_15 = unsqueeze_147 = None
        unsqueeze_148: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg95_1, -1);  arg95_1 = None
        unsqueeze_149: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_148, -1);  unsqueeze_148 = None
        mul_43: "f32[1, 208, 14, 14]" = torch.ops.aten.mul.Tensor(mul_42, unsqueeze_149);  mul_42 = unsqueeze_149 = None
        unsqueeze_150: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg96_1, -1);  arg96_1 = None
        unsqueeze_151: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_150, -1);  unsqueeze_150 = None
        add_43: "f32[1, 208, 14, 14]" = torch.ops.aten.add.Tensor(mul_43, unsqueeze_151);  mul_43 = unsqueeze_151 = None
        convolution_16: "f32[1, 208, 28, 28]" = torch.ops.aten.convolution.default(relu_16, arg97_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_16 = arg97_1 = None
        unsqueeze_152: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg98_1, -1);  arg98_1 = None
        unsqueeze_153: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_152, -1);  unsqueeze_152 = None
        sub_16: "f32[1, 208, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_16, unsqueeze_153);  convolution_16 = unsqueeze_153 = None
        add_44: "f32[208]" = torch.ops.aten.add.Tensor(arg99_1, 1e-05);  arg99_1 = None
        rsqrt_16: "f32[208]" = torch.ops.aten.rsqrt.default(add_44);  add_44 = None
        unsqueeze_154: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_16, -1);  rsqrt_16 = None
        unsqueeze_155: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_154, -1);  unsqueeze_154 = None
        mul_44: "f32[1, 208, 28, 28]" = torch.ops.aten.mul.Tensor(sub_16, unsqueeze_155);  sub_16 = unsqueeze_155 = None
        unsqueeze_156: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg100_1, -1);  arg100_1 = None
        unsqueeze_157: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_156, -1);  unsqueeze_156 = None
        mul_45: "f32[1, 208, 28, 28]" = torch.ops.aten.mul.Tensor(mul_44, unsqueeze_157);  mul_44 = unsqueeze_157 = None
        unsqueeze_158: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg101_1, -1);  arg101_1 = None
        unsqueeze_159: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_158, -1);  unsqueeze_158 = None
        add_45: "f32[1, 208, 28, 28]" = torch.ops.aten.add.Tensor(mul_45, unsqueeze_159);  mul_45 = unsqueeze_159 = None
        relu_17: "f32[1, 208, 28, 28]" = torch.ops.aten.relu.default(add_45);  add_45 = None
        convolution_17: "f32[1, 208, 14, 14]" = torch.ops.aten.convolution.default(relu_17, arg102_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 26);  relu_17 = arg102_1 = None
        unsqueeze_160: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg103_1, -1);  arg103_1 = None
        unsqueeze_161: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_160, -1);  unsqueeze_160 = None
        sub_17: "f32[1, 208, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_17, unsqueeze_161);  convolution_17 = unsqueeze_161 = None
        add_46: "f32[208]" = torch.ops.aten.add.Tensor(arg104_1, 1e-05);  arg104_1 = None
        rsqrt_17: "f32[208]" = torch.ops.aten.rsqrt.default(add_46);  add_46 = None
        unsqueeze_162: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_17, -1);  rsqrt_17 = None
        unsqueeze_163: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_162, -1);  unsqueeze_162 = None
        mul_46: "f32[1, 208, 14, 14]" = torch.ops.aten.mul.Tensor(sub_17, unsqueeze_163);  sub_17 = unsqueeze_163 = None
        unsqueeze_164: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg105_1, -1);  arg105_1 = None
        unsqueeze_165: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_164, -1);  unsqueeze_164 = None
        mul_47: "f32[1, 208, 14, 14]" = torch.ops.aten.mul.Tensor(mul_46, unsqueeze_165);  mul_46 = unsqueeze_165 = None
        unsqueeze_166: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg106_1, -1);  arg106_1 = None
        unsqueeze_167: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_166, -1);  unsqueeze_166 = None
        add_47: "f32[1, 208, 14, 14]" = torch.ops.aten.add.Tensor(mul_47, unsqueeze_167);  mul_47 = unsqueeze_167 = None
        relu_18: "f32[1, 208, 14, 14]" = torch.ops.aten.relu.default(add_47);  add_47 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_4: "f32[1, 208, 1, 1]" = torch.ops.aten.mean.dim(relu_18, [-1, -2], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_16: "f32[1, 208]" = torch.ops.aten.reshape.default(mean_4, [1, 208]);  mean_4 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_168: "f32[1, 1, 208]" = torch.ops.aten.unsqueeze.default(view_16, 1);  view_16 = None
        view_17: "f32[26, 208]" = torch.ops.aten.reshape.default(arg107_1, [26, 208]);  arg107_1 = None
        mul_48: "f32[1, 26, 208]" = torch.ops.aten.mul.Tensor(unsqueeze_168, view_17);  unsqueeze_168 = view_17 = None
        sum_9: "f32[1, 26]" = torch.ops.aten.sum.dim_IntList(mul_48, [-1]);  mul_48 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_48: "f32[1, 26]" = torch.ops.aten.add.Tensor(sum_9, arg108_1);  sum_9 = arg108_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_169: "f32[1, 26, 1]" = torch.ops.aten.unsqueeze.default(add_48, 2);  add_48 = None
        unsqueeze_170: "f32[1, 26, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_169, 3);  unsqueeze_169 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        relu_19: "f32[1, 26, 1, 1]" = torch.ops.aten.relu.default(unsqueeze_170);  unsqueeze_170 = None

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_18: "f32[1, 26]" = torch.ops.aten.reshape.default(relu_19, [1, 26]);  relu_19 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_171: "f32[1, 1, 26]" = torch.ops.aten.unsqueeze.default(view_18, 1);  view_18 = None
        view_19: "f32[208, 26]" = torch.ops.aten.reshape.default(arg109_1, [208, 26]);  arg109_1 = None
        mul_49: "f32[1, 208, 26]" = torch.ops.aten.mul.Tensor(unsqueeze_171, view_19);  unsqueeze_171 = view_19 = None
        sum_10: "f32[1, 208]" = torch.ops.aten.sum.dim_IntList(mul_49, [-1]);  mul_49 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_49: "f32[1, 208]" = torch.ops.aten.add.Tensor(sum_10, arg110_1);  sum_10 = arg110_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_172: "f32[1, 208, 1]" = torch.ops.aten.unsqueeze.default(add_49, 2);  add_49 = None
        unsqueeze_173: "f32[1, 208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_172, 3);  unsqueeze_172 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_4: "f32[1, 208, 1, 1]" = torch.ops.aten.sigmoid.default(unsqueeze_173);  unsqueeze_173 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_50: "f32[1, 208, 14, 14]" = torch.ops.aten.mul.Tensor(sigmoid_4, relu_18);  sigmoid_4 = relu_18 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:145 in forward, code: x = self.proj(x) + self.f(x)
        convolution_18: "f32[1, 208, 14, 14]" = torch.ops.aten.convolution.default(mul_50, arg111_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_50 = arg111_1 = None
        unsqueeze_174: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg112_1, -1);  arg112_1 = None
        unsqueeze_175: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_174, -1);  unsqueeze_174 = None
        sub_18: "f32[1, 208, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_18, unsqueeze_175);  convolution_18 = unsqueeze_175 = None
        add_50: "f32[208]" = torch.ops.aten.add.Tensor(arg113_1, 1e-05);  arg113_1 = None
        rsqrt_18: "f32[208]" = torch.ops.aten.rsqrt.default(add_50);  add_50 = None
        unsqueeze_176: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_18, -1);  rsqrt_18 = None
        unsqueeze_177: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_176, -1);  unsqueeze_176 = None
        mul_51: "f32[1, 208, 14, 14]" = torch.ops.aten.mul.Tensor(sub_18, unsqueeze_177);  sub_18 = unsqueeze_177 = None
        unsqueeze_178: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg114_1, -1);  arg114_1 = None
        unsqueeze_179: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_178, -1);  unsqueeze_178 = None
        mul_52: "f32[1, 208, 14, 14]" = torch.ops.aten.mul.Tensor(mul_51, unsqueeze_179);  mul_51 = unsqueeze_179 = None
        unsqueeze_180: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg115_1, -1);  arg115_1 = None
        unsqueeze_181: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_180, -1);  unsqueeze_180 = None
        add_51: "f32[1, 208, 14, 14]" = torch.ops.aten.add.Tensor(mul_52, unsqueeze_181);  mul_52 = unsqueeze_181 = None
        add_52: "f32[1, 208, 14, 14]" = torch.ops.aten.add.Tensor(add_43, add_51);  add_43 = add_51 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:148 in forward, code: return self.activation(x)
        relu_20: "f32[1, 208, 14, 14]" = torch.ops.aten.relu.default(add_52);  add_52 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:147 in forward, code: x = x + self.f(x)
        convolution_19: "f32[1, 208, 14, 14]" = torch.ops.aten.convolution.default(relu_20, arg116_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg116_1 = None
        unsqueeze_182: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg117_1, -1);  arg117_1 = None
        unsqueeze_183: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_182, -1);  unsqueeze_182 = None
        sub_19: "f32[1, 208, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_19, unsqueeze_183);  convolution_19 = unsqueeze_183 = None
        add_53: "f32[208]" = torch.ops.aten.add.Tensor(arg118_1, 1e-05);  arg118_1 = None
        rsqrt_19: "f32[208]" = torch.ops.aten.rsqrt.default(add_53);  add_53 = None
        unsqueeze_184: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_19, -1);  rsqrt_19 = None
        unsqueeze_185: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_184, -1);  unsqueeze_184 = None
        mul_53: "f32[1, 208, 14, 14]" = torch.ops.aten.mul.Tensor(sub_19, unsqueeze_185);  sub_19 = unsqueeze_185 = None
        unsqueeze_186: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg119_1, -1);  arg119_1 = None
        unsqueeze_187: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_186, -1);  unsqueeze_186 = None
        mul_54: "f32[1, 208, 14, 14]" = torch.ops.aten.mul.Tensor(mul_53, unsqueeze_187);  mul_53 = unsqueeze_187 = None
        unsqueeze_188: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg120_1, -1);  arg120_1 = None
        unsqueeze_189: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_188, -1);  unsqueeze_188 = None
        add_54: "f32[1, 208, 14, 14]" = torch.ops.aten.add.Tensor(mul_54, unsqueeze_189);  mul_54 = unsqueeze_189 = None
        relu_21: "f32[1, 208, 14, 14]" = torch.ops.aten.relu.default(add_54);  add_54 = None
        convolution_20: "f32[1, 208, 14, 14]" = torch.ops.aten.convolution.default(relu_21, arg121_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 26);  relu_21 = arg121_1 = None
        unsqueeze_190: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg122_1, -1);  arg122_1 = None
        unsqueeze_191: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_190, -1);  unsqueeze_190 = None
        sub_20: "f32[1, 208, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_20, unsqueeze_191);  convolution_20 = unsqueeze_191 = None
        add_55: "f32[208]" = torch.ops.aten.add.Tensor(arg123_1, 1e-05);  arg123_1 = None
        rsqrt_20: "f32[208]" = torch.ops.aten.rsqrt.default(add_55);  add_55 = None
        unsqueeze_192: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_20, -1);  rsqrt_20 = None
        unsqueeze_193: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_192, -1);  unsqueeze_192 = None
        mul_55: "f32[1, 208, 14, 14]" = torch.ops.aten.mul.Tensor(sub_20, unsqueeze_193);  sub_20 = unsqueeze_193 = None
        unsqueeze_194: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg124_1, -1);  arg124_1 = None
        unsqueeze_195: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_194, -1);  unsqueeze_194 = None
        mul_56: "f32[1, 208, 14, 14]" = torch.ops.aten.mul.Tensor(mul_55, unsqueeze_195);  mul_55 = unsqueeze_195 = None
        unsqueeze_196: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg125_1, -1);  arg125_1 = None
        unsqueeze_197: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_196, -1);  unsqueeze_196 = None
        add_56: "f32[1, 208, 14, 14]" = torch.ops.aten.add.Tensor(mul_56, unsqueeze_197);  mul_56 = unsqueeze_197 = None
        relu_22: "f32[1, 208, 14, 14]" = torch.ops.aten.relu.default(add_56);  add_56 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_5: "f32[1, 208, 1, 1]" = torch.ops.aten.mean.dim(relu_22, [-1, -2], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_20: "f32[1, 208]" = torch.ops.aten.reshape.default(mean_5, [1, 208]);  mean_5 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_198: "f32[1, 1, 208]" = torch.ops.aten.unsqueeze.default(view_20, 1);  view_20 = None
        view_21: "f32[52, 208]" = torch.ops.aten.reshape.default(arg126_1, [52, 208]);  arg126_1 = None
        mul_57: "f32[1, 52, 208]" = torch.ops.aten.mul.Tensor(unsqueeze_198, view_21);  unsqueeze_198 = view_21 = None
        sum_11: "f32[1, 52]" = torch.ops.aten.sum.dim_IntList(mul_57, [-1]);  mul_57 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_57: "f32[1, 52]" = torch.ops.aten.add.Tensor(sum_11, arg127_1);  sum_11 = arg127_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_199: "f32[1, 52, 1]" = torch.ops.aten.unsqueeze.default(add_57, 2);  add_57 = None
        unsqueeze_200: "f32[1, 52, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_199, 3);  unsqueeze_199 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        relu_23: "f32[1, 52, 1, 1]" = torch.ops.aten.relu.default(unsqueeze_200);  unsqueeze_200 = None

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_22: "f32[1, 52]" = torch.ops.aten.reshape.default(relu_23, [1, 52]);  relu_23 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_201: "f32[1, 1, 52]" = torch.ops.aten.unsqueeze.default(view_22, 1);  view_22 = None
        view_23: "f32[208, 52]" = torch.ops.aten.reshape.default(arg128_1, [208, 52]);  arg128_1 = None
        mul_58: "f32[1, 208, 52]" = torch.ops.aten.mul.Tensor(unsqueeze_201, view_23);  unsqueeze_201 = view_23 = None
        sum_12: "f32[1, 208]" = torch.ops.aten.sum.dim_IntList(mul_58, [-1]);  mul_58 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_58: "f32[1, 208]" = torch.ops.aten.add.Tensor(sum_12, arg129_1);  sum_12 = arg129_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_202: "f32[1, 208, 1]" = torch.ops.aten.unsqueeze.default(add_58, 2);  add_58 = None
        unsqueeze_203: "f32[1, 208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_202, 3);  unsqueeze_202 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_5: "f32[1, 208, 1, 1]" = torch.ops.aten.sigmoid.default(unsqueeze_203);  unsqueeze_203 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_59: "f32[1, 208, 14, 14]" = torch.ops.aten.mul.Tensor(sigmoid_5, relu_22);  sigmoid_5 = relu_22 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:147 in forward, code: x = x + self.f(x)
        convolution_21: "f32[1, 208, 14, 14]" = torch.ops.aten.convolution.default(mul_59, arg130_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_59 = arg130_1 = None
        unsqueeze_204: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg131_1, -1);  arg131_1 = None
        unsqueeze_205: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_204, -1);  unsqueeze_204 = None
        sub_21: "f32[1, 208, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_21, unsqueeze_205);  convolution_21 = unsqueeze_205 = None
        add_59: "f32[208]" = torch.ops.aten.add.Tensor(arg132_1, 1e-05);  arg132_1 = None
        rsqrt_21: "f32[208]" = torch.ops.aten.rsqrt.default(add_59);  add_59 = None
        unsqueeze_206: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_21, -1);  rsqrt_21 = None
        unsqueeze_207: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_206, -1);  unsqueeze_206 = None
        mul_60: "f32[1, 208, 14, 14]" = torch.ops.aten.mul.Tensor(sub_21, unsqueeze_207);  sub_21 = unsqueeze_207 = None
        unsqueeze_208: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg133_1, -1);  arg133_1 = None
        unsqueeze_209: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_208, -1);  unsqueeze_208 = None
        mul_61: "f32[1, 208, 14, 14]" = torch.ops.aten.mul.Tensor(mul_60, unsqueeze_209);  mul_60 = unsqueeze_209 = None
        unsqueeze_210: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg134_1, -1);  arg134_1 = None
        unsqueeze_211: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_210, -1);  unsqueeze_210 = None
        add_60: "f32[1, 208, 14, 14]" = torch.ops.aten.add.Tensor(mul_61, unsqueeze_211);  mul_61 = unsqueeze_211 = None
        add_61: "f32[1, 208, 14, 14]" = torch.ops.aten.add.Tensor(relu_20, add_60);  relu_20 = add_60 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:148 in forward, code: return self.activation(x)
        relu_24: "f32[1, 208, 14, 14]" = torch.ops.aten.relu.default(add_61);  add_61 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:147 in forward, code: x = x + self.f(x)
        convolution_22: "f32[1, 208, 14, 14]" = torch.ops.aten.convolution.default(relu_24, arg135_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg135_1 = None
        unsqueeze_212: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg136_1, -1);  arg136_1 = None
        unsqueeze_213: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_212, -1);  unsqueeze_212 = None
        sub_22: "f32[1, 208, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_22, unsqueeze_213);  convolution_22 = unsqueeze_213 = None
        add_62: "f32[208]" = torch.ops.aten.add.Tensor(arg137_1, 1e-05);  arg137_1 = None
        rsqrt_22: "f32[208]" = torch.ops.aten.rsqrt.default(add_62);  add_62 = None
        unsqueeze_214: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_22, -1);  rsqrt_22 = None
        unsqueeze_215: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_214, -1);  unsqueeze_214 = None
        mul_62: "f32[1, 208, 14, 14]" = torch.ops.aten.mul.Tensor(sub_22, unsqueeze_215);  sub_22 = unsqueeze_215 = None
        unsqueeze_216: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg138_1, -1);  arg138_1 = None
        unsqueeze_217: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_216, -1);  unsqueeze_216 = None
        mul_63: "f32[1, 208, 14, 14]" = torch.ops.aten.mul.Tensor(mul_62, unsqueeze_217);  mul_62 = unsqueeze_217 = None
        unsqueeze_218: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg139_1, -1);  arg139_1 = None
        unsqueeze_219: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_218, -1);  unsqueeze_218 = None
        add_63: "f32[1, 208, 14, 14]" = torch.ops.aten.add.Tensor(mul_63, unsqueeze_219);  mul_63 = unsqueeze_219 = None
        relu_25: "f32[1, 208, 14, 14]" = torch.ops.aten.relu.default(add_63);  add_63 = None
        convolution_23: "f32[1, 208, 14, 14]" = torch.ops.aten.convolution.default(relu_25, arg140_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 26);  relu_25 = arg140_1 = None
        unsqueeze_220: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg141_1, -1);  arg141_1 = None
        unsqueeze_221: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_220, -1);  unsqueeze_220 = None
        sub_23: "f32[1, 208, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_23, unsqueeze_221);  convolution_23 = unsqueeze_221 = None
        add_64: "f32[208]" = torch.ops.aten.add.Tensor(arg142_1, 1e-05);  arg142_1 = None
        rsqrt_23: "f32[208]" = torch.ops.aten.rsqrt.default(add_64);  add_64 = None
        unsqueeze_222: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_23, -1);  rsqrt_23 = None
        unsqueeze_223: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_222, -1);  unsqueeze_222 = None
        mul_64: "f32[1, 208, 14, 14]" = torch.ops.aten.mul.Tensor(sub_23, unsqueeze_223);  sub_23 = unsqueeze_223 = None
        unsqueeze_224: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg143_1, -1);  arg143_1 = None
        unsqueeze_225: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_224, -1);  unsqueeze_224 = None
        mul_65: "f32[1, 208, 14, 14]" = torch.ops.aten.mul.Tensor(mul_64, unsqueeze_225);  mul_64 = unsqueeze_225 = None
        unsqueeze_226: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg144_1, -1);  arg144_1 = None
        unsqueeze_227: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_226, -1);  unsqueeze_226 = None
        add_65: "f32[1, 208, 14, 14]" = torch.ops.aten.add.Tensor(mul_65, unsqueeze_227);  mul_65 = unsqueeze_227 = None
        relu_26: "f32[1, 208, 14, 14]" = torch.ops.aten.relu.default(add_65);  add_65 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_6: "f32[1, 208, 1, 1]" = torch.ops.aten.mean.dim(relu_26, [-1, -2], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_24: "f32[1, 208]" = torch.ops.aten.reshape.default(mean_6, [1, 208]);  mean_6 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_228: "f32[1, 1, 208]" = torch.ops.aten.unsqueeze.default(view_24, 1);  view_24 = None
        view_25: "f32[52, 208]" = torch.ops.aten.reshape.default(arg145_1, [52, 208]);  arg145_1 = None
        mul_66: "f32[1, 52, 208]" = torch.ops.aten.mul.Tensor(unsqueeze_228, view_25);  unsqueeze_228 = view_25 = None
        sum_13: "f32[1, 52]" = torch.ops.aten.sum.dim_IntList(mul_66, [-1]);  mul_66 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_66: "f32[1, 52]" = torch.ops.aten.add.Tensor(sum_13, arg146_1);  sum_13 = arg146_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_229: "f32[1, 52, 1]" = torch.ops.aten.unsqueeze.default(add_66, 2);  add_66 = None
        unsqueeze_230: "f32[1, 52, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_229, 3);  unsqueeze_229 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        relu_27: "f32[1, 52, 1, 1]" = torch.ops.aten.relu.default(unsqueeze_230);  unsqueeze_230 = None

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_26: "f32[1, 52]" = torch.ops.aten.reshape.default(relu_27, [1, 52]);  relu_27 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_231: "f32[1, 1, 52]" = torch.ops.aten.unsqueeze.default(view_26, 1);  view_26 = None
        view_27: "f32[208, 52]" = torch.ops.aten.reshape.default(arg147_1, [208, 52]);  arg147_1 = None
        mul_67: "f32[1, 208, 52]" = torch.ops.aten.mul.Tensor(unsqueeze_231, view_27);  unsqueeze_231 = view_27 = None
        sum_14: "f32[1, 208]" = torch.ops.aten.sum.dim_IntList(mul_67, [-1]);  mul_67 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_67: "f32[1, 208]" = torch.ops.aten.add.Tensor(sum_14, arg148_1);  sum_14 = arg148_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_232: "f32[1, 208, 1]" = torch.ops.aten.unsqueeze.default(add_67, 2);  add_67 = None
        unsqueeze_233: "f32[1, 208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_232, 3);  unsqueeze_232 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_6: "f32[1, 208, 1, 1]" = torch.ops.aten.sigmoid.default(unsqueeze_233);  unsqueeze_233 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_68: "f32[1, 208, 14, 14]" = torch.ops.aten.mul.Tensor(sigmoid_6, relu_26);  sigmoid_6 = relu_26 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:147 in forward, code: x = x + self.f(x)
        convolution_24: "f32[1, 208, 14, 14]" = torch.ops.aten.convolution.default(mul_68, arg149_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_68 = arg149_1 = None
        unsqueeze_234: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg150_1, -1);  arg150_1 = None
        unsqueeze_235: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_234, -1);  unsqueeze_234 = None
        sub_24: "f32[1, 208, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_24, unsqueeze_235);  convolution_24 = unsqueeze_235 = None
        add_68: "f32[208]" = torch.ops.aten.add.Tensor(arg151_1, 1e-05);  arg151_1 = None
        rsqrt_24: "f32[208]" = torch.ops.aten.rsqrt.default(add_68);  add_68 = None
        unsqueeze_236: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_24, -1);  rsqrt_24 = None
        unsqueeze_237: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_236, -1);  unsqueeze_236 = None
        mul_69: "f32[1, 208, 14, 14]" = torch.ops.aten.mul.Tensor(sub_24, unsqueeze_237);  sub_24 = unsqueeze_237 = None
        unsqueeze_238: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg152_1, -1);  arg152_1 = None
        unsqueeze_239: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_238, -1);  unsqueeze_238 = None
        mul_70: "f32[1, 208, 14, 14]" = torch.ops.aten.mul.Tensor(mul_69, unsqueeze_239);  mul_69 = unsqueeze_239 = None
        unsqueeze_240: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg153_1, -1);  arg153_1 = None
        unsqueeze_241: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_240, -1);  unsqueeze_240 = None
        add_69: "f32[1, 208, 14, 14]" = torch.ops.aten.add.Tensor(mul_70, unsqueeze_241);  mul_70 = unsqueeze_241 = None
        add_70: "f32[1, 208, 14, 14]" = torch.ops.aten.add.Tensor(relu_24, add_69);  relu_24 = add_69 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:148 in forward, code: return self.activation(x)
        relu_28: "f32[1, 208, 14, 14]" = torch.ops.aten.relu.default(add_70);  add_70 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:147 in forward, code: x = x + self.f(x)
        convolution_25: "f32[1, 208, 14, 14]" = torch.ops.aten.convolution.default(relu_28, arg154_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg154_1 = None
        unsqueeze_242: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg155_1, -1);  arg155_1 = None
        unsqueeze_243: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_242, -1);  unsqueeze_242 = None
        sub_25: "f32[1, 208, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_25, unsqueeze_243);  convolution_25 = unsqueeze_243 = None
        add_71: "f32[208]" = torch.ops.aten.add.Tensor(arg156_1, 1e-05);  arg156_1 = None
        rsqrt_25: "f32[208]" = torch.ops.aten.rsqrt.default(add_71);  add_71 = None
        unsqueeze_244: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_25, -1);  rsqrt_25 = None
        unsqueeze_245: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_244, -1);  unsqueeze_244 = None
        mul_71: "f32[1, 208, 14, 14]" = torch.ops.aten.mul.Tensor(sub_25, unsqueeze_245);  sub_25 = unsqueeze_245 = None
        unsqueeze_246: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg157_1, -1);  arg157_1 = None
        unsqueeze_247: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_246, -1);  unsqueeze_246 = None
        mul_72: "f32[1, 208, 14, 14]" = torch.ops.aten.mul.Tensor(mul_71, unsqueeze_247);  mul_71 = unsqueeze_247 = None
        unsqueeze_248: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg158_1, -1);  arg158_1 = None
        unsqueeze_249: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_248, -1);  unsqueeze_248 = None
        add_72: "f32[1, 208, 14, 14]" = torch.ops.aten.add.Tensor(mul_72, unsqueeze_249);  mul_72 = unsqueeze_249 = None
        relu_29: "f32[1, 208, 14, 14]" = torch.ops.aten.relu.default(add_72);  add_72 = None
        convolution_26: "f32[1, 208, 14, 14]" = torch.ops.aten.convolution.default(relu_29, arg159_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 26);  relu_29 = arg159_1 = None
        unsqueeze_250: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg160_1, -1);  arg160_1 = None
        unsqueeze_251: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_250, -1);  unsqueeze_250 = None
        sub_26: "f32[1, 208, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_26, unsqueeze_251);  convolution_26 = unsqueeze_251 = None
        add_73: "f32[208]" = torch.ops.aten.add.Tensor(arg161_1, 1e-05);  arg161_1 = None
        rsqrt_26: "f32[208]" = torch.ops.aten.rsqrt.default(add_73);  add_73 = None
        unsqueeze_252: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_26, -1);  rsqrt_26 = None
        unsqueeze_253: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_252, -1);  unsqueeze_252 = None
        mul_73: "f32[1, 208, 14, 14]" = torch.ops.aten.mul.Tensor(sub_26, unsqueeze_253);  sub_26 = unsqueeze_253 = None
        unsqueeze_254: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg162_1, -1);  arg162_1 = None
        unsqueeze_255: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_254, -1);  unsqueeze_254 = None
        mul_74: "f32[1, 208, 14, 14]" = torch.ops.aten.mul.Tensor(mul_73, unsqueeze_255);  mul_73 = unsqueeze_255 = None
        unsqueeze_256: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg163_1, -1);  arg163_1 = None
        unsqueeze_257: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_256, -1);  unsqueeze_256 = None
        add_74: "f32[1, 208, 14, 14]" = torch.ops.aten.add.Tensor(mul_74, unsqueeze_257);  mul_74 = unsqueeze_257 = None
        relu_30: "f32[1, 208, 14, 14]" = torch.ops.aten.relu.default(add_74);  add_74 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_7: "f32[1, 208, 1, 1]" = torch.ops.aten.mean.dim(relu_30, [-1, -2], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_28: "f32[1, 208]" = torch.ops.aten.reshape.default(mean_7, [1, 208]);  mean_7 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_258: "f32[1, 1, 208]" = torch.ops.aten.unsqueeze.default(view_28, 1);  view_28 = None
        view_29: "f32[52, 208]" = torch.ops.aten.reshape.default(arg164_1, [52, 208]);  arg164_1 = None
        mul_75: "f32[1, 52, 208]" = torch.ops.aten.mul.Tensor(unsqueeze_258, view_29);  unsqueeze_258 = view_29 = None
        sum_15: "f32[1, 52]" = torch.ops.aten.sum.dim_IntList(mul_75, [-1]);  mul_75 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_75: "f32[1, 52]" = torch.ops.aten.add.Tensor(sum_15, arg165_1);  sum_15 = arg165_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_259: "f32[1, 52, 1]" = torch.ops.aten.unsqueeze.default(add_75, 2);  add_75 = None
        unsqueeze_260: "f32[1, 52, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_259, 3);  unsqueeze_259 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        relu_31: "f32[1, 52, 1, 1]" = torch.ops.aten.relu.default(unsqueeze_260);  unsqueeze_260 = None

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_30: "f32[1, 52]" = torch.ops.aten.reshape.default(relu_31, [1, 52]);  relu_31 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_261: "f32[1, 1, 52]" = torch.ops.aten.unsqueeze.default(view_30, 1);  view_30 = None
        view_31: "f32[208, 52]" = torch.ops.aten.reshape.default(arg166_1, [208, 52]);  arg166_1 = None
        mul_76: "f32[1, 208, 52]" = torch.ops.aten.mul.Tensor(unsqueeze_261, view_31);  unsqueeze_261 = view_31 = None
        sum_16: "f32[1, 208]" = torch.ops.aten.sum.dim_IntList(mul_76, [-1]);  mul_76 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_76: "f32[1, 208]" = torch.ops.aten.add.Tensor(sum_16, arg167_1);  sum_16 = arg167_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_262: "f32[1, 208, 1]" = torch.ops.aten.unsqueeze.default(add_76, 2);  add_76 = None
        unsqueeze_263: "f32[1, 208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_262, 3);  unsqueeze_262 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_7: "f32[1, 208, 1, 1]" = torch.ops.aten.sigmoid.default(unsqueeze_263);  unsqueeze_263 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_77: "f32[1, 208, 14, 14]" = torch.ops.aten.mul.Tensor(sigmoid_7, relu_30);  sigmoid_7 = relu_30 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:147 in forward, code: x = x + self.f(x)
        convolution_27: "f32[1, 208, 14, 14]" = torch.ops.aten.convolution.default(mul_77, arg168_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_77 = arg168_1 = None
        unsqueeze_264: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg169_1, -1);  arg169_1 = None
        unsqueeze_265: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_264, -1);  unsqueeze_264 = None
        sub_27: "f32[1, 208, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_27, unsqueeze_265);  convolution_27 = unsqueeze_265 = None
        add_77: "f32[208]" = torch.ops.aten.add.Tensor(arg170_1, 1e-05);  arg170_1 = None
        rsqrt_27: "f32[208]" = torch.ops.aten.rsqrt.default(add_77);  add_77 = None
        unsqueeze_266: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_27, -1);  rsqrt_27 = None
        unsqueeze_267: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_266, -1);  unsqueeze_266 = None
        mul_78: "f32[1, 208, 14, 14]" = torch.ops.aten.mul.Tensor(sub_27, unsqueeze_267);  sub_27 = unsqueeze_267 = None
        unsqueeze_268: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg171_1, -1);  arg171_1 = None
        unsqueeze_269: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_268, -1);  unsqueeze_268 = None
        mul_79: "f32[1, 208, 14, 14]" = torch.ops.aten.mul.Tensor(mul_78, unsqueeze_269);  mul_78 = unsqueeze_269 = None
        unsqueeze_270: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg172_1, -1);  arg172_1 = None
        unsqueeze_271: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_270, -1);  unsqueeze_270 = None
        add_78: "f32[1, 208, 14, 14]" = torch.ops.aten.add.Tensor(mul_79, unsqueeze_271);  mul_79 = unsqueeze_271 = None
        add_79: "f32[1, 208, 14, 14]" = torch.ops.aten.add.Tensor(relu_28, add_78);  relu_28 = add_78 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:148 in forward, code: return self.activation(x)
        relu_32: "f32[1, 208, 14, 14]" = torch.ops.aten.relu.default(add_79);  add_79 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:147 in forward, code: x = x + self.f(x)
        convolution_28: "f32[1, 208, 14, 14]" = torch.ops.aten.convolution.default(relu_32, arg173_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg173_1 = None
        unsqueeze_272: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg174_1, -1);  arg174_1 = None
        unsqueeze_273: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_272, -1);  unsqueeze_272 = None
        sub_28: "f32[1, 208, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_28, unsqueeze_273);  convolution_28 = unsqueeze_273 = None
        add_80: "f32[208]" = torch.ops.aten.add.Tensor(arg175_1, 1e-05);  arg175_1 = None
        rsqrt_28: "f32[208]" = torch.ops.aten.rsqrt.default(add_80);  add_80 = None
        unsqueeze_274: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_28, -1);  rsqrt_28 = None
        unsqueeze_275: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_274, -1);  unsqueeze_274 = None
        mul_80: "f32[1, 208, 14, 14]" = torch.ops.aten.mul.Tensor(sub_28, unsqueeze_275);  sub_28 = unsqueeze_275 = None
        unsqueeze_276: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg176_1, -1);  arg176_1 = None
        unsqueeze_277: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_276, -1);  unsqueeze_276 = None
        mul_81: "f32[1, 208, 14, 14]" = torch.ops.aten.mul.Tensor(mul_80, unsqueeze_277);  mul_80 = unsqueeze_277 = None
        unsqueeze_278: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg177_1, -1);  arg177_1 = None
        unsqueeze_279: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_278, -1);  unsqueeze_278 = None
        add_81: "f32[1, 208, 14, 14]" = torch.ops.aten.add.Tensor(mul_81, unsqueeze_279);  mul_81 = unsqueeze_279 = None
        relu_33: "f32[1, 208, 14, 14]" = torch.ops.aten.relu.default(add_81);  add_81 = None
        convolution_29: "f32[1, 208, 14, 14]" = torch.ops.aten.convolution.default(relu_33, arg178_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 26);  relu_33 = arg178_1 = None
        unsqueeze_280: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg179_1, -1);  arg179_1 = None
        unsqueeze_281: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_280, -1);  unsqueeze_280 = None
        sub_29: "f32[1, 208, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_29, unsqueeze_281);  convolution_29 = unsqueeze_281 = None
        add_82: "f32[208]" = torch.ops.aten.add.Tensor(arg180_1, 1e-05);  arg180_1 = None
        rsqrt_29: "f32[208]" = torch.ops.aten.rsqrt.default(add_82);  add_82 = None
        unsqueeze_282: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_29, -1);  rsqrt_29 = None
        unsqueeze_283: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_282, -1);  unsqueeze_282 = None
        mul_82: "f32[1, 208, 14, 14]" = torch.ops.aten.mul.Tensor(sub_29, unsqueeze_283);  sub_29 = unsqueeze_283 = None
        unsqueeze_284: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg181_1, -1);  arg181_1 = None
        unsqueeze_285: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_284, -1);  unsqueeze_284 = None
        mul_83: "f32[1, 208, 14, 14]" = torch.ops.aten.mul.Tensor(mul_82, unsqueeze_285);  mul_82 = unsqueeze_285 = None
        unsqueeze_286: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg182_1, -1);  arg182_1 = None
        unsqueeze_287: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_286, -1);  unsqueeze_286 = None
        add_83: "f32[1, 208, 14, 14]" = torch.ops.aten.add.Tensor(mul_83, unsqueeze_287);  mul_83 = unsqueeze_287 = None
        relu_34: "f32[1, 208, 14, 14]" = torch.ops.aten.relu.default(add_83);  add_83 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_8: "f32[1, 208, 1, 1]" = torch.ops.aten.mean.dim(relu_34, [-1, -2], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_32: "f32[1, 208]" = torch.ops.aten.reshape.default(mean_8, [1, 208]);  mean_8 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_288: "f32[1, 1, 208]" = torch.ops.aten.unsqueeze.default(view_32, 1);  view_32 = None
        view_33: "f32[52, 208]" = torch.ops.aten.reshape.default(arg183_1, [52, 208]);  arg183_1 = None
        mul_84: "f32[1, 52, 208]" = torch.ops.aten.mul.Tensor(unsqueeze_288, view_33);  unsqueeze_288 = view_33 = None
        sum_17: "f32[1, 52]" = torch.ops.aten.sum.dim_IntList(mul_84, [-1]);  mul_84 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_84: "f32[1, 52]" = torch.ops.aten.add.Tensor(sum_17, arg184_1);  sum_17 = arg184_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_289: "f32[1, 52, 1]" = torch.ops.aten.unsqueeze.default(add_84, 2);  add_84 = None
        unsqueeze_290: "f32[1, 52, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_289, 3);  unsqueeze_289 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        relu_35: "f32[1, 52, 1, 1]" = torch.ops.aten.relu.default(unsqueeze_290);  unsqueeze_290 = None

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_34: "f32[1, 52]" = torch.ops.aten.reshape.default(relu_35, [1, 52]);  relu_35 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_291: "f32[1, 1, 52]" = torch.ops.aten.unsqueeze.default(view_34, 1);  view_34 = None
        view_35: "f32[208, 52]" = torch.ops.aten.reshape.default(arg185_1, [208, 52]);  arg185_1 = None
        mul_85: "f32[1, 208, 52]" = torch.ops.aten.mul.Tensor(unsqueeze_291, view_35);  unsqueeze_291 = view_35 = None
        sum_18: "f32[1, 208]" = torch.ops.aten.sum.dim_IntList(mul_85, [-1]);  mul_85 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_85: "f32[1, 208]" = torch.ops.aten.add.Tensor(sum_18, arg186_1);  sum_18 = arg186_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_292: "f32[1, 208, 1]" = torch.ops.aten.unsqueeze.default(add_85, 2);  add_85 = None
        unsqueeze_293: "f32[1, 208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_292, 3);  unsqueeze_292 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_8: "f32[1, 208, 1, 1]" = torch.ops.aten.sigmoid.default(unsqueeze_293);  unsqueeze_293 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_86: "f32[1, 208, 14, 14]" = torch.ops.aten.mul.Tensor(sigmoid_8, relu_34);  sigmoid_8 = relu_34 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:147 in forward, code: x = x + self.f(x)
        convolution_30: "f32[1, 208, 14, 14]" = torch.ops.aten.convolution.default(mul_86, arg187_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_86 = arg187_1 = None
        unsqueeze_294: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg188_1, -1);  arg188_1 = None
        unsqueeze_295: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_294, -1);  unsqueeze_294 = None
        sub_30: "f32[1, 208, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_30, unsqueeze_295);  convolution_30 = unsqueeze_295 = None
        add_86: "f32[208]" = torch.ops.aten.add.Tensor(arg189_1, 1e-05);  arg189_1 = None
        rsqrt_30: "f32[208]" = torch.ops.aten.rsqrt.default(add_86);  add_86 = None
        unsqueeze_296: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_30, -1);  rsqrt_30 = None
        unsqueeze_297: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_296, -1);  unsqueeze_296 = None
        mul_87: "f32[1, 208, 14, 14]" = torch.ops.aten.mul.Tensor(sub_30, unsqueeze_297);  sub_30 = unsqueeze_297 = None
        unsqueeze_298: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg190_1, -1);  arg190_1 = None
        unsqueeze_299: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_298, -1);  unsqueeze_298 = None
        mul_88: "f32[1, 208, 14, 14]" = torch.ops.aten.mul.Tensor(mul_87, unsqueeze_299);  mul_87 = unsqueeze_299 = None
        unsqueeze_300: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg191_1, -1);  arg191_1 = None
        unsqueeze_301: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_300, -1);  unsqueeze_300 = None
        add_87: "f32[1, 208, 14, 14]" = torch.ops.aten.add.Tensor(mul_88, unsqueeze_301);  mul_88 = unsqueeze_301 = None
        add_88: "f32[1, 208, 14, 14]" = torch.ops.aten.add.Tensor(relu_32, add_87);  relu_32 = add_87 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:148 in forward, code: return self.activation(x)
        relu_36: "f32[1, 208, 14, 14]" = torch.ops.aten.relu.default(add_88);  add_88 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:147 in forward, code: x = x + self.f(x)
        convolution_31: "f32[1, 208, 14, 14]" = torch.ops.aten.convolution.default(relu_36, arg192_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg192_1 = None
        unsqueeze_302: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg193_1, -1);  arg193_1 = None
        unsqueeze_303: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_302, -1);  unsqueeze_302 = None
        sub_31: "f32[1, 208, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_31, unsqueeze_303);  convolution_31 = unsqueeze_303 = None
        add_89: "f32[208]" = torch.ops.aten.add.Tensor(arg194_1, 1e-05);  arg194_1 = None
        rsqrt_31: "f32[208]" = torch.ops.aten.rsqrt.default(add_89);  add_89 = None
        unsqueeze_304: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_31, -1);  rsqrt_31 = None
        unsqueeze_305: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_304, -1);  unsqueeze_304 = None
        mul_89: "f32[1, 208, 14, 14]" = torch.ops.aten.mul.Tensor(sub_31, unsqueeze_305);  sub_31 = unsqueeze_305 = None
        unsqueeze_306: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg195_1, -1);  arg195_1 = None
        unsqueeze_307: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_306, -1);  unsqueeze_306 = None
        mul_90: "f32[1, 208, 14, 14]" = torch.ops.aten.mul.Tensor(mul_89, unsqueeze_307);  mul_89 = unsqueeze_307 = None
        unsqueeze_308: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg196_1, -1);  arg196_1 = None
        unsqueeze_309: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_308, -1);  unsqueeze_308 = None
        add_90: "f32[1, 208, 14, 14]" = torch.ops.aten.add.Tensor(mul_90, unsqueeze_309);  mul_90 = unsqueeze_309 = None
        relu_37: "f32[1, 208, 14, 14]" = torch.ops.aten.relu.default(add_90);  add_90 = None
        convolution_32: "f32[1, 208, 14, 14]" = torch.ops.aten.convolution.default(relu_37, arg197_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 26);  relu_37 = arg197_1 = None
        unsqueeze_310: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg198_1, -1);  arg198_1 = None
        unsqueeze_311: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_310, -1);  unsqueeze_310 = None
        sub_32: "f32[1, 208, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_32, unsqueeze_311);  convolution_32 = unsqueeze_311 = None
        add_91: "f32[208]" = torch.ops.aten.add.Tensor(arg199_1, 1e-05);  arg199_1 = None
        rsqrt_32: "f32[208]" = torch.ops.aten.rsqrt.default(add_91);  add_91 = None
        unsqueeze_312: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_32, -1);  rsqrt_32 = None
        unsqueeze_313: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_312, -1);  unsqueeze_312 = None
        mul_91: "f32[1, 208, 14, 14]" = torch.ops.aten.mul.Tensor(sub_32, unsqueeze_313);  sub_32 = unsqueeze_313 = None
        unsqueeze_314: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg200_1, -1);  arg200_1 = None
        unsqueeze_315: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_314, -1);  unsqueeze_314 = None
        mul_92: "f32[1, 208, 14, 14]" = torch.ops.aten.mul.Tensor(mul_91, unsqueeze_315);  mul_91 = unsqueeze_315 = None
        unsqueeze_316: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg201_1, -1);  arg201_1 = None
        unsqueeze_317: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_316, -1);  unsqueeze_316 = None
        add_92: "f32[1, 208, 14, 14]" = torch.ops.aten.add.Tensor(mul_92, unsqueeze_317);  mul_92 = unsqueeze_317 = None
        relu_38: "f32[1, 208, 14, 14]" = torch.ops.aten.relu.default(add_92);  add_92 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_9: "f32[1, 208, 1, 1]" = torch.ops.aten.mean.dim(relu_38, [-1, -2], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_36: "f32[1, 208]" = torch.ops.aten.reshape.default(mean_9, [1, 208]);  mean_9 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_318: "f32[1, 1, 208]" = torch.ops.aten.unsqueeze.default(view_36, 1);  view_36 = None
        view_37: "f32[52, 208]" = torch.ops.aten.reshape.default(arg202_1, [52, 208]);  arg202_1 = None
        mul_93: "f32[1, 52, 208]" = torch.ops.aten.mul.Tensor(unsqueeze_318, view_37);  unsqueeze_318 = view_37 = None
        sum_19: "f32[1, 52]" = torch.ops.aten.sum.dim_IntList(mul_93, [-1]);  mul_93 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_93: "f32[1, 52]" = torch.ops.aten.add.Tensor(sum_19, arg203_1);  sum_19 = arg203_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_319: "f32[1, 52, 1]" = torch.ops.aten.unsqueeze.default(add_93, 2);  add_93 = None
        unsqueeze_320: "f32[1, 52, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_319, 3);  unsqueeze_319 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        relu_39: "f32[1, 52, 1, 1]" = torch.ops.aten.relu.default(unsqueeze_320);  unsqueeze_320 = None

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_38: "f32[1, 52]" = torch.ops.aten.reshape.default(relu_39, [1, 52]);  relu_39 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_321: "f32[1, 1, 52]" = torch.ops.aten.unsqueeze.default(view_38, 1);  view_38 = None
        view_39: "f32[208, 52]" = torch.ops.aten.reshape.default(arg204_1, [208, 52]);  arg204_1 = None
        mul_94: "f32[1, 208, 52]" = torch.ops.aten.mul.Tensor(unsqueeze_321, view_39);  unsqueeze_321 = view_39 = None
        sum_20: "f32[1, 208]" = torch.ops.aten.sum.dim_IntList(mul_94, [-1]);  mul_94 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_94: "f32[1, 208]" = torch.ops.aten.add.Tensor(sum_20, arg205_1);  sum_20 = arg205_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_322: "f32[1, 208, 1]" = torch.ops.aten.unsqueeze.default(add_94, 2);  add_94 = None
        unsqueeze_323: "f32[1, 208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_322, 3);  unsqueeze_322 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_9: "f32[1, 208, 1, 1]" = torch.ops.aten.sigmoid.default(unsqueeze_323);  unsqueeze_323 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_95: "f32[1, 208, 14, 14]" = torch.ops.aten.mul.Tensor(sigmoid_9, relu_38);  sigmoid_9 = relu_38 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:147 in forward, code: x = x + self.f(x)
        convolution_33: "f32[1, 208, 14, 14]" = torch.ops.aten.convolution.default(mul_95, arg206_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_95 = arg206_1 = None
        unsqueeze_324: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg207_1, -1);  arg207_1 = None
        unsqueeze_325: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_324, -1);  unsqueeze_324 = None
        sub_33: "f32[1, 208, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_33, unsqueeze_325);  convolution_33 = unsqueeze_325 = None
        add_95: "f32[208]" = torch.ops.aten.add.Tensor(arg208_1, 1e-05);  arg208_1 = None
        rsqrt_33: "f32[208]" = torch.ops.aten.rsqrt.default(add_95);  add_95 = None
        unsqueeze_326: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_33, -1);  rsqrt_33 = None
        unsqueeze_327: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_326, -1);  unsqueeze_326 = None
        mul_96: "f32[1, 208, 14, 14]" = torch.ops.aten.mul.Tensor(sub_33, unsqueeze_327);  sub_33 = unsqueeze_327 = None
        unsqueeze_328: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg209_1, -1);  arg209_1 = None
        unsqueeze_329: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_328, -1);  unsqueeze_328 = None
        mul_97: "f32[1, 208, 14, 14]" = torch.ops.aten.mul.Tensor(mul_96, unsqueeze_329);  mul_96 = unsqueeze_329 = None
        unsqueeze_330: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg210_1, -1);  arg210_1 = None
        unsqueeze_331: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_330, -1);  unsqueeze_330 = None
        add_96: "f32[1, 208, 14, 14]" = torch.ops.aten.add.Tensor(mul_97, unsqueeze_331);  mul_97 = unsqueeze_331 = None
        add_97: "f32[1, 208, 14, 14]" = torch.ops.aten.add.Tensor(relu_36, add_96);  relu_36 = add_96 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:148 in forward, code: return self.activation(x)
        relu_40: "f32[1, 208, 14, 14]" = torch.ops.aten.relu.default(add_97);  add_97 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:145 in forward, code: x = self.proj(x) + self.f(x)
        convolution_34: "f32[1, 440, 7, 7]" = torch.ops.aten.convolution.default(relu_40, arg211_1, None, [2, 2], [0, 0], [1, 1], False, [0, 0], 1);  arg211_1 = None
        unsqueeze_332: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg212_1, -1);  arg212_1 = None
        unsqueeze_333: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_332, -1);  unsqueeze_332 = None
        sub_34: "f32[1, 440, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_34, unsqueeze_333);  convolution_34 = unsqueeze_333 = None
        add_98: "f32[440]" = torch.ops.aten.add.Tensor(arg213_1, 1e-05);  arg213_1 = None
        rsqrt_34: "f32[440]" = torch.ops.aten.rsqrt.default(add_98);  add_98 = None
        unsqueeze_334: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_34, -1);  rsqrt_34 = None
        unsqueeze_335: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_334, -1);  unsqueeze_334 = None
        mul_98: "f32[1, 440, 7, 7]" = torch.ops.aten.mul.Tensor(sub_34, unsqueeze_335);  sub_34 = unsqueeze_335 = None
        unsqueeze_336: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg214_1, -1);  arg214_1 = None
        unsqueeze_337: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_336, -1);  unsqueeze_336 = None
        mul_99: "f32[1, 440, 7, 7]" = torch.ops.aten.mul.Tensor(mul_98, unsqueeze_337);  mul_98 = unsqueeze_337 = None
        unsqueeze_338: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg215_1, -1);  arg215_1 = None
        unsqueeze_339: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_338, -1);  unsqueeze_338 = None
        add_99: "f32[1, 440, 7, 7]" = torch.ops.aten.add.Tensor(mul_99, unsqueeze_339);  mul_99 = unsqueeze_339 = None
        convolution_35: "f32[1, 440, 14, 14]" = torch.ops.aten.convolution.default(relu_40, arg216_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_40 = arg216_1 = None
        unsqueeze_340: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg217_1, -1);  arg217_1 = None
        unsqueeze_341: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_340, -1);  unsqueeze_340 = None
        sub_35: "f32[1, 440, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_35, unsqueeze_341);  convolution_35 = unsqueeze_341 = None
        add_100: "f32[440]" = torch.ops.aten.add.Tensor(arg218_1, 1e-05);  arg218_1 = None
        rsqrt_35: "f32[440]" = torch.ops.aten.rsqrt.default(add_100);  add_100 = None
        unsqueeze_342: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_35, -1);  rsqrt_35 = None
        unsqueeze_343: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_342, -1);  unsqueeze_342 = None
        mul_100: "f32[1, 440, 14, 14]" = torch.ops.aten.mul.Tensor(sub_35, unsqueeze_343);  sub_35 = unsqueeze_343 = None
        unsqueeze_344: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg219_1, -1);  arg219_1 = None
        unsqueeze_345: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_344, -1);  unsqueeze_344 = None
        mul_101: "f32[1, 440, 14, 14]" = torch.ops.aten.mul.Tensor(mul_100, unsqueeze_345);  mul_100 = unsqueeze_345 = None
        unsqueeze_346: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg220_1, -1);  arg220_1 = None
        unsqueeze_347: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_346, -1);  unsqueeze_346 = None
        add_101: "f32[1, 440, 14, 14]" = torch.ops.aten.add.Tensor(mul_101, unsqueeze_347);  mul_101 = unsqueeze_347 = None
        relu_41: "f32[1, 440, 14, 14]" = torch.ops.aten.relu.default(add_101);  add_101 = None
        convolution_36: "f32[1, 440, 7, 7]" = torch.ops.aten.convolution.default(relu_41, arg221_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 55);  relu_41 = arg221_1 = None
        unsqueeze_348: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg222_1, -1);  arg222_1 = None
        unsqueeze_349: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_348, -1);  unsqueeze_348 = None
        sub_36: "f32[1, 440, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_36, unsqueeze_349);  convolution_36 = unsqueeze_349 = None
        add_102: "f32[440]" = torch.ops.aten.add.Tensor(arg223_1, 1e-05);  arg223_1 = None
        rsqrt_36: "f32[440]" = torch.ops.aten.rsqrt.default(add_102);  add_102 = None
        unsqueeze_350: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_36, -1);  rsqrt_36 = None
        unsqueeze_351: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_350, -1);  unsqueeze_350 = None
        mul_102: "f32[1, 440, 7, 7]" = torch.ops.aten.mul.Tensor(sub_36, unsqueeze_351);  sub_36 = unsqueeze_351 = None
        unsqueeze_352: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg224_1, -1);  arg224_1 = None
        unsqueeze_353: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_352, -1);  unsqueeze_352 = None
        mul_103: "f32[1, 440, 7, 7]" = torch.ops.aten.mul.Tensor(mul_102, unsqueeze_353);  mul_102 = unsqueeze_353 = None
        unsqueeze_354: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg225_1, -1);  arg225_1 = None
        unsqueeze_355: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_354, -1);  unsqueeze_354 = None
        add_103: "f32[1, 440, 7, 7]" = torch.ops.aten.add.Tensor(mul_103, unsqueeze_355);  mul_103 = unsqueeze_355 = None
        relu_42: "f32[1, 440, 7, 7]" = torch.ops.aten.relu.default(add_103);  add_103 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_10: "f32[1, 440, 1, 1]" = torch.ops.aten.mean.dim(relu_42, [-1, -2], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_40: "f32[1, 440]" = torch.ops.aten.reshape.default(mean_10, [1, 440]);  mean_10 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_356: "f32[1, 1, 440]" = torch.ops.aten.unsqueeze.default(view_40, 1);  view_40 = None
        view_41: "f32[52, 440]" = torch.ops.aten.reshape.default(arg226_1, [52, 440]);  arg226_1 = None
        mul_104: "f32[1, 52, 440]" = torch.ops.aten.mul.Tensor(unsqueeze_356, view_41);  unsqueeze_356 = view_41 = None
        sum_21: "f32[1, 52]" = torch.ops.aten.sum.dim_IntList(mul_104, [-1]);  mul_104 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_104: "f32[1, 52]" = torch.ops.aten.add.Tensor(sum_21, arg227_1);  sum_21 = arg227_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_357: "f32[1, 52, 1]" = torch.ops.aten.unsqueeze.default(add_104, 2);  add_104 = None
        unsqueeze_358: "f32[1, 52, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_357, 3);  unsqueeze_357 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        relu_43: "f32[1, 52, 1, 1]" = torch.ops.aten.relu.default(unsqueeze_358);  unsqueeze_358 = None

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_42: "f32[1, 52]" = torch.ops.aten.reshape.default(relu_43, [1, 52]);  relu_43 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_359: "f32[1, 1, 52]" = torch.ops.aten.unsqueeze.default(view_42, 1);  view_42 = None
        view_43: "f32[440, 52]" = torch.ops.aten.reshape.default(arg228_1, [440, 52]);  arg228_1 = None
        mul_105: "f32[1, 440, 52]" = torch.ops.aten.mul.Tensor(unsqueeze_359, view_43);  unsqueeze_359 = view_43 = None
        sum_22: "f32[1, 440]" = torch.ops.aten.sum.dim_IntList(mul_105, [-1]);  mul_105 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_105: "f32[1, 440]" = torch.ops.aten.add.Tensor(sum_22, arg229_1);  sum_22 = arg229_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_360: "f32[1, 440, 1]" = torch.ops.aten.unsqueeze.default(add_105, 2);  add_105 = None
        unsqueeze_361: "f32[1, 440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_360, 3);  unsqueeze_360 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_10: "f32[1, 440, 1, 1]" = torch.ops.aten.sigmoid.default(unsqueeze_361);  unsqueeze_361 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_106: "f32[1, 440, 7, 7]" = torch.ops.aten.mul.Tensor(sigmoid_10, relu_42);  sigmoid_10 = relu_42 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:145 in forward, code: x = self.proj(x) + self.f(x)
        convolution_37: "f32[1, 440, 7, 7]" = torch.ops.aten.convolution.default(mul_106, arg230_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_106 = arg230_1 = None
        unsqueeze_362: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg231_1, -1);  arg231_1 = None
        unsqueeze_363: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_362, -1);  unsqueeze_362 = None
        sub_37: "f32[1, 440, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_37, unsqueeze_363);  convolution_37 = unsqueeze_363 = None
        add_106: "f32[440]" = torch.ops.aten.add.Tensor(arg232_1, 1e-05);  arg232_1 = None
        rsqrt_37: "f32[440]" = torch.ops.aten.rsqrt.default(add_106);  add_106 = None
        unsqueeze_364: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_37, -1);  rsqrt_37 = None
        unsqueeze_365: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_364, -1);  unsqueeze_364 = None
        mul_107: "f32[1, 440, 7, 7]" = torch.ops.aten.mul.Tensor(sub_37, unsqueeze_365);  sub_37 = unsqueeze_365 = None
        unsqueeze_366: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg233_1, -1);  arg233_1 = None
        unsqueeze_367: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_366, -1);  unsqueeze_366 = None
        mul_108: "f32[1, 440, 7, 7]" = torch.ops.aten.mul.Tensor(mul_107, unsqueeze_367);  mul_107 = unsqueeze_367 = None
        unsqueeze_368: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg234_1, -1);  arg234_1 = None
        unsqueeze_369: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_368, -1);  unsqueeze_368 = None
        add_107: "f32[1, 440, 7, 7]" = torch.ops.aten.add.Tensor(mul_108, unsqueeze_369);  mul_108 = unsqueeze_369 = None
        add_108: "f32[1, 440, 7, 7]" = torch.ops.aten.add.Tensor(add_99, add_107);  add_99 = add_107 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:148 in forward, code: return self.activation(x)
        relu_44: "f32[1, 440, 7, 7]" = torch.ops.aten.relu.default(add_108);  add_108 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:147 in forward, code: x = x + self.f(x)
        convolution_38: "f32[1, 440, 7, 7]" = torch.ops.aten.convolution.default(relu_44, arg235_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg235_1 = None
        unsqueeze_370: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg236_1, -1);  arg236_1 = None
        unsqueeze_371: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_370, -1);  unsqueeze_370 = None
        sub_38: "f32[1, 440, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_38, unsqueeze_371);  convolution_38 = unsqueeze_371 = None
        add_109: "f32[440]" = torch.ops.aten.add.Tensor(arg237_1, 1e-05);  arg237_1 = None
        rsqrt_38: "f32[440]" = torch.ops.aten.rsqrt.default(add_109);  add_109 = None
        unsqueeze_372: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_38, -1);  rsqrt_38 = None
        unsqueeze_373: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_372, -1);  unsqueeze_372 = None
        mul_109: "f32[1, 440, 7, 7]" = torch.ops.aten.mul.Tensor(sub_38, unsqueeze_373);  sub_38 = unsqueeze_373 = None
        unsqueeze_374: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg238_1, -1);  arg238_1 = None
        unsqueeze_375: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_374, -1);  unsqueeze_374 = None
        mul_110: "f32[1, 440, 7, 7]" = torch.ops.aten.mul.Tensor(mul_109, unsqueeze_375);  mul_109 = unsqueeze_375 = None
        unsqueeze_376: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg239_1, -1);  arg239_1 = None
        unsqueeze_377: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_376, -1);  unsqueeze_376 = None
        add_110: "f32[1, 440, 7, 7]" = torch.ops.aten.add.Tensor(mul_110, unsqueeze_377);  mul_110 = unsqueeze_377 = None
        relu_45: "f32[1, 440, 7, 7]" = torch.ops.aten.relu.default(add_110);  add_110 = None
        convolution_39: "f32[1, 440, 7, 7]" = torch.ops.aten.convolution.default(relu_45, arg240_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 55);  relu_45 = arg240_1 = None
        unsqueeze_378: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg241_1, -1);  arg241_1 = None
        unsqueeze_379: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_378, -1);  unsqueeze_378 = None
        sub_39: "f32[1, 440, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_39, unsqueeze_379);  convolution_39 = unsqueeze_379 = None
        add_111: "f32[440]" = torch.ops.aten.add.Tensor(arg242_1, 1e-05);  arg242_1 = None
        rsqrt_39: "f32[440]" = torch.ops.aten.rsqrt.default(add_111);  add_111 = None
        unsqueeze_380: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_39, -1);  rsqrt_39 = None
        unsqueeze_381: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_380, -1);  unsqueeze_380 = None
        mul_111: "f32[1, 440, 7, 7]" = torch.ops.aten.mul.Tensor(sub_39, unsqueeze_381);  sub_39 = unsqueeze_381 = None
        unsqueeze_382: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg243_1, -1);  arg243_1 = None
        unsqueeze_383: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_382, -1);  unsqueeze_382 = None
        mul_112: "f32[1, 440, 7, 7]" = torch.ops.aten.mul.Tensor(mul_111, unsqueeze_383);  mul_111 = unsqueeze_383 = None
        unsqueeze_384: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg244_1, -1);  arg244_1 = None
        unsqueeze_385: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_384, -1);  unsqueeze_384 = None
        add_112: "f32[1, 440, 7, 7]" = torch.ops.aten.add.Tensor(mul_112, unsqueeze_385);  mul_112 = unsqueeze_385 = None
        relu_46: "f32[1, 440, 7, 7]" = torch.ops.aten.relu.default(add_112);  add_112 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_11: "f32[1, 440, 1, 1]" = torch.ops.aten.mean.dim(relu_46, [-1, -2], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_44: "f32[1, 440]" = torch.ops.aten.reshape.default(mean_11, [1, 440]);  mean_11 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_386: "f32[1, 1, 440]" = torch.ops.aten.unsqueeze.default(view_44, 1);  view_44 = None
        view_45: "f32[110, 440]" = torch.ops.aten.reshape.default(arg245_1, [110, 440]);  arg245_1 = None
        mul_113: "f32[1, 110, 440]" = torch.ops.aten.mul.Tensor(unsqueeze_386, view_45);  unsqueeze_386 = view_45 = None
        sum_23: "f32[1, 110]" = torch.ops.aten.sum.dim_IntList(mul_113, [-1]);  mul_113 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_113: "f32[1, 110]" = torch.ops.aten.add.Tensor(sum_23, arg246_1);  sum_23 = arg246_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_387: "f32[1, 110, 1]" = torch.ops.aten.unsqueeze.default(add_113, 2);  add_113 = None
        unsqueeze_388: "f32[1, 110, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_387, 3);  unsqueeze_387 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        relu_47: "f32[1, 110, 1, 1]" = torch.ops.aten.relu.default(unsqueeze_388);  unsqueeze_388 = None

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_46: "f32[1, 110]" = torch.ops.aten.reshape.default(relu_47, [1, 110]);  relu_47 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_389: "f32[1, 1, 110]" = torch.ops.aten.unsqueeze.default(view_46, 1);  view_46 = None
        view_47: "f32[440, 110]" = torch.ops.aten.reshape.default(arg247_1, [440, 110]);  arg247_1 = None
        mul_114: "f32[1, 440, 110]" = torch.ops.aten.mul.Tensor(unsqueeze_389, view_47);  unsqueeze_389 = view_47 = None
        sum_24: "f32[1, 440]" = torch.ops.aten.sum.dim_IntList(mul_114, [-1]);  mul_114 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_114: "f32[1, 440]" = torch.ops.aten.add.Tensor(sum_24, arg248_1);  sum_24 = arg248_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_390: "f32[1, 440, 1]" = torch.ops.aten.unsqueeze.default(add_114, 2);  add_114 = None
        unsqueeze_391: "f32[1, 440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_390, 3);  unsqueeze_390 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_11: "f32[1, 440, 1, 1]" = torch.ops.aten.sigmoid.default(unsqueeze_391);  unsqueeze_391 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_115: "f32[1, 440, 7, 7]" = torch.ops.aten.mul.Tensor(sigmoid_11, relu_46);  sigmoid_11 = relu_46 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:147 in forward, code: x = x + self.f(x)
        convolution_40: "f32[1, 440, 7, 7]" = torch.ops.aten.convolution.default(mul_115, arg249_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_115 = arg249_1 = None
        unsqueeze_392: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg250_1, -1);  arg250_1 = None
        unsqueeze_393: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_392, -1);  unsqueeze_392 = None
        sub_40: "f32[1, 440, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_40, unsqueeze_393);  convolution_40 = unsqueeze_393 = None
        add_115: "f32[440]" = torch.ops.aten.add.Tensor(arg251_1, 1e-05);  arg251_1 = None
        rsqrt_40: "f32[440]" = torch.ops.aten.rsqrt.default(add_115);  add_115 = None
        unsqueeze_394: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_40, -1);  rsqrt_40 = None
        unsqueeze_395: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_394, -1);  unsqueeze_394 = None
        mul_116: "f32[1, 440, 7, 7]" = torch.ops.aten.mul.Tensor(sub_40, unsqueeze_395);  sub_40 = unsqueeze_395 = None
        unsqueeze_396: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg252_1, -1);  arg252_1 = None
        unsqueeze_397: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_396, -1);  unsqueeze_396 = None
        mul_117: "f32[1, 440, 7, 7]" = torch.ops.aten.mul.Tensor(mul_116, unsqueeze_397);  mul_116 = unsqueeze_397 = None
        unsqueeze_398: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg253_1, -1);  arg253_1 = None
        unsqueeze_399: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_398, -1);  unsqueeze_398 = None
        add_116: "f32[1, 440, 7, 7]" = torch.ops.aten.add.Tensor(mul_117, unsqueeze_399);  mul_117 = unsqueeze_399 = None
        add_117: "f32[1, 440, 7, 7]" = torch.ops.aten.add.Tensor(relu_44, add_116);  relu_44 = add_116 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:148 in forward, code: return self.activation(x)
        relu_48: "f32[1, 440, 7, 7]" = torch.ops.aten.relu.default(add_117);  add_117 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:147 in forward, code: x = x + self.f(x)
        convolution_41: "f32[1, 440, 7, 7]" = torch.ops.aten.convolution.default(relu_48, arg254_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg254_1 = None
        unsqueeze_400: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg255_1, -1);  arg255_1 = None
        unsqueeze_401: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_400, -1);  unsqueeze_400 = None
        sub_41: "f32[1, 440, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_41, unsqueeze_401);  convolution_41 = unsqueeze_401 = None
        add_118: "f32[440]" = torch.ops.aten.add.Tensor(arg256_1, 1e-05);  arg256_1 = None
        rsqrt_41: "f32[440]" = torch.ops.aten.rsqrt.default(add_118);  add_118 = None
        unsqueeze_402: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_41, -1);  rsqrt_41 = None
        unsqueeze_403: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_402, -1);  unsqueeze_402 = None
        mul_118: "f32[1, 440, 7, 7]" = torch.ops.aten.mul.Tensor(sub_41, unsqueeze_403);  sub_41 = unsqueeze_403 = None
        unsqueeze_404: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg257_1, -1);  arg257_1 = None
        unsqueeze_405: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_404, -1);  unsqueeze_404 = None
        mul_119: "f32[1, 440, 7, 7]" = torch.ops.aten.mul.Tensor(mul_118, unsqueeze_405);  mul_118 = unsqueeze_405 = None
        unsqueeze_406: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg258_1, -1);  arg258_1 = None
        unsqueeze_407: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_406, -1);  unsqueeze_406 = None
        add_119: "f32[1, 440, 7, 7]" = torch.ops.aten.add.Tensor(mul_119, unsqueeze_407);  mul_119 = unsqueeze_407 = None
        relu_49: "f32[1, 440, 7, 7]" = torch.ops.aten.relu.default(add_119);  add_119 = None
        convolution_42: "f32[1, 440, 7, 7]" = torch.ops.aten.convolution.default(relu_49, arg259_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 55);  relu_49 = arg259_1 = None
        unsqueeze_408: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg260_1, -1);  arg260_1 = None
        unsqueeze_409: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_408, -1);  unsqueeze_408 = None
        sub_42: "f32[1, 440, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_42, unsqueeze_409);  convolution_42 = unsqueeze_409 = None
        add_120: "f32[440]" = torch.ops.aten.add.Tensor(arg261_1, 1e-05);  arg261_1 = None
        rsqrt_42: "f32[440]" = torch.ops.aten.rsqrt.default(add_120);  add_120 = None
        unsqueeze_410: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_42, -1);  rsqrt_42 = None
        unsqueeze_411: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_410, -1);  unsqueeze_410 = None
        mul_120: "f32[1, 440, 7, 7]" = torch.ops.aten.mul.Tensor(sub_42, unsqueeze_411);  sub_42 = unsqueeze_411 = None
        unsqueeze_412: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg262_1, -1);  arg262_1 = None
        unsqueeze_413: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_412, -1);  unsqueeze_412 = None
        mul_121: "f32[1, 440, 7, 7]" = torch.ops.aten.mul.Tensor(mul_120, unsqueeze_413);  mul_120 = unsqueeze_413 = None
        unsqueeze_414: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg263_1, -1);  arg263_1 = None
        unsqueeze_415: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_414, -1);  unsqueeze_414 = None
        add_121: "f32[1, 440, 7, 7]" = torch.ops.aten.add.Tensor(mul_121, unsqueeze_415);  mul_121 = unsqueeze_415 = None
        relu_50: "f32[1, 440, 7, 7]" = torch.ops.aten.relu.default(add_121);  add_121 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_12: "f32[1, 440, 1, 1]" = torch.ops.aten.mean.dim(relu_50, [-1, -2], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_48: "f32[1, 440]" = torch.ops.aten.reshape.default(mean_12, [1, 440]);  mean_12 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_416: "f32[1, 1, 440]" = torch.ops.aten.unsqueeze.default(view_48, 1);  view_48 = None
        view_49: "f32[110, 440]" = torch.ops.aten.reshape.default(arg264_1, [110, 440]);  arg264_1 = None
        mul_122: "f32[1, 110, 440]" = torch.ops.aten.mul.Tensor(unsqueeze_416, view_49);  unsqueeze_416 = view_49 = None
        sum_25: "f32[1, 110]" = torch.ops.aten.sum.dim_IntList(mul_122, [-1]);  mul_122 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_122: "f32[1, 110]" = torch.ops.aten.add.Tensor(sum_25, arg265_1);  sum_25 = arg265_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_417: "f32[1, 110, 1]" = torch.ops.aten.unsqueeze.default(add_122, 2);  add_122 = None
        unsqueeze_418: "f32[1, 110, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_417, 3);  unsqueeze_417 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        relu_51: "f32[1, 110, 1, 1]" = torch.ops.aten.relu.default(unsqueeze_418);  unsqueeze_418 = None

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_50: "f32[1, 110]" = torch.ops.aten.reshape.default(relu_51, [1, 110]);  relu_51 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_419: "f32[1, 1, 110]" = torch.ops.aten.unsqueeze.default(view_50, 1);  view_50 = None
        view_51: "f32[440, 110]" = torch.ops.aten.reshape.default(arg266_1, [440, 110]);  arg266_1 = None
        mul_123: "f32[1, 440, 110]" = torch.ops.aten.mul.Tensor(unsqueeze_419, view_51);  unsqueeze_419 = view_51 = None
        sum_26: "f32[1, 440]" = torch.ops.aten.sum.dim_IntList(mul_123, [-1]);  mul_123 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_123: "f32[1, 440]" = torch.ops.aten.add.Tensor(sum_26, arg267_1);  sum_26 = arg267_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_420: "f32[1, 440, 1]" = torch.ops.aten.unsqueeze.default(add_123, 2);  add_123 = None
        unsqueeze_421: "f32[1, 440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_420, 3);  unsqueeze_420 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_12: "f32[1, 440, 1, 1]" = torch.ops.aten.sigmoid.default(unsqueeze_421);  unsqueeze_421 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_124: "f32[1, 440, 7, 7]" = torch.ops.aten.mul.Tensor(sigmoid_12, relu_50);  sigmoid_12 = relu_50 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:147 in forward, code: x = x + self.f(x)
        convolution_43: "f32[1, 440, 7, 7]" = torch.ops.aten.convolution.default(mul_124, arg268_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_124 = arg268_1 = None
        unsqueeze_422: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg269_1, -1);  arg269_1 = None
        unsqueeze_423: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_422, -1);  unsqueeze_422 = None
        sub_43: "f32[1, 440, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_43, unsqueeze_423);  convolution_43 = unsqueeze_423 = None
        add_124: "f32[440]" = torch.ops.aten.add.Tensor(arg270_1, 1e-05);  arg270_1 = None
        rsqrt_43: "f32[440]" = torch.ops.aten.rsqrt.default(add_124);  add_124 = None
        unsqueeze_424: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_43, -1);  rsqrt_43 = None
        unsqueeze_425: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_424, -1);  unsqueeze_424 = None
        mul_125: "f32[1, 440, 7, 7]" = torch.ops.aten.mul.Tensor(sub_43, unsqueeze_425);  sub_43 = unsqueeze_425 = None
        unsqueeze_426: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg271_1, -1);  arg271_1 = None
        unsqueeze_427: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_426, -1);  unsqueeze_426 = None
        mul_126: "f32[1, 440, 7, 7]" = torch.ops.aten.mul.Tensor(mul_125, unsqueeze_427);  mul_125 = unsqueeze_427 = None
        unsqueeze_428: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg272_1, -1);  arg272_1 = None
        unsqueeze_429: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_428, -1);  unsqueeze_428 = None
        add_125: "f32[1, 440, 7, 7]" = torch.ops.aten.add.Tensor(mul_126, unsqueeze_429);  mul_126 = unsqueeze_429 = None
        add_126: "f32[1, 440, 7, 7]" = torch.ops.aten.add.Tensor(relu_48, add_125);  relu_48 = add_125 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:148 in forward, code: return self.activation(x)
        relu_52: "f32[1, 440, 7, 7]" = torch.ops.aten.relu.default(add_126);  add_126 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:147 in forward, code: x = x + self.f(x)
        convolution_44: "f32[1, 440, 7, 7]" = torch.ops.aten.convolution.default(relu_52, arg273_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg273_1 = None
        unsqueeze_430: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg274_1, -1);  arg274_1 = None
        unsqueeze_431: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_430, -1);  unsqueeze_430 = None
        sub_44: "f32[1, 440, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_44, unsqueeze_431);  convolution_44 = unsqueeze_431 = None
        add_127: "f32[440]" = torch.ops.aten.add.Tensor(arg275_1, 1e-05);  arg275_1 = None
        rsqrt_44: "f32[440]" = torch.ops.aten.rsqrt.default(add_127);  add_127 = None
        unsqueeze_432: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_44, -1);  rsqrt_44 = None
        unsqueeze_433: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_432, -1);  unsqueeze_432 = None
        mul_127: "f32[1, 440, 7, 7]" = torch.ops.aten.mul.Tensor(sub_44, unsqueeze_433);  sub_44 = unsqueeze_433 = None
        unsqueeze_434: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg276_1, -1);  arg276_1 = None
        unsqueeze_435: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_434, -1);  unsqueeze_434 = None
        mul_128: "f32[1, 440, 7, 7]" = torch.ops.aten.mul.Tensor(mul_127, unsqueeze_435);  mul_127 = unsqueeze_435 = None
        unsqueeze_436: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg277_1, -1);  arg277_1 = None
        unsqueeze_437: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_436, -1);  unsqueeze_436 = None
        add_128: "f32[1, 440, 7, 7]" = torch.ops.aten.add.Tensor(mul_128, unsqueeze_437);  mul_128 = unsqueeze_437 = None
        relu_53: "f32[1, 440, 7, 7]" = torch.ops.aten.relu.default(add_128);  add_128 = None
        convolution_45: "f32[1, 440, 7, 7]" = torch.ops.aten.convolution.default(relu_53, arg278_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 55);  relu_53 = arg278_1 = None
        unsqueeze_438: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg279_1, -1);  arg279_1 = None
        unsqueeze_439: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_438, -1);  unsqueeze_438 = None
        sub_45: "f32[1, 440, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_45, unsqueeze_439);  convolution_45 = unsqueeze_439 = None
        add_129: "f32[440]" = torch.ops.aten.add.Tensor(arg280_1, 1e-05);  arg280_1 = None
        rsqrt_45: "f32[440]" = torch.ops.aten.rsqrt.default(add_129);  add_129 = None
        unsqueeze_440: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_45, -1);  rsqrt_45 = None
        unsqueeze_441: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_440, -1);  unsqueeze_440 = None
        mul_129: "f32[1, 440, 7, 7]" = torch.ops.aten.mul.Tensor(sub_45, unsqueeze_441);  sub_45 = unsqueeze_441 = None
        unsqueeze_442: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg281_1, -1);  arg281_1 = None
        unsqueeze_443: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_442, -1);  unsqueeze_442 = None
        mul_130: "f32[1, 440, 7, 7]" = torch.ops.aten.mul.Tensor(mul_129, unsqueeze_443);  mul_129 = unsqueeze_443 = None
        unsqueeze_444: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg282_1, -1);  arg282_1 = None
        unsqueeze_445: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_444, -1);  unsqueeze_444 = None
        add_130: "f32[1, 440, 7, 7]" = torch.ops.aten.add.Tensor(mul_130, unsqueeze_445);  mul_130 = unsqueeze_445 = None
        relu_54: "f32[1, 440, 7, 7]" = torch.ops.aten.relu.default(add_130);  add_130 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_13: "f32[1, 440, 1, 1]" = torch.ops.aten.mean.dim(relu_54, [-1, -2], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_52: "f32[1, 440]" = torch.ops.aten.reshape.default(mean_13, [1, 440]);  mean_13 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_446: "f32[1, 1, 440]" = torch.ops.aten.unsqueeze.default(view_52, 1);  view_52 = None
        view_53: "f32[110, 440]" = torch.ops.aten.reshape.default(arg283_1, [110, 440]);  arg283_1 = None
        mul_131: "f32[1, 110, 440]" = torch.ops.aten.mul.Tensor(unsqueeze_446, view_53);  unsqueeze_446 = view_53 = None
        sum_27: "f32[1, 110]" = torch.ops.aten.sum.dim_IntList(mul_131, [-1]);  mul_131 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_131: "f32[1, 110]" = torch.ops.aten.add.Tensor(sum_27, arg284_1);  sum_27 = arg284_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_447: "f32[1, 110, 1]" = torch.ops.aten.unsqueeze.default(add_131, 2);  add_131 = None
        unsqueeze_448: "f32[1, 110, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_447, 3);  unsqueeze_447 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        relu_55: "f32[1, 110, 1, 1]" = torch.ops.aten.relu.default(unsqueeze_448);  unsqueeze_448 = None

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_54: "f32[1, 110]" = torch.ops.aten.reshape.default(relu_55, [1, 110]);  relu_55 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_449: "f32[1, 1, 110]" = torch.ops.aten.unsqueeze.default(view_54, 1);  view_54 = None
        view_55: "f32[440, 110]" = torch.ops.aten.reshape.default(arg285_1, [440, 110]);  arg285_1 = None
        mul_132: "f32[1, 440, 110]" = torch.ops.aten.mul.Tensor(unsqueeze_449, view_55);  unsqueeze_449 = view_55 = None
        sum_28: "f32[1, 440]" = torch.ops.aten.sum.dim_IntList(mul_132, [-1]);  mul_132 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_132: "f32[1, 440]" = torch.ops.aten.add.Tensor(sum_28, arg286_1);  sum_28 = arg286_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_450: "f32[1, 440, 1]" = torch.ops.aten.unsqueeze.default(add_132, 2);  add_132 = None
        unsqueeze_451: "f32[1, 440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_450, 3);  unsqueeze_450 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_13: "f32[1, 440, 1, 1]" = torch.ops.aten.sigmoid.default(unsqueeze_451);  unsqueeze_451 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_133: "f32[1, 440, 7, 7]" = torch.ops.aten.mul.Tensor(sigmoid_13, relu_54);  sigmoid_13 = relu_54 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:147 in forward, code: x = x + self.f(x)
        convolution_46: "f32[1, 440, 7, 7]" = torch.ops.aten.convolution.default(mul_133, arg287_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_133 = arg287_1 = None
        unsqueeze_452: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg288_1, -1);  arg288_1 = None
        unsqueeze_453: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_452, -1);  unsqueeze_452 = None
        sub_46: "f32[1, 440, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_46, unsqueeze_453);  convolution_46 = unsqueeze_453 = None
        add_133: "f32[440]" = torch.ops.aten.add.Tensor(arg289_1, 1e-05);  arg289_1 = None
        rsqrt_46: "f32[440]" = torch.ops.aten.rsqrt.default(add_133);  add_133 = None
        unsqueeze_454: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_46, -1);  rsqrt_46 = None
        unsqueeze_455: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_454, -1);  unsqueeze_454 = None
        mul_134: "f32[1, 440, 7, 7]" = torch.ops.aten.mul.Tensor(sub_46, unsqueeze_455);  sub_46 = unsqueeze_455 = None
        unsqueeze_456: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg290_1, -1);  arg290_1 = None
        unsqueeze_457: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_456, -1);  unsqueeze_456 = None
        mul_135: "f32[1, 440, 7, 7]" = torch.ops.aten.mul.Tensor(mul_134, unsqueeze_457);  mul_134 = unsqueeze_457 = None
        unsqueeze_458: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg291_1, -1);  arg291_1 = None
        unsqueeze_459: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_458, -1);  unsqueeze_458 = None
        add_134: "f32[1, 440, 7, 7]" = torch.ops.aten.add.Tensor(mul_135, unsqueeze_459);  mul_135 = unsqueeze_459 = None
        add_135: "f32[1, 440, 7, 7]" = torch.ops.aten.add.Tensor(relu_52, add_134);  relu_52 = add_134 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:148 in forward, code: return self.activation(x)
        relu_56: "f32[1, 440, 7, 7]" = torch.ops.aten.relu.default(add_135);  add_135 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:147 in forward, code: x = x + self.f(x)
        convolution_47: "f32[1, 440, 7, 7]" = torch.ops.aten.convolution.default(relu_56, arg292_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg292_1 = None
        unsqueeze_460: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg293_1, -1);  arg293_1 = None
        unsqueeze_461: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_460, -1);  unsqueeze_460 = None
        sub_47: "f32[1, 440, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_47, unsqueeze_461);  convolution_47 = unsqueeze_461 = None
        add_136: "f32[440]" = torch.ops.aten.add.Tensor(arg294_1, 1e-05);  arg294_1 = None
        rsqrt_47: "f32[440]" = torch.ops.aten.rsqrt.default(add_136);  add_136 = None
        unsqueeze_462: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_47, -1);  rsqrt_47 = None
        unsqueeze_463: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_462, -1);  unsqueeze_462 = None
        mul_136: "f32[1, 440, 7, 7]" = torch.ops.aten.mul.Tensor(sub_47, unsqueeze_463);  sub_47 = unsqueeze_463 = None
        unsqueeze_464: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg295_1, -1);  arg295_1 = None
        unsqueeze_465: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_464, -1);  unsqueeze_464 = None
        mul_137: "f32[1, 440, 7, 7]" = torch.ops.aten.mul.Tensor(mul_136, unsqueeze_465);  mul_136 = unsqueeze_465 = None
        unsqueeze_466: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg296_1, -1);  arg296_1 = None
        unsqueeze_467: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_466, -1);  unsqueeze_466 = None
        add_137: "f32[1, 440, 7, 7]" = torch.ops.aten.add.Tensor(mul_137, unsqueeze_467);  mul_137 = unsqueeze_467 = None
        relu_57: "f32[1, 440, 7, 7]" = torch.ops.aten.relu.default(add_137);  add_137 = None
        convolution_48: "f32[1, 440, 7, 7]" = torch.ops.aten.convolution.default(relu_57, arg297_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 55);  relu_57 = arg297_1 = None
        unsqueeze_468: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg298_1, -1);  arg298_1 = None
        unsqueeze_469: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_468, -1);  unsqueeze_468 = None
        sub_48: "f32[1, 440, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_48, unsqueeze_469);  convolution_48 = unsqueeze_469 = None
        add_138: "f32[440]" = torch.ops.aten.add.Tensor(arg299_1, 1e-05);  arg299_1 = None
        rsqrt_48: "f32[440]" = torch.ops.aten.rsqrt.default(add_138);  add_138 = None
        unsqueeze_470: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_48, -1);  rsqrt_48 = None
        unsqueeze_471: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_470, -1);  unsqueeze_470 = None
        mul_138: "f32[1, 440, 7, 7]" = torch.ops.aten.mul.Tensor(sub_48, unsqueeze_471);  sub_48 = unsqueeze_471 = None
        unsqueeze_472: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg300_1, -1);  arg300_1 = None
        unsqueeze_473: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_472, -1);  unsqueeze_472 = None
        mul_139: "f32[1, 440, 7, 7]" = torch.ops.aten.mul.Tensor(mul_138, unsqueeze_473);  mul_138 = unsqueeze_473 = None
        unsqueeze_474: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg301_1, -1);  arg301_1 = None
        unsqueeze_475: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_474, -1);  unsqueeze_474 = None
        add_139: "f32[1, 440, 7, 7]" = torch.ops.aten.add.Tensor(mul_139, unsqueeze_475);  mul_139 = unsqueeze_475 = None
        relu_58: "f32[1, 440, 7, 7]" = torch.ops.aten.relu.default(add_139);  add_139 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_14: "f32[1, 440, 1, 1]" = torch.ops.aten.mean.dim(relu_58, [-1, -2], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_56: "f32[1, 440]" = torch.ops.aten.reshape.default(mean_14, [1, 440]);  mean_14 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_476: "f32[1, 1, 440]" = torch.ops.aten.unsqueeze.default(view_56, 1);  view_56 = None
        view_57: "f32[110, 440]" = torch.ops.aten.reshape.default(arg302_1, [110, 440]);  arg302_1 = None
        mul_140: "f32[1, 110, 440]" = torch.ops.aten.mul.Tensor(unsqueeze_476, view_57);  unsqueeze_476 = view_57 = None
        sum_29: "f32[1, 110]" = torch.ops.aten.sum.dim_IntList(mul_140, [-1]);  mul_140 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_140: "f32[1, 110]" = torch.ops.aten.add.Tensor(sum_29, arg303_1);  sum_29 = arg303_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_477: "f32[1, 110, 1]" = torch.ops.aten.unsqueeze.default(add_140, 2);  add_140 = None
        unsqueeze_478: "f32[1, 110, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_477, 3);  unsqueeze_477 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        relu_59: "f32[1, 110, 1, 1]" = torch.ops.aten.relu.default(unsqueeze_478);  unsqueeze_478 = None

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_58: "f32[1, 110]" = torch.ops.aten.reshape.default(relu_59, [1, 110]);  relu_59 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_479: "f32[1, 1, 110]" = torch.ops.aten.unsqueeze.default(view_58, 1);  view_58 = None
        view_59: "f32[440, 110]" = torch.ops.aten.reshape.default(arg304_1, [440, 110]);  arg304_1 = None
        mul_141: "f32[1, 440, 110]" = torch.ops.aten.mul.Tensor(unsqueeze_479, view_59);  unsqueeze_479 = view_59 = None
        sum_30: "f32[1, 440]" = torch.ops.aten.sum.dim_IntList(mul_141, [-1]);  mul_141 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_141: "f32[1, 440]" = torch.ops.aten.add.Tensor(sum_30, arg305_1);  sum_30 = arg305_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_480: "f32[1, 440, 1]" = torch.ops.aten.unsqueeze.default(add_141, 2);  add_141 = None
        unsqueeze_481: "f32[1, 440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_480, 3);  unsqueeze_480 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_14: "f32[1, 440, 1, 1]" = torch.ops.aten.sigmoid.default(unsqueeze_481);  unsqueeze_481 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_142: "f32[1, 440, 7, 7]" = torch.ops.aten.mul.Tensor(sigmoid_14, relu_58);  sigmoid_14 = relu_58 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:147 in forward, code: x = x + self.f(x)
        convolution_49: "f32[1, 440, 7, 7]" = torch.ops.aten.convolution.default(mul_142, arg306_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_142 = arg306_1 = None
        unsqueeze_482: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg307_1, -1);  arg307_1 = None
        unsqueeze_483: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_482, -1);  unsqueeze_482 = None
        sub_49: "f32[1, 440, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_49, unsqueeze_483);  convolution_49 = unsqueeze_483 = None
        add_142: "f32[440]" = torch.ops.aten.add.Tensor(arg308_1, 1e-05);  arg308_1 = None
        rsqrt_49: "f32[440]" = torch.ops.aten.rsqrt.default(add_142);  add_142 = None
        unsqueeze_484: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_49, -1);  rsqrt_49 = None
        unsqueeze_485: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_484, -1);  unsqueeze_484 = None
        mul_143: "f32[1, 440, 7, 7]" = torch.ops.aten.mul.Tensor(sub_49, unsqueeze_485);  sub_49 = unsqueeze_485 = None
        unsqueeze_486: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg309_1, -1);  arg309_1 = None
        unsqueeze_487: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_486, -1);  unsqueeze_486 = None
        mul_144: "f32[1, 440, 7, 7]" = torch.ops.aten.mul.Tensor(mul_143, unsqueeze_487);  mul_143 = unsqueeze_487 = None
        unsqueeze_488: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg310_1, -1);  arg310_1 = None
        unsqueeze_489: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_488, -1);  unsqueeze_488 = None
        add_143: "f32[1, 440, 7, 7]" = torch.ops.aten.add.Tensor(mul_144, unsqueeze_489);  mul_144 = unsqueeze_489 = None
        add_144: "f32[1, 440, 7, 7]" = torch.ops.aten.add.Tensor(relu_56, add_143);  relu_56 = add_143 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:148 in forward, code: return self.activation(x)
        relu_60: "f32[1, 440, 7, 7]" = torch.ops.aten.relu.default(add_144);  add_144 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:147 in forward, code: x = x + self.f(x)
        convolution_50: "f32[1, 440, 7, 7]" = torch.ops.aten.convolution.default(relu_60, arg311_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg311_1 = None
        unsqueeze_490: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg312_1, -1);  arg312_1 = None
        unsqueeze_491: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_490, -1);  unsqueeze_490 = None
        sub_50: "f32[1, 440, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_50, unsqueeze_491);  convolution_50 = unsqueeze_491 = None
        add_145: "f32[440]" = torch.ops.aten.add.Tensor(arg313_1, 1e-05);  arg313_1 = None
        rsqrt_50: "f32[440]" = torch.ops.aten.rsqrt.default(add_145);  add_145 = None
        unsqueeze_492: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_50, -1);  rsqrt_50 = None
        unsqueeze_493: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_492, -1);  unsqueeze_492 = None
        mul_145: "f32[1, 440, 7, 7]" = torch.ops.aten.mul.Tensor(sub_50, unsqueeze_493);  sub_50 = unsqueeze_493 = None
        unsqueeze_494: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg314_1, -1);  arg314_1 = None
        unsqueeze_495: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_494, -1);  unsqueeze_494 = None
        mul_146: "f32[1, 440, 7, 7]" = torch.ops.aten.mul.Tensor(mul_145, unsqueeze_495);  mul_145 = unsqueeze_495 = None
        unsqueeze_496: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg315_1, -1);  arg315_1 = None
        unsqueeze_497: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_496, -1);  unsqueeze_496 = None
        add_146: "f32[1, 440, 7, 7]" = torch.ops.aten.add.Tensor(mul_146, unsqueeze_497);  mul_146 = unsqueeze_497 = None
        relu_61: "f32[1, 440, 7, 7]" = torch.ops.aten.relu.default(add_146);  add_146 = None
        convolution_51: "f32[1, 440, 7, 7]" = torch.ops.aten.convolution.default(relu_61, arg316_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 55);  relu_61 = arg316_1 = None
        unsqueeze_498: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg317_1, -1);  arg317_1 = None
        unsqueeze_499: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_498, -1);  unsqueeze_498 = None
        sub_51: "f32[1, 440, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_51, unsqueeze_499);  convolution_51 = unsqueeze_499 = None
        add_147: "f32[440]" = torch.ops.aten.add.Tensor(arg318_1, 1e-05);  arg318_1 = None
        rsqrt_51: "f32[440]" = torch.ops.aten.rsqrt.default(add_147);  add_147 = None
        unsqueeze_500: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_51, -1);  rsqrt_51 = None
        unsqueeze_501: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_500, -1);  unsqueeze_500 = None
        mul_147: "f32[1, 440, 7, 7]" = torch.ops.aten.mul.Tensor(sub_51, unsqueeze_501);  sub_51 = unsqueeze_501 = None
        unsqueeze_502: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg319_1, -1);  arg319_1 = None
        unsqueeze_503: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_502, -1);  unsqueeze_502 = None
        mul_148: "f32[1, 440, 7, 7]" = torch.ops.aten.mul.Tensor(mul_147, unsqueeze_503);  mul_147 = unsqueeze_503 = None
        unsqueeze_504: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg320_1, -1);  arg320_1 = None
        unsqueeze_505: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_504, -1);  unsqueeze_504 = None
        add_148: "f32[1, 440, 7, 7]" = torch.ops.aten.add.Tensor(mul_148, unsqueeze_505);  mul_148 = unsqueeze_505 = None
        relu_62: "f32[1, 440, 7, 7]" = torch.ops.aten.relu.default(add_148);  add_148 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_15: "f32[1, 440, 1, 1]" = torch.ops.aten.mean.dim(relu_62, [-1, -2], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_60: "f32[1, 440]" = torch.ops.aten.reshape.default(mean_15, [1, 440]);  mean_15 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_506: "f32[1, 1, 440]" = torch.ops.aten.unsqueeze.default(view_60, 1);  view_60 = None
        view_61: "f32[110, 440]" = torch.ops.aten.reshape.default(arg321_1, [110, 440]);  arg321_1 = None
        mul_149: "f32[1, 110, 440]" = torch.ops.aten.mul.Tensor(unsqueeze_506, view_61);  unsqueeze_506 = view_61 = None
        sum_31: "f32[1, 110]" = torch.ops.aten.sum.dim_IntList(mul_149, [-1]);  mul_149 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_149: "f32[1, 110]" = torch.ops.aten.add.Tensor(sum_31, arg322_1);  sum_31 = arg322_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_507: "f32[1, 110, 1]" = torch.ops.aten.unsqueeze.default(add_149, 2);  add_149 = None
        unsqueeze_508: "f32[1, 110, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_507, 3);  unsqueeze_507 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        relu_63: "f32[1, 110, 1, 1]" = torch.ops.aten.relu.default(unsqueeze_508);  unsqueeze_508 = None

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_62: "f32[1, 110]" = torch.ops.aten.reshape.default(relu_63, [1, 110]);  relu_63 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_509: "f32[1, 1, 110]" = torch.ops.aten.unsqueeze.default(view_62, 1);  view_62 = None
        view_63: "f32[440, 110]" = torch.ops.aten.reshape.default(arg323_1, [440, 110]);  arg323_1 = None
        mul_150: "f32[1, 440, 110]" = torch.ops.aten.mul.Tensor(unsqueeze_509, view_63);  unsqueeze_509 = view_63 = None
        sum_32: "f32[1, 440]" = torch.ops.aten.sum.dim_IntList(mul_150, [-1]);  mul_150 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_150: "f32[1, 440]" = torch.ops.aten.add.Tensor(sum_32, arg324_1);  sum_32 = arg324_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_510: "f32[1, 440, 1]" = torch.ops.aten.unsqueeze.default(add_150, 2);  add_150 = None
        unsqueeze_511: "f32[1, 440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_510, 3);  unsqueeze_510 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_15: "f32[1, 440, 1, 1]" = torch.ops.aten.sigmoid.default(unsqueeze_511);  unsqueeze_511 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_151: "f32[1, 440, 7, 7]" = torch.ops.aten.mul.Tensor(sigmoid_15, relu_62);  sigmoid_15 = relu_62 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:147 in forward, code: x = x + self.f(x)
        convolution_52: "f32[1, 440, 7, 7]" = torch.ops.aten.convolution.default(mul_151, arg325_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_151 = arg325_1 = None
        unsqueeze_512: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg326_1, -1);  arg326_1 = None
        unsqueeze_513: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_512, -1);  unsqueeze_512 = None
        sub_52: "f32[1, 440, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_52, unsqueeze_513);  convolution_52 = unsqueeze_513 = None
        add_151: "f32[440]" = torch.ops.aten.add.Tensor(arg327_1, 1e-05);  arg327_1 = None
        rsqrt_52: "f32[440]" = torch.ops.aten.rsqrt.default(add_151);  add_151 = None
        unsqueeze_514: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_52, -1);  rsqrt_52 = None
        unsqueeze_515: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_514, -1);  unsqueeze_514 = None
        mul_152: "f32[1, 440, 7, 7]" = torch.ops.aten.mul.Tensor(sub_52, unsqueeze_515);  sub_52 = unsqueeze_515 = None
        unsqueeze_516: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg328_1, -1);  arg328_1 = None
        unsqueeze_517: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_516, -1);  unsqueeze_516 = None
        mul_153: "f32[1, 440, 7, 7]" = torch.ops.aten.mul.Tensor(mul_152, unsqueeze_517);  mul_152 = unsqueeze_517 = None
        unsqueeze_518: "f32[440, 1]" = torch.ops.aten.unsqueeze.default(arg329_1, -1);  arg329_1 = None
        unsqueeze_519: "f32[440, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_518, -1);  unsqueeze_518 = None
        add_152: "f32[1, 440, 7, 7]" = torch.ops.aten.add.Tensor(mul_153, unsqueeze_519);  mul_153 = unsqueeze_519 = None
        add_153: "f32[1, 440, 7, 7]" = torch.ops.aten.add.Tensor(relu_60, add_152);  relu_60 = add_152 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:148 in forward, code: return self.activation(x)
        relu_64: "f32[1, 440, 7, 7]" = torch.ops.aten.relu.default(add_153);  add_153 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:380 in forward, code: x = self.avgpool(x)
        mean_16: "f32[1, 440, 1, 1]" = torch.ops.aten.mean.dim(relu_64, [-1, -2], True);  relu_64 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:381 in forward, code: x = x.flatten(start_dim=1)
        view_64: "f32[1, 440]" = torch.ops.aten.reshape.default(mean_16, [1, 440]);  mean_16 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/regnet.py:382 in forward, code: x = self.fc(x)
        permute: "f32[440, 1000]" = torch.ops.aten.permute.default(arg330_1, [1, 0]);  arg330_1 = None
        addmm: "f32[1, 1000]" = torch.ops.aten.addmm.default(arg331_1, view_64, permute);  arg331_1 = view_64 = permute = None
        return (addmm,)

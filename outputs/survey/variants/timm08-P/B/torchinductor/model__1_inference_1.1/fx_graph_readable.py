class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[16, 3, 3, 3]", arg1_1: "f32[1, 3, 224, 224]", arg2_1: "f32[16]", arg3_1: "f32[16]", arg4_1: "f32[16]", arg5_1: "f32[16]", arg6_1: "f32[8, 16, 1, 1]", arg7_1: "f32[8]", arg8_1: "f32[8]", arg9_1: "f32[8]", arg10_1: "f32[8]", arg11_1: "f32[8, 1, 3, 3]", arg12_1: "f32[8]", arg13_1: "f32[8]", arg14_1: "f32[8]", arg15_1: "f32[8]", arg16_1: "f32[8, 16, 1, 1]", arg17_1: "f32[8]", arg18_1: "f32[8]", arg19_1: "f32[8]", arg20_1: "f32[8]", arg21_1: "f32[8, 1, 3, 3]", arg22_1: "f32[8]", arg23_1: "f32[8]", arg24_1: "f32[8]", arg25_1: "f32[8]", arg26_1: "f32[24, 16, 1, 1]", arg27_1: "f32[24]", arg28_1: "f32[24]", arg29_1: "f32[24]", arg30_1: "f32[24]", arg31_1: "f32[24, 1, 3, 3]", arg32_1: "f32[24]", arg33_1: "f32[24]", arg34_1: "f32[24]", arg35_1: "f32[24]", arg36_1: "f32[48, 1, 3, 3]", arg37_1: "f32[48]", arg38_1: "f32[48]", arg39_1: "f32[48]", arg40_1: "f32[48]", arg41_1: "f32[12, 48, 1, 1]", arg42_1: "f32[12]", arg43_1: "f32[12]", arg44_1: "f32[12]", arg45_1: "f32[12]", arg46_1: "f32[12, 1, 3, 3]", arg47_1: "f32[12]", arg48_1: "f32[12]", arg49_1: "f32[12]", arg50_1: "f32[12]", arg51_1: "f32[16, 1, 3, 3]", arg52_1: "f32[16]", arg53_1: "f32[16]", arg54_1: "f32[16]", arg55_1: "f32[16]", arg56_1: "f32[24, 16, 1, 1]", arg57_1: "f32[24]", arg58_1: "f32[24]", arg59_1: "f32[24]", arg60_1: "f32[24]", arg61_1: "f32[36, 24, 1, 1]", arg62_1: "f32[36]", arg63_1: "f32[36]", arg64_1: "f32[36]", arg65_1: "f32[36]", arg66_1: "f32[36, 1, 3, 3]", arg67_1: "f32[36]", arg68_1: "f32[36]", arg69_1: "f32[36]", arg70_1: "f32[36]", arg71_1: "f32[12, 72, 1, 1]", arg72_1: "f32[12]", arg73_1: "f32[12]", arg74_1: "f32[12]", arg75_1: "f32[12]", arg76_1: "f32[12, 1, 3, 3]", arg77_1: "f32[12]", arg78_1: "f32[12]", arg79_1: "f32[12]", arg80_1: "f32[12]", arg81_1: "f32[36, 24, 1, 1]", arg82_1: "f32[36]", arg83_1: "f32[36]", arg84_1: "f32[36]", arg85_1: "f32[36]", arg86_1: "f32[36, 1, 3, 3]", arg87_1: "f32[36]", arg88_1: "f32[36]", arg89_1: "f32[36]", arg90_1: "f32[36]", arg91_1: "f32[72, 1, 5, 5]", arg92_1: "f32[72]", arg93_1: "f32[72]", arg94_1: "f32[72]", arg95_1: "f32[72]", arg96_1: "f32[20, 72, 1, 1]", arg97_1: "f32[20]", arg98_1: "f32[72, 20, 1, 1]", arg99_1: "f32[72]", arg100_1: "f32[20, 72, 1, 1]", arg101_1: "f32[20]", arg102_1: "f32[20]", arg103_1: "f32[20]", arg104_1: "f32[20]", arg105_1: "f32[20, 1, 3, 3]", arg106_1: "f32[20]", arg107_1: "f32[20]", arg108_1: "f32[20]", arg109_1: "f32[20]", arg110_1: "f32[24, 1, 5, 5]", arg111_1: "f32[24]", arg112_1: "f32[24]", arg113_1: "f32[24]", arg114_1: "f32[24]", arg115_1: "f32[40, 24, 1, 1]", arg116_1: "f32[40]", arg117_1: "f32[40]", arg118_1: "f32[40]", arg119_1: "f32[40]", arg120_1: "f32[60, 40, 1, 1]", arg121_1: "f32[60]", arg122_1: "f32[60]", arg123_1: "f32[60]", arg124_1: "f32[60]", arg125_1: "f32[60, 1, 3, 3]", arg126_1: "f32[60]", arg127_1: "f32[60]", arg128_1: "f32[60]", arg129_1: "f32[60]", arg130_1: "f32[32, 120, 1, 1]", arg131_1: "f32[32]", arg132_1: "f32[120, 32, 1, 1]", arg133_1: "f32[120]", arg134_1: "f32[20, 120, 1, 1]", arg135_1: "f32[20]", arg136_1: "f32[20]", arg137_1: "f32[20]", arg138_1: "f32[20]", arg139_1: "f32[20, 1, 3, 3]", arg140_1: "f32[20]", arg141_1: "f32[20]", arg142_1: "f32[20]", arg143_1: "f32[20]", arg144_1: "f32[120, 40, 1, 1]", arg145_1: "f32[120]", arg146_1: "f32[120]", arg147_1: "f32[120]", arg148_1: "f32[120]", arg149_1: "f32[120, 1, 3, 3]", arg150_1: "f32[120]", arg151_1: "f32[120]", arg152_1: "f32[120]", arg153_1: "f32[120]", arg154_1: "f32[240, 1, 3, 3]", arg155_1: "f32[240]", arg156_1: "f32[240]", arg157_1: "f32[240]", arg158_1: "f32[240]", arg159_1: "f32[40, 240, 1, 1]", arg160_1: "f32[40]", arg161_1: "f32[40]", arg162_1: "f32[40]", arg163_1: "f32[40]", arg164_1: "f32[40, 1, 3, 3]", arg165_1: "f32[40]", arg166_1: "f32[40]", arg167_1: "f32[40]", arg168_1: "f32[40]", arg169_1: "f32[40, 1, 3, 3]", arg170_1: "f32[40]", arg171_1: "f32[40]", arg172_1: "f32[40]", arg173_1: "f32[40]", arg174_1: "f32[80, 40, 1, 1]", arg175_1: "f32[80]", arg176_1: "f32[80]", arg177_1: "f32[80]", arg178_1: "f32[80]", arg179_1: "f32[100, 80, 1, 1]", arg180_1: "f32[100]", arg181_1: "f32[100]", arg182_1: "f32[100]", arg183_1: "f32[100]", arg184_1: "f32[100, 1, 3, 3]", arg185_1: "f32[100]", arg186_1: "f32[100]", arg187_1: "f32[100]", arg188_1: "f32[100]", arg189_1: "f32[40, 200, 1, 1]", arg190_1: "f32[40]", arg191_1: "f32[40]", arg192_1: "f32[40]", arg193_1: "f32[40]", arg194_1: "f32[40, 1, 3, 3]", arg195_1: "f32[40]", arg196_1: "f32[40]", arg197_1: "f32[40]", arg198_1: "f32[40]", arg199_1: "f32[92, 80, 1, 1]", arg200_1: "f32[92]", arg201_1: "f32[92]", arg202_1: "f32[92]", arg203_1: "f32[92]", arg204_1: "f32[92, 1, 3, 3]", arg205_1: "f32[92]", arg206_1: "f32[92]", arg207_1: "f32[92]", arg208_1: "f32[92]", arg209_1: "f32[40, 184, 1, 1]", arg210_1: "f32[40]", arg211_1: "f32[40]", arg212_1: "f32[40]", arg213_1: "f32[40]", arg214_1: "f32[40, 1, 3, 3]", arg215_1: "f32[40]", arg216_1: "f32[40]", arg217_1: "f32[40]", arg218_1: "f32[40]", arg219_1: "f32[92, 80, 1, 1]", arg220_1: "f32[92]", arg221_1: "f32[92]", arg222_1: "f32[92]", arg223_1: "f32[92]", arg224_1: "f32[92, 1, 3, 3]", arg225_1: "f32[92]", arg226_1: "f32[92]", arg227_1: "f32[92]", arg228_1: "f32[92]", arg229_1: "f32[40, 184, 1, 1]", arg230_1: "f32[40]", arg231_1: "f32[40]", arg232_1: "f32[40]", arg233_1: "f32[40]", arg234_1: "f32[40, 1, 3, 3]", arg235_1: "f32[40]", arg236_1: "f32[40]", arg237_1: "f32[40]", arg238_1: "f32[40]", arg239_1: "f32[240, 80, 1, 1]", arg240_1: "f32[240]", arg241_1: "f32[240]", arg242_1: "f32[240]", arg243_1: "f32[240]", arg244_1: "f32[240, 1, 3, 3]", arg245_1: "f32[240]", arg246_1: "f32[240]", arg247_1: "f32[240]", arg248_1: "f32[240]", arg249_1: "f32[120, 480, 1, 1]", arg250_1: "f32[120]", arg251_1: "f32[480, 120, 1, 1]", arg252_1: "f32[480]", arg253_1: "f32[56, 480, 1, 1]", arg254_1: "f32[56]", arg255_1: "f32[56]", arg256_1: "f32[56]", arg257_1: "f32[56]", arg258_1: "f32[56, 1, 3, 3]", arg259_1: "f32[56]", arg260_1: "f32[56]", arg261_1: "f32[56]", arg262_1: "f32[56]", arg263_1: "f32[80, 1, 3, 3]", arg264_1: "f32[80]", arg265_1: "f32[80]", arg266_1: "f32[80]", arg267_1: "f32[80]", arg268_1: "f32[112, 80, 1, 1]", arg269_1: "f32[112]", arg270_1: "f32[112]", arg271_1: "f32[112]", arg272_1: "f32[112]", arg273_1: "f32[336, 112, 1, 1]", arg274_1: "f32[336]", arg275_1: "f32[336]", arg276_1: "f32[336]", arg277_1: "f32[336]", arg278_1: "f32[336, 1, 3, 3]", arg279_1: "f32[336]", arg280_1: "f32[336]", arg281_1: "f32[336]", arg282_1: "f32[336]", arg283_1: "f32[168, 672, 1, 1]", arg284_1: "f32[168]", arg285_1: "f32[672, 168, 1, 1]", arg286_1: "f32[672]", arg287_1: "f32[56, 672, 1, 1]", arg288_1: "f32[56]", arg289_1: "f32[56]", arg290_1: "f32[56]", arg291_1: "f32[56]", arg292_1: "f32[56, 1, 3, 3]", arg293_1: "f32[56]", arg294_1: "f32[56]", arg295_1: "f32[56]", arg296_1: "f32[56]", arg297_1: "f32[336, 112, 1, 1]", arg298_1: "f32[336]", arg299_1: "f32[336]", arg300_1: "f32[336]", arg301_1: "f32[336]", arg302_1: "f32[336, 1, 3, 3]", arg303_1: "f32[336]", arg304_1: "f32[336]", arg305_1: "f32[336]", arg306_1: "f32[336]", arg307_1: "f32[672, 1, 5, 5]", arg308_1: "f32[672]", arg309_1: "f32[672]", arg310_1: "f32[672]", arg311_1: "f32[672]", arg312_1: "f32[168, 672, 1, 1]", arg313_1: "f32[168]", arg314_1: "f32[672, 168, 1, 1]", arg315_1: "f32[672]", arg316_1: "f32[80, 672, 1, 1]", arg317_1: "f32[80]", arg318_1: "f32[80]", arg319_1: "f32[80]", arg320_1: "f32[80]", arg321_1: "f32[80, 1, 3, 3]", arg322_1: "f32[80]", arg323_1: "f32[80]", arg324_1: "f32[80]", arg325_1: "f32[80]", arg326_1: "f32[112, 1, 5, 5]", arg327_1: "f32[112]", arg328_1: "f32[112]", arg329_1: "f32[112]", arg330_1: "f32[112]", arg331_1: "f32[160, 112, 1, 1]", arg332_1: "f32[160]", arg333_1: "f32[160]", arg334_1: "f32[160]", arg335_1: "f32[160]", arg336_1: "f32[480, 160, 1, 1]", arg337_1: "f32[480]", arg338_1: "f32[480]", arg339_1: "f32[480]", arg340_1: "f32[480]", arg341_1: "f32[480, 1, 3, 3]", arg342_1: "f32[480]", arg343_1: "f32[480]", arg344_1: "f32[480]", arg345_1: "f32[480]", arg346_1: "f32[80, 960, 1, 1]", arg347_1: "f32[80]", arg348_1: "f32[80]", arg349_1: "f32[80]", arg350_1: "f32[80]", arg351_1: "f32[80, 1, 3, 3]", arg352_1: "f32[80]", arg353_1: "f32[80]", arg354_1: "f32[80]", arg355_1: "f32[80]", arg356_1: "f32[480, 160, 1, 1]", arg357_1: "f32[480]", arg358_1: "f32[480]", arg359_1: "f32[480]", arg360_1: "f32[480]", arg361_1: "f32[480, 1, 3, 3]", arg362_1: "f32[480]", arg363_1: "f32[480]", arg364_1: "f32[480]", arg365_1: "f32[480]", arg366_1: "f32[240, 960, 1, 1]", arg367_1: "f32[240]", arg368_1: "f32[960, 240, 1, 1]", arg369_1: "f32[960]", arg370_1: "f32[80, 960, 1, 1]", arg371_1: "f32[80]", arg372_1: "f32[80]", arg373_1: "f32[80]", arg374_1: "f32[80]", arg375_1: "f32[80, 1, 3, 3]", arg376_1: "f32[80]", arg377_1: "f32[80]", arg378_1: "f32[80]", arg379_1: "f32[80]", arg380_1: "f32[480, 160, 1, 1]", arg381_1: "f32[480]", arg382_1: "f32[480]", arg383_1: "f32[480]", arg384_1: "f32[480]", arg385_1: "f32[480, 1, 3, 3]", arg386_1: "f32[480]", arg387_1: "f32[480]", arg388_1: "f32[480]", arg389_1: "f32[480]", arg390_1: "f32[80, 960, 1, 1]", arg391_1: "f32[80]", arg392_1: "f32[80]", arg393_1: "f32[80]", arg394_1: "f32[80]", arg395_1: "f32[80, 1, 3, 3]", arg396_1: "f32[80]", arg397_1: "f32[80]", arg398_1: "f32[80]", arg399_1: "f32[80]", arg400_1: "f32[480, 160, 1, 1]", arg401_1: "f32[480]", arg402_1: "f32[480]", arg403_1: "f32[480]", arg404_1: "f32[480]", arg405_1: "f32[480, 1, 3, 3]", arg406_1: "f32[480]", arg407_1: "f32[480]", arg408_1: "f32[480]", arg409_1: "f32[480]", arg410_1: "f32[240, 960, 1, 1]", arg411_1: "f32[240]", arg412_1: "f32[960, 240, 1, 1]", arg413_1: "f32[960]", arg414_1: "f32[80, 960, 1, 1]", arg415_1: "f32[80]", arg416_1: "f32[80]", arg417_1: "f32[80]", arg418_1: "f32[80]", arg419_1: "f32[80, 1, 3, 3]", arg420_1: "f32[80]", arg421_1: "f32[80]", arg422_1: "f32[80]", arg423_1: "f32[80]", arg424_1: "f32[960, 160, 1, 1]", arg425_1: "f32[960]", arg426_1: "f32[960]", arg427_1: "f32[960]", arg428_1: "f32[960]", arg429_1: "f32[1280, 960, 1, 1]", arg430_1: "f32[1280]", arg431_1: "f32[1000, 1280]", arg432_1: "f32[1000]"):
        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:846 in forward_features, code: x = self.conv_stem(x)
        convolution: "f32[1, 16, 112, 112]" = torch.ops.aten.convolution.default(arg1_1, arg0_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 1);  arg1_1 = arg0_1 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:847 in forward_features, code: x = self.bn1(x)
        add: "f32[16]" = torch.ops.aten.add.Tensor(arg3_1, 1e-05);  arg3_1 = None
        rsqrt: "f32[16]" = torch.ops.aten.rsqrt.default(add);  add = None
        unsqueeze: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg2_1, -1);  arg2_1 = None
        unsqueeze_1: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze, -1);  unsqueeze = None
        unsqueeze_2: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(rsqrt, -1);  rsqrt = None
        unsqueeze_3: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_2, -1);  unsqueeze_2 = None
        sub: "f32[1, 16, 112, 112]" = torch.ops.aten.sub.Tensor(convolution, unsqueeze_1);  convolution = unsqueeze_1 = None
        mul: "f32[1, 16, 112, 112]" = torch.ops.aten.mul.Tensor(sub, unsqueeze_3);  sub = unsqueeze_3 = None
        unsqueeze_4: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg4_1, -1);  arg4_1 = None
        unsqueeze_5: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_4, -1);  unsqueeze_4 = None
        mul_1: "f32[1, 16, 112, 112]" = torch.ops.aten.mul.Tensor(mul, unsqueeze_5);  mul = unsqueeze_5 = None
        unsqueeze_6: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg5_1, -1);  arg5_1 = None
        unsqueeze_7: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_6, -1);  unsqueeze_6 = None
        add_1: "f32[1, 16, 112, 112]" = torch.ops.aten.add.Tensor(mul_1, unsqueeze_7);  mul_1 = unsqueeze_7 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:848 in forward_features, code: x = self.act1(x)
        relu: "f32[1, 16, 112, 112]" = torch.ops.aten.relu.default(add_1);  add_1 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:72 in forward, code: x1 = self.primary_conv(x)
        convolution_1: "f32[1, 8, 112, 112]" = torch.ops.aten.convolution.default(relu, arg6_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg6_1 = None
        add_2: "f32[8]" = torch.ops.aten.add.Tensor(arg8_1, 1e-05);  arg8_1 = None
        rsqrt_1: "f32[8]" = torch.ops.aten.rsqrt.default(add_2);  add_2 = None
        unsqueeze_8: "f32[8, 1]" = torch.ops.aten.unsqueeze.default(arg7_1, -1);  arg7_1 = None
        unsqueeze_9: "f32[8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_8, -1);  unsqueeze_8 = None
        unsqueeze_10: "f32[8, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_1, -1);  rsqrt_1 = None
        unsqueeze_11: "f32[8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_10, -1);  unsqueeze_10 = None
        sub_1: "f32[1, 8, 112, 112]" = torch.ops.aten.sub.Tensor(convolution_1, unsqueeze_9);  convolution_1 = unsqueeze_9 = None
        mul_2: "f32[1, 8, 112, 112]" = torch.ops.aten.mul.Tensor(sub_1, unsqueeze_11);  sub_1 = unsqueeze_11 = None
        unsqueeze_12: "f32[8, 1]" = torch.ops.aten.unsqueeze.default(arg9_1, -1);  arg9_1 = None
        unsqueeze_13: "f32[8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_12, -1);  unsqueeze_12 = None
        mul_3: "f32[1, 8, 112, 112]" = torch.ops.aten.mul.Tensor(mul_2, unsqueeze_13);  mul_2 = unsqueeze_13 = None
        unsqueeze_14: "f32[8, 1]" = torch.ops.aten.unsqueeze.default(arg10_1, -1);  arg10_1 = None
        unsqueeze_15: "f32[8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_14, -1);  unsqueeze_14 = None
        add_3: "f32[1, 8, 112, 112]" = torch.ops.aten.add.Tensor(mul_3, unsqueeze_15);  mul_3 = unsqueeze_15 = None
        relu_1: "f32[1, 8, 112, 112]" = torch.ops.aten.relu.default(add_3);  add_3 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:73 in forward, code: x2 = self.cheap_operation(x1)
        convolution_2: "f32[1, 8, 112, 112]" = torch.ops.aten.convolution.default(relu_1, arg11_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 8);  arg11_1 = None
        add_4: "f32[8]" = torch.ops.aten.add.Tensor(arg13_1, 1e-05);  arg13_1 = None
        rsqrt_2: "f32[8]" = torch.ops.aten.rsqrt.default(add_4);  add_4 = None
        unsqueeze_16: "f32[8, 1]" = torch.ops.aten.unsqueeze.default(arg12_1, -1);  arg12_1 = None
        unsqueeze_17: "f32[8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_16, -1);  unsqueeze_16 = None
        unsqueeze_18: "f32[8, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_2, -1);  rsqrt_2 = None
        unsqueeze_19: "f32[8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_18, -1);  unsqueeze_18 = None
        sub_2: "f32[1, 8, 112, 112]" = torch.ops.aten.sub.Tensor(convolution_2, unsqueeze_17);  convolution_2 = unsqueeze_17 = None
        mul_4: "f32[1, 8, 112, 112]" = torch.ops.aten.mul.Tensor(sub_2, unsqueeze_19);  sub_2 = unsqueeze_19 = None
        unsqueeze_20: "f32[8, 1]" = torch.ops.aten.unsqueeze.default(arg14_1, -1);  arg14_1 = None
        unsqueeze_21: "f32[8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_20, -1);  unsqueeze_20 = None
        mul_5: "f32[1, 8, 112, 112]" = torch.ops.aten.mul.Tensor(mul_4, unsqueeze_21);  mul_4 = unsqueeze_21 = None
        unsqueeze_22: "f32[8, 1]" = torch.ops.aten.unsqueeze.default(arg15_1, -1);  arg15_1 = None
        unsqueeze_23: "f32[8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_22, -1);  unsqueeze_22 = None
        add_5: "f32[1, 8, 112, 112]" = torch.ops.aten.add.Tensor(mul_5, unsqueeze_23);  mul_5 = unsqueeze_23 = None
        relu_2: "f32[1, 8, 112, 112]" = torch.ops.aten.relu.default(add_5);  add_5 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:74 in forward, code: out = torch.cat([x1, x2], dim=1)
        cat: "f32[1, 16, 112, 112]" = torch.ops.aten.cat.default([relu_1, relu_2], 1);  relu_1 = relu_2 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:72 in forward, code: x1 = self.primary_conv(x)
        convolution_3: "f32[1, 8, 112, 112]" = torch.ops.aten.convolution.default(cat, arg16_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  cat = arg16_1 = None
        add_6: "f32[8]" = torch.ops.aten.add.Tensor(arg18_1, 1e-05);  arg18_1 = None
        rsqrt_3: "f32[8]" = torch.ops.aten.rsqrt.default(add_6);  add_6 = None
        unsqueeze_24: "f32[8, 1]" = torch.ops.aten.unsqueeze.default(arg17_1, -1);  arg17_1 = None
        unsqueeze_25: "f32[8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_24, -1);  unsqueeze_24 = None
        unsqueeze_26: "f32[8, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_3, -1);  rsqrt_3 = None
        unsqueeze_27: "f32[8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_26, -1);  unsqueeze_26 = None
        sub_3: "f32[1, 8, 112, 112]" = torch.ops.aten.sub.Tensor(convolution_3, unsqueeze_25);  convolution_3 = unsqueeze_25 = None
        mul_6: "f32[1, 8, 112, 112]" = torch.ops.aten.mul.Tensor(sub_3, unsqueeze_27);  sub_3 = unsqueeze_27 = None
        unsqueeze_28: "f32[8, 1]" = torch.ops.aten.unsqueeze.default(arg19_1, -1);  arg19_1 = None
        unsqueeze_29: "f32[8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_28, -1);  unsqueeze_28 = None
        mul_7: "f32[1, 8, 112, 112]" = torch.ops.aten.mul.Tensor(mul_6, unsqueeze_29);  mul_6 = unsqueeze_29 = None
        unsqueeze_30: "f32[8, 1]" = torch.ops.aten.unsqueeze.default(arg20_1, -1);  arg20_1 = None
        unsqueeze_31: "f32[8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_30, -1);  unsqueeze_30 = None
        add_7: "f32[1, 8, 112, 112]" = torch.ops.aten.add.Tensor(mul_7, unsqueeze_31);  mul_7 = unsqueeze_31 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:73 in forward, code: x2 = self.cheap_operation(x1)
        convolution_4: "f32[1, 8, 112, 112]" = torch.ops.aten.convolution.default(add_7, arg21_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 8);  arg21_1 = None
        add_8: "f32[8]" = torch.ops.aten.add.Tensor(arg23_1, 1e-05);  arg23_1 = None
        rsqrt_4: "f32[8]" = torch.ops.aten.rsqrt.default(add_8);  add_8 = None
        unsqueeze_32: "f32[8, 1]" = torch.ops.aten.unsqueeze.default(arg22_1, -1);  arg22_1 = None
        unsqueeze_33: "f32[8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_32, -1);  unsqueeze_32 = None
        unsqueeze_34: "f32[8, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_4, -1);  rsqrt_4 = None
        unsqueeze_35: "f32[8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_34, -1);  unsqueeze_34 = None
        sub_4: "f32[1, 8, 112, 112]" = torch.ops.aten.sub.Tensor(convolution_4, unsqueeze_33);  convolution_4 = unsqueeze_33 = None
        mul_8: "f32[1, 8, 112, 112]" = torch.ops.aten.mul.Tensor(sub_4, unsqueeze_35);  sub_4 = unsqueeze_35 = None
        unsqueeze_36: "f32[8, 1]" = torch.ops.aten.unsqueeze.default(arg24_1, -1);  arg24_1 = None
        unsqueeze_37: "f32[8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_36, -1);  unsqueeze_36 = None
        mul_9: "f32[1, 8, 112, 112]" = torch.ops.aten.mul.Tensor(mul_8, unsqueeze_37);  mul_8 = unsqueeze_37 = None
        unsqueeze_38: "f32[8, 1]" = torch.ops.aten.unsqueeze.default(arg25_1, -1);  arg25_1 = None
        unsqueeze_39: "f32[8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_38, -1);  unsqueeze_38 = None
        add_9: "f32[1, 8, 112, 112]" = torch.ops.aten.add.Tensor(mul_9, unsqueeze_39);  mul_9 = unsqueeze_39 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:74 in forward, code: out = torch.cat([x1, x2], dim=1)
        cat_1: "f32[1, 16, 112, 112]" = torch.ops.aten.cat.default([add_7, add_9], 1);  add_7 = add_9 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:449 in forward, code: x += self.shortcut(shortcut)
        add_10: "f32[1, 16, 112, 112]" = torch.ops.aten.add.Tensor(cat_1, relu);  cat_1 = relu = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:72 in forward, code: x1 = self.primary_conv(x)
        convolution_5: "f32[1, 24, 112, 112]" = torch.ops.aten.convolution.default(add_10, arg26_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg26_1 = None
        add_11: "f32[24]" = torch.ops.aten.add.Tensor(arg28_1, 1e-05);  arg28_1 = None
        rsqrt_5: "f32[24]" = torch.ops.aten.rsqrt.default(add_11);  add_11 = None
        unsqueeze_40: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg27_1, -1);  arg27_1 = None
        unsqueeze_41: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_40, -1);  unsqueeze_40 = None
        unsqueeze_42: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_5, -1);  rsqrt_5 = None
        unsqueeze_43: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_42, -1);  unsqueeze_42 = None
        sub_5: "f32[1, 24, 112, 112]" = torch.ops.aten.sub.Tensor(convolution_5, unsqueeze_41);  convolution_5 = unsqueeze_41 = None
        mul_10: "f32[1, 24, 112, 112]" = torch.ops.aten.mul.Tensor(sub_5, unsqueeze_43);  sub_5 = unsqueeze_43 = None
        unsqueeze_44: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg29_1, -1);  arg29_1 = None
        unsqueeze_45: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_44, -1);  unsqueeze_44 = None
        mul_11: "f32[1, 24, 112, 112]" = torch.ops.aten.mul.Tensor(mul_10, unsqueeze_45);  mul_10 = unsqueeze_45 = None
        unsqueeze_46: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg30_1, -1);  arg30_1 = None
        unsqueeze_47: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_46, -1);  unsqueeze_46 = None
        add_12: "f32[1, 24, 112, 112]" = torch.ops.aten.add.Tensor(mul_11, unsqueeze_47);  mul_11 = unsqueeze_47 = None
        relu_3: "f32[1, 24, 112, 112]" = torch.ops.aten.relu.default(add_12);  add_12 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:73 in forward, code: x2 = self.cheap_operation(x1)
        convolution_6: "f32[1, 24, 112, 112]" = torch.ops.aten.convolution.default(relu_3, arg31_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 24);  arg31_1 = None
        add_13: "f32[24]" = torch.ops.aten.add.Tensor(arg33_1, 1e-05);  arg33_1 = None
        rsqrt_6: "f32[24]" = torch.ops.aten.rsqrt.default(add_13);  add_13 = None
        unsqueeze_48: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg32_1, -1);  arg32_1 = None
        unsqueeze_49: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_48, -1);  unsqueeze_48 = None
        unsqueeze_50: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_6, -1);  rsqrt_6 = None
        unsqueeze_51: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_50, -1);  unsqueeze_50 = None
        sub_6: "f32[1, 24, 112, 112]" = torch.ops.aten.sub.Tensor(convolution_6, unsqueeze_49);  convolution_6 = unsqueeze_49 = None
        mul_12: "f32[1, 24, 112, 112]" = torch.ops.aten.mul.Tensor(sub_6, unsqueeze_51);  sub_6 = unsqueeze_51 = None
        unsqueeze_52: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg34_1, -1);  arg34_1 = None
        unsqueeze_53: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_52, -1);  unsqueeze_52 = None
        mul_13: "f32[1, 24, 112, 112]" = torch.ops.aten.mul.Tensor(mul_12, unsqueeze_53);  mul_12 = unsqueeze_53 = None
        unsqueeze_54: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg35_1, -1);  arg35_1 = None
        unsqueeze_55: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_54, -1);  unsqueeze_54 = None
        add_14: "f32[1, 24, 112, 112]" = torch.ops.aten.add.Tensor(mul_13, unsqueeze_55);  mul_13 = unsqueeze_55 = None
        relu_4: "f32[1, 24, 112, 112]" = torch.ops.aten.relu.default(add_14);  add_14 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:74 in forward, code: out = torch.cat([x1, x2], dim=1)
        cat_2: "f32[1, 48, 112, 112]" = torch.ops.aten.cat.default([relu_3, relu_4], 1);  relu_3 = relu_4 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:439 in forward, code: x = self.conv_dw(x)
        convolution_7: "f32[1, 48, 56, 56]" = torch.ops.aten.convolution.default(cat_2, arg36_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 48);  cat_2 = arg36_1 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:440 in forward, code: x = self.bn_dw(x)
        add_15: "f32[48]" = torch.ops.aten.add.Tensor(arg38_1, 1e-05);  arg38_1 = None
        rsqrt_7: "f32[48]" = torch.ops.aten.rsqrt.default(add_15);  add_15 = None
        unsqueeze_56: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg37_1, -1);  arg37_1 = None
        unsqueeze_57: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_56, -1);  unsqueeze_56 = None
        unsqueeze_58: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_7, -1);  rsqrt_7 = None
        unsqueeze_59: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_58, -1);  unsqueeze_58 = None
        sub_7: "f32[1, 48, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_7, unsqueeze_57);  convolution_7 = unsqueeze_57 = None
        mul_14: "f32[1, 48, 56, 56]" = torch.ops.aten.mul.Tensor(sub_7, unsqueeze_59);  sub_7 = unsqueeze_59 = None
        unsqueeze_60: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg39_1, -1);  arg39_1 = None
        unsqueeze_61: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_60, -1);  unsqueeze_60 = None
        mul_15: "f32[1, 48, 56, 56]" = torch.ops.aten.mul.Tensor(mul_14, unsqueeze_61);  mul_14 = unsqueeze_61 = None
        unsqueeze_62: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg40_1, -1);  arg40_1 = None
        unsqueeze_63: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_62, -1);  unsqueeze_62 = None
        add_16: "f32[1, 48, 56, 56]" = torch.ops.aten.add.Tensor(mul_15, unsqueeze_63);  mul_15 = unsqueeze_63 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:72 in forward, code: x1 = self.primary_conv(x)
        convolution_8: "f32[1, 12, 56, 56]" = torch.ops.aten.convolution.default(add_16, arg41_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_16 = arg41_1 = None
        add_17: "f32[12]" = torch.ops.aten.add.Tensor(arg43_1, 1e-05);  arg43_1 = None
        rsqrt_8: "f32[12]" = torch.ops.aten.rsqrt.default(add_17);  add_17 = None
        unsqueeze_64: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg42_1, -1);  arg42_1 = None
        unsqueeze_65: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_64, -1);  unsqueeze_64 = None
        unsqueeze_66: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_8, -1);  rsqrt_8 = None
        unsqueeze_67: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_66, -1);  unsqueeze_66 = None
        sub_8: "f32[1, 12, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_8, unsqueeze_65);  convolution_8 = unsqueeze_65 = None
        mul_16: "f32[1, 12, 56, 56]" = torch.ops.aten.mul.Tensor(sub_8, unsqueeze_67);  sub_8 = unsqueeze_67 = None
        unsqueeze_68: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg44_1, -1);  arg44_1 = None
        unsqueeze_69: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_68, -1);  unsqueeze_68 = None
        mul_17: "f32[1, 12, 56, 56]" = torch.ops.aten.mul.Tensor(mul_16, unsqueeze_69);  mul_16 = unsqueeze_69 = None
        unsqueeze_70: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg45_1, -1);  arg45_1 = None
        unsqueeze_71: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_70, -1);  unsqueeze_70 = None
        add_18: "f32[1, 12, 56, 56]" = torch.ops.aten.add.Tensor(mul_17, unsqueeze_71);  mul_17 = unsqueeze_71 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:73 in forward, code: x2 = self.cheap_operation(x1)
        convolution_9: "f32[1, 12, 56, 56]" = torch.ops.aten.convolution.default(add_18, arg46_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 12);  arg46_1 = None
        add_19: "f32[12]" = torch.ops.aten.add.Tensor(arg48_1, 1e-05);  arg48_1 = None
        rsqrt_9: "f32[12]" = torch.ops.aten.rsqrt.default(add_19);  add_19 = None
        unsqueeze_72: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg47_1, -1);  arg47_1 = None
        unsqueeze_73: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_72, -1);  unsqueeze_72 = None
        unsqueeze_74: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_9, -1);  rsqrt_9 = None
        unsqueeze_75: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_74, -1);  unsqueeze_74 = None
        sub_9: "f32[1, 12, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_9, unsqueeze_73);  convolution_9 = unsqueeze_73 = None
        mul_18: "f32[1, 12, 56, 56]" = torch.ops.aten.mul.Tensor(sub_9, unsqueeze_75);  sub_9 = unsqueeze_75 = None
        unsqueeze_76: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg49_1, -1);  arg49_1 = None
        unsqueeze_77: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_76, -1);  unsqueeze_76 = None
        mul_19: "f32[1, 12, 56, 56]" = torch.ops.aten.mul.Tensor(mul_18, unsqueeze_77);  mul_18 = unsqueeze_77 = None
        unsqueeze_78: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg50_1, -1);  arg50_1 = None
        unsqueeze_79: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_78, -1);  unsqueeze_78 = None
        add_20: "f32[1, 12, 56, 56]" = torch.ops.aten.add.Tensor(mul_19, unsqueeze_79);  mul_19 = unsqueeze_79 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:74 in forward, code: out = torch.cat([x1, x2], dim=1)
        cat_3: "f32[1, 24, 56, 56]" = torch.ops.aten.cat.default([add_18, add_20], 1);  add_18 = add_20 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:449 in forward, code: x += self.shortcut(shortcut)
        convolution_10: "f32[1, 16, 56, 56]" = torch.ops.aten.convolution.default(add_10, arg51_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 16);  add_10 = arg51_1 = None
        add_21: "f32[16]" = torch.ops.aten.add.Tensor(arg53_1, 1e-05);  arg53_1 = None
        rsqrt_10: "f32[16]" = torch.ops.aten.rsqrt.default(add_21);  add_21 = None
        unsqueeze_80: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg52_1, -1);  arg52_1 = None
        unsqueeze_81: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_80, -1);  unsqueeze_80 = None
        unsqueeze_82: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_10, -1);  rsqrt_10 = None
        unsqueeze_83: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_82, -1);  unsqueeze_82 = None
        sub_10: "f32[1, 16, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_10, unsqueeze_81);  convolution_10 = unsqueeze_81 = None
        mul_20: "f32[1, 16, 56, 56]" = torch.ops.aten.mul.Tensor(sub_10, unsqueeze_83);  sub_10 = unsqueeze_83 = None
        unsqueeze_84: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg54_1, -1);  arg54_1 = None
        unsqueeze_85: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_84, -1);  unsqueeze_84 = None
        mul_21: "f32[1, 16, 56, 56]" = torch.ops.aten.mul.Tensor(mul_20, unsqueeze_85);  mul_20 = unsqueeze_85 = None
        unsqueeze_86: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg55_1, -1);  arg55_1 = None
        unsqueeze_87: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_86, -1);  unsqueeze_86 = None
        add_22: "f32[1, 16, 56, 56]" = torch.ops.aten.add.Tensor(mul_21, unsqueeze_87);  mul_21 = unsqueeze_87 = None
        convolution_11: "f32[1, 24, 56, 56]" = torch.ops.aten.convolution.default(add_22, arg56_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_22 = arg56_1 = None
        add_23: "f32[24]" = torch.ops.aten.add.Tensor(arg58_1, 1e-05);  arg58_1 = None
        rsqrt_11: "f32[24]" = torch.ops.aten.rsqrt.default(add_23);  add_23 = None
        unsqueeze_88: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg57_1, -1);  arg57_1 = None
        unsqueeze_89: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_88, -1);  unsqueeze_88 = None
        unsqueeze_90: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_11, -1);  rsqrt_11 = None
        unsqueeze_91: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_90, -1);  unsqueeze_90 = None
        sub_11: "f32[1, 24, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_11, unsqueeze_89);  convolution_11 = unsqueeze_89 = None
        mul_22: "f32[1, 24, 56, 56]" = torch.ops.aten.mul.Tensor(sub_11, unsqueeze_91);  sub_11 = unsqueeze_91 = None
        unsqueeze_92: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg59_1, -1);  arg59_1 = None
        unsqueeze_93: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_92, -1);  unsqueeze_92 = None
        mul_23: "f32[1, 24, 56, 56]" = torch.ops.aten.mul.Tensor(mul_22, unsqueeze_93);  mul_22 = unsqueeze_93 = None
        unsqueeze_94: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg60_1, -1);  arg60_1 = None
        unsqueeze_95: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_94, -1);  unsqueeze_94 = None
        add_24: "f32[1, 24, 56, 56]" = torch.ops.aten.add.Tensor(mul_23, unsqueeze_95);  mul_23 = unsqueeze_95 = None
        add_25: "f32[1, 24, 56, 56]" = torch.ops.aten.add.Tensor(cat_3, add_24);  cat_3 = add_24 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:72 in forward, code: x1 = self.primary_conv(x)
        convolution_12: "f32[1, 36, 56, 56]" = torch.ops.aten.convolution.default(add_25, arg61_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg61_1 = None
        add_26: "f32[36]" = torch.ops.aten.add.Tensor(arg63_1, 1e-05);  arg63_1 = None
        rsqrt_12: "f32[36]" = torch.ops.aten.rsqrt.default(add_26);  add_26 = None
        unsqueeze_96: "f32[36, 1]" = torch.ops.aten.unsqueeze.default(arg62_1, -1);  arg62_1 = None
        unsqueeze_97: "f32[36, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_96, -1);  unsqueeze_96 = None
        unsqueeze_98: "f32[36, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_12, -1);  rsqrt_12 = None
        unsqueeze_99: "f32[36, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_98, -1);  unsqueeze_98 = None
        sub_12: "f32[1, 36, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_12, unsqueeze_97);  convolution_12 = unsqueeze_97 = None
        mul_24: "f32[1, 36, 56, 56]" = torch.ops.aten.mul.Tensor(sub_12, unsqueeze_99);  sub_12 = unsqueeze_99 = None
        unsqueeze_100: "f32[36, 1]" = torch.ops.aten.unsqueeze.default(arg64_1, -1);  arg64_1 = None
        unsqueeze_101: "f32[36, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_100, -1);  unsqueeze_100 = None
        mul_25: "f32[1, 36, 56, 56]" = torch.ops.aten.mul.Tensor(mul_24, unsqueeze_101);  mul_24 = unsqueeze_101 = None
        unsqueeze_102: "f32[36, 1]" = torch.ops.aten.unsqueeze.default(arg65_1, -1);  arg65_1 = None
        unsqueeze_103: "f32[36, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_102, -1);  unsqueeze_102 = None
        add_27: "f32[1, 36, 56, 56]" = torch.ops.aten.add.Tensor(mul_25, unsqueeze_103);  mul_25 = unsqueeze_103 = None
        relu_5: "f32[1, 36, 56, 56]" = torch.ops.aten.relu.default(add_27);  add_27 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:73 in forward, code: x2 = self.cheap_operation(x1)
        convolution_13: "f32[1, 36, 56, 56]" = torch.ops.aten.convolution.default(relu_5, arg66_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 36);  arg66_1 = None
        add_28: "f32[36]" = torch.ops.aten.add.Tensor(arg68_1, 1e-05);  arg68_1 = None
        rsqrt_13: "f32[36]" = torch.ops.aten.rsqrt.default(add_28);  add_28 = None
        unsqueeze_104: "f32[36, 1]" = torch.ops.aten.unsqueeze.default(arg67_1, -1);  arg67_1 = None
        unsqueeze_105: "f32[36, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_104, -1);  unsqueeze_104 = None
        unsqueeze_106: "f32[36, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_13, -1);  rsqrt_13 = None
        unsqueeze_107: "f32[36, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_106, -1);  unsqueeze_106 = None
        sub_13: "f32[1, 36, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_13, unsqueeze_105);  convolution_13 = unsqueeze_105 = None
        mul_26: "f32[1, 36, 56, 56]" = torch.ops.aten.mul.Tensor(sub_13, unsqueeze_107);  sub_13 = unsqueeze_107 = None
        unsqueeze_108: "f32[36, 1]" = torch.ops.aten.unsqueeze.default(arg69_1, -1);  arg69_1 = None
        unsqueeze_109: "f32[36, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_108, -1);  unsqueeze_108 = None
        mul_27: "f32[1, 36, 56, 56]" = torch.ops.aten.mul.Tensor(mul_26, unsqueeze_109);  mul_26 = unsqueeze_109 = None
        unsqueeze_110: "f32[36, 1]" = torch.ops.aten.unsqueeze.default(arg70_1, -1);  arg70_1 = None
        unsqueeze_111: "f32[36, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_110, -1);  unsqueeze_110 = None
        add_29: "f32[1, 36, 56, 56]" = torch.ops.aten.add.Tensor(mul_27, unsqueeze_111);  mul_27 = unsqueeze_111 = None
        relu_6: "f32[1, 36, 56, 56]" = torch.ops.aten.relu.default(add_29);  add_29 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:74 in forward, code: out = torch.cat([x1, x2], dim=1)
        cat_4: "f32[1, 72, 56, 56]" = torch.ops.aten.cat.default([relu_5, relu_6], 1);  relu_5 = relu_6 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:72 in forward, code: x1 = self.primary_conv(x)
        convolution_14: "f32[1, 12, 56, 56]" = torch.ops.aten.convolution.default(cat_4, arg71_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  cat_4 = arg71_1 = None
        add_30: "f32[12]" = torch.ops.aten.add.Tensor(arg73_1, 1e-05);  arg73_1 = None
        rsqrt_14: "f32[12]" = torch.ops.aten.rsqrt.default(add_30);  add_30 = None
        unsqueeze_112: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg72_1, -1);  arg72_1 = None
        unsqueeze_113: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_112, -1);  unsqueeze_112 = None
        unsqueeze_114: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_14, -1);  rsqrt_14 = None
        unsqueeze_115: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_114, -1);  unsqueeze_114 = None
        sub_14: "f32[1, 12, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_14, unsqueeze_113);  convolution_14 = unsqueeze_113 = None
        mul_28: "f32[1, 12, 56, 56]" = torch.ops.aten.mul.Tensor(sub_14, unsqueeze_115);  sub_14 = unsqueeze_115 = None
        unsqueeze_116: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg74_1, -1);  arg74_1 = None
        unsqueeze_117: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_116, -1);  unsqueeze_116 = None
        mul_29: "f32[1, 12, 56, 56]" = torch.ops.aten.mul.Tensor(mul_28, unsqueeze_117);  mul_28 = unsqueeze_117 = None
        unsqueeze_118: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg75_1, -1);  arg75_1 = None
        unsqueeze_119: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_118, -1);  unsqueeze_118 = None
        add_31: "f32[1, 12, 56, 56]" = torch.ops.aten.add.Tensor(mul_29, unsqueeze_119);  mul_29 = unsqueeze_119 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:73 in forward, code: x2 = self.cheap_operation(x1)
        convolution_15: "f32[1, 12, 56, 56]" = torch.ops.aten.convolution.default(add_31, arg76_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 12);  arg76_1 = None
        add_32: "f32[12]" = torch.ops.aten.add.Tensor(arg78_1, 1e-05);  arg78_1 = None
        rsqrt_15: "f32[12]" = torch.ops.aten.rsqrt.default(add_32);  add_32 = None
        unsqueeze_120: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg77_1, -1);  arg77_1 = None
        unsqueeze_121: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_120, -1);  unsqueeze_120 = None
        unsqueeze_122: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_15, -1);  rsqrt_15 = None
        unsqueeze_123: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_122, -1);  unsqueeze_122 = None
        sub_15: "f32[1, 12, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_15, unsqueeze_121);  convolution_15 = unsqueeze_121 = None
        mul_30: "f32[1, 12, 56, 56]" = torch.ops.aten.mul.Tensor(sub_15, unsqueeze_123);  sub_15 = unsqueeze_123 = None
        unsqueeze_124: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg79_1, -1);  arg79_1 = None
        unsqueeze_125: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_124, -1);  unsqueeze_124 = None
        mul_31: "f32[1, 12, 56, 56]" = torch.ops.aten.mul.Tensor(mul_30, unsqueeze_125);  mul_30 = unsqueeze_125 = None
        unsqueeze_126: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg80_1, -1);  arg80_1 = None
        unsqueeze_127: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_126, -1);  unsqueeze_126 = None
        add_33: "f32[1, 12, 56, 56]" = torch.ops.aten.add.Tensor(mul_31, unsqueeze_127);  mul_31 = unsqueeze_127 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:74 in forward, code: out = torch.cat([x1, x2], dim=1)
        cat_5: "f32[1, 24, 56, 56]" = torch.ops.aten.cat.default([add_31, add_33], 1);  add_31 = add_33 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:449 in forward, code: x += self.shortcut(shortcut)
        add_34: "f32[1, 24, 56, 56]" = torch.ops.aten.add.Tensor(cat_5, add_25);  cat_5 = add_25 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:72 in forward, code: x1 = self.primary_conv(x)
        convolution_16: "f32[1, 36, 56, 56]" = torch.ops.aten.convolution.default(add_34, arg81_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg81_1 = None
        add_35: "f32[36]" = torch.ops.aten.add.Tensor(arg83_1, 1e-05);  arg83_1 = None
        rsqrt_16: "f32[36]" = torch.ops.aten.rsqrt.default(add_35);  add_35 = None
        unsqueeze_128: "f32[36, 1]" = torch.ops.aten.unsqueeze.default(arg82_1, -1);  arg82_1 = None
        unsqueeze_129: "f32[36, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_128, -1);  unsqueeze_128 = None
        unsqueeze_130: "f32[36, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_16, -1);  rsqrt_16 = None
        unsqueeze_131: "f32[36, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_130, -1);  unsqueeze_130 = None
        sub_16: "f32[1, 36, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_16, unsqueeze_129);  convolution_16 = unsqueeze_129 = None
        mul_32: "f32[1, 36, 56, 56]" = torch.ops.aten.mul.Tensor(sub_16, unsqueeze_131);  sub_16 = unsqueeze_131 = None
        unsqueeze_132: "f32[36, 1]" = torch.ops.aten.unsqueeze.default(arg84_1, -1);  arg84_1 = None
        unsqueeze_133: "f32[36, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_132, -1);  unsqueeze_132 = None
        mul_33: "f32[1, 36, 56, 56]" = torch.ops.aten.mul.Tensor(mul_32, unsqueeze_133);  mul_32 = unsqueeze_133 = None
        unsqueeze_134: "f32[36, 1]" = torch.ops.aten.unsqueeze.default(arg85_1, -1);  arg85_1 = None
        unsqueeze_135: "f32[36, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_134, -1);  unsqueeze_134 = None
        add_36: "f32[1, 36, 56, 56]" = torch.ops.aten.add.Tensor(mul_33, unsqueeze_135);  mul_33 = unsqueeze_135 = None
        relu_7: "f32[1, 36, 56, 56]" = torch.ops.aten.relu.default(add_36);  add_36 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:73 in forward, code: x2 = self.cheap_operation(x1)
        convolution_17: "f32[1, 36, 56, 56]" = torch.ops.aten.convolution.default(relu_7, arg86_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 36);  arg86_1 = None
        add_37: "f32[36]" = torch.ops.aten.add.Tensor(arg88_1, 1e-05);  arg88_1 = None
        rsqrt_17: "f32[36]" = torch.ops.aten.rsqrt.default(add_37);  add_37 = None
        unsqueeze_136: "f32[36, 1]" = torch.ops.aten.unsqueeze.default(arg87_1, -1);  arg87_1 = None
        unsqueeze_137: "f32[36, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_136, -1);  unsqueeze_136 = None
        unsqueeze_138: "f32[36, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_17, -1);  rsqrt_17 = None
        unsqueeze_139: "f32[36, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_138, -1);  unsqueeze_138 = None
        sub_17: "f32[1, 36, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_17, unsqueeze_137);  convolution_17 = unsqueeze_137 = None
        mul_34: "f32[1, 36, 56, 56]" = torch.ops.aten.mul.Tensor(sub_17, unsqueeze_139);  sub_17 = unsqueeze_139 = None
        unsqueeze_140: "f32[36, 1]" = torch.ops.aten.unsqueeze.default(arg89_1, -1);  arg89_1 = None
        unsqueeze_141: "f32[36, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_140, -1);  unsqueeze_140 = None
        mul_35: "f32[1, 36, 56, 56]" = torch.ops.aten.mul.Tensor(mul_34, unsqueeze_141);  mul_34 = unsqueeze_141 = None
        unsqueeze_142: "f32[36, 1]" = torch.ops.aten.unsqueeze.default(arg90_1, -1);  arg90_1 = None
        unsqueeze_143: "f32[36, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_142, -1);  unsqueeze_142 = None
        add_38: "f32[1, 36, 56, 56]" = torch.ops.aten.add.Tensor(mul_35, unsqueeze_143);  mul_35 = unsqueeze_143 = None
        relu_8: "f32[1, 36, 56, 56]" = torch.ops.aten.relu.default(add_38);  add_38 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:74 in forward, code: out = torch.cat([x1, x2], dim=1)
        cat_6: "f32[1, 72, 56, 56]" = torch.ops.aten.cat.default([relu_7, relu_8], 1);  relu_7 = relu_8 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:439 in forward, code: x = self.conv_dw(x)
        convolution_18: "f32[1, 72, 28, 28]" = torch.ops.aten.convolution.default(cat_6, arg91_1, None, [2, 2], [2, 2], [1, 1], False, [0, 0], 72);  cat_6 = arg91_1 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:440 in forward, code: x = self.bn_dw(x)
        add_39: "f32[72]" = torch.ops.aten.add.Tensor(arg93_1, 1e-05);  arg93_1 = None
        rsqrt_18: "f32[72]" = torch.ops.aten.rsqrt.default(add_39);  add_39 = None
        unsqueeze_144: "f32[72, 1]" = torch.ops.aten.unsqueeze.default(arg92_1, -1);  arg92_1 = None
        unsqueeze_145: "f32[72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_144, -1);  unsqueeze_144 = None
        unsqueeze_146: "f32[72, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_18, -1);  rsqrt_18 = None
        unsqueeze_147: "f32[72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_146, -1);  unsqueeze_146 = None
        sub_18: "f32[1, 72, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_18, unsqueeze_145);  convolution_18 = unsqueeze_145 = None
        mul_36: "f32[1, 72, 28, 28]" = torch.ops.aten.mul.Tensor(sub_18, unsqueeze_147);  sub_18 = unsqueeze_147 = None
        unsqueeze_148: "f32[72, 1]" = torch.ops.aten.unsqueeze.default(arg94_1, -1);  arg94_1 = None
        unsqueeze_149: "f32[72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_148, -1);  unsqueeze_148 = None
        mul_37: "f32[1, 72, 28, 28]" = torch.ops.aten.mul.Tensor(mul_36, unsqueeze_149);  mul_36 = unsqueeze_149 = None
        unsqueeze_150: "f32[72, 1]" = torch.ops.aten.unsqueeze.default(arg95_1, -1);  arg95_1 = None
        unsqueeze_151: "f32[72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_150, -1);  unsqueeze_150 = None
        add_40: "f32[1, 72, 28, 28]" = torch.ops.aten.add.Tensor(mul_37, unsqueeze_151);  mul_37 = unsqueeze_151 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:79 in forward, code: x_se = x.mean((2, 3), keepdim=True)
        mean: "f32[1, 72, 1, 1]" = torch.ops.aten.mean.dim(add_40, [2, 3], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view: "f32[1, 72]" = torch.ops.aten.view.default(mean, [1, 72]);  mean = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_152: "f32[1, 1, 72]" = torch.ops.aten.unsqueeze.default(view, 1);  view = None
        view_1: "f32[20, 72]" = torch.ops.aten.view.default(arg96_1, [20, 72]);  arg96_1 = None
        mul_38: "f32[1, 20, 72]" = torch.ops.aten.mul.Tensor(unsqueeze_152, view_1);  unsqueeze_152 = view_1 = None
        sum_1: "f32[1, 20]" = torch.ops.aten.sum.dim_IntList(mul_38, [-1]);  mul_38 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_41: "f32[1, 20]" = torch.ops.aten.add.Tensor(sum_1, arg97_1);  sum_1 = arg97_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_153: "f32[1, 20, 1]" = torch.ops.aten.unsqueeze.default(add_41, 2);  add_41 = None
        unsqueeze_154: "f32[1, 20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_153, 3);  unsqueeze_153 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:81 in forward, code: x_se = self.act1(x_se)
        relu_9: "f32[1, 20, 1, 1]" = torch.ops.aten.relu.default(unsqueeze_154);  unsqueeze_154 = None
        squeeze: "f32[1, 20, 1]" = torch.ops.aten.squeeze.dim(relu_9, 3);  relu_9 = None
        squeeze_1: "f32[1, 20]" = torch.ops.aten.squeeze.dim(squeeze, 2);  squeeze = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        view_4: "f32[72, 20]" = torch.ops.aten.view.default(arg98_1, [72, 20]);  arg98_1 = None
        unsqueeze_161: "f32[1, 20, 1]" = torch.ops.aten.unsqueeze.default(squeeze_1, 2);  squeeze_1 = None
        unsqueeze_162: "f32[1, 20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_161, 3);  unsqueeze_161 = None
        view_5: "f32[1, 20]" = torch.ops.aten.view.default(unsqueeze_162, [1, 20]);  unsqueeze_162 = None
        unsqueeze_163: "f32[1, 1, 20]" = torch.ops.aten.unsqueeze.default(view_5, 1);  view_5 = None
        mul_39: "f32[1, 72, 20]" = torch.ops.aten.mul.Tensor(unsqueeze_163, view_4);  unsqueeze_163 = view_4 = None
        sum_2: "f32[1, 72]" = torch.ops.aten.sum.dim_IntList(mul_39, [-1]);  mul_39 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_42: "f32[1, 72]" = torch.ops.aten.add.Tensor(sum_2, arg99_1);  sum_2 = arg99_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_164: "f32[1, 72, 1]" = torch.ops.aten.unsqueeze.default(add_42, 2);  add_42 = None
        unsqueeze_165: "f32[1, 72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_164, 3);  unsqueeze_164 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:83 in forward, code: return x * self.gate(x_se)
        add_43: "f32[1, 72, 1, 1]" = torch.ops.aten.add.Tensor(unsqueeze_165, 3);  unsqueeze_165 = None
        clamp_min: "f32[1, 72, 1, 1]" = torch.ops.aten.clamp_min.default(add_43, 0);  add_43 = None
        clamp_max: "f32[1, 72, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min, 6);  clamp_min = None
        div: "f32[1, 72, 1, 1]" = torch.ops.aten.div.Tensor(clamp_max, 6);  clamp_max = None
        mul_40: "f32[1, 72, 28, 28]" = torch.ops.aten.mul.Tensor(add_40, div);  add_40 = div = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:72 in forward, code: x1 = self.primary_conv(x)
        convolution_19: "f32[1, 20, 28, 28]" = torch.ops.aten.convolution.default(mul_40, arg100_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_40 = arg100_1 = None
        add_44: "f32[20]" = torch.ops.aten.add.Tensor(arg102_1, 1e-05);  arg102_1 = None
        rsqrt_19: "f32[20]" = torch.ops.aten.rsqrt.default(add_44);  add_44 = None
        unsqueeze_166: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg101_1, -1);  arg101_1 = None
        unsqueeze_167: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_166, -1);  unsqueeze_166 = None
        unsqueeze_168: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_19, -1);  rsqrt_19 = None
        unsqueeze_169: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_168, -1);  unsqueeze_168 = None
        sub_19: "f32[1, 20, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_19, unsqueeze_167);  convolution_19 = unsqueeze_167 = None
        mul_41: "f32[1, 20, 28, 28]" = torch.ops.aten.mul.Tensor(sub_19, unsqueeze_169);  sub_19 = unsqueeze_169 = None
        unsqueeze_170: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg103_1, -1);  arg103_1 = None
        unsqueeze_171: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_170, -1);  unsqueeze_170 = None
        mul_42: "f32[1, 20, 28, 28]" = torch.ops.aten.mul.Tensor(mul_41, unsqueeze_171);  mul_41 = unsqueeze_171 = None
        unsqueeze_172: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg104_1, -1);  arg104_1 = None
        unsqueeze_173: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_172, -1);  unsqueeze_172 = None
        add_45: "f32[1, 20, 28, 28]" = torch.ops.aten.add.Tensor(mul_42, unsqueeze_173);  mul_42 = unsqueeze_173 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:73 in forward, code: x2 = self.cheap_operation(x1)
        convolution_20: "f32[1, 20, 28, 28]" = torch.ops.aten.convolution.default(add_45, arg105_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 20);  arg105_1 = None
        add_46: "f32[20]" = torch.ops.aten.add.Tensor(arg107_1, 1e-05);  arg107_1 = None
        rsqrt_20: "f32[20]" = torch.ops.aten.rsqrt.default(add_46);  add_46 = None
        unsqueeze_174: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg106_1, -1);  arg106_1 = None
        unsqueeze_175: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_174, -1);  unsqueeze_174 = None
        unsqueeze_176: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_20, -1);  rsqrt_20 = None
        unsqueeze_177: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_176, -1);  unsqueeze_176 = None
        sub_20: "f32[1, 20, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_20, unsqueeze_175);  convolution_20 = unsqueeze_175 = None
        mul_43: "f32[1, 20, 28, 28]" = torch.ops.aten.mul.Tensor(sub_20, unsqueeze_177);  sub_20 = unsqueeze_177 = None
        unsqueeze_178: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg108_1, -1);  arg108_1 = None
        unsqueeze_179: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_178, -1);  unsqueeze_178 = None
        mul_44: "f32[1, 20, 28, 28]" = torch.ops.aten.mul.Tensor(mul_43, unsqueeze_179);  mul_43 = unsqueeze_179 = None
        unsqueeze_180: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg109_1, -1);  arg109_1 = None
        unsqueeze_181: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_180, -1);  unsqueeze_180 = None
        add_47: "f32[1, 20, 28, 28]" = torch.ops.aten.add.Tensor(mul_44, unsqueeze_181);  mul_44 = unsqueeze_181 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:74 in forward, code: out = torch.cat([x1, x2], dim=1)
        cat_7: "f32[1, 40, 28, 28]" = torch.ops.aten.cat.default([add_45, add_47], 1);  add_45 = add_47 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:449 in forward, code: x += self.shortcut(shortcut)
        convolution_21: "f32[1, 24, 28, 28]" = torch.ops.aten.convolution.default(add_34, arg110_1, None, [2, 2], [2, 2], [1, 1], False, [0, 0], 24);  add_34 = arg110_1 = None
        add_48: "f32[24]" = torch.ops.aten.add.Tensor(arg112_1, 1e-05);  arg112_1 = None
        rsqrt_21: "f32[24]" = torch.ops.aten.rsqrt.default(add_48);  add_48 = None
        unsqueeze_182: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg111_1, -1);  arg111_1 = None
        unsqueeze_183: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_182, -1);  unsqueeze_182 = None
        unsqueeze_184: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_21, -1);  rsqrt_21 = None
        unsqueeze_185: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_184, -1);  unsqueeze_184 = None
        sub_21: "f32[1, 24, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_21, unsqueeze_183);  convolution_21 = unsqueeze_183 = None
        mul_45: "f32[1, 24, 28, 28]" = torch.ops.aten.mul.Tensor(sub_21, unsqueeze_185);  sub_21 = unsqueeze_185 = None
        unsqueeze_186: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg113_1, -1);  arg113_1 = None
        unsqueeze_187: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_186, -1);  unsqueeze_186 = None
        mul_46: "f32[1, 24, 28, 28]" = torch.ops.aten.mul.Tensor(mul_45, unsqueeze_187);  mul_45 = unsqueeze_187 = None
        unsqueeze_188: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg114_1, -1);  arg114_1 = None
        unsqueeze_189: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_188, -1);  unsqueeze_188 = None
        add_49: "f32[1, 24, 28, 28]" = torch.ops.aten.add.Tensor(mul_46, unsqueeze_189);  mul_46 = unsqueeze_189 = None
        convolution_22: "f32[1, 40, 28, 28]" = torch.ops.aten.convolution.default(add_49, arg115_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_49 = arg115_1 = None
        add_50: "f32[40]" = torch.ops.aten.add.Tensor(arg117_1, 1e-05);  arg117_1 = None
        rsqrt_22: "f32[40]" = torch.ops.aten.rsqrt.default(add_50);  add_50 = None
        unsqueeze_190: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg116_1, -1);  arg116_1 = None
        unsqueeze_191: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_190, -1);  unsqueeze_190 = None
        unsqueeze_192: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_22, -1);  rsqrt_22 = None
        unsqueeze_193: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_192, -1);  unsqueeze_192 = None
        sub_22: "f32[1, 40, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_22, unsqueeze_191);  convolution_22 = unsqueeze_191 = None
        mul_47: "f32[1, 40, 28, 28]" = torch.ops.aten.mul.Tensor(sub_22, unsqueeze_193);  sub_22 = unsqueeze_193 = None
        unsqueeze_194: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg118_1, -1);  arg118_1 = None
        unsqueeze_195: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_194, -1);  unsqueeze_194 = None
        mul_48: "f32[1, 40, 28, 28]" = torch.ops.aten.mul.Tensor(mul_47, unsqueeze_195);  mul_47 = unsqueeze_195 = None
        unsqueeze_196: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg119_1, -1);  arg119_1 = None
        unsqueeze_197: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_196, -1);  unsqueeze_196 = None
        add_51: "f32[1, 40, 28, 28]" = torch.ops.aten.add.Tensor(mul_48, unsqueeze_197);  mul_48 = unsqueeze_197 = None
        add_52: "f32[1, 40, 28, 28]" = torch.ops.aten.add.Tensor(cat_7, add_51);  cat_7 = add_51 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:72 in forward, code: x1 = self.primary_conv(x)
        convolution_23: "f32[1, 60, 28, 28]" = torch.ops.aten.convolution.default(add_52, arg120_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg120_1 = None
        add_53: "f32[60]" = torch.ops.aten.add.Tensor(arg122_1, 1e-05);  arg122_1 = None
        rsqrt_23: "f32[60]" = torch.ops.aten.rsqrt.default(add_53);  add_53 = None
        unsqueeze_198: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(arg121_1, -1);  arg121_1 = None
        unsqueeze_199: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_198, -1);  unsqueeze_198 = None
        unsqueeze_200: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_23, -1);  rsqrt_23 = None
        unsqueeze_201: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_200, -1);  unsqueeze_200 = None
        sub_23: "f32[1, 60, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_23, unsqueeze_199);  convolution_23 = unsqueeze_199 = None
        mul_49: "f32[1, 60, 28, 28]" = torch.ops.aten.mul.Tensor(sub_23, unsqueeze_201);  sub_23 = unsqueeze_201 = None
        unsqueeze_202: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(arg123_1, -1);  arg123_1 = None
        unsqueeze_203: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_202, -1);  unsqueeze_202 = None
        mul_50: "f32[1, 60, 28, 28]" = torch.ops.aten.mul.Tensor(mul_49, unsqueeze_203);  mul_49 = unsqueeze_203 = None
        unsqueeze_204: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(arg124_1, -1);  arg124_1 = None
        unsqueeze_205: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_204, -1);  unsqueeze_204 = None
        add_54: "f32[1, 60, 28, 28]" = torch.ops.aten.add.Tensor(mul_50, unsqueeze_205);  mul_50 = unsqueeze_205 = None
        relu_10: "f32[1, 60, 28, 28]" = torch.ops.aten.relu.default(add_54);  add_54 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:73 in forward, code: x2 = self.cheap_operation(x1)
        convolution_24: "f32[1, 60, 28, 28]" = torch.ops.aten.convolution.default(relu_10, arg125_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 60);  arg125_1 = None
        add_55: "f32[60]" = torch.ops.aten.add.Tensor(arg127_1, 1e-05);  arg127_1 = None
        rsqrt_24: "f32[60]" = torch.ops.aten.rsqrt.default(add_55);  add_55 = None
        unsqueeze_206: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(arg126_1, -1);  arg126_1 = None
        unsqueeze_207: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_206, -1);  unsqueeze_206 = None
        unsqueeze_208: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_24, -1);  rsqrt_24 = None
        unsqueeze_209: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_208, -1);  unsqueeze_208 = None
        sub_24: "f32[1, 60, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_24, unsqueeze_207);  convolution_24 = unsqueeze_207 = None
        mul_51: "f32[1, 60, 28, 28]" = torch.ops.aten.mul.Tensor(sub_24, unsqueeze_209);  sub_24 = unsqueeze_209 = None
        unsqueeze_210: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(arg128_1, -1);  arg128_1 = None
        unsqueeze_211: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_210, -1);  unsqueeze_210 = None
        mul_52: "f32[1, 60, 28, 28]" = torch.ops.aten.mul.Tensor(mul_51, unsqueeze_211);  mul_51 = unsqueeze_211 = None
        unsqueeze_212: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(arg129_1, -1);  arg129_1 = None
        unsqueeze_213: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_212, -1);  unsqueeze_212 = None
        add_56: "f32[1, 60, 28, 28]" = torch.ops.aten.add.Tensor(mul_52, unsqueeze_213);  mul_52 = unsqueeze_213 = None
        relu_11: "f32[1, 60, 28, 28]" = torch.ops.aten.relu.default(add_56);  add_56 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:74 in forward, code: out = torch.cat([x1, x2], dim=1)
        cat_8: "f32[1, 120, 28, 28]" = torch.ops.aten.cat.default([relu_10, relu_11], 1);  relu_10 = relu_11 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:79 in forward, code: x_se = x.mean((2, 3), keepdim=True)
        mean_1: "f32[1, 120, 1, 1]" = torch.ops.aten.mean.dim(cat_8, [2, 3], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_6: "f32[1, 120]" = torch.ops.aten.view.default(mean_1, [1, 120]);  mean_1 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_214: "f32[1, 1, 120]" = torch.ops.aten.unsqueeze.default(view_6, 1);  view_6 = None
        view_7: "f32[32, 120]" = torch.ops.aten.view.default(arg130_1, [32, 120]);  arg130_1 = None
        mul_53: "f32[1, 32, 120]" = torch.ops.aten.mul.Tensor(unsqueeze_214, view_7);  unsqueeze_214 = view_7 = None
        sum_3: "f32[1, 32]" = torch.ops.aten.sum.dim_IntList(mul_53, [-1]);  mul_53 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_57: "f32[1, 32]" = torch.ops.aten.add.Tensor(sum_3, arg131_1);  sum_3 = arg131_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_215: "f32[1, 32, 1]" = torch.ops.aten.unsqueeze.default(add_57, 2);  add_57 = None
        unsqueeze_216: "f32[1, 32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_215, 3);  unsqueeze_215 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:81 in forward, code: x_se = self.act1(x_se)
        relu_12: "f32[1, 32, 1, 1]" = torch.ops.aten.relu.default(unsqueeze_216);  unsqueeze_216 = None
        squeeze_2: "f32[1, 32, 1]" = torch.ops.aten.squeeze.dim(relu_12, 3);  relu_12 = None
        squeeze_3: "f32[1, 32]" = torch.ops.aten.squeeze.dim(squeeze_2, 2);  squeeze_2 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        view_10: "f32[120, 32]" = torch.ops.aten.view.default(arg132_1, [120, 32]);  arg132_1 = None
        unsqueeze_223: "f32[1, 32, 1]" = torch.ops.aten.unsqueeze.default(squeeze_3, 2);  squeeze_3 = None
        unsqueeze_224: "f32[1, 32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_223, 3);  unsqueeze_223 = None
        view_11: "f32[1, 32]" = torch.ops.aten.view.default(unsqueeze_224, [1, 32]);  unsqueeze_224 = None
        unsqueeze_225: "f32[1, 1, 32]" = torch.ops.aten.unsqueeze.default(view_11, 1);  view_11 = None
        mul_54: "f32[1, 120, 32]" = torch.ops.aten.mul.Tensor(unsqueeze_225, view_10);  unsqueeze_225 = view_10 = None
        sum_4: "f32[1, 120]" = torch.ops.aten.sum.dim_IntList(mul_54, [-1]);  mul_54 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_58: "f32[1, 120]" = torch.ops.aten.add.Tensor(sum_4, arg133_1);  sum_4 = arg133_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_226: "f32[1, 120, 1]" = torch.ops.aten.unsqueeze.default(add_58, 2);  add_58 = None
        unsqueeze_227: "f32[1, 120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_226, 3);  unsqueeze_226 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:83 in forward, code: return x * self.gate(x_se)
        add_59: "f32[1, 120, 1, 1]" = torch.ops.aten.add.Tensor(unsqueeze_227, 3);  unsqueeze_227 = None
        clamp_min_1: "f32[1, 120, 1, 1]" = torch.ops.aten.clamp_min.default(add_59, 0);  add_59 = None
        clamp_max_1: "f32[1, 120, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_1, 6);  clamp_min_1 = None
        div_1: "f32[1, 120, 1, 1]" = torch.ops.aten.div.Tensor(clamp_max_1, 6);  clamp_max_1 = None
        mul_55: "f32[1, 120, 28, 28]" = torch.ops.aten.mul.Tensor(cat_8, div_1);  cat_8 = div_1 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:72 in forward, code: x1 = self.primary_conv(x)
        convolution_25: "f32[1, 20, 28, 28]" = torch.ops.aten.convolution.default(mul_55, arg134_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_55 = arg134_1 = None
        add_60: "f32[20]" = torch.ops.aten.add.Tensor(arg136_1, 1e-05);  arg136_1 = None
        rsqrt_25: "f32[20]" = torch.ops.aten.rsqrt.default(add_60);  add_60 = None
        unsqueeze_228: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg135_1, -1);  arg135_1 = None
        unsqueeze_229: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_228, -1);  unsqueeze_228 = None
        unsqueeze_230: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_25, -1);  rsqrt_25 = None
        unsqueeze_231: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_230, -1);  unsqueeze_230 = None
        sub_25: "f32[1, 20, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_25, unsqueeze_229);  convolution_25 = unsqueeze_229 = None
        mul_56: "f32[1, 20, 28, 28]" = torch.ops.aten.mul.Tensor(sub_25, unsqueeze_231);  sub_25 = unsqueeze_231 = None
        unsqueeze_232: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg137_1, -1);  arg137_1 = None
        unsqueeze_233: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_232, -1);  unsqueeze_232 = None
        mul_57: "f32[1, 20, 28, 28]" = torch.ops.aten.mul.Tensor(mul_56, unsqueeze_233);  mul_56 = unsqueeze_233 = None
        unsqueeze_234: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg138_1, -1);  arg138_1 = None
        unsqueeze_235: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_234, -1);  unsqueeze_234 = None
        add_61: "f32[1, 20, 28, 28]" = torch.ops.aten.add.Tensor(mul_57, unsqueeze_235);  mul_57 = unsqueeze_235 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:73 in forward, code: x2 = self.cheap_operation(x1)
        convolution_26: "f32[1, 20, 28, 28]" = torch.ops.aten.convolution.default(add_61, arg139_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 20);  arg139_1 = None
        add_62: "f32[20]" = torch.ops.aten.add.Tensor(arg141_1, 1e-05);  arg141_1 = None
        rsqrt_26: "f32[20]" = torch.ops.aten.rsqrt.default(add_62);  add_62 = None
        unsqueeze_236: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg140_1, -1);  arg140_1 = None
        unsqueeze_237: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_236, -1);  unsqueeze_236 = None
        unsqueeze_238: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_26, -1);  rsqrt_26 = None
        unsqueeze_239: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_238, -1);  unsqueeze_238 = None
        sub_26: "f32[1, 20, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_26, unsqueeze_237);  convolution_26 = unsqueeze_237 = None
        mul_58: "f32[1, 20, 28, 28]" = torch.ops.aten.mul.Tensor(sub_26, unsqueeze_239);  sub_26 = unsqueeze_239 = None
        unsqueeze_240: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg142_1, -1);  arg142_1 = None
        unsqueeze_241: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_240, -1);  unsqueeze_240 = None
        mul_59: "f32[1, 20, 28, 28]" = torch.ops.aten.mul.Tensor(mul_58, unsqueeze_241);  mul_58 = unsqueeze_241 = None
        unsqueeze_242: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg143_1, -1);  arg143_1 = None
        unsqueeze_243: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_242, -1);  unsqueeze_242 = None
        add_63: "f32[1, 20, 28, 28]" = torch.ops.aten.add.Tensor(mul_59, unsqueeze_243);  mul_59 = unsqueeze_243 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:74 in forward, code: out = torch.cat([x1, x2], dim=1)
        cat_9: "f32[1, 40, 28, 28]" = torch.ops.aten.cat.default([add_61, add_63], 1);  add_61 = add_63 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:449 in forward, code: x += self.shortcut(shortcut)
        add_64: "f32[1, 40, 28, 28]" = torch.ops.aten.add.Tensor(cat_9, add_52);  cat_9 = add_52 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:72 in forward, code: x1 = self.primary_conv(x)
        convolution_27: "f32[1, 120, 28, 28]" = torch.ops.aten.convolution.default(add_64, arg144_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg144_1 = None
        add_65: "f32[120]" = torch.ops.aten.add.Tensor(arg146_1, 1e-05);  arg146_1 = None
        rsqrt_27: "f32[120]" = torch.ops.aten.rsqrt.default(add_65);  add_65 = None
        unsqueeze_244: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(arg145_1, -1);  arg145_1 = None
        unsqueeze_245: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_244, -1);  unsqueeze_244 = None
        unsqueeze_246: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_27, -1);  rsqrt_27 = None
        unsqueeze_247: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_246, -1);  unsqueeze_246 = None
        sub_27: "f32[1, 120, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_27, unsqueeze_245);  convolution_27 = unsqueeze_245 = None
        mul_60: "f32[1, 120, 28, 28]" = torch.ops.aten.mul.Tensor(sub_27, unsqueeze_247);  sub_27 = unsqueeze_247 = None
        unsqueeze_248: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(arg147_1, -1);  arg147_1 = None
        unsqueeze_249: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_248, -1);  unsqueeze_248 = None
        mul_61: "f32[1, 120, 28, 28]" = torch.ops.aten.mul.Tensor(mul_60, unsqueeze_249);  mul_60 = unsqueeze_249 = None
        unsqueeze_250: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(arg148_1, -1);  arg148_1 = None
        unsqueeze_251: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_250, -1);  unsqueeze_250 = None
        add_66: "f32[1, 120, 28, 28]" = torch.ops.aten.add.Tensor(mul_61, unsqueeze_251);  mul_61 = unsqueeze_251 = None
        relu_13: "f32[1, 120, 28, 28]" = torch.ops.aten.relu.default(add_66);  add_66 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:73 in forward, code: x2 = self.cheap_operation(x1)
        convolution_28: "f32[1, 120, 28, 28]" = torch.ops.aten.convolution.default(relu_13, arg149_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 120);  arg149_1 = None
        add_67: "f32[120]" = torch.ops.aten.add.Tensor(arg151_1, 1e-05);  arg151_1 = None
        rsqrt_28: "f32[120]" = torch.ops.aten.rsqrt.default(add_67);  add_67 = None
        unsqueeze_252: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(arg150_1, -1);  arg150_1 = None
        unsqueeze_253: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_252, -1);  unsqueeze_252 = None
        unsqueeze_254: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_28, -1);  rsqrt_28 = None
        unsqueeze_255: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_254, -1);  unsqueeze_254 = None
        sub_28: "f32[1, 120, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_28, unsqueeze_253);  convolution_28 = unsqueeze_253 = None
        mul_62: "f32[1, 120, 28, 28]" = torch.ops.aten.mul.Tensor(sub_28, unsqueeze_255);  sub_28 = unsqueeze_255 = None
        unsqueeze_256: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(arg152_1, -1);  arg152_1 = None
        unsqueeze_257: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_256, -1);  unsqueeze_256 = None
        mul_63: "f32[1, 120, 28, 28]" = torch.ops.aten.mul.Tensor(mul_62, unsqueeze_257);  mul_62 = unsqueeze_257 = None
        unsqueeze_258: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(arg153_1, -1);  arg153_1 = None
        unsqueeze_259: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_258, -1);  unsqueeze_258 = None
        add_68: "f32[1, 120, 28, 28]" = torch.ops.aten.add.Tensor(mul_63, unsqueeze_259);  mul_63 = unsqueeze_259 = None
        relu_14: "f32[1, 120, 28, 28]" = torch.ops.aten.relu.default(add_68);  add_68 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:74 in forward, code: out = torch.cat([x1, x2], dim=1)
        cat_10: "f32[1, 240, 28, 28]" = torch.ops.aten.cat.default([relu_13, relu_14], 1);  relu_13 = relu_14 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:439 in forward, code: x = self.conv_dw(x)
        convolution_29: "f32[1, 240, 14, 14]" = torch.ops.aten.convolution.default(cat_10, arg154_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 240);  cat_10 = arg154_1 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:440 in forward, code: x = self.bn_dw(x)
        add_69: "f32[240]" = torch.ops.aten.add.Tensor(arg156_1, 1e-05);  arg156_1 = None
        rsqrt_29: "f32[240]" = torch.ops.aten.rsqrt.default(add_69);  add_69 = None
        unsqueeze_260: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg155_1, -1);  arg155_1 = None
        unsqueeze_261: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_260, -1);  unsqueeze_260 = None
        unsqueeze_262: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_29, -1);  rsqrt_29 = None
        unsqueeze_263: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_262, -1);  unsqueeze_262 = None
        sub_29: "f32[1, 240, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_29, unsqueeze_261);  convolution_29 = unsqueeze_261 = None
        mul_64: "f32[1, 240, 14, 14]" = torch.ops.aten.mul.Tensor(sub_29, unsqueeze_263);  sub_29 = unsqueeze_263 = None
        unsqueeze_264: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg157_1, -1);  arg157_1 = None
        unsqueeze_265: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_264, -1);  unsqueeze_264 = None
        mul_65: "f32[1, 240, 14, 14]" = torch.ops.aten.mul.Tensor(mul_64, unsqueeze_265);  mul_64 = unsqueeze_265 = None
        unsqueeze_266: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg158_1, -1);  arg158_1 = None
        unsqueeze_267: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_266, -1);  unsqueeze_266 = None
        add_70: "f32[1, 240, 14, 14]" = torch.ops.aten.add.Tensor(mul_65, unsqueeze_267);  mul_65 = unsqueeze_267 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:72 in forward, code: x1 = self.primary_conv(x)
        convolution_30: "f32[1, 40, 14, 14]" = torch.ops.aten.convolution.default(add_70, arg159_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_70 = arg159_1 = None
        add_71: "f32[40]" = torch.ops.aten.add.Tensor(arg161_1, 1e-05);  arg161_1 = None
        rsqrt_30: "f32[40]" = torch.ops.aten.rsqrt.default(add_71);  add_71 = None
        unsqueeze_268: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg160_1, -1);  arg160_1 = None
        unsqueeze_269: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_268, -1);  unsqueeze_268 = None
        unsqueeze_270: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_30, -1);  rsqrt_30 = None
        unsqueeze_271: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_270, -1);  unsqueeze_270 = None
        sub_30: "f32[1, 40, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_30, unsqueeze_269);  convolution_30 = unsqueeze_269 = None
        mul_66: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(sub_30, unsqueeze_271);  sub_30 = unsqueeze_271 = None
        unsqueeze_272: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg162_1, -1);  arg162_1 = None
        unsqueeze_273: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_272, -1);  unsqueeze_272 = None
        mul_67: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(mul_66, unsqueeze_273);  mul_66 = unsqueeze_273 = None
        unsqueeze_274: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg163_1, -1);  arg163_1 = None
        unsqueeze_275: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_274, -1);  unsqueeze_274 = None
        add_72: "f32[1, 40, 14, 14]" = torch.ops.aten.add.Tensor(mul_67, unsqueeze_275);  mul_67 = unsqueeze_275 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:73 in forward, code: x2 = self.cheap_operation(x1)
        convolution_31: "f32[1, 40, 14, 14]" = torch.ops.aten.convolution.default(add_72, arg164_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 40);  arg164_1 = None
        add_73: "f32[40]" = torch.ops.aten.add.Tensor(arg166_1, 1e-05);  arg166_1 = None
        rsqrt_31: "f32[40]" = torch.ops.aten.rsqrt.default(add_73);  add_73 = None
        unsqueeze_276: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg165_1, -1);  arg165_1 = None
        unsqueeze_277: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_276, -1);  unsqueeze_276 = None
        unsqueeze_278: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_31, -1);  rsqrt_31 = None
        unsqueeze_279: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_278, -1);  unsqueeze_278 = None
        sub_31: "f32[1, 40, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_31, unsqueeze_277);  convolution_31 = unsqueeze_277 = None
        mul_68: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(sub_31, unsqueeze_279);  sub_31 = unsqueeze_279 = None
        unsqueeze_280: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg167_1, -1);  arg167_1 = None
        unsqueeze_281: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_280, -1);  unsqueeze_280 = None
        mul_69: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(mul_68, unsqueeze_281);  mul_68 = unsqueeze_281 = None
        unsqueeze_282: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg168_1, -1);  arg168_1 = None
        unsqueeze_283: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_282, -1);  unsqueeze_282 = None
        add_74: "f32[1, 40, 14, 14]" = torch.ops.aten.add.Tensor(mul_69, unsqueeze_283);  mul_69 = unsqueeze_283 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:74 in forward, code: out = torch.cat([x1, x2], dim=1)
        cat_11: "f32[1, 80, 14, 14]" = torch.ops.aten.cat.default([add_72, add_74], 1);  add_72 = add_74 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:449 in forward, code: x += self.shortcut(shortcut)
        convolution_32: "f32[1, 40, 14, 14]" = torch.ops.aten.convolution.default(add_64, arg169_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 40);  add_64 = arg169_1 = None
        add_75: "f32[40]" = torch.ops.aten.add.Tensor(arg171_1, 1e-05);  arg171_1 = None
        rsqrt_32: "f32[40]" = torch.ops.aten.rsqrt.default(add_75);  add_75 = None
        unsqueeze_284: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg170_1, -1);  arg170_1 = None
        unsqueeze_285: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_284, -1);  unsqueeze_284 = None
        unsqueeze_286: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_32, -1);  rsqrt_32 = None
        unsqueeze_287: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_286, -1);  unsqueeze_286 = None
        sub_32: "f32[1, 40, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_32, unsqueeze_285);  convolution_32 = unsqueeze_285 = None
        mul_70: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(sub_32, unsqueeze_287);  sub_32 = unsqueeze_287 = None
        unsqueeze_288: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg172_1, -1);  arg172_1 = None
        unsqueeze_289: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_288, -1);  unsqueeze_288 = None
        mul_71: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(mul_70, unsqueeze_289);  mul_70 = unsqueeze_289 = None
        unsqueeze_290: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg173_1, -1);  arg173_1 = None
        unsqueeze_291: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_290, -1);  unsqueeze_290 = None
        add_76: "f32[1, 40, 14, 14]" = torch.ops.aten.add.Tensor(mul_71, unsqueeze_291);  mul_71 = unsqueeze_291 = None
        convolution_33: "f32[1, 80, 14, 14]" = torch.ops.aten.convolution.default(add_76, arg174_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_76 = arg174_1 = None
        add_77: "f32[80]" = torch.ops.aten.add.Tensor(arg176_1, 1e-05);  arg176_1 = None
        rsqrt_33: "f32[80]" = torch.ops.aten.rsqrt.default(add_77);  add_77 = None
        unsqueeze_292: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg175_1, -1);  arg175_1 = None
        unsqueeze_293: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_292, -1);  unsqueeze_292 = None
        unsqueeze_294: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_33, -1);  rsqrt_33 = None
        unsqueeze_295: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_294, -1);  unsqueeze_294 = None
        sub_33: "f32[1, 80, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_33, unsqueeze_293);  convolution_33 = unsqueeze_293 = None
        mul_72: "f32[1, 80, 14, 14]" = torch.ops.aten.mul.Tensor(sub_33, unsqueeze_295);  sub_33 = unsqueeze_295 = None
        unsqueeze_296: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg177_1, -1);  arg177_1 = None
        unsqueeze_297: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_296, -1);  unsqueeze_296 = None
        mul_73: "f32[1, 80, 14, 14]" = torch.ops.aten.mul.Tensor(mul_72, unsqueeze_297);  mul_72 = unsqueeze_297 = None
        unsqueeze_298: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg178_1, -1);  arg178_1 = None
        unsqueeze_299: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_298, -1);  unsqueeze_298 = None
        add_78: "f32[1, 80, 14, 14]" = torch.ops.aten.add.Tensor(mul_73, unsqueeze_299);  mul_73 = unsqueeze_299 = None
        add_79: "f32[1, 80, 14, 14]" = torch.ops.aten.add.Tensor(cat_11, add_78);  cat_11 = add_78 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:72 in forward, code: x1 = self.primary_conv(x)
        convolution_34: "f32[1, 100, 14, 14]" = torch.ops.aten.convolution.default(add_79, arg179_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg179_1 = None
        add_80: "f32[100]" = torch.ops.aten.add.Tensor(arg181_1, 1e-05);  arg181_1 = None
        rsqrt_34: "f32[100]" = torch.ops.aten.rsqrt.default(add_80);  add_80 = None
        unsqueeze_300: "f32[100, 1]" = torch.ops.aten.unsqueeze.default(arg180_1, -1);  arg180_1 = None
        unsqueeze_301: "f32[100, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_300, -1);  unsqueeze_300 = None
        unsqueeze_302: "f32[100, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_34, -1);  rsqrt_34 = None
        unsqueeze_303: "f32[100, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_302, -1);  unsqueeze_302 = None
        sub_34: "f32[1, 100, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_34, unsqueeze_301);  convolution_34 = unsqueeze_301 = None
        mul_74: "f32[1, 100, 14, 14]" = torch.ops.aten.mul.Tensor(sub_34, unsqueeze_303);  sub_34 = unsqueeze_303 = None
        unsqueeze_304: "f32[100, 1]" = torch.ops.aten.unsqueeze.default(arg182_1, -1);  arg182_1 = None
        unsqueeze_305: "f32[100, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_304, -1);  unsqueeze_304 = None
        mul_75: "f32[1, 100, 14, 14]" = torch.ops.aten.mul.Tensor(mul_74, unsqueeze_305);  mul_74 = unsqueeze_305 = None
        unsqueeze_306: "f32[100, 1]" = torch.ops.aten.unsqueeze.default(arg183_1, -1);  arg183_1 = None
        unsqueeze_307: "f32[100, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_306, -1);  unsqueeze_306 = None
        add_81: "f32[1, 100, 14, 14]" = torch.ops.aten.add.Tensor(mul_75, unsqueeze_307);  mul_75 = unsqueeze_307 = None
        relu_15: "f32[1, 100, 14, 14]" = torch.ops.aten.relu.default(add_81);  add_81 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:73 in forward, code: x2 = self.cheap_operation(x1)
        convolution_35: "f32[1, 100, 14, 14]" = torch.ops.aten.convolution.default(relu_15, arg184_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 100);  arg184_1 = None
        add_82: "f32[100]" = torch.ops.aten.add.Tensor(arg186_1, 1e-05);  arg186_1 = None
        rsqrt_35: "f32[100]" = torch.ops.aten.rsqrt.default(add_82);  add_82 = None
        unsqueeze_308: "f32[100, 1]" = torch.ops.aten.unsqueeze.default(arg185_1, -1);  arg185_1 = None
        unsqueeze_309: "f32[100, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_308, -1);  unsqueeze_308 = None
        unsqueeze_310: "f32[100, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_35, -1);  rsqrt_35 = None
        unsqueeze_311: "f32[100, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_310, -1);  unsqueeze_310 = None
        sub_35: "f32[1, 100, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_35, unsqueeze_309);  convolution_35 = unsqueeze_309 = None
        mul_76: "f32[1, 100, 14, 14]" = torch.ops.aten.mul.Tensor(sub_35, unsqueeze_311);  sub_35 = unsqueeze_311 = None
        unsqueeze_312: "f32[100, 1]" = torch.ops.aten.unsqueeze.default(arg187_1, -1);  arg187_1 = None
        unsqueeze_313: "f32[100, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_312, -1);  unsqueeze_312 = None
        mul_77: "f32[1, 100, 14, 14]" = torch.ops.aten.mul.Tensor(mul_76, unsqueeze_313);  mul_76 = unsqueeze_313 = None
        unsqueeze_314: "f32[100, 1]" = torch.ops.aten.unsqueeze.default(arg188_1, -1);  arg188_1 = None
        unsqueeze_315: "f32[100, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_314, -1);  unsqueeze_314 = None
        add_83: "f32[1, 100, 14, 14]" = torch.ops.aten.add.Tensor(mul_77, unsqueeze_315);  mul_77 = unsqueeze_315 = None
        relu_16: "f32[1, 100, 14, 14]" = torch.ops.aten.relu.default(add_83);  add_83 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:74 in forward, code: out = torch.cat([x1, x2], dim=1)
        cat_12: "f32[1, 200, 14, 14]" = torch.ops.aten.cat.default([relu_15, relu_16], 1);  relu_15 = relu_16 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:72 in forward, code: x1 = self.primary_conv(x)
        convolution_36: "f32[1, 40, 14, 14]" = torch.ops.aten.convolution.default(cat_12, arg189_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  cat_12 = arg189_1 = None
        add_84: "f32[40]" = torch.ops.aten.add.Tensor(arg191_1, 1e-05);  arg191_1 = None
        rsqrt_36: "f32[40]" = torch.ops.aten.rsqrt.default(add_84);  add_84 = None
        unsqueeze_316: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg190_1, -1);  arg190_1 = None
        unsqueeze_317: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_316, -1);  unsqueeze_316 = None
        unsqueeze_318: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_36, -1);  rsqrt_36 = None
        unsqueeze_319: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_318, -1);  unsqueeze_318 = None
        sub_36: "f32[1, 40, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_36, unsqueeze_317);  convolution_36 = unsqueeze_317 = None
        mul_78: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(sub_36, unsqueeze_319);  sub_36 = unsqueeze_319 = None
        unsqueeze_320: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg192_1, -1);  arg192_1 = None
        unsqueeze_321: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_320, -1);  unsqueeze_320 = None
        mul_79: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(mul_78, unsqueeze_321);  mul_78 = unsqueeze_321 = None
        unsqueeze_322: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg193_1, -1);  arg193_1 = None
        unsqueeze_323: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_322, -1);  unsqueeze_322 = None
        add_85: "f32[1, 40, 14, 14]" = torch.ops.aten.add.Tensor(mul_79, unsqueeze_323);  mul_79 = unsqueeze_323 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:73 in forward, code: x2 = self.cheap_operation(x1)
        convolution_37: "f32[1, 40, 14, 14]" = torch.ops.aten.convolution.default(add_85, arg194_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 40);  arg194_1 = None
        add_86: "f32[40]" = torch.ops.aten.add.Tensor(arg196_1, 1e-05);  arg196_1 = None
        rsqrt_37: "f32[40]" = torch.ops.aten.rsqrt.default(add_86);  add_86 = None
        unsqueeze_324: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg195_1, -1);  arg195_1 = None
        unsqueeze_325: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_324, -1);  unsqueeze_324 = None
        unsqueeze_326: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_37, -1);  rsqrt_37 = None
        unsqueeze_327: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_326, -1);  unsqueeze_326 = None
        sub_37: "f32[1, 40, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_37, unsqueeze_325);  convolution_37 = unsqueeze_325 = None
        mul_80: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(sub_37, unsqueeze_327);  sub_37 = unsqueeze_327 = None
        unsqueeze_328: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg197_1, -1);  arg197_1 = None
        unsqueeze_329: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_328, -1);  unsqueeze_328 = None
        mul_81: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(mul_80, unsqueeze_329);  mul_80 = unsqueeze_329 = None
        unsqueeze_330: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg198_1, -1);  arg198_1 = None
        unsqueeze_331: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_330, -1);  unsqueeze_330 = None
        add_87: "f32[1, 40, 14, 14]" = torch.ops.aten.add.Tensor(mul_81, unsqueeze_331);  mul_81 = unsqueeze_331 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:74 in forward, code: out = torch.cat([x1, x2], dim=1)
        cat_13: "f32[1, 80, 14, 14]" = torch.ops.aten.cat.default([add_85, add_87], 1);  add_85 = add_87 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:449 in forward, code: x += self.shortcut(shortcut)
        add_88: "f32[1, 80, 14, 14]" = torch.ops.aten.add.Tensor(cat_13, add_79);  cat_13 = add_79 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:72 in forward, code: x1 = self.primary_conv(x)
        convolution_38: "f32[1, 92, 14, 14]" = torch.ops.aten.convolution.default(add_88, arg199_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg199_1 = None
        add_89: "f32[92]" = torch.ops.aten.add.Tensor(arg201_1, 1e-05);  arg201_1 = None
        rsqrt_38: "f32[92]" = torch.ops.aten.rsqrt.default(add_89);  add_89 = None
        unsqueeze_332: "f32[92, 1]" = torch.ops.aten.unsqueeze.default(arg200_1, -1);  arg200_1 = None
        unsqueeze_333: "f32[92, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_332, -1);  unsqueeze_332 = None
        unsqueeze_334: "f32[92, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_38, -1);  rsqrt_38 = None
        unsqueeze_335: "f32[92, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_334, -1);  unsqueeze_334 = None
        sub_38: "f32[1, 92, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_38, unsqueeze_333);  convolution_38 = unsqueeze_333 = None
        mul_82: "f32[1, 92, 14, 14]" = torch.ops.aten.mul.Tensor(sub_38, unsqueeze_335);  sub_38 = unsqueeze_335 = None
        unsqueeze_336: "f32[92, 1]" = torch.ops.aten.unsqueeze.default(arg202_1, -1);  arg202_1 = None
        unsqueeze_337: "f32[92, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_336, -1);  unsqueeze_336 = None
        mul_83: "f32[1, 92, 14, 14]" = torch.ops.aten.mul.Tensor(mul_82, unsqueeze_337);  mul_82 = unsqueeze_337 = None
        unsqueeze_338: "f32[92, 1]" = torch.ops.aten.unsqueeze.default(arg203_1, -1);  arg203_1 = None
        unsqueeze_339: "f32[92, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_338, -1);  unsqueeze_338 = None
        add_90: "f32[1, 92, 14, 14]" = torch.ops.aten.add.Tensor(mul_83, unsqueeze_339);  mul_83 = unsqueeze_339 = None
        relu_17: "f32[1, 92, 14, 14]" = torch.ops.aten.relu.default(add_90);  add_90 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:73 in forward, code: x2 = self.cheap_operation(x1)
        convolution_39: "f32[1, 92, 14, 14]" = torch.ops.aten.convolution.default(relu_17, arg204_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 92);  arg204_1 = None
        add_91: "f32[92]" = torch.ops.aten.add.Tensor(arg206_1, 1e-05);  arg206_1 = None
        rsqrt_39: "f32[92]" = torch.ops.aten.rsqrt.default(add_91);  add_91 = None
        unsqueeze_340: "f32[92, 1]" = torch.ops.aten.unsqueeze.default(arg205_1, -1);  arg205_1 = None
        unsqueeze_341: "f32[92, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_340, -1);  unsqueeze_340 = None
        unsqueeze_342: "f32[92, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_39, -1);  rsqrt_39 = None
        unsqueeze_343: "f32[92, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_342, -1);  unsqueeze_342 = None
        sub_39: "f32[1, 92, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_39, unsqueeze_341);  convolution_39 = unsqueeze_341 = None
        mul_84: "f32[1, 92, 14, 14]" = torch.ops.aten.mul.Tensor(sub_39, unsqueeze_343);  sub_39 = unsqueeze_343 = None
        unsqueeze_344: "f32[92, 1]" = torch.ops.aten.unsqueeze.default(arg207_1, -1);  arg207_1 = None
        unsqueeze_345: "f32[92, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_344, -1);  unsqueeze_344 = None
        mul_85: "f32[1, 92, 14, 14]" = torch.ops.aten.mul.Tensor(mul_84, unsqueeze_345);  mul_84 = unsqueeze_345 = None
        unsqueeze_346: "f32[92, 1]" = torch.ops.aten.unsqueeze.default(arg208_1, -1);  arg208_1 = None
        unsqueeze_347: "f32[92, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_346, -1);  unsqueeze_346 = None
        add_92: "f32[1, 92, 14, 14]" = torch.ops.aten.add.Tensor(mul_85, unsqueeze_347);  mul_85 = unsqueeze_347 = None
        relu_18: "f32[1, 92, 14, 14]" = torch.ops.aten.relu.default(add_92);  add_92 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:74 in forward, code: out = torch.cat([x1, x2], dim=1)
        cat_14: "f32[1, 184, 14, 14]" = torch.ops.aten.cat.default([relu_17, relu_18], 1);  relu_17 = relu_18 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:72 in forward, code: x1 = self.primary_conv(x)
        convolution_40: "f32[1, 40, 14, 14]" = torch.ops.aten.convolution.default(cat_14, arg209_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  cat_14 = arg209_1 = None
        add_93: "f32[40]" = torch.ops.aten.add.Tensor(arg211_1, 1e-05);  arg211_1 = None
        rsqrt_40: "f32[40]" = torch.ops.aten.rsqrt.default(add_93);  add_93 = None
        unsqueeze_348: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg210_1, -1);  arg210_1 = None
        unsqueeze_349: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_348, -1);  unsqueeze_348 = None
        unsqueeze_350: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_40, -1);  rsqrt_40 = None
        unsqueeze_351: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_350, -1);  unsqueeze_350 = None
        sub_40: "f32[1, 40, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_40, unsqueeze_349);  convolution_40 = unsqueeze_349 = None
        mul_86: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(sub_40, unsqueeze_351);  sub_40 = unsqueeze_351 = None
        unsqueeze_352: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg212_1, -1);  arg212_1 = None
        unsqueeze_353: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_352, -1);  unsqueeze_352 = None
        mul_87: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(mul_86, unsqueeze_353);  mul_86 = unsqueeze_353 = None
        unsqueeze_354: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg213_1, -1);  arg213_1 = None
        unsqueeze_355: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_354, -1);  unsqueeze_354 = None
        add_94: "f32[1, 40, 14, 14]" = torch.ops.aten.add.Tensor(mul_87, unsqueeze_355);  mul_87 = unsqueeze_355 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:73 in forward, code: x2 = self.cheap_operation(x1)
        convolution_41: "f32[1, 40, 14, 14]" = torch.ops.aten.convolution.default(add_94, arg214_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 40);  arg214_1 = None
        add_95: "f32[40]" = torch.ops.aten.add.Tensor(arg216_1, 1e-05);  arg216_1 = None
        rsqrt_41: "f32[40]" = torch.ops.aten.rsqrt.default(add_95);  add_95 = None
        unsqueeze_356: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg215_1, -1);  arg215_1 = None
        unsqueeze_357: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_356, -1);  unsqueeze_356 = None
        unsqueeze_358: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_41, -1);  rsqrt_41 = None
        unsqueeze_359: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_358, -1);  unsqueeze_358 = None
        sub_41: "f32[1, 40, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_41, unsqueeze_357);  convolution_41 = unsqueeze_357 = None
        mul_88: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(sub_41, unsqueeze_359);  sub_41 = unsqueeze_359 = None
        unsqueeze_360: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg217_1, -1);  arg217_1 = None
        unsqueeze_361: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_360, -1);  unsqueeze_360 = None
        mul_89: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(mul_88, unsqueeze_361);  mul_88 = unsqueeze_361 = None
        unsqueeze_362: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg218_1, -1);  arg218_1 = None
        unsqueeze_363: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_362, -1);  unsqueeze_362 = None
        add_96: "f32[1, 40, 14, 14]" = torch.ops.aten.add.Tensor(mul_89, unsqueeze_363);  mul_89 = unsqueeze_363 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:74 in forward, code: out = torch.cat([x1, x2], dim=1)
        cat_15: "f32[1, 80, 14, 14]" = torch.ops.aten.cat.default([add_94, add_96], 1);  add_94 = add_96 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:449 in forward, code: x += self.shortcut(shortcut)
        add_97: "f32[1, 80, 14, 14]" = torch.ops.aten.add.Tensor(cat_15, add_88);  cat_15 = add_88 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:72 in forward, code: x1 = self.primary_conv(x)
        convolution_42: "f32[1, 92, 14, 14]" = torch.ops.aten.convolution.default(add_97, arg219_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg219_1 = None
        add_98: "f32[92]" = torch.ops.aten.add.Tensor(arg221_1, 1e-05);  arg221_1 = None
        rsqrt_42: "f32[92]" = torch.ops.aten.rsqrt.default(add_98);  add_98 = None
        unsqueeze_364: "f32[92, 1]" = torch.ops.aten.unsqueeze.default(arg220_1, -1);  arg220_1 = None
        unsqueeze_365: "f32[92, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_364, -1);  unsqueeze_364 = None
        unsqueeze_366: "f32[92, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_42, -1);  rsqrt_42 = None
        unsqueeze_367: "f32[92, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_366, -1);  unsqueeze_366 = None
        sub_42: "f32[1, 92, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_42, unsqueeze_365);  convolution_42 = unsqueeze_365 = None
        mul_90: "f32[1, 92, 14, 14]" = torch.ops.aten.mul.Tensor(sub_42, unsqueeze_367);  sub_42 = unsqueeze_367 = None
        unsqueeze_368: "f32[92, 1]" = torch.ops.aten.unsqueeze.default(arg222_1, -1);  arg222_1 = None
        unsqueeze_369: "f32[92, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_368, -1);  unsqueeze_368 = None
        mul_91: "f32[1, 92, 14, 14]" = torch.ops.aten.mul.Tensor(mul_90, unsqueeze_369);  mul_90 = unsqueeze_369 = None
        unsqueeze_370: "f32[92, 1]" = torch.ops.aten.unsqueeze.default(arg223_1, -1);  arg223_1 = None
        unsqueeze_371: "f32[92, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_370, -1);  unsqueeze_370 = None
        add_99: "f32[1, 92, 14, 14]" = torch.ops.aten.add.Tensor(mul_91, unsqueeze_371);  mul_91 = unsqueeze_371 = None
        relu_19: "f32[1, 92, 14, 14]" = torch.ops.aten.relu.default(add_99);  add_99 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:73 in forward, code: x2 = self.cheap_operation(x1)
        convolution_43: "f32[1, 92, 14, 14]" = torch.ops.aten.convolution.default(relu_19, arg224_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 92);  arg224_1 = None
        add_100: "f32[92]" = torch.ops.aten.add.Tensor(arg226_1, 1e-05);  arg226_1 = None
        rsqrt_43: "f32[92]" = torch.ops.aten.rsqrt.default(add_100);  add_100 = None
        unsqueeze_372: "f32[92, 1]" = torch.ops.aten.unsqueeze.default(arg225_1, -1);  arg225_1 = None
        unsqueeze_373: "f32[92, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_372, -1);  unsqueeze_372 = None
        unsqueeze_374: "f32[92, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_43, -1);  rsqrt_43 = None
        unsqueeze_375: "f32[92, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_374, -1);  unsqueeze_374 = None
        sub_43: "f32[1, 92, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_43, unsqueeze_373);  convolution_43 = unsqueeze_373 = None
        mul_92: "f32[1, 92, 14, 14]" = torch.ops.aten.mul.Tensor(sub_43, unsqueeze_375);  sub_43 = unsqueeze_375 = None
        unsqueeze_376: "f32[92, 1]" = torch.ops.aten.unsqueeze.default(arg227_1, -1);  arg227_1 = None
        unsqueeze_377: "f32[92, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_376, -1);  unsqueeze_376 = None
        mul_93: "f32[1, 92, 14, 14]" = torch.ops.aten.mul.Tensor(mul_92, unsqueeze_377);  mul_92 = unsqueeze_377 = None
        unsqueeze_378: "f32[92, 1]" = torch.ops.aten.unsqueeze.default(arg228_1, -1);  arg228_1 = None
        unsqueeze_379: "f32[92, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_378, -1);  unsqueeze_378 = None
        add_101: "f32[1, 92, 14, 14]" = torch.ops.aten.add.Tensor(mul_93, unsqueeze_379);  mul_93 = unsqueeze_379 = None
        relu_20: "f32[1, 92, 14, 14]" = torch.ops.aten.relu.default(add_101);  add_101 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:74 in forward, code: out = torch.cat([x1, x2], dim=1)
        cat_16: "f32[1, 184, 14, 14]" = torch.ops.aten.cat.default([relu_19, relu_20], 1);  relu_19 = relu_20 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:72 in forward, code: x1 = self.primary_conv(x)
        convolution_44: "f32[1, 40, 14, 14]" = torch.ops.aten.convolution.default(cat_16, arg229_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  cat_16 = arg229_1 = None
        add_102: "f32[40]" = torch.ops.aten.add.Tensor(arg231_1, 1e-05);  arg231_1 = None
        rsqrt_44: "f32[40]" = torch.ops.aten.rsqrt.default(add_102);  add_102 = None
        unsqueeze_380: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg230_1, -1);  arg230_1 = None
        unsqueeze_381: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_380, -1);  unsqueeze_380 = None
        unsqueeze_382: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_44, -1);  rsqrt_44 = None
        unsqueeze_383: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_382, -1);  unsqueeze_382 = None
        sub_44: "f32[1, 40, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_44, unsqueeze_381);  convolution_44 = unsqueeze_381 = None
        mul_94: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(sub_44, unsqueeze_383);  sub_44 = unsqueeze_383 = None
        unsqueeze_384: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg232_1, -1);  arg232_1 = None
        unsqueeze_385: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_384, -1);  unsqueeze_384 = None
        mul_95: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(mul_94, unsqueeze_385);  mul_94 = unsqueeze_385 = None
        unsqueeze_386: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg233_1, -1);  arg233_1 = None
        unsqueeze_387: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_386, -1);  unsqueeze_386 = None
        add_103: "f32[1, 40, 14, 14]" = torch.ops.aten.add.Tensor(mul_95, unsqueeze_387);  mul_95 = unsqueeze_387 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:73 in forward, code: x2 = self.cheap_operation(x1)
        convolution_45: "f32[1, 40, 14, 14]" = torch.ops.aten.convolution.default(add_103, arg234_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 40);  arg234_1 = None
        add_104: "f32[40]" = torch.ops.aten.add.Tensor(arg236_1, 1e-05);  arg236_1 = None
        rsqrt_45: "f32[40]" = torch.ops.aten.rsqrt.default(add_104);  add_104 = None
        unsqueeze_388: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg235_1, -1);  arg235_1 = None
        unsqueeze_389: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_388, -1);  unsqueeze_388 = None
        unsqueeze_390: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_45, -1);  rsqrt_45 = None
        unsqueeze_391: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_390, -1);  unsqueeze_390 = None
        sub_45: "f32[1, 40, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_45, unsqueeze_389);  convolution_45 = unsqueeze_389 = None
        mul_96: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(sub_45, unsqueeze_391);  sub_45 = unsqueeze_391 = None
        unsqueeze_392: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg237_1, -1);  arg237_1 = None
        unsqueeze_393: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_392, -1);  unsqueeze_392 = None
        mul_97: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(mul_96, unsqueeze_393);  mul_96 = unsqueeze_393 = None
        unsqueeze_394: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg238_1, -1);  arg238_1 = None
        unsqueeze_395: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_394, -1);  unsqueeze_394 = None
        add_105: "f32[1, 40, 14, 14]" = torch.ops.aten.add.Tensor(mul_97, unsqueeze_395);  mul_97 = unsqueeze_395 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:74 in forward, code: out = torch.cat([x1, x2], dim=1)
        cat_17: "f32[1, 80, 14, 14]" = torch.ops.aten.cat.default([add_103, add_105], 1);  add_103 = add_105 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:449 in forward, code: x += self.shortcut(shortcut)
        add_106: "f32[1, 80, 14, 14]" = torch.ops.aten.add.Tensor(cat_17, add_97);  cat_17 = add_97 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:72 in forward, code: x1 = self.primary_conv(x)
        convolution_46: "f32[1, 240, 14, 14]" = torch.ops.aten.convolution.default(add_106, arg239_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg239_1 = None
        add_107: "f32[240]" = torch.ops.aten.add.Tensor(arg241_1, 1e-05);  arg241_1 = None
        rsqrt_46: "f32[240]" = torch.ops.aten.rsqrt.default(add_107);  add_107 = None
        unsqueeze_396: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg240_1, -1);  arg240_1 = None
        unsqueeze_397: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_396, -1);  unsqueeze_396 = None
        unsqueeze_398: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_46, -1);  rsqrt_46 = None
        unsqueeze_399: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_398, -1);  unsqueeze_398 = None
        sub_46: "f32[1, 240, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_46, unsqueeze_397);  convolution_46 = unsqueeze_397 = None
        mul_98: "f32[1, 240, 14, 14]" = torch.ops.aten.mul.Tensor(sub_46, unsqueeze_399);  sub_46 = unsqueeze_399 = None
        unsqueeze_400: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg242_1, -1);  arg242_1 = None
        unsqueeze_401: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_400, -1);  unsqueeze_400 = None
        mul_99: "f32[1, 240, 14, 14]" = torch.ops.aten.mul.Tensor(mul_98, unsqueeze_401);  mul_98 = unsqueeze_401 = None
        unsqueeze_402: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg243_1, -1);  arg243_1 = None
        unsqueeze_403: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_402, -1);  unsqueeze_402 = None
        add_108: "f32[1, 240, 14, 14]" = torch.ops.aten.add.Tensor(mul_99, unsqueeze_403);  mul_99 = unsqueeze_403 = None
        relu_21: "f32[1, 240, 14, 14]" = torch.ops.aten.relu.default(add_108);  add_108 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:73 in forward, code: x2 = self.cheap_operation(x1)
        convolution_47: "f32[1, 240, 14, 14]" = torch.ops.aten.convolution.default(relu_21, arg244_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 240);  arg244_1 = None
        add_109: "f32[240]" = torch.ops.aten.add.Tensor(arg246_1, 1e-05);  arg246_1 = None
        rsqrt_47: "f32[240]" = torch.ops.aten.rsqrt.default(add_109);  add_109 = None
        unsqueeze_404: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg245_1, -1);  arg245_1 = None
        unsqueeze_405: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_404, -1);  unsqueeze_404 = None
        unsqueeze_406: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_47, -1);  rsqrt_47 = None
        unsqueeze_407: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_406, -1);  unsqueeze_406 = None
        sub_47: "f32[1, 240, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_47, unsqueeze_405);  convolution_47 = unsqueeze_405 = None
        mul_100: "f32[1, 240, 14, 14]" = torch.ops.aten.mul.Tensor(sub_47, unsqueeze_407);  sub_47 = unsqueeze_407 = None
        unsqueeze_408: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg247_1, -1);  arg247_1 = None
        unsqueeze_409: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_408, -1);  unsqueeze_408 = None
        mul_101: "f32[1, 240, 14, 14]" = torch.ops.aten.mul.Tensor(mul_100, unsqueeze_409);  mul_100 = unsqueeze_409 = None
        unsqueeze_410: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg248_1, -1);  arg248_1 = None
        unsqueeze_411: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_410, -1);  unsqueeze_410 = None
        add_110: "f32[1, 240, 14, 14]" = torch.ops.aten.add.Tensor(mul_101, unsqueeze_411);  mul_101 = unsqueeze_411 = None
        relu_22: "f32[1, 240, 14, 14]" = torch.ops.aten.relu.default(add_110);  add_110 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:74 in forward, code: out = torch.cat([x1, x2], dim=1)
        cat_18: "f32[1, 480, 14, 14]" = torch.ops.aten.cat.default([relu_21, relu_22], 1);  relu_21 = relu_22 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:79 in forward, code: x_se = x.mean((2, 3), keepdim=True)
        mean_2: "f32[1, 480, 1, 1]" = torch.ops.aten.mean.dim(cat_18, [2, 3], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_12: "f32[1, 480]" = torch.ops.aten.view.default(mean_2, [1, 480]);  mean_2 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_412: "f32[1, 1, 480]" = torch.ops.aten.unsqueeze.default(view_12, 1);  view_12 = None
        view_13: "f32[120, 480]" = torch.ops.aten.view.default(arg249_1, [120, 480]);  arg249_1 = None
        mul_102: "f32[1, 120, 480]" = torch.ops.aten.mul.Tensor(unsqueeze_412, view_13);  unsqueeze_412 = view_13 = None
        sum_5: "f32[1, 120]" = torch.ops.aten.sum.dim_IntList(mul_102, [-1]);  mul_102 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_111: "f32[1, 120]" = torch.ops.aten.add.Tensor(sum_5, arg250_1);  sum_5 = arg250_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_413: "f32[1, 120, 1]" = torch.ops.aten.unsqueeze.default(add_111, 2);  add_111 = None
        unsqueeze_414: "f32[1, 120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_413, 3);  unsqueeze_413 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:81 in forward, code: x_se = self.act1(x_se)
        relu_23: "f32[1, 120, 1, 1]" = torch.ops.aten.relu.default(unsqueeze_414);  unsqueeze_414 = None
        squeeze_4: "f32[1, 120, 1]" = torch.ops.aten.squeeze.dim(relu_23, 3);  relu_23 = None
        squeeze_5: "f32[1, 120]" = torch.ops.aten.squeeze.dim(squeeze_4, 2);  squeeze_4 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        view_16: "f32[480, 120]" = torch.ops.aten.view.default(arg251_1, [480, 120]);  arg251_1 = None
        unsqueeze_421: "f32[1, 120, 1]" = torch.ops.aten.unsqueeze.default(squeeze_5, 2);  squeeze_5 = None
        unsqueeze_422: "f32[1, 120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_421, 3);  unsqueeze_421 = None
        view_17: "f32[1, 120]" = torch.ops.aten.view.default(unsqueeze_422, [1, 120]);  unsqueeze_422 = None
        unsqueeze_423: "f32[1, 1, 120]" = torch.ops.aten.unsqueeze.default(view_17, 1);  view_17 = None
        mul_103: "f32[1, 480, 120]" = torch.ops.aten.mul.Tensor(unsqueeze_423, view_16);  unsqueeze_423 = view_16 = None
        sum_6: "f32[1, 480]" = torch.ops.aten.sum.dim_IntList(mul_103, [-1]);  mul_103 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_112: "f32[1, 480]" = torch.ops.aten.add.Tensor(sum_6, arg252_1);  sum_6 = arg252_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_424: "f32[1, 480, 1]" = torch.ops.aten.unsqueeze.default(add_112, 2);  add_112 = None
        unsqueeze_425: "f32[1, 480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_424, 3);  unsqueeze_424 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:83 in forward, code: return x * self.gate(x_se)
        add_113: "f32[1, 480, 1, 1]" = torch.ops.aten.add.Tensor(unsqueeze_425, 3);  unsqueeze_425 = None
        clamp_min_2: "f32[1, 480, 1, 1]" = torch.ops.aten.clamp_min.default(add_113, 0);  add_113 = None
        clamp_max_2: "f32[1, 480, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_2, 6);  clamp_min_2 = None
        div_2: "f32[1, 480, 1, 1]" = torch.ops.aten.div.Tensor(clamp_max_2, 6);  clamp_max_2 = None
        mul_104: "f32[1, 480, 14, 14]" = torch.ops.aten.mul.Tensor(cat_18, div_2);  cat_18 = div_2 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:72 in forward, code: x1 = self.primary_conv(x)
        convolution_48: "f32[1, 56, 14, 14]" = torch.ops.aten.convolution.default(mul_104, arg253_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_104 = arg253_1 = None
        add_114: "f32[56]" = torch.ops.aten.add.Tensor(arg255_1, 1e-05);  arg255_1 = None
        rsqrt_48: "f32[56]" = torch.ops.aten.rsqrt.default(add_114);  add_114 = None
        unsqueeze_426: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(arg254_1, -1);  arg254_1 = None
        unsqueeze_427: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_426, -1);  unsqueeze_426 = None
        unsqueeze_428: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_48, -1);  rsqrt_48 = None
        unsqueeze_429: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_428, -1);  unsqueeze_428 = None
        sub_48: "f32[1, 56, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_48, unsqueeze_427);  convolution_48 = unsqueeze_427 = None
        mul_105: "f32[1, 56, 14, 14]" = torch.ops.aten.mul.Tensor(sub_48, unsqueeze_429);  sub_48 = unsqueeze_429 = None
        unsqueeze_430: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(arg256_1, -1);  arg256_1 = None
        unsqueeze_431: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_430, -1);  unsqueeze_430 = None
        mul_106: "f32[1, 56, 14, 14]" = torch.ops.aten.mul.Tensor(mul_105, unsqueeze_431);  mul_105 = unsqueeze_431 = None
        unsqueeze_432: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(arg257_1, -1);  arg257_1 = None
        unsqueeze_433: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_432, -1);  unsqueeze_432 = None
        add_115: "f32[1, 56, 14, 14]" = torch.ops.aten.add.Tensor(mul_106, unsqueeze_433);  mul_106 = unsqueeze_433 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:73 in forward, code: x2 = self.cheap_operation(x1)
        convolution_49: "f32[1, 56, 14, 14]" = torch.ops.aten.convolution.default(add_115, arg258_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 56);  arg258_1 = None
        add_116: "f32[56]" = torch.ops.aten.add.Tensor(arg260_1, 1e-05);  arg260_1 = None
        rsqrt_49: "f32[56]" = torch.ops.aten.rsqrt.default(add_116);  add_116 = None
        unsqueeze_434: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(arg259_1, -1);  arg259_1 = None
        unsqueeze_435: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_434, -1);  unsqueeze_434 = None
        unsqueeze_436: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_49, -1);  rsqrt_49 = None
        unsqueeze_437: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_436, -1);  unsqueeze_436 = None
        sub_49: "f32[1, 56, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_49, unsqueeze_435);  convolution_49 = unsqueeze_435 = None
        mul_107: "f32[1, 56, 14, 14]" = torch.ops.aten.mul.Tensor(sub_49, unsqueeze_437);  sub_49 = unsqueeze_437 = None
        unsqueeze_438: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(arg261_1, -1);  arg261_1 = None
        unsqueeze_439: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_438, -1);  unsqueeze_438 = None
        mul_108: "f32[1, 56, 14, 14]" = torch.ops.aten.mul.Tensor(mul_107, unsqueeze_439);  mul_107 = unsqueeze_439 = None
        unsqueeze_440: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(arg262_1, -1);  arg262_1 = None
        unsqueeze_441: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_440, -1);  unsqueeze_440 = None
        add_117: "f32[1, 56, 14, 14]" = torch.ops.aten.add.Tensor(mul_108, unsqueeze_441);  mul_108 = unsqueeze_441 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:74 in forward, code: out = torch.cat([x1, x2], dim=1)
        cat_19: "f32[1, 112, 14, 14]" = torch.ops.aten.cat.default([add_115, add_117], 1);  add_115 = add_117 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:449 in forward, code: x += self.shortcut(shortcut)
        convolution_50: "f32[1, 80, 14, 14]" = torch.ops.aten.convolution.default(add_106, arg263_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 80);  add_106 = arg263_1 = None
        add_118: "f32[80]" = torch.ops.aten.add.Tensor(arg265_1, 1e-05);  arg265_1 = None
        rsqrt_50: "f32[80]" = torch.ops.aten.rsqrt.default(add_118);  add_118 = None
        unsqueeze_442: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg264_1, -1);  arg264_1 = None
        unsqueeze_443: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_442, -1);  unsqueeze_442 = None
        unsqueeze_444: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_50, -1);  rsqrt_50 = None
        unsqueeze_445: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_444, -1);  unsqueeze_444 = None
        sub_50: "f32[1, 80, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_50, unsqueeze_443);  convolution_50 = unsqueeze_443 = None
        mul_109: "f32[1, 80, 14, 14]" = torch.ops.aten.mul.Tensor(sub_50, unsqueeze_445);  sub_50 = unsqueeze_445 = None
        unsqueeze_446: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg266_1, -1);  arg266_1 = None
        unsqueeze_447: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_446, -1);  unsqueeze_446 = None
        mul_110: "f32[1, 80, 14, 14]" = torch.ops.aten.mul.Tensor(mul_109, unsqueeze_447);  mul_109 = unsqueeze_447 = None
        unsqueeze_448: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg267_1, -1);  arg267_1 = None
        unsqueeze_449: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_448, -1);  unsqueeze_448 = None
        add_119: "f32[1, 80, 14, 14]" = torch.ops.aten.add.Tensor(mul_110, unsqueeze_449);  mul_110 = unsqueeze_449 = None
        convolution_51: "f32[1, 112, 14, 14]" = torch.ops.aten.convolution.default(add_119, arg268_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_119 = arg268_1 = None
        add_120: "f32[112]" = torch.ops.aten.add.Tensor(arg270_1, 1e-05);  arg270_1 = None
        rsqrt_51: "f32[112]" = torch.ops.aten.rsqrt.default(add_120);  add_120 = None
        unsqueeze_450: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(arg269_1, -1);  arg269_1 = None
        unsqueeze_451: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_450, -1);  unsqueeze_450 = None
        unsqueeze_452: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_51, -1);  rsqrt_51 = None
        unsqueeze_453: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_452, -1);  unsqueeze_452 = None
        sub_51: "f32[1, 112, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_51, unsqueeze_451);  convolution_51 = unsqueeze_451 = None
        mul_111: "f32[1, 112, 14, 14]" = torch.ops.aten.mul.Tensor(sub_51, unsqueeze_453);  sub_51 = unsqueeze_453 = None
        unsqueeze_454: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(arg271_1, -1);  arg271_1 = None
        unsqueeze_455: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_454, -1);  unsqueeze_454 = None
        mul_112: "f32[1, 112, 14, 14]" = torch.ops.aten.mul.Tensor(mul_111, unsqueeze_455);  mul_111 = unsqueeze_455 = None
        unsqueeze_456: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(arg272_1, -1);  arg272_1 = None
        unsqueeze_457: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_456, -1);  unsqueeze_456 = None
        add_121: "f32[1, 112, 14, 14]" = torch.ops.aten.add.Tensor(mul_112, unsqueeze_457);  mul_112 = unsqueeze_457 = None
        add_122: "f32[1, 112, 14, 14]" = torch.ops.aten.add.Tensor(cat_19, add_121);  cat_19 = add_121 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:72 in forward, code: x1 = self.primary_conv(x)
        convolution_52: "f32[1, 336, 14, 14]" = torch.ops.aten.convolution.default(add_122, arg273_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg273_1 = None
        add_123: "f32[336]" = torch.ops.aten.add.Tensor(arg275_1, 1e-05);  arg275_1 = None
        rsqrt_52: "f32[336]" = torch.ops.aten.rsqrt.default(add_123);  add_123 = None
        unsqueeze_458: "f32[336, 1]" = torch.ops.aten.unsqueeze.default(arg274_1, -1);  arg274_1 = None
        unsqueeze_459: "f32[336, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_458, -1);  unsqueeze_458 = None
        unsqueeze_460: "f32[336, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_52, -1);  rsqrt_52 = None
        unsqueeze_461: "f32[336, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_460, -1);  unsqueeze_460 = None
        sub_52: "f32[1, 336, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_52, unsqueeze_459);  convolution_52 = unsqueeze_459 = None
        mul_113: "f32[1, 336, 14, 14]" = torch.ops.aten.mul.Tensor(sub_52, unsqueeze_461);  sub_52 = unsqueeze_461 = None
        unsqueeze_462: "f32[336, 1]" = torch.ops.aten.unsqueeze.default(arg276_1, -1);  arg276_1 = None
        unsqueeze_463: "f32[336, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_462, -1);  unsqueeze_462 = None
        mul_114: "f32[1, 336, 14, 14]" = torch.ops.aten.mul.Tensor(mul_113, unsqueeze_463);  mul_113 = unsqueeze_463 = None
        unsqueeze_464: "f32[336, 1]" = torch.ops.aten.unsqueeze.default(arg277_1, -1);  arg277_1 = None
        unsqueeze_465: "f32[336, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_464, -1);  unsqueeze_464 = None
        add_124: "f32[1, 336, 14, 14]" = torch.ops.aten.add.Tensor(mul_114, unsqueeze_465);  mul_114 = unsqueeze_465 = None
        relu_24: "f32[1, 336, 14, 14]" = torch.ops.aten.relu.default(add_124);  add_124 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:73 in forward, code: x2 = self.cheap_operation(x1)
        convolution_53: "f32[1, 336, 14, 14]" = torch.ops.aten.convolution.default(relu_24, arg278_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 336);  arg278_1 = None
        add_125: "f32[336]" = torch.ops.aten.add.Tensor(arg280_1, 1e-05);  arg280_1 = None
        rsqrt_53: "f32[336]" = torch.ops.aten.rsqrt.default(add_125);  add_125 = None
        unsqueeze_466: "f32[336, 1]" = torch.ops.aten.unsqueeze.default(arg279_1, -1);  arg279_1 = None
        unsqueeze_467: "f32[336, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_466, -1);  unsqueeze_466 = None
        unsqueeze_468: "f32[336, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_53, -1);  rsqrt_53 = None
        unsqueeze_469: "f32[336, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_468, -1);  unsqueeze_468 = None
        sub_53: "f32[1, 336, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_53, unsqueeze_467);  convolution_53 = unsqueeze_467 = None
        mul_115: "f32[1, 336, 14, 14]" = torch.ops.aten.mul.Tensor(sub_53, unsqueeze_469);  sub_53 = unsqueeze_469 = None
        unsqueeze_470: "f32[336, 1]" = torch.ops.aten.unsqueeze.default(arg281_1, -1);  arg281_1 = None
        unsqueeze_471: "f32[336, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_470, -1);  unsqueeze_470 = None
        mul_116: "f32[1, 336, 14, 14]" = torch.ops.aten.mul.Tensor(mul_115, unsqueeze_471);  mul_115 = unsqueeze_471 = None
        unsqueeze_472: "f32[336, 1]" = torch.ops.aten.unsqueeze.default(arg282_1, -1);  arg282_1 = None
        unsqueeze_473: "f32[336, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_472, -1);  unsqueeze_472 = None
        add_126: "f32[1, 336, 14, 14]" = torch.ops.aten.add.Tensor(mul_116, unsqueeze_473);  mul_116 = unsqueeze_473 = None
        relu_25: "f32[1, 336, 14, 14]" = torch.ops.aten.relu.default(add_126);  add_126 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:74 in forward, code: out = torch.cat([x1, x2], dim=1)
        cat_20: "f32[1, 672, 14, 14]" = torch.ops.aten.cat.default([relu_24, relu_25], 1);  relu_24 = relu_25 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:79 in forward, code: x_se = x.mean((2, 3), keepdim=True)
        mean_3: "f32[1, 672, 1, 1]" = torch.ops.aten.mean.dim(cat_20, [2, 3], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_18: "f32[1, 672]" = torch.ops.aten.view.default(mean_3, [1, 672]);  mean_3 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_474: "f32[1, 1, 672]" = torch.ops.aten.unsqueeze.default(view_18, 1);  view_18 = None
        view_19: "f32[168, 672]" = torch.ops.aten.view.default(arg283_1, [168, 672]);  arg283_1 = None
        mul_117: "f32[1, 168, 672]" = torch.ops.aten.mul.Tensor(unsqueeze_474, view_19);  unsqueeze_474 = view_19 = None
        sum_7: "f32[1, 168]" = torch.ops.aten.sum.dim_IntList(mul_117, [-1]);  mul_117 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_127: "f32[1, 168]" = torch.ops.aten.add.Tensor(sum_7, arg284_1);  sum_7 = arg284_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_475: "f32[1, 168, 1]" = torch.ops.aten.unsqueeze.default(add_127, 2);  add_127 = None
        unsqueeze_476: "f32[1, 168, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_475, 3);  unsqueeze_475 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:81 in forward, code: x_se = self.act1(x_se)
        relu_26: "f32[1, 168, 1, 1]" = torch.ops.aten.relu.default(unsqueeze_476);  unsqueeze_476 = None
        squeeze_6: "f32[1, 168, 1]" = torch.ops.aten.squeeze.dim(relu_26, 3);  relu_26 = None
        squeeze_7: "f32[1, 168]" = torch.ops.aten.squeeze.dim(squeeze_6, 2);  squeeze_6 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        view_22: "f32[672, 168]" = torch.ops.aten.view.default(arg285_1, [672, 168]);  arg285_1 = None
        unsqueeze_483: "f32[1, 168, 1]" = torch.ops.aten.unsqueeze.default(squeeze_7, 2);  squeeze_7 = None
        unsqueeze_484: "f32[1, 168, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_483, 3);  unsqueeze_483 = None
        view_23: "f32[1, 168]" = torch.ops.aten.view.default(unsqueeze_484, [1, 168]);  unsqueeze_484 = None
        unsqueeze_485: "f32[1, 1, 168]" = torch.ops.aten.unsqueeze.default(view_23, 1);  view_23 = None
        mul_118: "f32[1, 672, 168]" = torch.ops.aten.mul.Tensor(unsqueeze_485, view_22);  unsqueeze_485 = view_22 = None
        sum_8: "f32[1, 672]" = torch.ops.aten.sum.dim_IntList(mul_118, [-1]);  mul_118 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_128: "f32[1, 672]" = torch.ops.aten.add.Tensor(sum_8, arg286_1);  sum_8 = arg286_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_486: "f32[1, 672, 1]" = torch.ops.aten.unsqueeze.default(add_128, 2);  add_128 = None
        unsqueeze_487: "f32[1, 672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_486, 3);  unsqueeze_486 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:83 in forward, code: return x * self.gate(x_se)
        add_129: "f32[1, 672, 1, 1]" = torch.ops.aten.add.Tensor(unsqueeze_487, 3);  unsqueeze_487 = None
        clamp_min_3: "f32[1, 672, 1, 1]" = torch.ops.aten.clamp_min.default(add_129, 0);  add_129 = None
        clamp_max_3: "f32[1, 672, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_3, 6);  clamp_min_3 = None
        div_3: "f32[1, 672, 1, 1]" = torch.ops.aten.div.Tensor(clamp_max_3, 6);  clamp_max_3 = None
        mul_119: "f32[1, 672, 14, 14]" = torch.ops.aten.mul.Tensor(cat_20, div_3);  cat_20 = div_3 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:72 in forward, code: x1 = self.primary_conv(x)
        convolution_54: "f32[1, 56, 14, 14]" = torch.ops.aten.convolution.default(mul_119, arg287_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_119 = arg287_1 = None
        add_130: "f32[56]" = torch.ops.aten.add.Tensor(arg289_1, 1e-05);  arg289_1 = None
        rsqrt_54: "f32[56]" = torch.ops.aten.rsqrt.default(add_130);  add_130 = None
        unsqueeze_488: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(arg288_1, -1);  arg288_1 = None
        unsqueeze_489: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_488, -1);  unsqueeze_488 = None
        unsqueeze_490: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_54, -1);  rsqrt_54 = None
        unsqueeze_491: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_490, -1);  unsqueeze_490 = None
        sub_54: "f32[1, 56, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_54, unsqueeze_489);  convolution_54 = unsqueeze_489 = None
        mul_120: "f32[1, 56, 14, 14]" = torch.ops.aten.mul.Tensor(sub_54, unsqueeze_491);  sub_54 = unsqueeze_491 = None
        unsqueeze_492: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(arg290_1, -1);  arg290_1 = None
        unsqueeze_493: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_492, -1);  unsqueeze_492 = None
        mul_121: "f32[1, 56, 14, 14]" = torch.ops.aten.mul.Tensor(mul_120, unsqueeze_493);  mul_120 = unsqueeze_493 = None
        unsqueeze_494: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(arg291_1, -1);  arg291_1 = None
        unsqueeze_495: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_494, -1);  unsqueeze_494 = None
        add_131: "f32[1, 56, 14, 14]" = torch.ops.aten.add.Tensor(mul_121, unsqueeze_495);  mul_121 = unsqueeze_495 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:73 in forward, code: x2 = self.cheap_operation(x1)
        convolution_55: "f32[1, 56, 14, 14]" = torch.ops.aten.convolution.default(add_131, arg292_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 56);  arg292_1 = None
        add_132: "f32[56]" = torch.ops.aten.add.Tensor(arg294_1, 1e-05);  arg294_1 = None
        rsqrt_55: "f32[56]" = torch.ops.aten.rsqrt.default(add_132);  add_132 = None
        unsqueeze_496: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(arg293_1, -1);  arg293_1 = None
        unsqueeze_497: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_496, -1);  unsqueeze_496 = None
        unsqueeze_498: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_55, -1);  rsqrt_55 = None
        unsqueeze_499: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_498, -1);  unsqueeze_498 = None
        sub_55: "f32[1, 56, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_55, unsqueeze_497);  convolution_55 = unsqueeze_497 = None
        mul_122: "f32[1, 56, 14, 14]" = torch.ops.aten.mul.Tensor(sub_55, unsqueeze_499);  sub_55 = unsqueeze_499 = None
        unsqueeze_500: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(arg295_1, -1);  arg295_1 = None
        unsqueeze_501: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_500, -1);  unsqueeze_500 = None
        mul_123: "f32[1, 56, 14, 14]" = torch.ops.aten.mul.Tensor(mul_122, unsqueeze_501);  mul_122 = unsqueeze_501 = None
        unsqueeze_502: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(arg296_1, -1);  arg296_1 = None
        unsqueeze_503: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_502, -1);  unsqueeze_502 = None
        add_133: "f32[1, 56, 14, 14]" = torch.ops.aten.add.Tensor(mul_123, unsqueeze_503);  mul_123 = unsqueeze_503 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:74 in forward, code: out = torch.cat([x1, x2], dim=1)
        cat_21: "f32[1, 112, 14, 14]" = torch.ops.aten.cat.default([add_131, add_133], 1);  add_131 = add_133 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:449 in forward, code: x += self.shortcut(shortcut)
        add_134: "f32[1, 112, 14, 14]" = torch.ops.aten.add.Tensor(cat_21, add_122);  cat_21 = add_122 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:72 in forward, code: x1 = self.primary_conv(x)
        convolution_56: "f32[1, 336, 14, 14]" = torch.ops.aten.convolution.default(add_134, arg297_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg297_1 = None
        add_135: "f32[336]" = torch.ops.aten.add.Tensor(arg299_1, 1e-05);  arg299_1 = None
        rsqrt_56: "f32[336]" = torch.ops.aten.rsqrt.default(add_135);  add_135 = None
        unsqueeze_504: "f32[336, 1]" = torch.ops.aten.unsqueeze.default(arg298_1, -1);  arg298_1 = None
        unsqueeze_505: "f32[336, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_504, -1);  unsqueeze_504 = None
        unsqueeze_506: "f32[336, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_56, -1);  rsqrt_56 = None
        unsqueeze_507: "f32[336, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_506, -1);  unsqueeze_506 = None
        sub_56: "f32[1, 336, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_56, unsqueeze_505);  convolution_56 = unsqueeze_505 = None
        mul_124: "f32[1, 336, 14, 14]" = torch.ops.aten.mul.Tensor(sub_56, unsqueeze_507);  sub_56 = unsqueeze_507 = None
        unsqueeze_508: "f32[336, 1]" = torch.ops.aten.unsqueeze.default(arg300_1, -1);  arg300_1 = None
        unsqueeze_509: "f32[336, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_508, -1);  unsqueeze_508 = None
        mul_125: "f32[1, 336, 14, 14]" = torch.ops.aten.mul.Tensor(mul_124, unsqueeze_509);  mul_124 = unsqueeze_509 = None
        unsqueeze_510: "f32[336, 1]" = torch.ops.aten.unsqueeze.default(arg301_1, -1);  arg301_1 = None
        unsqueeze_511: "f32[336, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_510, -1);  unsqueeze_510 = None
        add_136: "f32[1, 336, 14, 14]" = torch.ops.aten.add.Tensor(mul_125, unsqueeze_511);  mul_125 = unsqueeze_511 = None
        relu_27: "f32[1, 336, 14, 14]" = torch.ops.aten.relu.default(add_136);  add_136 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:73 in forward, code: x2 = self.cheap_operation(x1)
        convolution_57: "f32[1, 336, 14, 14]" = torch.ops.aten.convolution.default(relu_27, arg302_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 336);  arg302_1 = None
        add_137: "f32[336]" = torch.ops.aten.add.Tensor(arg304_1, 1e-05);  arg304_1 = None
        rsqrt_57: "f32[336]" = torch.ops.aten.rsqrt.default(add_137);  add_137 = None
        unsqueeze_512: "f32[336, 1]" = torch.ops.aten.unsqueeze.default(arg303_1, -1);  arg303_1 = None
        unsqueeze_513: "f32[336, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_512, -1);  unsqueeze_512 = None
        unsqueeze_514: "f32[336, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_57, -1);  rsqrt_57 = None
        unsqueeze_515: "f32[336, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_514, -1);  unsqueeze_514 = None
        sub_57: "f32[1, 336, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_57, unsqueeze_513);  convolution_57 = unsqueeze_513 = None
        mul_126: "f32[1, 336, 14, 14]" = torch.ops.aten.mul.Tensor(sub_57, unsqueeze_515);  sub_57 = unsqueeze_515 = None
        unsqueeze_516: "f32[336, 1]" = torch.ops.aten.unsqueeze.default(arg305_1, -1);  arg305_1 = None
        unsqueeze_517: "f32[336, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_516, -1);  unsqueeze_516 = None
        mul_127: "f32[1, 336, 14, 14]" = torch.ops.aten.mul.Tensor(mul_126, unsqueeze_517);  mul_126 = unsqueeze_517 = None
        unsqueeze_518: "f32[336, 1]" = torch.ops.aten.unsqueeze.default(arg306_1, -1);  arg306_1 = None
        unsqueeze_519: "f32[336, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_518, -1);  unsqueeze_518 = None
        add_138: "f32[1, 336, 14, 14]" = torch.ops.aten.add.Tensor(mul_127, unsqueeze_519);  mul_127 = unsqueeze_519 = None
        relu_28: "f32[1, 336, 14, 14]" = torch.ops.aten.relu.default(add_138);  add_138 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:74 in forward, code: out = torch.cat([x1, x2], dim=1)
        cat_22: "f32[1, 672, 14, 14]" = torch.ops.aten.cat.default([relu_27, relu_28], 1);  relu_27 = relu_28 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:439 in forward, code: x = self.conv_dw(x)
        convolution_58: "f32[1, 672, 7, 7]" = torch.ops.aten.convolution.default(cat_22, arg307_1, None, [2, 2], [2, 2], [1, 1], False, [0, 0], 672);  cat_22 = arg307_1 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:440 in forward, code: x = self.bn_dw(x)
        add_139: "f32[672]" = torch.ops.aten.add.Tensor(arg309_1, 1e-05);  arg309_1 = None
        rsqrt_58: "f32[672]" = torch.ops.aten.rsqrt.default(add_139);  add_139 = None
        unsqueeze_520: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg308_1, -1);  arg308_1 = None
        unsqueeze_521: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_520, -1);  unsqueeze_520 = None
        unsqueeze_522: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_58, -1);  rsqrt_58 = None
        unsqueeze_523: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_522, -1);  unsqueeze_522 = None
        sub_58: "f32[1, 672, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_58, unsqueeze_521);  convolution_58 = unsqueeze_521 = None
        mul_128: "f32[1, 672, 7, 7]" = torch.ops.aten.mul.Tensor(sub_58, unsqueeze_523);  sub_58 = unsqueeze_523 = None
        unsqueeze_524: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg310_1, -1);  arg310_1 = None
        unsqueeze_525: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_524, -1);  unsqueeze_524 = None
        mul_129: "f32[1, 672, 7, 7]" = torch.ops.aten.mul.Tensor(mul_128, unsqueeze_525);  mul_128 = unsqueeze_525 = None
        unsqueeze_526: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg311_1, -1);  arg311_1 = None
        unsqueeze_527: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_526, -1);  unsqueeze_526 = None
        add_140: "f32[1, 672, 7, 7]" = torch.ops.aten.add.Tensor(mul_129, unsqueeze_527);  mul_129 = unsqueeze_527 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:79 in forward, code: x_se = x.mean((2, 3), keepdim=True)
        mean_4: "f32[1, 672, 1, 1]" = torch.ops.aten.mean.dim(add_140, [2, 3], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_24: "f32[1, 672]" = torch.ops.aten.view.default(mean_4, [1, 672]);  mean_4 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_528: "f32[1, 1, 672]" = torch.ops.aten.unsqueeze.default(view_24, 1);  view_24 = None
        view_25: "f32[168, 672]" = torch.ops.aten.view.default(arg312_1, [168, 672]);  arg312_1 = None
        mul_130: "f32[1, 168, 672]" = torch.ops.aten.mul.Tensor(unsqueeze_528, view_25);  unsqueeze_528 = view_25 = None
        sum_9: "f32[1, 168]" = torch.ops.aten.sum.dim_IntList(mul_130, [-1]);  mul_130 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_141: "f32[1, 168]" = torch.ops.aten.add.Tensor(sum_9, arg313_1);  sum_9 = arg313_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_529: "f32[1, 168, 1]" = torch.ops.aten.unsqueeze.default(add_141, 2);  add_141 = None
        unsqueeze_530: "f32[1, 168, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_529, 3);  unsqueeze_529 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:81 in forward, code: x_se = self.act1(x_se)
        relu_29: "f32[1, 168, 1, 1]" = torch.ops.aten.relu.default(unsqueeze_530);  unsqueeze_530 = None
        squeeze_8: "f32[1, 168, 1]" = torch.ops.aten.squeeze.dim(relu_29, 3);  relu_29 = None
        squeeze_9: "f32[1, 168]" = torch.ops.aten.squeeze.dim(squeeze_8, 2);  squeeze_8 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        view_28: "f32[672, 168]" = torch.ops.aten.view.default(arg314_1, [672, 168]);  arg314_1 = None
        unsqueeze_537: "f32[1, 168, 1]" = torch.ops.aten.unsqueeze.default(squeeze_9, 2);  squeeze_9 = None
        unsqueeze_538: "f32[1, 168, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_537, 3);  unsqueeze_537 = None
        view_29: "f32[1, 168]" = torch.ops.aten.view.default(unsqueeze_538, [1, 168]);  unsqueeze_538 = None
        unsqueeze_539: "f32[1, 1, 168]" = torch.ops.aten.unsqueeze.default(view_29, 1);  view_29 = None
        mul_131: "f32[1, 672, 168]" = torch.ops.aten.mul.Tensor(unsqueeze_539, view_28);  unsqueeze_539 = view_28 = None
        sum_10: "f32[1, 672]" = torch.ops.aten.sum.dim_IntList(mul_131, [-1]);  mul_131 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_142: "f32[1, 672]" = torch.ops.aten.add.Tensor(sum_10, arg315_1);  sum_10 = arg315_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_540: "f32[1, 672, 1]" = torch.ops.aten.unsqueeze.default(add_142, 2);  add_142 = None
        unsqueeze_541: "f32[1, 672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_540, 3);  unsqueeze_540 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:83 in forward, code: return x * self.gate(x_se)
        add_143: "f32[1, 672, 1, 1]" = torch.ops.aten.add.Tensor(unsqueeze_541, 3);  unsqueeze_541 = None
        clamp_min_4: "f32[1, 672, 1, 1]" = torch.ops.aten.clamp_min.default(add_143, 0);  add_143 = None
        clamp_max_4: "f32[1, 672, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_4, 6);  clamp_min_4 = None
        div_4: "f32[1, 672, 1, 1]" = torch.ops.aten.div.Tensor(clamp_max_4, 6);  clamp_max_4 = None
        mul_132: "f32[1, 672, 7, 7]" = torch.ops.aten.mul.Tensor(add_140, div_4);  add_140 = div_4 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:72 in forward, code: x1 = self.primary_conv(x)
        convolution_59: "f32[1, 80, 7, 7]" = torch.ops.aten.convolution.default(mul_132, arg316_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_132 = arg316_1 = None
        add_144: "f32[80]" = torch.ops.aten.add.Tensor(arg318_1, 1e-05);  arg318_1 = None
        rsqrt_59: "f32[80]" = torch.ops.aten.rsqrt.default(add_144);  add_144 = None
        unsqueeze_542: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg317_1, -1);  arg317_1 = None
        unsqueeze_543: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_542, -1);  unsqueeze_542 = None
        unsqueeze_544: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_59, -1);  rsqrt_59 = None
        unsqueeze_545: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_544, -1);  unsqueeze_544 = None
        sub_59: "f32[1, 80, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_59, unsqueeze_543);  convolution_59 = unsqueeze_543 = None
        mul_133: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(sub_59, unsqueeze_545);  sub_59 = unsqueeze_545 = None
        unsqueeze_546: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg319_1, -1);  arg319_1 = None
        unsqueeze_547: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_546, -1);  unsqueeze_546 = None
        mul_134: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(mul_133, unsqueeze_547);  mul_133 = unsqueeze_547 = None
        unsqueeze_548: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg320_1, -1);  arg320_1 = None
        unsqueeze_549: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_548, -1);  unsqueeze_548 = None
        add_145: "f32[1, 80, 7, 7]" = torch.ops.aten.add.Tensor(mul_134, unsqueeze_549);  mul_134 = unsqueeze_549 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:73 in forward, code: x2 = self.cheap_operation(x1)
        convolution_60: "f32[1, 80, 7, 7]" = torch.ops.aten.convolution.default(add_145, arg321_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 80);  arg321_1 = None
        add_146: "f32[80]" = torch.ops.aten.add.Tensor(arg323_1, 1e-05);  arg323_1 = None
        rsqrt_60: "f32[80]" = torch.ops.aten.rsqrt.default(add_146);  add_146 = None
        unsqueeze_550: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg322_1, -1);  arg322_1 = None
        unsqueeze_551: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_550, -1);  unsqueeze_550 = None
        unsqueeze_552: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_60, -1);  rsqrt_60 = None
        unsqueeze_553: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_552, -1);  unsqueeze_552 = None
        sub_60: "f32[1, 80, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_60, unsqueeze_551);  convolution_60 = unsqueeze_551 = None
        mul_135: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(sub_60, unsqueeze_553);  sub_60 = unsqueeze_553 = None
        unsqueeze_554: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg324_1, -1);  arg324_1 = None
        unsqueeze_555: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_554, -1);  unsqueeze_554 = None
        mul_136: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(mul_135, unsqueeze_555);  mul_135 = unsqueeze_555 = None
        unsqueeze_556: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg325_1, -1);  arg325_1 = None
        unsqueeze_557: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_556, -1);  unsqueeze_556 = None
        add_147: "f32[1, 80, 7, 7]" = torch.ops.aten.add.Tensor(mul_136, unsqueeze_557);  mul_136 = unsqueeze_557 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:74 in forward, code: out = torch.cat([x1, x2], dim=1)
        cat_23: "f32[1, 160, 7, 7]" = torch.ops.aten.cat.default([add_145, add_147], 1);  add_145 = add_147 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:449 in forward, code: x += self.shortcut(shortcut)
        convolution_61: "f32[1, 112, 7, 7]" = torch.ops.aten.convolution.default(add_134, arg326_1, None, [2, 2], [2, 2], [1, 1], False, [0, 0], 112);  add_134 = arg326_1 = None
        add_148: "f32[112]" = torch.ops.aten.add.Tensor(arg328_1, 1e-05);  arg328_1 = None
        rsqrt_61: "f32[112]" = torch.ops.aten.rsqrt.default(add_148);  add_148 = None
        unsqueeze_558: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(arg327_1, -1);  arg327_1 = None
        unsqueeze_559: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_558, -1);  unsqueeze_558 = None
        unsqueeze_560: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_61, -1);  rsqrt_61 = None
        unsqueeze_561: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_560, -1);  unsqueeze_560 = None
        sub_61: "f32[1, 112, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_61, unsqueeze_559);  convolution_61 = unsqueeze_559 = None
        mul_137: "f32[1, 112, 7, 7]" = torch.ops.aten.mul.Tensor(sub_61, unsqueeze_561);  sub_61 = unsqueeze_561 = None
        unsqueeze_562: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(arg329_1, -1);  arg329_1 = None
        unsqueeze_563: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_562, -1);  unsqueeze_562 = None
        mul_138: "f32[1, 112, 7, 7]" = torch.ops.aten.mul.Tensor(mul_137, unsqueeze_563);  mul_137 = unsqueeze_563 = None
        unsqueeze_564: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(arg330_1, -1);  arg330_1 = None
        unsqueeze_565: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_564, -1);  unsqueeze_564 = None
        add_149: "f32[1, 112, 7, 7]" = torch.ops.aten.add.Tensor(mul_138, unsqueeze_565);  mul_138 = unsqueeze_565 = None
        convolution_62: "f32[1, 160, 7, 7]" = torch.ops.aten.convolution.default(add_149, arg331_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_149 = arg331_1 = None
        add_150: "f32[160]" = torch.ops.aten.add.Tensor(arg333_1, 1e-05);  arg333_1 = None
        rsqrt_62: "f32[160]" = torch.ops.aten.rsqrt.default(add_150);  add_150 = None
        unsqueeze_566: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg332_1, -1);  arg332_1 = None
        unsqueeze_567: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_566, -1);  unsqueeze_566 = None
        unsqueeze_568: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_62, -1);  rsqrt_62 = None
        unsqueeze_569: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_568, -1);  unsqueeze_568 = None
        sub_62: "f32[1, 160, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_62, unsqueeze_567);  convolution_62 = unsqueeze_567 = None
        mul_139: "f32[1, 160, 7, 7]" = torch.ops.aten.mul.Tensor(sub_62, unsqueeze_569);  sub_62 = unsqueeze_569 = None
        unsqueeze_570: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg334_1, -1);  arg334_1 = None
        unsqueeze_571: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_570, -1);  unsqueeze_570 = None
        mul_140: "f32[1, 160, 7, 7]" = torch.ops.aten.mul.Tensor(mul_139, unsqueeze_571);  mul_139 = unsqueeze_571 = None
        unsqueeze_572: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg335_1, -1);  arg335_1 = None
        unsqueeze_573: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_572, -1);  unsqueeze_572 = None
        add_151: "f32[1, 160, 7, 7]" = torch.ops.aten.add.Tensor(mul_140, unsqueeze_573);  mul_140 = unsqueeze_573 = None
        add_152: "f32[1, 160, 7, 7]" = torch.ops.aten.add.Tensor(cat_23, add_151);  cat_23 = add_151 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:72 in forward, code: x1 = self.primary_conv(x)
        convolution_63: "f32[1, 480, 7, 7]" = torch.ops.aten.convolution.default(add_152, arg336_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg336_1 = None
        add_153: "f32[480]" = torch.ops.aten.add.Tensor(arg338_1, 1e-05);  arg338_1 = None
        rsqrt_63: "f32[480]" = torch.ops.aten.rsqrt.default(add_153);  add_153 = None
        unsqueeze_574: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg337_1, -1);  arg337_1 = None
        unsqueeze_575: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_574, -1);  unsqueeze_574 = None
        unsqueeze_576: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_63, -1);  rsqrt_63 = None
        unsqueeze_577: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_576, -1);  unsqueeze_576 = None
        sub_63: "f32[1, 480, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_63, unsqueeze_575);  convolution_63 = unsqueeze_575 = None
        mul_141: "f32[1, 480, 7, 7]" = torch.ops.aten.mul.Tensor(sub_63, unsqueeze_577);  sub_63 = unsqueeze_577 = None
        unsqueeze_578: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg339_1, -1);  arg339_1 = None
        unsqueeze_579: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_578, -1);  unsqueeze_578 = None
        mul_142: "f32[1, 480, 7, 7]" = torch.ops.aten.mul.Tensor(mul_141, unsqueeze_579);  mul_141 = unsqueeze_579 = None
        unsqueeze_580: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg340_1, -1);  arg340_1 = None
        unsqueeze_581: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_580, -1);  unsqueeze_580 = None
        add_154: "f32[1, 480, 7, 7]" = torch.ops.aten.add.Tensor(mul_142, unsqueeze_581);  mul_142 = unsqueeze_581 = None
        relu_30: "f32[1, 480, 7, 7]" = torch.ops.aten.relu.default(add_154);  add_154 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:73 in forward, code: x2 = self.cheap_operation(x1)
        convolution_64: "f32[1, 480, 7, 7]" = torch.ops.aten.convolution.default(relu_30, arg341_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 480);  arg341_1 = None
        add_155: "f32[480]" = torch.ops.aten.add.Tensor(arg343_1, 1e-05);  arg343_1 = None
        rsqrt_64: "f32[480]" = torch.ops.aten.rsqrt.default(add_155);  add_155 = None
        unsqueeze_582: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg342_1, -1);  arg342_1 = None
        unsqueeze_583: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_582, -1);  unsqueeze_582 = None
        unsqueeze_584: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_64, -1);  rsqrt_64 = None
        unsqueeze_585: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_584, -1);  unsqueeze_584 = None
        sub_64: "f32[1, 480, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_64, unsqueeze_583);  convolution_64 = unsqueeze_583 = None
        mul_143: "f32[1, 480, 7, 7]" = torch.ops.aten.mul.Tensor(sub_64, unsqueeze_585);  sub_64 = unsqueeze_585 = None
        unsqueeze_586: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg344_1, -1);  arg344_1 = None
        unsqueeze_587: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_586, -1);  unsqueeze_586 = None
        mul_144: "f32[1, 480, 7, 7]" = torch.ops.aten.mul.Tensor(mul_143, unsqueeze_587);  mul_143 = unsqueeze_587 = None
        unsqueeze_588: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg345_1, -1);  arg345_1 = None
        unsqueeze_589: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_588, -1);  unsqueeze_588 = None
        add_156: "f32[1, 480, 7, 7]" = torch.ops.aten.add.Tensor(mul_144, unsqueeze_589);  mul_144 = unsqueeze_589 = None
        relu_31: "f32[1, 480, 7, 7]" = torch.ops.aten.relu.default(add_156);  add_156 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:74 in forward, code: out = torch.cat([x1, x2], dim=1)
        cat_24: "f32[1, 960, 7, 7]" = torch.ops.aten.cat.default([relu_30, relu_31], 1);  relu_30 = relu_31 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:72 in forward, code: x1 = self.primary_conv(x)
        convolution_65: "f32[1, 80, 7, 7]" = torch.ops.aten.convolution.default(cat_24, arg346_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  cat_24 = arg346_1 = None
        add_157: "f32[80]" = torch.ops.aten.add.Tensor(arg348_1, 1e-05);  arg348_1 = None
        rsqrt_65: "f32[80]" = torch.ops.aten.rsqrt.default(add_157);  add_157 = None
        unsqueeze_590: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg347_1, -1);  arg347_1 = None
        unsqueeze_591: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_590, -1);  unsqueeze_590 = None
        unsqueeze_592: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_65, -1);  rsqrt_65 = None
        unsqueeze_593: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_592, -1);  unsqueeze_592 = None
        sub_65: "f32[1, 80, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_65, unsqueeze_591);  convolution_65 = unsqueeze_591 = None
        mul_145: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(sub_65, unsqueeze_593);  sub_65 = unsqueeze_593 = None
        unsqueeze_594: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg349_1, -1);  arg349_1 = None
        unsqueeze_595: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_594, -1);  unsqueeze_594 = None
        mul_146: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(mul_145, unsqueeze_595);  mul_145 = unsqueeze_595 = None
        unsqueeze_596: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg350_1, -1);  arg350_1 = None
        unsqueeze_597: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_596, -1);  unsqueeze_596 = None
        add_158: "f32[1, 80, 7, 7]" = torch.ops.aten.add.Tensor(mul_146, unsqueeze_597);  mul_146 = unsqueeze_597 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:73 in forward, code: x2 = self.cheap_operation(x1)
        convolution_66: "f32[1, 80, 7, 7]" = torch.ops.aten.convolution.default(add_158, arg351_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 80);  arg351_1 = None
        add_159: "f32[80]" = torch.ops.aten.add.Tensor(arg353_1, 1e-05);  arg353_1 = None
        rsqrt_66: "f32[80]" = torch.ops.aten.rsqrt.default(add_159);  add_159 = None
        unsqueeze_598: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg352_1, -1);  arg352_1 = None
        unsqueeze_599: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_598, -1);  unsqueeze_598 = None
        unsqueeze_600: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_66, -1);  rsqrt_66 = None
        unsqueeze_601: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_600, -1);  unsqueeze_600 = None
        sub_66: "f32[1, 80, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_66, unsqueeze_599);  convolution_66 = unsqueeze_599 = None
        mul_147: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(sub_66, unsqueeze_601);  sub_66 = unsqueeze_601 = None
        unsqueeze_602: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg354_1, -1);  arg354_1 = None
        unsqueeze_603: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_602, -1);  unsqueeze_602 = None
        mul_148: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(mul_147, unsqueeze_603);  mul_147 = unsqueeze_603 = None
        unsqueeze_604: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg355_1, -1);  arg355_1 = None
        unsqueeze_605: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_604, -1);  unsqueeze_604 = None
        add_160: "f32[1, 80, 7, 7]" = torch.ops.aten.add.Tensor(mul_148, unsqueeze_605);  mul_148 = unsqueeze_605 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:74 in forward, code: out = torch.cat([x1, x2], dim=1)
        cat_25: "f32[1, 160, 7, 7]" = torch.ops.aten.cat.default([add_158, add_160], 1);  add_158 = add_160 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:449 in forward, code: x += self.shortcut(shortcut)
        add_161: "f32[1, 160, 7, 7]" = torch.ops.aten.add.Tensor(cat_25, add_152);  cat_25 = add_152 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:72 in forward, code: x1 = self.primary_conv(x)
        convolution_67: "f32[1, 480, 7, 7]" = torch.ops.aten.convolution.default(add_161, arg356_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg356_1 = None
        add_162: "f32[480]" = torch.ops.aten.add.Tensor(arg358_1, 1e-05);  arg358_1 = None
        rsqrt_67: "f32[480]" = torch.ops.aten.rsqrt.default(add_162);  add_162 = None
        unsqueeze_606: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg357_1, -1);  arg357_1 = None
        unsqueeze_607: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_606, -1);  unsqueeze_606 = None
        unsqueeze_608: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_67, -1);  rsqrt_67 = None
        unsqueeze_609: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_608, -1);  unsqueeze_608 = None
        sub_67: "f32[1, 480, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_67, unsqueeze_607);  convolution_67 = unsqueeze_607 = None
        mul_149: "f32[1, 480, 7, 7]" = torch.ops.aten.mul.Tensor(sub_67, unsqueeze_609);  sub_67 = unsqueeze_609 = None
        unsqueeze_610: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg359_1, -1);  arg359_1 = None
        unsqueeze_611: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_610, -1);  unsqueeze_610 = None
        mul_150: "f32[1, 480, 7, 7]" = torch.ops.aten.mul.Tensor(mul_149, unsqueeze_611);  mul_149 = unsqueeze_611 = None
        unsqueeze_612: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg360_1, -1);  arg360_1 = None
        unsqueeze_613: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_612, -1);  unsqueeze_612 = None
        add_163: "f32[1, 480, 7, 7]" = torch.ops.aten.add.Tensor(mul_150, unsqueeze_613);  mul_150 = unsqueeze_613 = None
        relu_32: "f32[1, 480, 7, 7]" = torch.ops.aten.relu.default(add_163);  add_163 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:73 in forward, code: x2 = self.cheap_operation(x1)
        convolution_68: "f32[1, 480, 7, 7]" = torch.ops.aten.convolution.default(relu_32, arg361_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 480);  arg361_1 = None
        add_164: "f32[480]" = torch.ops.aten.add.Tensor(arg363_1, 1e-05);  arg363_1 = None
        rsqrt_68: "f32[480]" = torch.ops.aten.rsqrt.default(add_164);  add_164 = None
        unsqueeze_614: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg362_1, -1);  arg362_1 = None
        unsqueeze_615: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_614, -1);  unsqueeze_614 = None
        unsqueeze_616: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_68, -1);  rsqrt_68 = None
        unsqueeze_617: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_616, -1);  unsqueeze_616 = None
        sub_68: "f32[1, 480, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_68, unsqueeze_615);  convolution_68 = unsqueeze_615 = None
        mul_151: "f32[1, 480, 7, 7]" = torch.ops.aten.mul.Tensor(sub_68, unsqueeze_617);  sub_68 = unsqueeze_617 = None
        unsqueeze_618: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg364_1, -1);  arg364_1 = None
        unsqueeze_619: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_618, -1);  unsqueeze_618 = None
        mul_152: "f32[1, 480, 7, 7]" = torch.ops.aten.mul.Tensor(mul_151, unsqueeze_619);  mul_151 = unsqueeze_619 = None
        unsqueeze_620: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg365_1, -1);  arg365_1 = None
        unsqueeze_621: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_620, -1);  unsqueeze_620 = None
        add_165: "f32[1, 480, 7, 7]" = torch.ops.aten.add.Tensor(mul_152, unsqueeze_621);  mul_152 = unsqueeze_621 = None
        relu_33: "f32[1, 480, 7, 7]" = torch.ops.aten.relu.default(add_165);  add_165 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:74 in forward, code: out = torch.cat([x1, x2], dim=1)
        cat_26: "f32[1, 960, 7, 7]" = torch.ops.aten.cat.default([relu_32, relu_33], 1);  relu_32 = relu_33 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:79 in forward, code: x_se = x.mean((2, 3), keepdim=True)
        mean_5: "f32[1, 960, 1, 1]" = torch.ops.aten.mean.dim(cat_26, [2, 3], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_30: "f32[1, 960]" = torch.ops.aten.view.default(mean_5, [1, 960]);  mean_5 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_622: "f32[1, 1, 960]" = torch.ops.aten.unsqueeze.default(view_30, 1);  view_30 = None
        view_31: "f32[240, 960]" = torch.ops.aten.view.default(arg366_1, [240, 960]);  arg366_1 = None
        mul_153: "f32[1, 240, 960]" = torch.ops.aten.mul.Tensor(unsqueeze_622, view_31);  unsqueeze_622 = view_31 = None
        sum_11: "f32[1, 240]" = torch.ops.aten.sum.dim_IntList(mul_153, [-1]);  mul_153 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_166: "f32[1, 240]" = torch.ops.aten.add.Tensor(sum_11, arg367_1);  sum_11 = arg367_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_623: "f32[1, 240, 1]" = torch.ops.aten.unsqueeze.default(add_166, 2);  add_166 = None
        unsqueeze_624: "f32[1, 240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_623, 3);  unsqueeze_623 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:81 in forward, code: x_se = self.act1(x_se)
        relu_34: "f32[1, 240, 1, 1]" = torch.ops.aten.relu.default(unsqueeze_624);  unsqueeze_624 = None
        squeeze_10: "f32[1, 240, 1]" = torch.ops.aten.squeeze.dim(relu_34, 3);  relu_34 = None
        squeeze_11: "f32[1, 240]" = torch.ops.aten.squeeze.dim(squeeze_10, 2);  squeeze_10 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        view_34: "f32[960, 240]" = torch.ops.aten.view.default(arg368_1, [960, 240]);  arg368_1 = None
        unsqueeze_631: "f32[1, 240, 1]" = torch.ops.aten.unsqueeze.default(squeeze_11, 2);  squeeze_11 = None
        unsqueeze_632: "f32[1, 240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_631, 3);  unsqueeze_631 = None
        view_35: "f32[1, 240]" = torch.ops.aten.view.default(unsqueeze_632, [1, 240]);  unsqueeze_632 = None
        unsqueeze_633: "f32[1, 1, 240]" = torch.ops.aten.unsqueeze.default(view_35, 1);  view_35 = None
        mul_154: "f32[1, 960, 240]" = torch.ops.aten.mul.Tensor(unsqueeze_633, view_34);  unsqueeze_633 = view_34 = None
        sum_12: "f32[1, 960]" = torch.ops.aten.sum.dim_IntList(mul_154, [-1]);  mul_154 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_167: "f32[1, 960]" = torch.ops.aten.add.Tensor(sum_12, arg369_1);  sum_12 = arg369_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_634: "f32[1, 960, 1]" = torch.ops.aten.unsqueeze.default(add_167, 2);  add_167 = None
        unsqueeze_635: "f32[1, 960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_634, 3);  unsqueeze_634 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:83 in forward, code: return x * self.gate(x_se)
        add_168: "f32[1, 960, 1, 1]" = torch.ops.aten.add.Tensor(unsqueeze_635, 3);  unsqueeze_635 = None
        clamp_min_5: "f32[1, 960, 1, 1]" = torch.ops.aten.clamp_min.default(add_168, 0);  add_168 = None
        clamp_max_5: "f32[1, 960, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_5, 6);  clamp_min_5 = None
        div_5: "f32[1, 960, 1, 1]" = torch.ops.aten.div.Tensor(clamp_max_5, 6);  clamp_max_5 = None
        mul_155: "f32[1, 960, 7, 7]" = torch.ops.aten.mul.Tensor(cat_26, div_5);  cat_26 = div_5 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:72 in forward, code: x1 = self.primary_conv(x)
        convolution_69: "f32[1, 80, 7, 7]" = torch.ops.aten.convolution.default(mul_155, arg370_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_155 = arg370_1 = None
        add_169: "f32[80]" = torch.ops.aten.add.Tensor(arg372_1, 1e-05);  arg372_1 = None
        rsqrt_69: "f32[80]" = torch.ops.aten.rsqrt.default(add_169);  add_169 = None
        unsqueeze_636: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg371_1, -1);  arg371_1 = None
        unsqueeze_637: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_636, -1);  unsqueeze_636 = None
        unsqueeze_638: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_69, -1);  rsqrt_69 = None
        unsqueeze_639: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_638, -1);  unsqueeze_638 = None
        sub_69: "f32[1, 80, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_69, unsqueeze_637);  convolution_69 = unsqueeze_637 = None
        mul_156: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(sub_69, unsqueeze_639);  sub_69 = unsqueeze_639 = None
        unsqueeze_640: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg373_1, -1);  arg373_1 = None
        unsqueeze_641: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_640, -1);  unsqueeze_640 = None
        mul_157: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(mul_156, unsqueeze_641);  mul_156 = unsqueeze_641 = None
        unsqueeze_642: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg374_1, -1);  arg374_1 = None
        unsqueeze_643: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_642, -1);  unsqueeze_642 = None
        add_170: "f32[1, 80, 7, 7]" = torch.ops.aten.add.Tensor(mul_157, unsqueeze_643);  mul_157 = unsqueeze_643 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:73 in forward, code: x2 = self.cheap_operation(x1)
        convolution_70: "f32[1, 80, 7, 7]" = torch.ops.aten.convolution.default(add_170, arg375_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 80);  arg375_1 = None
        add_171: "f32[80]" = torch.ops.aten.add.Tensor(arg377_1, 1e-05);  arg377_1 = None
        rsqrt_70: "f32[80]" = torch.ops.aten.rsqrt.default(add_171);  add_171 = None
        unsqueeze_644: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg376_1, -1);  arg376_1 = None
        unsqueeze_645: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_644, -1);  unsqueeze_644 = None
        unsqueeze_646: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_70, -1);  rsqrt_70 = None
        unsqueeze_647: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_646, -1);  unsqueeze_646 = None
        sub_70: "f32[1, 80, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_70, unsqueeze_645);  convolution_70 = unsqueeze_645 = None
        mul_158: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(sub_70, unsqueeze_647);  sub_70 = unsqueeze_647 = None
        unsqueeze_648: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg378_1, -1);  arg378_1 = None
        unsqueeze_649: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_648, -1);  unsqueeze_648 = None
        mul_159: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(mul_158, unsqueeze_649);  mul_158 = unsqueeze_649 = None
        unsqueeze_650: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg379_1, -1);  arg379_1 = None
        unsqueeze_651: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_650, -1);  unsqueeze_650 = None
        add_172: "f32[1, 80, 7, 7]" = torch.ops.aten.add.Tensor(mul_159, unsqueeze_651);  mul_159 = unsqueeze_651 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:74 in forward, code: out = torch.cat([x1, x2], dim=1)
        cat_27: "f32[1, 160, 7, 7]" = torch.ops.aten.cat.default([add_170, add_172], 1);  add_170 = add_172 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:449 in forward, code: x += self.shortcut(shortcut)
        add_173: "f32[1, 160, 7, 7]" = torch.ops.aten.add.Tensor(cat_27, add_161);  cat_27 = add_161 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:72 in forward, code: x1 = self.primary_conv(x)
        convolution_71: "f32[1, 480, 7, 7]" = torch.ops.aten.convolution.default(add_173, arg380_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg380_1 = None
        add_174: "f32[480]" = torch.ops.aten.add.Tensor(arg382_1, 1e-05);  arg382_1 = None
        rsqrt_71: "f32[480]" = torch.ops.aten.rsqrt.default(add_174);  add_174 = None
        unsqueeze_652: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg381_1, -1);  arg381_1 = None
        unsqueeze_653: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_652, -1);  unsqueeze_652 = None
        unsqueeze_654: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_71, -1);  rsqrt_71 = None
        unsqueeze_655: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_654, -1);  unsqueeze_654 = None
        sub_71: "f32[1, 480, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_71, unsqueeze_653);  convolution_71 = unsqueeze_653 = None
        mul_160: "f32[1, 480, 7, 7]" = torch.ops.aten.mul.Tensor(sub_71, unsqueeze_655);  sub_71 = unsqueeze_655 = None
        unsqueeze_656: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg383_1, -1);  arg383_1 = None
        unsqueeze_657: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_656, -1);  unsqueeze_656 = None
        mul_161: "f32[1, 480, 7, 7]" = torch.ops.aten.mul.Tensor(mul_160, unsqueeze_657);  mul_160 = unsqueeze_657 = None
        unsqueeze_658: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg384_1, -1);  arg384_1 = None
        unsqueeze_659: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_658, -1);  unsqueeze_658 = None
        add_175: "f32[1, 480, 7, 7]" = torch.ops.aten.add.Tensor(mul_161, unsqueeze_659);  mul_161 = unsqueeze_659 = None
        relu_35: "f32[1, 480, 7, 7]" = torch.ops.aten.relu.default(add_175);  add_175 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:73 in forward, code: x2 = self.cheap_operation(x1)
        convolution_72: "f32[1, 480, 7, 7]" = torch.ops.aten.convolution.default(relu_35, arg385_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 480);  arg385_1 = None
        add_176: "f32[480]" = torch.ops.aten.add.Tensor(arg387_1, 1e-05);  arg387_1 = None
        rsqrt_72: "f32[480]" = torch.ops.aten.rsqrt.default(add_176);  add_176 = None
        unsqueeze_660: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg386_1, -1);  arg386_1 = None
        unsqueeze_661: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_660, -1);  unsqueeze_660 = None
        unsqueeze_662: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_72, -1);  rsqrt_72 = None
        unsqueeze_663: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_662, -1);  unsqueeze_662 = None
        sub_72: "f32[1, 480, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_72, unsqueeze_661);  convolution_72 = unsqueeze_661 = None
        mul_162: "f32[1, 480, 7, 7]" = torch.ops.aten.mul.Tensor(sub_72, unsqueeze_663);  sub_72 = unsqueeze_663 = None
        unsqueeze_664: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg388_1, -1);  arg388_1 = None
        unsqueeze_665: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_664, -1);  unsqueeze_664 = None
        mul_163: "f32[1, 480, 7, 7]" = torch.ops.aten.mul.Tensor(mul_162, unsqueeze_665);  mul_162 = unsqueeze_665 = None
        unsqueeze_666: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg389_1, -1);  arg389_1 = None
        unsqueeze_667: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_666, -1);  unsqueeze_666 = None
        add_177: "f32[1, 480, 7, 7]" = torch.ops.aten.add.Tensor(mul_163, unsqueeze_667);  mul_163 = unsqueeze_667 = None
        relu_36: "f32[1, 480, 7, 7]" = torch.ops.aten.relu.default(add_177);  add_177 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:74 in forward, code: out = torch.cat([x1, x2], dim=1)
        cat_28: "f32[1, 960, 7, 7]" = torch.ops.aten.cat.default([relu_35, relu_36], 1);  relu_35 = relu_36 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:72 in forward, code: x1 = self.primary_conv(x)
        convolution_73: "f32[1, 80, 7, 7]" = torch.ops.aten.convolution.default(cat_28, arg390_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  cat_28 = arg390_1 = None
        add_178: "f32[80]" = torch.ops.aten.add.Tensor(arg392_1, 1e-05);  arg392_1 = None
        rsqrt_73: "f32[80]" = torch.ops.aten.rsqrt.default(add_178);  add_178 = None
        unsqueeze_668: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg391_1, -1);  arg391_1 = None
        unsqueeze_669: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_668, -1);  unsqueeze_668 = None
        unsqueeze_670: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_73, -1);  rsqrt_73 = None
        unsqueeze_671: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_670, -1);  unsqueeze_670 = None
        sub_73: "f32[1, 80, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_73, unsqueeze_669);  convolution_73 = unsqueeze_669 = None
        mul_164: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(sub_73, unsqueeze_671);  sub_73 = unsqueeze_671 = None
        unsqueeze_672: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg393_1, -1);  arg393_1 = None
        unsqueeze_673: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_672, -1);  unsqueeze_672 = None
        mul_165: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(mul_164, unsqueeze_673);  mul_164 = unsqueeze_673 = None
        unsqueeze_674: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg394_1, -1);  arg394_1 = None
        unsqueeze_675: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_674, -1);  unsqueeze_674 = None
        add_179: "f32[1, 80, 7, 7]" = torch.ops.aten.add.Tensor(mul_165, unsqueeze_675);  mul_165 = unsqueeze_675 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:73 in forward, code: x2 = self.cheap_operation(x1)
        convolution_74: "f32[1, 80, 7, 7]" = torch.ops.aten.convolution.default(add_179, arg395_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 80);  arg395_1 = None
        add_180: "f32[80]" = torch.ops.aten.add.Tensor(arg397_1, 1e-05);  arg397_1 = None
        rsqrt_74: "f32[80]" = torch.ops.aten.rsqrt.default(add_180);  add_180 = None
        unsqueeze_676: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg396_1, -1);  arg396_1 = None
        unsqueeze_677: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_676, -1);  unsqueeze_676 = None
        unsqueeze_678: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_74, -1);  rsqrt_74 = None
        unsqueeze_679: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_678, -1);  unsqueeze_678 = None
        sub_74: "f32[1, 80, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_74, unsqueeze_677);  convolution_74 = unsqueeze_677 = None
        mul_166: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(sub_74, unsqueeze_679);  sub_74 = unsqueeze_679 = None
        unsqueeze_680: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg398_1, -1);  arg398_1 = None
        unsqueeze_681: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_680, -1);  unsqueeze_680 = None
        mul_167: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(mul_166, unsqueeze_681);  mul_166 = unsqueeze_681 = None
        unsqueeze_682: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg399_1, -1);  arg399_1 = None
        unsqueeze_683: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_682, -1);  unsqueeze_682 = None
        add_181: "f32[1, 80, 7, 7]" = torch.ops.aten.add.Tensor(mul_167, unsqueeze_683);  mul_167 = unsqueeze_683 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:74 in forward, code: out = torch.cat([x1, x2], dim=1)
        cat_29: "f32[1, 160, 7, 7]" = torch.ops.aten.cat.default([add_179, add_181], 1);  add_179 = add_181 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:449 in forward, code: x += self.shortcut(shortcut)
        add_182: "f32[1, 160, 7, 7]" = torch.ops.aten.add.Tensor(cat_29, add_173);  cat_29 = add_173 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:72 in forward, code: x1 = self.primary_conv(x)
        convolution_75: "f32[1, 480, 7, 7]" = torch.ops.aten.convolution.default(add_182, arg400_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg400_1 = None
        add_183: "f32[480]" = torch.ops.aten.add.Tensor(arg402_1, 1e-05);  arg402_1 = None
        rsqrt_75: "f32[480]" = torch.ops.aten.rsqrt.default(add_183);  add_183 = None
        unsqueeze_684: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg401_1, -1);  arg401_1 = None
        unsqueeze_685: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_684, -1);  unsqueeze_684 = None
        unsqueeze_686: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_75, -1);  rsqrt_75 = None
        unsqueeze_687: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_686, -1);  unsqueeze_686 = None
        sub_75: "f32[1, 480, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_75, unsqueeze_685);  convolution_75 = unsqueeze_685 = None
        mul_168: "f32[1, 480, 7, 7]" = torch.ops.aten.mul.Tensor(sub_75, unsqueeze_687);  sub_75 = unsqueeze_687 = None
        unsqueeze_688: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg403_1, -1);  arg403_1 = None
        unsqueeze_689: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_688, -1);  unsqueeze_688 = None
        mul_169: "f32[1, 480, 7, 7]" = torch.ops.aten.mul.Tensor(mul_168, unsqueeze_689);  mul_168 = unsqueeze_689 = None
        unsqueeze_690: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg404_1, -1);  arg404_1 = None
        unsqueeze_691: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_690, -1);  unsqueeze_690 = None
        add_184: "f32[1, 480, 7, 7]" = torch.ops.aten.add.Tensor(mul_169, unsqueeze_691);  mul_169 = unsqueeze_691 = None
        relu_37: "f32[1, 480, 7, 7]" = torch.ops.aten.relu.default(add_184);  add_184 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:73 in forward, code: x2 = self.cheap_operation(x1)
        convolution_76: "f32[1, 480, 7, 7]" = torch.ops.aten.convolution.default(relu_37, arg405_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 480);  arg405_1 = None
        add_185: "f32[480]" = torch.ops.aten.add.Tensor(arg407_1, 1e-05);  arg407_1 = None
        rsqrt_76: "f32[480]" = torch.ops.aten.rsqrt.default(add_185);  add_185 = None
        unsqueeze_692: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg406_1, -1);  arg406_1 = None
        unsqueeze_693: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_692, -1);  unsqueeze_692 = None
        unsqueeze_694: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_76, -1);  rsqrt_76 = None
        unsqueeze_695: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_694, -1);  unsqueeze_694 = None
        sub_76: "f32[1, 480, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_76, unsqueeze_693);  convolution_76 = unsqueeze_693 = None
        mul_170: "f32[1, 480, 7, 7]" = torch.ops.aten.mul.Tensor(sub_76, unsqueeze_695);  sub_76 = unsqueeze_695 = None
        unsqueeze_696: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg408_1, -1);  arg408_1 = None
        unsqueeze_697: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_696, -1);  unsqueeze_696 = None
        mul_171: "f32[1, 480, 7, 7]" = torch.ops.aten.mul.Tensor(mul_170, unsqueeze_697);  mul_170 = unsqueeze_697 = None
        unsqueeze_698: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg409_1, -1);  arg409_1 = None
        unsqueeze_699: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_698, -1);  unsqueeze_698 = None
        add_186: "f32[1, 480, 7, 7]" = torch.ops.aten.add.Tensor(mul_171, unsqueeze_699);  mul_171 = unsqueeze_699 = None
        relu_38: "f32[1, 480, 7, 7]" = torch.ops.aten.relu.default(add_186);  add_186 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:74 in forward, code: out = torch.cat([x1, x2], dim=1)
        cat_30: "f32[1, 960, 7, 7]" = torch.ops.aten.cat.default([relu_37, relu_38], 1);  relu_37 = relu_38 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:79 in forward, code: x_se = x.mean((2, 3), keepdim=True)
        mean_6: "f32[1, 960, 1, 1]" = torch.ops.aten.mean.dim(cat_30, [2, 3], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_36: "f32[1, 960]" = torch.ops.aten.view.default(mean_6, [1, 960]);  mean_6 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_700: "f32[1, 1, 960]" = torch.ops.aten.unsqueeze.default(view_36, 1);  view_36 = None
        view_37: "f32[240, 960]" = torch.ops.aten.view.default(arg410_1, [240, 960]);  arg410_1 = None
        mul_172: "f32[1, 240, 960]" = torch.ops.aten.mul.Tensor(unsqueeze_700, view_37);  unsqueeze_700 = view_37 = None
        sum_13: "f32[1, 240]" = torch.ops.aten.sum.dim_IntList(mul_172, [-1]);  mul_172 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_187: "f32[1, 240]" = torch.ops.aten.add.Tensor(sum_13, arg411_1);  sum_13 = arg411_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_701: "f32[1, 240, 1]" = torch.ops.aten.unsqueeze.default(add_187, 2);  add_187 = None
        unsqueeze_702: "f32[1, 240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_701, 3);  unsqueeze_701 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:81 in forward, code: x_se = self.act1(x_se)
        relu_39: "f32[1, 240, 1, 1]" = torch.ops.aten.relu.default(unsqueeze_702);  unsqueeze_702 = None
        squeeze_12: "f32[1, 240, 1]" = torch.ops.aten.squeeze.dim(relu_39, 3);  relu_39 = None
        squeeze_13: "f32[1, 240]" = torch.ops.aten.squeeze.dim(squeeze_12, 2);  squeeze_12 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        view_40: "f32[960, 240]" = torch.ops.aten.view.default(arg412_1, [960, 240]);  arg412_1 = None
        unsqueeze_709: "f32[1, 240, 1]" = torch.ops.aten.unsqueeze.default(squeeze_13, 2);  squeeze_13 = None
        unsqueeze_710: "f32[1, 240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_709, 3);  unsqueeze_709 = None
        view_41: "f32[1, 240]" = torch.ops.aten.view.default(unsqueeze_710, [1, 240]);  unsqueeze_710 = None
        unsqueeze_711: "f32[1, 1, 240]" = torch.ops.aten.unsqueeze.default(view_41, 1);  view_41 = None
        mul_173: "f32[1, 960, 240]" = torch.ops.aten.mul.Tensor(unsqueeze_711, view_40);  unsqueeze_711 = view_40 = None
        sum_14: "f32[1, 960]" = torch.ops.aten.sum.dim_IntList(mul_173, [-1]);  mul_173 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_188: "f32[1, 960]" = torch.ops.aten.add.Tensor(sum_14, arg413_1);  sum_14 = arg413_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_712: "f32[1, 960, 1]" = torch.ops.aten.unsqueeze.default(add_188, 2);  add_188 = None
        unsqueeze_713: "f32[1, 960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_712, 3);  unsqueeze_712 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:83 in forward, code: return x * self.gate(x_se)
        add_189: "f32[1, 960, 1, 1]" = torch.ops.aten.add.Tensor(unsqueeze_713, 3);  unsqueeze_713 = None
        clamp_min_6: "f32[1, 960, 1, 1]" = torch.ops.aten.clamp_min.default(add_189, 0);  add_189 = None
        clamp_max_6: "f32[1, 960, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_6, 6);  clamp_min_6 = None
        div_6: "f32[1, 960, 1, 1]" = torch.ops.aten.div.Tensor(clamp_max_6, 6);  clamp_max_6 = None
        mul_174: "f32[1, 960, 7, 7]" = torch.ops.aten.mul.Tensor(cat_30, div_6);  cat_30 = div_6 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:72 in forward, code: x1 = self.primary_conv(x)
        convolution_77: "f32[1, 80, 7, 7]" = torch.ops.aten.convolution.default(mul_174, arg414_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_174 = arg414_1 = None
        add_190: "f32[80]" = torch.ops.aten.add.Tensor(arg416_1, 1e-05);  arg416_1 = None
        rsqrt_77: "f32[80]" = torch.ops.aten.rsqrt.default(add_190);  add_190 = None
        unsqueeze_714: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg415_1, -1);  arg415_1 = None
        unsqueeze_715: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_714, -1);  unsqueeze_714 = None
        unsqueeze_716: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_77, -1);  rsqrt_77 = None
        unsqueeze_717: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_716, -1);  unsqueeze_716 = None
        sub_77: "f32[1, 80, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_77, unsqueeze_715);  convolution_77 = unsqueeze_715 = None
        mul_175: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(sub_77, unsqueeze_717);  sub_77 = unsqueeze_717 = None
        unsqueeze_718: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg417_1, -1);  arg417_1 = None
        unsqueeze_719: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_718, -1);  unsqueeze_718 = None
        mul_176: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(mul_175, unsqueeze_719);  mul_175 = unsqueeze_719 = None
        unsqueeze_720: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg418_1, -1);  arg418_1 = None
        unsqueeze_721: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_720, -1);  unsqueeze_720 = None
        add_191: "f32[1, 80, 7, 7]" = torch.ops.aten.add.Tensor(mul_176, unsqueeze_721);  mul_176 = unsqueeze_721 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:73 in forward, code: x2 = self.cheap_operation(x1)
        convolution_78: "f32[1, 80, 7, 7]" = torch.ops.aten.convolution.default(add_191, arg419_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 80);  arg419_1 = None
        add_192: "f32[80]" = torch.ops.aten.add.Tensor(arg421_1, 1e-05);  arg421_1 = None
        rsqrt_78: "f32[80]" = torch.ops.aten.rsqrt.default(add_192);  add_192 = None
        unsqueeze_722: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg420_1, -1);  arg420_1 = None
        unsqueeze_723: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_722, -1);  unsqueeze_722 = None
        unsqueeze_724: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_78, -1);  rsqrt_78 = None
        unsqueeze_725: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_724, -1);  unsqueeze_724 = None
        sub_78: "f32[1, 80, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_78, unsqueeze_723);  convolution_78 = unsqueeze_723 = None
        mul_177: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(sub_78, unsqueeze_725);  sub_78 = unsqueeze_725 = None
        unsqueeze_726: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg422_1, -1);  arg422_1 = None
        unsqueeze_727: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_726, -1);  unsqueeze_726 = None
        mul_178: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(mul_177, unsqueeze_727);  mul_177 = unsqueeze_727 = None
        unsqueeze_728: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg423_1, -1);  arg423_1 = None
        unsqueeze_729: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_728, -1);  unsqueeze_728 = None
        add_193: "f32[1, 80, 7, 7]" = torch.ops.aten.add.Tensor(mul_178, unsqueeze_729);  mul_178 = unsqueeze_729 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:74 in forward, code: out = torch.cat([x1, x2], dim=1)
        cat_31: "f32[1, 160, 7, 7]" = torch.ops.aten.cat.default([add_191, add_193], 1);  add_191 = add_193 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:449 in forward, code: x += self.shortcut(shortcut)
        add_194: "f32[1, 160, 7, 7]" = torch.ops.aten.add.Tensor(cat_31, add_182);  cat_31 = add_182 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:135 in forward, code: x = self.conv(x)
        convolution_79: "f32[1, 960, 7, 7]" = torch.ops.aten.convolution.default(add_194, arg424_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_194 = arg424_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        add_195: "f32[960]" = torch.ops.aten.add.Tensor(arg426_1, 1e-05);  arg426_1 = None
        rsqrt_79: "f32[960]" = torch.ops.aten.rsqrt.default(add_195);  add_195 = None
        unsqueeze_730: "f32[960, 1]" = torch.ops.aten.unsqueeze.default(arg425_1, -1);  arg425_1 = None
        unsqueeze_731: "f32[960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_730, -1);  unsqueeze_730 = None
        unsqueeze_732: "f32[960, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_79, -1);  rsqrt_79 = None
        unsqueeze_733: "f32[960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_732, -1);  unsqueeze_732 = None
        sub_79: "f32[1, 960, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_79, unsqueeze_731);  convolution_79 = unsqueeze_731 = None
        mul_179: "f32[1, 960, 7, 7]" = torch.ops.aten.mul.Tensor(sub_79, unsqueeze_733);  sub_79 = unsqueeze_733 = None
        unsqueeze_734: "f32[960, 1]" = torch.ops.aten.unsqueeze.default(arg427_1, -1);  arg427_1 = None
        unsqueeze_735: "f32[960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_734, -1);  unsqueeze_734 = None
        mul_180: "f32[1, 960, 7, 7]" = torch.ops.aten.mul.Tensor(mul_179, unsqueeze_735);  mul_179 = unsqueeze_735 = None
        unsqueeze_736: "f32[960, 1]" = torch.ops.aten.unsqueeze.default(arg428_1, -1);  arg428_1 = None
        unsqueeze_737: "f32[960, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_736, -1);  unsqueeze_736 = None
        add_196: "f32[1, 960, 7, 7]" = torch.ops.aten.add.Tensor(mul_180, unsqueeze_737);  mul_180 = unsqueeze_737 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        relu_40: "f32[1, 960, 7, 7]" = torch.ops.aten.relu.default(add_196);  add_196 = None

        # File: /workspace/work/survey/deps/timm/layers/adaptive_avgmax_pool.py:172 in forward, code: x = self.pool(x)
        mean_7: "f32[1, 960, 1, 1]" = torch.ops.aten.mean.dim(relu_40, [-1, -2], True);  relu_40 = None

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_42: "f32[1, 960]" = torch.ops.aten.view.default(mean_7, [1, 960]);  mean_7 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_738: "f32[1, 1, 960]" = torch.ops.aten.unsqueeze.default(view_42, 1);  view_42 = None
        view_43: "f32[1280, 960]" = torch.ops.aten.view.default(arg429_1, [1280, 960]);  arg429_1 = None
        mul_181: "f32[1, 1280, 960]" = torch.ops.aten.mul.Tensor(unsqueeze_738, view_43);  unsqueeze_738 = view_43 = None
        sum_15: "f32[1, 1280]" = torch.ops.aten.sum.dim_IntList(mul_181, [-1]);  mul_181 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_197: "f32[1, 1280]" = torch.ops.aten.add.Tensor(sum_15, arg430_1);  sum_15 = arg430_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_739: "f32[1, 1280, 1]" = torch.ops.aten.unsqueeze.default(add_197, 2);  add_197 = None
        unsqueeze_740: "f32[1, 1280, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_739, 3);  unsqueeze_739 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:858 in forward_head, code: x = self.act2(x)
        relu_41: "f32[1, 1280, 1, 1]" = torch.ops.aten.relu.default(unsqueeze_740);  unsqueeze_740 = None
        squeeze_14: "f32[1, 1280, 1]" = torch.ops.aten.squeeze.dim(relu_41, 3);  relu_41 = None
        squeeze_15: "f32[1, 1280]" = torch.ops.aten.squeeze.dim(squeeze_14, 2);  squeeze_14 = None

        # File: /workspace/work/survey/deps/timm/layers/linear.py:19 in forward, code: return F.linear(input, self.weight, self.bias)
        permute: "f32[1280, 1000]" = torch.ops.aten.permute.default(arg431_1, [1, 0]);  arg431_1 = None

        # File: /workspace/work/survey/deps/timm/models/ghostnet.py:859 in forward_head, code: x = self.flatten(x)
        unsqueeze_744: "f32[1, 1280, 1]" = torch.ops.aten.unsqueeze.default(squeeze_15, 2);  squeeze_15 = None
        unsqueeze_745: "f32[1, 1280, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_744, 3);  unsqueeze_744 = None
        view_45: "f32[1, 1280]" = torch.ops.aten.view.default(unsqueeze_745, [1, 1280]);  unsqueeze_745 = None

        # File: /workspace/work/survey/deps/timm/layers/linear.py:19 in forward, code: return F.linear(input, self.weight, self.bias)
        addmm: "f32[1, 1000]" = torch.ops.aten.addmm.default(arg432_1, view_45, permute);  arg432_1 = view_45 = permute = None
        return (addmm,)

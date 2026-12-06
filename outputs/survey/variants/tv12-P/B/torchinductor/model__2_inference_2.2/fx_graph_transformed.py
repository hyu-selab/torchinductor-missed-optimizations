class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[32, 3, 3, 3]", arg1_1: "f32[1, 3, 240, 240]", arg2_1: "f32[32]", arg3_1: "f32[32]", arg4_1: "f32[32]", arg5_1: "f32[32]", arg6_1: "f32[32, 1, 3, 3]", arg7_1: "f32[32]", arg8_1: "f32[32]", arg9_1: "f32[32]", arg10_1: "f32[32]", arg11_1: "f32[8, 32, 1, 1]", arg12_1: "f32[8]", arg13_1: "f32[32, 8, 1, 1]", arg14_1: "f32[32]", arg15_1: "f32[16, 32, 1, 1]", arg16_1: "f32[16]", arg17_1: "f32[16]", arg18_1: "f32[16]", arg19_1: "f32[16]", arg20_1: "f32[16, 1, 3, 3]", arg21_1: "f32[16]", arg22_1: "f32[16]", arg23_1: "f32[16]", arg24_1: "f32[16]", arg25_1: "f32[4, 16, 1, 1]", arg26_1: "f32[4]", arg27_1: "f32[16, 4, 1, 1]", arg28_1: "f32[16]", arg29_1: "f32[16, 16, 1, 1]", arg30_1: "f32[16]", arg31_1: "f32[16]", arg32_1: "f32[16]", arg33_1: "f32[16]", arg34_1: "f32[96, 16, 1, 1]", arg35_1: "f32[96]", arg36_1: "f32[96]", arg37_1: "f32[96]", arg38_1: "f32[96]", arg39_1: "f32[96, 1, 3, 3]", arg40_1: "f32[96]", arg41_1: "f32[96]", arg42_1: "f32[96]", arg43_1: "f32[96]", arg44_1: "f32[4, 96, 1, 1]", arg45_1: "f32[4]", arg46_1: "f32[96, 4, 1, 1]", arg47_1: "f32[96]", arg48_1: "f32[24, 96, 1, 1]", arg49_1: "f32[24]", arg50_1: "f32[24]", arg51_1: "f32[24]", arg52_1: "f32[24]", arg53_1: "f32[144, 24, 1, 1]", arg54_1: "f32[144]", arg55_1: "f32[144]", arg56_1: "f32[144]", arg57_1: "f32[144]", arg58_1: "f32[144, 1, 3, 3]", arg59_1: "f32[144]", arg60_1: "f32[144]", arg61_1: "f32[144]", arg62_1: "f32[144]", arg63_1: "f32[6, 144, 1, 1]", arg64_1: "f32[6]", arg65_1: "f32[144, 6, 1, 1]", arg66_1: "f32[144]", arg67_1: "f32[24, 144, 1, 1]", arg68_1: "f32[24]", arg69_1: "f32[24]", arg70_1: "f32[24]", arg71_1: "f32[24]", arg72_1: "f32[144, 24, 1, 1]", arg73_1: "f32[144]", arg74_1: "f32[144]", arg75_1: "f32[144]", arg76_1: "f32[144]", arg77_1: "f32[144, 1, 3, 3]", arg78_1: "f32[144]", arg79_1: "f32[144]", arg80_1: "f32[144]", arg81_1: "f32[144]", arg82_1: "f32[6, 144, 1, 1]", arg83_1: "f32[6]", arg84_1: "f32[144, 6, 1, 1]", arg85_1: "f32[144]", arg86_1: "f32[24, 144, 1, 1]", arg87_1: "f32[24]", arg88_1: "f32[24]", arg89_1: "f32[24]", arg90_1: "f32[24]", arg91_1: "f32[144, 24, 1, 1]", arg92_1: "f32[144]", arg93_1: "f32[144]", arg94_1: "f32[144]", arg95_1: "f32[144]", arg96_1: "f32[144, 1, 5, 5]", arg97_1: "f32[144]", arg98_1: "f32[144]", arg99_1: "f32[144]", arg100_1: "f32[144]", arg101_1: "f32[6, 144, 1, 1]", arg102_1: "f32[6]", arg103_1: "f32[144, 6, 1, 1]", arg104_1: "f32[144]", arg105_1: "f32[40, 144, 1, 1]", arg106_1: "f32[40]", arg107_1: "f32[40]", arg108_1: "f32[40]", arg109_1: "f32[40]", arg110_1: "f32[240, 40, 1, 1]", arg111_1: "f32[240]", arg112_1: "f32[240]", arg113_1: "f32[240]", arg114_1: "f32[240]", arg115_1: "f32[240, 1, 5, 5]", arg116_1: "f32[240]", arg117_1: "f32[240]", arg118_1: "f32[240]", arg119_1: "f32[240]", arg120_1: "f32[10, 240, 1, 1]", arg121_1: "f32[10]", arg122_1: "f32[240, 10, 1, 1]", arg123_1: "f32[240]", arg124_1: "f32[40, 240, 1, 1]", arg125_1: "f32[40]", arg126_1: "f32[40]", arg127_1: "f32[40]", arg128_1: "f32[40]", arg129_1: "f32[240, 40, 1, 1]", arg130_1: "f32[240]", arg131_1: "f32[240]", arg132_1: "f32[240]", arg133_1: "f32[240]", arg134_1: "f32[240, 1, 5, 5]", arg135_1: "f32[240]", arg136_1: "f32[240]", arg137_1: "f32[240]", arg138_1: "f32[240]", arg139_1: "f32[10, 240, 1, 1]", arg140_1: "f32[10]", arg141_1: "f32[240, 10, 1, 1]", arg142_1: "f32[240]", arg143_1: "f32[40, 240, 1, 1]", arg144_1: "f32[40]", arg145_1: "f32[40]", arg146_1: "f32[40]", arg147_1: "f32[40]", arg148_1: "f32[240, 40, 1, 1]", arg149_1: "f32[240]", arg150_1: "f32[240]", arg151_1: "f32[240]", arg152_1: "f32[240]", arg153_1: "f32[240, 1, 3, 3]", arg154_1: "f32[240]", arg155_1: "f32[240]", arg156_1: "f32[240]", arg157_1: "f32[240]", arg158_1: "f32[10, 240, 1, 1]", arg159_1: "f32[10]", arg160_1: "f32[240, 10, 1, 1]", arg161_1: "f32[240]", arg162_1: "f32[80, 240, 1, 1]", arg163_1: "f32[80]", arg164_1: "f32[80]", arg165_1: "f32[80]", arg166_1: "f32[80]", arg167_1: "f32[480, 80, 1, 1]", arg168_1: "f32[480]", arg169_1: "f32[480]", arg170_1: "f32[480]", arg171_1: "f32[480]", arg172_1: "f32[480, 1, 3, 3]", arg173_1: "f32[480]", arg174_1: "f32[480]", arg175_1: "f32[480]", arg176_1: "f32[480]", arg177_1: "f32[20, 480, 1, 1]", arg178_1: "f32[20]", arg179_1: "f32[480, 20, 1, 1]", arg180_1: "f32[480]", arg181_1: "f32[80, 480, 1, 1]", arg182_1: "f32[80]", arg183_1: "f32[80]", arg184_1: "f32[80]", arg185_1: "f32[80]", arg186_1: "f32[480, 80, 1, 1]", arg187_1: "f32[480]", arg188_1: "f32[480]", arg189_1: "f32[480]", arg190_1: "f32[480]", arg191_1: "f32[480, 1, 3, 3]", arg192_1: "f32[480]", arg193_1: "f32[480]", arg194_1: "f32[480]", arg195_1: "f32[480]", arg196_1: "f32[20, 480, 1, 1]", arg197_1: "f32[20]", arg198_1: "f32[480, 20, 1, 1]", arg199_1: "f32[480]", arg200_1: "f32[80, 480, 1, 1]", arg201_1: "f32[80]", arg202_1: "f32[80]", arg203_1: "f32[80]", arg204_1: "f32[80]", arg205_1: "f32[480, 80, 1, 1]", arg206_1: "f32[480]", arg207_1: "f32[480]", arg208_1: "f32[480]", arg209_1: "f32[480]", arg210_1: "f32[480, 1, 3, 3]", arg211_1: "f32[480]", arg212_1: "f32[480]", arg213_1: "f32[480]", arg214_1: "f32[480]", arg215_1: "f32[20, 480, 1, 1]", arg216_1: "f32[20]", arg217_1: "f32[480, 20, 1, 1]", arg218_1: "f32[480]", arg219_1: "f32[80, 480, 1, 1]", arg220_1: "f32[80]", arg221_1: "f32[80]", arg222_1: "f32[80]", arg223_1: "f32[80]", arg224_1: "f32[480, 80, 1, 1]", arg225_1: "f32[480]", arg226_1: "f32[480]", arg227_1: "f32[480]", arg228_1: "f32[480]", arg229_1: "f32[480, 1, 5, 5]", arg230_1: "f32[480]", arg231_1: "f32[480]", arg232_1: "f32[480]", arg233_1: "f32[480]", arg234_1: "f32[20, 480, 1, 1]", arg235_1: "f32[20]", arg236_1: "f32[480, 20, 1, 1]", arg237_1: "f32[480]", arg238_1: "f32[112, 480, 1, 1]", arg239_1: "f32[112]", arg240_1: "f32[112]", arg241_1: "f32[112]", arg242_1: "f32[112]", arg243_1: "f32[672, 112, 1, 1]", arg244_1: "f32[672]", arg245_1: "f32[672]", arg246_1: "f32[672]", arg247_1: "f32[672]", arg248_1: "f32[672, 1, 5, 5]", arg249_1: "f32[672]", arg250_1: "f32[672]", arg251_1: "f32[672]", arg252_1: "f32[672]", arg253_1: "f32[28, 672, 1, 1]", arg254_1: "f32[28]", arg255_1: "f32[672, 28, 1, 1]", arg256_1: "f32[672]", arg257_1: "f32[112, 672, 1, 1]", arg258_1: "f32[112]", arg259_1: "f32[112]", arg260_1: "f32[112]", arg261_1: "f32[112]", arg262_1: "f32[672, 112, 1, 1]", arg263_1: "f32[672]", arg264_1: "f32[672]", arg265_1: "f32[672]", arg266_1: "f32[672]", arg267_1: "f32[672, 1, 5, 5]", arg268_1: "f32[672]", arg269_1: "f32[672]", arg270_1: "f32[672]", arg271_1: "f32[672]", arg272_1: "f32[28, 672, 1, 1]", arg273_1: "f32[28]", arg274_1: "f32[672, 28, 1, 1]", arg275_1: "f32[672]", arg276_1: "f32[112, 672, 1, 1]", arg277_1: "f32[112]", arg278_1: "f32[112]", arg279_1: "f32[112]", arg280_1: "f32[112]", arg281_1: "f32[672, 112, 1, 1]", arg282_1: "f32[672]", arg283_1: "f32[672]", arg284_1: "f32[672]", arg285_1: "f32[672]", arg286_1: "f32[672, 1, 5, 5]", arg287_1: "f32[672]", arg288_1: "f32[672]", arg289_1: "f32[672]", arg290_1: "f32[672]", arg291_1: "f32[28, 672, 1, 1]", arg292_1: "f32[28]", arg293_1: "f32[672, 28, 1, 1]", arg294_1: "f32[672]", arg295_1: "f32[112, 672, 1, 1]", arg296_1: "f32[112]", arg297_1: "f32[112]", arg298_1: "f32[112]", arg299_1: "f32[112]", arg300_1: "f32[672, 112, 1, 1]", arg301_1: "f32[672]", arg302_1: "f32[672]", arg303_1: "f32[672]", arg304_1: "f32[672]", arg305_1: "f32[672, 1, 5, 5]", arg306_1: "f32[672]", arg307_1: "f32[672]", arg308_1: "f32[672]", arg309_1: "f32[672]", arg310_1: "f32[28, 672, 1, 1]", arg311_1: "f32[28]", arg312_1: "f32[672, 28, 1, 1]", arg313_1: "f32[672]", arg314_1: "f32[192, 672, 1, 1]", arg315_1: "f32[192]", arg316_1: "f32[192]", arg317_1: "f32[192]", arg318_1: "f32[192]", arg319_1: "f32[1152, 192, 1, 1]", arg320_1: "f32[1152]", arg321_1: "f32[1152]", arg322_1: "f32[1152]", arg323_1: "f32[1152]", arg324_1: "f32[1152, 1, 5, 5]", arg325_1: "f32[1152]", arg326_1: "f32[1152]", arg327_1: "f32[1152]", arg328_1: "f32[1152]", arg329_1: "f32[48, 1152, 1, 1]", arg330_1: "f32[48]", arg331_1: "f32[1152, 48, 1, 1]", arg332_1: "f32[1152]", arg333_1: "f32[192, 1152, 1, 1]", arg334_1: "f32[192]", arg335_1: "f32[192]", arg336_1: "f32[192]", arg337_1: "f32[192]", arg338_1: "f32[1152, 192, 1, 1]", arg339_1: "f32[1152]", arg340_1: "f32[1152]", arg341_1: "f32[1152]", arg342_1: "f32[1152]", arg343_1: "f32[1152, 1, 5, 5]", arg344_1: "f32[1152]", arg345_1: "f32[1152]", arg346_1: "f32[1152]", arg347_1: "f32[1152]", arg348_1: "f32[48, 1152, 1, 1]", arg349_1: "f32[48]", arg350_1: "f32[1152, 48, 1, 1]", arg351_1: "f32[1152]", arg352_1: "f32[192, 1152, 1, 1]", arg353_1: "f32[192]", arg354_1: "f32[192]", arg355_1: "f32[192]", arg356_1: "f32[192]", arg357_1: "f32[1152, 192, 1, 1]", arg358_1: "f32[1152]", arg359_1: "f32[1152]", arg360_1: "f32[1152]", arg361_1: "f32[1152]", arg362_1: "f32[1152, 1, 5, 5]", arg363_1: "f32[1152]", arg364_1: "f32[1152]", arg365_1: "f32[1152]", arg366_1: "f32[1152]", arg367_1: "f32[48, 1152, 1, 1]", arg368_1: "f32[48]", arg369_1: "f32[1152, 48, 1, 1]", arg370_1: "f32[1152]", arg371_1: "f32[192, 1152, 1, 1]", arg372_1: "f32[192]", arg373_1: "f32[192]", arg374_1: "f32[192]", arg375_1: "f32[192]", arg376_1: "f32[1152, 192, 1, 1]", arg377_1: "f32[1152]", arg378_1: "f32[1152]", arg379_1: "f32[1152]", arg380_1: "f32[1152]", arg381_1: "f32[1152, 1, 5, 5]", arg382_1: "f32[1152]", arg383_1: "f32[1152]", arg384_1: "f32[1152]", arg385_1: "f32[1152]", arg386_1: "f32[48, 1152, 1, 1]", arg387_1: "f32[48]", arg388_1: "f32[1152, 48, 1, 1]", arg389_1: "f32[1152]", arg390_1: "f32[192, 1152, 1, 1]", arg391_1: "f32[192]", arg392_1: "f32[192]", arg393_1: "f32[192]", arg394_1: "f32[192]", arg395_1: "f32[1152, 192, 1, 1]", arg396_1: "f32[1152]", arg397_1: "f32[1152]", arg398_1: "f32[1152]", arg399_1: "f32[1152]", arg400_1: "f32[1152, 1, 3, 3]", arg401_1: "f32[1152]", arg402_1: "f32[1152]", arg403_1: "f32[1152]", arg404_1: "f32[1152]", arg405_1: "f32[48, 1152, 1, 1]", arg406_1: "f32[48]", arg407_1: "f32[1152, 48, 1, 1]", arg408_1: "f32[1152]", arg409_1: "f32[320, 1152, 1, 1]", arg410_1: "f32[320]", arg411_1: "f32[320]", arg412_1: "f32[320]", arg413_1: "f32[320]", arg414_1: "f32[1920, 320, 1, 1]", arg415_1: "f32[1920]", arg416_1: "f32[1920]", arg417_1: "f32[1920]", arg418_1: "f32[1920]", arg419_1: "f32[1920, 1, 3, 3]", arg420_1: "f32[1920]", arg421_1: "f32[1920]", arg422_1: "f32[1920]", arg423_1: "f32[1920]", arg424_1: "f32[80, 1920, 1, 1]", arg425_1: "f32[80]", arg426_1: "f32[1920, 80, 1, 1]", arg427_1: "f32[1920]", arg428_1: "f32[320, 1920, 1, 1]", arg429_1: "f32[320]", arg430_1: "f32[320]", arg431_1: "f32[320]", arg432_1: "f32[320]", arg433_1: "f32[1280, 320, 1, 1]", arg434_1: "f32[1280]", arg435_1: "f32[1280]", arg436_1: "f32[1280]", arg437_1: "f32[1280]", arg438_1: "f32[1000, 1280]", arg439_1: "f32[1000]"):
        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:334 in _forward_impl, code: x = self.features(x)
        convolution: "f32[1, 32, 120, 120]" = torch.ops.aten.convolution.default(arg1_1, arg0_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 1);  arg1_1 = arg0_1 = None
        unsqueeze: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg2_1, -1);  arg2_1 = None
        unsqueeze_1: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze, -1);  unsqueeze = None
        sub: "f32[1, 32, 120, 120]" = torch.ops.aten.sub.Tensor(convolution, unsqueeze_1);  convolution = unsqueeze_1 = None
        add: "f32[32]" = torch.ops.aten.add.Tensor(arg3_1, 1e-05);  arg3_1 = None
        rsqrt: "f32[32]" = torch.ops.aten.rsqrt.default(add);  add = None
        unsqueeze_2: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(rsqrt, -1);  rsqrt = None
        unsqueeze_3: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_2, -1);  unsqueeze_2 = None
        mul: "f32[1, 32, 120, 120]" = torch.ops.aten.mul.Tensor(sub, unsqueeze_3);  sub = unsqueeze_3 = None
        unsqueeze_4: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg4_1, -1);  arg4_1 = None
        unsqueeze_5: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_4, -1);  unsqueeze_4 = None
        mul_1: "f32[1, 32, 120, 120]" = torch.ops.aten.mul.Tensor(mul, unsqueeze_5);  mul = unsqueeze_5 = None
        unsqueeze_6: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg5_1, -1);  arg5_1 = None
        unsqueeze_7: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_6, -1);  unsqueeze_6 = None
        add_1: "f32[1, 32, 120, 120]" = torch.ops.aten.add.Tensor(mul_1, unsqueeze_7);  mul_1 = unsqueeze_7 = None
        neg: "f32[1, 32, 120, 120]" = torch.ops.aten.neg.default(add_1)
        exp: "f32[1, 32, 120, 120]" = torch.ops.aten.exp.default(neg);  neg = None
        add_2: "f32[1, 32, 120, 120]" = torch.ops.aten.add.Tensor(exp, 1);  exp = None
        div: "f32[1, 32, 120, 120]" = torch.ops.aten.div.Tensor(add_1, add_2);  add_1 = add_2 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_1: "f32[1, 32, 120, 120]" = torch.ops.aten.convolution.default(div, arg6_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 32);  div = arg6_1 = None
        unsqueeze_8: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg7_1, -1);  arg7_1 = None
        unsqueeze_9: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_8, -1);  unsqueeze_8 = None
        sub_1: "f32[1, 32, 120, 120]" = torch.ops.aten.sub.Tensor(convolution_1, unsqueeze_9);  convolution_1 = unsqueeze_9 = None
        add_3: "f32[32]" = torch.ops.aten.add.Tensor(arg8_1, 1e-05);  arg8_1 = None
        rsqrt_1: "f32[32]" = torch.ops.aten.rsqrt.default(add_3);  add_3 = None
        unsqueeze_10: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_1, -1);  rsqrt_1 = None
        unsqueeze_11: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_10, -1);  unsqueeze_10 = None
        mul_2: "f32[1, 32, 120, 120]" = torch.ops.aten.mul.Tensor(sub_1, unsqueeze_11);  sub_1 = unsqueeze_11 = None
        unsqueeze_12: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg9_1, -1);  arg9_1 = None
        unsqueeze_13: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_12, -1);  unsqueeze_12 = None
        mul_3: "f32[1, 32, 120, 120]" = torch.ops.aten.mul.Tensor(mul_2, unsqueeze_13);  mul_2 = unsqueeze_13 = None
        unsqueeze_14: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg10_1, -1);  arg10_1 = None
        unsqueeze_15: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_14, -1);  unsqueeze_14 = None
        add_4: "f32[1, 32, 120, 120]" = torch.ops.aten.add.Tensor(mul_3, unsqueeze_15);  mul_3 = unsqueeze_15 = None
        neg_1: "f32[1, 32, 120, 120]" = torch.ops.aten.neg.default(add_4)
        exp_1: "f32[1, 32, 120, 120]" = torch.ops.aten.exp.default(neg_1);  neg_1 = None
        add_5: "f32[1, 32, 120, 120]" = torch.ops.aten.add.Tensor(exp_1, 1);  exp_1 = None
        div_1: "f32[1, 32, 120, 120]" = torch.ops.aten.div.Tensor(add_4, add_5);  add_4 = add_5 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean: "f32[1, 32, 1, 1]" = torch.ops.aten.mean.dim(div_1, [-1, -2], True)

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:254 in _scale, code: scale = self.fc1(scale)
        convolution_2: "f32[1, 8, 1, 1]" = torch.ops.aten.convolution.default(mean, arg11_1, arg12_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mean = arg11_1 = arg12_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        neg_2: "f32[1, 8, 1, 1]" = torch.ops.aten.neg.default(convolution_2)
        exp_2: "f32[1, 8, 1, 1]" = torch.ops.aten.exp.default(neg_2);  neg_2 = None
        add_6: "f32[1, 8, 1, 1]" = torch.ops.aten.add.Tensor(exp_2, 1);  exp_2 = None
        div_2: "f32[1, 8, 1, 1]" = torch.ops.aten.div.Tensor(convolution_2, add_6);  convolution_2 = add_6 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:256 in _scale, code: scale = self.fc2(scale)
        convolution_3: "f32[1, 32, 1, 1]" = torch.ops.aten.convolution.default(div_2, arg13_1, arg14_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_2 = arg13_1 = arg14_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid: "f32[1, 32, 1, 1]" = torch.ops.aten.sigmoid.default(convolution_3);  convolution_3 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_4: "f32[1, 32, 120, 120]" = torch.ops.aten.mul.Tensor(sigmoid, div_1);  sigmoid = div_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_4: "f32[1, 16, 120, 120]" = torch.ops.aten.convolution.default(mul_4, arg15_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_4 = arg15_1 = None
        unsqueeze_16: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg16_1, -1);  arg16_1 = None
        unsqueeze_17: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_16, -1);  unsqueeze_16 = None
        sub_2: "f32[1, 16, 120, 120]" = torch.ops.aten.sub.Tensor(convolution_4, unsqueeze_17);  convolution_4 = unsqueeze_17 = None
        add_7: "f32[16]" = torch.ops.aten.add.Tensor(arg17_1, 1e-05);  arg17_1 = None
        rsqrt_2: "f32[16]" = torch.ops.aten.rsqrt.default(add_7);  add_7 = None
        unsqueeze_18: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_2, -1);  rsqrt_2 = None
        unsqueeze_19: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_18, -1);  unsqueeze_18 = None
        mul_5: "f32[1, 16, 120, 120]" = torch.ops.aten.mul.Tensor(sub_2, unsqueeze_19);  sub_2 = unsqueeze_19 = None
        unsqueeze_20: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg18_1, -1);  arg18_1 = None
        unsqueeze_21: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_20, -1);  unsqueeze_20 = None
        mul_6: "f32[1, 16, 120, 120]" = torch.ops.aten.mul.Tensor(mul_5, unsqueeze_21);  mul_5 = unsqueeze_21 = None
        unsqueeze_22: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg19_1, -1);  arg19_1 = None
        unsqueeze_23: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_22, -1);  unsqueeze_22 = None
        add_8: "f32[1, 16, 120, 120]" = torch.ops.aten.add.Tensor(mul_6, unsqueeze_23);  mul_6 = unsqueeze_23 = None
        convolution_5: "f32[1, 16, 120, 120]" = torch.ops.aten.convolution.default(add_8, arg20_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 16);  arg20_1 = None
        unsqueeze_24: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg21_1, -1);  arg21_1 = None
        unsqueeze_25: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_24, -1);  unsqueeze_24 = None
        sub_3: "f32[1, 16, 120, 120]" = torch.ops.aten.sub.Tensor(convolution_5, unsqueeze_25);  convolution_5 = unsqueeze_25 = None
        add_9: "f32[16]" = torch.ops.aten.add.Tensor(arg22_1, 1e-05);  arg22_1 = None
        rsqrt_3: "f32[16]" = torch.ops.aten.rsqrt.default(add_9);  add_9 = None
        unsqueeze_26: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_3, -1);  rsqrt_3 = None
        unsqueeze_27: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_26, -1);  unsqueeze_26 = None
        mul_7: "f32[1, 16, 120, 120]" = torch.ops.aten.mul.Tensor(sub_3, unsqueeze_27);  sub_3 = unsqueeze_27 = None
        unsqueeze_28: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg23_1, -1);  arg23_1 = None
        unsqueeze_29: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_28, -1);  unsqueeze_28 = None
        mul_8: "f32[1, 16, 120, 120]" = torch.ops.aten.mul.Tensor(mul_7, unsqueeze_29);  mul_7 = unsqueeze_29 = None
        unsqueeze_30: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg24_1, -1);  arg24_1 = None
        unsqueeze_31: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_30, -1);  unsqueeze_30 = None
        add_10: "f32[1, 16, 120, 120]" = torch.ops.aten.add.Tensor(mul_8, unsqueeze_31);  mul_8 = unsqueeze_31 = None
        neg_3: "f32[1, 16, 120, 120]" = torch.ops.aten.neg.default(add_10)
        exp_3: "f32[1, 16, 120, 120]" = torch.ops.aten.exp.default(neg_3);  neg_3 = None
        add_11: "f32[1, 16, 120, 120]" = torch.ops.aten.add.Tensor(exp_3, 1);  exp_3 = None
        div_3: "f32[1, 16, 120, 120]" = torch.ops.aten.div.Tensor(add_10, add_11);  add_10 = add_11 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_1: "f32[1, 16, 1, 1]" = torch.ops.aten.mean.dim(div_3, [-1, -2], True)

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:254 in _scale, code: scale = self.fc1(scale)
        convolution_6: "f32[1, 4, 1, 1]" = torch.ops.aten.convolution.default(mean_1, arg25_1, arg26_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mean_1 = arg25_1 = arg26_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        neg_4: "f32[1, 4, 1, 1]" = torch.ops.aten.neg.default(convolution_6)
        exp_4: "f32[1, 4, 1, 1]" = torch.ops.aten.exp.default(neg_4);  neg_4 = None
        add_12: "f32[1, 4, 1, 1]" = torch.ops.aten.add.Tensor(exp_4, 1);  exp_4 = None
        div_4: "f32[1, 4, 1, 1]" = torch.ops.aten.div.Tensor(convolution_6, add_12);  convolution_6 = add_12 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:256 in _scale, code: scale = self.fc2(scale)
        convolution_7: "f32[1, 16, 1, 1]" = torch.ops.aten.convolution.default(div_4, arg27_1, arg28_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_4 = arg27_1 = arg28_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_1: "f32[1, 16, 1, 1]" = torch.ops.aten.sigmoid.default(convolution_7);  convolution_7 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_9: "f32[1, 16, 120, 120]" = torch.ops.aten.mul.Tensor(sigmoid_1, div_3);  sigmoid_1 = div_3 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_8: "f32[1, 16, 120, 120]" = torch.ops.aten.convolution.default(mul_9, arg29_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_9 = arg29_1 = None
        unsqueeze_32: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg30_1, -1);  arg30_1 = None
        unsqueeze_33: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_32, -1);  unsqueeze_32 = None
        sub_4: "f32[1, 16, 120, 120]" = torch.ops.aten.sub.Tensor(convolution_8, unsqueeze_33);  convolution_8 = unsqueeze_33 = None
        add_13: "f32[16]" = torch.ops.aten.add.Tensor(arg31_1, 1e-05);  arg31_1 = None
        rsqrt_4: "f32[16]" = torch.ops.aten.rsqrt.default(add_13);  add_13 = None
        unsqueeze_34: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_4, -1);  rsqrt_4 = None
        unsqueeze_35: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_34, -1);  unsqueeze_34 = None
        mul_10: "f32[1, 16, 120, 120]" = torch.ops.aten.mul.Tensor(sub_4, unsqueeze_35);  sub_4 = unsqueeze_35 = None
        unsqueeze_36: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg32_1, -1);  arg32_1 = None
        unsqueeze_37: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_36, -1);  unsqueeze_36 = None
        mul_11: "f32[1, 16, 120, 120]" = torch.ops.aten.mul.Tensor(mul_10, unsqueeze_37);  mul_10 = unsqueeze_37 = None
        unsqueeze_38: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg33_1, -1);  arg33_1 = None
        unsqueeze_39: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_38, -1);  unsqueeze_38 = None
        add_14: "f32[1, 16, 120, 120]" = torch.ops.aten.add.Tensor(mul_11, unsqueeze_39);  mul_11 = unsqueeze_39 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:168 in forward, code: result += input
        add_15: "f32[1, 16, 120, 120]" = torch.ops.aten.add.Tensor(add_14, add_8);  add_14 = add_8 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_9: "f32[1, 96, 120, 120]" = torch.ops.aten.convolution.default(add_15, arg34_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_15 = arg34_1 = None
        unsqueeze_40: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg35_1, -1);  arg35_1 = None
        unsqueeze_41: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_40, -1);  unsqueeze_40 = None
        sub_5: "f32[1, 96, 120, 120]" = torch.ops.aten.sub.Tensor(convolution_9, unsqueeze_41);  convolution_9 = unsqueeze_41 = None
        add_16: "f32[96]" = torch.ops.aten.add.Tensor(arg36_1, 1e-05);  arg36_1 = None
        rsqrt_5: "f32[96]" = torch.ops.aten.rsqrt.default(add_16);  add_16 = None
        unsqueeze_42: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_5, -1);  rsqrt_5 = None
        unsqueeze_43: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_42, -1);  unsqueeze_42 = None
        mul_12: "f32[1, 96, 120, 120]" = torch.ops.aten.mul.Tensor(sub_5, unsqueeze_43);  sub_5 = unsqueeze_43 = None
        unsqueeze_44: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg37_1, -1);  arg37_1 = None
        unsqueeze_45: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_44, -1);  unsqueeze_44 = None
        mul_13: "f32[1, 96, 120, 120]" = torch.ops.aten.mul.Tensor(mul_12, unsqueeze_45);  mul_12 = unsqueeze_45 = None
        unsqueeze_46: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg38_1, -1);  arg38_1 = None
        unsqueeze_47: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_46, -1);  unsqueeze_46 = None
        add_17: "f32[1, 96, 120, 120]" = torch.ops.aten.add.Tensor(mul_13, unsqueeze_47);  mul_13 = unsqueeze_47 = None
        neg_5: "f32[1, 96, 120, 120]" = torch.ops.aten.neg.default(add_17)
        exp_5: "f32[1, 96, 120, 120]" = torch.ops.aten.exp.default(neg_5);  neg_5 = None
        add_18: "f32[1, 96, 120, 120]" = torch.ops.aten.add.Tensor(exp_5, 1);  exp_5 = None
        div_5: "f32[1, 96, 120, 120]" = torch.ops.aten.div.Tensor(add_17, add_18);  add_17 = add_18 = None
        convolution_10: "f32[1, 96, 60, 60]" = torch.ops.aten.convolution.default(div_5, arg39_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 96);  div_5 = arg39_1 = None
        unsqueeze_48: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg40_1, -1);  arg40_1 = None
        unsqueeze_49: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_48, -1);  unsqueeze_48 = None
        sub_6: "f32[1, 96, 60, 60]" = torch.ops.aten.sub.Tensor(convolution_10, unsqueeze_49);  convolution_10 = unsqueeze_49 = None
        add_19: "f32[96]" = torch.ops.aten.add.Tensor(arg41_1, 1e-05);  arg41_1 = None
        rsqrt_6: "f32[96]" = torch.ops.aten.rsqrt.default(add_19);  add_19 = None
        unsqueeze_50: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_6, -1);  rsqrt_6 = None
        unsqueeze_51: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_50, -1);  unsqueeze_50 = None
        mul_14: "f32[1, 96, 60, 60]" = torch.ops.aten.mul.Tensor(sub_6, unsqueeze_51);  sub_6 = unsqueeze_51 = None
        unsqueeze_52: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg42_1, -1);  arg42_1 = None
        unsqueeze_53: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_52, -1);  unsqueeze_52 = None
        mul_15: "f32[1, 96, 60, 60]" = torch.ops.aten.mul.Tensor(mul_14, unsqueeze_53);  mul_14 = unsqueeze_53 = None
        unsqueeze_54: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg43_1, -1);  arg43_1 = None
        unsqueeze_55: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_54, -1);  unsqueeze_54 = None
        add_20: "f32[1, 96, 60, 60]" = torch.ops.aten.add.Tensor(mul_15, unsqueeze_55);  mul_15 = unsqueeze_55 = None
        neg_6: "f32[1, 96, 60, 60]" = torch.ops.aten.neg.default(add_20)
        exp_6: "f32[1, 96, 60, 60]" = torch.ops.aten.exp.default(neg_6);  neg_6 = None
        add_21: "f32[1, 96, 60, 60]" = torch.ops.aten.add.Tensor(exp_6, 1);  exp_6 = None
        div_6: "f32[1, 96, 60, 60]" = torch.ops.aten.div.Tensor(add_20, add_21);  add_20 = add_21 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_2: "f32[1, 96, 1, 1]" = torch.ops.aten.mean.dim(div_6, [-1, -2], True)

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:254 in _scale, code: scale = self.fc1(scale)
        convolution_11: "f32[1, 4, 1, 1]" = torch.ops.aten.convolution.default(mean_2, arg44_1, arg45_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mean_2 = arg44_1 = arg45_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        neg_7: "f32[1, 4, 1, 1]" = torch.ops.aten.neg.default(convolution_11)
        exp_7: "f32[1, 4, 1, 1]" = torch.ops.aten.exp.default(neg_7);  neg_7 = None
        add_22: "f32[1, 4, 1, 1]" = torch.ops.aten.add.Tensor(exp_7, 1);  exp_7 = None
        div_7: "f32[1, 4, 1, 1]" = torch.ops.aten.div.Tensor(convolution_11, add_22);  convolution_11 = add_22 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:256 in _scale, code: scale = self.fc2(scale)
        convolution_12: "f32[1, 96, 1, 1]" = torch.ops.aten.convolution.default(div_7, arg46_1, arg47_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_7 = arg46_1 = arg47_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_2: "f32[1, 96, 1, 1]" = torch.ops.aten.sigmoid.default(convolution_12);  convolution_12 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_16: "f32[1, 96, 60, 60]" = torch.ops.aten.mul.Tensor(sigmoid_2, div_6);  sigmoid_2 = div_6 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_13: "f32[1, 24, 60, 60]" = torch.ops.aten.convolution.default(mul_16, arg48_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_16 = arg48_1 = None
        unsqueeze_56: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg49_1, -1);  arg49_1 = None
        unsqueeze_57: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_56, -1);  unsqueeze_56 = None
        sub_7: "f32[1, 24, 60, 60]" = torch.ops.aten.sub.Tensor(convolution_13, unsqueeze_57);  convolution_13 = unsqueeze_57 = None
        add_23: "f32[24]" = torch.ops.aten.add.Tensor(arg50_1, 1e-05);  arg50_1 = None
        rsqrt_7: "f32[24]" = torch.ops.aten.rsqrt.default(add_23);  add_23 = None
        unsqueeze_58: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_7, -1);  rsqrt_7 = None
        unsqueeze_59: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_58, -1);  unsqueeze_58 = None
        mul_17: "f32[1, 24, 60, 60]" = torch.ops.aten.mul.Tensor(sub_7, unsqueeze_59);  sub_7 = unsqueeze_59 = None
        unsqueeze_60: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg51_1, -1);  arg51_1 = None
        unsqueeze_61: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_60, -1);  unsqueeze_60 = None
        mul_18: "f32[1, 24, 60, 60]" = torch.ops.aten.mul.Tensor(mul_17, unsqueeze_61);  mul_17 = unsqueeze_61 = None
        unsqueeze_62: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg52_1, -1);  arg52_1 = None
        unsqueeze_63: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_62, -1);  unsqueeze_62 = None
        add_24: "f32[1, 24, 60, 60]" = torch.ops.aten.add.Tensor(mul_18, unsqueeze_63);  mul_18 = unsqueeze_63 = None
        convolution_14: "f32[1, 144, 60, 60]" = torch.ops.aten.convolution.default(add_24, arg53_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg53_1 = None
        unsqueeze_64: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(arg54_1, -1);  arg54_1 = None
        unsqueeze_65: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_64, -1);  unsqueeze_64 = None
        sub_8: "f32[1, 144, 60, 60]" = torch.ops.aten.sub.Tensor(convolution_14, unsqueeze_65);  convolution_14 = unsqueeze_65 = None
        add_25: "f32[144]" = torch.ops.aten.add.Tensor(arg55_1, 1e-05);  arg55_1 = None
        rsqrt_8: "f32[144]" = torch.ops.aten.rsqrt.default(add_25);  add_25 = None
        unsqueeze_66: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_8, -1);  rsqrt_8 = None
        unsqueeze_67: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_66, -1);  unsqueeze_66 = None
        mul_19: "f32[1, 144, 60, 60]" = torch.ops.aten.mul.Tensor(sub_8, unsqueeze_67);  sub_8 = unsqueeze_67 = None
        unsqueeze_68: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(arg56_1, -1);  arg56_1 = None
        unsqueeze_69: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_68, -1);  unsqueeze_68 = None
        mul_20: "f32[1, 144, 60, 60]" = torch.ops.aten.mul.Tensor(mul_19, unsqueeze_69);  mul_19 = unsqueeze_69 = None
        unsqueeze_70: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(arg57_1, -1);  arg57_1 = None
        unsqueeze_71: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_70, -1);  unsqueeze_70 = None
        add_26: "f32[1, 144, 60, 60]" = torch.ops.aten.add.Tensor(mul_20, unsqueeze_71);  mul_20 = unsqueeze_71 = None
        neg_8: "f32[1, 144, 60, 60]" = torch.ops.aten.neg.default(add_26)
        exp_8: "f32[1, 144, 60, 60]" = torch.ops.aten.exp.default(neg_8);  neg_8 = None
        add_27: "f32[1, 144, 60, 60]" = torch.ops.aten.add.Tensor(exp_8, 1);  exp_8 = None
        div_8: "f32[1, 144, 60, 60]" = torch.ops.aten.div.Tensor(add_26, add_27);  add_26 = add_27 = None
        convolution_15: "f32[1, 144, 60, 60]" = torch.ops.aten.convolution.default(div_8, arg58_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 144);  div_8 = arg58_1 = None
        unsqueeze_72: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(arg59_1, -1);  arg59_1 = None
        unsqueeze_73: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_72, -1);  unsqueeze_72 = None
        sub_9: "f32[1, 144, 60, 60]" = torch.ops.aten.sub.Tensor(convolution_15, unsqueeze_73);  convolution_15 = unsqueeze_73 = None
        add_28: "f32[144]" = torch.ops.aten.add.Tensor(arg60_1, 1e-05);  arg60_1 = None
        rsqrt_9: "f32[144]" = torch.ops.aten.rsqrt.default(add_28);  add_28 = None
        unsqueeze_74: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_9, -1);  rsqrt_9 = None
        unsqueeze_75: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_74, -1);  unsqueeze_74 = None
        mul_21: "f32[1, 144, 60, 60]" = torch.ops.aten.mul.Tensor(sub_9, unsqueeze_75);  sub_9 = unsqueeze_75 = None
        unsqueeze_76: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(arg61_1, -1);  arg61_1 = None
        unsqueeze_77: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_76, -1);  unsqueeze_76 = None
        mul_22: "f32[1, 144, 60, 60]" = torch.ops.aten.mul.Tensor(mul_21, unsqueeze_77);  mul_21 = unsqueeze_77 = None
        unsqueeze_78: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(arg62_1, -1);  arg62_1 = None
        unsqueeze_79: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_78, -1);  unsqueeze_78 = None
        add_29: "f32[1, 144, 60, 60]" = torch.ops.aten.add.Tensor(mul_22, unsqueeze_79);  mul_22 = unsqueeze_79 = None
        neg_9: "f32[1, 144, 60, 60]" = torch.ops.aten.neg.default(add_29)
        exp_9: "f32[1, 144, 60, 60]" = torch.ops.aten.exp.default(neg_9);  neg_9 = None
        add_30: "f32[1, 144, 60, 60]" = torch.ops.aten.add.Tensor(exp_9, 1);  exp_9 = None
        div_9: "f32[1, 144, 60, 60]" = torch.ops.aten.div.Tensor(add_29, add_30);  add_29 = add_30 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_3: "f32[1, 144, 1, 1]" = torch.ops.aten.mean.dim(div_9, [-1, -2], True)

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:254 in _scale, code: scale = self.fc1(scale)
        convolution_16: "f32[1, 6, 1, 1]" = torch.ops.aten.convolution.default(mean_3, arg63_1, arg64_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mean_3 = arg63_1 = arg64_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        neg_10: "f32[1, 6, 1, 1]" = torch.ops.aten.neg.default(convolution_16)
        exp_10: "f32[1, 6, 1, 1]" = torch.ops.aten.exp.default(neg_10);  neg_10 = None
        add_31: "f32[1, 6, 1, 1]" = torch.ops.aten.add.Tensor(exp_10, 1);  exp_10 = None
        div_10: "f32[1, 6, 1, 1]" = torch.ops.aten.div.Tensor(convolution_16, add_31);  convolution_16 = add_31 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:256 in _scale, code: scale = self.fc2(scale)
        convolution_17: "f32[1, 144, 1, 1]" = torch.ops.aten.convolution.default(div_10, arg65_1, arg66_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_10 = arg65_1 = arg66_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_3: "f32[1, 144, 1, 1]" = torch.ops.aten.sigmoid.default(convolution_17);  convolution_17 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_23: "f32[1, 144, 60, 60]" = torch.ops.aten.mul.Tensor(sigmoid_3, div_9);  sigmoid_3 = div_9 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_18: "f32[1, 24, 60, 60]" = torch.ops.aten.convolution.default(mul_23, arg67_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_23 = arg67_1 = None
        unsqueeze_80: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg68_1, -1);  arg68_1 = None
        unsqueeze_81: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_80, -1);  unsqueeze_80 = None
        sub_10: "f32[1, 24, 60, 60]" = torch.ops.aten.sub.Tensor(convolution_18, unsqueeze_81);  convolution_18 = unsqueeze_81 = None
        add_32: "f32[24]" = torch.ops.aten.add.Tensor(arg69_1, 1e-05);  arg69_1 = None
        rsqrt_10: "f32[24]" = torch.ops.aten.rsqrt.default(add_32);  add_32 = None
        unsqueeze_82: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_10, -1);  rsqrt_10 = None
        unsqueeze_83: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_82, -1);  unsqueeze_82 = None
        mul_24: "f32[1, 24, 60, 60]" = torch.ops.aten.mul.Tensor(sub_10, unsqueeze_83);  sub_10 = unsqueeze_83 = None
        unsqueeze_84: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg70_1, -1);  arg70_1 = None
        unsqueeze_85: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_84, -1);  unsqueeze_84 = None
        mul_25: "f32[1, 24, 60, 60]" = torch.ops.aten.mul.Tensor(mul_24, unsqueeze_85);  mul_24 = unsqueeze_85 = None
        unsqueeze_86: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg71_1, -1);  arg71_1 = None
        unsqueeze_87: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_86, -1);  unsqueeze_86 = None
        add_33: "f32[1, 24, 60, 60]" = torch.ops.aten.add.Tensor(mul_25, unsqueeze_87);  mul_25 = unsqueeze_87 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:168 in forward, code: result += input
        add_34: "f32[1, 24, 60, 60]" = torch.ops.aten.add.Tensor(add_33, add_24);  add_33 = add_24 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_19: "f32[1, 144, 60, 60]" = torch.ops.aten.convolution.default(add_34, arg72_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg72_1 = None
        unsqueeze_88: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(arg73_1, -1);  arg73_1 = None
        unsqueeze_89: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_88, -1);  unsqueeze_88 = None
        sub_11: "f32[1, 144, 60, 60]" = torch.ops.aten.sub.Tensor(convolution_19, unsqueeze_89);  convolution_19 = unsqueeze_89 = None
        add_35: "f32[144]" = torch.ops.aten.add.Tensor(arg74_1, 1e-05);  arg74_1 = None
        rsqrt_11: "f32[144]" = torch.ops.aten.rsqrt.default(add_35);  add_35 = None
        unsqueeze_90: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_11, -1);  rsqrt_11 = None
        unsqueeze_91: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_90, -1);  unsqueeze_90 = None
        mul_26: "f32[1, 144, 60, 60]" = torch.ops.aten.mul.Tensor(sub_11, unsqueeze_91);  sub_11 = unsqueeze_91 = None
        unsqueeze_92: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(arg75_1, -1);  arg75_1 = None
        unsqueeze_93: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_92, -1);  unsqueeze_92 = None
        mul_27: "f32[1, 144, 60, 60]" = torch.ops.aten.mul.Tensor(mul_26, unsqueeze_93);  mul_26 = unsqueeze_93 = None
        unsqueeze_94: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(arg76_1, -1);  arg76_1 = None
        unsqueeze_95: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_94, -1);  unsqueeze_94 = None
        add_36: "f32[1, 144, 60, 60]" = torch.ops.aten.add.Tensor(mul_27, unsqueeze_95);  mul_27 = unsqueeze_95 = None
        neg_11: "f32[1, 144, 60, 60]" = torch.ops.aten.neg.default(add_36)
        exp_11: "f32[1, 144, 60, 60]" = torch.ops.aten.exp.default(neg_11);  neg_11 = None
        add_37: "f32[1, 144, 60, 60]" = torch.ops.aten.add.Tensor(exp_11, 1);  exp_11 = None
        div_11: "f32[1, 144, 60, 60]" = torch.ops.aten.div.Tensor(add_36, add_37);  add_36 = add_37 = None
        convolution_20: "f32[1, 144, 60, 60]" = torch.ops.aten.convolution.default(div_11, arg77_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 144);  div_11 = arg77_1 = None
        unsqueeze_96: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(arg78_1, -1);  arg78_1 = None
        unsqueeze_97: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_96, -1);  unsqueeze_96 = None
        sub_12: "f32[1, 144, 60, 60]" = torch.ops.aten.sub.Tensor(convolution_20, unsqueeze_97);  convolution_20 = unsqueeze_97 = None
        add_38: "f32[144]" = torch.ops.aten.add.Tensor(arg79_1, 1e-05);  arg79_1 = None
        rsqrt_12: "f32[144]" = torch.ops.aten.rsqrt.default(add_38);  add_38 = None
        unsqueeze_98: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_12, -1);  rsqrt_12 = None
        unsqueeze_99: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_98, -1);  unsqueeze_98 = None
        mul_28: "f32[1, 144, 60, 60]" = torch.ops.aten.mul.Tensor(sub_12, unsqueeze_99);  sub_12 = unsqueeze_99 = None
        unsqueeze_100: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(arg80_1, -1);  arg80_1 = None
        unsqueeze_101: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_100, -1);  unsqueeze_100 = None
        mul_29: "f32[1, 144, 60, 60]" = torch.ops.aten.mul.Tensor(mul_28, unsqueeze_101);  mul_28 = unsqueeze_101 = None
        unsqueeze_102: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(arg81_1, -1);  arg81_1 = None
        unsqueeze_103: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_102, -1);  unsqueeze_102 = None
        add_39: "f32[1, 144, 60, 60]" = torch.ops.aten.add.Tensor(mul_29, unsqueeze_103);  mul_29 = unsqueeze_103 = None
        neg_12: "f32[1, 144, 60, 60]" = torch.ops.aten.neg.default(add_39)
        exp_12: "f32[1, 144, 60, 60]" = torch.ops.aten.exp.default(neg_12);  neg_12 = None
        add_40: "f32[1, 144, 60, 60]" = torch.ops.aten.add.Tensor(exp_12, 1);  exp_12 = None
        div_12: "f32[1, 144, 60, 60]" = torch.ops.aten.div.Tensor(add_39, add_40);  add_39 = add_40 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_4: "f32[1, 144, 1, 1]" = torch.ops.aten.mean.dim(div_12, [-1, -2], True)

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:254 in _scale, code: scale = self.fc1(scale)
        convolution_21: "f32[1, 6, 1, 1]" = torch.ops.aten.convolution.default(mean_4, arg82_1, arg83_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mean_4 = arg82_1 = arg83_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        neg_13: "f32[1, 6, 1, 1]" = torch.ops.aten.neg.default(convolution_21)
        exp_13: "f32[1, 6, 1, 1]" = torch.ops.aten.exp.default(neg_13);  neg_13 = None
        add_41: "f32[1, 6, 1, 1]" = torch.ops.aten.add.Tensor(exp_13, 1);  exp_13 = None
        div_13: "f32[1, 6, 1, 1]" = torch.ops.aten.div.Tensor(convolution_21, add_41);  convolution_21 = add_41 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:256 in _scale, code: scale = self.fc2(scale)
        convolution_22: "f32[1, 144, 1, 1]" = torch.ops.aten.convolution.default(div_13, arg84_1, arg85_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_13 = arg84_1 = arg85_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_4: "f32[1, 144, 1, 1]" = torch.ops.aten.sigmoid.default(convolution_22);  convolution_22 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_30: "f32[1, 144, 60, 60]" = torch.ops.aten.mul.Tensor(sigmoid_4, div_12);  sigmoid_4 = div_12 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_23: "f32[1, 24, 60, 60]" = torch.ops.aten.convolution.default(mul_30, arg86_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_30 = arg86_1 = None
        unsqueeze_104: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg87_1, -1);  arg87_1 = None
        unsqueeze_105: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_104, -1);  unsqueeze_104 = None
        sub_13: "f32[1, 24, 60, 60]" = torch.ops.aten.sub.Tensor(convolution_23, unsqueeze_105);  convolution_23 = unsqueeze_105 = None
        add_42: "f32[24]" = torch.ops.aten.add.Tensor(arg88_1, 1e-05);  arg88_1 = None
        rsqrt_13: "f32[24]" = torch.ops.aten.rsqrt.default(add_42);  add_42 = None
        unsqueeze_106: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_13, -1);  rsqrt_13 = None
        unsqueeze_107: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_106, -1);  unsqueeze_106 = None
        mul_31: "f32[1, 24, 60, 60]" = torch.ops.aten.mul.Tensor(sub_13, unsqueeze_107);  sub_13 = unsqueeze_107 = None
        unsqueeze_108: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg89_1, -1);  arg89_1 = None
        unsqueeze_109: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_108, -1);  unsqueeze_108 = None
        mul_32: "f32[1, 24, 60, 60]" = torch.ops.aten.mul.Tensor(mul_31, unsqueeze_109);  mul_31 = unsqueeze_109 = None
        unsqueeze_110: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg90_1, -1);  arg90_1 = None
        unsqueeze_111: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_110, -1);  unsqueeze_110 = None
        add_43: "f32[1, 24, 60, 60]" = torch.ops.aten.add.Tensor(mul_32, unsqueeze_111);  mul_32 = unsqueeze_111 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:168 in forward, code: result += input
        add_44: "f32[1, 24, 60, 60]" = torch.ops.aten.add.Tensor(add_43, add_34);  add_43 = add_34 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_24: "f32[1, 144, 60, 60]" = torch.ops.aten.convolution.default(add_44, arg91_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_44 = arg91_1 = None
        unsqueeze_112: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(arg92_1, -1);  arg92_1 = None
        unsqueeze_113: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_112, -1);  unsqueeze_112 = None
        sub_14: "f32[1, 144, 60, 60]" = torch.ops.aten.sub.Tensor(convolution_24, unsqueeze_113);  convolution_24 = unsqueeze_113 = None
        add_45: "f32[144]" = torch.ops.aten.add.Tensor(arg93_1, 1e-05);  arg93_1 = None
        rsqrt_14: "f32[144]" = torch.ops.aten.rsqrt.default(add_45);  add_45 = None
        unsqueeze_114: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_14, -1);  rsqrt_14 = None
        unsqueeze_115: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_114, -1);  unsqueeze_114 = None
        mul_33: "f32[1, 144, 60, 60]" = torch.ops.aten.mul.Tensor(sub_14, unsqueeze_115);  sub_14 = unsqueeze_115 = None
        unsqueeze_116: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(arg94_1, -1);  arg94_1 = None
        unsqueeze_117: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_116, -1);  unsqueeze_116 = None
        mul_34: "f32[1, 144, 60, 60]" = torch.ops.aten.mul.Tensor(mul_33, unsqueeze_117);  mul_33 = unsqueeze_117 = None
        unsqueeze_118: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(arg95_1, -1);  arg95_1 = None
        unsqueeze_119: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_118, -1);  unsqueeze_118 = None
        add_46: "f32[1, 144, 60, 60]" = torch.ops.aten.add.Tensor(mul_34, unsqueeze_119);  mul_34 = unsqueeze_119 = None
        neg_14: "f32[1, 144, 60, 60]" = torch.ops.aten.neg.default(add_46)
        exp_14: "f32[1, 144, 60, 60]" = torch.ops.aten.exp.default(neg_14);  neg_14 = None
        add_47: "f32[1, 144, 60, 60]" = torch.ops.aten.add.Tensor(exp_14, 1);  exp_14 = None
        div_14: "f32[1, 144, 60, 60]" = torch.ops.aten.div.Tensor(add_46, add_47);  add_46 = add_47 = None
        convolution_25: "f32[1, 144, 30, 30]" = torch.ops.aten.convolution.default(div_14, arg96_1, None, [2, 2], [2, 2], [1, 1], False, [0, 0], 144);  div_14 = arg96_1 = None
        unsqueeze_120: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(arg97_1, -1);  arg97_1 = None
        unsqueeze_121: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_120, -1);  unsqueeze_120 = None
        sub_15: "f32[1, 144, 30, 30]" = torch.ops.aten.sub.Tensor(convolution_25, unsqueeze_121);  convolution_25 = unsqueeze_121 = None
        add_48: "f32[144]" = torch.ops.aten.add.Tensor(arg98_1, 1e-05);  arg98_1 = None
        rsqrt_15: "f32[144]" = torch.ops.aten.rsqrt.default(add_48);  add_48 = None
        unsqueeze_122: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_15, -1);  rsqrt_15 = None
        unsqueeze_123: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_122, -1);  unsqueeze_122 = None
        mul_35: "f32[1, 144, 30, 30]" = torch.ops.aten.mul.Tensor(sub_15, unsqueeze_123);  sub_15 = unsqueeze_123 = None
        unsqueeze_124: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(arg99_1, -1);  arg99_1 = None
        unsqueeze_125: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_124, -1);  unsqueeze_124 = None
        mul_36: "f32[1, 144, 30, 30]" = torch.ops.aten.mul.Tensor(mul_35, unsqueeze_125);  mul_35 = unsqueeze_125 = None
        unsqueeze_126: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(arg100_1, -1);  arg100_1 = None
        unsqueeze_127: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_126, -1);  unsqueeze_126 = None
        add_49: "f32[1, 144, 30, 30]" = torch.ops.aten.add.Tensor(mul_36, unsqueeze_127);  mul_36 = unsqueeze_127 = None
        neg_15: "f32[1, 144, 30, 30]" = torch.ops.aten.neg.default(add_49)
        exp_15: "f32[1, 144, 30, 30]" = torch.ops.aten.exp.default(neg_15);  neg_15 = None
        add_50: "f32[1, 144, 30, 30]" = torch.ops.aten.add.Tensor(exp_15, 1);  exp_15 = None
        div_15: "f32[1, 144, 30, 30]" = torch.ops.aten.div.Tensor(add_49, add_50);  add_49 = add_50 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_5: "f32[1, 144, 1, 1]" = torch.ops.aten.mean.dim(div_15, [-1, -2], True)

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:254 in _scale, code: scale = self.fc1(scale)
        convolution_26: "f32[1, 6, 1, 1]" = torch.ops.aten.convolution.default(mean_5, arg101_1, arg102_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mean_5 = arg101_1 = arg102_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        neg_16: "f32[1, 6, 1, 1]" = torch.ops.aten.neg.default(convolution_26)
        exp_16: "f32[1, 6, 1, 1]" = torch.ops.aten.exp.default(neg_16);  neg_16 = None
        add_51: "f32[1, 6, 1, 1]" = torch.ops.aten.add.Tensor(exp_16, 1);  exp_16 = None
        div_16: "f32[1, 6, 1, 1]" = torch.ops.aten.div.Tensor(convolution_26, add_51);  convolution_26 = add_51 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:256 in _scale, code: scale = self.fc2(scale)
        convolution_27: "f32[1, 144, 1, 1]" = torch.ops.aten.convolution.default(div_16, arg103_1, arg104_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_16 = arg103_1 = arg104_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_5: "f32[1, 144, 1, 1]" = torch.ops.aten.sigmoid.default(convolution_27);  convolution_27 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_37: "f32[1, 144, 30, 30]" = torch.ops.aten.mul.Tensor(sigmoid_5, div_15);  sigmoid_5 = div_15 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_28: "f32[1, 40, 30, 30]" = torch.ops.aten.convolution.default(mul_37, arg105_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_37 = arg105_1 = None
        unsqueeze_128: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg106_1, -1);  arg106_1 = None
        unsqueeze_129: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_128, -1);  unsqueeze_128 = None
        sub_16: "f32[1, 40, 30, 30]" = torch.ops.aten.sub.Tensor(convolution_28, unsqueeze_129);  convolution_28 = unsqueeze_129 = None
        add_52: "f32[40]" = torch.ops.aten.add.Tensor(arg107_1, 1e-05);  arg107_1 = None
        rsqrt_16: "f32[40]" = torch.ops.aten.rsqrt.default(add_52);  add_52 = None
        unsqueeze_130: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_16, -1);  rsqrt_16 = None
        unsqueeze_131: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_130, -1);  unsqueeze_130 = None
        mul_38: "f32[1, 40, 30, 30]" = torch.ops.aten.mul.Tensor(sub_16, unsqueeze_131);  sub_16 = unsqueeze_131 = None
        unsqueeze_132: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg108_1, -1);  arg108_1 = None
        unsqueeze_133: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_132, -1);  unsqueeze_132 = None
        mul_39: "f32[1, 40, 30, 30]" = torch.ops.aten.mul.Tensor(mul_38, unsqueeze_133);  mul_38 = unsqueeze_133 = None
        unsqueeze_134: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg109_1, -1);  arg109_1 = None
        unsqueeze_135: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_134, -1);  unsqueeze_134 = None
        add_53: "f32[1, 40, 30, 30]" = torch.ops.aten.add.Tensor(mul_39, unsqueeze_135);  mul_39 = unsqueeze_135 = None
        convolution_29: "f32[1, 240, 30, 30]" = torch.ops.aten.convolution.default(add_53, arg110_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg110_1 = None
        unsqueeze_136: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg111_1, -1);  arg111_1 = None
        unsqueeze_137: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_136, -1);  unsqueeze_136 = None
        sub_17: "f32[1, 240, 30, 30]" = torch.ops.aten.sub.Tensor(convolution_29, unsqueeze_137);  convolution_29 = unsqueeze_137 = None
        add_54: "f32[240]" = torch.ops.aten.add.Tensor(arg112_1, 1e-05);  arg112_1 = None
        rsqrt_17: "f32[240]" = torch.ops.aten.rsqrt.default(add_54);  add_54 = None
        unsqueeze_138: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_17, -1);  rsqrt_17 = None
        unsqueeze_139: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_138, -1);  unsqueeze_138 = None
        mul_40: "f32[1, 240, 30, 30]" = torch.ops.aten.mul.Tensor(sub_17, unsqueeze_139);  sub_17 = unsqueeze_139 = None
        unsqueeze_140: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg113_1, -1);  arg113_1 = None
        unsqueeze_141: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_140, -1);  unsqueeze_140 = None
        mul_41: "f32[1, 240, 30, 30]" = torch.ops.aten.mul.Tensor(mul_40, unsqueeze_141);  mul_40 = unsqueeze_141 = None
        unsqueeze_142: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg114_1, -1);  arg114_1 = None
        unsqueeze_143: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_142, -1);  unsqueeze_142 = None
        add_55: "f32[1, 240, 30, 30]" = torch.ops.aten.add.Tensor(mul_41, unsqueeze_143);  mul_41 = unsqueeze_143 = None
        neg_17: "f32[1, 240, 30, 30]" = torch.ops.aten.neg.default(add_55)
        exp_17: "f32[1, 240, 30, 30]" = torch.ops.aten.exp.default(neg_17);  neg_17 = None
        add_56: "f32[1, 240, 30, 30]" = torch.ops.aten.add.Tensor(exp_17, 1);  exp_17 = None
        div_17: "f32[1, 240, 30, 30]" = torch.ops.aten.div.Tensor(add_55, add_56);  add_55 = add_56 = None
        convolution_30: "f32[1, 240, 30, 30]" = torch.ops.aten.convolution.default(div_17, arg115_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 240);  div_17 = arg115_1 = None
        unsqueeze_144: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg116_1, -1);  arg116_1 = None
        unsqueeze_145: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_144, -1);  unsqueeze_144 = None
        sub_18: "f32[1, 240, 30, 30]" = torch.ops.aten.sub.Tensor(convolution_30, unsqueeze_145);  convolution_30 = unsqueeze_145 = None
        add_57: "f32[240]" = torch.ops.aten.add.Tensor(arg117_1, 1e-05);  arg117_1 = None
        rsqrt_18: "f32[240]" = torch.ops.aten.rsqrt.default(add_57);  add_57 = None
        unsqueeze_146: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_18, -1);  rsqrt_18 = None
        unsqueeze_147: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_146, -1);  unsqueeze_146 = None
        mul_42: "f32[1, 240, 30, 30]" = torch.ops.aten.mul.Tensor(sub_18, unsqueeze_147);  sub_18 = unsqueeze_147 = None
        unsqueeze_148: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg118_1, -1);  arg118_1 = None
        unsqueeze_149: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_148, -1);  unsqueeze_148 = None
        mul_43: "f32[1, 240, 30, 30]" = torch.ops.aten.mul.Tensor(mul_42, unsqueeze_149);  mul_42 = unsqueeze_149 = None
        unsqueeze_150: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg119_1, -1);  arg119_1 = None
        unsqueeze_151: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_150, -1);  unsqueeze_150 = None
        add_58: "f32[1, 240, 30, 30]" = torch.ops.aten.add.Tensor(mul_43, unsqueeze_151);  mul_43 = unsqueeze_151 = None
        neg_18: "f32[1, 240, 30, 30]" = torch.ops.aten.neg.default(add_58)
        exp_18: "f32[1, 240, 30, 30]" = torch.ops.aten.exp.default(neg_18);  neg_18 = None
        add_59: "f32[1, 240, 30, 30]" = torch.ops.aten.add.Tensor(exp_18, 1);  exp_18 = None
        div_18: "f32[1, 240, 30, 30]" = torch.ops.aten.div.Tensor(add_58, add_59);  add_58 = add_59 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_6: "f32[1, 240, 1, 1]" = torch.ops.aten.mean.dim(div_18, [-1, -2], True)

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:254 in _scale, code: scale = self.fc1(scale)
        convolution_31: "f32[1, 10, 1, 1]" = torch.ops.aten.convolution.default(mean_6, arg120_1, arg121_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mean_6 = arg120_1 = arg121_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        neg_19: "f32[1, 10, 1, 1]" = torch.ops.aten.neg.default(convolution_31)
        exp_19: "f32[1, 10, 1, 1]" = torch.ops.aten.exp.default(neg_19);  neg_19 = None
        add_60: "f32[1, 10, 1, 1]" = torch.ops.aten.add.Tensor(exp_19, 1);  exp_19 = None
        div_19: "f32[1, 10, 1, 1]" = torch.ops.aten.div.Tensor(convolution_31, add_60);  convolution_31 = add_60 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:256 in _scale, code: scale = self.fc2(scale)
        convolution_32: "f32[1, 240, 1, 1]" = torch.ops.aten.convolution.default(div_19, arg122_1, arg123_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_19 = arg122_1 = arg123_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_6: "f32[1, 240, 1, 1]" = torch.ops.aten.sigmoid.default(convolution_32);  convolution_32 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_44: "f32[1, 240, 30, 30]" = torch.ops.aten.mul.Tensor(sigmoid_6, div_18);  sigmoid_6 = div_18 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_33: "f32[1, 40, 30, 30]" = torch.ops.aten.convolution.default(mul_44, arg124_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_44 = arg124_1 = None
        unsqueeze_152: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg125_1, -1);  arg125_1 = None
        unsqueeze_153: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_152, -1);  unsqueeze_152 = None
        sub_19: "f32[1, 40, 30, 30]" = torch.ops.aten.sub.Tensor(convolution_33, unsqueeze_153);  convolution_33 = unsqueeze_153 = None
        add_61: "f32[40]" = torch.ops.aten.add.Tensor(arg126_1, 1e-05);  arg126_1 = None
        rsqrt_19: "f32[40]" = torch.ops.aten.rsqrt.default(add_61);  add_61 = None
        unsqueeze_154: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_19, -1);  rsqrt_19 = None
        unsqueeze_155: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_154, -1);  unsqueeze_154 = None
        mul_45: "f32[1, 40, 30, 30]" = torch.ops.aten.mul.Tensor(sub_19, unsqueeze_155);  sub_19 = unsqueeze_155 = None
        unsqueeze_156: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg127_1, -1);  arg127_1 = None
        unsqueeze_157: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_156, -1);  unsqueeze_156 = None
        mul_46: "f32[1, 40, 30, 30]" = torch.ops.aten.mul.Tensor(mul_45, unsqueeze_157);  mul_45 = unsqueeze_157 = None
        unsqueeze_158: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg128_1, -1);  arg128_1 = None
        unsqueeze_159: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_158, -1);  unsqueeze_158 = None
        add_62: "f32[1, 40, 30, 30]" = torch.ops.aten.add.Tensor(mul_46, unsqueeze_159);  mul_46 = unsqueeze_159 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:168 in forward, code: result += input
        add_63: "f32[1, 40, 30, 30]" = torch.ops.aten.add.Tensor(add_62, add_53);  add_62 = add_53 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_34: "f32[1, 240, 30, 30]" = torch.ops.aten.convolution.default(add_63, arg129_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg129_1 = None
        unsqueeze_160: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg130_1, -1);  arg130_1 = None
        unsqueeze_161: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_160, -1);  unsqueeze_160 = None
        sub_20: "f32[1, 240, 30, 30]" = torch.ops.aten.sub.Tensor(convolution_34, unsqueeze_161);  convolution_34 = unsqueeze_161 = None
        add_64: "f32[240]" = torch.ops.aten.add.Tensor(arg131_1, 1e-05);  arg131_1 = None
        rsqrt_20: "f32[240]" = torch.ops.aten.rsqrt.default(add_64);  add_64 = None
        unsqueeze_162: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_20, -1);  rsqrt_20 = None
        unsqueeze_163: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_162, -1);  unsqueeze_162 = None
        mul_47: "f32[1, 240, 30, 30]" = torch.ops.aten.mul.Tensor(sub_20, unsqueeze_163);  sub_20 = unsqueeze_163 = None
        unsqueeze_164: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg132_1, -1);  arg132_1 = None
        unsqueeze_165: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_164, -1);  unsqueeze_164 = None
        mul_48: "f32[1, 240, 30, 30]" = torch.ops.aten.mul.Tensor(mul_47, unsqueeze_165);  mul_47 = unsqueeze_165 = None
        unsqueeze_166: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg133_1, -1);  arg133_1 = None
        unsqueeze_167: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_166, -1);  unsqueeze_166 = None
        add_65: "f32[1, 240, 30, 30]" = torch.ops.aten.add.Tensor(mul_48, unsqueeze_167);  mul_48 = unsqueeze_167 = None
        neg_20: "f32[1, 240, 30, 30]" = torch.ops.aten.neg.default(add_65)
        exp_20: "f32[1, 240, 30, 30]" = torch.ops.aten.exp.default(neg_20);  neg_20 = None
        add_66: "f32[1, 240, 30, 30]" = torch.ops.aten.add.Tensor(exp_20, 1);  exp_20 = None
        div_20: "f32[1, 240, 30, 30]" = torch.ops.aten.div.Tensor(add_65, add_66);  add_65 = add_66 = None
        convolution_35: "f32[1, 240, 30, 30]" = torch.ops.aten.convolution.default(div_20, arg134_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 240);  div_20 = arg134_1 = None
        unsqueeze_168: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg135_1, -1);  arg135_1 = None
        unsqueeze_169: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_168, -1);  unsqueeze_168 = None
        sub_21: "f32[1, 240, 30, 30]" = torch.ops.aten.sub.Tensor(convolution_35, unsqueeze_169);  convolution_35 = unsqueeze_169 = None
        add_67: "f32[240]" = torch.ops.aten.add.Tensor(arg136_1, 1e-05);  arg136_1 = None
        rsqrt_21: "f32[240]" = torch.ops.aten.rsqrt.default(add_67);  add_67 = None
        unsqueeze_170: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_21, -1);  rsqrt_21 = None
        unsqueeze_171: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_170, -1);  unsqueeze_170 = None
        mul_49: "f32[1, 240, 30, 30]" = torch.ops.aten.mul.Tensor(sub_21, unsqueeze_171);  sub_21 = unsqueeze_171 = None
        unsqueeze_172: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg137_1, -1);  arg137_1 = None
        unsqueeze_173: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_172, -1);  unsqueeze_172 = None
        mul_50: "f32[1, 240, 30, 30]" = torch.ops.aten.mul.Tensor(mul_49, unsqueeze_173);  mul_49 = unsqueeze_173 = None
        unsqueeze_174: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg138_1, -1);  arg138_1 = None
        unsqueeze_175: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_174, -1);  unsqueeze_174 = None
        add_68: "f32[1, 240, 30, 30]" = torch.ops.aten.add.Tensor(mul_50, unsqueeze_175);  mul_50 = unsqueeze_175 = None
        neg_21: "f32[1, 240, 30, 30]" = torch.ops.aten.neg.default(add_68)
        exp_21: "f32[1, 240, 30, 30]" = torch.ops.aten.exp.default(neg_21);  neg_21 = None
        add_69: "f32[1, 240, 30, 30]" = torch.ops.aten.add.Tensor(exp_21, 1);  exp_21 = None
        div_21: "f32[1, 240, 30, 30]" = torch.ops.aten.div.Tensor(add_68, add_69);  add_68 = add_69 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_7: "f32[1, 240, 1, 1]" = torch.ops.aten.mean.dim(div_21, [-1, -2], True)

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:254 in _scale, code: scale = self.fc1(scale)
        convolution_36: "f32[1, 10, 1, 1]" = torch.ops.aten.convolution.default(mean_7, arg139_1, arg140_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mean_7 = arg139_1 = arg140_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        neg_22: "f32[1, 10, 1, 1]" = torch.ops.aten.neg.default(convolution_36)
        exp_22: "f32[1, 10, 1, 1]" = torch.ops.aten.exp.default(neg_22);  neg_22 = None
        add_70: "f32[1, 10, 1, 1]" = torch.ops.aten.add.Tensor(exp_22, 1);  exp_22 = None
        div_22: "f32[1, 10, 1, 1]" = torch.ops.aten.div.Tensor(convolution_36, add_70);  convolution_36 = add_70 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:256 in _scale, code: scale = self.fc2(scale)
        convolution_37: "f32[1, 240, 1, 1]" = torch.ops.aten.convolution.default(div_22, arg141_1, arg142_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_22 = arg141_1 = arg142_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_7: "f32[1, 240, 1, 1]" = torch.ops.aten.sigmoid.default(convolution_37);  convolution_37 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_51: "f32[1, 240, 30, 30]" = torch.ops.aten.mul.Tensor(sigmoid_7, div_21);  sigmoid_7 = div_21 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_38: "f32[1, 40, 30, 30]" = torch.ops.aten.convolution.default(mul_51, arg143_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_51 = arg143_1 = None
        unsqueeze_176: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg144_1, -1);  arg144_1 = None
        unsqueeze_177: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_176, -1);  unsqueeze_176 = None
        sub_22: "f32[1, 40, 30, 30]" = torch.ops.aten.sub.Tensor(convolution_38, unsqueeze_177);  convolution_38 = unsqueeze_177 = None
        add_71: "f32[40]" = torch.ops.aten.add.Tensor(arg145_1, 1e-05);  arg145_1 = None
        rsqrt_22: "f32[40]" = torch.ops.aten.rsqrt.default(add_71);  add_71 = None
        unsqueeze_178: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_22, -1);  rsqrt_22 = None
        unsqueeze_179: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_178, -1);  unsqueeze_178 = None
        mul_52: "f32[1, 40, 30, 30]" = torch.ops.aten.mul.Tensor(sub_22, unsqueeze_179);  sub_22 = unsqueeze_179 = None
        unsqueeze_180: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg146_1, -1);  arg146_1 = None
        unsqueeze_181: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_180, -1);  unsqueeze_180 = None
        mul_53: "f32[1, 40, 30, 30]" = torch.ops.aten.mul.Tensor(mul_52, unsqueeze_181);  mul_52 = unsqueeze_181 = None
        unsqueeze_182: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg147_1, -1);  arg147_1 = None
        unsqueeze_183: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_182, -1);  unsqueeze_182 = None
        add_72: "f32[1, 40, 30, 30]" = torch.ops.aten.add.Tensor(mul_53, unsqueeze_183);  mul_53 = unsqueeze_183 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:168 in forward, code: result += input
        add_73: "f32[1, 40, 30, 30]" = torch.ops.aten.add.Tensor(add_72, add_63);  add_72 = add_63 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_39: "f32[1, 240, 30, 30]" = torch.ops.aten.convolution.default(add_73, arg148_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_73 = arg148_1 = None
        unsqueeze_184: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg149_1, -1);  arg149_1 = None
        unsqueeze_185: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_184, -1);  unsqueeze_184 = None
        sub_23: "f32[1, 240, 30, 30]" = torch.ops.aten.sub.Tensor(convolution_39, unsqueeze_185);  convolution_39 = unsqueeze_185 = None
        add_74: "f32[240]" = torch.ops.aten.add.Tensor(arg150_1, 1e-05);  arg150_1 = None
        rsqrt_23: "f32[240]" = torch.ops.aten.rsqrt.default(add_74);  add_74 = None
        unsqueeze_186: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_23, -1);  rsqrt_23 = None
        unsqueeze_187: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_186, -1);  unsqueeze_186 = None
        mul_54: "f32[1, 240, 30, 30]" = torch.ops.aten.mul.Tensor(sub_23, unsqueeze_187);  sub_23 = unsqueeze_187 = None
        unsqueeze_188: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg151_1, -1);  arg151_1 = None
        unsqueeze_189: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_188, -1);  unsqueeze_188 = None
        mul_55: "f32[1, 240, 30, 30]" = torch.ops.aten.mul.Tensor(mul_54, unsqueeze_189);  mul_54 = unsqueeze_189 = None
        unsqueeze_190: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg152_1, -1);  arg152_1 = None
        unsqueeze_191: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_190, -1);  unsqueeze_190 = None
        add_75: "f32[1, 240, 30, 30]" = torch.ops.aten.add.Tensor(mul_55, unsqueeze_191);  mul_55 = unsqueeze_191 = None
        neg_23: "f32[1, 240, 30, 30]" = torch.ops.aten.neg.default(add_75)
        exp_23: "f32[1, 240, 30, 30]" = torch.ops.aten.exp.default(neg_23);  neg_23 = None
        add_76: "f32[1, 240, 30, 30]" = torch.ops.aten.add.Tensor(exp_23, 1);  exp_23 = None
        div_23: "f32[1, 240, 30, 30]" = torch.ops.aten.div.Tensor(add_75, add_76);  add_75 = add_76 = None
        convolution_40: "f32[1, 240, 15, 15]" = torch.ops.aten.convolution.default(div_23, arg153_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 240);  div_23 = arg153_1 = None
        unsqueeze_192: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg154_1, -1);  arg154_1 = None
        unsqueeze_193: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_192, -1);  unsqueeze_192 = None
        sub_24: "f32[1, 240, 15, 15]" = torch.ops.aten.sub.Tensor(convolution_40, unsqueeze_193);  convolution_40 = unsqueeze_193 = None
        add_77: "f32[240]" = torch.ops.aten.add.Tensor(arg155_1, 1e-05);  arg155_1 = None
        rsqrt_24: "f32[240]" = torch.ops.aten.rsqrt.default(add_77);  add_77 = None
        unsqueeze_194: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_24, -1);  rsqrt_24 = None
        unsqueeze_195: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_194, -1);  unsqueeze_194 = None
        mul_56: "f32[1, 240, 15, 15]" = torch.ops.aten.mul.Tensor(sub_24, unsqueeze_195);  sub_24 = unsqueeze_195 = None
        unsqueeze_196: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg156_1, -1);  arg156_1 = None
        unsqueeze_197: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_196, -1);  unsqueeze_196 = None
        mul_57: "f32[1, 240, 15, 15]" = torch.ops.aten.mul.Tensor(mul_56, unsqueeze_197);  mul_56 = unsqueeze_197 = None
        unsqueeze_198: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg157_1, -1);  arg157_1 = None
        unsqueeze_199: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_198, -1);  unsqueeze_198 = None
        add_78: "f32[1, 240, 15, 15]" = torch.ops.aten.add.Tensor(mul_57, unsqueeze_199);  mul_57 = unsqueeze_199 = None
        neg_24: "f32[1, 240, 15, 15]" = torch.ops.aten.neg.default(add_78)
        exp_24: "f32[1, 240, 15, 15]" = torch.ops.aten.exp.default(neg_24);  neg_24 = None
        add_79: "f32[1, 240, 15, 15]" = torch.ops.aten.add.Tensor(exp_24, 1);  exp_24 = None
        div_24: "f32[1, 240, 15, 15]" = torch.ops.aten.div.Tensor(add_78, add_79);  add_78 = add_79 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_8: "f32[1, 240, 1, 1]" = torch.ops.aten.mean.dim(div_24, [-1, -2], True)

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:254 in _scale, code: scale = self.fc1(scale)
        convolution_41: "f32[1, 10, 1, 1]" = torch.ops.aten.convolution.default(mean_8, arg158_1, arg159_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mean_8 = arg158_1 = arg159_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        neg_25: "f32[1, 10, 1, 1]" = torch.ops.aten.neg.default(convolution_41)
        exp_25: "f32[1, 10, 1, 1]" = torch.ops.aten.exp.default(neg_25);  neg_25 = None
        add_80: "f32[1, 10, 1, 1]" = torch.ops.aten.add.Tensor(exp_25, 1);  exp_25 = None
        div_25: "f32[1, 10, 1, 1]" = torch.ops.aten.div.Tensor(convolution_41, add_80);  convolution_41 = add_80 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:256 in _scale, code: scale = self.fc2(scale)
        convolution_42: "f32[1, 240, 1, 1]" = torch.ops.aten.convolution.default(div_25, arg160_1, arg161_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_25 = arg160_1 = arg161_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_8: "f32[1, 240, 1, 1]" = torch.ops.aten.sigmoid.default(convolution_42);  convolution_42 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_58: "f32[1, 240, 15, 15]" = torch.ops.aten.mul.Tensor(sigmoid_8, div_24);  sigmoid_8 = div_24 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_43: "f32[1, 80, 15, 15]" = torch.ops.aten.convolution.default(mul_58, arg162_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_58 = arg162_1 = None
        unsqueeze_200: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg163_1, -1);  arg163_1 = None
        unsqueeze_201: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_200, -1);  unsqueeze_200 = None
        sub_25: "f32[1, 80, 15, 15]" = torch.ops.aten.sub.Tensor(convolution_43, unsqueeze_201);  convolution_43 = unsqueeze_201 = None
        add_81: "f32[80]" = torch.ops.aten.add.Tensor(arg164_1, 1e-05);  arg164_1 = None
        rsqrt_25: "f32[80]" = torch.ops.aten.rsqrt.default(add_81);  add_81 = None
        unsqueeze_202: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_25, -1);  rsqrt_25 = None
        unsqueeze_203: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_202, -1);  unsqueeze_202 = None
        mul_59: "f32[1, 80, 15, 15]" = torch.ops.aten.mul.Tensor(sub_25, unsqueeze_203);  sub_25 = unsqueeze_203 = None
        unsqueeze_204: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg165_1, -1);  arg165_1 = None
        unsqueeze_205: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_204, -1);  unsqueeze_204 = None
        mul_60: "f32[1, 80, 15, 15]" = torch.ops.aten.mul.Tensor(mul_59, unsqueeze_205);  mul_59 = unsqueeze_205 = None
        unsqueeze_206: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg166_1, -1);  arg166_1 = None
        unsqueeze_207: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_206, -1);  unsqueeze_206 = None
        add_82: "f32[1, 80, 15, 15]" = torch.ops.aten.add.Tensor(mul_60, unsqueeze_207);  mul_60 = unsqueeze_207 = None
        convolution_44: "f32[1, 480, 15, 15]" = torch.ops.aten.convolution.default(add_82, arg167_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg167_1 = None
        unsqueeze_208: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg168_1, -1);  arg168_1 = None
        unsqueeze_209: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_208, -1);  unsqueeze_208 = None
        sub_26: "f32[1, 480, 15, 15]" = torch.ops.aten.sub.Tensor(convolution_44, unsqueeze_209);  convolution_44 = unsqueeze_209 = None
        add_83: "f32[480]" = torch.ops.aten.add.Tensor(arg169_1, 1e-05);  arg169_1 = None
        rsqrt_26: "f32[480]" = torch.ops.aten.rsqrt.default(add_83);  add_83 = None
        unsqueeze_210: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_26, -1);  rsqrt_26 = None
        unsqueeze_211: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_210, -1);  unsqueeze_210 = None
        mul_61: "f32[1, 480, 15, 15]" = torch.ops.aten.mul.Tensor(sub_26, unsqueeze_211);  sub_26 = unsqueeze_211 = None
        unsqueeze_212: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg170_1, -1);  arg170_1 = None
        unsqueeze_213: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_212, -1);  unsqueeze_212 = None
        mul_62: "f32[1, 480, 15, 15]" = torch.ops.aten.mul.Tensor(mul_61, unsqueeze_213);  mul_61 = unsqueeze_213 = None
        unsqueeze_214: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg171_1, -1);  arg171_1 = None
        unsqueeze_215: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_214, -1);  unsqueeze_214 = None
        add_84: "f32[1, 480, 15, 15]" = torch.ops.aten.add.Tensor(mul_62, unsqueeze_215);  mul_62 = unsqueeze_215 = None
        neg_26: "f32[1, 480, 15, 15]" = torch.ops.aten.neg.default(add_84)
        exp_26: "f32[1, 480, 15, 15]" = torch.ops.aten.exp.default(neg_26);  neg_26 = None
        add_85: "f32[1, 480, 15, 15]" = torch.ops.aten.add.Tensor(exp_26, 1);  exp_26 = None
        div_26: "f32[1, 480, 15, 15]" = torch.ops.aten.div.Tensor(add_84, add_85);  add_84 = add_85 = None
        convolution_45: "f32[1, 480, 15, 15]" = torch.ops.aten.convolution.default(div_26, arg172_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 480);  div_26 = arg172_1 = None
        unsqueeze_216: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg173_1, -1);  arg173_1 = None
        unsqueeze_217: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_216, -1);  unsqueeze_216 = None
        sub_27: "f32[1, 480, 15, 15]" = torch.ops.aten.sub.Tensor(convolution_45, unsqueeze_217);  convolution_45 = unsqueeze_217 = None
        add_86: "f32[480]" = torch.ops.aten.add.Tensor(arg174_1, 1e-05);  arg174_1 = None
        rsqrt_27: "f32[480]" = torch.ops.aten.rsqrt.default(add_86);  add_86 = None
        unsqueeze_218: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_27, -1);  rsqrt_27 = None
        unsqueeze_219: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_218, -1);  unsqueeze_218 = None
        mul_63: "f32[1, 480, 15, 15]" = torch.ops.aten.mul.Tensor(sub_27, unsqueeze_219);  sub_27 = unsqueeze_219 = None
        unsqueeze_220: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg175_1, -1);  arg175_1 = None
        unsqueeze_221: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_220, -1);  unsqueeze_220 = None
        mul_64: "f32[1, 480, 15, 15]" = torch.ops.aten.mul.Tensor(mul_63, unsqueeze_221);  mul_63 = unsqueeze_221 = None
        unsqueeze_222: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg176_1, -1);  arg176_1 = None
        unsqueeze_223: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_222, -1);  unsqueeze_222 = None
        add_87: "f32[1, 480, 15, 15]" = torch.ops.aten.add.Tensor(mul_64, unsqueeze_223);  mul_64 = unsqueeze_223 = None
        neg_27: "f32[1, 480, 15, 15]" = torch.ops.aten.neg.default(add_87)
        exp_27: "f32[1, 480, 15, 15]" = torch.ops.aten.exp.default(neg_27);  neg_27 = None
        add_88: "f32[1, 480, 15, 15]" = torch.ops.aten.add.Tensor(exp_27, 1);  exp_27 = None
        div_27: "f32[1, 480, 15, 15]" = torch.ops.aten.div.Tensor(add_87, add_88);  add_87 = add_88 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_9: "f32[1, 480, 1, 1]" = torch.ops.aten.mean.dim(div_27, [-1, -2], True)

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:254 in _scale, code: scale = self.fc1(scale)
        convolution_46: "f32[1, 20, 1, 1]" = torch.ops.aten.convolution.default(mean_9, arg177_1, arg178_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mean_9 = arg177_1 = arg178_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        neg_28: "f32[1, 20, 1, 1]" = torch.ops.aten.neg.default(convolution_46)
        exp_28: "f32[1, 20, 1, 1]" = torch.ops.aten.exp.default(neg_28);  neg_28 = None
        add_89: "f32[1, 20, 1, 1]" = torch.ops.aten.add.Tensor(exp_28, 1);  exp_28 = None
        div_28: "f32[1, 20, 1, 1]" = torch.ops.aten.div.Tensor(convolution_46, add_89);  convolution_46 = add_89 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:256 in _scale, code: scale = self.fc2(scale)
        convolution_47: "f32[1, 480, 1, 1]" = torch.ops.aten.convolution.default(div_28, arg179_1, arg180_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_28 = arg179_1 = arg180_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_9: "f32[1, 480, 1, 1]" = torch.ops.aten.sigmoid.default(convolution_47);  convolution_47 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_65: "f32[1, 480, 15, 15]" = torch.ops.aten.mul.Tensor(sigmoid_9, div_27);  sigmoid_9 = div_27 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_48: "f32[1, 80, 15, 15]" = torch.ops.aten.convolution.default(mul_65, arg181_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_65 = arg181_1 = None
        unsqueeze_224: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg182_1, -1);  arg182_1 = None
        unsqueeze_225: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_224, -1);  unsqueeze_224 = None
        sub_28: "f32[1, 80, 15, 15]" = torch.ops.aten.sub.Tensor(convolution_48, unsqueeze_225);  convolution_48 = unsqueeze_225 = None
        add_90: "f32[80]" = torch.ops.aten.add.Tensor(arg183_1, 1e-05);  arg183_1 = None
        rsqrt_28: "f32[80]" = torch.ops.aten.rsqrt.default(add_90);  add_90 = None
        unsqueeze_226: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_28, -1);  rsqrt_28 = None
        unsqueeze_227: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_226, -1);  unsqueeze_226 = None
        mul_66: "f32[1, 80, 15, 15]" = torch.ops.aten.mul.Tensor(sub_28, unsqueeze_227);  sub_28 = unsqueeze_227 = None
        unsqueeze_228: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg184_1, -1);  arg184_1 = None
        unsqueeze_229: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_228, -1);  unsqueeze_228 = None
        mul_67: "f32[1, 80, 15, 15]" = torch.ops.aten.mul.Tensor(mul_66, unsqueeze_229);  mul_66 = unsqueeze_229 = None
        unsqueeze_230: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg185_1, -1);  arg185_1 = None
        unsqueeze_231: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_230, -1);  unsqueeze_230 = None
        add_91: "f32[1, 80, 15, 15]" = torch.ops.aten.add.Tensor(mul_67, unsqueeze_231);  mul_67 = unsqueeze_231 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:168 in forward, code: result += input
        add_92: "f32[1, 80, 15, 15]" = torch.ops.aten.add.Tensor(add_91, add_82);  add_91 = add_82 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_49: "f32[1, 480, 15, 15]" = torch.ops.aten.convolution.default(add_92, arg186_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg186_1 = None
        unsqueeze_232: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg187_1, -1);  arg187_1 = None
        unsqueeze_233: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_232, -1);  unsqueeze_232 = None
        sub_29: "f32[1, 480, 15, 15]" = torch.ops.aten.sub.Tensor(convolution_49, unsqueeze_233);  convolution_49 = unsqueeze_233 = None
        add_93: "f32[480]" = torch.ops.aten.add.Tensor(arg188_1, 1e-05);  arg188_1 = None
        rsqrt_29: "f32[480]" = torch.ops.aten.rsqrt.default(add_93);  add_93 = None
        unsqueeze_234: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_29, -1);  rsqrt_29 = None
        unsqueeze_235: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_234, -1);  unsqueeze_234 = None
        mul_68: "f32[1, 480, 15, 15]" = torch.ops.aten.mul.Tensor(sub_29, unsqueeze_235);  sub_29 = unsqueeze_235 = None
        unsqueeze_236: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg189_1, -1);  arg189_1 = None
        unsqueeze_237: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_236, -1);  unsqueeze_236 = None
        mul_69: "f32[1, 480, 15, 15]" = torch.ops.aten.mul.Tensor(mul_68, unsqueeze_237);  mul_68 = unsqueeze_237 = None
        unsqueeze_238: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg190_1, -1);  arg190_1 = None
        unsqueeze_239: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_238, -1);  unsqueeze_238 = None
        add_94: "f32[1, 480, 15, 15]" = torch.ops.aten.add.Tensor(mul_69, unsqueeze_239);  mul_69 = unsqueeze_239 = None
        neg_29: "f32[1, 480, 15, 15]" = torch.ops.aten.neg.default(add_94)
        exp_29: "f32[1, 480, 15, 15]" = torch.ops.aten.exp.default(neg_29);  neg_29 = None
        add_95: "f32[1, 480, 15, 15]" = torch.ops.aten.add.Tensor(exp_29, 1);  exp_29 = None
        div_29: "f32[1, 480, 15, 15]" = torch.ops.aten.div.Tensor(add_94, add_95);  add_94 = add_95 = None
        convolution_50: "f32[1, 480, 15, 15]" = torch.ops.aten.convolution.default(div_29, arg191_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 480);  div_29 = arg191_1 = None
        unsqueeze_240: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg192_1, -1);  arg192_1 = None
        unsqueeze_241: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_240, -1);  unsqueeze_240 = None
        sub_30: "f32[1, 480, 15, 15]" = torch.ops.aten.sub.Tensor(convolution_50, unsqueeze_241);  convolution_50 = unsqueeze_241 = None
        add_96: "f32[480]" = torch.ops.aten.add.Tensor(arg193_1, 1e-05);  arg193_1 = None
        rsqrt_30: "f32[480]" = torch.ops.aten.rsqrt.default(add_96);  add_96 = None
        unsqueeze_242: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_30, -1);  rsqrt_30 = None
        unsqueeze_243: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_242, -1);  unsqueeze_242 = None
        mul_70: "f32[1, 480, 15, 15]" = torch.ops.aten.mul.Tensor(sub_30, unsqueeze_243);  sub_30 = unsqueeze_243 = None
        unsqueeze_244: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg194_1, -1);  arg194_1 = None
        unsqueeze_245: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_244, -1);  unsqueeze_244 = None
        mul_71: "f32[1, 480, 15, 15]" = torch.ops.aten.mul.Tensor(mul_70, unsqueeze_245);  mul_70 = unsqueeze_245 = None
        unsqueeze_246: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg195_1, -1);  arg195_1 = None
        unsqueeze_247: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_246, -1);  unsqueeze_246 = None
        add_97: "f32[1, 480, 15, 15]" = torch.ops.aten.add.Tensor(mul_71, unsqueeze_247);  mul_71 = unsqueeze_247 = None
        neg_30: "f32[1, 480, 15, 15]" = torch.ops.aten.neg.default(add_97)
        exp_30: "f32[1, 480, 15, 15]" = torch.ops.aten.exp.default(neg_30);  neg_30 = None
        add_98: "f32[1, 480, 15, 15]" = torch.ops.aten.add.Tensor(exp_30, 1);  exp_30 = None
        div_30: "f32[1, 480, 15, 15]" = torch.ops.aten.div.Tensor(add_97, add_98);  add_97 = add_98 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_10: "f32[1, 480, 1, 1]" = torch.ops.aten.mean.dim(div_30, [-1, -2], True)

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:254 in _scale, code: scale = self.fc1(scale)
        convolution_51: "f32[1, 20, 1, 1]" = torch.ops.aten.convolution.default(mean_10, arg196_1, arg197_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mean_10 = arg196_1 = arg197_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        neg_31: "f32[1, 20, 1, 1]" = torch.ops.aten.neg.default(convolution_51)
        exp_31: "f32[1, 20, 1, 1]" = torch.ops.aten.exp.default(neg_31);  neg_31 = None
        add_99: "f32[1, 20, 1, 1]" = torch.ops.aten.add.Tensor(exp_31, 1);  exp_31 = None
        div_31: "f32[1, 20, 1, 1]" = torch.ops.aten.div.Tensor(convolution_51, add_99);  convolution_51 = add_99 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:256 in _scale, code: scale = self.fc2(scale)
        convolution_52: "f32[1, 480, 1, 1]" = torch.ops.aten.convolution.default(div_31, arg198_1, arg199_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_31 = arg198_1 = arg199_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_10: "f32[1, 480, 1, 1]" = torch.ops.aten.sigmoid.default(convolution_52);  convolution_52 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_72: "f32[1, 480, 15, 15]" = torch.ops.aten.mul.Tensor(sigmoid_10, div_30);  sigmoid_10 = div_30 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_53: "f32[1, 80, 15, 15]" = torch.ops.aten.convolution.default(mul_72, arg200_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_72 = arg200_1 = None
        unsqueeze_248: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg201_1, -1);  arg201_1 = None
        unsqueeze_249: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_248, -1);  unsqueeze_248 = None
        sub_31: "f32[1, 80, 15, 15]" = torch.ops.aten.sub.Tensor(convolution_53, unsqueeze_249);  convolution_53 = unsqueeze_249 = None
        add_100: "f32[80]" = torch.ops.aten.add.Tensor(arg202_1, 1e-05);  arg202_1 = None
        rsqrt_31: "f32[80]" = torch.ops.aten.rsqrt.default(add_100);  add_100 = None
        unsqueeze_250: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_31, -1);  rsqrt_31 = None
        unsqueeze_251: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_250, -1);  unsqueeze_250 = None
        mul_73: "f32[1, 80, 15, 15]" = torch.ops.aten.mul.Tensor(sub_31, unsqueeze_251);  sub_31 = unsqueeze_251 = None
        unsqueeze_252: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg203_1, -1);  arg203_1 = None
        unsqueeze_253: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_252, -1);  unsqueeze_252 = None
        mul_74: "f32[1, 80, 15, 15]" = torch.ops.aten.mul.Tensor(mul_73, unsqueeze_253);  mul_73 = unsqueeze_253 = None
        unsqueeze_254: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg204_1, -1);  arg204_1 = None
        unsqueeze_255: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_254, -1);  unsqueeze_254 = None
        add_101: "f32[1, 80, 15, 15]" = torch.ops.aten.add.Tensor(mul_74, unsqueeze_255);  mul_74 = unsqueeze_255 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:168 in forward, code: result += input
        add_102: "f32[1, 80, 15, 15]" = torch.ops.aten.add.Tensor(add_101, add_92);  add_101 = add_92 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_54: "f32[1, 480, 15, 15]" = torch.ops.aten.convolution.default(add_102, arg205_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg205_1 = None
        unsqueeze_256: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg206_1, -1);  arg206_1 = None
        unsqueeze_257: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_256, -1);  unsqueeze_256 = None
        sub_32: "f32[1, 480, 15, 15]" = torch.ops.aten.sub.Tensor(convolution_54, unsqueeze_257);  convolution_54 = unsqueeze_257 = None
        add_103: "f32[480]" = torch.ops.aten.add.Tensor(arg207_1, 1e-05);  arg207_1 = None
        rsqrt_32: "f32[480]" = torch.ops.aten.rsqrt.default(add_103);  add_103 = None
        unsqueeze_258: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_32, -1);  rsqrt_32 = None
        unsqueeze_259: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_258, -1);  unsqueeze_258 = None
        mul_75: "f32[1, 480, 15, 15]" = torch.ops.aten.mul.Tensor(sub_32, unsqueeze_259);  sub_32 = unsqueeze_259 = None
        unsqueeze_260: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg208_1, -1);  arg208_1 = None
        unsqueeze_261: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_260, -1);  unsqueeze_260 = None
        mul_76: "f32[1, 480, 15, 15]" = torch.ops.aten.mul.Tensor(mul_75, unsqueeze_261);  mul_75 = unsqueeze_261 = None
        unsqueeze_262: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg209_1, -1);  arg209_1 = None
        unsqueeze_263: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_262, -1);  unsqueeze_262 = None
        add_104: "f32[1, 480, 15, 15]" = torch.ops.aten.add.Tensor(mul_76, unsqueeze_263);  mul_76 = unsqueeze_263 = None
        neg_32: "f32[1, 480, 15, 15]" = torch.ops.aten.neg.default(add_104)
        exp_32: "f32[1, 480, 15, 15]" = torch.ops.aten.exp.default(neg_32);  neg_32 = None
        add_105: "f32[1, 480, 15, 15]" = torch.ops.aten.add.Tensor(exp_32, 1);  exp_32 = None
        div_32: "f32[1, 480, 15, 15]" = torch.ops.aten.div.Tensor(add_104, add_105);  add_104 = add_105 = None
        convolution_55: "f32[1, 480, 15, 15]" = torch.ops.aten.convolution.default(div_32, arg210_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 480);  div_32 = arg210_1 = None
        unsqueeze_264: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg211_1, -1);  arg211_1 = None
        unsqueeze_265: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_264, -1);  unsqueeze_264 = None
        sub_33: "f32[1, 480, 15, 15]" = torch.ops.aten.sub.Tensor(convolution_55, unsqueeze_265);  convolution_55 = unsqueeze_265 = None
        add_106: "f32[480]" = torch.ops.aten.add.Tensor(arg212_1, 1e-05);  arg212_1 = None
        rsqrt_33: "f32[480]" = torch.ops.aten.rsqrt.default(add_106);  add_106 = None
        unsqueeze_266: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_33, -1);  rsqrt_33 = None
        unsqueeze_267: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_266, -1);  unsqueeze_266 = None
        mul_77: "f32[1, 480, 15, 15]" = torch.ops.aten.mul.Tensor(sub_33, unsqueeze_267);  sub_33 = unsqueeze_267 = None
        unsqueeze_268: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg213_1, -1);  arg213_1 = None
        unsqueeze_269: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_268, -1);  unsqueeze_268 = None
        mul_78: "f32[1, 480, 15, 15]" = torch.ops.aten.mul.Tensor(mul_77, unsqueeze_269);  mul_77 = unsqueeze_269 = None
        unsqueeze_270: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg214_1, -1);  arg214_1 = None
        unsqueeze_271: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_270, -1);  unsqueeze_270 = None
        add_107: "f32[1, 480, 15, 15]" = torch.ops.aten.add.Tensor(mul_78, unsqueeze_271);  mul_78 = unsqueeze_271 = None
        neg_33: "f32[1, 480, 15, 15]" = torch.ops.aten.neg.default(add_107)
        exp_33: "f32[1, 480, 15, 15]" = torch.ops.aten.exp.default(neg_33);  neg_33 = None
        add_108: "f32[1, 480, 15, 15]" = torch.ops.aten.add.Tensor(exp_33, 1);  exp_33 = None
        div_33: "f32[1, 480, 15, 15]" = torch.ops.aten.div.Tensor(add_107, add_108);  add_107 = add_108 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_11: "f32[1, 480, 1, 1]" = torch.ops.aten.mean.dim(div_33, [-1, -2], True)

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:254 in _scale, code: scale = self.fc1(scale)
        convolution_56: "f32[1, 20, 1, 1]" = torch.ops.aten.convolution.default(mean_11, arg215_1, arg216_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mean_11 = arg215_1 = arg216_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        neg_34: "f32[1, 20, 1, 1]" = torch.ops.aten.neg.default(convolution_56)
        exp_34: "f32[1, 20, 1, 1]" = torch.ops.aten.exp.default(neg_34);  neg_34 = None
        add_109: "f32[1, 20, 1, 1]" = torch.ops.aten.add.Tensor(exp_34, 1);  exp_34 = None
        div_34: "f32[1, 20, 1, 1]" = torch.ops.aten.div.Tensor(convolution_56, add_109);  convolution_56 = add_109 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:256 in _scale, code: scale = self.fc2(scale)
        convolution_57: "f32[1, 480, 1, 1]" = torch.ops.aten.convolution.default(div_34, arg217_1, arg218_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_34 = arg217_1 = arg218_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_11: "f32[1, 480, 1, 1]" = torch.ops.aten.sigmoid.default(convolution_57);  convolution_57 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_79: "f32[1, 480, 15, 15]" = torch.ops.aten.mul.Tensor(sigmoid_11, div_33);  sigmoid_11 = div_33 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_58: "f32[1, 80, 15, 15]" = torch.ops.aten.convolution.default(mul_79, arg219_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_79 = arg219_1 = None
        unsqueeze_272: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg220_1, -1);  arg220_1 = None
        unsqueeze_273: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_272, -1);  unsqueeze_272 = None
        sub_34: "f32[1, 80, 15, 15]" = torch.ops.aten.sub.Tensor(convolution_58, unsqueeze_273);  convolution_58 = unsqueeze_273 = None
        add_110: "f32[80]" = torch.ops.aten.add.Tensor(arg221_1, 1e-05);  arg221_1 = None
        rsqrt_34: "f32[80]" = torch.ops.aten.rsqrt.default(add_110);  add_110 = None
        unsqueeze_274: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_34, -1);  rsqrt_34 = None
        unsqueeze_275: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_274, -1);  unsqueeze_274 = None
        mul_80: "f32[1, 80, 15, 15]" = torch.ops.aten.mul.Tensor(sub_34, unsqueeze_275);  sub_34 = unsqueeze_275 = None
        unsqueeze_276: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg222_1, -1);  arg222_1 = None
        unsqueeze_277: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_276, -1);  unsqueeze_276 = None
        mul_81: "f32[1, 80, 15, 15]" = torch.ops.aten.mul.Tensor(mul_80, unsqueeze_277);  mul_80 = unsqueeze_277 = None
        unsqueeze_278: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg223_1, -1);  arg223_1 = None
        unsqueeze_279: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_278, -1);  unsqueeze_278 = None
        add_111: "f32[1, 80, 15, 15]" = torch.ops.aten.add.Tensor(mul_81, unsqueeze_279);  mul_81 = unsqueeze_279 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:168 in forward, code: result += input
        add_112: "f32[1, 80, 15, 15]" = torch.ops.aten.add.Tensor(add_111, add_102);  add_111 = add_102 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_59: "f32[1, 480, 15, 15]" = torch.ops.aten.convolution.default(add_112, arg224_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_112 = arg224_1 = None
        unsqueeze_280: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg225_1, -1);  arg225_1 = None
        unsqueeze_281: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_280, -1);  unsqueeze_280 = None
        sub_35: "f32[1, 480, 15, 15]" = torch.ops.aten.sub.Tensor(convolution_59, unsqueeze_281);  convolution_59 = unsqueeze_281 = None
        add_113: "f32[480]" = torch.ops.aten.add.Tensor(arg226_1, 1e-05);  arg226_1 = None
        rsqrt_35: "f32[480]" = torch.ops.aten.rsqrt.default(add_113);  add_113 = None
        unsqueeze_282: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_35, -1);  rsqrt_35 = None
        unsqueeze_283: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_282, -1);  unsqueeze_282 = None
        mul_82: "f32[1, 480, 15, 15]" = torch.ops.aten.mul.Tensor(sub_35, unsqueeze_283);  sub_35 = unsqueeze_283 = None
        unsqueeze_284: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg227_1, -1);  arg227_1 = None
        unsqueeze_285: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_284, -1);  unsqueeze_284 = None
        mul_83: "f32[1, 480, 15, 15]" = torch.ops.aten.mul.Tensor(mul_82, unsqueeze_285);  mul_82 = unsqueeze_285 = None
        unsqueeze_286: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg228_1, -1);  arg228_1 = None
        unsqueeze_287: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_286, -1);  unsqueeze_286 = None
        add_114: "f32[1, 480, 15, 15]" = torch.ops.aten.add.Tensor(mul_83, unsqueeze_287);  mul_83 = unsqueeze_287 = None
        neg_35: "f32[1, 480, 15, 15]" = torch.ops.aten.neg.default(add_114)
        exp_35: "f32[1, 480, 15, 15]" = torch.ops.aten.exp.default(neg_35);  neg_35 = None
        add_115: "f32[1, 480, 15, 15]" = torch.ops.aten.add.Tensor(exp_35, 1);  exp_35 = None
        div_35: "f32[1, 480, 15, 15]" = torch.ops.aten.div.Tensor(add_114, add_115);  add_114 = add_115 = None
        convolution_60: "f32[1, 480, 15, 15]" = torch.ops.aten.convolution.default(div_35, arg229_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 480);  div_35 = arg229_1 = None
        unsqueeze_288: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg230_1, -1);  arg230_1 = None
        unsqueeze_289: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_288, -1);  unsqueeze_288 = None
        sub_36: "f32[1, 480, 15, 15]" = torch.ops.aten.sub.Tensor(convolution_60, unsqueeze_289);  convolution_60 = unsqueeze_289 = None
        add_116: "f32[480]" = torch.ops.aten.add.Tensor(arg231_1, 1e-05);  arg231_1 = None
        rsqrt_36: "f32[480]" = torch.ops.aten.rsqrt.default(add_116);  add_116 = None
        unsqueeze_290: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_36, -1);  rsqrt_36 = None
        unsqueeze_291: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_290, -1);  unsqueeze_290 = None
        mul_84: "f32[1, 480, 15, 15]" = torch.ops.aten.mul.Tensor(sub_36, unsqueeze_291);  sub_36 = unsqueeze_291 = None
        unsqueeze_292: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg232_1, -1);  arg232_1 = None
        unsqueeze_293: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_292, -1);  unsqueeze_292 = None
        mul_85: "f32[1, 480, 15, 15]" = torch.ops.aten.mul.Tensor(mul_84, unsqueeze_293);  mul_84 = unsqueeze_293 = None
        unsqueeze_294: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg233_1, -1);  arg233_1 = None
        unsqueeze_295: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_294, -1);  unsqueeze_294 = None
        add_117: "f32[1, 480, 15, 15]" = torch.ops.aten.add.Tensor(mul_85, unsqueeze_295);  mul_85 = unsqueeze_295 = None
        neg_36: "f32[1, 480, 15, 15]" = torch.ops.aten.neg.default(add_117)
        exp_36: "f32[1, 480, 15, 15]" = torch.ops.aten.exp.default(neg_36);  neg_36 = None
        add_118: "f32[1, 480, 15, 15]" = torch.ops.aten.add.Tensor(exp_36, 1);  exp_36 = None
        div_36: "f32[1, 480, 15, 15]" = torch.ops.aten.div.Tensor(add_117, add_118);  add_117 = add_118 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_12: "f32[1, 480, 1, 1]" = torch.ops.aten.mean.dim(div_36, [-1, -2], True)

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:254 in _scale, code: scale = self.fc1(scale)
        convolution_61: "f32[1, 20, 1, 1]" = torch.ops.aten.convolution.default(mean_12, arg234_1, arg235_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mean_12 = arg234_1 = arg235_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        neg_37: "f32[1, 20, 1, 1]" = torch.ops.aten.neg.default(convolution_61)
        exp_37: "f32[1, 20, 1, 1]" = torch.ops.aten.exp.default(neg_37);  neg_37 = None
        add_119: "f32[1, 20, 1, 1]" = torch.ops.aten.add.Tensor(exp_37, 1);  exp_37 = None
        div_37: "f32[1, 20, 1, 1]" = torch.ops.aten.div.Tensor(convolution_61, add_119);  convolution_61 = add_119 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:256 in _scale, code: scale = self.fc2(scale)
        convolution_62: "f32[1, 480, 1, 1]" = torch.ops.aten.convolution.default(div_37, arg236_1, arg237_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_37 = arg236_1 = arg237_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_12: "f32[1, 480, 1, 1]" = torch.ops.aten.sigmoid.default(convolution_62);  convolution_62 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_86: "f32[1, 480, 15, 15]" = torch.ops.aten.mul.Tensor(sigmoid_12, div_36);  sigmoid_12 = div_36 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_63: "f32[1, 112, 15, 15]" = torch.ops.aten.convolution.default(mul_86, arg238_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_86 = arg238_1 = None
        unsqueeze_296: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(arg239_1, -1);  arg239_1 = None
        unsqueeze_297: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_296, -1);  unsqueeze_296 = None
        sub_37: "f32[1, 112, 15, 15]" = torch.ops.aten.sub.Tensor(convolution_63, unsqueeze_297);  convolution_63 = unsqueeze_297 = None
        add_120: "f32[112]" = torch.ops.aten.add.Tensor(arg240_1, 1e-05);  arg240_1 = None
        rsqrt_37: "f32[112]" = torch.ops.aten.rsqrt.default(add_120);  add_120 = None
        unsqueeze_298: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_37, -1);  rsqrt_37 = None
        unsqueeze_299: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_298, -1);  unsqueeze_298 = None
        mul_87: "f32[1, 112, 15, 15]" = torch.ops.aten.mul.Tensor(sub_37, unsqueeze_299);  sub_37 = unsqueeze_299 = None
        unsqueeze_300: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(arg241_1, -1);  arg241_1 = None
        unsqueeze_301: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_300, -1);  unsqueeze_300 = None
        mul_88: "f32[1, 112, 15, 15]" = torch.ops.aten.mul.Tensor(mul_87, unsqueeze_301);  mul_87 = unsqueeze_301 = None
        unsqueeze_302: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(arg242_1, -1);  arg242_1 = None
        unsqueeze_303: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_302, -1);  unsqueeze_302 = None
        add_121: "f32[1, 112, 15, 15]" = torch.ops.aten.add.Tensor(mul_88, unsqueeze_303);  mul_88 = unsqueeze_303 = None
        convolution_64: "f32[1, 672, 15, 15]" = torch.ops.aten.convolution.default(add_121, arg243_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg243_1 = None
        unsqueeze_304: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg244_1, -1);  arg244_1 = None
        unsqueeze_305: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_304, -1);  unsqueeze_304 = None
        sub_38: "f32[1, 672, 15, 15]" = torch.ops.aten.sub.Tensor(convolution_64, unsqueeze_305);  convolution_64 = unsqueeze_305 = None
        add_122: "f32[672]" = torch.ops.aten.add.Tensor(arg245_1, 1e-05);  arg245_1 = None
        rsqrt_38: "f32[672]" = torch.ops.aten.rsqrt.default(add_122);  add_122 = None
        unsqueeze_306: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_38, -1);  rsqrt_38 = None
        unsqueeze_307: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_306, -1);  unsqueeze_306 = None
        mul_89: "f32[1, 672, 15, 15]" = torch.ops.aten.mul.Tensor(sub_38, unsqueeze_307);  sub_38 = unsqueeze_307 = None
        unsqueeze_308: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg246_1, -1);  arg246_1 = None
        unsqueeze_309: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_308, -1);  unsqueeze_308 = None
        mul_90: "f32[1, 672, 15, 15]" = torch.ops.aten.mul.Tensor(mul_89, unsqueeze_309);  mul_89 = unsqueeze_309 = None
        unsqueeze_310: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg247_1, -1);  arg247_1 = None
        unsqueeze_311: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_310, -1);  unsqueeze_310 = None
        add_123: "f32[1, 672, 15, 15]" = torch.ops.aten.add.Tensor(mul_90, unsqueeze_311);  mul_90 = unsqueeze_311 = None
        neg_38: "f32[1, 672, 15, 15]" = torch.ops.aten.neg.default(add_123)
        exp_38: "f32[1, 672, 15, 15]" = torch.ops.aten.exp.default(neg_38);  neg_38 = None
        add_124: "f32[1, 672, 15, 15]" = torch.ops.aten.add.Tensor(exp_38, 1);  exp_38 = None
        div_38: "f32[1, 672, 15, 15]" = torch.ops.aten.div.Tensor(add_123, add_124);  add_123 = add_124 = None
        convolution_65: "f32[1, 672, 15, 15]" = torch.ops.aten.convolution.default(div_38, arg248_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 672);  div_38 = arg248_1 = None
        unsqueeze_312: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg249_1, -1);  arg249_1 = None
        unsqueeze_313: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_312, -1);  unsqueeze_312 = None
        sub_39: "f32[1, 672, 15, 15]" = torch.ops.aten.sub.Tensor(convolution_65, unsqueeze_313);  convolution_65 = unsqueeze_313 = None
        add_125: "f32[672]" = torch.ops.aten.add.Tensor(arg250_1, 1e-05);  arg250_1 = None
        rsqrt_39: "f32[672]" = torch.ops.aten.rsqrt.default(add_125);  add_125 = None
        unsqueeze_314: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_39, -1);  rsqrt_39 = None
        unsqueeze_315: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_314, -1);  unsqueeze_314 = None
        mul_91: "f32[1, 672, 15, 15]" = torch.ops.aten.mul.Tensor(sub_39, unsqueeze_315);  sub_39 = unsqueeze_315 = None
        unsqueeze_316: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg251_1, -1);  arg251_1 = None
        unsqueeze_317: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_316, -1);  unsqueeze_316 = None
        mul_92: "f32[1, 672, 15, 15]" = torch.ops.aten.mul.Tensor(mul_91, unsqueeze_317);  mul_91 = unsqueeze_317 = None
        unsqueeze_318: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg252_1, -1);  arg252_1 = None
        unsqueeze_319: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_318, -1);  unsqueeze_318 = None
        add_126: "f32[1, 672, 15, 15]" = torch.ops.aten.add.Tensor(mul_92, unsqueeze_319);  mul_92 = unsqueeze_319 = None
        neg_39: "f32[1, 672, 15, 15]" = torch.ops.aten.neg.default(add_126)
        exp_39: "f32[1, 672, 15, 15]" = torch.ops.aten.exp.default(neg_39);  neg_39 = None
        add_127: "f32[1, 672, 15, 15]" = torch.ops.aten.add.Tensor(exp_39, 1);  exp_39 = None
        div_39: "f32[1, 672, 15, 15]" = torch.ops.aten.div.Tensor(add_126, add_127);  add_126 = add_127 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_13: "f32[1, 672, 1, 1]" = torch.ops.aten.mean.dim(div_39, [-1, -2], True)

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:254 in _scale, code: scale = self.fc1(scale)
        convolution_66: "f32[1, 28, 1, 1]" = torch.ops.aten.convolution.default(mean_13, arg253_1, arg254_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mean_13 = arg253_1 = arg254_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        neg_40: "f32[1, 28, 1, 1]" = torch.ops.aten.neg.default(convolution_66)
        exp_40: "f32[1, 28, 1, 1]" = torch.ops.aten.exp.default(neg_40);  neg_40 = None
        add_128: "f32[1, 28, 1, 1]" = torch.ops.aten.add.Tensor(exp_40, 1);  exp_40 = None
        div_40: "f32[1, 28, 1, 1]" = torch.ops.aten.div.Tensor(convolution_66, add_128);  convolution_66 = add_128 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:256 in _scale, code: scale = self.fc2(scale)
        convolution_67: "f32[1, 672, 1, 1]" = torch.ops.aten.convolution.default(div_40, arg255_1, arg256_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_40 = arg255_1 = arg256_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_13: "f32[1, 672, 1, 1]" = torch.ops.aten.sigmoid.default(convolution_67);  convolution_67 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_93: "f32[1, 672, 15, 15]" = torch.ops.aten.mul.Tensor(sigmoid_13, div_39);  sigmoid_13 = div_39 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_68: "f32[1, 112, 15, 15]" = torch.ops.aten.convolution.default(mul_93, arg257_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_93 = arg257_1 = None
        unsqueeze_320: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(arg258_1, -1);  arg258_1 = None
        unsqueeze_321: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_320, -1);  unsqueeze_320 = None
        sub_40: "f32[1, 112, 15, 15]" = torch.ops.aten.sub.Tensor(convolution_68, unsqueeze_321);  convolution_68 = unsqueeze_321 = None
        add_129: "f32[112]" = torch.ops.aten.add.Tensor(arg259_1, 1e-05);  arg259_1 = None
        rsqrt_40: "f32[112]" = torch.ops.aten.rsqrt.default(add_129);  add_129 = None
        unsqueeze_322: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_40, -1);  rsqrt_40 = None
        unsqueeze_323: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_322, -1);  unsqueeze_322 = None
        mul_94: "f32[1, 112, 15, 15]" = torch.ops.aten.mul.Tensor(sub_40, unsqueeze_323);  sub_40 = unsqueeze_323 = None
        unsqueeze_324: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(arg260_1, -1);  arg260_1 = None
        unsqueeze_325: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_324, -1);  unsqueeze_324 = None
        mul_95: "f32[1, 112, 15, 15]" = torch.ops.aten.mul.Tensor(mul_94, unsqueeze_325);  mul_94 = unsqueeze_325 = None
        unsqueeze_326: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(arg261_1, -1);  arg261_1 = None
        unsqueeze_327: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_326, -1);  unsqueeze_326 = None
        add_130: "f32[1, 112, 15, 15]" = torch.ops.aten.add.Tensor(mul_95, unsqueeze_327);  mul_95 = unsqueeze_327 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:168 in forward, code: result += input
        add_131: "f32[1, 112, 15, 15]" = torch.ops.aten.add.Tensor(add_130, add_121);  add_130 = add_121 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_69: "f32[1, 672, 15, 15]" = torch.ops.aten.convolution.default(add_131, arg262_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg262_1 = None
        unsqueeze_328: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg263_1, -1);  arg263_1 = None
        unsqueeze_329: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_328, -1);  unsqueeze_328 = None
        sub_41: "f32[1, 672, 15, 15]" = torch.ops.aten.sub.Tensor(convolution_69, unsqueeze_329);  convolution_69 = unsqueeze_329 = None
        add_132: "f32[672]" = torch.ops.aten.add.Tensor(arg264_1, 1e-05);  arg264_1 = None
        rsqrt_41: "f32[672]" = torch.ops.aten.rsqrt.default(add_132);  add_132 = None
        unsqueeze_330: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_41, -1);  rsqrt_41 = None
        unsqueeze_331: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_330, -1);  unsqueeze_330 = None
        mul_96: "f32[1, 672, 15, 15]" = torch.ops.aten.mul.Tensor(sub_41, unsqueeze_331);  sub_41 = unsqueeze_331 = None
        unsqueeze_332: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg265_1, -1);  arg265_1 = None
        unsqueeze_333: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_332, -1);  unsqueeze_332 = None
        mul_97: "f32[1, 672, 15, 15]" = torch.ops.aten.mul.Tensor(mul_96, unsqueeze_333);  mul_96 = unsqueeze_333 = None
        unsqueeze_334: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg266_1, -1);  arg266_1 = None
        unsqueeze_335: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_334, -1);  unsqueeze_334 = None
        add_133: "f32[1, 672, 15, 15]" = torch.ops.aten.add.Tensor(mul_97, unsqueeze_335);  mul_97 = unsqueeze_335 = None
        neg_41: "f32[1, 672, 15, 15]" = torch.ops.aten.neg.default(add_133)
        exp_41: "f32[1, 672, 15, 15]" = torch.ops.aten.exp.default(neg_41);  neg_41 = None
        add_134: "f32[1, 672, 15, 15]" = torch.ops.aten.add.Tensor(exp_41, 1);  exp_41 = None
        div_41: "f32[1, 672, 15, 15]" = torch.ops.aten.div.Tensor(add_133, add_134);  add_133 = add_134 = None
        convolution_70: "f32[1, 672, 15, 15]" = torch.ops.aten.convolution.default(div_41, arg267_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 672);  div_41 = arg267_1 = None
        unsqueeze_336: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg268_1, -1);  arg268_1 = None
        unsqueeze_337: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_336, -1);  unsqueeze_336 = None
        sub_42: "f32[1, 672, 15, 15]" = torch.ops.aten.sub.Tensor(convolution_70, unsqueeze_337);  convolution_70 = unsqueeze_337 = None
        add_135: "f32[672]" = torch.ops.aten.add.Tensor(arg269_1, 1e-05);  arg269_1 = None
        rsqrt_42: "f32[672]" = torch.ops.aten.rsqrt.default(add_135);  add_135 = None
        unsqueeze_338: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_42, -1);  rsqrt_42 = None
        unsqueeze_339: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_338, -1);  unsqueeze_338 = None
        mul_98: "f32[1, 672, 15, 15]" = torch.ops.aten.mul.Tensor(sub_42, unsqueeze_339);  sub_42 = unsqueeze_339 = None
        unsqueeze_340: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg270_1, -1);  arg270_1 = None
        unsqueeze_341: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_340, -1);  unsqueeze_340 = None
        mul_99: "f32[1, 672, 15, 15]" = torch.ops.aten.mul.Tensor(mul_98, unsqueeze_341);  mul_98 = unsqueeze_341 = None
        unsqueeze_342: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg271_1, -1);  arg271_1 = None
        unsqueeze_343: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_342, -1);  unsqueeze_342 = None
        add_136: "f32[1, 672, 15, 15]" = torch.ops.aten.add.Tensor(mul_99, unsqueeze_343);  mul_99 = unsqueeze_343 = None
        neg_42: "f32[1, 672, 15, 15]" = torch.ops.aten.neg.default(add_136)
        exp_42: "f32[1, 672, 15, 15]" = torch.ops.aten.exp.default(neg_42);  neg_42 = None
        add_137: "f32[1, 672, 15, 15]" = torch.ops.aten.add.Tensor(exp_42, 1);  exp_42 = None
        div_42: "f32[1, 672, 15, 15]" = torch.ops.aten.div.Tensor(add_136, add_137);  add_136 = add_137 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_14: "f32[1, 672, 1, 1]" = torch.ops.aten.mean.dim(div_42, [-1, -2], True)

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:254 in _scale, code: scale = self.fc1(scale)
        convolution_71: "f32[1, 28, 1, 1]" = torch.ops.aten.convolution.default(mean_14, arg272_1, arg273_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mean_14 = arg272_1 = arg273_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        neg_43: "f32[1, 28, 1, 1]" = torch.ops.aten.neg.default(convolution_71)
        exp_43: "f32[1, 28, 1, 1]" = torch.ops.aten.exp.default(neg_43);  neg_43 = None
        add_138: "f32[1, 28, 1, 1]" = torch.ops.aten.add.Tensor(exp_43, 1);  exp_43 = None
        div_43: "f32[1, 28, 1, 1]" = torch.ops.aten.div.Tensor(convolution_71, add_138);  convolution_71 = add_138 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:256 in _scale, code: scale = self.fc2(scale)
        convolution_72: "f32[1, 672, 1, 1]" = torch.ops.aten.convolution.default(div_43, arg274_1, arg275_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_43 = arg274_1 = arg275_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_14: "f32[1, 672, 1, 1]" = torch.ops.aten.sigmoid.default(convolution_72);  convolution_72 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_100: "f32[1, 672, 15, 15]" = torch.ops.aten.mul.Tensor(sigmoid_14, div_42);  sigmoid_14 = div_42 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_73: "f32[1, 112, 15, 15]" = torch.ops.aten.convolution.default(mul_100, arg276_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_100 = arg276_1 = None
        unsqueeze_344: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(arg277_1, -1);  arg277_1 = None
        unsqueeze_345: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_344, -1);  unsqueeze_344 = None
        sub_43: "f32[1, 112, 15, 15]" = torch.ops.aten.sub.Tensor(convolution_73, unsqueeze_345);  convolution_73 = unsqueeze_345 = None
        add_139: "f32[112]" = torch.ops.aten.add.Tensor(arg278_1, 1e-05);  arg278_1 = None
        rsqrt_43: "f32[112]" = torch.ops.aten.rsqrt.default(add_139);  add_139 = None
        unsqueeze_346: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_43, -1);  rsqrt_43 = None
        unsqueeze_347: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_346, -1);  unsqueeze_346 = None
        mul_101: "f32[1, 112, 15, 15]" = torch.ops.aten.mul.Tensor(sub_43, unsqueeze_347);  sub_43 = unsqueeze_347 = None
        unsqueeze_348: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(arg279_1, -1);  arg279_1 = None
        unsqueeze_349: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_348, -1);  unsqueeze_348 = None
        mul_102: "f32[1, 112, 15, 15]" = torch.ops.aten.mul.Tensor(mul_101, unsqueeze_349);  mul_101 = unsqueeze_349 = None
        unsqueeze_350: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(arg280_1, -1);  arg280_1 = None
        unsqueeze_351: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_350, -1);  unsqueeze_350 = None
        add_140: "f32[1, 112, 15, 15]" = torch.ops.aten.add.Tensor(mul_102, unsqueeze_351);  mul_102 = unsqueeze_351 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:168 in forward, code: result += input
        add_141: "f32[1, 112, 15, 15]" = torch.ops.aten.add.Tensor(add_140, add_131);  add_140 = add_131 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_74: "f32[1, 672, 15, 15]" = torch.ops.aten.convolution.default(add_141, arg281_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg281_1 = None
        unsqueeze_352: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg282_1, -1);  arg282_1 = None
        unsqueeze_353: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_352, -1);  unsqueeze_352 = None
        sub_44: "f32[1, 672, 15, 15]" = torch.ops.aten.sub.Tensor(convolution_74, unsqueeze_353);  convolution_74 = unsqueeze_353 = None
        add_142: "f32[672]" = torch.ops.aten.add.Tensor(arg283_1, 1e-05);  arg283_1 = None
        rsqrt_44: "f32[672]" = torch.ops.aten.rsqrt.default(add_142);  add_142 = None
        unsqueeze_354: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_44, -1);  rsqrt_44 = None
        unsqueeze_355: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_354, -1);  unsqueeze_354 = None
        mul_103: "f32[1, 672, 15, 15]" = torch.ops.aten.mul.Tensor(sub_44, unsqueeze_355);  sub_44 = unsqueeze_355 = None
        unsqueeze_356: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg284_1, -1);  arg284_1 = None
        unsqueeze_357: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_356, -1);  unsqueeze_356 = None
        mul_104: "f32[1, 672, 15, 15]" = torch.ops.aten.mul.Tensor(mul_103, unsqueeze_357);  mul_103 = unsqueeze_357 = None
        unsqueeze_358: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg285_1, -1);  arg285_1 = None
        unsqueeze_359: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_358, -1);  unsqueeze_358 = None
        add_143: "f32[1, 672, 15, 15]" = torch.ops.aten.add.Tensor(mul_104, unsqueeze_359);  mul_104 = unsqueeze_359 = None
        neg_44: "f32[1, 672, 15, 15]" = torch.ops.aten.neg.default(add_143)
        exp_44: "f32[1, 672, 15, 15]" = torch.ops.aten.exp.default(neg_44);  neg_44 = None
        add_144: "f32[1, 672, 15, 15]" = torch.ops.aten.add.Tensor(exp_44, 1);  exp_44 = None
        div_44: "f32[1, 672, 15, 15]" = torch.ops.aten.div.Tensor(add_143, add_144);  add_143 = add_144 = None
        convolution_75: "f32[1, 672, 15, 15]" = torch.ops.aten.convolution.default(div_44, arg286_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 672);  div_44 = arg286_1 = None
        unsqueeze_360: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg287_1, -1);  arg287_1 = None
        unsqueeze_361: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_360, -1);  unsqueeze_360 = None
        sub_45: "f32[1, 672, 15, 15]" = torch.ops.aten.sub.Tensor(convolution_75, unsqueeze_361);  convolution_75 = unsqueeze_361 = None
        add_145: "f32[672]" = torch.ops.aten.add.Tensor(arg288_1, 1e-05);  arg288_1 = None
        rsqrt_45: "f32[672]" = torch.ops.aten.rsqrt.default(add_145);  add_145 = None
        unsqueeze_362: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_45, -1);  rsqrt_45 = None
        unsqueeze_363: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_362, -1);  unsqueeze_362 = None
        mul_105: "f32[1, 672, 15, 15]" = torch.ops.aten.mul.Tensor(sub_45, unsqueeze_363);  sub_45 = unsqueeze_363 = None
        unsqueeze_364: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg289_1, -1);  arg289_1 = None
        unsqueeze_365: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_364, -1);  unsqueeze_364 = None
        mul_106: "f32[1, 672, 15, 15]" = torch.ops.aten.mul.Tensor(mul_105, unsqueeze_365);  mul_105 = unsqueeze_365 = None
        unsqueeze_366: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg290_1, -1);  arg290_1 = None
        unsqueeze_367: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_366, -1);  unsqueeze_366 = None
        add_146: "f32[1, 672, 15, 15]" = torch.ops.aten.add.Tensor(mul_106, unsqueeze_367);  mul_106 = unsqueeze_367 = None
        neg_45: "f32[1, 672, 15, 15]" = torch.ops.aten.neg.default(add_146)
        exp_45: "f32[1, 672, 15, 15]" = torch.ops.aten.exp.default(neg_45);  neg_45 = None
        add_147: "f32[1, 672, 15, 15]" = torch.ops.aten.add.Tensor(exp_45, 1);  exp_45 = None
        div_45: "f32[1, 672, 15, 15]" = torch.ops.aten.div.Tensor(add_146, add_147);  add_146 = add_147 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_15: "f32[1, 672, 1, 1]" = torch.ops.aten.mean.dim(div_45, [-1, -2], True)

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:254 in _scale, code: scale = self.fc1(scale)
        convolution_76: "f32[1, 28, 1, 1]" = torch.ops.aten.convolution.default(mean_15, arg291_1, arg292_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mean_15 = arg291_1 = arg292_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        neg_46: "f32[1, 28, 1, 1]" = torch.ops.aten.neg.default(convolution_76)
        exp_46: "f32[1, 28, 1, 1]" = torch.ops.aten.exp.default(neg_46);  neg_46 = None
        add_148: "f32[1, 28, 1, 1]" = torch.ops.aten.add.Tensor(exp_46, 1);  exp_46 = None
        div_46: "f32[1, 28, 1, 1]" = torch.ops.aten.div.Tensor(convolution_76, add_148);  convolution_76 = add_148 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:256 in _scale, code: scale = self.fc2(scale)
        convolution_77: "f32[1, 672, 1, 1]" = torch.ops.aten.convolution.default(div_46, arg293_1, arg294_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_46 = arg293_1 = arg294_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_15: "f32[1, 672, 1, 1]" = torch.ops.aten.sigmoid.default(convolution_77);  convolution_77 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_107: "f32[1, 672, 15, 15]" = torch.ops.aten.mul.Tensor(sigmoid_15, div_45);  sigmoid_15 = div_45 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_78: "f32[1, 112, 15, 15]" = torch.ops.aten.convolution.default(mul_107, arg295_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_107 = arg295_1 = None
        unsqueeze_368: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(arg296_1, -1);  arg296_1 = None
        unsqueeze_369: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_368, -1);  unsqueeze_368 = None
        sub_46: "f32[1, 112, 15, 15]" = torch.ops.aten.sub.Tensor(convolution_78, unsqueeze_369);  convolution_78 = unsqueeze_369 = None
        add_149: "f32[112]" = torch.ops.aten.add.Tensor(arg297_1, 1e-05);  arg297_1 = None
        rsqrt_46: "f32[112]" = torch.ops.aten.rsqrt.default(add_149);  add_149 = None
        unsqueeze_370: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_46, -1);  rsqrt_46 = None
        unsqueeze_371: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_370, -1);  unsqueeze_370 = None
        mul_108: "f32[1, 112, 15, 15]" = torch.ops.aten.mul.Tensor(sub_46, unsqueeze_371);  sub_46 = unsqueeze_371 = None
        unsqueeze_372: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(arg298_1, -1);  arg298_1 = None
        unsqueeze_373: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_372, -1);  unsqueeze_372 = None
        mul_109: "f32[1, 112, 15, 15]" = torch.ops.aten.mul.Tensor(mul_108, unsqueeze_373);  mul_108 = unsqueeze_373 = None
        unsqueeze_374: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(arg299_1, -1);  arg299_1 = None
        unsqueeze_375: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_374, -1);  unsqueeze_374 = None
        add_150: "f32[1, 112, 15, 15]" = torch.ops.aten.add.Tensor(mul_109, unsqueeze_375);  mul_109 = unsqueeze_375 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:168 in forward, code: result += input
        add_151: "f32[1, 112, 15, 15]" = torch.ops.aten.add.Tensor(add_150, add_141);  add_150 = add_141 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_79: "f32[1, 672, 15, 15]" = torch.ops.aten.convolution.default(add_151, arg300_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_151 = arg300_1 = None
        unsqueeze_376: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg301_1, -1);  arg301_1 = None
        unsqueeze_377: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_376, -1);  unsqueeze_376 = None
        sub_47: "f32[1, 672, 15, 15]" = torch.ops.aten.sub.Tensor(convolution_79, unsqueeze_377);  convolution_79 = unsqueeze_377 = None
        add_152: "f32[672]" = torch.ops.aten.add.Tensor(arg302_1, 1e-05);  arg302_1 = None
        rsqrt_47: "f32[672]" = torch.ops.aten.rsqrt.default(add_152);  add_152 = None
        unsqueeze_378: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_47, -1);  rsqrt_47 = None
        unsqueeze_379: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_378, -1);  unsqueeze_378 = None
        mul_110: "f32[1, 672, 15, 15]" = torch.ops.aten.mul.Tensor(sub_47, unsqueeze_379);  sub_47 = unsqueeze_379 = None
        unsqueeze_380: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg303_1, -1);  arg303_1 = None
        unsqueeze_381: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_380, -1);  unsqueeze_380 = None
        mul_111: "f32[1, 672, 15, 15]" = torch.ops.aten.mul.Tensor(mul_110, unsqueeze_381);  mul_110 = unsqueeze_381 = None
        unsqueeze_382: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg304_1, -1);  arg304_1 = None
        unsqueeze_383: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_382, -1);  unsqueeze_382 = None
        add_153: "f32[1, 672, 15, 15]" = torch.ops.aten.add.Tensor(mul_111, unsqueeze_383);  mul_111 = unsqueeze_383 = None
        neg_47: "f32[1, 672, 15, 15]" = torch.ops.aten.neg.default(add_153)
        exp_47: "f32[1, 672, 15, 15]" = torch.ops.aten.exp.default(neg_47);  neg_47 = None
        add_154: "f32[1, 672, 15, 15]" = torch.ops.aten.add.Tensor(exp_47, 1);  exp_47 = None
        div_47: "f32[1, 672, 15, 15]" = torch.ops.aten.div.Tensor(add_153, add_154);  add_153 = add_154 = None
        convolution_80: "f32[1, 672, 8, 8]" = torch.ops.aten.convolution.default(div_47, arg305_1, None, [2, 2], [2, 2], [1, 1], False, [0, 0], 672);  div_47 = arg305_1 = None
        unsqueeze_384: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg306_1, -1);  arg306_1 = None
        unsqueeze_385: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_384, -1);  unsqueeze_384 = None
        sub_48: "f32[1, 672, 8, 8]" = torch.ops.aten.sub.Tensor(convolution_80, unsqueeze_385);  convolution_80 = unsqueeze_385 = None
        add_155: "f32[672]" = torch.ops.aten.add.Tensor(arg307_1, 1e-05);  arg307_1 = None
        rsqrt_48: "f32[672]" = torch.ops.aten.rsqrt.default(add_155);  add_155 = None
        unsqueeze_386: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_48, -1);  rsqrt_48 = None
        unsqueeze_387: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_386, -1);  unsqueeze_386 = None
        mul_112: "f32[1, 672, 8, 8]" = torch.ops.aten.mul.Tensor(sub_48, unsqueeze_387);  sub_48 = unsqueeze_387 = None
        unsqueeze_388: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg308_1, -1);  arg308_1 = None
        unsqueeze_389: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_388, -1);  unsqueeze_388 = None
        mul_113: "f32[1, 672, 8, 8]" = torch.ops.aten.mul.Tensor(mul_112, unsqueeze_389);  mul_112 = unsqueeze_389 = None
        unsqueeze_390: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg309_1, -1);  arg309_1 = None
        unsqueeze_391: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_390, -1);  unsqueeze_390 = None
        add_156: "f32[1, 672, 8, 8]" = torch.ops.aten.add.Tensor(mul_113, unsqueeze_391);  mul_113 = unsqueeze_391 = None
        neg_48: "f32[1, 672, 8, 8]" = torch.ops.aten.neg.default(add_156)
        exp_48: "f32[1, 672, 8, 8]" = torch.ops.aten.exp.default(neg_48);  neg_48 = None
        add_157: "f32[1, 672, 8, 8]" = torch.ops.aten.add.Tensor(exp_48, 1);  exp_48 = None
        div_48: "f32[1, 672, 8, 8]" = torch.ops.aten.div.Tensor(add_156, add_157);  add_156 = add_157 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_16: "f32[1, 672, 1, 1]" = torch.ops.aten.mean.dim(div_48, [-1, -2], True)

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:254 in _scale, code: scale = self.fc1(scale)
        convolution_81: "f32[1, 28, 1, 1]" = torch.ops.aten.convolution.default(mean_16, arg310_1, arg311_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mean_16 = arg310_1 = arg311_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        neg_49: "f32[1, 28, 1, 1]" = torch.ops.aten.neg.default(convolution_81)
        exp_49: "f32[1, 28, 1, 1]" = torch.ops.aten.exp.default(neg_49);  neg_49 = None
        add_158: "f32[1, 28, 1, 1]" = torch.ops.aten.add.Tensor(exp_49, 1);  exp_49 = None
        div_49: "f32[1, 28, 1, 1]" = torch.ops.aten.div.Tensor(convolution_81, add_158);  convolution_81 = add_158 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:256 in _scale, code: scale = self.fc2(scale)
        convolution_82: "f32[1, 672, 1, 1]" = torch.ops.aten.convolution.default(div_49, arg312_1, arg313_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_49 = arg312_1 = arg313_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_16: "f32[1, 672, 1, 1]" = torch.ops.aten.sigmoid.default(convolution_82);  convolution_82 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_114: "f32[1, 672, 8, 8]" = torch.ops.aten.mul.Tensor(sigmoid_16, div_48);  sigmoid_16 = div_48 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_83: "f32[1, 192, 8, 8]" = torch.ops.aten.convolution.default(mul_114, arg314_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_114 = arg314_1 = None
        unsqueeze_392: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg315_1, -1);  arg315_1 = None
        unsqueeze_393: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_392, -1);  unsqueeze_392 = None
        sub_49: "f32[1, 192, 8, 8]" = torch.ops.aten.sub.Tensor(convolution_83, unsqueeze_393);  convolution_83 = unsqueeze_393 = None
        add_159: "f32[192]" = torch.ops.aten.add.Tensor(arg316_1, 1e-05);  arg316_1 = None
        rsqrt_49: "f32[192]" = torch.ops.aten.rsqrt.default(add_159);  add_159 = None
        unsqueeze_394: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_49, -1);  rsqrt_49 = None
        unsqueeze_395: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_394, -1);  unsqueeze_394 = None
        mul_115: "f32[1, 192, 8, 8]" = torch.ops.aten.mul.Tensor(sub_49, unsqueeze_395);  sub_49 = unsqueeze_395 = None
        unsqueeze_396: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg317_1, -1);  arg317_1 = None
        unsqueeze_397: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_396, -1);  unsqueeze_396 = None
        mul_116: "f32[1, 192, 8, 8]" = torch.ops.aten.mul.Tensor(mul_115, unsqueeze_397);  mul_115 = unsqueeze_397 = None
        unsqueeze_398: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg318_1, -1);  arg318_1 = None
        unsqueeze_399: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_398, -1);  unsqueeze_398 = None
        add_160: "f32[1, 192, 8, 8]" = torch.ops.aten.add.Tensor(mul_116, unsqueeze_399);  mul_116 = unsqueeze_399 = None
        convolution_84: "f32[1, 1152, 8, 8]" = torch.ops.aten.convolution.default(add_160, arg319_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg319_1 = None
        unsqueeze_400: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg320_1, -1);  arg320_1 = None
        unsqueeze_401: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_400, -1);  unsqueeze_400 = None
        sub_50: "f32[1, 1152, 8, 8]" = torch.ops.aten.sub.Tensor(convolution_84, unsqueeze_401);  convolution_84 = unsqueeze_401 = None
        add_161: "f32[1152]" = torch.ops.aten.add.Tensor(arg321_1, 1e-05);  arg321_1 = None
        rsqrt_50: "f32[1152]" = torch.ops.aten.rsqrt.default(add_161);  add_161 = None
        unsqueeze_402: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_50, -1);  rsqrt_50 = None
        unsqueeze_403: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_402, -1);  unsqueeze_402 = None
        mul_117: "f32[1, 1152, 8, 8]" = torch.ops.aten.mul.Tensor(sub_50, unsqueeze_403);  sub_50 = unsqueeze_403 = None
        unsqueeze_404: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg322_1, -1);  arg322_1 = None
        unsqueeze_405: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_404, -1);  unsqueeze_404 = None
        mul_118: "f32[1, 1152, 8, 8]" = torch.ops.aten.mul.Tensor(mul_117, unsqueeze_405);  mul_117 = unsqueeze_405 = None
        unsqueeze_406: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg323_1, -1);  arg323_1 = None
        unsqueeze_407: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_406, -1);  unsqueeze_406 = None
        add_162: "f32[1, 1152, 8, 8]" = torch.ops.aten.add.Tensor(mul_118, unsqueeze_407);  mul_118 = unsqueeze_407 = None
        neg_50: "f32[1, 1152, 8, 8]" = torch.ops.aten.neg.default(add_162)
        exp_50: "f32[1, 1152, 8, 8]" = torch.ops.aten.exp.default(neg_50);  neg_50 = None
        add_163: "f32[1, 1152, 8, 8]" = torch.ops.aten.add.Tensor(exp_50, 1);  exp_50 = None
        div_50: "f32[1, 1152, 8, 8]" = torch.ops.aten.div.Tensor(add_162, add_163);  add_162 = add_163 = None
        convolution_85: "f32[1, 1152, 8, 8]" = torch.ops.aten.convolution.default(div_50, arg324_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 1152);  div_50 = arg324_1 = None
        unsqueeze_408: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg325_1, -1);  arg325_1 = None
        unsqueeze_409: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_408, -1);  unsqueeze_408 = None
        sub_51: "f32[1, 1152, 8, 8]" = torch.ops.aten.sub.Tensor(convolution_85, unsqueeze_409);  convolution_85 = unsqueeze_409 = None
        add_164: "f32[1152]" = torch.ops.aten.add.Tensor(arg326_1, 1e-05);  arg326_1 = None
        rsqrt_51: "f32[1152]" = torch.ops.aten.rsqrt.default(add_164);  add_164 = None
        unsqueeze_410: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_51, -1);  rsqrt_51 = None
        unsqueeze_411: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_410, -1);  unsqueeze_410 = None
        mul_119: "f32[1, 1152, 8, 8]" = torch.ops.aten.mul.Tensor(sub_51, unsqueeze_411);  sub_51 = unsqueeze_411 = None
        unsqueeze_412: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg327_1, -1);  arg327_1 = None
        unsqueeze_413: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_412, -1);  unsqueeze_412 = None
        mul_120: "f32[1, 1152, 8, 8]" = torch.ops.aten.mul.Tensor(mul_119, unsqueeze_413);  mul_119 = unsqueeze_413 = None
        unsqueeze_414: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg328_1, -1);  arg328_1 = None
        unsqueeze_415: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_414, -1);  unsqueeze_414 = None
        add_165: "f32[1, 1152, 8, 8]" = torch.ops.aten.add.Tensor(mul_120, unsqueeze_415);  mul_120 = unsqueeze_415 = None
        neg_51: "f32[1, 1152, 8, 8]" = torch.ops.aten.neg.default(add_165)
        exp_51: "f32[1, 1152, 8, 8]" = torch.ops.aten.exp.default(neg_51);  neg_51 = None
        add_166: "f32[1, 1152, 8, 8]" = torch.ops.aten.add.Tensor(exp_51, 1);  exp_51 = None
        div_51: "f32[1, 1152, 8, 8]" = torch.ops.aten.div.Tensor(add_165, add_166);  add_165 = add_166 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_17: "f32[1, 1152, 1, 1]" = torch.ops.aten.mean.dim(div_51, [-1, -2], True)

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:254 in _scale, code: scale = self.fc1(scale)
        convolution_86: "f32[1, 48, 1, 1]" = torch.ops.aten.convolution.default(mean_17, arg329_1, arg330_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mean_17 = arg329_1 = arg330_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        neg_52: "f32[1, 48, 1, 1]" = torch.ops.aten.neg.default(convolution_86)
        exp_52: "f32[1, 48, 1, 1]" = torch.ops.aten.exp.default(neg_52);  neg_52 = None
        add_167: "f32[1, 48, 1, 1]" = torch.ops.aten.add.Tensor(exp_52, 1);  exp_52 = None
        div_52: "f32[1, 48, 1, 1]" = torch.ops.aten.div.Tensor(convolution_86, add_167);  convolution_86 = add_167 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:256 in _scale, code: scale = self.fc2(scale)
        convolution_87: "f32[1, 1152, 1, 1]" = torch.ops.aten.convolution.default(div_52, arg331_1, arg332_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_52 = arg331_1 = arg332_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_17: "f32[1, 1152, 1, 1]" = torch.ops.aten.sigmoid.default(convolution_87);  convolution_87 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_121: "f32[1, 1152, 8, 8]" = torch.ops.aten.mul.Tensor(sigmoid_17, div_51);  sigmoid_17 = div_51 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_88: "f32[1, 192, 8, 8]" = torch.ops.aten.convolution.default(mul_121, arg333_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_121 = arg333_1 = None
        unsqueeze_416: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg334_1, -1);  arg334_1 = None
        unsqueeze_417: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_416, -1);  unsqueeze_416 = None
        sub_52: "f32[1, 192, 8, 8]" = torch.ops.aten.sub.Tensor(convolution_88, unsqueeze_417);  convolution_88 = unsqueeze_417 = None
        add_168: "f32[192]" = torch.ops.aten.add.Tensor(arg335_1, 1e-05);  arg335_1 = None
        rsqrt_52: "f32[192]" = torch.ops.aten.rsqrt.default(add_168);  add_168 = None
        unsqueeze_418: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_52, -1);  rsqrt_52 = None
        unsqueeze_419: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_418, -1);  unsqueeze_418 = None
        mul_122: "f32[1, 192, 8, 8]" = torch.ops.aten.mul.Tensor(sub_52, unsqueeze_419);  sub_52 = unsqueeze_419 = None
        unsqueeze_420: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg336_1, -1);  arg336_1 = None
        unsqueeze_421: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_420, -1);  unsqueeze_420 = None
        mul_123: "f32[1, 192, 8, 8]" = torch.ops.aten.mul.Tensor(mul_122, unsqueeze_421);  mul_122 = unsqueeze_421 = None
        unsqueeze_422: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg337_1, -1);  arg337_1 = None
        unsqueeze_423: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_422, -1);  unsqueeze_422 = None
        add_169: "f32[1, 192, 8, 8]" = torch.ops.aten.add.Tensor(mul_123, unsqueeze_423);  mul_123 = unsqueeze_423 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:168 in forward, code: result += input
        add_170: "f32[1, 192, 8, 8]" = torch.ops.aten.add.Tensor(add_169, add_160);  add_169 = add_160 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_89: "f32[1, 1152, 8, 8]" = torch.ops.aten.convolution.default(add_170, arg338_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg338_1 = None
        unsqueeze_424: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg339_1, -1);  arg339_1 = None
        unsqueeze_425: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_424, -1);  unsqueeze_424 = None
        sub_53: "f32[1, 1152, 8, 8]" = torch.ops.aten.sub.Tensor(convolution_89, unsqueeze_425);  convolution_89 = unsqueeze_425 = None
        add_171: "f32[1152]" = torch.ops.aten.add.Tensor(arg340_1, 1e-05);  arg340_1 = None
        rsqrt_53: "f32[1152]" = torch.ops.aten.rsqrt.default(add_171);  add_171 = None
        unsqueeze_426: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_53, -1);  rsqrt_53 = None
        unsqueeze_427: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_426, -1);  unsqueeze_426 = None
        mul_124: "f32[1, 1152, 8, 8]" = torch.ops.aten.mul.Tensor(sub_53, unsqueeze_427);  sub_53 = unsqueeze_427 = None
        unsqueeze_428: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg341_1, -1);  arg341_1 = None
        unsqueeze_429: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_428, -1);  unsqueeze_428 = None
        mul_125: "f32[1, 1152, 8, 8]" = torch.ops.aten.mul.Tensor(mul_124, unsqueeze_429);  mul_124 = unsqueeze_429 = None
        unsqueeze_430: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg342_1, -1);  arg342_1 = None
        unsqueeze_431: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_430, -1);  unsqueeze_430 = None
        add_172: "f32[1, 1152, 8, 8]" = torch.ops.aten.add.Tensor(mul_125, unsqueeze_431);  mul_125 = unsqueeze_431 = None
        neg_53: "f32[1, 1152, 8, 8]" = torch.ops.aten.neg.default(add_172)
        exp_53: "f32[1, 1152, 8, 8]" = torch.ops.aten.exp.default(neg_53);  neg_53 = None
        add_173: "f32[1, 1152, 8, 8]" = torch.ops.aten.add.Tensor(exp_53, 1);  exp_53 = None
        div_53: "f32[1, 1152, 8, 8]" = torch.ops.aten.div.Tensor(add_172, add_173);  add_172 = add_173 = None
        convolution_90: "f32[1, 1152, 8, 8]" = torch.ops.aten.convolution.default(div_53, arg343_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 1152);  div_53 = arg343_1 = None
        unsqueeze_432: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg344_1, -1);  arg344_1 = None
        unsqueeze_433: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_432, -1);  unsqueeze_432 = None
        sub_54: "f32[1, 1152, 8, 8]" = torch.ops.aten.sub.Tensor(convolution_90, unsqueeze_433);  convolution_90 = unsqueeze_433 = None
        add_174: "f32[1152]" = torch.ops.aten.add.Tensor(arg345_1, 1e-05);  arg345_1 = None
        rsqrt_54: "f32[1152]" = torch.ops.aten.rsqrt.default(add_174);  add_174 = None
        unsqueeze_434: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_54, -1);  rsqrt_54 = None
        unsqueeze_435: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_434, -1);  unsqueeze_434 = None
        mul_126: "f32[1, 1152, 8, 8]" = torch.ops.aten.mul.Tensor(sub_54, unsqueeze_435);  sub_54 = unsqueeze_435 = None
        unsqueeze_436: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg346_1, -1);  arg346_1 = None
        unsqueeze_437: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_436, -1);  unsqueeze_436 = None
        mul_127: "f32[1, 1152, 8, 8]" = torch.ops.aten.mul.Tensor(mul_126, unsqueeze_437);  mul_126 = unsqueeze_437 = None
        unsqueeze_438: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg347_1, -1);  arg347_1 = None
        unsqueeze_439: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_438, -1);  unsqueeze_438 = None
        add_175: "f32[1, 1152, 8, 8]" = torch.ops.aten.add.Tensor(mul_127, unsqueeze_439);  mul_127 = unsqueeze_439 = None
        neg_54: "f32[1, 1152, 8, 8]" = torch.ops.aten.neg.default(add_175)
        exp_54: "f32[1, 1152, 8, 8]" = torch.ops.aten.exp.default(neg_54);  neg_54 = None
        add_176: "f32[1, 1152, 8, 8]" = torch.ops.aten.add.Tensor(exp_54, 1);  exp_54 = None
        div_54: "f32[1, 1152, 8, 8]" = torch.ops.aten.div.Tensor(add_175, add_176);  add_175 = add_176 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_18: "f32[1, 1152, 1, 1]" = torch.ops.aten.mean.dim(div_54, [-1, -2], True)

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:254 in _scale, code: scale = self.fc1(scale)
        convolution_91: "f32[1, 48, 1, 1]" = torch.ops.aten.convolution.default(mean_18, arg348_1, arg349_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mean_18 = arg348_1 = arg349_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        neg_55: "f32[1, 48, 1, 1]" = torch.ops.aten.neg.default(convolution_91)
        exp_55: "f32[1, 48, 1, 1]" = torch.ops.aten.exp.default(neg_55);  neg_55 = None
        add_177: "f32[1, 48, 1, 1]" = torch.ops.aten.add.Tensor(exp_55, 1);  exp_55 = None
        div_55: "f32[1, 48, 1, 1]" = torch.ops.aten.div.Tensor(convolution_91, add_177);  convolution_91 = add_177 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:256 in _scale, code: scale = self.fc2(scale)
        convolution_92: "f32[1, 1152, 1, 1]" = torch.ops.aten.convolution.default(div_55, arg350_1, arg351_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_55 = arg350_1 = arg351_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_18: "f32[1, 1152, 1, 1]" = torch.ops.aten.sigmoid.default(convolution_92);  convolution_92 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_128: "f32[1, 1152, 8, 8]" = torch.ops.aten.mul.Tensor(sigmoid_18, div_54);  sigmoid_18 = div_54 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_93: "f32[1, 192, 8, 8]" = torch.ops.aten.convolution.default(mul_128, arg352_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_128 = arg352_1 = None
        unsqueeze_440: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg353_1, -1);  arg353_1 = None
        unsqueeze_441: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_440, -1);  unsqueeze_440 = None
        sub_55: "f32[1, 192, 8, 8]" = torch.ops.aten.sub.Tensor(convolution_93, unsqueeze_441);  convolution_93 = unsqueeze_441 = None
        add_178: "f32[192]" = torch.ops.aten.add.Tensor(arg354_1, 1e-05);  arg354_1 = None
        rsqrt_55: "f32[192]" = torch.ops.aten.rsqrt.default(add_178);  add_178 = None
        unsqueeze_442: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_55, -1);  rsqrt_55 = None
        unsqueeze_443: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_442, -1);  unsqueeze_442 = None
        mul_129: "f32[1, 192, 8, 8]" = torch.ops.aten.mul.Tensor(sub_55, unsqueeze_443);  sub_55 = unsqueeze_443 = None
        unsqueeze_444: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg355_1, -1);  arg355_1 = None
        unsqueeze_445: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_444, -1);  unsqueeze_444 = None
        mul_130: "f32[1, 192, 8, 8]" = torch.ops.aten.mul.Tensor(mul_129, unsqueeze_445);  mul_129 = unsqueeze_445 = None
        unsqueeze_446: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg356_1, -1);  arg356_1 = None
        unsqueeze_447: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_446, -1);  unsqueeze_446 = None
        add_179: "f32[1, 192, 8, 8]" = torch.ops.aten.add.Tensor(mul_130, unsqueeze_447);  mul_130 = unsqueeze_447 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:168 in forward, code: result += input
        add_180: "f32[1, 192, 8, 8]" = torch.ops.aten.add.Tensor(add_179, add_170);  add_179 = add_170 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_94: "f32[1, 1152, 8, 8]" = torch.ops.aten.convolution.default(add_180, arg357_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg357_1 = None
        unsqueeze_448: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg358_1, -1);  arg358_1 = None
        unsqueeze_449: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_448, -1);  unsqueeze_448 = None
        sub_56: "f32[1, 1152, 8, 8]" = torch.ops.aten.sub.Tensor(convolution_94, unsqueeze_449);  convolution_94 = unsqueeze_449 = None
        add_181: "f32[1152]" = torch.ops.aten.add.Tensor(arg359_1, 1e-05);  arg359_1 = None
        rsqrt_56: "f32[1152]" = torch.ops.aten.rsqrt.default(add_181);  add_181 = None
        unsqueeze_450: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_56, -1);  rsqrt_56 = None
        unsqueeze_451: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_450, -1);  unsqueeze_450 = None
        mul_131: "f32[1, 1152, 8, 8]" = torch.ops.aten.mul.Tensor(sub_56, unsqueeze_451);  sub_56 = unsqueeze_451 = None
        unsqueeze_452: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg360_1, -1);  arg360_1 = None
        unsqueeze_453: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_452, -1);  unsqueeze_452 = None
        mul_132: "f32[1, 1152, 8, 8]" = torch.ops.aten.mul.Tensor(mul_131, unsqueeze_453);  mul_131 = unsqueeze_453 = None
        unsqueeze_454: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg361_1, -1);  arg361_1 = None
        unsqueeze_455: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_454, -1);  unsqueeze_454 = None
        add_182: "f32[1, 1152, 8, 8]" = torch.ops.aten.add.Tensor(mul_132, unsqueeze_455);  mul_132 = unsqueeze_455 = None
        neg_56: "f32[1, 1152, 8, 8]" = torch.ops.aten.neg.default(add_182)
        exp_56: "f32[1, 1152, 8, 8]" = torch.ops.aten.exp.default(neg_56);  neg_56 = None
        add_183: "f32[1, 1152, 8, 8]" = torch.ops.aten.add.Tensor(exp_56, 1);  exp_56 = None
        div_56: "f32[1, 1152, 8, 8]" = torch.ops.aten.div.Tensor(add_182, add_183);  add_182 = add_183 = None
        convolution_95: "f32[1, 1152, 8, 8]" = torch.ops.aten.convolution.default(div_56, arg362_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 1152);  div_56 = arg362_1 = None
        unsqueeze_456: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg363_1, -1);  arg363_1 = None
        unsqueeze_457: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_456, -1);  unsqueeze_456 = None
        sub_57: "f32[1, 1152, 8, 8]" = torch.ops.aten.sub.Tensor(convolution_95, unsqueeze_457);  convolution_95 = unsqueeze_457 = None
        add_184: "f32[1152]" = torch.ops.aten.add.Tensor(arg364_1, 1e-05);  arg364_1 = None
        rsqrt_57: "f32[1152]" = torch.ops.aten.rsqrt.default(add_184);  add_184 = None
        unsqueeze_458: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_57, -1);  rsqrt_57 = None
        unsqueeze_459: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_458, -1);  unsqueeze_458 = None
        mul_133: "f32[1, 1152, 8, 8]" = torch.ops.aten.mul.Tensor(sub_57, unsqueeze_459);  sub_57 = unsqueeze_459 = None
        unsqueeze_460: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg365_1, -1);  arg365_1 = None
        unsqueeze_461: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_460, -1);  unsqueeze_460 = None
        mul_134: "f32[1, 1152, 8, 8]" = torch.ops.aten.mul.Tensor(mul_133, unsqueeze_461);  mul_133 = unsqueeze_461 = None
        unsqueeze_462: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg366_1, -1);  arg366_1 = None
        unsqueeze_463: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_462, -1);  unsqueeze_462 = None
        add_185: "f32[1, 1152, 8, 8]" = torch.ops.aten.add.Tensor(mul_134, unsqueeze_463);  mul_134 = unsqueeze_463 = None
        neg_57: "f32[1, 1152, 8, 8]" = torch.ops.aten.neg.default(add_185)
        exp_57: "f32[1, 1152, 8, 8]" = torch.ops.aten.exp.default(neg_57);  neg_57 = None
        add_186: "f32[1, 1152, 8, 8]" = torch.ops.aten.add.Tensor(exp_57, 1);  exp_57 = None
        div_57: "f32[1, 1152, 8, 8]" = torch.ops.aten.div.Tensor(add_185, add_186);  add_185 = add_186 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_19: "f32[1, 1152, 1, 1]" = torch.ops.aten.mean.dim(div_57, [-1, -2], True)

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:254 in _scale, code: scale = self.fc1(scale)
        convolution_96: "f32[1, 48, 1, 1]" = torch.ops.aten.convolution.default(mean_19, arg367_1, arg368_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mean_19 = arg367_1 = arg368_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        neg_58: "f32[1, 48, 1, 1]" = torch.ops.aten.neg.default(convolution_96)
        exp_58: "f32[1, 48, 1, 1]" = torch.ops.aten.exp.default(neg_58);  neg_58 = None
        add_187: "f32[1, 48, 1, 1]" = torch.ops.aten.add.Tensor(exp_58, 1);  exp_58 = None
        div_58: "f32[1, 48, 1, 1]" = torch.ops.aten.div.Tensor(convolution_96, add_187);  convolution_96 = add_187 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:256 in _scale, code: scale = self.fc2(scale)
        convolution_97: "f32[1, 1152, 1, 1]" = torch.ops.aten.convolution.default(div_58, arg369_1, arg370_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_58 = arg369_1 = arg370_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_19: "f32[1, 1152, 1, 1]" = torch.ops.aten.sigmoid.default(convolution_97);  convolution_97 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_135: "f32[1, 1152, 8, 8]" = torch.ops.aten.mul.Tensor(sigmoid_19, div_57);  sigmoid_19 = div_57 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_98: "f32[1, 192, 8, 8]" = torch.ops.aten.convolution.default(mul_135, arg371_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_135 = arg371_1 = None
        unsqueeze_464: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg372_1, -1);  arg372_1 = None
        unsqueeze_465: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_464, -1);  unsqueeze_464 = None
        sub_58: "f32[1, 192, 8, 8]" = torch.ops.aten.sub.Tensor(convolution_98, unsqueeze_465);  convolution_98 = unsqueeze_465 = None
        add_188: "f32[192]" = torch.ops.aten.add.Tensor(arg373_1, 1e-05);  arg373_1 = None
        rsqrt_58: "f32[192]" = torch.ops.aten.rsqrt.default(add_188);  add_188 = None
        unsqueeze_466: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_58, -1);  rsqrt_58 = None
        unsqueeze_467: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_466, -1);  unsqueeze_466 = None
        mul_136: "f32[1, 192, 8, 8]" = torch.ops.aten.mul.Tensor(sub_58, unsqueeze_467);  sub_58 = unsqueeze_467 = None
        unsqueeze_468: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg374_1, -1);  arg374_1 = None
        unsqueeze_469: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_468, -1);  unsqueeze_468 = None
        mul_137: "f32[1, 192, 8, 8]" = torch.ops.aten.mul.Tensor(mul_136, unsqueeze_469);  mul_136 = unsqueeze_469 = None
        unsqueeze_470: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg375_1, -1);  arg375_1 = None
        unsqueeze_471: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_470, -1);  unsqueeze_470 = None
        add_189: "f32[1, 192, 8, 8]" = torch.ops.aten.add.Tensor(mul_137, unsqueeze_471);  mul_137 = unsqueeze_471 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:168 in forward, code: result += input
        add_190: "f32[1, 192, 8, 8]" = torch.ops.aten.add.Tensor(add_189, add_180);  add_189 = add_180 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_99: "f32[1, 1152, 8, 8]" = torch.ops.aten.convolution.default(add_190, arg376_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg376_1 = None
        unsqueeze_472: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg377_1, -1);  arg377_1 = None
        unsqueeze_473: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_472, -1);  unsqueeze_472 = None
        sub_59: "f32[1, 1152, 8, 8]" = torch.ops.aten.sub.Tensor(convolution_99, unsqueeze_473);  convolution_99 = unsqueeze_473 = None
        add_191: "f32[1152]" = torch.ops.aten.add.Tensor(arg378_1, 1e-05);  arg378_1 = None
        rsqrt_59: "f32[1152]" = torch.ops.aten.rsqrt.default(add_191);  add_191 = None
        unsqueeze_474: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_59, -1);  rsqrt_59 = None
        unsqueeze_475: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_474, -1);  unsqueeze_474 = None
        mul_138: "f32[1, 1152, 8, 8]" = torch.ops.aten.mul.Tensor(sub_59, unsqueeze_475);  sub_59 = unsqueeze_475 = None
        unsqueeze_476: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg379_1, -1);  arg379_1 = None
        unsqueeze_477: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_476, -1);  unsqueeze_476 = None
        mul_139: "f32[1, 1152, 8, 8]" = torch.ops.aten.mul.Tensor(mul_138, unsqueeze_477);  mul_138 = unsqueeze_477 = None
        unsqueeze_478: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg380_1, -1);  arg380_1 = None
        unsqueeze_479: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_478, -1);  unsqueeze_478 = None
        add_192: "f32[1, 1152, 8, 8]" = torch.ops.aten.add.Tensor(mul_139, unsqueeze_479);  mul_139 = unsqueeze_479 = None
        neg_59: "f32[1, 1152, 8, 8]" = torch.ops.aten.neg.default(add_192)
        exp_59: "f32[1, 1152, 8, 8]" = torch.ops.aten.exp.default(neg_59);  neg_59 = None
        add_193: "f32[1, 1152, 8, 8]" = torch.ops.aten.add.Tensor(exp_59, 1);  exp_59 = None
        div_59: "f32[1, 1152, 8, 8]" = torch.ops.aten.div.Tensor(add_192, add_193);  add_192 = add_193 = None
        convolution_100: "f32[1, 1152, 8, 8]" = torch.ops.aten.convolution.default(div_59, arg381_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 1152);  div_59 = arg381_1 = None
        unsqueeze_480: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg382_1, -1);  arg382_1 = None
        unsqueeze_481: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_480, -1);  unsqueeze_480 = None
        sub_60: "f32[1, 1152, 8, 8]" = torch.ops.aten.sub.Tensor(convolution_100, unsqueeze_481);  convolution_100 = unsqueeze_481 = None
        add_194: "f32[1152]" = torch.ops.aten.add.Tensor(arg383_1, 1e-05);  arg383_1 = None
        rsqrt_60: "f32[1152]" = torch.ops.aten.rsqrt.default(add_194);  add_194 = None
        unsqueeze_482: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_60, -1);  rsqrt_60 = None
        unsqueeze_483: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_482, -1);  unsqueeze_482 = None
        mul_140: "f32[1, 1152, 8, 8]" = torch.ops.aten.mul.Tensor(sub_60, unsqueeze_483);  sub_60 = unsqueeze_483 = None
        unsqueeze_484: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg384_1, -1);  arg384_1 = None
        unsqueeze_485: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_484, -1);  unsqueeze_484 = None
        mul_141: "f32[1, 1152, 8, 8]" = torch.ops.aten.mul.Tensor(mul_140, unsqueeze_485);  mul_140 = unsqueeze_485 = None
        unsqueeze_486: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg385_1, -1);  arg385_1 = None
        unsqueeze_487: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_486, -1);  unsqueeze_486 = None
        add_195: "f32[1, 1152, 8, 8]" = torch.ops.aten.add.Tensor(mul_141, unsqueeze_487);  mul_141 = unsqueeze_487 = None
        neg_60: "f32[1, 1152, 8, 8]" = torch.ops.aten.neg.default(add_195)
        exp_60: "f32[1, 1152, 8, 8]" = torch.ops.aten.exp.default(neg_60);  neg_60 = None
        add_196: "f32[1, 1152, 8, 8]" = torch.ops.aten.add.Tensor(exp_60, 1);  exp_60 = None
        div_60: "f32[1, 1152, 8, 8]" = torch.ops.aten.div.Tensor(add_195, add_196);  add_195 = add_196 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_20: "f32[1, 1152, 1, 1]" = torch.ops.aten.mean.dim(div_60, [-1, -2], True)

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:254 in _scale, code: scale = self.fc1(scale)
        convolution_101: "f32[1, 48, 1, 1]" = torch.ops.aten.convolution.default(mean_20, arg386_1, arg387_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mean_20 = arg386_1 = arg387_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        neg_61: "f32[1, 48, 1, 1]" = torch.ops.aten.neg.default(convolution_101)
        exp_61: "f32[1, 48, 1, 1]" = torch.ops.aten.exp.default(neg_61);  neg_61 = None
        add_197: "f32[1, 48, 1, 1]" = torch.ops.aten.add.Tensor(exp_61, 1);  exp_61 = None
        div_61: "f32[1, 48, 1, 1]" = torch.ops.aten.div.Tensor(convolution_101, add_197);  convolution_101 = add_197 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:256 in _scale, code: scale = self.fc2(scale)
        convolution_102: "f32[1, 1152, 1, 1]" = torch.ops.aten.convolution.default(div_61, arg388_1, arg389_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_61 = arg388_1 = arg389_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_20: "f32[1, 1152, 1, 1]" = torch.ops.aten.sigmoid.default(convolution_102);  convolution_102 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_142: "f32[1, 1152, 8, 8]" = torch.ops.aten.mul.Tensor(sigmoid_20, div_60);  sigmoid_20 = div_60 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_103: "f32[1, 192, 8, 8]" = torch.ops.aten.convolution.default(mul_142, arg390_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_142 = arg390_1 = None
        unsqueeze_488: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg391_1, -1);  arg391_1 = None
        unsqueeze_489: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_488, -1);  unsqueeze_488 = None
        sub_61: "f32[1, 192, 8, 8]" = torch.ops.aten.sub.Tensor(convolution_103, unsqueeze_489);  convolution_103 = unsqueeze_489 = None
        add_198: "f32[192]" = torch.ops.aten.add.Tensor(arg392_1, 1e-05);  arg392_1 = None
        rsqrt_61: "f32[192]" = torch.ops.aten.rsqrt.default(add_198);  add_198 = None
        unsqueeze_490: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_61, -1);  rsqrt_61 = None
        unsqueeze_491: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_490, -1);  unsqueeze_490 = None
        mul_143: "f32[1, 192, 8, 8]" = torch.ops.aten.mul.Tensor(sub_61, unsqueeze_491);  sub_61 = unsqueeze_491 = None
        unsqueeze_492: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg393_1, -1);  arg393_1 = None
        unsqueeze_493: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_492, -1);  unsqueeze_492 = None
        mul_144: "f32[1, 192, 8, 8]" = torch.ops.aten.mul.Tensor(mul_143, unsqueeze_493);  mul_143 = unsqueeze_493 = None
        unsqueeze_494: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg394_1, -1);  arg394_1 = None
        unsqueeze_495: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_494, -1);  unsqueeze_494 = None
        add_199: "f32[1, 192, 8, 8]" = torch.ops.aten.add.Tensor(mul_144, unsqueeze_495);  mul_144 = unsqueeze_495 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:168 in forward, code: result += input
        add_200: "f32[1, 192, 8, 8]" = torch.ops.aten.add.Tensor(add_199, add_190);  add_199 = add_190 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_104: "f32[1, 1152, 8, 8]" = torch.ops.aten.convolution.default(add_200, arg395_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_200 = arg395_1 = None
        unsqueeze_496: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg396_1, -1);  arg396_1 = None
        unsqueeze_497: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_496, -1);  unsqueeze_496 = None
        sub_62: "f32[1, 1152, 8, 8]" = torch.ops.aten.sub.Tensor(convolution_104, unsqueeze_497);  convolution_104 = unsqueeze_497 = None
        add_201: "f32[1152]" = torch.ops.aten.add.Tensor(arg397_1, 1e-05);  arg397_1 = None
        rsqrt_62: "f32[1152]" = torch.ops.aten.rsqrt.default(add_201);  add_201 = None
        unsqueeze_498: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_62, -1);  rsqrt_62 = None
        unsqueeze_499: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_498, -1);  unsqueeze_498 = None
        mul_145: "f32[1, 1152, 8, 8]" = torch.ops.aten.mul.Tensor(sub_62, unsqueeze_499);  sub_62 = unsqueeze_499 = None
        unsqueeze_500: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg398_1, -1);  arg398_1 = None
        unsqueeze_501: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_500, -1);  unsqueeze_500 = None
        mul_146: "f32[1, 1152, 8, 8]" = torch.ops.aten.mul.Tensor(mul_145, unsqueeze_501);  mul_145 = unsqueeze_501 = None
        unsqueeze_502: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg399_1, -1);  arg399_1 = None
        unsqueeze_503: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_502, -1);  unsqueeze_502 = None
        add_202: "f32[1, 1152, 8, 8]" = torch.ops.aten.add.Tensor(mul_146, unsqueeze_503);  mul_146 = unsqueeze_503 = None
        neg_62: "f32[1, 1152, 8, 8]" = torch.ops.aten.neg.default(add_202)
        exp_62: "f32[1, 1152, 8, 8]" = torch.ops.aten.exp.default(neg_62);  neg_62 = None
        add_203: "f32[1, 1152, 8, 8]" = torch.ops.aten.add.Tensor(exp_62, 1);  exp_62 = None
        div_62: "f32[1, 1152, 8, 8]" = torch.ops.aten.div.Tensor(add_202, add_203);  add_202 = add_203 = None
        convolution_105: "f32[1, 1152, 8, 8]" = torch.ops.aten.convolution.default(div_62, arg400_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1152);  div_62 = arg400_1 = None
        unsqueeze_504: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg401_1, -1);  arg401_1 = None
        unsqueeze_505: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_504, -1);  unsqueeze_504 = None
        sub_63: "f32[1, 1152, 8, 8]" = torch.ops.aten.sub.Tensor(convolution_105, unsqueeze_505);  convolution_105 = unsqueeze_505 = None
        add_204: "f32[1152]" = torch.ops.aten.add.Tensor(arg402_1, 1e-05);  arg402_1 = None
        rsqrt_63: "f32[1152]" = torch.ops.aten.rsqrt.default(add_204);  add_204 = None
        unsqueeze_506: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_63, -1);  rsqrt_63 = None
        unsqueeze_507: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_506, -1);  unsqueeze_506 = None
        mul_147: "f32[1, 1152, 8, 8]" = torch.ops.aten.mul.Tensor(sub_63, unsqueeze_507);  sub_63 = unsqueeze_507 = None
        unsqueeze_508: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg403_1, -1);  arg403_1 = None
        unsqueeze_509: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_508, -1);  unsqueeze_508 = None
        mul_148: "f32[1, 1152, 8, 8]" = torch.ops.aten.mul.Tensor(mul_147, unsqueeze_509);  mul_147 = unsqueeze_509 = None
        unsqueeze_510: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg404_1, -1);  arg404_1 = None
        unsqueeze_511: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_510, -1);  unsqueeze_510 = None
        add_205: "f32[1, 1152, 8, 8]" = torch.ops.aten.add.Tensor(mul_148, unsqueeze_511);  mul_148 = unsqueeze_511 = None
        neg_63: "f32[1, 1152, 8, 8]" = torch.ops.aten.neg.default(add_205)
        exp_63: "f32[1, 1152, 8, 8]" = torch.ops.aten.exp.default(neg_63);  neg_63 = None
        add_206: "f32[1, 1152, 8, 8]" = torch.ops.aten.add.Tensor(exp_63, 1);  exp_63 = None
        div_63: "f32[1, 1152, 8, 8]" = torch.ops.aten.div.Tensor(add_205, add_206);  add_205 = add_206 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_21: "f32[1, 1152, 1, 1]" = torch.ops.aten.mean.dim(div_63, [-1, -2], True)

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:254 in _scale, code: scale = self.fc1(scale)
        convolution_106: "f32[1, 48, 1, 1]" = torch.ops.aten.convolution.default(mean_21, arg405_1, arg406_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mean_21 = arg405_1 = arg406_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        neg_64: "f32[1, 48, 1, 1]" = torch.ops.aten.neg.default(convolution_106)
        exp_64: "f32[1, 48, 1, 1]" = torch.ops.aten.exp.default(neg_64);  neg_64 = None
        add_207: "f32[1, 48, 1, 1]" = torch.ops.aten.add.Tensor(exp_64, 1);  exp_64 = None
        div_64: "f32[1, 48, 1, 1]" = torch.ops.aten.div.Tensor(convolution_106, add_207);  convolution_106 = add_207 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:256 in _scale, code: scale = self.fc2(scale)
        convolution_107: "f32[1, 1152, 1, 1]" = torch.ops.aten.convolution.default(div_64, arg407_1, arg408_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_64 = arg407_1 = arg408_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_21: "f32[1, 1152, 1, 1]" = torch.ops.aten.sigmoid.default(convolution_107);  convolution_107 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_149: "f32[1, 1152, 8, 8]" = torch.ops.aten.mul.Tensor(sigmoid_21, div_63);  sigmoid_21 = div_63 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_108: "f32[1, 320, 8, 8]" = torch.ops.aten.convolution.default(mul_149, arg409_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_149 = arg409_1 = None
        unsqueeze_512: "f32[320, 1]" = torch.ops.aten.unsqueeze.default(arg410_1, -1);  arg410_1 = None
        unsqueeze_513: "f32[320, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_512, -1);  unsqueeze_512 = None
        sub_64: "f32[1, 320, 8, 8]" = torch.ops.aten.sub.Tensor(convolution_108, unsqueeze_513);  convolution_108 = unsqueeze_513 = None
        add_208: "f32[320]" = torch.ops.aten.add.Tensor(arg411_1, 1e-05);  arg411_1 = None
        rsqrt_64: "f32[320]" = torch.ops.aten.rsqrt.default(add_208);  add_208 = None
        unsqueeze_514: "f32[320, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_64, -1);  rsqrt_64 = None
        unsqueeze_515: "f32[320, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_514, -1);  unsqueeze_514 = None
        mul_150: "f32[1, 320, 8, 8]" = torch.ops.aten.mul.Tensor(sub_64, unsqueeze_515);  sub_64 = unsqueeze_515 = None
        unsqueeze_516: "f32[320, 1]" = torch.ops.aten.unsqueeze.default(arg412_1, -1);  arg412_1 = None
        unsqueeze_517: "f32[320, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_516, -1);  unsqueeze_516 = None
        mul_151: "f32[1, 320, 8, 8]" = torch.ops.aten.mul.Tensor(mul_150, unsqueeze_517);  mul_150 = unsqueeze_517 = None
        unsqueeze_518: "f32[320, 1]" = torch.ops.aten.unsqueeze.default(arg413_1, -1);  arg413_1 = None
        unsqueeze_519: "f32[320, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_518, -1);  unsqueeze_518 = None
        add_209: "f32[1, 320, 8, 8]" = torch.ops.aten.add.Tensor(mul_151, unsqueeze_519);  mul_151 = unsqueeze_519 = None
        convolution_109: "f32[1, 1920, 8, 8]" = torch.ops.aten.convolution.default(add_209, arg414_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg414_1 = None
        unsqueeze_520: "f32[1920, 1]" = torch.ops.aten.unsqueeze.default(arg415_1, -1);  arg415_1 = None
        unsqueeze_521: "f32[1920, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_520, -1);  unsqueeze_520 = None
        sub_65: "f32[1, 1920, 8, 8]" = torch.ops.aten.sub.Tensor(convolution_109, unsqueeze_521);  convolution_109 = unsqueeze_521 = None
        add_210: "f32[1920]" = torch.ops.aten.add.Tensor(arg416_1, 1e-05);  arg416_1 = None
        rsqrt_65: "f32[1920]" = torch.ops.aten.rsqrt.default(add_210);  add_210 = None
        unsqueeze_522: "f32[1920, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_65, -1);  rsqrt_65 = None
        unsqueeze_523: "f32[1920, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_522, -1);  unsqueeze_522 = None
        mul_152: "f32[1, 1920, 8, 8]" = torch.ops.aten.mul.Tensor(sub_65, unsqueeze_523);  sub_65 = unsqueeze_523 = None
        unsqueeze_524: "f32[1920, 1]" = torch.ops.aten.unsqueeze.default(arg417_1, -1);  arg417_1 = None
        unsqueeze_525: "f32[1920, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_524, -1);  unsqueeze_524 = None
        mul_153: "f32[1, 1920, 8, 8]" = torch.ops.aten.mul.Tensor(mul_152, unsqueeze_525);  mul_152 = unsqueeze_525 = None
        unsqueeze_526: "f32[1920, 1]" = torch.ops.aten.unsqueeze.default(arg418_1, -1);  arg418_1 = None
        unsqueeze_527: "f32[1920, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_526, -1);  unsqueeze_526 = None
        add_211: "f32[1, 1920, 8, 8]" = torch.ops.aten.add.Tensor(mul_153, unsqueeze_527);  mul_153 = unsqueeze_527 = None
        neg_65: "f32[1, 1920, 8, 8]" = torch.ops.aten.neg.default(add_211)
        exp_65: "f32[1, 1920, 8, 8]" = torch.ops.aten.exp.default(neg_65);  neg_65 = None
        add_212: "f32[1, 1920, 8, 8]" = torch.ops.aten.add.Tensor(exp_65, 1);  exp_65 = None
        div_65: "f32[1, 1920, 8, 8]" = torch.ops.aten.div.Tensor(add_211, add_212);  add_211 = add_212 = None
        convolution_110: "f32[1, 1920, 8, 8]" = torch.ops.aten.convolution.default(div_65, arg419_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1920);  div_65 = arg419_1 = None
        unsqueeze_528: "f32[1920, 1]" = torch.ops.aten.unsqueeze.default(arg420_1, -1);  arg420_1 = None
        unsqueeze_529: "f32[1920, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_528, -1);  unsqueeze_528 = None
        sub_66: "f32[1, 1920, 8, 8]" = torch.ops.aten.sub.Tensor(convolution_110, unsqueeze_529);  convolution_110 = unsqueeze_529 = None
        add_213: "f32[1920]" = torch.ops.aten.add.Tensor(arg421_1, 1e-05);  arg421_1 = None
        rsqrt_66: "f32[1920]" = torch.ops.aten.rsqrt.default(add_213);  add_213 = None
        unsqueeze_530: "f32[1920, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_66, -1);  rsqrt_66 = None
        unsqueeze_531: "f32[1920, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_530, -1);  unsqueeze_530 = None
        mul_154: "f32[1, 1920, 8, 8]" = torch.ops.aten.mul.Tensor(sub_66, unsqueeze_531);  sub_66 = unsqueeze_531 = None
        unsqueeze_532: "f32[1920, 1]" = torch.ops.aten.unsqueeze.default(arg422_1, -1);  arg422_1 = None
        unsqueeze_533: "f32[1920, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_532, -1);  unsqueeze_532 = None
        mul_155: "f32[1, 1920, 8, 8]" = torch.ops.aten.mul.Tensor(mul_154, unsqueeze_533);  mul_154 = unsqueeze_533 = None
        unsqueeze_534: "f32[1920, 1]" = torch.ops.aten.unsqueeze.default(arg423_1, -1);  arg423_1 = None
        unsqueeze_535: "f32[1920, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_534, -1);  unsqueeze_534 = None
        add_214: "f32[1, 1920, 8, 8]" = torch.ops.aten.add.Tensor(mul_155, unsqueeze_535);  mul_155 = unsqueeze_535 = None
        neg_66: "f32[1, 1920, 8, 8]" = torch.ops.aten.neg.default(add_214)
        exp_66: "f32[1, 1920, 8, 8]" = torch.ops.aten.exp.default(neg_66);  neg_66 = None
        add_215: "f32[1, 1920, 8, 8]" = torch.ops.aten.add.Tensor(exp_66, 1);  exp_66 = None
        div_66: "f32[1, 1920, 8, 8]" = torch.ops.aten.div.Tensor(add_214, add_215);  add_214 = add_215 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_22: "f32[1, 1920, 1, 1]" = torch.ops.aten.mean.dim(div_66, [-1, -2], True)

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:254 in _scale, code: scale = self.fc1(scale)
        convolution_111: "f32[1, 80, 1, 1]" = torch.ops.aten.convolution.default(mean_22, arg424_1, arg425_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mean_22 = arg424_1 = arg425_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        neg_67: "f32[1, 80, 1, 1]" = torch.ops.aten.neg.default(convolution_111)
        exp_67: "f32[1, 80, 1, 1]" = torch.ops.aten.exp.default(neg_67);  neg_67 = None
        add_216: "f32[1, 80, 1, 1]" = torch.ops.aten.add.Tensor(exp_67, 1);  exp_67 = None
        div_67: "f32[1, 80, 1, 1]" = torch.ops.aten.div.Tensor(convolution_111, add_216);  convolution_111 = add_216 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:256 in _scale, code: scale = self.fc2(scale)
        convolution_112: "f32[1, 1920, 1, 1]" = torch.ops.aten.convolution.default(div_67, arg426_1, arg427_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_67 = arg426_1 = arg427_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_22: "f32[1, 1920, 1, 1]" = torch.ops.aten.sigmoid.default(convolution_112);  convolution_112 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_156: "f32[1, 1920, 8, 8]" = torch.ops.aten.mul.Tensor(sigmoid_22, div_66);  sigmoid_22 = div_66 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_113: "f32[1, 320, 8, 8]" = torch.ops.aten.convolution.default(mul_156, arg428_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_156 = arg428_1 = None
        unsqueeze_536: "f32[320, 1]" = torch.ops.aten.unsqueeze.default(arg429_1, -1);  arg429_1 = None
        unsqueeze_537: "f32[320, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_536, -1);  unsqueeze_536 = None
        sub_67: "f32[1, 320, 8, 8]" = torch.ops.aten.sub.Tensor(convolution_113, unsqueeze_537);  convolution_113 = unsqueeze_537 = None
        add_217: "f32[320]" = torch.ops.aten.add.Tensor(arg430_1, 1e-05);  arg430_1 = None
        rsqrt_67: "f32[320]" = torch.ops.aten.rsqrt.default(add_217);  add_217 = None
        unsqueeze_538: "f32[320, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_67, -1);  rsqrt_67 = None
        unsqueeze_539: "f32[320, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_538, -1);  unsqueeze_538 = None
        mul_157: "f32[1, 320, 8, 8]" = torch.ops.aten.mul.Tensor(sub_67, unsqueeze_539);  sub_67 = unsqueeze_539 = None
        unsqueeze_540: "f32[320, 1]" = torch.ops.aten.unsqueeze.default(arg431_1, -1);  arg431_1 = None
        unsqueeze_541: "f32[320, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_540, -1);  unsqueeze_540 = None
        mul_158: "f32[1, 320, 8, 8]" = torch.ops.aten.mul.Tensor(mul_157, unsqueeze_541);  mul_157 = unsqueeze_541 = None
        unsqueeze_542: "f32[320, 1]" = torch.ops.aten.unsqueeze.default(arg432_1, -1);  arg432_1 = None
        unsqueeze_543: "f32[320, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_542, -1);  unsqueeze_542 = None
        add_218: "f32[1, 320, 8, 8]" = torch.ops.aten.add.Tensor(mul_158, unsqueeze_543);  mul_158 = unsqueeze_543 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:168 in forward, code: result += input
        add_219: "f32[1, 320, 8, 8]" = torch.ops.aten.add.Tensor(add_218, add_209);  add_218 = add_209 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:334 in _forward_impl, code: x = self.features(x)
        convolution_114: "f32[1, 1280, 8, 8]" = torch.ops.aten.convolution.default(add_219, arg433_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_219 = arg433_1 = None
        unsqueeze_544: "f32[1280, 1]" = torch.ops.aten.unsqueeze.default(arg434_1, -1);  arg434_1 = None
        unsqueeze_545: "f32[1280, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_544, -1);  unsqueeze_544 = None
        sub_68: "f32[1, 1280, 8, 8]" = torch.ops.aten.sub.Tensor(convolution_114, unsqueeze_545);  convolution_114 = unsqueeze_545 = None
        add_220: "f32[1280]" = torch.ops.aten.add.Tensor(arg435_1, 1e-05);  arg435_1 = None
        rsqrt_68: "f32[1280]" = torch.ops.aten.rsqrt.default(add_220);  add_220 = None
        unsqueeze_546: "f32[1280, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_68, -1);  rsqrt_68 = None
        unsqueeze_547: "f32[1280, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_546, -1);  unsqueeze_546 = None
        mul_159: "f32[1, 1280, 8, 8]" = torch.ops.aten.mul.Tensor(sub_68, unsqueeze_547);  sub_68 = unsqueeze_547 = None
        unsqueeze_548: "f32[1280, 1]" = torch.ops.aten.unsqueeze.default(arg436_1, -1);  arg436_1 = None
        unsqueeze_549: "f32[1280, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_548, -1);  unsqueeze_548 = None
        mul_160: "f32[1, 1280, 8, 8]" = torch.ops.aten.mul.Tensor(mul_159, unsqueeze_549);  mul_159 = unsqueeze_549 = None
        unsqueeze_550: "f32[1280, 1]" = torch.ops.aten.unsqueeze.default(arg437_1, -1);  arg437_1 = None
        unsqueeze_551: "f32[1280, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_550, -1);  unsqueeze_550 = None
        add_221: "f32[1, 1280, 8, 8]" = torch.ops.aten.add.Tensor(mul_160, unsqueeze_551);  mul_160 = unsqueeze_551 = None
        neg_68: "f32[1, 1280, 8, 8]" = torch.ops.aten.neg.default(add_221)
        exp_68: "f32[1, 1280, 8, 8]" = torch.ops.aten.exp.default(neg_68);  neg_68 = None
        add_222: "f32[1, 1280, 8, 8]" = torch.ops.aten.add.Tensor(exp_68, 1);  exp_68 = None
        div_68: "f32[1, 1280, 8, 8]" = torch.ops.aten.div.Tensor(add_221, add_222);  add_221 = add_222 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:336 in _forward_impl, code: x = self.avgpool(x)
        mean_23: "f32[1, 1280, 1, 1]" = torch.ops.aten.mean.dim(div_68, [-1, -2], True);  div_68 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:337 in _forward_impl, code: x = torch.flatten(x, 1)
        view: "f32[1, 1280]" = torch.ops.aten.reshape.default(mean_23, [1, 1280]);  mean_23 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:339 in _forward_impl, code: x = self.classifier(x)
        permute: "f32[1280, 1000]" = torch.ops.aten.permute.default(arg438_1, [1, 0]);  arg438_1 = None
        addmm: "f32[1, 1000]" = torch.ops.aten.addmm.default(arg439_1, view, permute);  arg439_1 = view = permute = None
        return (addmm,)

class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[16, 3, 3, 3]", arg1_1: "f32[16]", arg2_1: "f32[1, 3, 224, 224]", arg3_1: "f32[16]", arg4_1: "f32[16]", arg5_1: "f32[16]", arg6_1: "f32[16]", arg7_1: "f32[32, 16, 3, 3]", arg8_1: "f32[32]", arg9_1: "f32[32]", arg10_1: "f32[32]", arg11_1: "f32[32]", arg12_1: "f32[32]", arg13_1: "f32[128, 32, 1, 1]", arg14_1: "f32[128]", arg15_1: "f32[128]", arg16_1: "f32[128]", arg17_1: "f32[128]", arg18_1: "f32[128]", arg19_1: "f32[128, 1, 3, 3]", arg20_1: "f32[128]", arg21_1: "f32[128]", arg22_1: "f32[128]", arg23_1: "f32[128]", arg24_1: "f32[128]", arg25_1: "f32[32, 128, 1, 1]", arg26_1: "f32[32]", arg27_1: "f32[32]", arg28_1: "f32[32]", arg29_1: "f32[32]", arg30_1: "f32[32]", arg31_1: "f32[32]", arg32_1: "f32[128, 32, 1, 1]", arg33_1: "f32[128]", arg34_1: "f32[128]", arg35_1: "f32[128]", arg36_1: "f32[128]", arg37_1: "f32[128]", arg38_1: "f32[128, 1, 3, 3]", arg39_1: "f32[128]", arg40_1: "f32[128]", arg41_1: "f32[128]", arg42_1: "f32[128]", arg43_1: "f32[128]", arg44_1: "f32[32, 128, 1, 1]", arg45_1: "f32[32]", arg46_1: "f32[32]", arg47_1: "f32[32]", arg48_1: "f32[32]", arg49_1: "f32[32]", arg50_1: "f32[32]", arg51_1: "f32[48, 32, 3, 3]", arg52_1: "f32[48]", arg53_1: "f32[48]", arg54_1: "f32[48]", arg55_1: "f32[48]", arg56_1: "f32[48]", arg57_1: "f32[192, 48, 1, 1]", arg58_1: "f32[192]", arg59_1: "f32[192]", arg60_1: "f32[192]", arg61_1: "f32[192]", arg62_1: "f32[192]", arg63_1: "f32[192, 1, 3, 3]", arg64_1: "f32[192]", arg65_1: "f32[192]", arg66_1: "f32[192]", arg67_1: "f32[192]", arg68_1: "f32[192]", arg69_1: "f32[48, 192, 1, 1]", arg70_1: "f32[48]", arg71_1: "f32[48]", arg72_1: "f32[48]", arg73_1: "f32[48]", arg74_1: "f32[48]", arg75_1: "f32[48]", arg76_1: "f32[192, 48, 1, 1]", arg77_1: "f32[192]", arg78_1: "f32[192]", arg79_1: "f32[192]", arg80_1: "f32[192]", arg81_1: "f32[192]", arg82_1: "f32[192, 1, 3, 3]", arg83_1: "f32[192]", arg84_1: "f32[192]", arg85_1: "f32[192]", arg86_1: "f32[192]", arg87_1: "f32[192]", arg88_1: "f32[48, 192, 1, 1]", arg89_1: "f32[48]", arg90_1: "f32[48]", arg91_1: "f32[48]", arg92_1: "f32[48]", arg93_1: "f32[48]", arg94_1: "f32[48]", arg95_1: "f32[96, 48, 3, 3]", arg96_1: "f32[96]", arg97_1: "f32[96]", arg98_1: "f32[96]", arg99_1: "f32[96]", arg100_1: "f32[96]", arg101_1: "f32[384, 96, 1, 1]", arg102_1: "f32[384]", arg103_1: "f32[384]", arg104_1: "f32[384]", arg105_1: "f32[384]", arg106_1: "f32[384]", arg107_1: "f32[384, 1, 3, 3]", arg108_1: "f32[384]", arg109_1: "f32[384]", arg110_1: "f32[384]", arg111_1: "f32[384]", arg112_1: "f32[384]", arg113_1: "f32[96, 384, 1, 1]", arg114_1: "f32[96]", arg115_1: "f32[96]", arg116_1: "f32[96]", arg117_1: "f32[96]", arg118_1: "f32[96]", arg119_1: "f32[96]", arg120_1: "f32[288, 96, 1, 1]", arg121_1: "f32[288]", arg122_1: "f32[288]", arg123_1: "f32[288]", arg124_1: "f32[288]", arg125_1: "f32[288]", arg126_1: "f32[288, 1, 3, 3]", arg127_1: "f32[288]", arg128_1: "f32[288]", arg129_1: "f32[288]", arg130_1: "f32[288]", arg131_1: "f32[288]", arg132_1: "f32[96, 288, 1, 1]", arg133_1: "f32[96]", arg134_1: "f32[96]", arg135_1: "f32[96]", arg136_1: "f32[96]", arg137_1: "f32[96]", arg138_1: "f32[96]", arg139_1: "f32[288, 96, 1, 1]", arg140_1: "f32[288]", arg141_1: "f32[288]", arg142_1: "f32[288]", arg143_1: "f32[288]", arg144_1: "f32[288]", arg145_1: "f32[288, 1, 3, 3]", arg146_1: "f32[288]", arg147_1: "f32[288]", arg148_1: "f32[288]", arg149_1: "f32[288]", arg150_1: "f32[288]", arg151_1: "f32[96, 288, 1, 1]", arg152_1: "f32[96]", arg153_1: "f32[96]", arg154_1: "f32[96]", arg155_1: "f32[96]", arg156_1: "f32[96]", arg157_1: "f32[96]", arg158_1: "f32[288, 96, 1, 1]", arg159_1: "f32[288]", arg160_1: "f32[288]", arg161_1: "f32[288]", arg162_1: "f32[288]", arg163_1: "f32[288]", arg164_1: "f32[288, 1, 3, 3]", arg165_1: "f32[288]", arg166_1: "f32[288]", arg167_1: "f32[288]", arg168_1: "f32[288]", arg169_1: "f32[288]", arg170_1: "f32[96, 288, 1, 1]", arg171_1: "f32[96]", arg172_1: "f32[96]", arg173_1: "f32[96]", arg174_1: "f32[96]", arg175_1: "f32[96]", arg176_1: "f32[96]", arg177_1: "f32[96, 1, 3, 3]", arg178_1: "f32[96]", arg179_1: "f32[96]", arg180_1: "f32[96]", arg181_1: "f32[96]", arg182_1: "f32[96]", arg183_1: "f32[256, 96, 1, 1]", arg184_1: "f32[256]", arg185_1: "f32[256]", arg186_1: "f32[256]", arg187_1: "f32[256]", arg188_1: "f32[256]", arg189_1: "f32[256, 96, 1, 1]", arg190_1: "f32[256]", arg191_1: "f32[256]", arg192_1: "f32[256]", arg193_1: "f32[256]", arg194_1: "f32[256]", arg195_1: "f32[1024, 96, 1, 1]", arg196_1: "f32[1024]", arg197_1: "f32[1024]", arg198_1: "f32[1024]", arg199_1: "f32[1024]", arg200_1: "f32[1024]", arg201_1: "f32[1024, 1, 3, 3]", arg202_1: "f32[1024]", arg203_1: "f32[1024]", arg204_1: "f32[1024]", arg205_1: "f32[1024]", arg206_1: "f32[1024]", arg207_1: "f32[8, 49, 49]", arg208_1: "f32[8, 8, 1, 1]", arg209_1: "f32[8]", arg210_1: "f32[8, 8, 1, 1]", arg211_1: "f32[8]", arg212_1: "f32[96, 1024, 1, 1]", arg213_1: "f32[96]", arg214_1: "f32[96]", arg215_1: "f32[96]", arg216_1: "f32[96]", arg217_1: "f32[96]", arg218_1: "f32[96]", arg219_1: "f32[384, 96, 1, 1]", arg220_1: "f32[384]", arg221_1: "f32[384]", arg222_1: "f32[384]", arg223_1: "f32[384]", arg224_1: "f32[384]", arg225_1: "f32[384, 1, 3, 3]", arg226_1: "f32[384]", arg227_1: "f32[384]", arg228_1: "f32[384]", arg229_1: "f32[384]", arg230_1: "f32[384]", arg231_1: "f32[96, 384, 1, 1]", arg232_1: "f32[96]", arg233_1: "f32[96]", arg234_1: "f32[96]", arg235_1: "f32[96]", arg236_1: "f32[96]", arg237_1: "f32[96]", arg238_1: "f32[96, 1, 3, 3]", arg239_1: "f32[96]", arg240_1: "f32[96]", arg241_1: "f32[96]", arg242_1: "f32[96]", arg243_1: "f32[96]", arg244_1: "f32[256, 96, 1, 1]", arg245_1: "f32[256]", arg246_1: "f32[256]", arg247_1: "f32[256]", arg248_1: "f32[256]", arg249_1: "f32[256]", arg250_1: "f32[256, 96, 1, 1]", arg251_1: "f32[256]", arg252_1: "f32[256]", arg253_1: "f32[256]", arg254_1: "f32[256]", arg255_1: "f32[256]", arg256_1: "f32[1024, 96, 1, 1]", arg257_1: "f32[1024]", arg258_1: "f32[1024]", arg259_1: "f32[1024]", arg260_1: "f32[1024]", arg261_1: "f32[1024]", arg262_1: "f32[1024, 1, 3, 3]", arg263_1: "f32[1024]", arg264_1: "f32[1024]", arg265_1: "f32[1024]", arg266_1: "f32[1024]", arg267_1: "f32[1024]", arg268_1: "f32[8, 49, 49]", arg269_1: "f32[8, 8, 1, 1]", arg270_1: "f32[8]", arg271_1: "f32[8, 8, 1, 1]", arg272_1: "f32[8]", arg273_1: "f32[96, 1024, 1, 1]", arg274_1: "f32[96]", arg275_1: "f32[96]", arg276_1: "f32[96]", arg277_1: "f32[96]", arg278_1: "f32[96]", arg279_1: "f32[96]", arg280_1: "f32[384, 96, 1, 1]", arg281_1: "f32[384]", arg282_1: "f32[384]", arg283_1: "f32[384]", arg284_1: "f32[384]", arg285_1: "f32[384]", arg286_1: "f32[384, 1, 3, 3]", arg287_1: "f32[384]", arg288_1: "f32[384]", arg289_1: "f32[384]", arg290_1: "f32[384]", arg291_1: "f32[384]", arg292_1: "f32[96, 384, 1, 1]", arg293_1: "f32[96]", arg294_1: "f32[96]", arg295_1: "f32[96]", arg296_1: "f32[96]", arg297_1: "f32[96]", arg298_1: "f32[96]", arg299_1: "f32[176, 96, 3, 3]", arg300_1: "f32[176]", arg301_1: "f32[176]", arg302_1: "f32[176]", arg303_1: "f32[176]", arg304_1: "f32[176]", arg305_1: "f32[96, 1, 3, 3]", arg306_1: "f32[96]", arg307_1: "f32[128, 96, 1, 1]", arg308_1: "f32[128]", arg309_1: "f32[128]", arg310_1: "f32[128]", arg311_1: "f32[128]", arg312_1: "f32[128]", arg313_1: "f32[128, 96, 1, 1]", arg314_1: "f32[128]", arg315_1: "f32[128]", arg316_1: "f32[128]", arg317_1: "f32[128]", arg318_1: "f32[128]", arg319_1: "f32[512, 96, 1, 1]", arg320_1: "f32[512]", arg321_1: "f32[512]", arg322_1: "f32[512]", arg323_1: "f32[512]", arg324_1: "f32[512]", arg325_1: "f32[512, 1, 3, 3]", arg326_1: "f32[512]", arg327_1: "f32[512]", arg328_1: "f32[512]", arg329_1: "f32[512]", arg330_1: "f32[512]", arg331_1: "f32[8, 49, 196]", arg332_1: "f32[176, 512, 1, 1]", arg333_1: "f32[176]", arg334_1: "f32[176]", arg335_1: "f32[176]", arg336_1: "f32[176]", arg337_1: "f32[176]", arg338_1: "f32[704, 176, 1, 1]", arg339_1: "f32[704]", arg340_1: "f32[704]", arg341_1: "f32[704]", arg342_1: "f32[704]", arg343_1: "f32[704]", arg344_1: "f32[704, 1, 3, 3]", arg345_1: "f32[704]", arg346_1: "f32[704]", arg347_1: "f32[704]", arg348_1: "f32[704]", arg349_1: "f32[704]", arg350_1: "f32[176, 704, 1, 1]", arg351_1: "f32[176]", arg352_1: "f32[176]", arg353_1: "f32[176]", arg354_1: "f32[176]", arg355_1: "f32[176]", arg356_1: "f32[176]", arg357_1: "f32[528, 176, 1, 1]", arg358_1: "f32[528]", arg359_1: "f32[528]", arg360_1: "f32[528]", arg361_1: "f32[528]", arg362_1: "f32[528]", arg363_1: "f32[528, 1, 3, 3]", arg364_1: "f32[528]", arg365_1: "f32[528]", arg366_1: "f32[528]", arg367_1: "f32[528]", arg368_1: "f32[528]", arg369_1: "f32[176, 528, 1, 1]", arg370_1: "f32[176]", arg371_1: "f32[176]", arg372_1: "f32[176]", arg373_1: "f32[176]", arg374_1: "f32[176]", arg375_1: "f32[176]", arg376_1: "f32[256, 176, 1, 1]", arg377_1: "f32[256]", arg378_1: "f32[256]", arg379_1: "f32[256]", arg380_1: "f32[256]", arg381_1: "f32[256]", arg382_1: "f32[256, 176, 1, 1]", arg383_1: "f32[256]", arg384_1: "f32[256]", arg385_1: "f32[256]", arg386_1: "f32[256]", arg387_1: "f32[256]", arg388_1: "f32[1024, 176, 1, 1]", arg389_1: "f32[1024]", arg390_1: "f32[1024]", arg391_1: "f32[1024]", arg392_1: "f32[1024]", arg393_1: "f32[1024]", arg394_1: "f32[1024, 1, 3, 3]", arg395_1: "f32[1024]", arg396_1: "f32[1024]", arg397_1: "f32[1024]", arg398_1: "f32[1024]", arg399_1: "f32[1024]", arg400_1: "f32[8, 49, 49]", arg401_1: "f32[8, 8, 1, 1]", arg402_1: "f32[8]", arg403_1: "f32[8, 8, 1, 1]", arg404_1: "f32[8]", arg405_1: "f32[176, 1024, 1, 1]", arg406_1: "f32[176]", arg407_1: "f32[176]", arg408_1: "f32[176]", arg409_1: "f32[176]", arg410_1: "f32[176]", arg411_1: "f32[176]", arg412_1: "f32[528, 176, 1, 1]", arg413_1: "f32[528]", arg414_1: "f32[528]", arg415_1: "f32[528]", arg416_1: "f32[528]", arg417_1: "f32[528]", arg418_1: "f32[528, 1, 3, 3]", arg419_1: "f32[528]", arg420_1: "f32[528]", arg421_1: "f32[528]", arg422_1: "f32[528]", arg423_1: "f32[528]", arg424_1: "f32[176, 528, 1, 1]", arg425_1: "f32[176]", arg426_1: "f32[176]", arg427_1: "f32[176]", arg428_1: "f32[176]", arg429_1: "f32[176]", arg430_1: "f32[176]", arg431_1: "f32[256, 176, 1, 1]", arg432_1: "f32[256]", arg433_1: "f32[256]", arg434_1: "f32[256]", arg435_1: "f32[256]", arg436_1: "f32[256]", arg437_1: "f32[256, 176, 1, 1]", arg438_1: "f32[256]", arg439_1: "f32[256]", arg440_1: "f32[256]", arg441_1: "f32[256]", arg442_1: "f32[256]", arg443_1: "f32[1024, 176, 1, 1]", arg444_1: "f32[1024]", arg445_1: "f32[1024]", arg446_1: "f32[1024]", arg447_1: "f32[1024]", arg448_1: "f32[1024]", arg449_1: "f32[1024, 1, 3, 3]", arg450_1: "f32[1024]", arg451_1: "f32[1024]", arg452_1: "f32[1024]", arg453_1: "f32[1024]", arg454_1: "f32[1024]", arg455_1: "f32[8, 49, 49]", arg456_1: "f32[8, 8, 1, 1]", arg457_1: "f32[8]", arg458_1: "f32[8, 8, 1, 1]", arg459_1: "f32[8]", arg460_1: "f32[176, 1024, 1, 1]", arg461_1: "f32[176]", arg462_1: "f32[176]", arg463_1: "f32[176]", arg464_1: "f32[176]", arg465_1: "f32[176]", arg466_1: "f32[176]", arg467_1: "f32[704, 176, 1, 1]", arg468_1: "f32[704]", arg469_1: "f32[704]", arg470_1: "f32[704]", arg471_1: "f32[704]", arg472_1: "f32[704]", arg473_1: "f32[704, 1, 3, 3]", arg474_1: "f32[704]", arg475_1: "f32[704]", arg476_1: "f32[704]", arg477_1: "f32[704]", arg478_1: "f32[704]", arg479_1: "f32[176, 704, 1, 1]", arg480_1: "f32[176]", arg481_1: "f32[176]", arg482_1: "f32[176]", arg483_1: "f32[176]", arg484_1: "f32[176]", arg485_1: "f32[176]", arg486_1: "f32[176]", arg487_1: "f32[176]", arg488_1: "f32[176]", arg489_1: "f32[176]", arg490_1: "f32[1000, 176]", arg491_1: "f32[1000]", arg492_1: "f32[1000, 176]", arg493_1: "f32[1000]"):
        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution: "f32[1, 16, 112, 112]" = torch.ops.aten.convolution.default(arg2_1, arg0_1, arg1_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 1);  arg2_1 = arg0_1 = arg1_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg3_1, -1);  arg3_1 = None
        unsqueeze_1: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze, -1);  unsqueeze = None
        sub: "f32[1, 16, 112, 112]" = torch.ops.aten.sub.Tensor(convolution, unsqueeze_1);  convolution = unsqueeze_1 = None
        add: "f32[16]" = torch.ops.aten.add.Tensor(arg4_1, 1e-05);  arg4_1 = None
        rsqrt: "f32[16]" = torch.ops.aten.rsqrt.default(add);  add = None
        unsqueeze_2: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(rsqrt, -1);  rsqrt = None
        unsqueeze_3: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_2, -1);  unsqueeze_2 = None
        mul: "f32[1, 16, 112, 112]" = torch.ops.aten.mul.Tensor(sub, unsqueeze_3);  sub = unsqueeze_3 = None
        unsqueeze_4: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg5_1, -1);  arg5_1 = None
        unsqueeze_5: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_4, -1);  unsqueeze_4 = None
        mul_1: "f32[1, 16, 112, 112]" = torch.ops.aten.mul.Tensor(mul, unsqueeze_5);  mul = unsqueeze_5 = None
        unsqueeze_6: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg6_1, -1);  arg6_1 = None
        unsqueeze_7: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_6, -1);  unsqueeze_6 = None
        add_1: "f32[1, 16, 112, 112]" = torch.ops.aten.add.Tensor(mul_1, unsqueeze_7);  mul_1 = unsqueeze_7 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_2: "f32[1, 16, 112, 112]" = torch.ops.aten.mul.Tensor(add_1, 0.5)
        mul_3: "f32[1, 16, 112, 112]" = torch.ops.aten.mul.Tensor(add_1, 0.7071067811865476);  add_1 = None
        erf: "f32[1, 16, 112, 112]" = torch.ops.aten.erf.default(mul_3);  mul_3 = None
        add_2: "f32[1, 16, 112, 112]" = torch.ops.aten.add.Tensor(erf, 1);  erf = None
        mul_4: "f32[1, 16, 112, 112]" = torch.ops.aten.mul.Tensor(mul_2, add_2);  mul_2 = add_2 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_1: "f32[1, 32, 56, 56]" = torch.ops.aten.convolution.default(mul_4, arg7_1, arg8_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 1);  mul_4 = arg7_1 = arg8_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_8: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg9_1, -1);  arg9_1 = None
        unsqueeze_9: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_8, -1);  unsqueeze_8 = None
        sub_1: "f32[1, 32, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_1, unsqueeze_9);  convolution_1 = unsqueeze_9 = None
        add_3: "f32[32]" = torch.ops.aten.add.Tensor(arg10_1, 1e-05);  arg10_1 = None
        rsqrt_1: "f32[32]" = torch.ops.aten.rsqrt.default(add_3);  add_3 = None
        unsqueeze_10: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_1, -1);  rsqrt_1 = None
        unsqueeze_11: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_10, -1);  unsqueeze_10 = None
        mul_5: "f32[1, 32, 56, 56]" = torch.ops.aten.mul.Tensor(sub_1, unsqueeze_11);  sub_1 = unsqueeze_11 = None
        unsqueeze_12: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg11_1, -1);  arg11_1 = None
        unsqueeze_13: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_12, -1);  unsqueeze_12 = None
        mul_6: "f32[1, 32, 56, 56]" = torch.ops.aten.mul.Tensor(mul_5, unsqueeze_13);  mul_5 = unsqueeze_13 = None
        unsqueeze_14: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg12_1, -1);  arg12_1 = None
        unsqueeze_15: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_14, -1);  unsqueeze_14 = None
        add_4: "f32[1, 32, 56, 56]" = torch.ops.aten.add.Tensor(mul_6, unsqueeze_15);  mul_6 = unsqueeze_15 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_7: "f32[1, 32, 56, 56]" = torch.ops.aten.mul.Tensor(add_4, 0.5)
        mul_8: "f32[1, 32, 56, 56]" = torch.ops.aten.mul.Tensor(add_4, 0.7071067811865476);  add_4 = None
        erf_1: "f32[1, 32, 56, 56]" = torch.ops.aten.erf.default(mul_8);  mul_8 = None
        add_5: "f32[1, 32, 56, 56]" = torch.ops.aten.add.Tensor(erf_1, 1);  erf_1 = None
        mul_9: "f32[1, 32, 56, 56]" = torch.ops.aten.mul.Tensor(mul_7, add_5);  mul_7 = add_5 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_2: "f32[1, 128, 56, 56]" = torch.ops.aten.convolution.default(mul_9, arg13_1, arg14_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg13_1 = arg14_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_16: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg15_1, -1);  arg15_1 = None
        unsqueeze_17: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_16, -1);  unsqueeze_16 = None
        sub_2: "f32[1, 128, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_2, unsqueeze_17);  convolution_2 = unsqueeze_17 = None
        add_6: "f32[128]" = torch.ops.aten.add.Tensor(arg16_1, 1e-05);  arg16_1 = None
        rsqrt_2: "f32[128]" = torch.ops.aten.rsqrt.default(add_6);  add_6 = None
        unsqueeze_18: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_2, -1);  rsqrt_2 = None
        unsqueeze_19: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_18, -1);  unsqueeze_18 = None
        mul_10: "f32[1, 128, 56, 56]" = torch.ops.aten.mul.Tensor(sub_2, unsqueeze_19);  sub_2 = unsqueeze_19 = None
        unsqueeze_20: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg17_1, -1);  arg17_1 = None
        unsqueeze_21: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_20, -1);  unsqueeze_20 = None
        mul_11: "f32[1, 128, 56, 56]" = torch.ops.aten.mul.Tensor(mul_10, unsqueeze_21);  mul_10 = unsqueeze_21 = None
        unsqueeze_22: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg18_1, -1);  arg18_1 = None
        unsqueeze_23: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_22, -1);  unsqueeze_22 = None
        add_7: "f32[1, 128, 56, 56]" = torch.ops.aten.add.Tensor(mul_11, unsqueeze_23);  mul_11 = unsqueeze_23 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_12: "f32[1, 128, 56, 56]" = torch.ops.aten.mul.Tensor(add_7, 0.5)
        mul_13: "f32[1, 128, 56, 56]" = torch.ops.aten.mul.Tensor(add_7, 0.7071067811865476);  add_7 = None
        erf_2: "f32[1, 128, 56, 56]" = torch.ops.aten.erf.default(mul_13);  mul_13 = None
        add_8: "f32[1, 128, 56, 56]" = torch.ops.aten.add.Tensor(erf_2, 1);  erf_2 = None
        mul_14: "f32[1, 128, 56, 56]" = torch.ops.aten.mul.Tensor(mul_12, add_8);  mul_12 = add_8 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_3: "f32[1, 128, 56, 56]" = torch.ops.aten.convolution.default(mul_14, arg19_1, arg20_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 128);  mul_14 = arg19_1 = arg20_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_24: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg21_1, -1);  arg21_1 = None
        unsqueeze_25: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_24, -1);  unsqueeze_24 = None
        sub_3: "f32[1, 128, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_3, unsqueeze_25);  convolution_3 = unsqueeze_25 = None
        add_9: "f32[128]" = torch.ops.aten.add.Tensor(arg22_1, 1e-05);  arg22_1 = None
        rsqrt_3: "f32[128]" = torch.ops.aten.rsqrt.default(add_9);  add_9 = None
        unsqueeze_26: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_3, -1);  rsqrt_3 = None
        unsqueeze_27: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_26, -1);  unsqueeze_26 = None
        mul_15: "f32[1, 128, 56, 56]" = torch.ops.aten.mul.Tensor(sub_3, unsqueeze_27);  sub_3 = unsqueeze_27 = None
        unsqueeze_28: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg23_1, -1);  arg23_1 = None
        unsqueeze_29: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_28, -1);  unsqueeze_28 = None
        mul_16: "f32[1, 128, 56, 56]" = torch.ops.aten.mul.Tensor(mul_15, unsqueeze_29);  mul_15 = unsqueeze_29 = None
        unsqueeze_30: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg24_1, -1);  arg24_1 = None
        unsqueeze_31: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_30, -1);  unsqueeze_30 = None
        add_10: "f32[1, 128, 56, 56]" = torch.ops.aten.add.Tensor(mul_16, unsqueeze_31);  mul_16 = unsqueeze_31 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_17: "f32[1, 128, 56, 56]" = torch.ops.aten.mul.Tensor(add_10, 0.5)
        mul_18: "f32[1, 128, 56, 56]" = torch.ops.aten.mul.Tensor(add_10, 0.7071067811865476);  add_10 = None
        erf_3: "f32[1, 128, 56, 56]" = torch.ops.aten.erf.default(mul_18);  mul_18 = None
        add_11: "f32[1, 128, 56, 56]" = torch.ops.aten.add.Tensor(erf_3, 1);  erf_3 = None
        mul_19: "f32[1, 128, 56, 56]" = torch.ops.aten.mul.Tensor(mul_17, add_11);  mul_17 = add_11 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:106 in forward, code: x = self.conv(x)
        convolution_4: "f32[1, 32, 56, 56]" = torch.ops.aten.convolution.default(mul_19, arg25_1, arg26_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_19 = arg25_1 = arg26_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:107 in forward, code: x = self.bn(x)
        unsqueeze_32: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg27_1, -1);  arg27_1 = None
        unsqueeze_33: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_32, -1);  unsqueeze_32 = None
        sub_4: "f32[1, 32, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_4, unsqueeze_33);  convolution_4 = unsqueeze_33 = None
        add_12: "f32[32]" = torch.ops.aten.add.Tensor(arg28_1, 1e-05);  arg28_1 = None
        rsqrt_4: "f32[32]" = torch.ops.aten.rsqrt.default(add_12);  add_12 = None
        unsqueeze_34: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_4, -1);  rsqrt_4 = None
        unsqueeze_35: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_34, -1);  unsqueeze_34 = None
        mul_20: "f32[1, 32, 56, 56]" = torch.ops.aten.mul.Tensor(sub_4, unsqueeze_35);  sub_4 = unsqueeze_35 = None
        unsqueeze_36: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg29_1, -1);  arg29_1 = None
        unsqueeze_37: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_36, -1);  unsqueeze_36 = None
        mul_21: "f32[1, 32, 56, 56]" = torch.ops.aten.mul.Tensor(mul_20, unsqueeze_37);  mul_20 = unsqueeze_37 = None
        unsqueeze_38: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg30_1, -1);  arg30_1 = None
        unsqueeze_39: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_38, -1);  unsqueeze_38 = None
        add_13: "f32[1, 32, 56, 56]" = torch.ops.aten.add.Tensor(mul_21, unsqueeze_39);  mul_21 = unsqueeze_39 = None

        # File: /workspace/work/survey/deps/timm/layers/layer_scale.py:52 in forward, code: gamma = self.gamma.view(1, -1, 1, 1)
        view: "f32[1, 32, 1, 1]" = torch.ops.aten.reshape.default(arg31_1, [1, -1, 1, 1]);  arg31_1 = None

        # File: /workspace/work/survey/deps/timm/layers/layer_scale.py:53 in forward, code: return x.mul_(gamma) if self.inplace else x * gamma
        mul_22: "f32[1, 32, 56, 56]" = torch.ops.aten.mul.Tensor(add_13, view);  add_13 = view = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:541 in forward, code: x = x + self.drop_path2(self.ls2(self.mlp(x)))
        add_14: "f32[1, 32, 56, 56]" = torch.ops.aten.add.Tensor(mul_9, mul_22);  mul_9 = mul_22 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_5: "f32[1, 128, 56, 56]" = torch.ops.aten.convolution.default(add_14, arg32_1, arg33_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg32_1 = arg33_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_40: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg34_1, -1);  arg34_1 = None
        unsqueeze_41: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_40, -1);  unsqueeze_40 = None
        sub_5: "f32[1, 128, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_5, unsqueeze_41);  convolution_5 = unsqueeze_41 = None
        add_15: "f32[128]" = torch.ops.aten.add.Tensor(arg35_1, 1e-05);  arg35_1 = None
        rsqrt_5: "f32[128]" = torch.ops.aten.rsqrt.default(add_15);  add_15 = None
        unsqueeze_42: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_5, -1);  rsqrt_5 = None
        unsqueeze_43: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_42, -1);  unsqueeze_42 = None
        mul_23: "f32[1, 128, 56, 56]" = torch.ops.aten.mul.Tensor(sub_5, unsqueeze_43);  sub_5 = unsqueeze_43 = None
        unsqueeze_44: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg36_1, -1);  arg36_1 = None
        unsqueeze_45: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_44, -1);  unsqueeze_44 = None
        mul_24: "f32[1, 128, 56, 56]" = torch.ops.aten.mul.Tensor(mul_23, unsqueeze_45);  mul_23 = unsqueeze_45 = None
        unsqueeze_46: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg37_1, -1);  arg37_1 = None
        unsqueeze_47: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_46, -1);  unsqueeze_46 = None
        add_16: "f32[1, 128, 56, 56]" = torch.ops.aten.add.Tensor(mul_24, unsqueeze_47);  mul_24 = unsqueeze_47 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_25: "f32[1, 128, 56, 56]" = torch.ops.aten.mul.Tensor(add_16, 0.5)
        mul_26: "f32[1, 128, 56, 56]" = torch.ops.aten.mul.Tensor(add_16, 0.7071067811865476);  add_16 = None
        erf_4: "f32[1, 128, 56, 56]" = torch.ops.aten.erf.default(mul_26);  mul_26 = None
        add_17: "f32[1, 128, 56, 56]" = torch.ops.aten.add.Tensor(erf_4, 1);  erf_4 = None
        mul_27: "f32[1, 128, 56, 56]" = torch.ops.aten.mul.Tensor(mul_25, add_17);  mul_25 = add_17 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_6: "f32[1, 128, 56, 56]" = torch.ops.aten.convolution.default(mul_27, arg38_1, arg39_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 128);  mul_27 = arg38_1 = arg39_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_48: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg40_1, -1);  arg40_1 = None
        unsqueeze_49: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_48, -1);  unsqueeze_48 = None
        sub_6: "f32[1, 128, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_6, unsqueeze_49);  convolution_6 = unsqueeze_49 = None
        add_18: "f32[128]" = torch.ops.aten.add.Tensor(arg41_1, 1e-05);  arg41_1 = None
        rsqrt_6: "f32[128]" = torch.ops.aten.rsqrt.default(add_18);  add_18 = None
        unsqueeze_50: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_6, -1);  rsqrt_6 = None
        unsqueeze_51: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_50, -1);  unsqueeze_50 = None
        mul_28: "f32[1, 128, 56, 56]" = torch.ops.aten.mul.Tensor(sub_6, unsqueeze_51);  sub_6 = unsqueeze_51 = None
        unsqueeze_52: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg42_1, -1);  arg42_1 = None
        unsqueeze_53: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_52, -1);  unsqueeze_52 = None
        mul_29: "f32[1, 128, 56, 56]" = torch.ops.aten.mul.Tensor(mul_28, unsqueeze_53);  mul_28 = unsqueeze_53 = None
        unsqueeze_54: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg43_1, -1);  arg43_1 = None
        unsqueeze_55: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_54, -1);  unsqueeze_54 = None
        add_19: "f32[1, 128, 56, 56]" = torch.ops.aten.add.Tensor(mul_29, unsqueeze_55);  mul_29 = unsqueeze_55 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_30: "f32[1, 128, 56, 56]" = torch.ops.aten.mul.Tensor(add_19, 0.5)
        mul_31: "f32[1, 128, 56, 56]" = torch.ops.aten.mul.Tensor(add_19, 0.7071067811865476);  add_19 = None
        erf_5: "f32[1, 128, 56, 56]" = torch.ops.aten.erf.default(mul_31);  mul_31 = None
        add_20: "f32[1, 128, 56, 56]" = torch.ops.aten.add.Tensor(erf_5, 1);  erf_5 = None
        mul_32: "f32[1, 128, 56, 56]" = torch.ops.aten.mul.Tensor(mul_30, add_20);  mul_30 = add_20 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:106 in forward, code: x = self.conv(x)
        convolution_7: "f32[1, 32, 56, 56]" = torch.ops.aten.convolution.default(mul_32, arg44_1, arg45_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_32 = arg44_1 = arg45_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:107 in forward, code: x = self.bn(x)
        unsqueeze_56: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg46_1, -1);  arg46_1 = None
        unsqueeze_57: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_56, -1);  unsqueeze_56 = None
        sub_7: "f32[1, 32, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_7, unsqueeze_57);  convolution_7 = unsqueeze_57 = None
        add_21: "f32[32]" = torch.ops.aten.add.Tensor(arg47_1, 1e-05);  arg47_1 = None
        rsqrt_7: "f32[32]" = torch.ops.aten.rsqrt.default(add_21);  add_21 = None
        unsqueeze_58: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_7, -1);  rsqrt_7 = None
        unsqueeze_59: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_58, -1);  unsqueeze_58 = None
        mul_33: "f32[1, 32, 56, 56]" = torch.ops.aten.mul.Tensor(sub_7, unsqueeze_59);  sub_7 = unsqueeze_59 = None
        unsqueeze_60: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg48_1, -1);  arg48_1 = None
        unsqueeze_61: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_60, -1);  unsqueeze_60 = None
        mul_34: "f32[1, 32, 56, 56]" = torch.ops.aten.mul.Tensor(mul_33, unsqueeze_61);  mul_33 = unsqueeze_61 = None
        unsqueeze_62: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg49_1, -1);  arg49_1 = None
        unsqueeze_63: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_62, -1);  unsqueeze_62 = None
        add_22: "f32[1, 32, 56, 56]" = torch.ops.aten.add.Tensor(mul_34, unsqueeze_63);  mul_34 = unsqueeze_63 = None

        # File: /workspace/work/survey/deps/timm/layers/layer_scale.py:52 in forward, code: gamma = self.gamma.view(1, -1, 1, 1)
        view_1: "f32[1, 32, 1, 1]" = torch.ops.aten.reshape.default(arg50_1, [1, -1, 1, 1]);  arg50_1 = None

        # File: /workspace/work/survey/deps/timm/layers/layer_scale.py:53 in forward, code: return x.mul_(gamma) if self.inplace else x * gamma
        mul_35: "f32[1, 32, 56, 56]" = torch.ops.aten.mul.Tensor(add_22, view_1);  add_22 = view_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:541 in forward, code: x = x + self.drop_path2(self.ls2(self.mlp(x)))
        add_23: "f32[1, 32, 56, 56]" = torch.ops.aten.add.Tensor(add_14, mul_35);  add_14 = mul_35 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:106 in forward, code: x = self.conv(x)
        convolution_8: "f32[1, 48, 28, 28]" = torch.ops.aten.convolution.default(add_23, arg51_1, arg52_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 1);  add_23 = arg51_1 = arg52_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:107 in forward, code: x = self.bn(x)
        unsqueeze_64: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg53_1, -1);  arg53_1 = None
        unsqueeze_65: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_64, -1);  unsqueeze_64 = None
        sub_8: "f32[1, 48, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_8, unsqueeze_65);  convolution_8 = unsqueeze_65 = None
        add_24: "f32[48]" = torch.ops.aten.add.Tensor(arg54_1, 1e-05);  arg54_1 = None
        rsqrt_8: "f32[48]" = torch.ops.aten.rsqrt.default(add_24);  add_24 = None
        unsqueeze_66: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_8, -1);  rsqrt_8 = None
        unsqueeze_67: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_66, -1);  unsqueeze_66 = None
        mul_36: "f32[1, 48, 28, 28]" = torch.ops.aten.mul.Tensor(sub_8, unsqueeze_67);  sub_8 = unsqueeze_67 = None
        unsqueeze_68: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg55_1, -1);  arg55_1 = None
        unsqueeze_69: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_68, -1);  unsqueeze_68 = None
        mul_37: "f32[1, 48, 28, 28]" = torch.ops.aten.mul.Tensor(mul_36, unsqueeze_69);  mul_36 = unsqueeze_69 = None
        unsqueeze_70: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg56_1, -1);  arg56_1 = None
        unsqueeze_71: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_70, -1);  unsqueeze_70 = None
        add_25: "f32[1, 48, 28, 28]" = torch.ops.aten.add.Tensor(mul_37, unsqueeze_71);  mul_37 = unsqueeze_71 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_9: "f32[1, 192, 28, 28]" = torch.ops.aten.convolution.default(add_25, arg57_1, arg58_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg57_1 = arg58_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_72: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg59_1, -1);  arg59_1 = None
        unsqueeze_73: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_72, -1);  unsqueeze_72 = None
        sub_9: "f32[1, 192, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_9, unsqueeze_73);  convolution_9 = unsqueeze_73 = None
        add_26: "f32[192]" = torch.ops.aten.add.Tensor(arg60_1, 1e-05);  arg60_1 = None
        rsqrt_9: "f32[192]" = torch.ops.aten.rsqrt.default(add_26);  add_26 = None
        unsqueeze_74: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_9, -1);  rsqrt_9 = None
        unsqueeze_75: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_74, -1);  unsqueeze_74 = None
        mul_38: "f32[1, 192, 28, 28]" = torch.ops.aten.mul.Tensor(sub_9, unsqueeze_75);  sub_9 = unsqueeze_75 = None
        unsqueeze_76: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg61_1, -1);  arg61_1 = None
        unsqueeze_77: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_76, -1);  unsqueeze_76 = None
        mul_39: "f32[1, 192, 28, 28]" = torch.ops.aten.mul.Tensor(mul_38, unsqueeze_77);  mul_38 = unsqueeze_77 = None
        unsqueeze_78: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg62_1, -1);  arg62_1 = None
        unsqueeze_79: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_78, -1);  unsqueeze_78 = None
        add_27: "f32[1, 192, 28, 28]" = torch.ops.aten.add.Tensor(mul_39, unsqueeze_79);  mul_39 = unsqueeze_79 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_40: "f32[1, 192, 28, 28]" = torch.ops.aten.mul.Tensor(add_27, 0.5)
        mul_41: "f32[1, 192, 28, 28]" = torch.ops.aten.mul.Tensor(add_27, 0.7071067811865476);  add_27 = None
        erf_6: "f32[1, 192, 28, 28]" = torch.ops.aten.erf.default(mul_41);  mul_41 = None
        add_28: "f32[1, 192, 28, 28]" = torch.ops.aten.add.Tensor(erf_6, 1);  erf_6 = None
        mul_42: "f32[1, 192, 28, 28]" = torch.ops.aten.mul.Tensor(mul_40, add_28);  mul_40 = add_28 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_10: "f32[1, 192, 28, 28]" = torch.ops.aten.convolution.default(mul_42, arg63_1, arg64_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 192);  mul_42 = arg63_1 = arg64_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_80: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg65_1, -1);  arg65_1 = None
        unsqueeze_81: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_80, -1);  unsqueeze_80 = None
        sub_10: "f32[1, 192, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_10, unsqueeze_81);  convolution_10 = unsqueeze_81 = None
        add_29: "f32[192]" = torch.ops.aten.add.Tensor(arg66_1, 1e-05);  arg66_1 = None
        rsqrt_10: "f32[192]" = torch.ops.aten.rsqrt.default(add_29);  add_29 = None
        unsqueeze_82: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_10, -1);  rsqrt_10 = None
        unsqueeze_83: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_82, -1);  unsqueeze_82 = None
        mul_43: "f32[1, 192, 28, 28]" = torch.ops.aten.mul.Tensor(sub_10, unsqueeze_83);  sub_10 = unsqueeze_83 = None
        unsqueeze_84: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg67_1, -1);  arg67_1 = None
        unsqueeze_85: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_84, -1);  unsqueeze_84 = None
        mul_44: "f32[1, 192, 28, 28]" = torch.ops.aten.mul.Tensor(mul_43, unsqueeze_85);  mul_43 = unsqueeze_85 = None
        unsqueeze_86: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg68_1, -1);  arg68_1 = None
        unsqueeze_87: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_86, -1);  unsqueeze_86 = None
        add_30: "f32[1, 192, 28, 28]" = torch.ops.aten.add.Tensor(mul_44, unsqueeze_87);  mul_44 = unsqueeze_87 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_45: "f32[1, 192, 28, 28]" = torch.ops.aten.mul.Tensor(add_30, 0.5)
        mul_46: "f32[1, 192, 28, 28]" = torch.ops.aten.mul.Tensor(add_30, 0.7071067811865476);  add_30 = None
        erf_7: "f32[1, 192, 28, 28]" = torch.ops.aten.erf.default(mul_46);  mul_46 = None
        add_31: "f32[1, 192, 28, 28]" = torch.ops.aten.add.Tensor(erf_7, 1);  erf_7 = None
        mul_47: "f32[1, 192, 28, 28]" = torch.ops.aten.mul.Tensor(mul_45, add_31);  mul_45 = add_31 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:106 in forward, code: x = self.conv(x)
        convolution_11: "f32[1, 48, 28, 28]" = torch.ops.aten.convolution.default(mul_47, arg69_1, arg70_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_47 = arg69_1 = arg70_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:107 in forward, code: x = self.bn(x)
        unsqueeze_88: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg71_1, -1);  arg71_1 = None
        unsqueeze_89: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_88, -1);  unsqueeze_88 = None
        sub_11: "f32[1, 48, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_11, unsqueeze_89);  convolution_11 = unsqueeze_89 = None
        add_32: "f32[48]" = torch.ops.aten.add.Tensor(arg72_1, 1e-05);  arg72_1 = None
        rsqrt_11: "f32[48]" = torch.ops.aten.rsqrt.default(add_32);  add_32 = None
        unsqueeze_90: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_11, -1);  rsqrt_11 = None
        unsqueeze_91: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_90, -1);  unsqueeze_90 = None
        mul_48: "f32[1, 48, 28, 28]" = torch.ops.aten.mul.Tensor(sub_11, unsqueeze_91);  sub_11 = unsqueeze_91 = None
        unsqueeze_92: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg73_1, -1);  arg73_1 = None
        unsqueeze_93: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_92, -1);  unsqueeze_92 = None
        mul_49: "f32[1, 48, 28, 28]" = torch.ops.aten.mul.Tensor(mul_48, unsqueeze_93);  mul_48 = unsqueeze_93 = None
        unsqueeze_94: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg74_1, -1);  arg74_1 = None
        unsqueeze_95: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_94, -1);  unsqueeze_94 = None
        add_33: "f32[1, 48, 28, 28]" = torch.ops.aten.add.Tensor(mul_49, unsqueeze_95);  mul_49 = unsqueeze_95 = None

        # File: /workspace/work/survey/deps/timm/layers/layer_scale.py:52 in forward, code: gamma = self.gamma.view(1, -1, 1, 1)
        view_2: "f32[1, 48, 1, 1]" = torch.ops.aten.reshape.default(arg75_1, [1, -1, 1, 1]);  arg75_1 = None

        # File: /workspace/work/survey/deps/timm/layers/layer_scale.py:53 in forward, code: return x.mul_(gamma) if self.inplace else x * gamma
        mul_50: "f32[1, 48, 28, 28]" = torch.ops.aten.mul.Tensor(add_33, view_2);  add_33 = view_2 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:541 in forward, code: x = x + self.drop_path2(self.ls2(self.mlp(x)))
        add_34: "f32[1, 48, 28, 28]" = torch.ops.aten.add.Tensor(add_25, mul_50);  add_25 = mul_50 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_12: "f32[1, 192, 28, 28]" = torch.ops.aten.convolution.default(add_34, arg76_1, arg77_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg76_1 = arg77_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_96: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg78_1, -1);  arg78_1 = None
        unsqueeze_97: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_96, -1);  unsqueeze_96 = None
        sub_12: "f32[1, 192, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_12, unsqueeze_97);  convolution_12 = unsqueeze_97 = None
        add_35: "f32[192]" = torch.ops.aten.add.Tensor(arg79_1, 1e-05);  arg79_1 = None
        rsqrt_12: "f32[192]" = torch.ops.aten.rsqrt.default(add_35);  add_35 = None
        unsqueeze_98: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_12, -1);  rsqrt_12 = None
        unsqueeze_99: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_98, -1);  unsqueeze_98 = None
        mul_51: "f32[1, 192, 28, 28]" = torch.ops.aten.mul.Tensor(sub_12, unsqueeze_99);  sub_12 = unsqueeze_99 = None
        unsqueeze_100: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg80_1, -1);  arg80_1 = None
        unsqueeze_101: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_100, -1);  unsqueeze_100 = None
        mul_52: "f32[1, 192, 28, 28]" = torch.ops.aten.mul.Tensor(mul_51, unsqueeze_101);  mul_51 = unsqueeze_101 = None
        unsqueeze_102: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg81_1, -1);  arg81_1 = None
        unsqueeze_103: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_102, -1);  unsqueeze_102 = None
        add_36: "f32[1, 192, 28, 28]" = torch.ops.aten.add.Tensor(mul_52, unsqueeze_103);  mul_52 = unsqueeze_103 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_53: "f32[1, 192, 28, 28]" = torch.ops.aten.mul.Tensor(add_36, 0.5)
        mul_54: "f32[1, 192, 28, 28]" = torch.ops.aten.mul.Tensor(add_36, 0.7071067811865476);  add_36 = None
        erf_8: "f32[1, 192, 28, 28]" = torch.ops.aten.erf.default(mul_54);  mul_54 = None
        add_37: "f32[1, 192, 28, 28]" = torch.ops.aten.add.Tensor(erf_8, 1);  erf_8 = None
        mul_55: "f32[1, 192, 28, 28]" = torch.ops.aten.mul.Tensor(mul_53, add_37);  mul_53 = add_37 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_13: "f32[1, 192, 28, 28]" = torch.ops.aten.convolution.default(mul_55, arg82_1, arg83_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 192);  mul_55 = arg82_1 = arg83_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_104: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg84_1, -1);  arg84_1 = None
        unsqueeze_105: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_104, -1);  unsqueeze_104 = None
        sub_13: "f32[1, 192, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_13, unsqueeze_105);  convolution_13 = unsqueeze_105 = None
        add_38: "f32[192]" = torch.ops.aten.add.Tensor(arg85_1, 1e-05);  arg85_1 = None
        rsqrt_13: "f32[192]" = torch.ops.aten.rsqrt.default(add_38);  add_38 = None
        unsqueeze_106: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_13, -1);  rsqrt_13 = None
        unsqueeze_107: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_106, -1);  unsqueeze_106 = None
        mul_56: "f32[1, 192, 28, 28]" = torch.ops.aten.mul.Tensor(sub_13, unsqueeze_107);  sub_13 = unsqueeze_107 = None
        unsqueeze_108: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg86_1, -1);  arg86_1 = None
        unsqueeze_109: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_108, -1);  unsqueeze_108 = None
        mul_57: "f32[1, 192, 28, 28]" = torch.ops.aten.mul.Tensor(mul_56, unsqueeze_109);  mul_56 = unsqueeze_109 = None
        unsqueeze_110: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg87_1, -1);  arg87_1 = None
        unsqueeze_111: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_110, -1);  unsqueeze_110 = None
        add_39: "f32[1, 192, 28, 28]" = torch.ops.aten.add.Tensor(mul_57, unsqueeze_111);  mul_57 = unsqueeze_111 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_58: "f32[1, 192, 28, 28]" = torch.ops.aten.mul.Tensor(add_39, 0.5)
        mul_59: "f32[1, 192, 28, 28]" = torch.ops.aten.mul.Tensor(add_39, 0.7071067811865476);  add_39 = None
        erf_9: "f32[1, 192, 28, 28]" = torch.ops.aten.erf.default(mul_59);  mul_59 = None
        add_40: "f32[1, 192, 28, 28]" = torch.ops.aten.add.Tensor(erf_9, 1);  erf_9 = None
        mul_60: "f32[1, 192, 28, 28]" = torch.ops.aten.mul.Tensor(mul_58, add_40);  mul_58 = add_40 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:106 in forward, code: x = self.conv(x)
        convolution_14: "f32[1, 48, 28, 28]" = torch.ops.aten.convolution.default(mul_60, arg88_1, arg89_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_60 = arg88_1 = arg89_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:107 in forward, code: x = self.bn(x)
        unsqueeze_112: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg90_1, -1);  arg90_1 = None
        unsqueeze_113: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_112, -1);  unsqueeze_112 = None
        sub_14: "f32[1, 48, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_14, unsqueeze_113);  convolution_14 = unsqueeze_113 = None
        add_41: "f32[48]" = torch.ops.aten.add.Tensor(arg91_1, 1e-05);  arg91_1 = None
        rsqrt_14: "f32[48]" = torch.ops.aten.rsqrt.default(add_41);  add_41 = None
        unsqueeze_114: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_14, -1);  rsqrt_14 = None
        unsqueeze_115: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_114, -1);  unsqueeze_114 = None
        mul_61: "f32[1, 48, 28, 28]" = torch.ops.aten.mul.Tensor(sub_14, unsqueeze_115);  sub_14 = unsqueeze_115 = None
        unsqueeze_116: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg92_1, -1);  arg92_1 = None
        unsqueeze_117: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_116, -1);  unsqueeze_116 = None
        mul_62: "f32[1, 48, 28, 28]" = torch.ops.aten.mul.Tensor(mul_61, unsqueeze_117);  mul_61 = unsqueeze_117 = None
        unsqueeze_118: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg93_1, -1);  arg93_1 = None
        unsqueeze_119: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_118, -1);  unsqueeze_118 = None
        add_42: "f32[1, 48, 28, 28]" = torch.ops.aten.add.Tensor(mul_62, unsqueeze_119);  mul_62 = unsqueeze_119 = None

        # File: /workspace/work/survey/deps/timm/layers/layer_scale.py:52 in forward, code: gamma = self.gamma.view(1, -1, 1, 1)
        view_3: "f32[1, 48, 1, 1]" = torch.ops.aten.reshape.default(arg94_1, [1, -1, 1, 1]);  arg94_1 = None

        # File: /workspace/work/survey/deps/timm/layers/layer_scale.py:53 in forward, code: return x.mul_(gamma) if self.inplace else x * gamma
        mul_63: "f32[1, 48, 28, 28]" = torch.ops.aten.mul.Tensor(add_42, view_3);  add_42 = view_3 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:541 in forward, code: x = x + self.drop_path2(self.ls2(self.mlp(x)))
        add_43: "f32[1, 48, 28, 28]" = torch.ops.aten.add.Tensor(add_34, mul_63);  add_34 = mul_63 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:106 in forward, code: x = self.conv(x)
        convolution_15: "f32[1, 96, 14, 14]" = torch.ops.aten.convolution.default(add_43, arg95_1, arg96_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 1);  add_43 = arg95_1 = arg96_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:107 in forward, code: x = self.bn(x)
        unsqueeze_120: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg97_1, -1);  arg97_1 = None
        unsqueeze_121: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_120, -1);  unsqueeze_120 = None
        sub_15: "f32[1, 96, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_15, unsqueeze_121);  convolution_15 = unsqueeze_121 = None
        add_44: "f32[96]" = torch.ops.aten.add.Tensor(arg98_1, 1e-05);  arg98_1 = None
        rsqrt_15: "f32[96]" = torch.ops.aten.rsqrt.default(add_44);  add_44 = None
        unsqueeze_122: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_15, -1);  rsqrt_15 = None
        unsqueeze_123: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_122, -1);  unsqueeze_122 = None
        mul_64: "f32[1, 96, 14, 14]" = torch.ops.aten.mul.Tensor(sub_15, unsqueeze_123);  sub_15 = unsqueeze_123 = None
        unsqueeze_124: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg99_1, -1);  arg99_1 = None
        unsqueeze_125: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_124, -1);  unsqueeze_124 = None
        mul_65: "f32[1, 96, 14, 14]" = torch.ops.aten.mul.Tensor(mul_64, unsqueeze_125);  mul_64 = unsqueeze_125 = None
        unsqueeze_126: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg100_1, -1);  arg100_1 = None
        unsqueeze_127: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_126, -1);  unsqueeze_126 = None
        add_45: "f32[1, 96, 14, 14]" = torch.ops.aten.add.Tensor(mul_65, unsqueeze_127);  mul_65 = unsqueeze_127 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_16: "f32[1, 384, 14, 14]" = torch.ops.aten.convolution.default(add_45, arg101_1, arg102_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg101_1 = arg102_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_128: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg103_1, -1);  arg103_1 = None
        unsqueeze_129: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_128, -1);  unsqueeze_128 = None
        sub_16: "f32[1, 384, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_16, unsqueeze_129);  convolution_16 = unsqueeze_129 = None
        add_46: "f32[384]" = torch.ops.aten.add.Tensor(arg104_1, 1e-05);  arg104_1 = None
        rsqrt_16: "f32[384]" = torch.ops.aten.rsqrt.default(add_46);  add_46 = None
        unsqueeze_130: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_16, -1);  rsqrt_16 = None
        unsqueeze_131: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_130, -1);  unsqueeze_130 = None
        mul_66: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(sub_16, unsqueeze_131);  sub_16 = unsqueeze_131 = None
        unsqueeze_132: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg105_1, -1);  arg105_1 = None
        unsqueeze_133: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_132, -1);  unsqueeze_132 = None
        mul_67: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(mul_66, unsqueeze_133);  mul_66 = unsqueeze_133 = None
        unsqueeze_134: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg106_1, -1);  arg106_1 = None
        unsqueeze_135: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_134, -1);  unsqueeze_134 = None
        add_47: "f32[1, 384, 14, 14]" = torch.ops.aten.add.Tensor(mul_67, unsqueeze_135);  mul_67 = unsqueeze_135 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_68: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(add_47, 0.5)
        mul_69: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(add_47, 0.7071067811865476);  add_47 = None
        erf_10: "f32[1, 384, 14, 14]" = torch.ops.aten.erf.default(mul_69);  mul_69 = None
        add_48: "f32[1, 384, 14, 14]" = torch.ops.aten.add.Tensor(erf_10, 1);  erf_10 = None
        mul_70: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(mul_68, add_48);  mul_68 = add_48 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_17: "f32[1, 384, 14, 14]" = torch.ops.aten.convolution.default(mul_70, arg107_1, arg108_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 384);  mul_70 = arg107_1 = arg108_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_136: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg109_1, -1);  arg109_1 = None
        unsqueeze_137: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_136, -1);  unsqueeze_136 = None
        sub_17: "f32[1, 384, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_17, unsqueeze_137);  convolution_17 = unsqueeze_137 = None
        add_49: "f32[384]" = torch.ops.aten.add.Tensor(arg110_1, 1e-05);  arg110_1 = None
        rsqrt_17: "f32[384]" = torch.ops.aten.rsqrt.default(add_49);  add_49 = None
        unsqueeze_138: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_17, -1);  rsqrt_17 = None
        unsqueeze_139: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_138, -1);  unsqueeze_138 = None
        mul_71: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(sub_17, unsqueeze_139);  sub_17 = unsqueeze_139 = None
        unsqueeze_140: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg111_1, -1);  arg111_1 = None
        unsqueeze_141: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_140, -1);  unsqueeze_140 = None
        mul_72: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(mul_71, unsqueeze_141);  mul_71 = unsqueeze_141 = None
        unsqueeze_142: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg112_1, -1);  arg112_1 = None
        unsqueeze_143: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_142, -1);  unsqueeze_142 = None
        add_50: "f32[1, 384, 14, 14]" = torch.ops.aten.add.Tensor(mul_72, unsqueeze_143);  mul_72 = unsqueeze_143 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_73: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(add_50, 0.5)
        mul_74: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(add_50, 0.7071067811865476);  add_50 = None
        erf_11: "f32[1, 384, 14, 14]" = torch.ops.aten.erf.default(mul_74);  mul_74 = None
        add_51: "f32[1, 384, 14, 14]" = torch.ops.aten.add.Tensor(erf_11, 1);  erf_11 = None
        mul_75: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(mul_73, add_51);  mul_73 = add_51 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:106 in forward, code: x = self.conv(x)
        convolution_18: "f32[1, 96, 14, 14]" = torch.ops.aten.convolution.default(mul_75, arg113_1, arg114_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_75 = arg113_1 = arg114_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:107 in forward, code: x = self.bn(x)
        unsqueeze_144: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg115_1, -1);  arg115_1 = None
        unsqueeze_145: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_144, -1);  unsqueeze_144 = None
        sub_18: "f32[1, 96, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_18, unsqueeze_145);  convolution_18 = unsqueeze_145 = None
        add_52: "f32[96]" = torch.ops.aten.add.Tensor(arg116_1, 1e-05);  arg116_1 = None
        rsqrt_18: "f32[96]" = torch.ops.aten.rsqrt.default(add_52);  add_52 = None
        unsqueeze_146: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_18, -1);  rsqrt_18 = None
        unsqueeze_147: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_146, -1);  unsqueeze_146 = None
        mul_76: "f32[1, 96, 14, 14]" = torch.ops.aten.mul.Tensor(sub_18, unsqueeze_147);  sub_18 = unsqueeze_147 = None
        unsqueeze_148: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg117_1, -1);  arg117_1 = None
        unsqueeze_149: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_148, -1);  unsqueeze_148 = None
        mul_77: "f32[1, 96, 14, 14]" = torch.ops.aten.mul.Tensor(mul_76, unsqueeze_149);  mul_76 = unsqueeze_149 = None
        unsqueeze_150: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg118_1, -1);  arg118_1 = None
        unsqueeze_151: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_150, -1);  unsqueeze_150 = None
        add_53: "f32[1, 96, 14, 14]" = torch.ops.aten.add.Tensor(mul_77, unsqueeze_151);  mul_77 = unsqueeze_151 = None

        # File: /workspace/work/survey/deps/timm/layers/layer_scale.py:52 in forward, code: gamma = self.gamma.view(1, -1, 1, 1)
        view_4: "f32[1, 96, 1, 1]" = torch.ops.aten.reshape.default(arg119_1, [1, -1, 1, 1]);  arg119_1 = None

        # File: /workspace/work/survey/deps/timm/layers/layer_scale.py:53 in forward, code: return x.mul_(gamma) if self.inplace else x * gamma
        mul_78: "f32[1, 96, 14, 14]" = torch.ops.aten.mul.Tensor(add_53, view_4);  add_53 = view_4 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:541 in forward, code: x = x + self.drop_path2(self.ls2(self.mlp(x)))
        add_54: "f32[1, 96, 14, 14]" = torch.ops.aten.add.Tensor(add_45, mul_78);  add_45 = mul_78 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_19: "f32[1, 288, 14, 14]" = torch.ops.aten.convolution.default(add_54, arg120_1, arg121_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg120_1 = arg121_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_152: "f32[288, 1]" = torch.ops.aten.unsqueeze.default(arg122_1, -1);  arg122_1 = None
        unsqueeze_153: "f32[288, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_152, -1);  unsqueeze_152 = None
        sub_19: "f32[1, 288, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_19, unsqueeze_153);  convolution_19 = unsqueeze_153 = None
        add_55: "f32[288]" = torch.ops.aten.add.Tensor(arg123_1, 1e-05);  arg123_1 = None
        rsqrt_19: "f32[288]" = torch.ops.aten.rsqrt.default(add_55);  add_55 = None
        unsqueeze_154: "f32[288, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_19, -1);  rsqrt_19 = None
        unsqueeze_155: "f32[288, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_154, -1);  unsqueeze_154 = None
        mul_79: "f32[1, 288, 14, 14]" = torch.ops.aten.mul.Tensor(sub_19, unsqueeze_155);  sub_19 = unsqueeze_155 = None
        unsqueeze_156: "f32[288, 1]" = torch.ops.aten.unsqueeze.default(arg124_1, -1);  arg124_1 = None
        unsqueeze_157: "f32[288, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_156, -1);  unsqueeze_156 = None
        mul_80: "f32[1, 288, 14, 14]" = torch.ops.aten.mul.Tensor(mul_79, unsqueeze_157);  mul_79 = unsqueeze_157 = None
        unsqueeze_158: "f32[288, 1]" = torch.ops.aten.unsqueeze.default(arg125_1, -1);  arg125_1 = None
        unsqueeze_159: "f32[288, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_158, -1);  unsqueeze_158 = None
        add_56: "f32[1, 288, 14, 14]" = torch.ops.aten.add.Tensor(mul_80, unsqueeze_159);  mul_80 = unsqueeze_159 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_81: "f32[1, 288, 14, 14]" = torch.ops.aten.mul.Tensor(add_56, 0.5)
        mul_82: "f32[1, 288, 14, 14]" = torch.ops.aten.mul.Tensor(add_56, 0.7071067811865476);  add_56 = None
        erf_12: "f32[1, 288, 14, 14]" = torch.ops.aten.erf.default(mul_82);  mul_82 = None
        add_57: "f32[1, 288, 14, 14]" = torch.ops.aten.add.Tensor(erf_12, 1);  erf_12 = None
        mul_83: "f32[1, 288, 14, 14]" = torch.ops.aten.mul.Tensor(mul_81, add_57);  mul_81 = add_57 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_20: "f32[1, 288, 14, 14]" = torch.ops.aten.convolution.default(mul_83, arg126_1, arg127_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 288);  mul_83 = arg126_1 = arg127_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_160: "f32[288, 1]" = torch.ops.aten.unsqueeze.default(arg128_1, -1);  arg128_1 = None
        unsqueeze_161: "f32[288, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_160, -1);  unsqueeze_160 = None
        sub_20: "f32[1, 288, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_20, unsqueeze_161);  convolution_20 = unsqueeze_161 = None
        add_58: "f32[288]" = torch.ops.aten.add.Tensor(arg129_1, 1e-05);  arg129_1 = None
        rsqrt_20: "f32[288]" = torch.ops.aten.rsqrt.default(add_58);  add_58 = None
        unsqueeze_162: "f32[288, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_20, -1);  rsqrt_20 = None
        unsqueeze_163: "f32[288, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_162, -1);  unsqueeze_162 = None
        mul_84: "f32[1, 288, 14, 14]" = torch.ops.aten.mul.Tensor(sub_20, unsqueeze_163);  sub_20 = unsqueeze_163 = None
        unsqueeze_164: "f32[288, 1]" = torch.ops.aten.unsqueeze.default(arg130_1, -1);  arg130_1 = None
        unsqueeze_165: "f32[288, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_164, -1);  unsqueeze_164 = None
        mul_85: "f32[1, 288, 14, 14]" = torch.ops.aten.mul.Tensor(mul_84, unsqueeze_165);  mul_84 = unsqueeze_165 = None
        unsqueeze_166: "f32[288, 1]" = torch.ops.aten.unsqueeze.default(arg131_1, -1);  arg131_1 = None
        unsqueeze_167: "f32[288, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_166, -1);  unsqueeze_166 = None
        add_59: "f32[1, 288, 14, 14]" = torch.ops.aten.add.Tensor(mul_85, unsqueeze_167);  mul_85 = unsqueeze_167 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_86: "f32[1, 288, 14, 14]" = torch.ops.aten.mul.Tensor(add_59, 0.5)
        mul_87: "f32[1, 288, 14, 14]" = torch.ops.aten.mul.Tensor(add_59, 0.7071067811865476);  add_59 = None
        erf_13: "f32[1, 288, 14, 14]" = torch.ops.aten.erf.default(mul_87);  mul_87 = None
        add_60: "f32[1, 288, 14, 14]" = torch.ops.aten.add.Tensor(erf_13, 1);  erf_13 = None
        mul_88: "f32[1, 288, 14, 14]" = torch.ops.aten.mul.Tensor(mul_86, add_60);  mul_86 = add_60 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:106 in forward, code: x = self.conv(x)
        convolution_21: "f32[1, 96, 14, 14]" = torch.ops.aten.convolution.default(mul_88, arg132_1, arg133_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_88 = arg132_1 = arg133_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:107 in forward, code: x = self.bn(x)
        unsqueeze_168: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg134_1, -1);  arg134_1 = None
        unsqueeze_169: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_168, -1);  unsqueeze_168 = None
        sub_21: "f32[1, 96, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_21, unsqueeze_169);  convolution_21 = unsqueeze_169 = None
        add_61: "f32[96]" = torch.ops.aten.add.Tensor(arg135_1, 1e-05);  arg135_1 = None
        rsqrt_21: "f32[96]" = torch.ops.aten.rsqrt.default(add_61);  add_61 = None
        unsqueeze_170: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_21, -1);  rsqrt_21 = None
        unsqueeze_171: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_170, -1);  unsqueeze_170 = None
        mul_89: "f32[1, 96, 14, 14]" = torch.ops.aten.mul.Tensor(sub_21, unsqueeze_171);  sub_21 = unsqueeze_171 = None
        unsqueeze_172: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg136_1, -1);  arg136_1 = None
        unsqueeze_173: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_172, -1);  unsqueeze_172 = None
        mul_90: "f32[1, 96, 14, 14]" = torch.ops.aten.mul.Tensor(mul_89, unsqueeze_173);  mul_89 = unsqueeze_173 = None
        unsqueeze_174: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg137_1, -1);  arg137_1 = None
        unsqueeze_175: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_174, -1);  unsqueeze_174 = None
        add_62: "f32[1, 96, 14, 14]" = torch.ops.aten.add.Tensor(mul_90, unsqueeze_175);  mul_90 = unsqueeze_175 = None

        # File: /workspace/work/survey/deps/timm/layers/layer_scale.py:52 in forward, code: gamma = self.gamma.view(1, -1, 1, 1)
        view_5: "f32[1, 96, 1, 1]" = torch.ops.aten.reshape.default(arg138_1, [1, -1, 1, 1]);  arg138_1 = None

        # File: /workspace/work/survey/deps/timm/layers/layer_scale.py:53 in forward, code: return x.mul_(gamma) if self.inplace else x * gamma
        mul_91: "f32[1, 96, 14, 14]" = torch.ops.aten.mul.Tensor(add_62, view_5);  add_62 = view_5 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:541 in forward, code: x = x + self.drop_path2(self.ls2(self.mlp(x)))
        add_63: "f32[1, 96, 14, 14]" = torch.ops.aten.add.Tensor(add_54, mul_91);  add_54 = mul_91 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_22: "f32[1, 288, 14, 14]" = torch.ops.aten.convolution.default(add_63, arg139_1, arg140_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg139_1 = arg140_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_176: "f32[288, 1]" = torch.ops.aten.unsqueeze.default(arg141_1, -1);  arg141_1 = None
        unsqueeze_177: "f32[288, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_176, -1);  unsqueeze_176 = None
        sub_22: "f32[1, 288, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_22, unsqueeze_177);  convolution_22 = unsqueeze_177 = None
        add_64: "f32[288]" = torch.ops.aten.add.Tensor(arg142_1, 1e-05);  arg142_1 = None
        rsqrt_22: "f32[288]" = torch.ops.aten.rsqrt.default(add_64);  add_64 = None
        unsqueeze_178: "f32[288, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_22, -1);  rsqrt_22 = None
        unsqueeze_179: "f32[288, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_178, -1);  unsqueeze_178 = None
        mul_92: "f32[1, 288, 14, 14]" = torch.ops.aten.mul.Tensor(sub_22, unsqueeze_179);  sub_22 = unsqueeze_179 = None
        unsqueeze_180: "f32[288, 1]" = torch.ops.aten.unsqueeze.default(arg143_1, -1);  arg143_1 = None
        unsqueeze_181: "f32[288, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_180, -1);  unsqueeze_180 = None
        mul_93: "f32[1, 288, 14, 14]" = torch.ops.aten.mul.Tensor(mul_92, unsqueeze_181);  mul_92 = unsqueeze_181 = None
        unsqueeze_182: "f32[288, 1]" = torch.ops.aten.unsqueeze.default(arg144_1, -1);  arg144_1 = None
        unsqueeze_183: "f32[288, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_182, -1);  unsqueeze_182 = None
        add_65: "f32[1, 288, 14, 14]" = torch.ops.aten.add.Tensor(mul_93, unsqueeze_183);  mul_93 = unsqueeze_183 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_94: "f32[1, 288, 14, 14]" = torch.ops.aten.mul.Tensor(add_65, 0.5)
        mul_95: "f32[1, 288, 14, 14]" = torch.ops.aten.mul.Tensor(add_65, 0.7071067811865476);  add_65 = None
        erf_14: "f32[1, 288, 14, 14]" = torch.ops.aten.erf.default(mul_95);  mul_95 = None
        add_66: "f32[1, 288, 14, 14]" = torch.ops.aten.add.Tensor(erf_14, 1);  erf_14 = None
        mul_96: "f32[1, 288, 14, 14]" = torch.ops.aten.mul.Tensor(mul_94, add_66);  mul_94 = add_66 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_23: "f32[1, 288, 14, 14]" = torch.ops.aten.convolution.default(mul_96, arg145_1, arg146_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 288);  mul_96 = arg145_1 = arg146_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_184: "f32[288, 1]" = torch.ops.aten.unsqueeze.default(arg147_1, -1);  arg147_1 = None
        unsqueeze_185: "f32[288, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_184, -1);  unsqueeze_184 = None
        sub_23: "f32[1, 288, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_23, unsqueeze_185);  convolution_23 = unsqueeze_185 = None
        add_67: "f32[288]" = torch.ops.aten.add.Tensor(arg148_1, 1e-05);  arg148_1 = None
        rsqrt_23: "f32[288]" = torch.ops.aten.rsqrt.default(add_67);  add_67 = None
        unsqueeze_186: "f32[288, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_23, -1);  rsqrt_23 = None
        unsqueeze_187: "f32[288, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_186, -1);  unsqueeze_186 = None
        mul_97: "f32[1, 288, 14, 14]" = torch.ops.aten.mul.Tensor(sub_23, unsqueeze_187);  sub_23 = unsqueeze_187 = None
        unsqueeze_188: "f32[288, 1]" = torch.ops.aten.unsqueeze.default(arg149_1, -1);  arg149_1 = None
        unsqueeze_189: "f32[288, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_188, -1);  unsqueeze_188 = None
        mul_98: "f32[1, 288, 14, 14]" = torch.ops.aten.mul.Tensor(mul_97, unsqueeze_189);  mul_97 = unsqueeze_189 = None
        unsqueeze_190: "f32[288, 1]" = torch.ops.aten.unsqueeze.default(arg150_1, -1);  arg150_1 = None
        unsqueeze_191: "f32[288, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_190, -1);  unsqueeze_190 = None
        add_68: "f32[1, 288, 14, 14]" = torch.ops.aten.add.Tensor(mul_98, unsqueeze_191);  mul_98 = unsqueeze_191 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_99: "f32[1, 288, 14, 14]" = torch.ops.aten.mul.Tensor(add_68, 0.5)
        mul_100: "f32[1, 288, 14, 14]" = torch.ops.aten.mul.Tensor(add_68, 0.7071067811865476);  add_68 = None
        erf_15: "f32[1, 288, 14, 14]" = torch.ops.aten.erf.default(mul_100);  mul_100 = None
        add_69: "f32[1, 288, 14, 14]" = torch.ops.aten.add.Tensor(erf_15, 1);  erf_15 = None
        mul_101: "f32[1, 288, 14, 14]" = torch.ops.aten.mul.Tensor(mul_99, add_69);  mul_99 = add_69 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:106 in forward, code: x = self.conv(x)
        convolution_24: "f32[1, 96, 14, 14]" = torch.ops.aten.convolution.default(mul_101, arg151_1, arg152_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_101 = arg151_1 = arg152_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:107 in forward, code: x = self.bn(x)
        unsqueeze_192: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg153_1, -1);  arg153_1 = None
        unsqueeze_193: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_192, -1);  unsqueeze_192 = None
        sub_24: "f32[1, 96, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_24, unsqueeze_193);  convolution_24 = unsqueeze_193 = None
        add_70: "f32[96]" = torch.ops.aten.add.Tensor(arg154_1, 1e-05);  arg154_1 = None
        rsqrt_24: "f32[96]" = torch.ops.aten.rsqrt.default(add_70);  add_70 = None
        unsqueeze_194: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_24, -1);  rsqrt_24 = None
        unsqueeze_195: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_194, -1);  unsqueeze_194 = None
        mul_102: "f32[1, 96, 14, 14]" = torch.ops.aten.mul.Tensor(sub_24, unsqueeze_195);  sub_24 = unsqueeze_195 = None
        unsqueeze_196: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg155_1, -1);  arg155_1 = None
        unsqueeze_197: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_196, -1);  unsqueeze_196 = None
        mul_103: "f32[1, 96, 14, 14]" = torch.ops.aten.mul.Tensor(mul_102, unsqueeze_197);  mul_102 = unsqueeze_197 = None
        unsqueeze_198: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg156_1, -1);  arg156_1 = None
        unsqueeze_199: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_198, -1);  unsqueeze_198 = None
        add_71: "f32[1, 96, 14, 14]" = torch.ops.aten.add.Tensor(mul_103, unsqueeze_199);  mul_103 = unsqueeze_199 = None

        # File: /workspace/work/survey/deps/timm/layers/layer_scale.py:52 in forward, code: gamma = self.gamma.view(1, -1, 1, 1)
        view_6: "f32[1, 96, 1, 1]" = torch.ops.aten.reshape.default(arg157_1, [1, -1, 1, 1]);  arg157_1 = None

        # File: /workspace/work/survey/deps/timm/layers/layer_scale.py:53 in forward, code: return x.mul_(gamma) if self.inplace else x * gamma
        mul_104: "f32[1, 96, 14, 14]" = torch.ops.aten.mul.Tensor(add_71, view_6);  add_71 = view_6 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:541 in forward, code: x = x + self.drop_path2(self.ls2(self.mlp(x)))
        add_72: "f32[1, 96, 14, 14]" = torch.ops.aten.add.Tensor(add_63, mul_104);  add_63 = mul_104 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_25: "f32[1, 288, 14, 14]" = torch.ops.aten.convolution.default(add_72, arg158_1, arg159_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg158_1 = arg159_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_200: "f32[288, 1]" = torch.ops.aten.unsqueeze.default(arg160_1, -1);  arg160_1 = None
        unsqueeze_201: "f32[288, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_200, -1);  unsqueeze_200 = None
        sub_25: "f32[1, 288, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_25, unsqueeze_201);  convolution_25 = unsqueeze_201 = None
        add_73: "f32[288]" = torch.ops.aten.add.Tensor(arg161_1, 1e-05);  arg161_1 = None
        rsqrt_25: "f32[288]" = torch.ops.aten.rsqrt.default(add_73);  add_73 = None
        unsqueeze_202: "f32[288, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_25, -1);  rsqrt_25 = None
        unsqueeze_203: "f32[288, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_202, -1);  unsqueeze_202 = None
        mul_105: "f32[1, 288, 14, 14]" = torch.ops.aten.mul.Tensor(sub_25, unsqueeze_203);  sub_25 = unsqueeze_203 = None
        unsqueeze_204: "f32[288, 1]" = torch.ops.aten.unsqueeze.default(arg162_1, -1);  arg162_1 = None
        unsqueeze_205: "f32[288, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_204, -1);  unsqueeze_204 = None
        mul_106: "f32[1, 288, 14, 14]" = torch.ops.aten.mul.Tensor(mul_105, unsqueeze_205);  mul_105 = unsqueeze_205 = None
        unsqueeze_206: "f32[288, 1]" = torch.ops.aten.unsqueeze.default(arg163_1, -1);  arg163_1 = None
        unsqueeze_207: "f32[288, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_206, -1);  unsqueeze_206 = None
        add_74: "f32[1, 288, 14, 14]" = torch.ops.aten.add.Tensor(mul_106, unsqueeze_207);  mul_106 = unsqueeze_207 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_107: "f32[1, 288, 14, 14]" = torch.ops.aten.mul.Tensor(add_74, 0.5)
        mul_108: "f32[1, 288, 14, 14]" = torch.ops.aten.mul.Tensor(add_74, 0.7071067811865476);  add_74 = None
        erf_16: "f32[1, 288, 14, 14]" = torch.ops.aten.erf.default(mul_108);  mul_108 = None
        add_75: "f32[1, 288, 14, 14]" = torch.ops.aten.add.Tensor(erf_16, 1);  erf_16 = None
        mul_109: "f32[1, 288, 14, 14]" = torch.ops.aten.mul.Tensor(mul_107, add_75);  mul_107 = add_75 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_26: "f32[1, 288, 14, 14]" = torch.ops.aten.convolution.default(mul_109, arg164_1, arg165_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 288);  mul_109 = arg164_1 = arg165_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_208: "f32[288, 1]" = torch.ops.aten.unsqueeze.default(arg166_1, -1);  arg166_1 = None
        unsqueeze_209: "f32[288, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_208, -1);  unsqueeze_208 = None
        sub_26: "f32[1, 288, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_26, unsqueeze_209);  convolution_26 = unsqueeze_209 = None
        add_76: "f32[288]" = torch.ops.aten.add.Tensor(arg167_1, 1e-05);  arg167_1 = None
        rsqrt_26: "f32[288]" = torch.ops.aten.rsqrt.default(add_76);  add_76 = None
        unsqueeze_210: "f32[288, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_26, -1);  rsqrt_26 = None
        unsqueeze_211: "f32[288, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_210, -1);  unsqueeze_210 = None
        mul_110: "f32[1, 288, 14, 14]" = torch.ops.aten.mul.Tensor(sub_26, unsqueeze_211);  sub_26 = unsqueeze_211 = None
        unsqueeze_212: "f32[288, 1]" = torch.ops.aten.unsqueeze.default(arg168_1, -1);  arg168_1 = None
        unsqueeze_213: "f32[288, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_212, -1);  unsqueeze_212 = None
        mul_111: "f32[1, 288, 14, 14]" = torch.ops.aten.mul.Tensor(mul_110, unsqueeze_213);  mul_110 = unsqueeze_213 = None
        unsqueeze_214: "f32[288, 1]" = torch.ops.aten.unsqueeze.default(arg169_1, -1);  arg169_1 = None
        unsqueeze_215: "f32[288, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_214, -1);  unsqueeze_214 = None
        add_77: "f32[1, 288, 14, 14]" = torch.ops.aten.add.Tensor(mul_111, unsqueeze_215);  mul_111 = unsqueeze_215 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_112: "f32[1, 288, 14, 14]" = torch.ops.aten.mul.Tensor(add_77, 0.5)
        mul_113: "f32[1, 288, 14, 14]" = torch.ops.aten.mul.Tensor(add_77, 0.7071067811865476);  add_77 = None
        erf_17: "f32[1, 288, 14, 14]" = torch.ops.aten.erf.default(mul_113);  mul_113 = None
        add_78: "f32[1, 288, 14, 14]" = torch.ops.aten.add.Tensor(erf_17, 1);  erf_17 = None
        mul_114: "f32[1, 288, 14, 14]" = torch.ops.aten.mul.Tensor(mul_112, add_78);  mul_112 = add_78 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:106 in forward, code: x = self.conv(x)
        convolution_27: "f32[1, 96, 14, 14]" = torch.ops.aten.convolution.default(mul_114, arg170_1, arg171_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_114 = arg170_1 = arg171_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:107 in forward, code: x = self.bn(x)
        unsqueeze_216: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg172_1, -1);  arg172_1 = None
        unsqueeze_217: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_216, -1);  unsqueeze_216 = None
        sub_27: "f32[1, 96, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_27, unsqueeze_217);  convolution_27 = unsqueeze_217 = None
        add_79: "f32[96]" = torch.ops.aten.add.Tensor(arg173_1, 1e-05);  arg173_1 = None
        rsqrt_27: "f32[96]" = torch.ops.aten.rsqrt.default(add_79);  add_79 = None
        unsqueeze_218: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_27, -1);  rsqrt_27 = None
        unsqueeze_219: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_218, -1);  unsqueeze_218 = None
        mul_115: "f32[1, 96, 14, 14]" = torch.ops.aten.mul.Tensor(sub_27, unsqueeze_219);  sub_27 = unsqueeze_219 = None
        unsqueeze_220: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg174_1, -1);  arg174_1 = None
        unsqueeze_221: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_220, -1);  unsqueeze_220 = None
        mul_116: "f32[1, 96, 14, 14]" = torch.ops.aten.mul.Tensor(mul_115, unsqueeze_221);  mul_115 = unsqueeze_221 = None
        unsqueeze_222: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg175_1, -1);  arg175_1 = None
        unsqueeze_223: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_222, -1);  unsqueeze_222 = None
        add_80: "f32[1, 96, 14, 14]" = torch.ops.aten.add.Tensor(mul_116, unsqueeze_223);  mul_116 = unsqueeze_223 = None

        # File: /workspace/work/survey/deps/timm/layers/layer_scale.py:52 in forward, code: gamma = self.gamma.view(1, -1, 1, 1)
        view_7: "f32[1, 96, 1, 1]" = torch.ops.aten.reshape.default(arg176_1, [1, -1, 1, 1]);  arg176_1 = None

        # File: /workspace/work/survey/deps/timm/layers/layer_scale.py:53 in forward, code: return x.mul_(gamma) if self.inplace else x * gamma
        mul_117: "f32[1, 96, 14, 14]" = torch.ops.aten.mul.Tensor(add_80, view_7);  add_80 = view_7 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:541 in forward, code: x = x + self.drop_path2(self.ls2(self.mlp(x)))
        add_81: "f32[1, 96, 14, 14]" = torch.ops.aten.add.Tensor(add_72, mul_117);  add_72 = mul_117 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:106 in forward, code: x = self.conv(x)
        convolution_28: "f32[1, 96, 7, 7]" = torch.ops.aten.convolution.default(add_81, arg177_1, arg178_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 96);  arg177_1 = arg178_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:107 in forward, code: x = self.bn(x)
        unsqueeze_224: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg179_1, -1);  arg179_1 = None
        unsqueeze_225: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_224, -1);  unsqueeze_224 = None
        sub_28: "f32[1, 96, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_28, unsqueeze_225);  convolution_28 = unsqueeze_225 = None
        add_82: "f32[96]" = torch.ops.aten.add.Tensor(arg180_1, 1e-05);  arg180_1 = None
        rsqrt_28: "f32[96]" = torch.ops.aten.rsqrt.default(add_82);  add_82 = None
        unsqueeze_226: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_28, -1);  rsqrt_28 = None
        unsqueeze_227: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_226, -1);  unsqueeze_226 = None
        mul_118: "f32[1, 96, 7, 7]" = torch.ops.aten.mul.Tensor(sub_28, unsqueeze_227);  sub_28 = unsqueeze_227 = None
        unsqueeze_228: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg181_1, -1);  arg181_1 = None
        unsqueeze_229: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_228, -1);  unsqueeze_228 = None
        mul_119: "f32[1, 96, 7, 7]" = torch.ops.aten.mul.Tensor(mul_118, unsqueeze_229);  mul_118 = unsqueeze_229 = None
        unsqueeze_230: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg182_1, -1);  arg182_1 = None
        unsqueeze_231: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_230, -1);  unsqueeze_230 = None
        add_83: "f32[1, 96, 7, 7]" = torch.ops.aten.add.Tensor(mul_119, unsqueeze_231);  mul_119 = unsqueeze_231 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:106 in forward, code: x = self.conv(x)
        convolution_29: "f32[1, 256, 7, 7]" = torch.ops.aten.convolution.default(add_83, arg183_1, arg184_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg183_1 = arg184_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:107 in forward, code: x = self.bn(x)
        unsqueeze_232: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg185_1, -1);  arg185_1 = None
        unsqueeze_233: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_232, -1);  unsqueeze_232 = None
        sub_29: "f32[1, 256, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_29, unsqueeze_233);  convolution_29 = unsqueeze_233 = None
        add_84: "f32[256]" = torch.ops.aten.add.Tensor(arg186_1, 1e-05);  arg186_1 = None
        rsqrt_29: "f32[256]" = torch.ops.aten.rsqrt.default(add_84);  add_84 = None
        unsqueeze_234: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_29, -1);  rsqrt_29 = None
        unsqueeze_235: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_234, -1);  unsqueeze_234 = None
        mul_120: "f32[1, 256, 7, 7]" = torch.ops.aten.mul.Tensor(sub_29, unsqueeze_235);  sub_29 = unsqueeze_235 = None
        unsqueeze_236: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg187_1, -1);  arg187_1 = None
        unsqueeze_237: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_236, -1);  unsqueeze_236 = None
        mul_121: "f32[1, 256, 7, 7]" = torch.ops.aten.mul.Tensor(mul_120, unsqueeze_237);  mul_120 = unsqueeze_237 = None
        unsqueeze_238: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg188_1, -1);  arg188_1 = None
        unsqueeze_239: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_238, -1);  unsqueeze_238 = None
        add_85: "f32[1, 256, 7, 7]" = torch.ops.aten.add.Tensor(mul_121, unsqueeze_239);  mul_121 = unsqueeze_239 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:219 in forward, code: q = self.q(x).reshape(B, self.num_heads, -1, self.N).permute(0, 1, 3, 2)
        view_8: "f32[1, 8, 32, 49]" = torch.ops.aten.reshape.default(add_85, [1, 8, -1, 49]);  add_85 = None
        permute: "f32[1, 8, 49, 32]" = torch.ops.aten.permute.default(view_8, [0, 1, 3, 2]);  view_8 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:225 in forward, code: attn = (q @ k) * self.scale
        expand: "f32[1, 8, 49, 32]" = torch.ops.aten.expand.default(permute, [1, 8, 49, 32]);  permute = None
        view_11: "f32[8, 49, 32]" = torch.ops.aten.reshape.default(expand, [8, 49, 32]);  expand = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:106 in forward, code: x = self.conv(x)
        convolution_30: "f32[1, 256, 7, 7]" = torch.ops.aten.convolution.default(add_83, arg189_1, arg190_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg189_1 = arg190_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:107 in forward, code: x = self.bn(x)
        unsqueeze_240: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg191_1, -1);  arg191_1 = None
        unsqueeze_241: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_240, -1);  unsqueeze_240 = None
        sub_30: "f32[1, 256, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_30, unsqueeze_241);  convolution_30 = unsqueeze_241 = None
        add_86: "f32[256]" = torch.ops.aten.add.Tensor(arg192_1, 1e-05);  arg192_1 = None
        rsqrt_30: "f32[256]" = torch.ops.aten.rsqrt.default(add_86);  add_86 = None
        unsqueeze_242: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_30, -1);  rsqrt_30 = None
        unsqueeze_243: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_242, -1);  unsqueeze_242 = None
        mul_122: "f32[1, 256, 7, 7]" = torch.ops.aten.mul.Tensor(sub_30, unsqueeze_243);  sub_30 = unsqueeze_243 = None
        unsqueeze_244: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg193_1, -1);  arg193_1 = None
        unsqueeze_245: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_244, -1);  unsqueeze_244 = None
        mul_123: "f32[1, 256, 7, 7]" = torch.ops.aten.mul.Tensor(mul_122, unsqueeze_245);  mul_122 = unsqueeze_245 = None
        unsqueeze_246: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg194_1, -1);  arg194_1 = None
        unsqueeze_247: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_246, -1);  unsqueeze_246 = None
        add_87: "f32[1, 256, 7, 7]" = torch.ops.aten.add.Tensor(mul_123, unsqueeze_247);  mul_123 = unsqueeze_247 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:220 in forward, code: k = self.k(x).reshape(B, self.num_heads, -1, self.N).permute(0, 1, 2, 3)
        view_9: "f32[1, 8, 32, 49]" = torch.ops.aten.reshape.default(add_87, [1, 8, -1, 49]);  add_87 = None
        permute_1: "f32[1, 8, 32, 49]" = torch.ops.aten.permute.default(view_9, [0, 1, 2, 3]);  view_9 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:225 in forward, code: attn = (q @ k) * self.scale
        expand_1: "f32[1, 8, 32, 49]" = torch.ops.aten.expand.default(permute_1, [1, 8, 32, 49]);  permute_1 = None
        view_12: "f32[8, 32, 49]" = torch.ops.aten.reshape.default(expand_1, [8, 32, 49]);  expand_1 = None
        bmm: "f32[8, 49, 49]" = torch.ops.aten.bmm.default(view_11, view_12);  view_11 = view_12 = None
        view_13: "f32[1, 8, 49, 49]" = torch.ops.aten.reshape.default(bmm, [1, 8, 49, 49]);  bmm = None
        mul_128: "f32[1, 8, 49, 49]" = torch.ops.aten.mul.Tensor(view_13, 0.1767766952966369);  view_13 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:226 in forward, code: attn = attn + self.get_attention_biases(x.device)
        add_92: "f32[1, 8, 49, 49]" = torch.ops.aten.add.Tensor(mul_128, arg207_1);  mul_128 = arg207_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:227 in forward, code: attn = self.talking_head1(attn)
        convolution_33: "f32[1, 8, 49, 49]" = torch.ops.aten.convolution.default(add_92, arg208_1, arg209_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_92 = arg208_1 = arg209_1 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_4 = torch.ops.prims.prepare_softmax_online.default(convolution_33, -1)

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:228 in forward, code: attn = attn.softmax(dim=-1)
        getitem_8: "f32[1, 8, 49, 1]" = prepare_softmax_online_default_4[0]
        getitem_9: "f32[1, 8, 49, 1]" = prepare_softmax_online_default_4[1];  prepare_softmax_online_default_4 = None
        sub_tensor_4: "f32[1, 8, 49, 49]" = torch.ops.aten.sub.Tensor(convolution_33, getitem_8);  convolution_33 = getitem_8 = None
        exp_default_4: "f32[1, 8, 49, 49]" = torch.ops.aten.exp.default(sub_tensor_4);  sub_tensor_4 = None
        div: "f32[1, 8, 49, 49]" = torch.ops.aten.div.Tensor(exp_default_4, getitem_9);  exp_default_4 = getitem_9 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:229 in forward, code: attn = self.talking_head2(attn)
        convolution_34: "f32[1, 8, 49, 49]" = torch.ops.aten.convolution.default(div, arg210_1, arg211_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div = arg210_1 = arg211_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:231 in forward, code: x = (attn @ v).transpose(2, 3)
        expand_2: "f32[1, 8, 49, 49]" = torch.ops.aten.expand.default(convolution_34, [1, 8, 49, 49]);  convolution_34 = None
        view_14: "f32[8, 49, 49]" = torch.ops.aten.reshape.default(expand_2, [8, 49, 49]);  expand_2 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:106 in forward, code: x = self.conv(x)
        convolution_31: "f32[1, 1024, 7, 7]" = torch.ops.aten.convolution.default(add_83, arg195_1, arg196_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_83 = arg195_1 = arg196_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:107 in forward, code: x = self.bn(x)
        unsqueeze_248: "f32[1024, 1]" = torch.ops.aten.unsqueeze.default(arg197_1, -1);  arg197_1 = None
        unsqueeze_249: "f32[1024, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_248, -1);  unsqueeze_248 = None
        sub_31: "f32[1, 1024, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_31, unsqueeze_249);  convolution_31 = unsqueeze_249 = None
        add_88: "f32[1024]" = torch.ops.aten.add.Tensor(arg198_1, 1e-05);  arg198_1 = None
        rsqrt_31: "f32[1024]" = torch.ops.aten.rsqrt.default(add_88);  add_88 = None
        unsqueeze_250: "f32[1024, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_31, -1);  rsqrt_31 = None
        unsqueeze_251: "f32[1024, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_250, -1);  unsqueeze_250 = None
        mul_124: "f32[1, 1024, 7, 7]" = torch.ops.aten.mul.Tensor(sub_31, unsqueeze_251);  sub_31 = unsqueeze_251 = None
        unsqueeze_252: "f32[1024, 1]" = torch.ops.aten.unsqueeze.default(arg199_1, -1);  arg199_1 = None
        unsqueeze_253: "f32[1024, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_252, -1);  unsqueeze_252 = None
        mul_125: "f32[1, 1024, 7, 7]" = torch.ops.aten.mul.Tensor(mul_124, unsqueeze_253);  mul_124 = unsqueeze_253 = None
        unsqueeze_254: "f32[1024, 1]" = torch.ops.aten.unsqueeze.default(arg200_1, -1);  arg200_1 = None
        unsqueeze_255: "f32[1024, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_254, -1);  unsqueeze_254 = None
        add_89: "f32[1, 1024, 7, 7]" = torch.ops.aten.add.Tensor(mul_125, unsqueeze_255);  mul_125 = unsqueeze_255 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:223 in forward, code: v = v.reshape(B, self.num_heads, -1, self.N).permute(0, 1, 3, 2)
        view_10: "f32[1, 8, 128, 49]" = torch.ops.aten.reshape.default(add_89, [1, 8, -1, 49])
        permute_2: "f32[1, 8, 49, 128]" = torch.ops.aten.permute.default(view_10, [0, 1, 3, 2]);  view_10 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:231 in forward, code: x = (attn @ v).transpose(2, 3)
        expand_3: "f32[1, 8, 49, 128]" = torch.ops.aten.expand.default(permute_2, [1, 8, 49, 128]);  permute_2 = None
        view_15: "f32[8, 49, 128]" = torch.ops.aten.reshape.default(expand_3, [8, 49, 128]);  expand_3 = None
        bmm_1: "f32[8, 49, 128]" = torch.ops.aten.bmm.default(view_14, view_15);  view_14 = view_15 = None
        view_16: "f32[1, 8, 49, 128]" = torch.ops.aten.reshape.default(bmm_1, [1, 8, 49, 128]);  bmm_1 = None
        permute_3: "f32[1, 8, 128, 49]" = torch.ops.aten.permute.default(view_16, [0, 1, 3, 2]);  view_16 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:232 in forward, code: x = x.reshape(B, self.dh, self.resolution[0], self.resolution[1]) + v_local
        clone: "f32[1, 8, 128, 49]" = torch.ops.aten.clone.default(permute_3, memory_format = torch.contiguous_format);  permute_3 = None
        view_17: "f32[1, 1024, 7, 7]" = torch.ops.aten.reshape.default(clone, [1, 1024, 7, 7]);  clone = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:106 in forward, code: x = self.conv(x)
        convolution_32: "f32[1, 1024, 7, 7]" = torch.ops.aten.convolution.default(add_89, arg201_1, arg202_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 1024);  add_89 = arg201_1 = arg202_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:107 in forward, code: x = self.bn(x)
        unsqueeze_256: "f32[1024, 1]" = torch.ops.aten.unsqueeze.default(arg203_1, -1);  arg203_1 = None
        unsqueeze_257: "f32[1024, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_256, -1);  unsqueeze_256 = None
        sub_32: "f32[1, 1024, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_32, unsqueeze_257);  convolution_32 = unsqueeze_257 = None
        add_90: "f32[1024]" = torch.ops.aten.add.Tensor(arg204_1, 1e-05);  arg204_1 = None
        rsqrt_32: "f32[1024]" = torch.ops.aten.rsqrt.default(add_90);  add_90 = None
        unsqueeze_258: "f32[1024, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_32, -1);  rsqrt_32 = None
        unsqueeze_259: "f32[1024, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_258, -1);  unsqueeze_258 = None
        mul_126: "f32[1, 1024, 7, 7]" = torch.ops.aten.mul.Tensor(sub_32, unsqueeze_259);  sub_32 = unsqueeze_259 = None
        unsqueeze_260: "f32[1024, 1]" = torch.ops.aten.unsqueeze.default(arg205_1, -1);  arg205_1 = None
        unsqueeze_261: "f32[1024, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_260, -1);  unsqueeze_260 = None
        mul_127: "f32[1, 1024, 7, 7]" = torch.ops.aten.mul.Tensor(mul_126, unsqueeze_261);  mul_126 = unsqueeze_261 = None
        unsqueeze_262: "f32[1024, 1]" = torch.ops.aten.unsqueeze.default(arg206_1, -1);  arg206_1 = None
        unsqueeze_263: "f32[1024, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_262, -1);  unsqueeze_262 = None
        add_91: "f32[1, 1024, 7, 7]" = torch.ops.aten.add.Tensor(mul_127, unsqueeze_263);  mul_127 = unsqueeze_263 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:232 in forward, code: x = x.reshape(B, self.dh, self.resolution[0], self.resolution[1]) + v_local
        add_93: "f32[1, 1024, 7, 7]" = torch.ops.aten.add.Tensor(view_17, add_91);  view_17 = add_91 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:234 in forward, code: x = self.upsample(x)
        iota: "i64[14]" = torch.ops.prims.iota.default(14, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        convert_element_type_66: "f32[14]" = torch.ops.prims.convert_element_type.default(iota, torch.float32);  iota = None
        add_94: "f32[14]" = torch.ops.aten.add.Tensor(convert_element_type_66, 0.5);  convert_element_type_66 = None
        mul_129: "f32[14]" = torch.ops.aten.mul.Tensor(add_94, 0.5);  add_94 = None
        sub_34: "f32[14]" = torch.ops.aten.sub.Tensor(mul_129, 0.5);  mul_129 = None
        clamp_min: "f32[14]" = torch.ops.aten.clamp_min.default(sub_34, 0.0);  sub_34 = None
        view_18: "f32[14, 1]" = torch.ops.aten.reshape.default(clamp_min, [14, 1]);  clamp_min = None
        convert_element_type_67: "i64[14, 1]" = torch.ops.prims.convert_element_type.default(view_18, torch.int64)
        add_95: "i64[14, 1]" = torch.ops.aten.add.Tensor(convert_element_type_67, 1)
        clamp_max: "i64[14, 1]" = torch.ops.aten.clamp_max.default(add_95, 6);  add_95 = None
        iota_1: "i64[14]" = torch.ops.prims.iota.default(14, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        convert_element_type_68: "f32[14]" = torch.ops.prims.convert_element_type.default(iota_1, torch.float32);  iota_1 = None
        add_96: "f32[14]" = torch.ops.aten.add.Tensor(convert_element_type_68, 0.5);  convert_element_type_68 = None
        mul_130: "f32[14]" = torch.ops.aten.mul.Tensor(add_96, 0.5);  add_96 = None
        sub_35: "f32[14]" = torch.ops.aten.sub.Tensor(mul_130, 0.5);  mul_130 = None
        clamp_min_1: "f32[14]" = torch.ops.aten.clamp_min.default(sub_35, 0.0);  sub_35 = None
        convert_element_type_69: "i64[14]" = torch.ops.prims.convert_element_type.default(clamp_min_1, torch.int64)
        add_97: "i64[14]" = torch.ops.aten.add.Tensor(convert_element_type_69, 1)
        clamp_max_1: "i64[14]" = torch.ops.aten.clamp_max.default(add_97, 6);  add_97 = None
        _unsafe_index_3: "f32[1, 1024, 14, 14]" = torch.ops.aten._unsafe_index.Tensor(add_93, [None, None, clamp_max, clamp_max_1])
        _unsafe_index_2: "f32[1, 1024, 14, 14]" = torch.ops.aten._unsafe_index.Tensor(add_93, [None, None, clamp_max, convert_element_type_69]);  clamp_max = None
        sub_38: "f32[1, 1024, 14, 14]" = torch.ops.aten.sub.Tensor(_unsafe_index_3, _unsafe_index_2);  _unsafe_index_3 = None
        sub_36: "f32[14]" = torch.ops.aten.sub.Tensor(clamp_min_1, convert_element_type_69);  clamp_min_1 = None
        clamp_min_2: "f32[14]" = torch.ops.aten.clamp_min.default(sub_36, 0.0);  sub_36 = None
        clamp_max_2: "f32[14]" = torch.ops.aten.clamp_max.default(clamp_min_2, 1.0);  clamp_min_2 = None
        mul_132: "f32[1, 1024, 14, 14]" = torch.ops.aten.mul.Tensor(sub_38, clamp_max_2);  sub_38 = None
        add_99: "f32[1, 1024, 14, 14]" = torch.ops.aten.add.Tensor(_unsafe_index_2, mul_132);  _unsafe_index_2 = mul_132 = None
        _unsafe_index_1: "f32[1, 1024, 14, 14]" = torch.ops.aten._unsafe_index.Tensor(add_93, [None, None, convert_element_type_67, clamp_max_1]);  clamp_max_1 = None
        _unsafe_index: "f32[1, 1024, 14, 14]" = torch.ops.aten._unsafe_index.Tensor(add_93, [None, None, convert_element_type_67, convert_element_type_69]);  add_93 = convert_element_type_69 = None
        sub_37: "f32[1, 1024, 14, 14]" = torch.ops.aten.sub.Tensor(_unsafe_index_1, _unsafe_index);  _unsafe_index_1 = None
        mul_131: "f32[1, 1024, 14, 14]" = torch.ops.aten.mul.Tensor(sub_37, clamp_max_2);  sub_37 = clamp_max_2 = None
        add_98: "f32[1, 1024, 14, 14]" = torch.ops.aten.add.Tensor(_unsafe_index, mul_131);  _unsafe_index = mul_131 = None
        sub_40: "f32[1, 1024, 14, 14]" = torch.ops.aten.sub.Tensor(add_99, add_98);  add_99 = None
        sub_39: "f32[14, 1]" = torch.ops.aten.sub.Tensor(view_18, convert_element_type_67);  view_18 = convert_element_type_67 = None
        clamp_min_3: "f32[14, 1]" = torch.ops.aten.clamp_min.default(sub_39, 0.0);  sub_39 = None
        clamp_max_3: "f32[14, 1]" = torch.ops.aten.clamp_max.default(clamp_min_3, 1.0);  clamp_min_3 = None
        mul_133: "f32[1, 1024, 14, 14]" = torch.ops.aten.mul.Tensor(sub_40, clamp_max_3);  sub_40 = clamp_max_3 = None
        add_100: "f32[1, 1024, 14, 14]" = torch.ops.aten.add.Tensor(add_98, mul_133);  add_98 = mul_133 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_134: "f32[1, 1024, 14, 14]" = torch.ops.aten.mul.Tensor(add_100, 0.5)
        mul_135: "f32[1, 1024, 14, 14]" = torch.ops.aten.mul.Tensor(add_100, 0.7071067811865476);  add_100 = None
        erf_18: "f32[1, 1024, 14, 14]" = torch.ops.aten.erf.default(mul_135);  mul_135 = None
        add_101: "f32[1, 1024, 14, 14]" = torch.ops.aten.add.Tensor(erf_18, 1);  erf_18 = None
        mul_136: "f32[1, 1024, 14, 14]" = torch.ops.aten.mul.Tensor(mul_134, add_101);  mul_134 = add_101 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:106 in forward, code: x = self.conv(x)
        convolution_35: "f32[1, 96, 14, 14]" = torch.ops.aten.convolution.default(mul_136, arg212_1, arg213_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_136 = arg212_1 = arg213_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:107 in forward, code: x = self.bn(x)
        unsqueeze_264: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg214_1, -1);  arg214_1 = None
        unsqueeze_265: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_264, -1);  unsqueeze_264 = None
        sub_41: "f32[1, 96, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_35, unsqueeze_265);  convolution_35 = unsqueeze_265 = None
        add_102: "f32[96]" = torch.ops.aten.add.Tensor(arg215_1, 1e-05);  arg215_1 = None
        rsqrt_33: "f32[96]" = torch.ops.aten.rsqrt.default(add_102);  add_102 = None
        unsqueeze_266: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_33, -1);  rsqrt_33 = None
        unsqueeze_267: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_266, -1);  unsqueeze_266 = None
        mul_137: "f32[1, 96, 14, 14]" = torch.ops.aten.mul.Tensor(sub_41, unsqueeze_267);  sub_41 = unsqueeze_267 = None
        unsqueeze_268: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg216_1, -1);  arg216_1 = None
        unsqueeze_269: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_268, -1);  unsqueeze_268 = None
        mul_138: "f32[1, 96, 14, 14]" = torch.ops.aten.mul.Tensor(mul_137, unsqueeze_269);  mul_137 = unsqueeze_269 = None
        unsqueeze_270: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg217_1, -1);  arg217_1 = None
        unsqueeze_271: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_270, -1);  unsqueeze_270 = None
        add_103: "f32[1, 96, 14, 14]" = torch.ops.aten.add.Tensor(mul_138, unsqueeze_271);  mul_138 = unsqueeze_271 = None

        # File: /workspace/work/survey/deps/timm/layers/layer_scale.py:52 in forward, code: gamma = self.gamma.view(1, -1, 1, 1)
        view_20: "f32[1, 96, 1, 1]" = torch.ops.aten.reshape.default(arg218_1, [1, -1, 1, 1]);  arg218_1 = None

        # File: /workspace/work/survey/deps/timm/layers/layer_scale.py:53 in forward, code: return x.mul_(gamma) if self.inplace else x * gamma
        mul_139: "f32[1, 96, 14, 14]" = torch.ops.aten.mul.Tensor(add_103, view_20);  add_103 = view_20 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:540 in forward, code: x = x + self.drop_path1(self.ls1(self.token_mixer(x)))
        add_104: "f32[1, 96, 14, 14]" = torch.ops.aten.add.Tensor(add_81, mul_139);  add_81 = mul_139 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_36: "f32[1, 384, 14, 14]" = torch.ops.aten.convolution.default(add_104, arg219_1, arg220_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg219_1 = arg220_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_272: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg221_1, -1);  arg221_1 = None
        unsqueeze_273: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_272, -1);  unsqueeze_272 = None
        sub_42: "f32[1, 384, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_36, unsqueeze_273);  convolution_36 = unsqueeze_273 = None
        add_105: "f32[384]" = torch.ops.aten.add.Tensor(arg222_1, 1e-05);  arg222_1 = None
        rsqrt_34: "f32[384]" = torch.ops.aten.rsqrt.default(add_105);  add_105 = None
        unsqueeze_274: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_34, -1);  rsqrt_34 = None
        unsqueeze_275: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_274, -1);  unsqueeze_274 = None
        mul_140: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(sub_42, unsqueeze_275);  sub_42 = unsqueeze_275 = None
        unsqueeze_276: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg223_1, -1);  arg223_1 = None
        unsqueeze_277: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_276, -1);  unsqueeze_276 = None
        mul_141: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(mul_140, unsqueeze_277);  mul_140 = unsqueeze_277 = None
        unsqueeze_278: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg224_1, -1);  arg224_1 = None
        unsqueeze_279: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_278, -1);  unsqueeze_278 = None
        add_106: "f32[1, 384, 14, 14]" = torch.ops.aten.add.Tensor(mul_141, unsqueeze_279);  mul_141 = unsqueeze_279 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_142: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(add_106, 0.5)
        mul_143: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(add_106, 0.7071067811865476);  add_106 = None
        erf_19: "f32[1, 384, 14, 14]" = torch.ops.aten.erf.default(mul_143);  mul_143 = None
        add_107: "f32[1, 384, 14, 14]" = torch.ops.aten.add.Tensor(erf_19, 1);  erf_19 = None
        mul_144: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(mul_142, add_107);  mul_142 = add_107 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_37: "f32[1, 384, 14, 14]" = torch.ops.aten.convolution.default(mul_144, arg225_1, arg226_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 384);  mul_144 = arg225_1 = arg226_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_280: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg227_1, -1);  arg227_1 = None
        unsqueeze_281: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_280, -1);  unsqueeze_280 = None
        sub_43: "f32[1, 384, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_37, unsqueeze_281);  convolution_37 = unsqueeze_281 = None
        add_108: "f32[384]" = torch.ops.aten.add.Tensor(arg228_1, 1e-05);  arg228_1 = None
        rsqrt_35: "f32[384]" = torch.ops.aten.rsqrt.default(add_108);  add_108 = None
        unsqueeze_282: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_35, -1);  rsqrt_35 = None
        unsqueeze_283: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_282, -1);  unsqueeze_282 = None
        mul_145: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(sub_43, unsqueeze_283);  sub_43 = unsqueeze_283 = None
        unsqueeze_284: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg229_1, -1);  arg229_1 = None
        unsqueeze_285: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_284, -1);  unsqueeze_284 = None
        mul_146: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(mul_145, unsqueeze_285);  mul_145 = unsqueeze_285 = None
        unsqueeze_286: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg230_1, -1);  arg230_1 = None
        unsqueeze_287: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_286, -1);  unsqueeze_286 = None
        add_109: "f32[1, 384, 14, 14]" = torch.ops.aten.add.Tensor(mul_146, unsqueeze_287);  mul_146 = unsqueeze_287 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_147: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(add_109, 0.5)
        mul_148: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(add_109, 0.7071067811865476);  add_109 = None
        erf_20: "f32[1, 384, 14, 14]" = torch.ops.aten.erf.default(mul_148);  mul_148 = None
        add_110: "f32[1, 384, 14, 14]" = torch.ops.aten.add.Tensor(erf_20, 1);  erf_20 = None
        mul_149: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(mul_147, add_110);  mul_147 = add_110 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:106 in forward, code: x = self.conv(x)
        convolution_38: "f32[1, 96, 14, 14]" = torch.ops.aten.convolution.default(mul_149, arg231_1, arg232_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_149 = arg231_1 = arg232_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:107 in forward, code: x = self.bn(x)
        unsqueeze_288: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg233_1, -1);  arg233_1 = None
        unsqueeze_289: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_288, -1);  unsqueeze_288 = None
        sub_44: "f32[1, 96, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_38, unsqueeze_289);  convolution_38 = unsqueeze_289 = None
        add_111: "f32[96]" = torch.ops.aten.add.Tensor(arg234_1, 1e-05);  arg234_1 = None
        rsqrt_36: "f32[96]" = torch.ops.aten.rsqrt.default(add_111);  add_111 = None
        unsqueeze_290: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_36, -1);  rsqrt_36 = None
        unsqueeze_291: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_290, -1);  unsqueeze_290 = None
        mul_150: "f32[1, 96, 14, 14]" = torch.ops.aten.mul.Tensor(sub_44, unsqueeze_291);  sub_44 = unsqueeze_291 = None
        unsqueeze_292: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg235_1, -1);  arg235_1 = None
        unsqueeze_293: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_292, -1);  unsqueeze_292 = None
        mul_151: "f32[1, 96, 14, 14]" = torch.ops.aten.mul.Tensor(mul_150, unsqueeze_293);  mul_150 = unsqueeze_293 = None
        unsqueeze_294: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg236_1, -1);  arg236_1 = None
        unsqueeze_295: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_294, -1);  unsqueeze_294 = None
        add_112: "f32[1, 96, 14, 14]" = torch.ops.aten.add.Tensor(mul_151, unsqueeze_295);  mul_151 = unsqueeze_295 = None

        # File: /workspace/work/survey/deps/timm/layers/layer_scale.py:52 in forward, code: gamma = self.gamma.view(1, -1, 1, 1)
        view_21: "f32[1, 96, 1, 1]" = torch.ops.aten.reshape.default(arg237_1, [1, -1, 1, 1]);  arg237_1 = None

        # File: /workspace/work/survey/deps/timm/layers/layer_scale.py:53 in forward, code: return x.mul_(gamma) if self.inplace else x * gamma
        mul_152: "f32[1, 96, 14, 14]" = torch.ops.aten.mul.Tensor(add_112, view_21);  add_112 = view_21 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:541 in forward, code: x = x + self.drop_path2(self.ls2(self.mlp(x)))
        add_113: "f32[1, 96, 14, 14]" = torch.ops.aten.add.Tensor(add_104, mul_152);  add_104 = mul_152 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:106 in forward, code: x = self.conv(x)
        convolution_39: "f32[1, 96, 7, 7]" = torch.ops.aten.convolution.default(add_113, arg238_1, arg239_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 96);  arg238_1 = arg239_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:107 in forward, code: x = self.bn(x)
        unsqueeze_296: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg240_1, -1);  arg240_1 = None
        unsqueeze_297: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_296, -1);  unsqueeze_296 = None
        sub_45: "f32[1, 96, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_39, unsqueeze_297);  convolution_39 = unsqueeze_297 = None
        add_114: "f32[96]" = torch.ops.aten.add.Tensor(arg241_1, 1e-05);  arg241_1 = None
        rsqrt_37: "f32[96]" = torch.ops.aten.rsqrt.default(add_114);  add_114 = None
        unsqueeze_298: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_37, -1);  rsqrt_37 = None
        unsqueeze_299: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_298, -1);  unsqueeze_298 = None
        mul_153: "f32[1, 96, 7, 7]" = torch.ops.aten.mul.Tensor(sub_45, unsqueeze_299);  sub_45 = unsqueeze_299 = None
        unsqueeze_300: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg242_1, -1);  arg242_1 = None
        unsqueeze_301: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_300, -1);  unsqueeze_300 = None
        mul_154: "f32[1, 96, 7, 7]" = torch.ops.aten.mul.Tensor(mul_153, unsqueeze_301);  mul_153 = unsqueeze_301 = None
        unsqueeze_302: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg243_1, -1);  arg243_1 = None
        unsqueeze_303: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_302, -1);  unsqueeze_302 = None
        add_115: "f32[1, 96, 7, 7]" = torch.ops.aten.add.Tensor(mul_154, unsqueeze_303);  mul_154 = unsqueeze_303 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:106 in forward, code: x = self.conv(x)
        convolution_40: "f32[1, 256, 7, 7]" = torch.ops.aten.convolution.default(add_115, arg244_1, arg245_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg244_1 = arg245_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:107 in forward, code: x = self.bn(x)
        unsqueeze_304: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg246_1, -1);  arg246_1 = None
        unsqueeze_305: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_304, -1);  unsqueeze_304 = None
        sub_46: "f32[1, 256, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_40, unsqueeze_305);  convolution_40 = unsqueeze_305 = None
        add_116: "f32[256]" = torch.ops.aten.add.Tensor(arg247_1, 1e-05);  arg247_1 = None
        rsqrt_38: "f32[256]" = torch.ops.aten.rsqrt.default(add_116);  add_116 = None
        unsqueeze_306: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_38, -1);  rsqrt_38 = None
        unsqueeze_307: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_306, -1);  unsqueeze_306 = None
        mul_155: "f32[1, 256, 7, 7]" = torch.ops.aten.mul.Tensor(sub_46, unsqueeze_307);  sub_46 = unsqueeze_307 = None
        unsqueeze_308: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg248_1, -1);  arg248_1 = None
        unsqueeze_309: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_308, -1);  unsqueeze_308 = None
        mul_156: "f32[1, 256, 7, 7]" = torch.ops.aten.mul.Tensor(mul_155, unsqueeze_309);  mul_155 = unsqueeze_309 = None
        unsqueeze_310: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg249_1, -1);  arg249_1 = None
        unsqueeze_311: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_310, -1);  unsqueeze_310 = None
        add_117: "f32[1, 256, 7, 7]" = torch.ops.aten.add.Tensor(mul_156, unsqueeze_311);  mul_156 = unsqueeze_311 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:219 in forward, code: q = self.q(x).reshape(B, self.num_heads, -1, self.N).permute(0, 1, 3, 2)
        view_22: "f32[1, 8, 32, 49]" = torch.ops.aten.reshape.default(add_117, [1, 8, -1, 49]);  add_117 = None
        permute_4: "f32[1, 8, 49, 32]" = torch.ops.aten.permute.default(view_22, [0, 1, 3, 2]);  view_22 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:225 in forward, code: attn = (q @ k) * self.scale
        expand_4: "f32[1, 8, 49, 32]" = torch.ops.aten.expand.default(permute_4, [1, 8, 49, 32]);  permute_4 = None
        view_25: "f32[8, 49, 32]" = torch.ops.aten.reshape.default(expand_4, [8, 49, 32]);  expand_4 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:106 in forward, code: x = self.conv(x)
        convolution_41: "f32[1, 256, 7, 7]" = torch.ops.aten.convolution.default(add_115, arg250_1, arg251_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg250_1 = arg251_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:107 in forward, code: x = self.bn(x)
        unsqueeze_312: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg252_1, -1);  arg252_1 = None
        unsqueeze_313: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_312, -1);  unsqueeze_312 = None
        sub_47: "f32[1, 256, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_41, unsqueeze_313);  convolution_41 = unsqueeze_313 = None
        add_118: "f32[256]" = torch.ops.aten.add.Tensor(arg253_1, 1e-05);  arg253_1 = None
        rsqrt_39: "f32[256]" = torch.ops.aten.rsqrt.default(add_118);  add_118 = None
        unsqueeze_314: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_39, -1);  rsqrt_39 = None
        unsqueeze_315: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_314, -1);  unsqueeze_314 = None
        mul_157: "f32[1, 256, 7, 7]" = torch.ops.aten.mul.Tensor(sub_47, unsqueeze_315);  sub_47 = unsqueeze_315 = None
        unsqueeze_316: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg254_1, -1);  arg254_1 = None
        unsqueeze_317: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_316, -1);  unsqueeze_316 = None
        mul_158: "f32[1, 256, 7, 7]" = torch.ops.aten.mul.Tensor(mul_157, unsqueeze_317);  mul_157 = unsqueeze_317 = None
        unsqueeze_318: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg255_1, -1);  arg255_1 = None
        unsqueeze_319: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_318, -1);  unsqueeze_318 = None
        add_119: "f32[1, 256, 7, 7]" = torch.ops.aten.add.Tensor(mul_158, unsqueeze_319);  mul_158 = unsqueeze_319 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:220 in forward, code: k = self.k(x).reshape(B, self.num_heads, -1, self.N).permute(0, 1, 2, 3)
        view_23: "f32[1, 8, 32, 49]" = torch.ops.aten.reshape.default(add_119, [1, 8, -1, 49]);  add_119 = None
        permute_5: "f32[1, 8, 32, 49]" = torch.ops.aten.permute.default(view_23, [0, 1, 2, 3]);  view_23 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:225 in forward, code: attn = (q @ k) * self.scale
        expand_5: "f32[1, 8, 32, 49]" = torch.ops.aten.expand.default(permute_5, [1, 8, 32, 49]);  permute_5 = None
        view_26: "f32[8, 32, 49]" = torch.ops.aten.reshape.default(expand_5, [8, 32, 49]);  expand_5 = None
        bmm_2: "f32[8, 49, 49]" = torch.ops.aten.bmm.default(view_25, view_26);  view_25 = view_26 = None
        view_27: "f32[1, 8, 49, 49]" = torch.ops.aten.reshape.default(bmm_2, [1, 8, 49, 49]);  bmm_2 = None
        mul_163: "f32[1, 8, 49, 49]" = torch.ops.aten.mul.Tensor(view_27, 0.1767766952966369);  view_27 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:226 in forward, code: attn = attn + self.get_attention_biases(x.device)
        add_124: "f32[1, 8, 49, 49]" = torch.ops.aten.add.Tensor(mul_163, arg268_1);  mul_163 = arg268_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:227 in forward, code: attn = self.talking_head1(attn)
        convolution_44: "f32[1, 8, 49, 49]" = torch.ops.aten.convolution.default(add_124, arg269_1, arg270_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_124 = arg269_1 = arg270_1 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_3 = torch.ops.prims.prepare_softmax_online.default(convolution_44, -1)

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:228 in forward, code: attn = attn.softmax(dim=-1)
        getitem_6: "f32[1, 8, 49, 1]" = prepare_softmax_online_default_3[0]
        getitem_7: "f32[1, 8, 49, 1]" = prepare_softmax_online_default_3[1];  prepare_softmax_online_default_3 = None
        sub_tensor_3: "f32[1, 8, 49, 49]" = torch.ops.aten.sub.Tensor(convolution_44, getitem_6);  convolution_44 = getitem_6 = None
        exp_default_3: "f32[1, 8, 49, 49]" = torch.ops.aten.exp.default(sub_tensor_3);  sub_tensor_3 = None
        div_1: "f32[1, 8, 49, 49]" = torch.ops.aten.div.Tensor(exp_default_3, getitem_7);  exp_default_3 = getitem_7 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:229 in forward, code: attn = self.talking_head2(attn)
        convolution_45: "f32[1, 8, 49, 49]" = torch.ops.aten.convolution.default(div_1, arg271_1, arg272_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_1 = arg271_1 = arg272_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:231 in forward, code: x = (attn @ v).transpose(2, 3)
        expand_6: "f32[1, 8, 49, 49]" = torch.ops.aten.expand.default(convolution_45, [1, 8, 49, 49]);  convolution_45 = None
        view_28: "f32[8, 49, 49]" = torch.ops.aten.reshape.default(expand_6, [8, 49, 49]);  expand_6 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:106 in forward, code: x = self.conv(x)
        convolution_42: "f32[1, 1024, 7, 7]" = torch.ops.aten.convolution.default(add_115, arg256_1, arg257_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_115 = arg256_1 = arg257_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:107 in forward, code: x = self.bn(x)
        unsqueeze_320: "f32[1024, 1]" = torch.ops.aten.unsqueeze.default(arg258_1, -1);  arg258_1 = None
        unsqueeze_321: "f32[1024, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_320, -1);  unsqueeze_320 = None
        sub_48: "f32[1, 1024, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_42, unsqueeze_321);  convolution_42 = unsqueeze_321 = None
        add_120: "f32[1024]" = torch.ops.aten.add.Tensor(arg259_1, 1e-05);  arg259_1 = None
        rsqrt_40: "f32[1024]" = torch.ops.aten.rsqrt.default(add_120);  add_120 = None
        unsqueeze_322: "f32[1024, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_40, -1);  rsqrt_40 = None
        unsqueeze_323: "f32[1024, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_322, -1);  unsqueeze_322 = None
        mul_159: "f32[1, 1024, 7, 7]" = torch.ops.aten.mul.Tensor(sub_48, unsqueeze_323);  sub_48 = unsqueeze_323 = None
        unsqueeze_324: "f32[1024, 1]" = torch.ops.aten.unsqueeze.default(arg260_1, -1);  arg260_1 = None
        unsqueeze_325: "f32[1024, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_324, -1);  unsqueeze_324 = None
        mul_160: "f32[1, 1024, 7, 7]" = torch.ops.aten.mul.Tensor(mul_159, unsqueeze_325);  mul_159 = unsqueeze_325 = None
        unsqueeze_326: "f32[1024, 1]" = torch.ops.aten.unsqueeze.default(arg261_1, -1);  arg261_1 = None
        unsqueeze_327: "f32[1024, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_326, -1);  unsqueeze_326 = None
        add_121: "f32[1, 1024, 7, 7]" = torch.ops.aten.add.Tensor(mul_160, unsqueeze_327);  mul_160 = unsqueeze_327 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:223 in forward, code: v = v.reshape(B, self.num_heads, -1, self.N).permute(0, 1, 3, 2)
        view_24: "f32[1, 8, 128, 49]" = torch.ops.aten.reshape.default(add_121, [1, 8, -1, 49])
        permute_6: "f32[1, 8, 49, 128]" = torch.ops.aten.permute.default(view_24, [0, 1, 3, 2]);  view_24 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:231 in forward, code: x = (attn @ v).transpose(2, 3)
        expand_7: "f32[1, 8, 49, 128]" = torch.ops.aten.expand.default(permute_6, [1, 8, 49, 128]);  permute_6 = None
        view_29: "f32[8, 49, 128]" = torch.ops.aten.reshape.default(expand_7, [8, 49, 128]);  expand_7 = None
        bmm_3: "f32[8, 49, 128]" = torch.ops.aten.bmm.default(view_28, view_29);  view_28 = view_29 = None
        view_30: "f32[1, 8, 49, 128]" = torch.ops.aten.reshape.default(bmm_3, [1, 8, 49, 128]);  bmm_3 = None
        permute_7: "f32[1, 8, 128, 49]" = torch.ops.aten.permute.default(view_30, [0, 1, 3, 2]);  view_30 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:232 in forward, code: x = x.reshape(B, self.dh, self.resolution[0], self.resolution[1]) + v_local
        clone_1: "f32[1, 8, 128, 49]" = torch.ops.aten.clone.default(permute_7, memory_format = torch.contiguous_format);  permute_7 = None
        view_31: "f32[1, 1024, 7, 7]" = torch.ops.aten.reshape.default(clone_1, [1, 1024, 7, 7]);  clone_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:106 in forward, code: x = self.conv(x)
        convolution_43: "f32[1, 1024, 7, 7]" = torch.ops.aten.convolution.default(add_121, arg262_1, arg263_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 1024);  add_121 = arg262_1 = arg263_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:107 in forward, code: x = self.bn(x)
        unsqueeze_328: "f32[1024, 1]" = torch.ops.aten.unsqueeze.default(arg264_1, -1);  arg264_1 = None
        unsqueeze_329: "f32[1024, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_328, -1);  unsqueeze_328 = None
        sub_49: "f32[1, 1024, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_43, unsqueeze_329);  convolution_43 = unsqueeze_329 = None
        add_122: "f32[1024]" = torch.ops.aten.add.Tensor(arg265_1, 1e-05);  arg265_1 = None
        rsqrt_41: "f32[1024]" = torch.ops.aten.rsqrt.default(add_122);  add_122 = None
        unsqueeze_330: "f32[1024, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_41, -1);  rsqrt_41 = None
        unsqueeze_331: "f32[1024, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_330, -1);  unsqueeze_330 = None
        mul_161: "f32[1, 1024, 7, 7]" = torch.ops.aten.mul.Tensor(sub_49, unsqueeze_331);  sub_49 = unsqueeze_331 = None
        unsqueeze_332: "f32[1024, 1]" = torch.ops.aten.unsqueeze.default(arg266_1, -1);  arg266_1 = None
        unsqueeze_333: "f32[1024, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_332, -1);  unsqueeze_332 = None
        mul_162: "f32[1, 1024, 7, 7]" = torch.ops.aten.mul.Tensor(mul_161, unsqueeze_333);  mul_161 = unsqueeze_333 = None
        unsqueeze_334: "f32[1024, 1]" = torch.ops.aten.unsqueeze.default(arg267_1, -1);  arg267_1 = None
        unsqueeze_335: "f32[1024, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_334, -1);  unsqueeze_334 = None
        add_123: "f32[1, 1024, 7, 7]" = torch.ops.aten.add.Tensor(mul_162, unsqueeze_335);  mul_162 = unsqueeze_335 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:232 in forward, code: x = x.reshape(B, self.dh, self.resolution[0], self.resolution[1]) + v_local
        add_125: "f32[1, 1024, 7, 7]" = torch.ops.aten.add.Tensor(view_31, add_123);  view_31 = add_123 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:234 in forward, code: x = self.upsample(x)
        iota_2: "i64[14]" = torch.ops.prims.iota.default(14, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        convert_element_type_88: "f32[14]" = torch.ops.prims.convert_element_type.default(iota_2, torch.float32);  iota_2 = None
        add_126: "f32[14]" = torch.ops.aten.add.Tensor(convert_element_type_88, 0.5);  convert_element_type_88 = None
        mul_164: "f32[14]" = torch.ops.aten.mul.Tensor(add_126, 0.5);  add_126 = None
        sub_51: "f32[14]" = torch.ops.aten.sub.Tensor(mul_164, 0.5);  mul_164 = None
        clamp_min_4: "f32[14]" = torch.ops.aten.clamp_min.default(sub_51, 0.0);  sub_51 = None
        view_32: "f32[14, 1]" = torch.ops.aten.reshape.default(clamp_min_4, [14, 1]);  clamp_min_4 = None
        convert_element_type_89: "i64[14, 1]" = torch.ops.prims.convert_element_type.default(view_32, torch.int64)
        add_127: "i64[14, 1]" = torch.ops.aten.add.Tensor(convert_element_type_89, 1)
        clamp_max_4: "i64[14, 1]" = torch.ops.aten.clamp_max.default(add_127, 6);  add_127 = None
        iota_3: "i64[14]" = torch.ops.prims.iota.default(14, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        convert_element_type_90: "f32[14]" = torch.ops.prims.convert_element_type.default(iota_3, torch.float32);  iota_3 = None
        add_128: "f32[14]" = torch.ops.aten.add.Tensor(convert_element_type_90, 0.5);  convert_element_type_90 = None
        mul_165: "f32[14]" = torch.ops.aten.mul.Tensor(add_128, 0.5);  add_128 = None
        sub_52: "f32[14]" = torch.ops.aten.sub.Tensor(mul_165, 0.5);  mul_165 = None
        clamp_min_5: "f32[14]" = torch.ops.aten.clamp_min.default(sub_52, 0.0);  sub_52 = None
        convert_element_type_91: "i64[14]" = torch.ops.prims.convert_element_type.default(clamp_min_5, torch.int64)
        add_129: "i64[14]" = torch.ops.aten.add.Tensor(convert_element_type_91, 1)
        clamp_max_5: "i64[14]" = torch.ops.aten.clamp_max.default(add_129, 6);  add_129 = None
        _unsafe_index_7: "f32[1, 1024, 14, 14]" = torch.ops.aten._unsafe_index.Tensor(add_125, [None, None, clamp_max_4, clamp_max_5])
        _unsafe_index_6: "f32[1, 1024, 14, 14]" = torch.ops.aten._unsafe_index.Tensor(add_125, [None, None, clamp_max_4, convert_element_type_91]);  clamp_max_4 = None
        sub_55: "f32[1, 1024, 14, 14]" = torch.ops.aten.sub.Tensor(_unsafe_index_7, _unsafe_index_6);  _unsafe_index_7 = None
        sub_53: "f32[14]" = torch.ops.aten.sub.Tensor(clamp_min_5, convert_element_type_91);  clamp_min_5 = None
        clamp_min_6: "f32[14]" = torch.ops.aten.clamp_min.default(sub_53, 0.0);  sub_53 = None
        clamp_max_6: "f32[14]" = torch.ops.aten.clamp_max.default(clamp_min_6, 1.0);  clamp_min_6 = None
        mul_167: "f32[1, 1024, 14, 14]" = torch.ops.aten.mul.Tensor(sub_55, clamp_max_6);  sub_55 = None
        add_131: "f32[1, 1024, 14, 14]" = torch.ops.aten.add.Tensor(_unsafe_index_6, mul_167);  _unsafe_index_6 = mul_167 = None
        _unsafe_index_5: "f32[1, 1024, 14, 14]" = torch.ops.aten._unsafe_index.Tensor(add_125, [None, None, convert_element_type_89, clamp_max_5]);  clamp_max_5 = None
        _unsafe_index_4: "f32[1, 1024, 14, 14]" = torch.ops.aten._unsafe_index.Tensor(add_125, [None, None, convert_element_type_89, convert_element_type_91]);  add_125 = convert_element_type_91 = None
        sub_54: "f32[1, 1024, 14, 14]" = torch.ops.aten.sub.Tensor(_unsafe_index_5, _unsafe_index_4);  _unsafe_index_5 = None
        mul_166: "f32[1, 1024, 14, 14]" = torch.ops.aten.mul.Tensor(sub_54, clamp_max_6);  sub_54 = clamp_max_6 = None
        add_130: "f32[1, 1024, 14, 14]" = torch.ops.aten.add.Tensor(_unsafe_index_4, mul_166);  _unsafe_index_4 = mul_166 = None
        sub_57: "f32[1, 1024, 14, 14]" = torch.ops.aten.sub.Tensor(add_131, add_130);  add_131 = None
        sub_56: "f32[14, 1]" = torch.ops.aten.sub.Tensor(view_32, convert_element_type_89);  view_32 = convert_element_type_89 = None
        clamp_min_7: "f32[14, 1]" = torch.ops.aten.clamp_min.default(sub_56, 0.0);  sub_56 = None
        clamp_max_7: "f32[14, 1]" = torch.ops.aten.clamp_max.default(clamp_min_7, 1.0);  clamp_min_7 = None
        mul_168: "f32[1, 1024, 14, 14]" = torch.ops.aten.mul.Tensor(sub_57, clamp_max_7);  sub_57 = clamp_max_7 = None
        add_132: "f32[1, 1024, 14, 14]" = torch.ops.aten.add.Tensor(add_130, mul_168);  add_130 = mul_168 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_169: "f32[1, 1024, 14, 14]" = torch.ops.aten.mul.Tensor(add_132, 0.5)
        mul_170: "f32[1, 1024, 14, 14]" = torch.ops.aten.mul.Tensor(add_132, 0.7071067811865476);  add_132 = None
        erf_21: "f32[1, 1024, 14, 14]" = torch.ops.aten.erf.default(mul_170);  mul_170 = None
        add_133: "f32[1, 1024, 14, 14]" = torch.ops.aten.add.Tensor(erf_21, 1);  erf_21 = None
        mul_171: "f32[1, 1024, 14, 14]" = torch.ops.aten.mul.Tensor(mul_169, add_133);  mul_169 = add_133 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:106 in forward, code: x = self.conv(x)
        convolution_46: "f32[1, 96, 14, 14]" = torch.ops.aten.convolution.default(mul_171, arg273_1, arg274_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_171 = arg273_1 = arg274_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:107 in forward, code: x = self.bn(x)
        unsqueeze_336: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg275_1, -1);  arg275_1 = None
        unsqueeze_337: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_336, -1);  unsqueeze_336 = None
        sub_58: "f32[1, 96, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_46, unsqueeze_337);  convolution_46 = unsqueeze_337 = None
        add_134: "f32[96]" = torch.ops.aten.add.Tensor(arg276_1, 1e-05);  arg276_1 = None
        rsqrt_42: "f32[96]" = torch.ops.aten.rsqrt.default(add_134);  add_134 = None
        unsqueeze_338: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_42, -1);  rsqrt_42 = None
        unsqueeze_339: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_338, -1);  unsqueeze_338 = None
        mul_172: "f32[1, 96, 14, 14]" = torch.ops.aten.mul.Tensor(sub_58, unsqueeze_339);  sub_58 = unsqueeze_339 = None
        unsqueeze_340: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg277_1, -1);  arg277_1 = None
        unsqueeze_341: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_340, -1);  unsqueeze_340 = None
        mul_173: "f32[1, 96, 14, 14]" = torch.ops.aten.mul.Tensor(mul_172, unsqueeze_341);  mul_172 = unsqueeze_341 = None
        unsqueeze_342: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg278_1, -1);  arg278_1 = None
        unsqueeze_343: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_342, -1);  unsqueeze_342 = None
        add_135: "f32[1, 96, 14, 14]" = torch.ops.aten.add.Tensor(mul_173, unsqueeze_343);  mul_173 = unsqueeze_343 = None

        # File: /workspace/work/survey/deps/timm/layers/layer_scale.py:52 in forward, code: gamma = self.gamma.view(1, -1, 1, 1)
        view_34: "f32[1, 96, 1, 1]" = torch.ops.aten.reshape.default(arg279_1, [1, -1, 1, 1]);  arg279_1 = None

        # File: /workspace/work/survey/deps/timm/layers/layer_scale.py:53 in forward, code: return x.mul_(gamma) if self.inplace else x * gamma
        mul_174: "f32[1, 96, 14, 14]" = torch.ops.aten.mul.Tensor(add_135, view_34);  add_135 = view_34 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:540 in forward, code: x = x + self.drop_path1(self.ls1(self.token_mixer(x)))
        add_136: "f32[1, 96, 14, 14]" = torch.ops.aten.add.Tensor(add_113, mul_174);  add_113 = mul_174 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_47: "f32[1, 384, 14, 14]" = torch.ops.aten.convolution.default(add_136, arg280_1, arg281_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg280_1 = arg281_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_344: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg282_1, -1);  arg282_1 = None
        unsqueeze_345: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_344, -1);  unsqueeze_344 = None
        sub_59: "f32[1, 384, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_47, unsqueeze_345);  convolution_47 = unsqueeze_345 = None
        add_137: "f32[384]" = torch.ops.aten.add.Tensor(arg283_1, 1e-05);  arg283_1 = None
        rsqrt_43: "f32[384]" = torch.ops.aten.rsqrt.default(add_137);  add_137 = None
        unsqueeze_346: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_43, -1);  rsqrt_43 = None
        unsqueeze_347: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_346, -1);  unsqueeze_346 = None
        mul_175: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(sub_59, unsqueeze_347);  sub_59 = unsqueeze_347 = None
        unsqueeze_348: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg284_1, -1);  arg284_1 = None
        unsqueeze_349: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_348, -1);  unsqueeze_348 = None
        mul_176: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(mul_175, unsqueeze_349);  mul_175 = unsqueeze_349 = None
        unsqueeze_350: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg285_1, -1);  arg285_1 = None
        unsqueeze_351: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_350, -1);  unsqueeze_350 = None
        add_138: "f32[1, 384, 14, 14]" = torch.ops.aten.add.Tensor(mul_176, unsqueeze_351);  mul_176 = unsqueeze_351 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_177: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(add_138, 0.5)
        mul_178: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(add_138, 0.7071067811865476);  add_138 = None
        erf_22: "f32[1, 384, 14, 14]" = torch.ops.aten.erf.default(mul_178);  mul_178 = None
        add_139: "f32[1, 384, 14, 14]" = torch.ops.aten.add.Tensor(erf_22, 1);  erf_22 = None
        mul_179: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(mul_177, add_139);  mul_177 = add_139 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_48: "f32[1, 384, 14, 14]" = torch.ops.aten.convolution.default(mul_179, arg286_1, arg287_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 384);  mul_179 = arg286_1 = arg287_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_352: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg288_1, -1);  arg288_1 = None
        unsqueeze_353: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_352, -1);  unsqueeze_352 = None
        sub_60: "f32[1, 384, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_48, unsqueeze_353);  convolution_48 = unsqueeze_353 = None
        add_140: "f32[384]" = torch.ops.aten.add.Tensor(arg289_1, 1e-05);  arg289_1 = None
        rsqrt_44: "f32[384]" = torch.ops.aten.rsqrt.default(add_140);  add_140 = None
        unsqueeze_354: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_44, -1);  rsqrt_44 = None
        unsqueeze_355: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_354, -1);  unsqueeze_354 = None
        mul_180: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(sub_60, unsqueeze_355);  sub_60 = unsqueeze_355 = None
        unsqueeze_356: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg290_1, -1);  arg290_1 = None
        unsqueeze_357: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_356, -1);  unsqueeze_356 = None
        mul_181: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(mul_180, unsqueeze_357);  mul_180 = unsqueeze_357 = None
        unsqueeze_358: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg291_1, -1);  arg291_1 = None
        unsqueeze_359: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_358, -1);  unsqueeze_358 = None
        add_141: "f32[1, 384, 14, 14]" = torch.ops.aten.add.Tensor(mul_181, unsqueeze_359);  mul_181 = unsqueeze_359 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_182: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(add_141, 0.5)
        mul_183: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(add_141, 0.7071067811865476);  add_141 = None
        erf_23: "f32[1, 384, 14, 14]" = torch.ops.aten.erf.default(mul_183);  mul_183 = None
        add_142: "f32[1, 384, 14, 14]" = torch.ops.aten.add.Tensor(erf_23, 1);  erf_23 = None
        mul_184: "f32[1, 384, 14, 14]" = torch.ops.aten.mul.Tensor(mul_182, add_142);  mul_182 = add_142 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:106 in forward, code: x = self.conv(x)
        convolution_49: "f32[1, 96, 14, 14]" = torch.ops.aten.convolution.default(mul_184, arg292_1, arg293_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_184 = arg292_1 = arg293_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:107 in forward, code: x = self.bn(x)
        unsqueeze_360: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg294_1, -1);  arg294_1 = None
        unsqueeze_361: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_360, -1);  unsqueeze_360 = None
        sub_61: "f32[1, 96, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_49, unsqueeze_361);  convolution_49 = unsqueeze_361 = None
        add_143: "f32[96]" = torch.ops.aten.add.Tensor(arg295_1, 1e-05);  arg295_1 = None
        rsqrt_45: "f32[96]" = torch.ops.aten.rsqrt.default(add_143);  add_143 = None
        unsqueeze_362: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_45, -1);  rsqrt_45 = None
        unsqueeze_363: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_362, -1);  unsqueeze_362 = None
        mul_185: "f32[1, 96, 14, 14]" = torch.ops.aten.mul.Tensor(sub_61, unsqueeze_363);  sub_61 = unsqueeze_363 = None
        unsqueeze_364: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg296_1, -1);  arg296_1 = None
        unsqueeze_365: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_364, -1);  unsqueeze_364 = None
        mul_186: "f32[1, 96, 14, 14]" = torch.ops.aten.mul.Tensor(mul_185, unsqueeze_365);  mul_185 = unsqueeze_365 = None
        unsqueeze_366: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg297_1, -1);  arg297_1 = None
        unsqueeze_367: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_366, -1);  unsqueeze_366 = None
        add_144: "f32[1, 96, 14, 14]" = torch.ops.aten.add.Tensor(mul_186, unsqueeze_367);  mul_186 = unsqueeze_367 = None

        # File: /workspace/work/survey/deps/timm/layers/layer_scale.py:52 in forward, code: gamma = self.gamma.view(1, -1, 1, 1)
        view_35: "f32[1, 96, 1, 1]" = torch.ops.aten.reshape.default(arg298_1, [1, -1, 1, 1]);  arg298_1 = None

        # File: /workspace/work/survey/deps/timm/layers/layer_scale.py:53 in forward, code: return x.mul_(gamma) if self.inplace else x * gamma
        mul_187: "f32[1, 96, 14, 14]" = torch.ops.aten.mul.Tensor(add_144, view_35);  add_144 = view_35 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:541 in forward, code: x = x + self.drop_path2(self.ls2(self.mlp(x)))
        add_145: "f32[1, 96, 14, 14]" = torch.ops.aten.add.Tensor(add_136, mul_187);  add_136 = mul_187 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:256 in forward, code: local_q = self.local(x)
        convolution_51: "f32[1, 96, 7, 7]" = torch.ops.aten.convolution.default(add_145, arg305_1, arg306_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 96);  arg305_1 = arg306_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:257 in forward, code: pool_q = self.pool(x)
        avg_pool2d: "f32[1, 96, 7, 7]" = torch.ops.aten.avg_pool2d.default(add_145, [1, 1], [2, 2])

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:258 in forward, code: q = local_q + pool_q
        add_148: "f32[1, 96, 7, 7]" = torch.ops.aten.add.Tensor(convolution_51, avg_pool2d);  convolution_51 = avg_pool2d = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:106 in forward, code: x = self.conv(x)
        convolution_52: "f32[1, 128, 7, 7]" = torch.ops.aten.convolution.default(add_148, arg307_1, arg308_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_148 = arg307_1 = arg308_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:107 in forward, code: x = self.bn(x)
        unsqueeze_376: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg309_1, -1);  arg309_1 = None
        unsqueeze_377: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_376, -1);  unsqueeze_376 = None
        sub_63: "f32[1, 128, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_52, unsqueeze_377);  convolution_52 = unsqueeze_377 = None
        add_149: "f32[128]" = torch.ops.aten.add.Tensor(arg310_1, 1e-05);  arg310_1 = None
        rsqrt_47: "f32[128]" = torch.ops.aten.rsqrt.default(add_149);  add_149 = None
        unsqueeze_378: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_47, -1);  rsqrt_47 = None
        unsqueeze_379: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_378, -1);  unsqueeze_378 = None
        mul_190: "f32[1, 128, 7, 7]" = torch.ops.aten.mul.Tensor(sub_63, unsqueeze_379);  sub_63 = unsqueeze_379 = None
        unsqueeze_380: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg311_1, -1);  arg311_1 = None
        unsqueeze_381: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_380, -1);  unsqueeze_380 = None
        mul_191: "f32[1, 128, 7, 7]" = torch.ops.aten.mul.Tensor(mul_190, unsqueeze_381);  mul_190 = unsqueeze_381 = None
        unsqueeze_382: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg312_1, -1);  arg312_1 = None
        unsqueeze_383: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_382, -1);  unsqueeze_382 = None
        add_150: "f32[1, 128, 7, 7]" = torch.ops.aten.add.Tensor(mul_191, unsqueeze_383);  mul_191 = unsqueeze_383 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:366 in forward, code: q = self.q(x).reshape(B, self.num_heads, -1, self.N2).permute(0, 1, 3, 2)
        view_36: "f32[1, 8, 16, 49]" = torch.ops.aten.reshape.default(add_150, [1, 8, -1, 49]);  add_150 = None
        permute_8: "f32[1, 8, 49, 16]" = torch.ops.aten.permute.default(view_36, [0, 1, 3, 2]);  view_36 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:372 in forward, code: attn = (q @ k) * self.scale
        expand_8: "f32[1, 8, 49, 16]" = torch.ops.aten.expand.default(permute_8, [1, 8, 49, 16]);  permute_8 = None
        view_39: "f32[8, 49, 16]" = torch.ops.aten.reshape.default(expand_8, [8, 49, 16]);  expand_8 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:106 in forward, code: x = self.conv(x)
        convolution_53: "f32[1, 128, 14, 14]" = torch.ops.aten.convolution.default(add_145, arg313_1, arg314_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg313_1 = arg314_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:107 in forward, code: x = self.bn(x)
        unsqueeze_384: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg315_1, -1);  arg315_1 = None
        unsqueeze_385: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_384, -1);  unsqueeze_384 = None
        sub_64: "f32[1, 128, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_53, unsqueeze_385);  convolution_53 = unsqueeze_385 = None
        add_151: "f32[128]" = torch.ops.aten.add.Tensor(arg316_1, 1e-05);  arg316_1 = None
        rsqrt_48: "f32[128]" = torch.ops.aten.rsqrt.default(add_151);  add_151 = None
        unsqueeze_386: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_48, -1);  rsqrt_48 = None
        unsqueeze_387: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_386, -1);  unsqueeze_386 = None
        mul_192: "f32[1, 128, 14, 14]" = torch.ops.aten.mul.Tensor(sub_64, unsqueeze_387);  sub_64 = unsqueeze_387 = None
        unsqueeze_388: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg317_1, -1);  arg317_1 = None
        unsqueeze_389: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_388, -1);  unsqueeze_388 = None
        mul_193: "f32[1, 128, 14, 14]" = torch.ops.aten.mul.Tensor(mul_192, unsqueeze_389);  mul_192 = unsqueeze_389 = None
        unsqueeze_390: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg318_1, -1);  arg318_1 = None
        unsqueeze_391: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_390, -1);  unsqueeze_390 = None
        add_152: "f32[1, 128, 14, 14]" = torch.ops.aten.add.Tensor(mul_193, unsqueeze_391);  mul_193 = unsqueeze_391 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:367 in forward, code: k = self.k(x).reshape(B, self.num_heads, -1, self.N).permute(0, 1, 2, 3)
        view_37: "f32[1, 8, 16, 196]" = torch.ops.aten.reshape.default(add_152, [1, 8, -1, 196]);  add_152 = None
        permute_9: "f32[1, 8, 16, 196]" = torch.ops.aten.permute.default(view_37, [0, 1, 2, 3]);  view_37 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:372 in forward, code: attn = (q @ k) * self.scale
        expand_9: "f32[1, 8, 16, 196]" = torch.ops.aten.expand.default(permute_9, [1, 8, 16, 196]);  permute_9 = None
        view_40: "f32[8, 16, 196]" = torch.ops.aten.reshape.default(expand_9, [8, 16, 196]);  expand_9 = None
        bmm_4: "f32[8, 49, 196]" = torch.ops.aten.bmm.default(view_39, view_40);  view_39 = view_40 = None
        view_41: "f32[1, 8, 49, 196]" = torch.ops.aten.reshape.default(bmm_4, [1, 8, 49, 196]);  bmm_4 = None
        mul_198: "f32[1, 8, 49, 196]" = torch.ops.aten.mul.Tensor(view_41, 0.25);  view_41 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:373 in forward, code: attn = attn + self.get_attention_biases(x.device)
        add_157: "f32[1, 8, 49, 196]" = torch.ops.aten.add.Tensor(mul_198, arg331_1);  mul_198 = arg331_1 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_2 = torch.ops.prims.prepare_softmax_online.default(add_157, -1)

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:374 in forward, code: attn = attn.softmax(dim=-1)
        getitem_4: "f32[1, 8, 49, 1]" = prepare_softmax_online_default_2[0]
        getitem_5: "f32[1, 8, 49, 1]" = prepare_softmax_online_default_2[1];  prepare_softmax_online_default_2 = None
        sub_tensor_2: "f32[1, 8, 49, 196]" = torch.ops.aten.sub.Tensor(add_157, getitem_4);  add_157 = getitem_4 = None
        exp_default_2: "f32[1, 8, 49, 196]" = torch.ops.aten.exp.default(sub_tensor_2);  sub_tensor_2 = None
        div_2: "f32[1, 8, 49, 196]" = torch.ops.aten.div.Tensor(exp_default_2, getitem_5);  exp_default_2 = getitem_5 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:376 in forward, code: x = (attn @ v).transpose(2, 3)
        expand_10: "f32[1, 8, 49, 196]" = torch.ops.aten.expand.default(div_2, [1, 8, 49, 196]);  div_2 = None
        view_42: "f32[8, 49, 196]" = torch.ops.aten.reshape.default(expand_10, [8, 49, 196]);  expand_10 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:106 in forward, code: x = self.conv(x)
        convolution_54: "f32[1, 512, 14, 14]" = torch.ops.aten.convolution.default(add_145, arg319_1, arg320_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg319_1 = arg320_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:107 in forward, code: x = self.bn(x)
        unsqueeze_392: "f32[512, 1]" = torch.ops.aten.unsqueeze.default(arg321_1, -1);  arg321_1 = None
        unsqueeze_393: "f32[512, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_392, -1);  unsqueeze_392 = None
        sub_65: "f32[1, 512, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_54, unsqueeze_393);  convolution_54 = unsqueeze_393 = None
        add_153: "f32[512]" = torch.ops.aten.add.Tensor(arg322_1, 1e-05);  arg322_1 = None
        rsqrt_49: "f32[512]" = torch.ops.aten.rsqrt.default(add_153);  add_153 = None
        unsqueeze_394: "f32[512, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_49, -1);  rsqrt_49 = None
        unsqueeze_395: "f32[512, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_394, -1);  unsqueeze_394 = None
        mul_194: "f32[1, 512, 14, 14]" = torch.ops.aten.mul.Tensor(sub_65, unsqueeze_395);  sub_65 = unsqueeze_395 = None
        unsqueeze_396: "f32[512, 1]" = torch.ops.aten.unsqueeze.default(arg323_1, -1);  arg323_1 = None
        unsqueeze_397: "f32[512, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_396, -1);  unsqueeze_396 = None
        mul_195: "f32[1, 512, 14, 14]" = torch.ops.aten.mul.Tensor(mul_194, unsqueeze_397);  mul_194 = unsqueeze_397 = None
        unsqueeze_398: "f32[512, 1]" = torch.ops.aten.unsqueeze.default(arg324_1, -1);  arg324_1 = None
        unsqueeze_399: "f32[512, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_398, -1);  unsqueeze_398 = None
        add_154: "f32[1, 512, 14, 14]" = torch.ops.aten.add.Tensor(mul_195, unsqueeze_399);  mul_195 = unsqueeze_399 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:370 in forward, code: v = v.reshape(B, self.num_heads, -1, self.N).permute(0, 1, 3, 2)
        view_38: "f32[1, 8, 64, 196]" = torch.ops.aten.reshape.default(add_154, [1, 8, -1, 196])
        permute_10: "f32[1, 8, 196, 64]" = torch.ops.aten.permute.default(view_38, [0, 1, 3, 2]);  view_38 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:376 in forward, code: x = (attn @ v).transpose(2, 3)
        expand_11: "f32[1, 8, 196, 64]" = torch.ops.aten.expand.default(permute_10, [1, 8, 196, 64]);  permute_10 = None
        view_43: "f32[8, 196, 64]" = torch.ops.aten.reshape.default(expand_11, [8, 196, 64]);  expand_11 = None
        bmm_5: "f32[8, 49, 64]" = torch.ops.aten.bmm.default(view_42, view_43);  view_42 = view_43 = None
        view_44: "f32[1, 8, 49, 64]" = torch.ops.aten.reshape.default(bmm_5, [1, 8, 49, 64]);  bmm_5 = None
        permute_11: "f32[1, 8, 64, 49]" = torch.ops.aten.permute.default(view_44, [0, 1, 3, 2]);  view_44 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:377 in forward, code: x = x.reshape(B, self.dh, self.resolution2[0], self.resolution2[1]) + v_local
        clone_2: "f32[1, 8, 64, 49]" = torch.ops.aten.clone.default(permute_11, memory_format = torch.contiguous_format);  permute_11 = None
        view_45: "f32[1, 512, 7, 7]" = torch.ops.aten.reshape.default(clone_2, [1, 512, 7, 7]);  clone_2 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:106 in forward, code: x = self.conv(x)
        convolution_55: "f32[1, 512, 7, 7]" = torch.ops.aten.convolution.default(add_154, arg325_1, arg326_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 512);  add_154 = arg325_1 = arg326_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:107 in forward, code: x = self.bn(x)
        unsqueeze_400: "f32[512, 1]" = torch.ops.aten.unsqueeze.default(arg327_1, -1);  arg327_1 = None
        unsqueeze_401: "f32[512, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_400, -1);  unsqueeze_400 = None
        sub_66: "f32[1, 512, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_55, unsqueeze_401);  convolution_55 = unsqueeze_401 = None
        add_155: "f32[512]" = torch.ops.aten.add.Tensor(arg328_1, 1e-05);  arg328_1 = None
        rsqrt_50: "f32[512]" = torch.ops.aten.rsqrt.default(add_155);  add_155 = None
        unsqueeze_402: "f32[512, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_50, -1);  rsqrt_50 = None
        unsqueeze_403: "f32[512, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_402, -1);  unsqueeze_402 = None
        mul_196: "f32[1, 512, 7, 7]" = torch.ops.aten.mul.Tensor(sub_66, unsqueeze_403);  sub_66 = unsqueeze_403 = None
        unsqueeze_404: "f32[512, 1]" = torch.ops.aten.unsqueeze.default(arg329_1, -1);  arg329_1 = None
        unsqueeze_405: "f32[512, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_404, -1);  unsqueeze_404 = None
        mul_197: "f32[1, 512, 7, 7]" = torch.ops.aten.mul.Tensor(mul_196, unsqueeze_405);  mul_196 = unsqueeze_405 = None
        unsqueeze_406: "f32[512, 1]" = torch.ops.aten.unsqueeze.default(arg330_1, -1);  arg330_1 = None
        unsqueeze_407: "f32[512, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_406, -1);  unsqueeze_406 = None
        add_156: "f32[1, 512, 7, 7]" = torch.ops.aten.add.Tensor(mul_197, unsqueeze_407);  mul_197 = unsqueeze_407 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:377 in forward, code: x = x.reshape(B, self.dh, self.resolution2[0], self.resolution2[1]) + v_local
        add_158: "f32[1, 512, 7, 7]" = torch.ops.aten.add.Tensor(view_45, add_156);  view_45 = add_156 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_199: "f32[1, 512, 7, 7]" = torch.ops.aten.mul.Tensor(add_158, 0.5)
        mul_200: "f32[1, 512, 7, 7]" = torch.ops.aten.mul.Tensor(add_158, 0.7071067811865476);  add_158 = None
        erf_24: "f32[1, 512, 7, 7]" = torch.ops.aten.erf.default(mul_200);  mul_200 = None
        add_159: "f32[1, 512, 7, 7]" = torch.ops.aten.add.Tensor(erf_24, 1);  erf_24 = None
        mul_201: "f32[1, 512, 7, 7]" = torch.ops.aten.mul.Tensor(mul_199, add_159);  mul_199 = add_159 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:106 in forward, code: x = self.conv(x)
        convolution_56: "f32[1, 176, 7, 7]" = torch.ops.aten.convolution.default(mul_201, arg332_1, arg333_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_201 = arg332_1 = arg333_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:107 in forward, code: x = self.bn(x)
        unsqueeze_408: "f32[176, 1]" = torch.ops.aten.unsqueeze.default(arg334_1, -1);  arg334_1 = None
        unsqueeze_409: "f32[176, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_408, -1);  unsqueeze_408 = None
        sub_68: "f32[1, 176, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_56, unsqueeze_409);  convolution_56 = unsqueeze_409 = None
        add_160: "f32[176]" = torch.ops.aten.add.Tensor(arg335_1, 1e-05);  arg335_1 = None
        rsqrt_51: "f32[176]" = torch.ops.aten.rsqrt.default(add_160);  add_160 = None
        unsqueeze_410: "f32[176, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_51, -1);  rsqrt_51 = None
        unsqueeze_411: "f32[176, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_410, -1);  unsqueeze_410 = None
        mul_202: "f32[1, 176, 7, 7]" = torch.ops.aten.mul.Tensor(sub_68, unsqueeze_411);  sub_68 = unsqueeze_411 = None
        unsqueeze_412: "f32[176, 1]" = torch.ops.aten.unsqueeze.default(arg336_1, -1);  arg336_1 = None
        unsqueeze_413: "f32[176, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_412, -1);  unsqueeze_412 = None
        mul_203: "f32[1, 176, 7, 7]" = torch.ops.aten.mul.Tensor(mul_202, unsqueeze_413);  mul_202 = unsqueeze_413 = None
        unsqueeze_414: "f32[176, 1]" = torch.ops.aten.unsqueeze.default(arg337_1, -1);  arg337_1 = None
        unsqueeze_415: "f32[176, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_414, -1);  unsqueeze_414 = None
        add_161: "f32[1, 176, 7, 7]" = torch.ops.aten.add.Tensor(mul_203, unsqueeze_415);  mul_203 = unsqueeze_415 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:106 in forward, code: x = self.conv(x)
        convolution_50: "f32[1, 176, 7, 7]" = torch.ops.aten.convolution.default(add_145, arg299_1, arg300_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 1);  add_145 = arg299_1 = arg300_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:107 in forward, code: x = self.bn(x)
        unsqueeze_368: "f32[176, 1]" = torch.ops.aten.unsqueeze.default(arg301_1, -1);  arg301_1 = None
        unsqueeze_369: "f32[176, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_368, -1);  unsqueeze_368 = None
        sub_62: "f32[1, 176, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_50, unsqueeze_369);  convolution_50 = unsqueeze_369 = None
        add_146: "f32[176]" = torch.ops.aten.add.Tensor(arg302_1, 1e-05);  arg302_1 = None
        rsqrt_46: "f32[176]" = torch.ops.aten.rsqrt.default(add_146);  add_146 = None
        unsqueeze_370: "f32[176, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_46, -1);  rsqrt_46 = None
        unsqueeze_371: "f32[176, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_370, -1);  unsqueeze_370 = None
        mul_188: "f32[1, 176, 7, 7]" = torch.ops.aten.mul.Tensor(sub_62, unsqueeze_371);  sub_62 = unsqueeze_371 = None
        unsqueeze_372: "f32[176, 1]" = torch.ops.aten.unsqueeze.default(arg303_1, -1);  arg303_1 = None
        unsqueeze_373: "f32[176, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_372, -1);  unsqueeze_372 = None
        mul_189: "f32[1, 176, 7, 7]" = torch.ops.aten.mul.Tensor(mul_188, unsqueeze_373);  mul_188 = unsqueeze_373 = None
        unsqueeze_374: "f32[176, 1]" = torch.ops.aten.unsqueeze.default(arg304_1, -1);  arg304_1 = None
        unsqueeze_375: "f32[176, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_374, -1);  unsqueeze_374 = None
        add_147: "f32[1, 176, 7, 7]" = torch.ops.aten.add.Tensor(mul_189, unsqueeze_375);  mul_189 = unsqueeze_375 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:429 in forward, code: return self.attn(x) + out
        add_162: "f32[1, 176, 7, 7]" = torch.ops.aten.add.Tensor(add_161, add_147);  add_161 = add_147 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_57: "f32[1, 704, 7, 7]" = torch.ops.aten.convolution.default(add_162, arg338_1, arg339_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg338_1 = arg339_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_416: "f32[704, 1]" = torch.ops.aten.unsqueeze.default(arg340_1, -1);  arg340_1 = None
        unsqueeze_417: "f32[704, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_416, -1);  unsqueeze_416 = None
        sub_69: "f32[1, 704, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_57, unsqueeze_417);  convolution_57 = unsqueeze_417 = None
        add_163: "f32[704]" = torch.ops.aten.add.Tensor(arg341_1, 1e-05);  arg341_1 = None
        rsqrt_52: "f32[704]" = torch.ops.aten.rsqrt.default(add_163);  add_163 = None
        unsqueeze_418: "f32[704, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_52, -1);  rsqrt_52 = None
        unsqueeze_419: "f32[704, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_418, -1);  unsqueeze_418 = None
        mul_204: "f32[1, 704, 7, 7]" = torch.ops.aten.mul.Tensor(sub_69, unsqueeze_419);  sub_69 = unsqueeze_419 = None
        unsqueeze_420: "f32[704, 1]" = torch.ops.aten.unsqueeze.default(arg342_1, -1);  arg342_1 = None
        unsqueeze_421: "f32[704, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_420, -1);  unsqueeze_420 = None
        mul_205: "f32[1, 704, 7, 7]" = torch.ops.aten.mul.Tensor(mul_204, unsqueeze_421);  mul_204 = unsqueeze_421 = None
        unsqueeze_422: "f32[704, 1]" = torch.ops.aten.unsqueeze.default(arg343_1, -1);  arg343_1 = None
        unsqueeze_423: "f32[704, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_422, -1);  unsqueeze_422 = None
        add_164: "f32[1, 704, 7, 7]" = torch.ops.aten.add.Tensor(mul_205, unsqueeze_423);  mul_205 = unsqueeze_423 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_206: "f32[1, 704, 7, 7]" = torch.ops.aten.mul.Tensor(add_164, 0.5)
        mul_207: "f32[1, 704, 7, 7]" = torch.ops.aten.mul.Tensor(add_164, 0.7071067811865476);  add_164 = None
        erf_25: "f32[1, 704, 7, 7]" = torch.ops.aten.erf.default(mul_207);  mul_207 = None
        add_165: "f32[1, 704, 7, 7]" = torch.ops.aten.add.Tensor(erf_25, 1);  erf_25 = None
        mul_208: "f32[1, 704, 7, 7]" = torch.ops.aten.mul.Tensor(mul_206, add_165);  mul_206 = add_165 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_58: "f32[1, 704, 7, 7]" = torch.ops.aten.convolution.default(mul_208, arg344_1, arg345_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 704);  mul_208 = arg344_1 = arg345_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_424: "f32[704, 1]" = torch.ops.aten.unsqueeze.default(arg346_1, -1);  arg346_1 = None
        unsqueeze_425: "f32[704, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_424, -1);  unsqueeze_424 = None
        sub_70: "f32[1, 704, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_58, unsqueeze_425);  convolution_58 = unsqueeze_425 = None
        add_166: "f32[704]" = torch.ops.aten.add.Tensor(arg347_1, 1e-05);  arg347_1 = None
        rsqrt_53: "f32[704]" = torch.ops.aten.rsqrt.default(add_166);  add_166 = None
        unsqueeze_426: "f32[704, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_53, -1);  rsqrt_53 = None
        unsqueeze_427: "f32[704, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_426, -1);  unsqueeze_426 = None
        mul_209: "f32[1, 704, 7, 7]" = torch.ops.aten.mul.Tensor(sub_70, unsqueeze_427);  sub_70 = unsqueeze_427 = None
        unsqueeze_428: "f32[704, 1]" = torch.ops.aten.unsqueeze.default(arg348_1, -1);  arg348_1 = None
        unsqueeze_429: "f32[704, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_428, -1);  unsqueeze_428 = None
        mul_210: "f32[1, 704, 7, 7]" = torch.ops.aten.mul.Tensor(mul_209, unsqueeze_429);  mul_209 = unsqueeze_429 = None
        unsqueeze_430: "f32[704, 1]" = torch.ops.aten.unsqueeze.default(arg349_1, -1);  arg349_1 = None
        unsqueeze_431: "f32[704, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_430, -1);  unsqueeze_430 = None
        add_167: "f32[1, 704, 7, 7]" = torch.ops.aten.add.Tensor(mul_210, unsqueeze_431);  mul_210 = unsqueeze_431 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_211: "f32[1, 704, 7, 7]" = torch.ops.aten.mul.Tensor(add_167, 0.5)
        mul_212: "f32[1, 704, 7, 7]" = torch.ops.aten.mul.Tensor(add_167, 0.7071067811865476);  add_167 = None
        erf_26: "f32[1, 704, 7, 7]" = torch.ops.aten.erf.default(mul_212);  mul_212 = None
        add_168: "f32[1, 704, 7, 7]" = torch.ops.aten.add.Tensor(erf_26, 1);  erf_26 = None
        mul_213: "f32[1, 704, 7, 7]" = torch.ops.aten.mul.Tensor(mul_211, add_168);  mul_211 = add_168 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:106 in forward, code: x = self.conv(x)
        convolution_59: "f32[1, 176, 7, 7]" = torch.ops.aten.convolution.default(mul_213, arg350_1, arg351_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_213 = arg350_1 = arg351_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:107 in forward, code: x = self.bn(x)
        unsqueeze_432: "f32[176, 1]" = torch.ops.aten.unsqueeze.default(arg352_1, -1);  arg352_1 = None
        unsqueeze_433: "f32[176, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_432, -1);  unsqueeze_432 = None
        sub_71: "f32[1, 176, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_59, unsqueeze_433);  convolution_59 = unsqueeze_433 = None
        add_169: "f32[176]" = torch.ops.aten.add.Tensor(arg353_1, 1e-05);  arg353_1 = None
        rsqrt_54: "f32[176]" = torch.ops.aten.rsqrt.default(add_169);  add_169 = None
        unsqueeze_434: "f32[176, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_54, -1);  rsqrt_54 = None
        unsqueeze_435: "f32[176, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_434, -1);  unsqueeze_434 = None
        mul_214: "f32[1, 176, 7, 7]" = torch.ops.aten.mul.Tensor(sub_71, unsqueeze_435);  sub_71 = unsqueeze_435 = None
        unsqueeze_436: "f32[176, 1]" = torch.ops.aten.unsqueeze.default(arg354_1, -1);  arg354_1 = None
        unsqueeze_437: "f32[176, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_436, -1);  unsqueeze_436 = None
        mul_215: "f32[1, 176, 7, 7]" = torch.ops.aten.mul.Tensor(mul_214, unsqueeze_437);  mul_214 = unsqueeze_437 = None
        unsqueeze_438: "f32[176, 1]" = torch.ops.aten.unsqueeze.default(arg355_1, -1);  arg355_1 = None
        unsqueeze_439: "f32[176, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_438, -1);  unsqueeze_438 = None
        add_170: "f32[1, 176, 7, 7]" = torch.ops.aten.add.Tensor(mul_215, unsqueeze_439);  mul_215 = unsqueeze_439 = None

        # File: /workspace/work/survey/deps/timm/layers/layer_scale.py:52 in forward, code: gamma = self.gamma.view(1, -1, 1, 1)
        view_46: "f32[1, 176, 1, 1]" = torch.ops.aten.reshape.default(arg356_1, [1, -1, 1, 1]);  arg356_1 = None

        # File: /workspace/work/survey/deps/timm/layers/layer_scale.py:53 in forward, code: return x.mul_(gamma) if self.inplace else x * gamma
        mul_216: "f32[1, 176, 7, 7]" = torch.ops.aten.mul.Tensor(add_170, view_46);  add_170 = view_46 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:541 in forward, code: x = x + self.drop_path2(self.ls2(self.mlp(x)))
        add_171: "f32[1, 176, 7, 7]" = torch.ops.aten.add.Tensor(add_162, mul_216);  add_162 = mul_216 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_60: "f32[1, 528, 7, 7]" = torch.ops.aten.convolution.default(add_171, arg357_1, arg358_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg357_1 = arg358_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_440: "f32[528, 1]" = torch.ops.aten.unsqueeze.default(arg359_1, -1);  arg359_1 = None
        unsqueeze_441: "f32[528, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_440, -1);  unsqueeze_440 = None
        sub_72: "f32[1, 528, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_60, unsqueeze_441);  convolution_60 = unsqueeze_441 = None
        add_172: "f32[528]" = torch.ops.aten.add.Tensor(arg360_1, 1e-05);  arg360_1 = None
        rsqrt_55: "f32[528]" = torch.ops.aten.rsqrt.default(add_172);  add_172 = None
        unsqueeze_442: "f32[528, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_55, -1);  rsqrt_55 = None
        unsqueeze_443: "f32[528, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_442, -1);  unsqueeze_442 = None
        mul_217: "f32[1, 528, 7, 7]" = torch.ops.aten.mul.Tensor(sub_72, unsqueeze_443);  sub_72 = unsqueeze_443 = None
        unsqueeze_444: "f32[528, 1]" = torch.ops.aten.unsqueeze.default(arg361_1, -1);  arg361_1 = None
        unsqueeze_445: "f32[528, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_444, -1);  unsqueeze_444 = None
        mul_218: "f32[1, 528, 7, 7]" = torch.ops.aten.mul.Tensor(mul_217, unsqueeze_445);  mul_217 = unsqueeze_445 = None
        unsqueeze_446: "f32[528, 1]" = torch.ops.aten.unsqueeze.default(arg362_1, -1);  arg362_1 = None
        unsqueeze_447: "f32[528, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_446, -1);  unsqueeze_446 = None
        add_173: "f32[1, 528, 7, 7]" = torch.ops.aten.add.Tensor(mul_218, unsqueeze_447);  mul_218 = unsqueeze_447 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_219: "f32[1, 528, 7, 7]" = torch.ops.aten.mul.Tensor(add_173, 0.5)
        mul_220: "f32[1, 528, 7, 7]" = torch.ops.aten.mul.Tensor(add_173, 0.7071067811865476);  add_173 = None
        erf_27: "f32[1, 528, 7, 7]" = torch.ops.aten.erf.default(mul_220);  mul_220 = None
        add_174: "f32[1, 528, 7, 7]" = torch.ops.aten.add.Tensor(erf_27, 1);  erf_27 = None
        mul_221: "f32[1, 528, 7, 7]" = torch.ops.aten.mul.Tensor(mul_219, add_174);  mul_219 = add_174 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_61: "f32[1, 528, 7, 7]" = torch.ops.aten.convolution.default(mul_221, arg363_1, arg364_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 528);  mul_221 = arg363_1 = arg364_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_448: "f32[528, 1]" = torch.ops.aten.unsqueeze.default(arg365_1, -1);  arg365_1 = None
        unsqueeze_449: "f32[528, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_448, -1);  unsqueeze_448 = None
        sub_73: "f32[1, 528, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_61, unsqueeze_449);  convolution_61 = unsqueeze_449 = None
        add_175: "f32[528]" = torch.ops.aten.add.Tensor(arg366_1, 1e-05);  arg366_1 = None
        rsqrt_56: "f32[528]" = torch.ops.aten.rsqrt.default(add_175);  add_175 = None
        unsqueeze_450: "f32[528, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_56, -1);  rsqrt_56 = None
        unsqueeze_451: "f32[528, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_450, -1);  unsqueeze_450 = None
        mul_222: "f32[1, 528, 7, 7]" = torch.ops.aten.mul.Tensor(sub_73, unsqueeze_451);  sub_73 = unsqueeze_451 = None
        unsqueeze_452: "f32[528, 1]" = torch.ops.aten.unsqueeze.default(arg367_1, -1);  arg367_1 = None
        unsqueeze_453: "f32[528, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_452, -1);  unsqueeze_452 = None
        mul_223: "f32[1, 528, 7, 7]" = torch.ops.aten.mul.Tensor(mul_222, unsqueeze_453);  mul_222 = unsqueeze_453 = None
        unsqueeze_454: "f32[528, 1]" = torch.ops.aten.unsqueeze.default(arg368_1, -1);  arg368_1 = None
        unsqueeze_455: "f32[528, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_454, -1);  unsqueeze_454 = None
        add_176: "f32[1, 528, 7, 7]" = torch.ops.aten.add.Tensor(mul_223, unsqueeze_455);  mul_223 = unsqueeze_455 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_224: "f32[1, 528, 7, 7]" = torch.ops.aten.mul.Tensor(add_176, 0.5)
        mul_225: "f32[1, 528, 7, 7]" = torch.ops.aten.mul.Tensor(add_176, 0.7071067811865476);  add_176 = None
        erf_28: "f32[1, 528, 7, 7]" = torch.ops.aten.erf.default(mul_225);  mul_225 = None
        add_177: "f32[1, 528, 7, 7]" = torch.ops.aten.add.Tensor(erf_28, 1);  erf_28 = None
        mul_226: "f32[1, 528, 7, 7]" = torch.ops.aten.mul.Tensor(mul_224, add_177);  mul_224 = add_177 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:106 in forward, code: x = self.conv(x)
        convolution_62: "f32[1, 176, 7, 7]" = torch.ops.aten.convolution.default(mul_226, arg369_1, arg370_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_226 = arg369_1 = arg370_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:107 in forward, code: x = self.bn(x)
        unsqueeze_456: "f32[176, 1]" = torch.ops.aten.unsqueeze.default(arg371_1, -1);  arg371_1 = None
        unsqueeze_457: "f32[176, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_456, -1);  unsqueeze_456 = None
        sub_74: "f32[1, 176, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_62, unsqueeze_457);  convolution_62 = unsqueeze_457 = None
        add_178: "f32[176]" = torch.ops.aten.add.Tensor(arg372_1, 1e-05);  arg372_1 = None
        rsqrt_57: "f32[176]" = torch.ops.aten.rsqrt.default(add_178);  add_178 = None
        unsqueeze_458: "f32[176, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_57, -1);  rsqrt_57 = None
        unsqueeze_459: "f32[176, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_458, -1);  unsqueeze_458 = None
        mul_227: "f32[1, 176, 7, 7]" = torch.ops.aten.mul.Tensor(sub_74, unsqueeze_459);  sub_74 = unsqueeze_459 = None
        unsqueeze_460: "f32[176, 1]" = torch.ops.aten.unsqueeze.default(arg373_1, -1);  arg373_1 = None
        unsqueeze_461: "f32[176, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_460, -1);  unsqueeze_460 = None
        mul_228: "f32[1, 176, 7, 7]" = torch.ops.aten.mul.Tensor(mul_227, unsqueeze_461);  mul_227 = unsqueeze_461 = None
        unsqueeze_462: "f32[176, 1]" = torch.ops.aten.unsqueeze.default(arg374_1, -1);  arg374_1 = None
        unsqueeze_463: "f32[176, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_462, -1);  unsqueeze_462 = None
        add_179: "f32[1, 176, 7, 7]" = torch.ops.aten.add.Tensor(mul_228, unsqueeze_463);  mul_228 = unsqueeze_463 = None

        # File: /workspace/work/survey/deps/timm/layers/layer_scale.py:52 in forward, code: gamma = self.gamma.view(1, -1, 1, 1)
        view_47: "f32[1, 176, 1, 1]" = torch.ops.aten.reshape.default(arg375_1, [1, -1, 1, 1]);  arg375_1 = None

        # File: /workspace/work/survey/deps/timm/layers/layer_scale.py:53 in forward, code: return x.mul_(gamma) if self.inplace else x * gamma
        mul_229: "f32[1, 176, 7, 7]" = torch.ops.aten.mul.Tensor(add_179, view_47);  add_179 = view_47 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:541 in forward, code: x = x + self.drop_path2(self.ls2(self.mlp(x)))
        add_180: "f32[1, 176, 7, 7]" = torch.ops.aten.add.Tensor(add_171, mul_229);  add_171 = mul_229 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:106 in forward, code: x = self.conv(x)
        convolution_63: "f32[1, 256, 7, 7]" = torch.ops.aten.convolution.default(add_180, arg376_1, arg377_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg376_1 = arg377_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:107 in forward, code: x = self.bn(x)
        unsqueeze_464: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg378_1, -1);  arg378_1 = None
        unsqueeze_465: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_464, -1);  unsqueeze_464 = None
        sub_75: "f32[1, 256, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_63, unsqueeze_465);  convolution_63 = unsqueeze_465 = None
        add_181: "f32[256]" = torch.ops.aten.add.Tensor(arg379_1, 1e-05);  arg379_1 = None
        rsqrt_58: "f32[256]" = torch.ops.aten.rsqrt.default(add_181);  add_181 = None
        unsqueeze_466: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_58, -1);  rsqrt_58 = None
        unsqueeze_467: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_466, -1);  unsqueeze_466 = None
        mul_230: "f32[1, 256, 7, 7]" = torch.ops.aten.mul.Tensor(sub_75, unsqueeze_467);  sub_75 = unsqueeze_467 = None
        unsqueeze_468: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg380_1, -1);  arg380_1 = None
        unsqueeze_469: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_468, -1);  unsqueeze_468 = None
        mul_231: "f32[1, 256, 7, 7]" = torch.ops.aten.mul.Tensor(mul_230, unsqueeze_469);  mul_230 = unsqueeze_469 = None
        unsqueeze_470: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg381_1, -1);  arg381_1 = None
        unsqueeze_471: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_470, -1);  unsqueeze_470 = None
        add_182: "f32[1, 256, 7, 7]" = torch.ops.aten.add.Tensor(mul_231, unsqueeze_471);  mul_231 = unsqueeze_471 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:219 in forward, code: q = self.q(x).reshape(B, self.num_heads, -1, self.N).permute(0, 1, 3, 2)
        view_48: "f32[1, 8, 32, 49]" = torch.ops.aten.reshape.default(add_182, [1, 8, -1, 49]);  add_182 = None
        permute_12: "f32[1, 8, 49, 32]" = torch.ops.aten.permute.default(view_48, [0, 1, 3, 2]);  view_48 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:225 in forward, code: attn = (q @ k) * self.scale
        expand_12: "f32[1, 8, 49, 32]" = torch.ops.aten.expand.default(permute_12, [1, 8, 49, 32]);  permute_12 = None
        view_51: "f32[8, 49, 32]" = torch.ops.aten.reshape.default(expand_12, [8, 49, 32]);  expand_12 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:106 in forward, code: x = self.conv(x)
        convolution_64: "f32[1, 256, 7, 7]" = torch.ops.aten.convolution.default(add_180, arg382_1, arg383_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg382_1 = arg383_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:107 in forward, code: x = self.bn(x)
        unsqueeze_472: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg384_1, -1);  arg384_1 = None
        unsqueeze_473: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_472, -1);  unsqueeze_472 = None
        sub_76: "f32[1, 256, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_64, unsqueeze_473);  convolution_64 = unsqueeze_473 = None
        add_183: "f32[256]" = torch.ops.aten.add.Tensor(arg385_1, 1e-05);  arg385_1 = None
        rsqrt_59: "f32[256]" = torch.ops.aten.rsqrt.default(add_183);  add_183 = None
        unsqueeze_474: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_59, -1);  rsqrt_59 = None
        unsqueeze_475: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_474, -1);  unsqueeze_474 = None
        mul_232: "f32[1, 256, 7, 7]" = torch.ops.aten.mul.Tensor(sub_76, unsqueeze_475);  sub_76 = unsqueeze_475 = None
        unsqueeze_476: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg386_1, -1);  arg386_1 = None
        unsqueeze_477: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_476, -1);  unsqueeze_476 = None
        mul_233: "f32[1, 256, 7, 7]" = torch.ops.aten.mul.Tensor(mul_232, unsqueeze_477);  mul_232 = unsqueeze_477 = None
        unsqueeze_478: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg387_1, -1);  arg387_1 = None
        unsqueeze_479: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_478, -1);  unsqueeze_478 = None
        add_184: "f32[1, 256, 7, 7]" = torch.ops.aten.add.Tensor(mul_233, unsqueeze_479);  mul_233 = unsqueeze_479 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:220 in forward, code: k = self.k(x).reshape(B, self.num_heads, -1, self.N).permute(0, 1, 2, 3)
        view_49: "f32[1, 8, 32, 49]" = torch.ops.aten.reshape.default(add_184, [1, 8, -1, 49]);  add_184 = None
        permute_13: "f32[1, 8, 32, 49]" = torch.ops.aten.permute.default(view_49, [0, 1, 2, 3]);  view_49 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:225 in forward, code: attn = (q @ k) * self.scale
        expand_13: "f32[1, 8, 32, 49]" = torch.ops.aten.expand.default(permute_13, [1, 8, 32, 49]);  permute_13 = None
        view_52: "f32[8, 32, 49]" = torch.ops.aten.reshape.default(expand_13, [8, 32, 49]);  expand_13 = None
        bmm_6: "f32[8, 49, 49]" = torch.ops.aten.bmm.default(view_51, view_52);  view_51 = view_52 = None
        view_53: "f32[1, 8, 49, 49]" = torch.ops.aten.reshape.default(bmm_6, [1, 8, 49, 49]);  bmm_6 = None
        mul_238: "f32[1, 8, 49, 49]" = torch.ops.aten.mul.Tensor(view_53, 0.1767766952966369);  view_53 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:226 in forward, code: attn = attn + self.get_attention_biases(x.device)
        add_189: "f32[1, 8, 49, 49]" = torch.ops.aten.add.Tensor(mul_238, arg400_1);  mul_238 = arg400_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:227 in forward, code: attn = self.talking_head1(attn)
        convolution_67: "f32[1, 8, 49, 49]" = torch.ops.aten.convolution.default(add_189, arg401_1, arg402_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_189 = arg401_1 = arg402_1 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_1 = torch.ops.prims.prepare_softmax_online.default(convolution_67, -1)

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:228 in forward, code: attn = attn.softmax(dim=-1)
        getitem_2: "f32[1, 8, 49, 1]" = prepare_softmax_online_default_1[0]
        getitem_3: "f32[1, 8, 49, 1]" = prepare_softmax_online_default_1[1];  prepare_softmax_online_default_1 = None
        sub_tensor_1: "f32[1, 8, 49, 49]" = torch.ops.aten.sub.Tensor(convolution_67, getitem_2);  convolution_67 = getitem_2 = None
        exp_default_1: "f32[1, 8, 49, 49]" = torch.ops.aten.exp.default(sub_tensor_1);  sub_tensor_1 = None
        div_3: "f32[1, 8, 49, 49]" = torch.ops.aten.div.Tensor(exp_default_1, getitem_3);  exp_default_1 = getitem_3 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:229 in forward, code: attn = self.talking_head2(attn)
        convolution_68: "f32[1, 8, 49, 49]" = torch.ops.aten.convolution.default(div_3, arg403_1, arg404_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_3 = arg403_1 = arg404_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:231 in forward, code: x = (attn @ v).transpose(2, 3)
        expand_14: "f32[1, 8, 49, 49]" = torch.ops.aten.expand.default(convolution_68, [1, 8, 49, 49]);  convolution_68 = None
        view_54: "f32[8, 49, 49]" = torch.ops.aten.reshape.default(expand_14, [8, 49, 49]);  expand_14 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:106 in forward, code: x = self.conv(x)
        convolution_65: "f32[1, 1024, 7, 7]" = torch.ops.aten.convolution.default(add_180, arg388_1, arg389_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg388_1 = arg389_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:107 in forward, code: x = self.bn(x)
        unsqueeze_480: "f32[1024, 1]" = torch.ops.aten.unsqueeze.default(arg390_1, -1);  arg390_1 = None
        unsqueeze_481: "f32[1024, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_480, -1);  unsqueeze_480 = None
        sub_77: "f32[1, 1024, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_65, unsqueeze_481);  convolution_65 = unsqueeze_481 = None
        add_185: "f32[1024]" = torch.ops.aten.add.Tensor(arg391_1, 1e-05);  arg391_1 = None
        rsqrt_60: "f32[1024]" = torch.ops.aten.rsqrt.default(add_185);  add_185 = None
        unsqueeze_482: "f32[1024, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_60, -1);  rsqrt_60 = None
        unsqueeze_483: "f32[1024, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_482, -1);  unsqueeze_482 = None
        mul_234: "f32[1, 1024, 7, 7]" = torch.ops.aten.mul.Tensor(sub_77, unsqueeze_483);  sub_77 = unsqueeze_483 = None
        unsqueeze_484: "f32[1024, 1]" = torch.ops.aten.unsqueeze.default(arg392_1, -1);  arg392_1 = None
        unsqueeze_485: "f32[1024, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_484, -1);  unsqueeze_484 = None
        mul_235: "f32[1, 1024, 7, 7]" = torch.ops.aten.mul.Tensor(mul_234, unsqueeze_485);  mul_234 = unsqueeze_485 = None
        unsqueeze_486: "f32[1024, 1]" = torch.ops.aten.unsqueeze.default(arg393_1, -1);  arg393_1 = None
        unsqueeze_487: "f32[1024, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_486, -1);  unsqueeze_486 = None
        add_186: "f32[1, 1024, 7, 7]" = torch.ops.aten.add.Tensor(mul_235, unsqueeze_487);  mul_235 = unsqueeze_487 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:223 in forward, code: v = v.reshape(B, self.num_heads, -1, self.N).permute(0, 1, 3, 2)
        view_50: "f32[1, 8, 128, 49]" = torch.ops.aten.reshape.default(add_186, [1, 8, -1, 49])
        permute_14: "f32[1, 8, 49, 128]" = torch.ops.aten.permute.default(view_50, [0, 1, 3, 2]);  view_50 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:231 in forward, code: x = (attn @ v).transpose(2, 3)
        expand_15: "f32[1, 8, 49, 128]" = torch.ops.aten.expand.default(permute_14, [1, 8, 49, 128]);  permute_14 = None
        view_55: "f32[8, 49, 128]" = torch.ops.aten.reshape.default(expand_15, [8, 49, 128]);  expand_15 = None
        bmm_7: "f32[8, 49, 128]" = torch.ops.aten.bmm.default(view_54, view_55);  view_54 = view_55 = None
        view_56: "f32[1, 8, 49, 128]" = torch.ops.aten.reshape.default(bmm_7, [1, 8, 49, 128]);  bmm_7 = None
        permute_15: "f32[1, 8, 128, 49]" = torch.ops.aten.permute.default(view_56, [0, 1, 3, 2]);  view_56 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:232 in forward, code: x = x.reshape(B, self.dh, self.resolution[0], self.resolution[1]) + v_local
        clone_3: "f32[1, 8, 128, 49]" = torch.ops.aten.clone.default(permute_15, memory_format = torch.contiguous_format);  permute_15 = None
        view_57: "f32[1, 1024, 7, 7]" = torch.ops.aten.reshape.default(clone_3, [1, 1024, 7, 7]);  clone_3 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:106 in forward, code: x = self.conv(x)
        convolution_66: "f32[1, 1024, 7, 7]" = torch.ops.aten.convolution.default(add_186, arg394_1, arg395_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 1024);  add_186 = arg394_1 = arg395_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:107 in forward, code: x = self.bn(x)
        unsqueeze_488: "f32[1024, 1]" = torch.ops.aten.unsqueeze.default(arg396_1, -1);  arg396_1 = None
        unsqueeze_489: "f32[1024, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_488, -1);  unsqueeze_488 = None
        sub_78: "f32[1, 1024, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_66, unsqueeze_489);  convolution_66 = unsqueeze_489 = None
        add_187: "f32[1024]" = torch.ops.aten.add.Tensor(arg397_1, 1e-05);  arg397_1 = None
        rsqrt_61: "f32[1024]" = torch.ops.aten.rsqrt.default(add_187);  add_187 = None
        unsqueeze_490: "f32[1024, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_61, -1);  rsqrt_61 = None
        unsqueeze_491: "f32[1024, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_490, -1);  unsqueeze_490 = None
        mul_236: "f32[1, 1024, 7, 7]" = torch.ops.aten.mul.Tensor(sub_78, unsqueeze_491);  sub_78 = unsqueeze_491 = None
        unsqueeze_492: "f32[1024, 1]" = torch.ops.aten.unsqueeze.default(arg398_1, -1);  arg398_1 = None
        unsqueeze_493: "f32[1024, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_492, -1);  unsqueeze_492 = None
        mul_237: "f32[1, 1024, 7, 7]" = torch.ops.aten.mul.Tensor(mul_236, unsqueeze_493);  mul_236 = unsqueeze_493 = None
        unsqueeze_494: "f32[1024, 1]" = torch.ops.aten.unsqueeze.default(arg399_1, -1);  arg399_1 = None
        unsqueeze_495: "f32[1024, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_494, -1);  unsqueeze_494 = None
        add_188: "f32[1, 1024, 7, 7]" = torch.ops.aten.add.Tensor(mul_237, unsqueeze_495);  mul_237 = unsqueeze_495 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:232 in forward, code: x = x.reshape(B, self.dh, self.resolution[0], self.resolution[1]) + v_local
        add_190: "f32[1, 1024, 7, 7]" = torch.ops.aten.add.Tensor(view_57, add_188);  view_57 = add_188 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_239: "f32[1, 1024, 7, 7]" = torch.ops.aten.mul.Tensor(add_190, 0.5)
        mul_240: "f32[1, 1024, 7, 7]" = torch.ops.aten.mul.Tensor(add_190, 0.7071067811865476);  add_190 = None
        erf_29: "f32[1, 1024, 7, 7]" = torch.ops.aten.erf.default(mul_240);  mul_240 = None
        add_191: "f32[1, 1024, 7, 7]" = torch.ops.aten.add.Tensor(erf_29, 1);  erf_29 = None
        mul_241: "f32[1, 1024, 7, 7]" = torch.ops.aten.mul.Tensor(mul_239, add_191);  mul_239 = add_191 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:106 in forward, code: x = self.conv(x)
        convolution_69: "f32[1, 176, 7, 7]" = torch.ops.aten.convolution.default(mul_241, arg405_1, arg406_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_241 = arg405_1 = arg406_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:107 in forward, code: x = self.bn(x)
        unsqueeze_496: "f32[176, 1]" = torch.ops.aten.unsqueeze.default(arg407_1, -1);  arg407_1 = None
        unsqueeze_497: "f32[176, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_496, -1);  unsqueeze_496 = None
        sub_80: "f32[1, 176, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_69, unsqueeze_497);  convolution_69 = unsqueeze_497 = None
        add_192: "f32[176]" = torch.ops.aten.add.Tensor(arg408_1, 1e-05);  arg408_1 = None
        rsqrt_62: "f32[176]" = torch.ops.aten.rsqrt.default(add_192);  add_192 = None
        unsqueeze_498: "f32[176, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_62, -1);  rsqrt_62 = None
        unsqueeze_499: "f32[176, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_498, -1);  unsqueeze_498 = None
        mul_242: "f32[1, 176, 7, 7]" = torch.ops.aten.mul.Tensor(sub_80, unsqueeze_499);  sub_80 = unsqueeze_499 = None
        unsqueeze_500: "f32[176, 1]" = torch.ops.aten.unsqueeze.default(arg409_1, -1);  arg409_1 = None
        unsqueeze_501: "f32[176, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_500, -1);  unsqueeze_500 = None
        mul_243: "f32[1, 176, 7, 7]" = torch.ops.aten.mul.Tensor(mul_242, unsqueeze_501);  mul_242 = unsqueeze_501 = None
        unsqueeze_502: "f32[176, 1]" = torch.ops.aten.unsqueeze.default(arg410_1, -1);  arg410_1 = None
        unsqueeze_503: "f32[176, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_502, -1);  unsqueeze_502 = None
        add_193: "f32[1, 176, 7, 7]" = torch.ops.aten.add.Tensor(mul_243, unsqueeze_503);  mul_243 = unsqueeze_503 = None

        # File: /workspace/work/survey/deps/timm/layers/layer_scale.py:52 in forward, code: gamma = self.gamma.view(1, -1, 1, 1)
        view_58: "f32[1, 176, 1, 1]" = torch.ops.aten.reshape.default(arg411_1, [1, -1, 1, 1]);  arg411_1 = None

        # File: /workspace/work/survey/deps/timm/layers/layer_scale.py:53 in forward, code: return x.mul_(gamma) if self.inplace else x * gamma
        mul_244: "f32[1, 176, 7, 7]" = torch.ops.aten.mul.Tensor(add_193, view_58);  add_193 = view_58 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:540 in forward, code: x = x + self.drop_path1(self.ls1(self.token_mixer(x)))
        add_194: "f32[1, 176, 7, 7]" = torch.ops.aten.add.Tensor(add_180, mul_244);  add_180 = mul_244 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_70: "f32[1, 528, 7, 7]" = torch.ops.aten.convolution.default(add_194, arg412_1, arg413_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg412_1 = arg413_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_504: "f32[528, 1]" = torch.ops.aten.unsqueeze.default(arg414_1, -1);  arg414_1 = None
        unsqueeze_505: "f32[528, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_504, -1);  unsqueeze_504 = None
        sub_81: "f32[1, 528, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_70, unsqueeze_505);  convolution_70 = unsqueeze_505 = None
        add_195: "f32[528]" = torch.ops.aten.add.Tensor(arg415_1, 1e-05);  arg415_1 = None
        rsqrt_63: "f32[528]" = torch.ops.aten.rsqrt.default(add_195);  add_195 = None
        unsqueeze_506: "f32[528, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_63, -1);  rsqrt_63 = None
        unsqueeze_507: "f32[528, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_506, -1);  unsqueeze_506 = None
        mul_245: "f32[1, 528, 7, 7]" = torch.ops.aten.mul.Tensor(sub_81, unsqueeze_507);  sub_81 = unsqueeze_507 = None
        unsqueeze_508: "f32[528, 1]" = torch.ops.aten.unsqueeze.default(arg416_1, -1);  arg416_1 = None
        unsqueeze_509: "f32[528, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_508, -1);  unsqueeze_508 = None
        mul_246: "f32[1, 528, 7, 7]" = torch.ops.aten.mul.Tensor(mul_245, unsqueeze_509);  mul_245 = unsqueeze_509 = None
        unsqueeze_510: "f32[528, 1]" = torch.ops.aten.unsqueeze.default(arg417_1, -1);  arg417_1 = None
        unsqueeze_511: "f32[528, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_510, -1);  unsqueeze_510 = None
        add_196: "f32[1, 528, 7, 7]" = torch.ops.aten.add.Tensor(mul_246, unsqueeze_511);  mul_246 = unsqueeze_511 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_247: "f32[1, 528, 7, 7]" = torch.ops.aten.mul.Tensor(add_196, 0.5)
        mul_248: "f32[1, 528, 7, 7]" = torch.ops.aten.mul.Tensor(add_196, 0.7071067811865476);  add_196 = None
        erf_30: "f32[1, 528, 7, 7]" = torch.ops.aten.erf.default(mul_248);  mul_248 = None
        add_197: "f32[1, 528, 7, 7]" = torch.ops.aten.add.Tensor(erf_30, 1);  erf_30 = None
        mul_249: "f32[1, 528, 7, 7]" = torch.ops.aten.mul.Tensor(mul_247, add_197);  mul_247 = add_197 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_71: "f32[1, 528, 7, 7]" = torch.ops.aten.convolution.default(mul_249, arg418_1, arg419_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 528);  mul_249 = arg418_1 = arg419_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_512: "f32[528, 1]" = torch.ops.aten.unsqueeze.default(arg420_1, -1);  arg420_1 = None
        unsqueeze_513: "f32[528, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_512, -1);  unsqueeze_512 = None
        sub_82: "f32[1, 528, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_71, unsqueeze_513);  convolution_71 = unsqueeze_513 = None
        add_198: "f32[528]" = torch.ops.aten.add.Tensor(arg421_1, 1e-05);  arg421_1 = None
        rsqrt_64: "f32[528]" = torch.ops.aten.rsqrt.default(add_198);  add_198 = None
        unsqueeze_514: "f32[528, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_64, -1);  rsqrt_64 = None
        unsqueeze_515: "f32[528, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_514, -1);  unsqueeze_514 = None
        mul_250: "f32[1, 528, 7, 7]" = torch.ops.aten.mul.Tensor(sub_82, unsqueeze_515);  sub_82 = unsqueeze_515 = None
        unsqueeze_516: "f32[528, 1]" = torch.ops.aten.unsqueeze.default(arg422_1, -1);  arg422_1 = None
        unsqueeze_517: "f32[528, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_516, -1);  unsqueeze_516 = None
        mul_251: "f32[1, 528, 7, 7]" = torch.ops.aten.mul.Tensor(mul_250, unsqueeze_517);  mul_250 = unsqueeze_517 = None
        unsqueeze_518: "f32[528, 1]" = torch.ops.aten.unsqueeze.default(arg423_1, -1);  arg423_1 = None
        unsqueeze_519: "f32[528, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_518, -1);  unsqueeze_518 = None
        add_199: "f32[1, 528, 7, 7]" = torch.ops.aten.add.Tensor(mul_251, unsqueeze_519);  mul_251 = unsqueeze_519 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_252: "f32[1, 528, 7, 7]" = torch.ops.aten.mul.Tensor(add_199, 0.5)
        mul_253: "f32[1, 528, 7, 7]" = torch.ops.aten.mul.Tensor(add_199, 0.7071067811865476);  add_199 = None
        erf_31: "f32[1, 528, 7, 7]" = torch.ops.aten.erf.default(mul_253);  mul_253 = None
        add_200: "f32[1, 528, 7, 7]" = torch.ops.aten.add.Tensor(erf_31, 1);  erf_31 = None
        mul_254: "f32[1, 528, 7, 7]" = torch.ops.aten.mul.Tensor(mul_252, add_200);  mul_252 = add_200 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:106 in forward, code: x = self.conv(x)
        convolution_72: "f32[1, 176, 7, 7]" = torch.ops.aten.convolution.default(mul_254, arg424_1, arg425_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_254 = arg424_1 = arg425_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:107 in forward, code: x = self.bn(x)
        unsqueeze_520: "f32[176, 1]" = torch.ops.aten.unsqueeze.default(arg426_1, -1);  arg426_1 = None
        unsqueeze_521: "f32[176, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_520, -1);  unsqueeze_520 = None
        sub_83: "f32[1, 176, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_72, unsqueeze_521);  convolution_72 = unsqueeze_521 = None
        add_201: "f32[176]" = torch.ops.aten.add.Tensor(arg427_1, 1e-05);  arg427_1 = None
        rsqrt_65: "f32[176]" = torch.ops.aten.rsqrt.default(add_201);  add_201 = None
        unsqueeze_522: "f32[176, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_65, -1);  rsqrt_65 = None
        unsqueeze_523: "f32[176, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_522, -1);  unsqueeze_522 = None
        mul_255: "f32[1, 176, 7, 7]" = torch.ops.aten.mul.Tensor(sub_83, unsqueeze_523);  sub_83 = unsqueeze_523 = None
        unsqueeze_524: "f32[176, 1]" = torch.ops.aten.unsqueeze.default(arg428_1, -1);  arg428_1 = None
        unsqueeze_525: "f32[176, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_524, -1);  unsqueeze_524 = None
        mul_256: "f32[1, 176, 7, 7]" = torch.ops.aten.mul.Tensor(mul_255, unsqueeze_525);  mul_255 = unsqueeze_525 = None
        unsqueeze_526: "f32[176, 1]" = torch.ops.aten.unsqueeze.default(arg429_1, -1);  arg429_1 = None
        unsqueeze_527: "f32[176, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_526, -1);  unsqueeze_526 = None
        add_202: "f32[1, 176, 7, 7]" = torch.ops.aten.add.Tensor(mul_256, unsqueeze_527);  mul_256 = unsqueeze_527 = None

        # File: /workspace/work/survey/deps/timm/layers/layer_scale.py:52 in forward, code: gamma = self.gamma.view(1, -1, 1, 1)
        view_59: "f32[1, 176, 1, 1]" = torch.ops.aten.reshape.default(arg430_1, [1, -1, 1, 1]);  arg430_1 = None

        # File: /workspace/work/survey/deps/timm/layers/layer_scale.py:53 in forward, code: return x.mul_(gamma) if self.inplace else x * gamma
        mul_257: "f32[1, 176, 7, 7]" = torch.ops.aten.mul.Tensor(add_202, view_59);  add_202 = view_59 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:541 in forward, code: x = x + self.drop_path2(self.ls2(self.mlp(x)))
        add_203: "f32[1, 176, 7, 7]" = torch.ops.aten.add.Tensor(add_194, mul_257);  add_194 = mul_257 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:106 in forward, code: x = self.conv(x)
        convolution_73: "f32[1, 256, 7, 7]" = torch.ops.aten.convolution.default(add_203, arg431_1, arg432_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg431_1 = arg432_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:107 in forward, code: x = self.bn(x)
        unsqueeze_528: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg433_1, -1);  arg433_1 = None
        unsqueeze_529: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_528, -1);  unsqueeze_528 = None
        sub_84: "f32[1, 256, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_73, unsqueeze_529);  convolution_73 = unsqueeze_529 = None
        add_204: "f32[256]" = torch.ops.aten.add.Tensor(arg434_1, 1e-05);  arg434_1 = None
        rsqrt_66: "f32[256]" = torch.ops.aten.rsqrt.default(add_204);  add_204 = None
        unsqueeze_530: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_66, -1);  rsqrt_66 = None
        unsqueeze_531: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_530, -1);  unsqueeze_530 = None
        mul_258: "f32[1, 256, 7, 7]" = torch.ops.aten.mul.Tensor(sub_84, unsqueeze_531);  sub_84 = unsqueeze_531 = None
        unsqueeze_532: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg435_1, -1);  arg435_1 = None
        unsqueeze_533: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_532, -1);  unsqueeze_532 = None
        mul_259: "f32[1, 256, 7, 7]" = torch.ops.aten.mul.Tensor(mul_258, unsqueeze_533);  mul_258 = unsqueeze_533 = None
        unsqueeze_534: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg436_1, -1);  arg436_1 = None
        unsqueeze_535: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_534, -1);  unsqueeze_534 = None
        add_205: "f32[1, 256, 7, 7]" = torch.ops.aten.add.Tensor(mul_259, unsqueeze_535);  mul_259 = unsqueeze_535 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:219 in forward, code: q = self.q(x).reshape(B, self.num_heads, -1, self.N).permute(0, 1, 3, 2)
        view_60: "f32[1, 8, 32, 49]" = torch.ops.aten.reshape.default(add_205, [1, 8, -1, 49]);  add_205 = None
        permute_16: "f32[1, 8, 49, 32]" = torch.ops.aten.permute.default(view_60, [0, 1, 3, 2]);  view_60 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:225 in forward, code: attn = (q @ k) * self.scale
        expand_16: "f32[1, 8, 49, 32]" = torch.ops.aten.expand.default(permute_16, [1, 8, 49, 32]);  permute_16 = None
        view_63: "f32[8, 49, 32]" = torch.ops.aten.reshape.default(expand_16, [8, 49, 32]);  expand_16 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:106 in forward, code: x = self.conv(x)
        convolution_74: "f32[1, 256, 7, 7]" = torch.ops.aten.convolution.default(add_203, arg437_1, arg438_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg437_1 = arg438_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:107 in forward, code: x = self.bn(x)
        unsqueeze_536: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg439_1, -1);  arg439_1 = None
        unsqueeze_537: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_536, -1);  unsqueeze_536 = None
        sub_85: "f32[1, 256, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_74, unsqueeze_537);  convolution_74 = unsqueeze_537 = None
        add_206: "f32[256]" = torch.ops.aten.add.Tensor(arg440_1, 1e-05);  arg440_1 = None
        rsqrt_67: "f32[256]" = torch.ops.aten.rsqrt.default(add_206);  add_206 = None
        unsqueeze_538: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_67, -1);  rsqrt_67 = None
        unsqueeze_539: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_538, -1);  unsqueeze_538 = None
        mul_260: "f32[1, 256, 7, 7]" = torch.ops.aten.mul.Tensor(sub_85, unsqueeze_539);  sub_85 = unsqueeze_539 = None
        unsqueeze_540: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg441_1, -1);  arg441_1 = None
        unsqueeze_541: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_540, -1);  unsqueeze_540 = None
        mul_261: "f32[1, 256, 7, 7]" = torch.ops.aten.mul.Tensor(mul_260, unsqueeze_541);  mul_260 = unsqueeze_541 = None
        unsqueeze_542: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg442_1, -1);  arg442_1 = None
        unsqueeze_543: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_542, -1);  unsqueeze_542 = None
        add_207: "f32[1, 256, 7, 7]" = torch.ops.aten.add.Tensor(mul_261, unsqueeze_543);  mul_261 = unsqueeze_543 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:220 in forward, code: k = self.k(x).reshape(B, self.num_heads, -1, self.N).permute(0, 1, 2, 3)
        view_61: "f32[1, 8, 32, 49]" = torch.ops.aten.reshape.default(add_207, [1, 8, -1, 49]);  add_207 = None
        permute_17: "f32[1, 8, 32, 49]" = torch.ops.aten.permute.default(view_61, [0, 1, 2, 3]);  view_61 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:225 in forward, code: attn = (q @ k) * self.scale
        expand_17: "f32[1, 8, 32, 49]" = torch.ops.aten.expand.default(permute_17, [1, 8, 32, 49]);  permute_17 = None
        view_64: "f32[8, 32, 49]" = torch.ops.aten.reshape.default(expand_17, [8, 32, 49]);  expand_17 = None
        bmm_8: "f32[8, 49, 49]" = torch.ops.aten.bmm.default(view_63, view_64);  view_63 = view_64 = None
        view_65: "f32[1, 8, 49, 49]" = torch.ops.aten.reshape.default(bmm_8, [1, 8, 49, 49]);  bmm_8 = None
        mul_266: "f32[1, 8, 49, 49]" = torch.ops.aten.mul.Tensor(view_65, 0.1767766952966369);  view_65 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:226 in forward, code: attn = attn + self.get_attention_biases(x.device)
        add_212: "f32[1, 8, 49, 49]" = torch.ops.aten.add.Tensor(mul_266, arg455_1);  mul_266 = arg455_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:227 in forward, code: attn = self.talking_head1(attn)
        convolution_77: "f32[1, 8, 49, 49]" = torch.ops.aten.convolution.default(add_212, arg456_1, arg457_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_212 = arg456_1 = arg457_1 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default = torch.ops.prims.prepare_softmax_online.default(convolution_77, -1)

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:228 in forward, code: attn = attn.softmax(dim=-1)
        getitem: "f32[1, 8, 49, 1]" = prepare_softmax_online_default[0]
        getitem_1: "f32[1, 8, 49, 1]" = prepare_softmax_online_default[1];  prepare_softmax_online_default = None
        sub_tensor: "f32[1, 8, 49, 49]" = torch.ops.aten.sub.Tensor(convolution_77, getitem);  convolution_77 = getitem = None
        exp_default: "f32[1, 8, 49, 49]" = torch.ops.aten.exp.default(sub_tensor);  sub_tensor = None
        div_4: "f32[1, 8, 49, 49]" = torch.ops.aten.div.Tensor(exp_default, getitem_1);  exp_default = getitem_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:229 in forward, code: attn = self.talking_head2(attn)
        convolution_78: "f32[1, 8, 49, 49]" = torch.ops.aten.convolution.default(div_4, arg458_1, arg459_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_4 = arg458_1 = arg459_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:231 in forward, code: x = (attn @ v).transpose(2, 3)
        expand_18: "f32[1, 8, 49, 49]" = torch.ops.aten.expand.default(convolution_78, [1, 8, 49, 49]);  convolution_78 = None
        view_66: "f32[8, 49, 49]" = torch.ops.aten.reshape.default(expand_18, [8, 49, 49]);  expand_18 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:106 in forward, code: x = self.conv(x)
        convolution_75: "f32[1, 1024, 7, 7]" = torch.ops.aten.convolution.default(add_203, arg443_1, arg444_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg443_1 = arg444_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:107 in forward, code: x = self.bn(x)
        unsqueeze_544: "f32[1024, 1]" = torch.ops.aten.unsqueeze.default(arg445_1, -1);  arg445_1 = None
        unsqueeze_545: "f32[1024, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_544, -1);  unsqueeze_544 = None
        sub_86: "f32[1, 1024, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_75, unsqueeze_545);  convolution_75 = unsqueeze_545 = None
        add_208: "f32[1024]" = torch.ops.aten.add.Tensor(arg446_1, 1e-05);  arg446_1 = None
        rsqrt_68: "f32[1024]" = torch.ops.aten.rsqrt.default(add_208);  add_208 = None
        unsqueeze_546: "f32[1024, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_68, -1);  rsqrt_68 = None
        unsqueeze_547: "f32[1024, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_546, -1);  unsqueeze_546 = None
        mul_262: "f32[1, 1024, 7, 7]" = torch.ops.aten.mul.Tensor(sub_86, unsqueeze_547);  sub_86 = unsqueeze_547 = None
        unsqueeze_548: "f32[1024, 1]" = torch.ops.aten.unsqueeze.default(arg447_1, -1);  arg447_1 = None
        unsqueeze_549: "f32[1024, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_548, -1);  unsqueeze_548 = None
        mul_263: "f32[1, 1024, 7, 7]" = torch.ops.aten.mul.Tensor(mul_262, unsqueeze_549);  mul_262 = unsqueeze_549 = None
        unsqueeze_550: "f32[1024, 1]" = torch.ops.aten.unsqueeze.default(arg448_1, -1);  arg448_1 = None
        unsqueeze_551: "f32[1024, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_550, -1);  unsqueeze_550 = None
        add_209: "f32[1, 1024, 7, 7]" = torch.ops.aten.add.Tensor(mul_263, unsqueeze_551);  mul_263 = unsqueeze_551 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:223 in forward, code: v = v.reshape(B, self.num_heads, -1, self.N).permute(0, 1, 3, 2)
        view_62: "f32[1, 8, 128, 49]" = torch.ops.aten.reshape.default(add_209, [1, 8, -1, 49])
        permute_18: "f32[1, 8, 49, 128]" = torch.ops.aten.permute.default(view_62, [0, 1, 3, 2]);  view_62 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:231 in forward, code: x = (attn @ v).transpose(2, 3)
        expand_19: "f32[1, 8, 49, 128]" = torch.ops.aten.expand.default(permute_18, [1, 8, 49, 128]);  permute_18 = None
        view_67: "f32[8, 49, 128]" = torch.ops.aten.reshape.default(expand_19, [8, 49, 128]);  expand_19 = None
        bmm_9: "f32[8, 49, 128]" = torch.ops.aten.bmm.default(view_66, view_67);  view_66 = view_67 = None
        view_68: "f32[1, 8, 49, 128]" = torch.ops.aten.reshape.default(bmm_9, [1, 8, 49, 128]);  bmm_9 = None
        permute_19: "f32[1, 8, 128, 49]" = torch.ops.aten.permute.default(view_68, [0, 1, 3, 2]);  view_68 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:232 in forward, code: x = x.reshape(B, self.dh, self.resolution[0], self.resolution[1]) + v_local
        clone_4: "f32[1, 8, 128, 49]" = torch.ops.aten.clone.default(permute_19, memory_format = torch.contiguous_format);  permute_19 = None
        view_69: "f32[1, 1024, 7, 7]" = torch.ops.aten.reshape.default(clone_4, [1, 1024, 7, 7]);  clone_4 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:106 in forward, code: x = self.conv(x)
        convolution_76: "f32[1, 1024, 7, 7]" = torch.ops.aten.convolution.default(add_209, arg449_1, arg450_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 1024);  add_209 = arg449_1 = arg450_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:107 in forward, code: x = self.bn(x)
        unsqueeze_552: "f32[1024, 1]" = torch.ops.aten.unsqueeze.default(arg451_1, -1);  arg451_1 = None
        unsqueeze_553: "f32[1024, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_552, -1);  unsqueeze_552 = None
        sub_87: "f32[1, 1024, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_76, unsqueeze_553);  convolution_76 = unsqueeze_553 = None
        add_210: "f32[1024]" = torch.ops.aten.add.Tensor(arg452_1, 1e-05);  arg452_1 = None
        rsqrt_69: "f32[1024]" = torch.ops.aten.rsqrt.default(add_210);  add_210 = None
        unsqueeze_554: "f32[1024, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_69, -1);  rsqrt_69 = None
        unsqueeze_555: "f32[1024, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_554, -1);  unsqueeze_554 = None
        mul_264: "f32[1, 1024, 7, 7]" = torch.ops.aten.mul.Tensor(sub_87, unsqueeze_555);  sub_87 = unsqueeze_555 = None
        unsqueeze_556: "f32[1024, 1]" = torch.ops.aten.unsqueeze.default(arg453_1, -1);  arg453_1 = None
        unsqueeze_557: "f32[1024, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_556, -1);  unsqueeze_556 = None
        mul_265: "f32[1, 1024, 7, 7]" = torch.ops.aten.mul.Tensor(mul_264, unsqueeze_557);  mul_264 = unsqueeze_557 = None
        unsqueeze_558: "f32[1024, 1]" = torch.ops.aten.unsqueeze.default(arg454_1, -1);  arg454_1 = None
        unsqueeze_559: "f32[1024, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_558, -1);  unsqueeze_558 = None
        add_211: "f32[1, 1024, 7, 7]" = torch.ops.aten.add.Tensor(mul_265, unsqueeze_559);  mul_265 = unsqueeze_559 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:232 in forward, code: x = x.reshape(B, self.dh, self.resolution[0], self.resolution[1]) + v_local
        add_213: "f32[1, 1024, 7, 7]" = torch.ops.aten.add.Tensor(view_69, add_211);  view_69 = add_211 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_267: "f32[1, 1024, 7, 7]" = torch.ops.aten.mul.Tensor(add_213, 0.5)
        mul_268: "f32[1, 1024, 7, 7]" = torch.ops.aten.mul.Tensor(add_213, 0.7071067811865476);  add_213 = None
        erf_32: "f32[1, 1024, 7, 7]" = torch.ops.aten.erf.default(mul_268);  mul_268 = None
        add_214: "f32[1, 1024, 7, 7]" = torch.ops.aten.add.Tensor(erf_32, 1);  erf_32 = None
        mul_269: "f32[1, 1024, 7, 7]" = torch.ops.aten.mul.Tensor(mul_267, add_214);  mul_267 = add_214 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:106 in forward, code: x = self.conv(x)
        convolution_79: "f32[1, 176, 7, 7]" = torch.ops.aten.convolution.default(mul_269, arg460_1, arg461_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_269 = arg460_1 = arg461_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:107 in forward, code: x = self.bn(x)
        unsqueeze_560: "f32[176, 1]" = torch.ops.aten.unsqueeze.default(arg462_1, -1);  arg462_1 = None
        unsqueeze_561: "f32[176, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_560, -1);  unsqueeze_560 = None
        sub_89: "f32[1, 176, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_79, unsqueeze_561);  convolution_79 = unsqueeze_561 = None
        add_215: "f32[176]" = torch.ops.aten.add.Tensor(arg463_1, 1e-05);  arg463_1 = None
        rsqrt_70: "f32[176]" = torch.ops.aten.rsqrt.default(add_215);  add_215 = None
        unsqueeze_562: "f32[176, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_70, -1);  rsqrt_70 = None
        unsqueeze_563: "f32[176, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_562, -1);  unsqueeze_562 = None
        mul_270: "f32[1, 176, 7, 7]" = torch.ops.aten.mul.Tensor(sub_89, unsqueeze_563);  sub_89 = unsqueeze_563 = None
        unsqueeze_564: "f32[176, 1]" = torch.ops.aten.unsqueeze.default(arg464_1, -1);  arg464_1 = None
        unsqueeze_565: "f32[176, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_564, -1);  unsqueeze_564 = None
        mul_271: "f32[1, 176, 7, 7]" = torch.ops.aten.mul.Tensor(mul_270, unsqueeze_565);  mul_270 = unsqueeze_565 = None
        unsqueeze_566: "f32[176, 1]" = torch.ops.aten.unsqueeze.default(arg465_1, -1);  arg465_1 = None
        unsqueeze_567: "f32[176, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_566, -1);  unsqueeze_566 = None
        add_216: "f32[1, 176, 7, 7]" = torch.ops.aten.add.Tensor(mul_271, unsqueeze_567);  mul_271 = unsqueeze_567 = None

        # File: /workspace/work/survey/deps/timm/layers/layer_scale.py:52 in forward, code: gamma = self.gamma.view(1, -1, 1, 1)
        view_70: "f32[1, 176, 1, 1]" = torch.ops.aten.reshape.default(arg466_1, [1, -1, 1, 1]);  arg466_1 = None

        # File: /workspace/work/survey/deps/timm/layers/layer_scale.py:53 in forward, code: return x.mul_(gamma) if self.inplace else x * gamma
        mul_272: "f32[1, 176, 7, 7]" = torch.ops.aten.mul.Tensor(add_216, view_70);  add_216 = view_70 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:540 in forward, code: x = x + self.drop_path1(self.ls1(self.token_mixer(x)))
        add_217: "f32[1, 176, 7, 7]" = torch.ops.aten.add.Tensor(add_203, mul_272);  add_203 = mul_272 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_80: "f32[1, 704, 7, 7]" = torch.ops.aten.convolution.default(add_217, arg467_1, arg468_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg467_1 = arg468_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_568: "f32[704, 1]" = torch.ops.aten.unsqueeze.default(arg469_1, -1);  arg469_1 = None
        unsqueeze_569: "f32[704, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_568, -1);  unsqueeze_568 = None
        sub_90: "f32[1, 704, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_80, unsqueeze_569);  convolution_80 = unsqueeze_569 = None
        add_218: "f32[704]" = torch.ops.aten.add.Tensor(arg470_1, 1e-05);  arg470_1 = None
        rsqrt_71: "f32[704]" = torch.ops.aten.rsqrt.default(add_218);  add_218 = None
        unsqueeze_570: "f32[704, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_71, -1);  rsqrt_71 = None
        unsqueeze_571: "f32[704, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_570, -1);  unsqueeze_570 = None
        mul_273: "f32[1, 704, 7, 7]" = torch.ops.aten.mul.Tensor(sub_90, unsqueeze_571);  sub_90 = unsqueeze_571 = None
        unsqueeze_572: "f32[704, 1]" = torch.ops.aten.unsqueeze.default(arg471_1, -1);  arg471_1 = None
        unsqueeze_573: "f32[704, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_572, -1);  unsqueeze_572 = None
        mul_274: "f32[1, 704, 7, 7]" = torch.ops.aten.mul.Tensor(mul_273, unsqueeze_573);  mul_273 = unsqueeze_573 = None
        unsqueeze_574: "f32[704, 1]" = torch.ops.aten.unsqueeze.default(arg472_1, -1);  arg472_1 = None
        unsqueeze_575: "f32[704, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_574, -1);  unsqueeze_574 = None
        add_219: "f32[1, 704, 7, 7]" = torch.ops.aten.add.Tensor(mul_274, unsqueeze_575);  mul_274 = unsqueeze_575 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_275: "f32[1, 704, 7, 7]" = torch.ops.aten.mul.Tensor(add_219, 0.5)
        mul_276: "f32[1, 704, 7, 7]" = torch.ops.aten.mul.Tensor(add_219, 0.7071067811865476);  add_219 = None
        erf_33: "f32[1, 704, 7, 7]" = torch.ops.aten.erf.default(mul_276);  mul_276 = None
        add_220: "f32[1, 704, 7, 7]" = torch.ops.aten.add.Tensor(erf_33, 1);  erf_33 = None
        mul_277: "f32[1, 704, 7, 7]" = torch.ops.aten.mul.Tensor(mul_275, add_220);  mul_275 = add_220 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_81: "f32[1, 704, 7, 7]" = torch.ops.aten.convolution.default(mul_277, arg473_1, arg474_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 704);  mul_277 = arg473_1 = arg474_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_576: "f32[704, 1]" = torch.ops.aten.unsqueeze.default(arg475_1, -1);  arg475_1 = None
        unsqueeze_577: "f32[704, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_576, -1);  unsqueeze_576 = None
        sub_91: "f32[1, 704, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_81, unsqueeze_577);  convolution_81 = unsqueeze_577 = None
        add_221: "f32[704]" = torch.ops.aten.add.Tensor(arg476_1, 1e-05);  arg476_1 = None
        rsqrt_72: "f32[704]" = torch.ops.aten.rsqrt.default(add_221);  add_221 = None
        unsqueeze_578: "f32[704, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_72, -1);  rsqrt_72 = None
        unsqueeze_579: "f32[704, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_578, -1);  unsqueeze_578 = None
        mul_278: "f32[1, 704, 7, 7]" = torch.ops.aten.mul.Tensor(sub_91, unsqueeze_579);  sub_91 = unsqueeze_579 = None
        unsqueeze_580: "f32[704, 1]" = torch.ops.aten.unsqueeze.default(arg477_1, -1);  arg477_1 = None
        unsqueeze_581: "f32[704, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_580, -1);  unsqueeze_580 = None
        mul_279: "f32[1, 704, 7, 7]" = torch.ops.aten.mul.Tensor(mul_278, unsqueeze_581);  mul_278 = unsqueeze_581 = None
        unsqueeze_582: "f32[704, 1]" = torch.ops.aten.unsqueeze.default(arg478_1, -1);  arg478_1 = None
        unsqueeze_583: "f32[704, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_582, -1);  unsqueeze_582 = None
        add_222: "f32[1, 704, 7, 7]" = torch.ops.aten.add.Tensor(mul_279, unsqueeze_583);  mul_279 = unsqueeze_583 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_280: "f32[1, 704, 7, 7]" = torch.ops.aten.mul.Tensor(add_222, 0.5)
        mul_281: "f32[1, 704, 7, 7]" = torch.ops.aten.mul.Tensor(add_222, 0.7071067811865476);  add_222 = None
        erf_34: "f32[1, 704, 7, 7]" = torch.ops.aten.erf.default(mul_281);  mul_281 = None
        add_223: "f32[1, 704, 7, 7]" = torch.ops.aten.add.Tensor(erf_34, 1);  erf_34 = None
        mul_282: "f32[1, 704, 7, 7]" = torch.ops.aten.mul.Tensor(mul_280, add_223);  mul_280 = add_223 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:106 in forward, code: x = self.conv(x)
        convolution_82: "f32[1, 176, 7, 7]" = torch.ops.aten.convolution.default(mul_282, arg479_1, arg480_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_282 = arg479_1 = arg480_1 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:107 in forward, code: x = self.bn(x)
        unsqueeze_584: "f32[176, 1]" = torch.ops.aten.unsqueeze.default(arg481_1, -1);  arg481_1 = None
        unsqueeze_585: "f32[176, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_584, -1);  unsqueeze_584 = None
        sub_92: "f32[1, 176, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_82, unsqueeze_585);  convolution_82 = unsqueeze_585 = None
        add_224: "f32[176]" = torch.ops.aten.add.Tensor(arg482_1, 1e-05);  arg482_1 = None
        rsqrt_73: "f32[176]" = torch.ops.aten.rsqrt.default(add_224);  add_224 = None
        unsqueeze_586: "f32[176, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_73, -1);  rsqrt_73 = None
        unsqueeze_587: "f32[176, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_586, -1);  unsqueeze_586 = None
        mul_283: "f32[1, 176, 7, 7]" = torch.ops.aten.mul.Tensor(sub_92, unsqueeze_587);  sub_92 = unsqueeze_587 = None
        unsqueeze_588: "f32[176, 1]" = torch.ops.aten.unsqueeze.default(arg483_1, -1);  arg483_1 = None
        unsqueeze_589: "f32[176, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_588, -1);  unsqueeze_588 = None
        mul_284: "f32[1, 176, 7, 7]" = torch.ops.aten.mul.Tensor(mul_283, unsqueeze_589);  mul_283 = unsqueeze_589 = None
        unsqueeze_590: "f32[176, 1]" = torch.ops.aten.unsqueeze.default(arg484_1, -1);  arg484_1 = None
        unsqueeze_591: "f32[176, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_590, -1);  unsqueeze_590 = None
        add_225: "f32[1, 176, 7, 7]" = torch.ops.aten.add.Tensor(mul_284, unsqueeze_591);  mul_284 = unsqueeze_591 = None

        # File: /workspace/work/survey/deps/timm/layers/layer_scale.py:52 in forward, code: gamma = self.gamma.view(1, -1, 1, 1)
        view_71: "f32[1, 176, 1, 1]" = torch.ops.aten.reshape.default(arg485_1, [1, -1, 1, 1]);  arg485_1 = None

        # File: /workspace/work/survey/deps/timm/layers/layer_scale.py:53 in forward, code: return x.mul_(gamma) if self.inplace else x * gamma
        mul_285: "f32[1, 176, 7, 7]" = torch.ops.aten.mul.Tensor(add_225, view_71);  add_225 = view_71 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:541 in forward, code: x = x + self.drop_path2(self.ls2(self.mlp(x)))
        add_226: "f32[1, 176, 7, 7]" = torch.ops.aten.add.Tensor(add_217, mul_285);  add_217 = mul_285 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:861 in forward_features, code: x = self.norm(x)
        unsqueeze_592: "f32[176, 1]" = torch.ops.aten.unsqueeze.default(arg486_1, -1);  arg486_1 = None
        unsqueeze_593: "f32[176, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_592, -1);  unsqueeze_592 = None
        sub_93: "f32[1, 176, 7, 7]" = torch.ops.aten.sub.Tensor(add_226, unsqueeze_593);  add_226 = unsqueeze_593 = None
        add_227: "f32[176]" = torch.ops.aten.add.Tensor(arg487_1, 1e-05);  arg487_1 = None
        rsqrt_74: "f32[176]" = torch.ops.aten.rsqrt.default(add_227);  add_227 = None
        unsqueeze_594: "f32[176, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_74, -1);  rsqrt_74 = None
        unsqueeze_595: "f32[176, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_594, -1);  unsqueeze_594 = None
        mul_286: "f32[1, 176, 7, 7]" = torch.ops.aten.mul.Tensor(sub_93, unsqueeze_595);  sub_93 = unsqueeze_595 = None
        unsqueeze_596: "f32[176, 1]" = torch.ops.aten.unsqueeze.default(arg488_1, -1);  arg488_1 = None
        unsqueeze_597: "f32[176, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_596, -1);  unsqueeze_596 = None
        mul_287: "f32[1, 176, 7, 7]" = torch.ops.aten.mul.Tensor(mul_286, unsqueeze_597);  mul_286 = unsqueeze_597 = None
        unsqueeze_598: "f32[176, 1]" = torch.ops.aten.unsqueeze.default(arg489_1, -1);  arg489_1 = None
        unsqueeze_599: "f32[176, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_598, -1);  unsqueeze_598 = None
        add_228: "f32[1, 176, 7, 7]" = torch.ops.aten.add.Tensor(mul_287, unsqueeze_599);  mul_287 = unsqueeze_599 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:866 in forward_head, code: x = x.mean(dim=(2, 3))
        mean: "f32[1, 176]" = torch.ops.aten.mean.dim(add_228, [2, 3]);  add_228 = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:872 in forward_head, code: x, x_dist = self.head(x), self.head_dist(x)
        permute_20: "f32[176, 1000]" = torch.ops.aten.permute.default(arg490_1, [1, 0]);  arg490_1 = None
        mm_default_1: "f32[1, 1000]" = torch.ops.aten.mm.default(mean, permute_20);  permute_20 = None
        add_tensor_1: "f32[1, 1000]" = torch.ops.aten.add.Tensor(arg491_1, mm_default_1);  arg491_1 = mm_default_1 = None
        permute_21: "f32[176, 1000]" = torch.ops.aten.permute.default(arg492_1, [1, 0]);  arg492_1 = None
        mm_default: "f32[1, 1000]" = torch.ops.aten.mm.default(mean, permute_21);  mean = permute_21 = None
        add_tensor: "f32[1, 1000]" = torch.ops.aten.add.Tensor(arg493_1, mm_default);  arg493_1 = mm_default = None

        # File: /workspace/work/survey/deps/timm/models/efficientformer_v2.py:878 in forward_head, code: return (x + x_dist) / 2
        add_229: "f32[1, 1000]" = torch.ops.aten.add.Tensor(add_tensor_1, add_tensor);  add_tensor_1 = add_tensor = None
        div_5: "f32[1, 1000]" = torch.ops.aten.div.Tensor(add_229, 2);  add_229 = None
        return (div_5,)

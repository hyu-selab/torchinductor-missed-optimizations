class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[8, 3, 3, 3]", arg1_1: "f32[1, 3, 224, 224]", arg2_1: "f32[8]", arg3_1: "f32[8]", arg4_1: "f32[8]", arg5_1: "f32[8]", arg6_1: "f32[4, 8, 1, 1]", arg7_1: "f32[4]", arg8_1: "f32[4]", arg9_1: "f32[4]", arg10_1: "f32[4]", arg11_1: "f32[4, 1, 3, 3]", arg12_1: "f32[4]", arg13_1: "f32[4]", arg14_1: "f32[4]", arg15_1: "f32[4]", arg16_1: "f32[4]", arg17_1: "f32[4]", arg18_1: "f32[4]", arg19_1: "f32[4]", arg20_1: "f32[8, 4, 1, 1]", arg21_1: "f32[8]", arg22_1: "f32[8]", arg23_1: "f32[8]", arg24_1: "f32[8]", arg25_1: "f32[8, 1, 3, 3]", arg26_1: "f32[8]", arg27_1: "f32[8]", arg28_1: "f32[8]", arg29_1: "f32[8]", arg30_1: "f32[8]", arg31_1: "f32[8]", arg32_1: "f32[8]", arg33_1: "f32[8]", arg34_1: "f32[12, 8, 1, 1]", arg35_1: "f32[12]", arg36_1: "f32[12]", arg37_1: "f32[12]", arg38_1: "f32[12]", arg39_1: "f32[12, 1, 3, 3]", arg40_1: "f32[12]", arg41_1: "f32[12]", arg42_1: "f32[12]", arg43_1: "f32[12]", arg44_1: "f32[12]", arg45_1: "f32[12]", arg46_1: "f32[12]", arg47_1: "f32[12]", arg48_1: "f32[12, 1, 3, 3]", arg49_1: "f32[12]", arg50_1: "f32[12]", arg51_1: "f32[12]", arg52_1: "f32[12]", arg53_1: "f32[12, 12, 1, 1]", arg54_1: "f32[12]", arg55_1: "f32[12]", arg56_1: "f32[12]", arg57_1: "f32[12]", arg58_1: "f32[12, 1, 3, 3]", arg59_1: "f32[12]", arg60_1: "f32[12]", arg61_1: "f32[12]", arg62_1: "f32[12]", arg63_1: "f32[12]", arg64_1: "f32[12]", arg65_1: "f32[12]", arg66_1: "f32[12]", arg67_1: "f32[8, 1, 3, 3]", arg68_1: "f32[8]", arg69_1: "f32[8]", arg70_1: "f32[8]", arg71_1: "f32[8]", arg72_1: "f32[12, 8, 1, 1]", arg73_1: "f32[12]", arg74_1: "f32[12]", arg75_1: "f32[12]", arg76_1: "f32[12]", arg77_1: "f32[20, 12, 1, 1]", arg78_1: "f32[20]", arg79_1: "f32[20]", arg80_1: "f32[20]", arg81_1: "f32[20]", arg82_1: "f32[20, 1, 3, 3]", arg83_1: "f32[20]", arg84_1: "f32[20]", arg85_1: "f32[20]", arg86_1: "f32[20]", arg87_1: "f32[20]", arg88_1: "f32[20]", arg89_1: "f32[20]", arg90_1: "f32[20]", arg91_1: "f32[12, 20, 1, 1]", arg92_1: "f32[12]", arg93_1: "f32[12]", arg94_1: "f32[12]", arg95_1: "f32[12]", arg96_1: "f32[12, 1, 3, 3]", arg97_1: "f32[12]", arg98_1: "f32[12]", arg99_1: "f32[12]", arg100_1: "f32[12]", arg101_1: "f32[12]", arg102_1: "f32[12]", arg103_1: "f32[12]", arg104_1: "f32[12]", arg105_1: "f32[20, 12, 1, 1]", arg106_1: "f32[20]", arg107_1: "f32[20]", arg108_1: "f32[20]", arg109_1: "f32[20]", arg110_1: "f32[20, 1, 3, 3]", arg111_1: "f32[20]", arg112_1: "f32[20]", arg113_1: "f32[20]", arg114_1: "f32[20]", arg115_1: "f32[20]", arg116_1: "f32[20]", arg117_1: "f32[20]", arg118_1: "f32[20]", arg119_1: "f32[20, 1, 5, 5]", arg120_1: "f32[20]", arg121_1: "f32[20]", arg122_1: "f32[20]", arg123_1: "f32[20]", arg124_1: "f32[8, 20, 1, 1]", arg125_1: "f32[8]", arg126_1: "f32[20, 8, 1, 1]", arg127_1: "f32[20]", arg128_1: "f32[20, 20, 1, 1]", arg129_1: "f32[20]", arg130_1: "f32[20]", arg131_1: "f32[20]", arg132_1: "f32[20]", arg133_1: "f32[20, 1, 3, 3]", arg134_1: "f32[20]", arg135_1: "f32[20]", arg136_1: "f32[20]", arg137_1: "f32[20]", arg138_1: "f32[20]", arg139_1: "f32[20]", arg140_1: "f32[20]", arg141_1: "f32[20]", arg142_1: "f32[12, 1, 5, 5]", arg143_1: "f32[12]", arg144_1: "f32[12]", arg145_1: "f32[12]", arg146_1: "f32[12]", arg147_1: "f32[20, 12, 1, 1]", arg148_1: "f32[20]", arg149_1: "f32[20]", arg150_1: "f32[20]", arg151_1: "f32[20]", arg152_1: "f32[32, 20, 1, 1]", arg153_1: "f32[32]", arg154_1: "f32[32]", arg155_1: "f32[32]", arg156_1: "f32[32]", arg157_1: "f32[32, 1, 3, 3]", arg158_1: "f32[32]", arg159_1: "f32[32]", arg160_1: "f32[32]", arg161_1: "f32[32]", arg162_1: "f32[32]", arg163_1: "f32[32]", arg164_1: "f32[32]", arg165_1: "f32[32]", arg166_1: "f32[8, 32, 1, 1]", arg167_1: "f32[8]", arg168_1: "f32[32, 8, 1, 1]", arg169_1: "f32[32]", arg170_1: "f32[20, 32, 1, 1]", arg171_1: "f32[20]", arg172_1: "f32[20]", arg173_1: "f32[20]", arg174_1: "f32[20]", arg175_1: "f32[20, 1, 3, 3]", arg176_1: "f32[20]", arg177_1: "f32[20]", arg178_1: "f32[20]", arg179_1: "f32[20]", arg180_1: "f32[20]", arg181_1: "f32[20]", arg182_1: "f32[20]", arg183_1: "f32[20]", arg184_1: "f32[60, 20, 1, 1]", arg185_1: "f32[60]", arg186_1: "f32[60]", arg187_1: "f32[60]", arg188_1: "f32[60]", arg189_1: "f32[60, 1, 3, 3]", arg190_1: "f32[60]", arg191_1: "f32[60]", arg192_1: "f32[60]", arg193_1: "f32[60]", arg194_1: "f32[60]", arg195_1: "f32[60]", arg196_1: "f32[60]", arg197_1: "f32[60]", arg198_1: "f32[60, 1, 3, 3]", arg199_1: "f32[60]", arg200_1: "f32[60]", arg201_1: "f32[60]", arg202_1: "f32[60]", arg203_1: "f32[40, 60, 1, 1]", arg204_1: "f32[40]", arg205_1: "f32[40]", arg206_1: "f32[40]", arg207_1: "f32[40]", arg208_1: "f32[40, 1, 3, 3]", arg209_1: "f32[40]", arg210_1: "f32[40]", arg211_1: "f32[40]", arg212_1: "f32[40]", arg213_1: "f32[40]", arg214_1: "f32[40]", arg215_1: "f32[40]", arg216_1: "f32[40]", arg217_1: "f32[20, 1, 3, 3]", arg218_1: "f32[20]", arg219_1: "f32[20]", arg220_1: "f32[20]", arg221_1: "f32[20]", arg222_1: "f32[40, 20, 1, 1]", arg223_1: "f32[40]", arg224_1: "f32[40]", arg225_1: "f32[40]", arg226_1: "f32[40]", arg227_1: "f32[52, 40, 1, 1]", arg228_1: "f32[52]", arg229_1: "f32[52]", arg230_1: "f32[52]", arg231_1: "f32[52]", arg232_1: "f32[52, 1, 3, 3]", arg233_1: "f32[52]", arg234_1: "f32[52]", arg235_1: "f32[52]", arg236_1: "f32[52]", arg237_1: "f32[52]", arg238_1: "f32[52]", arg239_1: "f32[52]", arg240_1: "f32[52]", arg241_1: "f32[40, 52, 1, 1]", arg242_1: "f32[40]", arg243_1: "f32[40]", arg244_1: "f32[40]", arg245_1: "f32[40]", arg246_1: "f32[40, 1, 3, 3]", arg247_1: "f32[40]", arg248_1: "f32[40]", arg249_1: "f32[40]", arg250_1: "f32[40]", arg251_1: "f32[40]", arg252_1: "f32[40]", arg253_1: "f32[40]", arg254_1: "f32[40]", arg255_1: "f32[60, 40, 1, 1]", arg256_1: "f32[60]", arg257_1: "f32[60]", arg258_1: "f32[60]", arg259_1: "f32[60]", arg260_1: "f32[60, 1, 3, 3]", arg261_1: "f32[60]", arg262_1: "f32[60]", arg263_1: "f32[60]", arg264_1: "f32[60]", arg265_1: "f32[60]", arg266_1: "f32[60]", arg267_1: "f32[60]", arg268_1: "f32[60]", arg269_1: "f32[40, 60, 1, 1]", arg270_1: "f32[40]", arg271_1: "f32[40]", arg272_1: "f32[40]", arg273_1: "f32[40]", arg274_1: "f32[40, 1, 3, 3]", arg275_1: "f32[40]", arg276_1: "f32[40]", arg277_1: "f32[40]", arg278_1: "f32[40]", arg279_1: "f32[40]", arg280_1: "f32[40]", arg281_1: "f32[40]", arg282_1: "f32[40]", arg283_1: "f32[60, 40, 1, 1]", arg284_1: "f32[60]", arg285_1: "f32[60]", arg286_1: "f32[60]", arg287_1: "f32[60]", arg288_1: "f32[60, 1, 3, 3]", arg289_1: "f32[60]", arg290_1: "f32[60]", arg291_1: "f32[60]", arg292_1: "f32[60]", arg293_1: "f32[60]", arg294_1: "f32[60]", arg295_1: "f32[60]", arg296_1: "f32[60]", arg297_1: "f32[40, 60, 1, 1]", arg298_1: "f32[40]", arg299_1: "f32[40]", arg300_1: "f32[40]", arg301_1: "f32[40]", arg302_1: "f32[40, 1, 3, 3]", arg303_1: "f32[40]", arg304_1: "f32[40]", arg305_1: "f32[40]", arg306_1: "f32[40]", arg307_1: "f32[40]", arg308_1: "f32[40]", arg309_1: "f32[40]", arg310_1: "f32[40]", arg311_1: "f32[120, 40, 1, 1]", arg312_1: "f32[120]", arg313_1: "f32[120]", arg314_1: "f32[120]", arg315_1: "f32[120]", arg316_1: "f32[120, 1, 3, 3]", arg317_1: "f32[120]", arg318_1: "f32[120]", arg319_1: "f32[120]", arg320_1: "f32[120]", arg321_1: "f32[120]", arg322_1: "f32[120]", arg323_1: "f32[120]", arg324_1: "f32[120]", arg325_1: "f32[32, 120, 1, 1]", arg326_1: "f32[32]", arg327_1: "f32[120, 32, 1, 1]", arg328_1: "f32[120]", arg329_1: "f32[56, 120, 1, 1]", arg330_1: "f32[56]", arg331_1: "f32[56]", arg332_1: "f32[56]", arg333_1: "f32[56]", arg334_1: "f32[56, 1, 3, 3]", arg335_1: "f32[56]", arg336_1: "f32[56]", arg337_1: "f32[56]", arg338_1: "f32[56]", arg339_1: "f32[56]", arg340_1: "f32[56]", arg341_1: "f32[56]", arg342_1: "f32[56]", arg343_1: "f32[40, 1, 3, 3]", arg344_1: "f32[40]", arg345_1: "f32[40]", arg346_1: "f32[40]", arg347_1: "f32[40]", arg348_1: "f32[56, 40, 1, 1]", arg349_1: "f32[56]", arg350_1: "f32[56]", arg351_1: "f32[56]", arg352_1: "f32[56]", arg353_1: "f32[168, 56, 1, 1]", arg354_1: "f32[168]", arg355_1: "f32[168]", arg356_1: "f32[168]", arg357_1: "f32[168]", arg358_1: "f32[168, 1, 3, 3]", arg359_1: "f32[168]", arg360_1: "f32[168]", arg361_1: "f32[168]", arg362_1: "f32[168]", arg363_1: "f32[168]", arg364_1: "f32[168]", arg365_1: "f32[168]", arg366_1: "f32[168]", arg367_1: "f32[44, 168, 1, 1]", arg368_1: "f32[44]", arg369_1: "f32[168, 44, 1, 1]", arg370_1: "f32[168]", arg371_1: "f32[56, 168, 1, 1]", arg372_1: "f32[56]", arg373_1: "f32[56]", arg374_1: "f32[56]", arg375_1: "f32[56]", arg376_1: "f32[56, 1, 3, 3]", arg377_1: "f32[56]", arg378_1: "f32[56]", arg379_1: "f32[56]", arg380_1: "f32[56]", arg381_1: "f32[56]", arg382_1: "f32[56]", arg383_1: "f32[56]", arg384_1: "f32[56]", arg385_1: "f32[168, 56, 1, 1]", arg386_1: "f32[168]", arg387_1: "f32[168]", arg388_1: "f32[168]", arg389_1: "f32[168]", arg390_1: "f32[168, 1, 3, 3]", arg391_1: "f32[168]", arg392_1: "f32[168]", arg393_1: "f32[168]", arg394_1: "f32[168]", arg395_1: "f32[168]", arg396_1: "f32[168]", arg397_1: "f32[168]", arg398_1: "f32[168]", arg399_1: "f32[168, 1, 5, 5]", arg400_1: "f32[168]", arg401_1: "f32[168]", arg402_1: "f32[168]", arg403_1: "f32[168]", arg404_1: "f32[44, 168, 1, 1]", arg405_1: "f32[44]", arg406_1: "f32[168, 44, 1, 1]", arg407_1: "f32[168]", arg408_1: "f32[80, 168, 1, 1]", arg409_1: "f32[80]", arg410_1: "f32[80]", arg411_1: "f32[80]", arg412_1: "f32[80]", arg413_1: "f32[80, 1, 3, 3]", arg414_1: "f32[80]", arg415_1: "f32[80]", arg416_1: "f32[80]", arg417_1: "f32[80]", arg418_1: "f32[80]", arg419_1: "f32[80]", arg420_1: "f32[80]", arg421_1: "f32[80]", arg422_1: "f32[56, 1, 5, 5]", arg423_1: "f32[56]", arg424_1: "f32[56]", arg425_1: "f32[56]", arg426_1: "f32[56]", arg427_1: "f32[80, 56, 1, 1]", arg428_1: "f32[80]", arg429_1: "f32[80]", arg430_1: "f32[80]", arg431_1: "f32[80]", arg432_1: "f32[240, 80, 1, 1]", arg433_1: "f32[240]", arg434_1: "f32[240]", arg435_1: "f32[240]", arg436_1: "f32[240]", arg437_1: "f32[240, 1, 3, 3]", arg438_1: "f32[240]", arg439_1: "f32[240]", arg440_1: "f32[240]", arg441_1: "f32[240]", arg442_1: "f32[240]", arg443_1: "f32[240]", arg444_1: "f32[240]", arg445_1: "f32[240]", arg446_1: "f32[80, 240, 1, 1]", arg447_1: "f32[80]", arg448_1: "f32[80]", arg449_1: "f32[80]", arg450_1: "f32[80]", arg451_1: "f32[80, 1, 3, 3]", arg452_1: "f32[80]", arg453_1: "f32[80]", arg454_1: "f32[80]", arg455_1: "f32[80]", arg456_1: "f32[80]", arg457_1: "f32[80]", arg458_1: "f32[80]", arg459_1: "f32[80]", arg460_1: "f32[240, 80, 1, 1]", arg461_1: "f32[240]", arg462_1: "f32[240]", arg463_1: "f32[240]", arg464_1: "f32[240]", arg465_1: "f32[240, 1, 3, 3]", arg466_1: "f32[240]", arg467_1: "f32[240]", arg468_1: "f32[240]", arg469_1: "f32[240]", arg470_1: "f32[240]", arg471_1: "f32[240]", arg472_1: "f32[240]", arg473_1: "f32[240]", arg474_1: "f32[60, 240, 1, 1]", arg475_1: "f32[60]", arg476_1: "f32[240, 60, 1, 1]", arg477_1: "f32[240]", arg478_1: "f32[80, 240, 1, 1]", arg479_1: "f32[80]", arg480_1: "f32[80]", arg481_1: "f32[80]", arg482_1: "f32[80]", arg483_1: "f32[80, 1, 3, 3]", arg484_1: "f32[80]", arg485_1: "f32[80]", arg486_1: "f32[80]", arg487_1: "f32[80]", arg488_1: "f32[80]", arg489_1: "f32[80]", arg490_1: "f32[80]", arg491_1: "f32[80]", arg492_1: "f32[240, 80, 1, 1]", arg493_1: "f32[240]", arg494_1: "f32[240]", arg495_1: "f32[240]", arg496_1: "f32[240]", arg497_1: "f32[240, 1, 3, 3]", arg498_1: "f32[240]", arg499_1: "f32[240]", arg500_1: "f32[240]", arg501_1: "f32[240]", arg502_1: "f32[240]", arg503_1: "f32[240]", arg504_1: "f32[240]", arg505_1: "f32[240]", arg506_1: "f32[80, 240, 1, 1]", arg507_1: "f32[80]", arg508_1: "f32[80]", arg509_1: "f32[80]", arg510_1: "f32[80]", arg511_1: "f32[80, 1, 3, 3]", arg512_1: "f32[80]", arg513_1: "f32[80]", arg514_1: "f32[80]", arg515_1: "f32[80]", arg516_1: "f32[80]", arg517_1: "f32[80]", arg518_1: "f32[80]", arg519_1: "f32[80]", arg520_1: "f32[240, 80, 1, 1]", arg521_1: "f32[240]", arg522_1: "f32[240]", arg523_1: "f32[240]", arg524_1: "f32[240]", arg525_1: "f32[240, 1, 3, 3]", arg526_1: "f32[240]", arg527_1: "f32[240]", arg528_1: "f32[240]", arg529_1: "f32[240]", arg530_1: "f32[240]", arg531_1: "f32[240]", arg532_1: "f32[240]", arg533_1: "f32[240]", arg534_1: "f32[60, 240, 1, 1]", arg535_1: "f32[60]", arg536_1: "f32[240, 60, 1, 1]", arg537_1: "f32[240]", arg538_1: "f32[80, 240, 1, 1]", arg539_1: "f32[80]", arg540_1: "f32[80]", arg541_1: "f32[80]", arg542_1: "f32[80]", arg543_1: "f32[80, 1, 3, 3]", arg544_1: "f32[80]", arg545_1: "f32[80]", arg546_1: "f32[80]", arg547_1: "f32[80]", arg548_1: "f32[80]", arg549_1: "f32[80]", arg550_1: "f32[80]", arg551_1: "f32[80]", arg552_1: "f32[480, 80, 1, 1]", arg553_1: "f32[480]", arg554_1: "f32[480]", arg555_1: "f32[480]", arg556_1: "f32[480]", arg557_1: "f32[1280, 480, 1, 1]", arg558_1: "f32[1280]", arg559_1: "f32[1000, 1280]", arg560_1: "f32[1000]"):
        # File: /workspace/work/survey/deps/timm/models/repghost.py:417 in forward_features, code: x = self.conv_stem(x)
        convolution: "f32[1, 8, 112, 112]" = torch.ops.aten.convolution.default(arg1_1, arg0_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 1);  arg1_1 = arg0_1 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:418 in forward_features, code: x = self.bn1(x)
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

        # File: /workspace/work/survey/deps/timm/models/repghost.py:419 in forward_features, code: x = self.act1(x)
        relu: "f32[1, 8, 112, 112]" = torch.ops.aten.relu.default(add_1);  add_1 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:71 in forward, code: x1 = self.primary_conv(x)
        convolution_1: "f32[1, 4, 112, 112]" = torch.ops.aten.convolution.default(relu, arg6_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg6_1 = None
        add_2: "f32[4]" = torch.ops.aten.add.Tensor(arg8_1, 1e-05);  arg8_1 = None
        rsqrt_1: "f32[4]" = torch.ops.aten.rsqrt.default(add_2);  add_2 = None
        unsqueeze_8: "f32[4, 1]" = torch.ops.aten.unsqueeze.default(arg7_1, -1);  arg7_1 = None
        unsqueeze_9: "f32[4, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_8, -1);  unsqueeze_8 = None
        unsqueeze_10: "f32[4, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_1, -1);  rsqrt_1 = None
        unsqueeze_11: "f32[4, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_10, -1);  unsqueeze_10 = None
        sub_1: "f32[1, 4, 112, 112]" = torch.ops.aten.sub.Tensor(convolution_1, unsqueeze_9);  convolution_1 = unsqueeze_9 = None
        mul_2: "f32[1, 4, 112, 112]" = torch.ops.aten.mul.Tensor(sub_1, unsqueeze_11);  sub_1 = unsqueeze_11 = None
        unsqueeze_12: "f32[4, 1]" = torch.ops.aten.unsqueeze.default(arg9_1, -1);  arg9_1 = None
        unsqueeze_13: "f32[4, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_12, -1);  unsqueeze_12 = None
        mul_3: "f32[1, 4, 112, 112]" = torch.ops.aten.mul.Tensor(mul_2, unsqueeze_13);  mul_2 = unsqueeze_13 = None
        unsqueeze_14: "f32[4, 1]" = torch.ops.aten.unsqueeze.default(arg10_1, -1);  arg10_1 = None
        unsqueeze_15: "f32[4, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_14, -1);  unsqueeze_14 = None
        add_3: "f32[1, 4, 112, 112]" = torch.ops.aten.add.Tensor(mul_3, unsqueeze_15);  mul_3 = unsqueeze_15 = None
        relu_1: "f32[1, 4, 112, 112]" = torch.ops.aten.relu.default(add_3);  add_3 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:72 in forward, code: x2 = self.cheap_operation(x1)
        convolution_2: "f32[1, 4, 112, 112]" = torch.ops.aten.convolution.default(relu_1, arg11_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 4);  arg11_1 = None
        add_4: "f32[4]" = torch.ops.aten.add.Tensor(arg13_1, 1e-05);  arg13_1 = None
        rsqrt_2: "f32[4]" = torch.ops.aten.rsqrt.default(add_4);  add_4 = None
        unsqueeze_16: "f32[4, 1]" = torch.ops.aten.unsqueeze.default(arg12_1, -1);  arg12_1 = None
        unsqueeze_17: "f32[4, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_16, -1);  unsqueeze_16 = None
        unsqueeze_18: "f32[4, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_2, -1);  rsqrt_2 = None
        unsqueeze_19: "f32[4, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_18, -1);  unsqueeze_18 = None
        sub_2: "f32[1, 4, 112, 112]" = torch.ops.aten.sub.Tensor(convolution_2, unsqueeze_17);  convolution_2 = unsqueeze_17 = None
        mul_4: "f32[1, 4, 112, 112]" = torch.ops.aten.mul.Tensor(sub_2, unsqueeze_19);  sub_2 = unsqueeze_19 = None
        unsqueeze_20: "f32[4, 1]" = torch.ops.aten.unsqueeze.default(arg14_1, -1);  arg14_1 = None
        unsqueeze_21: "f32[4, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_20, -1);  unsqueeze_20 = None
        mul_5: "f32[1, 4, 112, 112]" = torch.ops.aten.mul.Tensor(mul_4, unsqueeze_21);  mul_4 = unsqueeze_21 = None
        unsqueeze_22: "f32[4, 1]" = torch.ops.aten.unsqueeze.default(arg15_1, -1);  arg15_1 = None
        unsqueeze_23: "f32[4, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_22, -1);  unsqueeze_22 = None
        add_5: "f32[1, 4, 112, 112]" = torch.ops.aten.add.Tensor(mul_5, unsqueeze_23);  mul_5 = unsqueeze_23 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:74 in forward, code: x2 = x2 + bn(conv(x1))
        add_6: "f32[4]" = torch.ops.aten.add.Tensor(arg17_1, 1e-05);  arg17_1 = None
        rsqrt_3: "f32[4]" = torch.ops.aten.rsqrt.default(add_6);  add_6 = None
        unsqueeze_24: "f32[4, 1]" = torch.ops.aten.unsqueeze.default(arg16_1, -1);  arg16_1 = None
        unsqueeze_25: "f32[4, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_24, -1);  unsqueeze_24 = None
        unsqueeze_26: "f32[4, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_3, -1);  rsqrt_3 = None
        unsqueeze_27: "f32[4, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_26, -1);  unsqueeze_26 = None
        sub_3: "f32[1, 4, 112, 112]" = torch.ops.aten.sub.Tensor(relu_1, unsqueeze_25);  relu_1 = unsqueeze_25 = None
        mul_6: "f32[1, 4, 112, 112]" = torch.ops.aten.mul.Tensor(sub_3, unsqueeze_27);  sub_3 = unsqueeze_27 = None
        unsqueeze_28: "f32[4, 1]" = torch.ops.aten.unsqueeze.default(arg18_1, -1);  arg18_1 = None
        unsqueeze_29: "f32[4, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_28, -1);  unsqueeze_28 = None
        mul_7: "f32[1, 4, 112, 112]" = torch.ops.aten.mul.Tensor(mul_6, unsqueeze_29);  mul_6 = unsqueeze_29 = None
        unsqueeze_30: "f32[4, 1]" = torch.ops.aten.unsqueeze.default(arg19_1, -1);  arg19_1 = None
        unsqueeze_31: "f32[4, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_30, -1);  unsqueeze_30 = None
        add_7: "f32[1, 4, 112, 112]" = torch.ops.aten.add.Tensor(mul_7, unsqueeze_31);  mul_7 = unsqueeze_31 = None
        add_8: "f32[1, 4, 112, 112]" = torch.ops.aten.add.Tensor(add_5, add_7);  add_5 = add_7 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:75 in forward, code: return self.relu(x2)
        relu_2: "f32[1, 4, 112, 112]" = torch.ops.aten.relu.default(add_8);  add_8 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:71 in forward, code: x1 = self.primary_conv(x)
        convolution_3: "f32[1, 8, 112, 112]" = torch.ops.aten.convolution.default(relu_2, arg20_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_2 = arg20_1 = None
        add_9: "f32[8]" = torch.ops.aten.add.Tensor(arg22_1, 1e-05);  arg22_1 = None
        rsqrt_4: "f32[8]" = torch.ops.aten.rsqrt.default(add_9);  add_9 = None
        unsqueeze_32: "f32[8, 1]" = torch.ops.aten.unsqueeze.default(arg21_1, -1);  arg21_1 = None
        unsqueeze_33: "f32[8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_32, -1);  unsqueeze_32 = None
        unsqueeze_34: "f32[8, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_4, -1);  rsqrt_4 = None
        unsqueeze_35: "f32[8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_34, -1);  unsqueeze_34 = None
        sub_4: "f32[1, 8, 112, 112]" = torch.ops.aten.sub.Tensor(convolution_3, unsqueeze_33);  convolution_3 = unsqueeze_33 = None
        mul_8: "f32[1, 8, 112, 112]" = torch.ops.aten.mul.Tensor(sub_4, unsqueeze_35);  sub_4 = unsqueeze_35 = None
        unsqueeze_36: "f32[8, 1]" = torch.ops.aten.unsqueeze.default(arg23_1, -1);  arg23_1 = None
        unsqueeze_37: "f32[8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_36, -1);  unsqueeze_36 = None
        mul_9: "f32[1, 8, 112, 112]" = torch.ops.aten.mul.Tensor(mul_8, unsqueeze_37);  mul_8 = unsqueeze_37 = None
        unsqueeze_38: "f32[8, 1]" = torch.ops.aten.unsqueeze.default(arg24_1, -1);  arg24_1 = None
        unsqueeze_39: "f32[8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_38, -1);  unsqueeze_38 = None
        add_10: "f32[1, 8, 112, 112]" = torch.ops.aten.add.Tensor(mul_9, unsqueeze_39);  mul_9 = unsqueeze_39 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:72 in forward, code: x2 = self.cheap_operation(x1)
        convolution_4: "f32[1, 8, 112, 112]" = torch.ops.aten.convolution.default(add_10, arg25_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 8);  arg25_1 = None
        add_11: "f32[8]" = torch.ops.aten.add.Tensor(arg27_1, 1e-05);  arg27_1 = None
        rsqrt_5: "f32[8]" = torch.ops.aten.rsqrt.default(add_11);  add_11 = None
        unsqueeze_40: "f32[8, 1]" = torch.ops.aten.unsqueeze.default(arg26_1, -1);  arg26_1 = None
        unsqueeze_41: "f32[8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_40, -1);  unsqueeze_40 = None
        unsqueeze_42: "f32[8, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_5, -1);  rsqrt_5 = None
        unsqueeze_43: "f32[8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_42, -1);  unsqueeze_42 = None
        sub_5: "f32[1, 8, 112, 112]" = torch.ops.aten.sub.Tensor(convolution_4, unsqueeze_41);  convolution_4 = unsqueeze_41 = None
        mul_10: "f32[1, 8, 112, 112]" = torch.ops.aten.mul.Tensor(sub_5, unsqueeze_43);  sub_5 = unsqueeze_43 = None
        unsqueeze_44: "f32[8, 1]" = torch.ops.aten.unsqueeze.default(arg28_1, -1);  arg28_1 = None
        unsqueeze_45: "f32[8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_44, -1);  unsqueeze_44 = None
        mul_11: "f32[1, 8, 112, 112]" = torch.ops.aten.mul.Tensor(mul_10, unsqueeze_45);  mul_10 = unsqueeze_45 = None
        unsqueeze_46: "f32[8, 1]" = torch.ops.aten.unsqueeze.default(arg29_1, -1);  arg29_1 = None
        unsqueeze_47: "f32[8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_46, -1);  unsqueeze_46 = None
        add_12: "f32[1, 8, 112, 112]" = torch.ops.aten.add.Tensor(mul_11, unsqueeze_47);  mul_11 = unsqueeze_47 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:74 in forward, code: x2 = x2 + bn(conv(x1))
        add_13: "f32[8]" = torch.ops.aten.add.Tensor(arg31_1, 1e-05);  arg31_1 = None
        rsqrt_6: "f32[8]" = torch.ops.aten.rsqrt.default(add_13);  add_13 = None
        unsqueeze_48: "f32[8, 1]" = torch.ops.aten.unsqueeze.default(arg30_1, -1);  arg30_1 = None
        unsqueeze_49: "f32[8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_48, -1);  unsqueeze_48 = None
        unsqueeze_50: "f32[8, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_6, -1);  rsqrt_6 = None
        unsqueeze_51: "f32[8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_50, -1);  unsqueeze_50 = None
        sub_6: "f32[1, 8, 112, 112]" = torch.ops.aten.sub.Tensor(add_10, unsqueeze_49);  add_10 = unsqueeze_49 = None
        mul_12: "f32[1, 8, 112, 112]" = torch.ops.aten.mul.Tensor(sub_6, unsqueeze_51);  sub_6 = unsqueeze_51 = None
        unsqueeze_52: "f32[8, 1]" = torch.ops.aten.unsqueeze.default(arg32_1, -1);  arg32_1 = None
        unsqueeze_53: "f32[8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_52, -1);  unsqueeze_52 = None
        mul_13: "f32[1, 8, 112, 112]" = torch.ops.aten.mul.Tensor(mul_12, unsqueeze_53);  mul_12 = unsqueeze_53 = None
        unsqueeze_54: "f32[8, 1]" = torch.ops.aten.unsqueeze.default(arg33_1, -1);  arg33_1 = None
        unsqueeze_55: "f32[8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_54, -1);  unsqueeze_54 = None
        add_14: "f32[1, 8, 112, 112]" = torch.ops.aten.add.Tensor(mul_13, unsqueeze_55);  mul_13 = unsqueeze_55 = None
        add_15: "f32[1, 8, 112, 112]" = torch.ops.aten.add.Tensor(add_12, add_14);  add_12 = add_14 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:225 in forward, code: x += self.shortcut(shortcut)
        add_16: "f32[1, 8, 112, 112]" = torch.ops.aten.add.Tensor(add_15, relu);  add_15 = relu = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:71 in forward, code: x1 = self.primary_conv(x)
        convolution_5: "f32[1, 12, 112, 112]" = torch.ops.aten.convolution.default(add_16, arg34_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg34_1 = None
        add_17: "f32[12]" = torch.ops.aten.add.Tensor(arg36_1, 1e-05);  arg36_1 = None
        rsqrt_7: "f32[12]" = torch.ops.aten.rsqrt.default(add_17);  add_17 = None
        unsqueeze_56: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg35_1, -1);  arg35_1 = None
        unsqueeze_57: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_56, -1);  unsqueeze_56 = None
        unsqueeze_58: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_7, -1);  rsqrt_7 = None
        unsqueeze_59: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_58, -1);  unsqueeze_58 = None
        sub_7: "f32[1, 12, 112, 112]" = torch.ops.aten.sub.Tensor(convolution_5, unsqueeze_57);  convolution_5 = unsqueeze_57 = None
        mul_14: "f32[1, 12, 112, 112]" = torch.ops.aten.mul.Tensor(sub_7, unsqueeze_59);  sub_7 = unsqueeze_59 = None
        unsqueeze_60: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg37_1, -1);  arg37_1 = None
        unsqueeze_61: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_60, -1);  unsqueeze_60 = None
        mul_15: "f32[1, 12, 112, 112]" = torch.ops.aten.mul.Tensor(mul_14, unsqueeze_61);  mul_14 = unsqueeze_61 = None
        unsqueeze_62: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg38_1, -1);  arg38_1 = None
        unsqueeze_63: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_62, -1);  unsqueeze_62 = None
        add_18: "f32[1, 12, 112, 112]" = torch.ops.aten.add.Tensor(mul_15, unsqueeze_63);  mul_15 = unsqueeze_63 = None
        relu_3: "f32[1, 12, 112, 112]" = torch.ops.aten.relu.default(add_18);  add_18 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:72 in forward, code: x2 = self.cheap_operation(x1)
        convolution_6: "f32[1, 12, 112, 112]" = torch.ops.aten.convolution.default(relu_3, arg39_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 12);  arg39_1 = None
        add_19: "f32[12]" = torch.ops.aten.add.Tensor(arg41_1, 1e-05);  arg41_1 = None
        rsqrt_8: "f32[12]" = torch.ops.aten.rsqrt.default(add_19);  add_19 = None
        unsqueeze_64: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg40_1, -1);  arg40_1 = None
        unsqueeze_65: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_64, -1);  unsqueeze_64 = None
        unsqueeze_66: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_8, -1);  rsqrt_8 = None
        unsqueeze_67: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_66, -1);  unsqueeze_66 = None
        sub_8: "f32[1, 12, 112, 112]" = torch.ops.aten.sub.Tensor(convolution_6, unsqueeze_65);  convolution_6 = unsqueeze_65 = None
        mul_16: "f32[1, 12, 112, 112]" = torch.ops.aten.mul.Tensor(sub_8, unsqueeze_67);  sub_8 = unsqueeze_67 = None
        unsqueeze_68: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg42_1, -1);  arg42_1 = None
        unsqueeze_69: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_68, -1);  unsqueeze_68 = None
        mul_17: "f32[1, 12, 112, 112]" = torch.ops.aten.mul.Tensor(mul_16, unsqueeze_69);  mul_16 = unsqueeze_69 = None
        unsqueeze_70: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg43_1, -1);  arg43_1 = None
        unsqueeze_71: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_70, -1);  unsqueeze_70 = None
        add_20: "f32[1, 12, 112, 112]" = torch.ops.aten.add.Tensor(mul_17, unsqueeze_71);  mul_17 = unsqueeze_71 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:74 in forward, code: x2 = x2 + bn(conv(x1))
        add_21: "f32[12]" = torch.ops.aten.add.Tensor(arg45_1, 1e-05);  arg45_1 = None
        rsqrt_9: "f32[12]" = torch.ops.aten.rsqrt.default(add_21);  add_21 = None
        unsqueeze_72: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg44_1, -1);  arg44_1 = None
        unsqueeze_73: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_72, -1);  unsqueeze_72 = None
        unsqueeze_74: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_9, -1);  rsqrt_9 = None
        unsqueeze_75: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_74, -1);  unsqueeze_74 = None
        sub_9: "f32[1, 12, 112, 112]" = torch.ops.aten.sub.Tensor(relu_3, unsqueeze_73);  relu_3 = unsqueeze_73 = None
        mul_18: "f32[1, 12, 112, 112]" = torch.ops.aten.mul.Tensor(sub_9, unsqueeze_75);  sub_9 = unsqueeze_75 = None
        unsqueeze_76: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg46_1, -1);  arg46_1 = None
        unsqueeze_77: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_76, -1);  unsqueeze_76 = None
        mul_19: "f32[1, 12, 112, 112]" = torch.ops.aten.mul.Tensor(mul_18, unsqueeze_77);  mul_18 = unsqueeze_77 = None
        unsqueeze_78: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg47_1, -1);  arg47_1 = None
        unsqueeze_79: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_78, -1);  unsqueeze_78 = None
        add_22: "f32[1, 12, 112, 112]" = torch.ops.aten.add.Tensor(mul_19, unsqueeze_79);  mul_19 = unsqueeze_79 = None
        add_23: "f32[1, 12, 112, 112]" = torch.ops.aten.add.Tensor(add_20, add_22);  add_20 = add_22 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:75 in forward, code: return self.relu(x2)
        relu_4: "f32[1, 12, 112, 112]" = torch.ops.aten.relu.default(add_23);  add_23 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:215 in forward, code: x = self.conv_dw(x)
        convolution_7: "f32[1, 12, 56, 56]" = torch.ops.aten.convolution.default(relu_4, arg48_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 12);  relu_4 = arg48_1 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:216 in forward, code: x = self.bn_dw(x)
        add_24: "f32[12]" = torch.ops.aten.add.Tensor(arg50_1, 1e-05);  arg50_1 = None
        rsqrt_10: "f32[12]" = torch.ops.aten.rsqrt.default(add_24);  add_24 = None
        unsqueeze_80: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg49_1, -1);  arg49_1 = None
        unsqueeze_81: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_80, -1);  unsqueeze_80 = None
        unsqueeze_82: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_10, -1);  rsqrt_10 = None
        unsqueeze_83: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_82, -1);  unsqueeze_82 = None
        sub_10: "f32[1, 12, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_7, unsqueeze_81);  convolution_7 = unsqueeze_81 = None
        mul_20: "f32[1, 12, 56, 56]" = torch.ops.aten.mul.Tensor(sub_10, unsqueeze_83);  sub_10 = unsqueeze_83 = None
        unsqueeze_84: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg51_1, -1);  arg51_1 = None
        unsqueeze_85: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_84, -1);  unsqueeze_84 = None
        mul_21: "f32[1, 12, 56, 56]" = torch.ops.aten.mul.Tensor(mul_20, unsqueeze_85);  mul_20 = unsqueeze_85 = None
        unsqueeze_86: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg52_1, -1);  arg52_1 = None
        unsqueeze_87: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_86, -1);  unsqueeze_86 = None
        add_25: "f32[1, 12, 56, 56]" = torch.ops.aten.add.Tensor(mul_21, unsqueeze_87);  mul_21 = unsqueeze_87 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:71 in forward, code: x1 = self.primary_conv(x)
        convolution_8: "f32[1, 12, 56, 56]" = torch.ops.aten.convolution.default(add_25, arg53_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_25 = arg53_1 = None
        add_26: "f32[12]" = torch.ops.aten.add.Tensor(arg55_1, 1e-05);  arg55_1 = None
        rsqrt_11: "f32[12]" = torch.ops.aten.rsqrt.default(add_26);  add_26 = None
        unsqueeze_88: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg54_1, -1);  arg54_1 = None
        unsqueeze_89: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_88, -1);  unsqueeze_88 = None
        unsqueeze_90: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_11, -1);  rsqrt_11 = None
        unsqueeze_91: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_90, -1);  unsqueeze_90 = None
        sub_11: "f32[1, 12, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_8, unsqueeze_89);  convolution_8 = unsqueeze_89 = None
        mul_22: "f32[1, 12, 56, 56]" = torch.ops.aten.mul.Tensor(sub_11, unsqueeze_91);  sub_11 = unsqueeze_91 = None
        unsqueeze_92: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg56_1, -1);  arg56_1 = None
        unsqueeze_93: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_92, -1);  unsqueeze_92 = None
        mul_23: "f32[1, 12, 56, 56]" = torch.ops.aten.mul.Tensor(mul_22, unsqueeze_93);  mul_22 = unsqueeze_93 = None
        unsqueeze_94: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg57_1, -1);  arg57_1 = None
        unsqueeze_95: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_94, -1);  unsqueeze_94 = None
        add_27: "f32[1, 12, 56, 56]" = torch.ops.aten.add.Tensor(mul_23, unsqueeze_95);  mul_23 = unsqueeze_95 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:72 in forward, code: x2 = self.cheap_operation(x1)
        convolution_9: "f32[1, 12, 56, 56]" = torch.ops.aten.convolution.default(add_27, arg58_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 12);  arg58_1 = None
        add_28: "f32[12]" = torch.ops.aten.add.Tensor(arg60_1, 1e-05);  arg60_1 = None
        rsqrt_12: "f32[12]" = torch.ops.aten.rsqrt.default(add_28);  add_28 = None
        unsqueeze_96: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg59_1, -1);  arg59_1 = None
        unsqueeze_97: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_96, -1);  unsqueeze_96 = None
        unsqueeze_98: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_12, -1);  rsqrt_12 = None
        unsqueeze_99: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_98, -1);  unsqueeze_98 = None
        sub_12: "f32[1, 12, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_9, unsqueeze_97);  convolution_9 = unsqueeze_97 = None
        mul_24: "f32[1, 12, 56, 56]" = torch.ops.aten.mul.Tensor(sub_12, unsqueeze_99);  sub_12 = unsqueeze_99 = None
        unsqueeze_100: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg61_1, -1);  arg61_1 = None
        unsqueeze_101: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_100, -1);  unsqueeze_100 = None
        mul_25: "f32[1, 12, 56, 56]" = torch.ops.aten.mul.Tensor(mul_24, unsqueeze_101);  mul_24 = unsqueeze_101 = None
        unsqueeze_102: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg62_1, -1);  arg62_1 = None
        unsqueeze_103: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_102, -1);  unsqueeze_102 = None
        add_29: "f32[1, 12, 56, 56]" = torch.ops.aten.add.Tensor(mul_25, unsqueeze_103);  mul_25 = unsqueeze_103 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:74 in forward, code: x2 = x2 + bn(conv(x1))
        add_30: "f32[12]" = torch.ops.aten.add.Tensor(arg64_1, 1e-05);  arg64_1 = None
        rsqrt_13: "f32[12]" = torch.ops.aten.rsqrt.default(add_30);  add_30 = None
        unsqueeze_104: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg63_1, -1);  arg63_1 = None
        unsqueeze_105: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_104, -1);  unsqueeze_104 = None
        unsqueeze_106: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_13, -1);  rsqrt_13 = None
        unsqueeze_107: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_106, -1);  unsqueeze_106 = None
        sub_13: "f32[1, 12, 56, 56]" = torch.ops.aten.sub.Tensor(add_27, unsqueeze_105);  add_27 = unsqueeze_105 = None
        mul_26: "f32[1, 12, 56, 56]" = torch.ops.aten.mul.Tensor(sub_13, unsqueeze_107);  sub_13 = unsqueeze_107 = None
        unsqueeze_108: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg65_1, -1);  arg65_1 = None
        unsqueeze_109: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_108, -1);  unsqueeze_108 = None
        mul_27: "f32[1, 12, 56, 56]" = torch.ops.aten.mul.Tensor(mul_26, unsqueeze_109);  mul_26 = unsqueeze_109 = None
        unsqueeze_110: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg66_1, -1);  arg66_1 = None
        unsqueeze_111: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_110, -1);  unsqueeze_110 = None
        add_31: "f32[1, 12, 56, 56]" = torch.ops.aten.add.Tensor(mul_27, unsqueeze_111);  mul_27 = unsqueeze_111 = None
        add_32: "f32[1, 12, 56, 56]" = torch.ops.aten.add.Tensor(add_29, add_31);  add_29 = add_31 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:225 in forward, code: x += self.shortcut(shortcut)
        convolution_10: "f32[1, 8, 56, 56]" = torch.ops.aten.convolution.default(add_16, arg67_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 8);  add_16 = arg67_1 = None
        add_33: "f32[8]" = torch.ops.aten.add.Tensor(arg69_1, 1e-05);  arg69_1 = None
        rsqrt_14: "f32[8]" = torch.ops.aten.rsqrt.default(add_33);  add_33 = None
        unsqueeze_112: "f32[8, 1]" = torch.ops.aten.unsqueeze.default(arg68_1, -1);  arg68_1 = None
        unsqueeze_113: "f32[8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_112, -1);  unsqueeze_112 = None
        unsqueeze_114: "f32[8, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_14, -1);  rsqrt_14 = None
        unsqueeze_115: "f32[8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_114, -1);  unsqueeze_114 = None
        sub_14: "f32[1, 8, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_10, unsqueeze_113);  convolution_10 = unsqueeze_113 = None
        mul_28: "f32[1, 8, 56, 56]" = torch.ops.aten.mul.Tensor(sub_14, unsqueeze_115);  sub_14 = unsqueeze_115 = None
        unsqueeze_116: "f32[8, 1]" = torch.ops.aten.unsqueeze.default(arg70_1, -1);  arg70_1 = None
        unsqueeze_117: "f32[8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_116, -1);  unsqueeze_116 = None
        mul_29: "f32[1, 8, 56, 56]" = torch.ops.aten.mul.Tensor(mul_28, unsqueeze_117);  mul_28 = unsqueeze_117 = None
        unsqueeze_118: "f32[8, 1]" = torch.ops.aten.unsqueeze.default(arg71_1, -1);  arg71_1 = None
        unsqueeze_119: "f32[8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_118, -1);  unsqueeze_118 = None
        add_34: "f32[1, 8, 56, 56]" = torch.ops.aten.add.Tensor(mul_29, unsqueeze_119);  mul_29 = unsqueeze_119 = None
        convolution_11: "f32[1, 12, 56, 56]" = torch.ops.aten.convolution.default(add_34, arg72_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_34 = arg72_1 = None
        add_35: "f32[12]" = torch.ops.aten.add.Tensor(arg74_1, 1e-05);  arg74_1 = None
        rsqrt_15: "f32[12]" = torch.ops.aten.rsqrt.default(add_35);  add_35 = None
        unsqueeze_120: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg73_1, -1);  arg73_1 = None
        unsqueeze_121: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_120, -1);  unsqueeze_120 = None
        unsqueeze_122: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_15, -1);  rsqrt_15 = None
        unsqueeze_123: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_122, -1);  unsqueeze_122 = None
        sub_15: "f32[1, 12, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_11, unsqueeze_121);  convolution_11 = unsqueeze_121 = None
        mul_30: "f32[1, 12, 56, 56]" = torch.ops.aten.mul.Tensor(sub_15, unsqueeze_123);  sub_15 = unsqueeze_123 = None
        unsqueeze_124: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg75_1, -1);  arg75_1 = None
        unsqueeze_125: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_124, -1);  unsqueeze_124 = None
        mul_31: "f32[1, 12, 56, 56]" = torch.ops.aten.mul.Tensor(mul_30, unsqueeze_125);  mul_30 = unsqueeze_125 = None
        unsqueeze_126: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg76_1, -1);  arg76_1 = None
        unsqueeze_127: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_126, -1);  unsqueeze_126 = None
        add_36: "f32[1, 12, 56, 56]" = torch.ops.aten.add.Tensor(mul_31, unsqueeze_127);  mul_31 = unsqueeze_127 = None
        add_37: "f32[1, 12, 56, 56]" = torch.ops.aten.add.Tensor(add_32, add_36);  add_32 = add_36 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:71 in forward, code: x1 = self.primary_conv(x)
        convolution_12: "f32[1, 20, 56, 56]" = torch.ops.aten.convolution.default(add_37, arg77_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg77_1 = None
        add_38: "f32[20]" = torch.ops.aten.add.Tensor(arg79_1, 1e-05);  arg79_1 = None
        rsqrt_16: "f32[20]" = torch.ops.aten.rsqrt.default(add_38);  add_38 = None
        unsqueeze_128: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg78_1, -1);  arg78_1 = None
        unsqueeze_129: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_128, -1);  unsqueeze_128 = None
        unsqueeze_130: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_16, -1);  rsqrt_16 = None
        unsqueeze_131: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_130, -1);  unsqueeze_130 = None
        sub_16: "f32[1, 20, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_12, unsqueeze_129);  convolution_12 = unsqueeze_129 = None
        mul_32: "f32[1, 20, 56, 56]" = torch.ops.aten.mul.Tensor(sub_16, unsqueeze_131);  sub_16 = unsqueeze_131 = None
        unsqueeze_132: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg80_1, -1);  arg80_1 = None
        unsqueeze_133: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_132, -1);  unsqueeze_132 = None
        mul_33: "f32[1, 20, 56, 56]" = torch.ops.aten.mul.Tensor(mul_32, unsqueeze_133);  mul_32 = unsqueeze_133 = None
        unsqueeze_134: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg81_1, -1);  arg81_1 = None
        unsqueeze_135: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_134, -1);  unsqueeze_134 = None
        add_39: "f32[1, 20, 56, 56]" = torch.ops.aten.add.Tensor(mul_33, unsqueeze_135);  mul_33 = unsqueeze_135 = None
        relu_5: "f32[1, 20, 56, 56]" = torch.ops.aten.relu.default(add_39);  add_39 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:72 in forward, code: x2 = self.cheap_operation(x1)
        convolution_13: "f32[1, 20, 56, 56]" = torch.ops.aten.convolution.default(relu_5, arg82_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 20);  arg82_1 = None
        add_40: "f32[20]" = torch.ops.aten.add.Tensor(arg84_1, 1e-05);  arg84_1 = None
        rsqrt_17: "f32[20]" = torch.ops.aten.rsqrt.default(add_40);  add_40 = None
        unsqueeze_136: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg83_1, -1);  arg83_1 = None
        unsqueeze_137: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_136, -1);  unsqueeze_136 = None
        unsqueeze_138: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_17, -1);  rsqrt_17 = None
        unsqueeze_139: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_138, -1);  unsqueeze_138 = None
        sub_17: "f32[1, 20, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_13, unsqueeze_137);  convolution_13 = unsqueeze_137 = None
        mul_34: "f32[1, 20, 56, 56]" = torch.ops.aten.mul.Tensor(sub_17, unsqueeze_139);  sub_17 = unsqueeze_139 = None
        unsqueeze_140: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg85_1, -1);  arg85_1 = None
        unsqueeze_141: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_140, -1);  unsqueeze_140 = None
        mul_35: "f32[1, 20, 56, 56]" = torch.ops.aten.mul.Tensor(mul_34, unsqueeze_141);  mul_34 = unsqueeze_141 = None
        unsqueeze_142: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg86_1, -1);  arg86_1 = None
        unsqueeze_143: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_142, -1);  unsqueeze_142 = None
        add_41: "f32[1, 20, 56, 56]" = torch.ops.aten.add.Tensor(mul_35, unsqueeze_143);  mul_35 = unsqueeze_143 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:74 in forward, code: x2 = x2 + bn(conv(x1))
        add_42: "f32[20]" = torch.ops.aten.add.Tensor(arg88_1, 1e-05);  arg88_1 = None
        rsqrt_18: "f32[20]" = torch.ops.aten.rsqrt.default(add_42);  add_42 = None
        unsqueeze_144: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg87_1, -1);  arg87_1 = None
        unsqueeze_145: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_144, -1);  unsqueeze_144 = None
        unsqueeze_146: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_18, -1);  rsqrt_18 = None
        unsqueeze_147: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_146, -1);  unsqueeze_146 = None
        sub_18: "f32[1, 20, 56, 56]" = torch.ops.aten.sub.Tensor(relu_5, unsqueeze_145);  relu_5 = unsqueeze_145 = None
        mul_36: "f32[1, 20, 56, 56]" = torch.ops.aten.mul.Tensor(sub_18, unsqueeze_147);  sub_18 = unsqueeze_147 = None
        unsqueeze_148: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg89_1, -1);  arg89_1 = None
        unsqueeze_149: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_148, -1);  unsqueeze_148 = None
        mul_37: "f32[1, 20, 56, 56]" = torch.ops.aten.mul.Tensor(mul_36, unsqueeze_149);  mul_36 = unsqueeze_149 = None
        unsqueeze_150: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg90_1, -1);  arg90_1 = None
        unsqueeze_151: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_150, -1);  unsqueeze_150 = None
        add_43: "f32[1, 20, 56, 56]" = torch.ops.aten.add.Tensor(mul_37, unsqueeze_151);  mul_37 = unsqueeze_151 = None
        add_44: "f32[1, 20, 56, 56]" = torch.ops.aten.add.Tensor(add_41, add_43);  add_41 = add_43 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:75 in forward, code: return self.relu(x2)
        relu_6: "f32[1, 20, 56, 56]" = torch.ops.aten.relu.default(add_44);  add_44 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:71 in forward, code: x1 = self.primary_conv(x)
        convolution_14: "f32[1, 12, 56, 56]" = torch.ops.aten.convolution.default(relu_6, arg91_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_6 = arg91_1 = None
        add_45: "f32[12]" = torch.ops.aten.add.Tensor(arg93_1, 1e-05);  arg93_1 = None
        rsqrt_19: "f32[12]" = torch.ops.aten.rsqrt.default(add_45);  add_45 = None
        unsqueeze_152: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg92_1, -1);  arg92_1 = None
        unsqueeze_153: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_152, -1);  unsqueeze_152 = None
        unsqueeze_154: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_19, -1);  rsqrt_19 = None
        unsqueeze_155: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_154, -1);  unsqueeze_154 = None
        sub_19: "f32[1, 12, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_14, unsqueeze_153);  convolution_14 = unsqueeze_153 = None
        mul_38: "f32[1, 12, 56, 56]" = torch.ops.aten.mul.Tensor(sub_19, unsqueeze_155);  sub_19 = unsqueeze_155 = None
        unsqueeze_156: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg94_1, -1);  arg94_1 = None
        unsqueeze_157: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_156, -1);  unsqueeze_156 = None
        mul_39: "f32[1, 12, 56, 56]" = torch.ops.aten.mul.Tensor(mul_38, unsqueeze_157);  mul_38 = unsqueeze_157 = None
        unsqueeze_158: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg95_1, -1);  arg95_1 = None
        unsqueeze_159: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_158, -1);  unsqueeze_158 = None
        add_46: "f32[1, 12, 56, 56]" = torch.ops.aten.add.Tensor(mul_39, unsqueeze_159);  mul_39 = unsqueeze_159 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:72 in forward, code: x2 = self.cheap_operation(x1)
        convolution_15: "f32[1, 12, 56, 56]" = torch.ops.aten.convolution.default(add_46, arg96_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 12);  arg96_1 = None
        add_47: "f32[12]" = torch.ops.aten.add.Tensor(arg98_1, 1e-05);  arg98_1 = None
        rsqrt_20: "f32[12]" = torch.ops.aten.rsqrt.default(add_47);  add_47 = None
        unsqueeze_160: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg97_1, -1);  arg97_1 = None
        unsqueeze_161: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_160, -1);  unsqueeze_160 = None
        unsqueeze_162: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_20, -1);  rsqrt_20 = None
        unsqueeze_163: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_162, -1);  unsqueeze_162 = None
        sub_20: "f32[1, 12, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_15, unsqueeze_161);  convolution_15 = unsqueeze_161 = None
        mul_40: "f32[1, 12, 56, 56]" = torch.ops.aten.mul.Tensor(sub_20, unsqueeze_163);  sub_20 = unsqueeze_163 = None
        unsqueeze_164: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg99_1, -1);  arg99_1 = None
        unsqueeze_165: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_164, -1);  unsqueeze_164 = None
        mul_41: "f32[1, 12, 56, 56]" = torch.ops.aten.mul.Tensor(mul_40, unsqueeze_165);  mul_40 = unsqueeze_165 = None
        unsqueeze_166: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg100_1, -1);  arg100_1 = None
        unsqueeze_167: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_166, -1);  unsqueeze_166 = None
        add_48: "f32[1, 12, 56, 56]" = torch.ops.aten.add.Tensor(mul_41, unsqueeze_167);  mul_41 = unsqueeze_167 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:74 in forward, code: x2 = x2 + bn(conv(x1))
        add_49: "f32[12]" = torch.ops.aten.add.Tensor(arg102_1, 1e-05);  arg102_1 = None
        rsqrt_21: "f32[12]" = torch.ops.aten.rsqrt.default(add_49);  add_49 = None
        unsqueeze_168: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg101_1, -1);  arg101_1 = None
        unsqueeze_169: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_168, -1);  unsqueeze_168 = None
        unsqueeze_170: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_21, -1);  rsqrt_21 = None
        unsqueeze_171: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_170, -1);  unsqueeze_170 = None
        sub_21: "f32[1, 12, 56, 56]" = torch.ops.aten.sub.Tensor(add_46, unsqueeze_169);  add_46 = unsqueeze_169 = None
        mul_42: "f32[1, 12, 56, 56]" = torch.ops.aten.mul.Tensor(sub_21, unsqueeze_171);  sub_21 = unsqueeze_171 = None
        unsqueeze_172: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg103_1, -1);  arg103_1 = None
        unsqueeze_173: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_172, -1);  unsqueeze_172 = None
        mul_43: "f32[1, 12, 56, 56]" = torch.ops.aten.mul.Tensor(mul_42, unsqueeze_173);  mul_42 = unsqueeze_173 = None
        unsqueeze_174: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg104_1, -1);  arg104_1 = None
        unsqueeze_175: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_174, -1);  unsqueeze_174 = None
        add_50: "f32[1, 12, 56, 56]" = torch.ops.aten.add.Tensor(mul_43, unsqueeze_175);  mul_43 = unsqueeze_175 = None
        add_51: "f32[1, 12, 56, 56]" = torch.ops.aten.add.Tensor(add_48, add_50);  add_48 = add_50 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:225 in forward, code: x += self.shortcut(shortcut)
        add_52: "f32[1, 12, 56, 56]" = torch.ops.aten.add.Tensor(add_51, add_37);  add_51 = add_37 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:71 in forward, code: x1 = self.primary_conv(x)
        convolution_16: "f32[1, 20, 56, 56]" = torch.ops.aten.convolution.default(add_52, arg105_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg105_1 = None
        add_53: "f32[20]" = torch.ops.aten.add.Tensor(arg107_1, 1e-05);  arg107_1 = None
        rsqrt_22: "f32[20]" = torch.ops.aten.rsqrt.default(add_53);  add_53 = None
        unsqueeze_176: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg106_1, -1);  arg106_1 = None
        unsqueeze_177: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_176, -1);  unsqueeze_176 = None
        unsqueeze_178: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_22, -1);  rsqrt_22 = None
        unsqueeze_179: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_178, -1);  unsqueeze_178 = None
        sub_22: "f32[1, 20, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_16, unsqueeze_177);  convolution_16 = unsqueeze_177 = None
        mul_44: "f32[1, 20, 56, 56]" = torch.ops.aten.mul.Tensor(sub_22, unsqueeze_179);  sub_22 = unsqueeze_179 = None
        unsqueeze_180: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg108_1, -1);  arg108_1 = None
        unsqueeze_181: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_180, -1);  unsqueeze_180 = None
        mul_45: "f32[1, 20, 56, 56]" = torch.ops.aten.mul.Tensor(mul_44, unsqueeze_181);  mul_44 = unsqueeze_181 = None
        unsqueeze_182: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg109_1, -1);  arg109_1 = None
        unsqueeze_183: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_182, -1);  unsqueeze_182 = None
        add_54: "f32[1, 20, 56, 56]" = torch.ops.aten.add.Tensor(mul_45, unsqueeze_183);  mul_45 = unsqueeze_183 = None
        relu_7: "f32[1, 20, 56, 56]" = torch.ops.aten.relu.default(add_54);  add_54 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:72 in forward, code: x2 = self.cheap_operation(x1)
        convolution_17: "f32[1, 20, 56, 56]" = torch.ops.aten.convolution.default(relu_7, arg110_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 20);  arg110_1 = None
        add_55: "f32[20]" = torch.ops.aten.add.Tensor(arg112_1, 1e-05);  arg112_1 = None
        rsqrt_23: "f32[20]" = torch.ops.aten.rsqrt.default(add_55);  add_55 = None
        unsqueeze_184: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg111_1, -1);  arg111_1 = None
        unsqueeze_185: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_184, -1);  unsqueeze_184 = None
        unsqueeze_186: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_23, -1);  rsqrt_23 = None
        unsqueeze_187: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_186, -1);  unsqueeze_186 = None
        sub_23: "f32[1, 20, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_17, unsqueeze_185);  convolution_17 = unsqueeze_185 = None
        mul_46: "f32[1, 20, 56, 56]" = torch.ops.aten.mul.Tensor(sub_23, unsqueeze_187);  sub_23 = unsqueeze_187 = None
        unsqueeze_188: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg113_1, -1);  arg113_1 = None
        unsqueeze_189: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_188, -1);  unsqueeze_188 = None
        mul_47: "f32[1, 20, 56, 56]" = torch.ops.aten.mul.Tensor(mul_46, unsqueeze_189);  mul_46 = unsqueeze_189 = None
        unsqueeze_190: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg114_1, -1);  arg114_1 = None
        unsqueeze_191: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_190, -1);  unsqueeze_190 = None
        add_56: "f32[1, 20, 56, 56]" = torch.ops.aten.add.Tensor(mul_47, unsqueeze_191);  mul_47 = unsqueeze_191 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:74 in forward, code: x2 = x2 + bn(conv(x1))
        add_57: "f32[20]" = torch.ops.aten.add.Tensor(arg116_1, 1e-05);  arg116_1 = None
        rsqrt_24: "f32[20]" = torch.ops.aten.rsqrt.default(add_57);  add_57 = None
        unsqueeze_192: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg115_1, -1);  arg115_1 = None
        unsqueeze_193: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_192, -1);  unsqueeze_192 = None
        unsqueeze_194: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_24, -1);  rsqrt_24 = None
        unsqueeze_195: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_194, -1);  unsqueeze_194 = None
        sub_24: "f32[1, 20, 56, 56]" = torch.ops.aten.sub.Tensor(relu_7, unsqueeze_193);  relu_7 = unsqueeze_193 = None
        mul_48: "f32[1, 20, 56, 56]" = torch.ops.aten.mul.Tensor(sub_24, unsqueeze_195);  sub_24 = unsqueeze_195 = None
        unsqueeze_196: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg117_1, -1);  arg117_1 = None
        unsqueeze_197: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_196, -1);  unsqueeze_196 = None
        mul_49: "f32[1, 20, 56, 56]" = torch.ops.aten.mul.Tensor(mul_48, unsqueeze_197);  mul_48 = unsqueeze_197 = None
        unsqueeze_198: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg118_1, -1);  arg118_1 = None
        unsqueeze_199: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_198, -1);  unsqueeze_198 = None
        add_58: "f32[1, 20, 56, 56]" = torch.ops.aten.add.Tensor(mul_49, unsqueeze_199);  mul_49 = unsqueeze_199 = None
        add_59: "f32[1, 20, 56, 56]" = torch.ops.aten.add.Tensor(add_56, add_58);  add_56 = add_58 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:75 in forward, code: return self.relu(x2)
        relu_8: "f32[1, 20, 56, 56]" = torch.ops.aten.relu.default(add_59);  add_59 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:215 in forward, code: x = self.conv_dw(x)
        convolution_18: "f32[1, 20, 28, 28]" = torch.ops.aten.convolution.default(relu_8, arg119_1, None, [2, 2], [2, 2], [1, 1], False, [0, 0], 20);  relu_8 = arg119_1 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:216 in forward, code: x = self.bn_dw(x)
        add_60: "f32[20]" = torch.ops.aten.add.Tensor(arg121_1, 1e-05);  arg121_1 = None
        rsqrt_25: "f32[20]" = torch.ops.aten.rsqrt.default(add_60);  add_60 = None
        unsqueeze_200: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg120_1, -1);  arg120_1 = None
        unsqueeze_201: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_200, -1);  unsqueeze_200 = None
        unsqueeze_202: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_25, -1);  rsqrt_25 = None
        unsqueeze_203: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_202, -1);  unsqueeze_202 = None
        sub_25: "f32[1, 20, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_18, unsqueeze_201);  convolution_18 = unsqueeze_201 = None
        mul_50: "f32[1, 20, 28, 28]" = torch.ops.aten.mul.Tensor(sub_25, unsqueeze_203);  sub_25 = unsqueeze_203 = None
        unsqueeze_204: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg122_1, -1);  arg122_1 = None
        unsqueeze_205: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_204, -1);  unsqueeze_204 = None
        mul_51: "f32[1, 20, 28, 28]" = torch.ops.aten.mul.Tensor(mul_50, unsqueeze_205);  mul_50 = unsqueeze_205 = None
        unsqueeze_206: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg123_1, -1);  arg123_1 = None
        unsqueeze_207: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_206, -1);  unsqueeze_206 = None
        add_61: "f32[1, 20, 28, 28]" = torch.ops.aten.add.Tensor(mul_51, unsqueeze_207);  mul_51 = unsqueeze_207 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:79 in forward, code: x_se = x.mean((2, 3), keepdim=True)
        mean: "f32[1, 20, 1, 1]" = torch.ops.aten.mean.dim(add_61, [2, 3], True)

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:80 in forward, code: x_se = self.conv_reduce(x_se)
        convolution_19: "f32[1, 8, 1, 1]" = torch.ops.aten.convolution.default(mean, arg124_1, arg125_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mean = arg124_1 = arg125_1 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:81 in forward, code: x_se = self.act1(x_se)
        relu_9: "f32[1, 8, 1, 1]" = torch.ops.aten.relu.default(convolution_19);  convolution_19 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:82 in forward, code: x_se = self.conv_expand(x_se)
        convolution_20: "f32[1, 20, 1, 1]" = torch.ops.aten.convolution.default(relu_9, arg126_1, arg127_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_9 = arg126_1 = arg127_1 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:83 in forward, code: return x * self.gate(x_se)
        add_62: "f32[1, 20, 1, 1]" = torch.ops.aten.add.Tensor(convolution_20, 3);  convolution_20 = None
        clamp_min: "f32[1, 20, 1, 1]" = torch.ops.aten.clamp_min.default(add_62, 0);  add_62 = None
        clamp_max: "f32[1, 20, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min, 6);  clamp_min = None
        div: "f32[1, 20, 1, 1]" = torch.ops.aten.div.Tensor(clamp_max, 6);  clamp_max = None
        mul_52: "f32[1, 20, 28, 28]" = torch.ops.aten.mul.Tensor(add_61, div);  add_61 = div = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:71 in forward, code: x1 = self.primary_conv(x)
        convolution_21: "f32[1, 20, 28, 28]" = torch.ops.aten.convolution.default(mul_52, arg128_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_52 = arg128_1 = None
        add_63: "f32[20]" = torch.ops.aten.add.Tensor(arg130_1, 1e-05);  arg130_1 = None
        rsqrt_26: "f32[20]" = torch.ops.aten.rsqrt.default(add_63);  add_63 = None
        unsqueeze_208: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg129_1, -1);  arg129_1 = None
        unsqueeze_209: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_208, -1);  unsqueeze_208 = None
        unsqueeze_210: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_26, -1);  rsqrt_26 = None
        unsqueeze_211: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_210, -1);  unsqueeze_210 = None
        sub_26: "f32[1, 20, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_21, unsqueeze_209);  convolution_21 = unsqueeze_209 = None
        mul_53: "f32[1, 20, 28, 28]" = torch.ops.aten.mul.Tensor(sub_26, unsqueeze_211);  sub_26 = unsqueeze_211 = None
        unsqueeze_212: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg131_1, -1);  arg131_1 = None
        unsqueeze_213: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_212, -1);  unsqueeze_212 = None
        mul_54: "f32[1, 20, 28, 28]" = torch.ops.aten.mul.Tensor(mul_53, unsqueeze_213);  mul_53 = unsqueeze_213 = None
        unsqueeze_214: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg132_1, -1);  arg132_1 = None
        unsqueeze_215: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_214, -1);  unsqueeze_214 = None
        add_64: "f32[1, 20, 28, 28]" = torch.ops.aten.add.Tensor(mul_54, unsqueeze_215);  mul_54 = unsqueeze_215 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:72 in forward, code: x2 = self.cheap_operation(x1)
        convolution_22: "f32[1, 20, 28, 28]" = torch.ops.aten.convolution.default(add_64, arg133_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 20);  arg133_1 = None
        add_65: "f32[20]" = torch.ops.aten.add.Tensor(arg135_1, 1e-05);  arg135_1 = None
        rsqrt_27: "f32[20]" = torch.ops.aten.rsqrt.default(add_65);  add_65 = None
        unsqueeze_216: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg134_1, -1);  arg134_1 = None
        unsqueeze_217: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_216, -1);  unsqueeze_216 = None
        unsqueeze_218: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_27, -1);  rsqrt_27 = None
        unsqueeze_219: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_218, -1);  unsqueeze_218 = None
        sub_27: "f32[1, 20, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_22, unsqueeze_217);  convolution_22 = unsqueeze_217 = None
        mul_55: "f32[1, 20, 28, 28]" = torch.ops.aten.mul.Tensor(sub_27, unsqueeze_219);  sub_27 = unsqueeze_219 = None
        unsqueeze_220: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg136_1, -1);  arg136_1 = None
        unsqueeze_221: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_220, -1);  unsqueeze_220 = None
        mul_56: "f32[1, 20, 28, 28]" = torch.ops.aten.mul.Tensor(mul_55, unsqueeze_221);  mul_55 = unsqueeze_221 = None
        unsqueeze_222: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg137_1, -1);  arg137_1 = None
        unsqueeze_223: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_222, -1);  unsqueeze_222 = None
        add_66: "f32[1, 20, 28, 28]" = torch.ops.aten.add.Tensor(mul_56, unsqueeze_223);  mul_56 = unsqueeze_223 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:74 in forward, code: x2 = x2 + bn(conv(x1))
        add_67: "f32[20]" = torch.ops.aten.add.Tensor(arg139_1, 1e-05);  arg139_1 = None
        rsqrt_28: "f32[20]" = torch.ops.aten.rsqrt.default(add_67);  add_67 = None
        unsqueeze_224: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg138_1, -1);  arg138_1 = None
        unsqueeze_225: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_224, -1);  unsqueeze_224 = None
        unsqueeze_226: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_28, -1);  rsqrt_28 = None
        unsqueeze_227: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_226, -1);  unsqueeze_226 = None
        sub_28: "f32[1, 20, 28, 28]" = torch.ops.aten.sub.Tensor(add_64, unsqueeze_225);  add_64 = unsqueeze_225 = None
        mul_57: "f32[1, 20, 28, 28]" = torch.ops.aten.mul.Tensor(sub_28, unsqueeze_227);  sub_28 = unsqueeze_227 = None
        unsqueeze_228: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg140_1, -1);  arg140_1 = None
        unsqueeze_229: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_228, -1);  unsqueeze_228 = None
        mul_58: "f32[1, 20, 28, 28]" = torch.ops.aten.mul.Tensor(mul_57, unsqueeze_229);  mul_57 = unsqueeze_229 = None
        unsqueeze_230: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg141_1, -1);  arg141_1 = None
        unsqueeze_231: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_230, -1);  unsqueeze_230 = None
        add_68: "f32[1, 20, 28, 28]" = torch.ops.aten.add.Tensor(mul_58, unsqueeze_231);  mul_58 = unsqueeze_231 = None
        add_69: "f32[1, 20, 28, 28]" = torch.ops.aten.add.Tensor(add_66, add_68);  add_66 = add_68 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:225 in forward, code: x += self.shortcut(shortcut)
        convolution_23: "f32[1, 12, 28, 28]" = torch.ops.aten.convolution.default(add_52, arg142_1, None, [2, 2], [2, 2], [1, 1], False, [0, 0], 12);  add_52 = arg142_1 = None
        add_70: "f32[12]" = torch.ops.aten.add.Tensor(arg144_1, 1e-05);  arg144_1 = None
        rsqrt_29: "f32[12]" = torch.ops.aten.rsqrt.default(add_70);  add_70 = None
        unsqueeze_232: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg143_1, -1);  arg143_1 = None
        unsqueeze_233: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_232, -1);  unsqueeze_232 = None
        unsqueeze_234: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_29, -1);  rsqrt_29 = None
        unsqueeze_235: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_234, -1);  unsqueeze_234 = None
        sub_29: "f32[1, 12, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_23, unsqueeze_233);  convolution_23 = unsqueeze_233 = None
        mul_59: "f32[1, 12, 28, 28]" = torch.ops.aten.mul.Tensor(sub_29, unsqueeze_235);  sub_29 = unsqueeze_235 = None
        unsqueeze_236: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg145_1, -1);  arg145_1 = None
        unsqueeze_237: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_236, -1);  unsqueeze_236 = None
        mul_60: "f32[1, 12, 28, 28]" = torch.ops.aten.mul.Tensor(mul_59, unsqueeze_237);  mul_59 = unsqueeze_237 = None
        unsqueeze_238: "f32[12, 1]" = torch.ops.aten.unsqueeze.default(arg146_1, -1);  arg146_1 = None
        unsqueeze_239: "f32[12, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_238, -1);  unsqueeze_238 = None
        add_71: "f32[1, 12, 28, 28]" = torch.ops.aten.add.Tensor(mul_60, unsqueeze_239);  mul_60 = unsqueeze_239 = None
        convolution_24: "f32[1, 20, 28, 28]" = torch.ops.aten.convolution.default(add_71, arg147_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_71 = arg147_1 = None
        add_72: "f32[20]" = torch.ops.aten.add.Tensor(arg149_1, 1e-05);  arg149_1 = None
        rsqrt_30: "f32[20]" = torch.ops.aten.rsqrt.default(add_72);  add_72 = None
        unsqueeze_240: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg148_1, -1);  arg148_1 = None
        unsqueeze_241: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_240, -1);  unsqueeze_240 = None
        unsqueeze_242: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_30, -1);  rsqrt_30 = None
        unsqueeze_243: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_242, -1);  unsqueeze_242 = None
        sub_30: "f32[1, 20, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_24, unsqueeze_241);  convolution_24 = unsqueeze_241 = None
        mul_61: "f32[1, 20, 28, 28]" = torch.ops.aten.mul.Tensor(sub_30, unsqueeze_243);  sub_30 = unsqueeze_243 = None
        unsqueeze_244: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg150_1, -1);  arg150_1 = None
        unsqueeze_245: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_244, -1);  unsqueeze_244 = None
        mul_62: "f32[1, 20, 28, 28]" = torch.ops.aten.mul.Tensor(mul_61, unsqueeze_245);  mul_61 = unsqueeze_245 = None
        unsqueeze_246: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg151_1, -1);  arg151_1 = None
        unsqueeze_247: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_246, -1);  unsqueeze_246 = None
        add_73: "f32[1, 20, 28, 28]" = torch.ops.aten.add.Tensor(mul_62, unsqueeze_247);  mul_62 = unsqueeze_247 = None
        add_74: "f32[1, 20, 28, 28]" = torch.ops.aten.add.Tensor(add_69, add_73);  add_69 = add_73 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:71 in forward, code: x1 = self.primary_conv(x)
        convolution_25: "f32[1, 32, 28, 28]" = torch.ops.aten.convolution.default(add_74, arg152_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg152_1 = None
        add_75: "f32[32]" = torch.ops.aten.add.Tensor(arg154_1, 1e-05);  arg154_1 = None
        rsqrt_31: "f32[32]" = torch.ops.aten.rsqrt.default(add_75);  add_75 = None
        unsqueeze_248: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg153_1, -1);  arg153_1 = None
        unsqueeze_249: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_248, -1);  unsqueeze_248 = None
        unsqueeze_250: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_31, -1);  rsqrt_31 = None
        unsqueeze_251: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_250, -1);  unsqueeze_250 = None
        sub_31: "f32[1, 32, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_25, unsqueeze_249);  convolution_25 = unsqueeze_249 = None
        mul_63: "f32[1, 32, 28, 28]" = torch.ops.aten.mul.Tensor(sub_31, unsqueeze_251);  sub_31 = unsqueeze_251 = None
        unsqueeze_252: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg155_1, -1);  arg155_1 = None
        unsqueeze_253: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_252, -1);  unsqueeze_252 = None
        mul_64: "f32[1, 32, 28, 28]" = torch.ops.aten.mul.Tensor(mul_63, unsqueeze_253);  mul_63 = unsqueeze_253 = None
        unsqueeze_254: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg156_1, -1);  arg156_1 = None
        unsqueeze_255: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_254, -1);  unsqueeze_254 = None
        add_76: "f32[1, 32, 28, 28]" = torch.ops.aten.add.Tensor(mul_64, unsqueeze_255);  mul_64 = unsqueeze_255 = None
        relu_10: "f32[1, 32, 28, 28]" = torch.ops.aten.relu.default(add_76);  add_76 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:72 in forward, code: x2 = self.cheap_operation(x1)
        convolution_26: "f32[1, 32, 28, 28]" = torch.ops.aten.convolution.default(relu_10, arg157_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 32);  arg157_1 = None
        add_77: "f32[32]" = torch.ops.aten.add.Tensor(arg159_1, 1e-05);  arg159_1 = None
        rsqrt_32: "f32[32]" = torch.ops.aten.rsqrt.default(add_77);  add_77 = None
        unsqueeze_256: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg158_1, -1);  arg158_1 = None
        unsqueeze_257: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_256, -1);  unsqueeze_256 = None
        unsqueeze_258: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_32, -1);  rsqrt_32 = None
        unsqueeze_259: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_258, -1);  unsqueeze_258 = None
        sub_32: "f32[1, 32, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_26, unsqueeze_257);  convolution_26 = unsqueeze_257 = None
        mul_65: "f32[1, 32, 28, 28]" = torch.ops.aten.mul.Tensor(sub_32, unsqueeze_259);  sub_32 = unsqueeze_259 = None
        unsqueeze_260: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg160_1, -1);  arg160_1 = None
        unsqueeze_261: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_260, -1);  unsqueeze_260 = None
        mul_66: "f32[1, 32, 28, 28]" = torch.ops.aten.mul.Tensor(mul_65, unsqueeze_261);  mul_65 = unsqueeze_261 = None
        unsqueeze_262: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg161_1, -1);  arg161_1 = None
        unsqueeze_263: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_262, -1);  unsqueeze_262 = None
        add_78: "f32[1, 32, 28, 28]" = torch.ops.aten.add.Tensor(mul_66, unsqueeze_263);  mul_66 = unsqueeze_263 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:74 in forward, code: x2 = x2 + bn(conv(x1))
        add_79: "f32[32]" = torch.ops.aten.add.Tensor(arg163_1, 1e-05);  arg163_1 = None
        rsqrt_33: "f32[32]" = torch.ops.aten.rsqrt.default(add_79);  add_79 = None
        unsqueeze_264: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg162_1, -1);  arg162_1 = None
        unsqueeze_265: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_264, -1);  unsqueeze_264 = None
        unsqueeze_266: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_33, -1);  rsqrt_33 = None
        unsqueeze_267: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_266, -1);  unsqueeze_266 = None
        sub_33: "f32[1, 32, 28, 28]" = torch.ops.aten.sub.Tensor(relu_10, unsqueeze_265);  relu_10 = unsqueeze_265 = None
        mul_67: "f32[1, 32, 28, 28]" = torch.ops.aten.mul.Tensor(sub_33, unsqueeze_267);  sub_33 = unsqueeze_267 = None
        unsqueeze_268: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg164_1, -1);  arg164_1 = None
        unsqueeze_269: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_268, -1);  unsqueeze_268 = None
        mul_68: "f32[1, 32, 28, 28]" = torch.ops.aten.mul.Tensor(mul_67, unsqueeze_269);  mul_67 = unsqueeze_269 = None
        unsqueeze_270: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg165_1, -1);  arg165_1 = None
        unsqueeze_271: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_270, -1);  unsqueeze_270 = None
        add_80: "f32[1, 32, 28, 28]" = torch.ops.aten.add.Tensor(mul_68, unsqueeze_271);  mul_68 = unsqueeze_271 = None
        add_81: "f32[1, 32, 28, 28]" = torch.ops.aten.add.Tensor(add_78, add_80);  add_78 = add_80 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:75 in forward, code: return self.relu(x2)
        relu_11: "f32[1, 32, 28, 28]" = torch.ops.aten.relu.default(add_81);  add_81 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:79 in forward, code: x_se = x.mean((2, 3), keepdim=True)
        mean_1: "f32[1, 32, 1, 1]" = torch.ops.aten.mean.dim(relu_11, [2, 3], True)

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:80 in forward, code: x_se = self.conv_reduce(x_se)
        convolution_27: "f32[1, 8, 1, 1]" = torch.ops.aten.convolution.default(mean_1, arg166_1, arg167_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mean_1 = arg166_1 = arg167_1 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:81 in forward, code: x_se = self.act1(x_se)
        relu_12: "f32[1, 8, 1, 1]" = torch.ops.aten.relu.default(convolution_27);  convolution_27 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:82 in forward, code: x_se = self.conv_expand(x_se)
        convolution_28: "f32[1, 32, 1, 1]" = torch.ops.aten.convolution.default(relu_12, arg168_1, arg169_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_12 = arg168_1 = arg169_1 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:83 in forward, code: return x * self.gate(x_se)
        add_82: "f32[1, 32, 1, 1]" = torch.ops.aten.add.Tensor(convolution_28, 3);  convolution_28 = None
        clamp_min_1: "f32[1, 32, 1, 1]" = torch.ops.aten.clamp_min.default(add_82, 0);  add_82 = None
        clamp_max_1: "f32[1, 32, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_1, 6);  clamp_min_1 = None
        div_1: "f32[1, 32, 1, 1]" = torch.ops.aten.div.Tensor(clamp_max_1, 6);  clamp_max_1 = None
        mul_69: "f32[1, 32, 28, 28]" = torch.ops.aten.mul.Tensor(relu_11, div_1);  relu_11 = div_1 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:71 in forward, code: x1 = self.primary_conv(x)
        convolution_29: "f32[1, 20, 28, 28]" = torch.ops.aten.convolution.default(mul_69, arg170_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_69 = arg170_1 = None
        add_83: "f32[20]" = torch.ops.aten.add.Tensor(arg172_1, 1e-05);  arg172_1 = None
        rsqrt_34: "f32[20]" = torch.ops.aten.rsqrt.default(add_83);  add_83 = None
        unsqueeze_272: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg171_1, -1);  arg171_1 = None
        unsqueeze_273: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_272, -1);  unsqueeze_272 = None
        unsqueeze_274: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_34, -1);  rsqrt_34 = None
        unsqueeze_275: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_274, -1);  unsqueeze_274 = None
        sub_34: "f32[1, 20, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_29, unsqueeze_273);  convolution_29 = unsqueeze_273 = None
        mul_70: "f32[1, 20, 28, 28]" = torch.ops.aten.mul.Tensor(sub_34, unsqueeze_275);  sub_34 = unsqueeze_275 = None
        unsqueeze_276: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg173_1, -1);  arg173_1 = None
        unsqueeze_277: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_276, -1);  unsqueeze_276 = None
        mul_71: "f32[1, 20, 28, 28]" = torch.ops.aten.mul.Tensor(mul_70, unsqueeze_277);  mul_70 = unsqueeze_277 = None
        unsqueeze_278: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg174_1, -1);  arg174_1 = None
        unsqueeze_279: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_278, -1);  unsqueeze_278 = None
        add_84: "f32[1, 20, 28, 28]" = torch.ops.aten.add.Tensor(mul_71, unsqueeze_279);  mul_71 = unsqueeze_279 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:72 in forward, code: x2 = self.cheap_operation(x1)
        convolution_30: "f32[1, 20, 28, 28]" = torch.ops.aten.convolution.default(add_84, arg175_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 20);  arg175_1 = None
        add_85: "f32[20]" = torch.ops.aten.add.Tensor(arg177_1, 1e-05);  arg177_1 = None
        rsqrt_35: "f32[20]" = torch.ops.aten.rsqrt.default(add_85);  add_85 = None
        unsqueeze_280: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg176_1, -1);  arg176_1 = None
        unsqueeze_281: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_280, -1);  unsqueeze_280 = None
        unsqueeze_282: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_35, -1);  rsqrt_35 = None
        unsqueeze_283: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_282, -1);  unsqueeze_282 = None
        sub_35: "f32[1, 20, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_30, unsqueeze_281);  convolution_30 = unsqueeze_281 = None
        mul_72: "f32[1, 20, 28, 28]" = torch.ops.aten.mul.Tensor(sub_35, unsqueeze_283);  sub_35 = unsqueeze_283 = None
        unsqueeze_284: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg178_1, -1);  arg178_1 = None
        unsqueeze_285: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_284, -1);  unsqueeze_284 = None
        mul_73: "f32[1, 20, 28, 28]" = torch.ops.aten.mul.Tensor(mul_72, unsqueeze_285);  mul_72 = unsqueeze_285 = None
        unsqueeze_286: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg179_1, -1);  arg179_1 = None
        unsqueeze_287: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_286, -1);  unsqueeze_286 = None
        add_86: "f32[1, 20, 28, 28]" = torch.ops.aten.add.Tensor(mul_73, unsqueeze_287);  mul_73 = unsqueeze_287 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:74 in forward, code: x2 = x2 + bn(conv(x1))
        add_87: "f32[20]" = torch.ops.aten.add.Tensor(arg181_1, 1e-05);  arg181_1 = None
        rsqrt_36: "f32[20]" = torch.ops.aten.rsqrt.default(add_87);  add_87 = None
        unsqueeze_288: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg180_1, -1);  arg180_1 = None
        unsqueeze_289: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_288, -1);  unsqueeze_288 = None
        unsqueeze_290: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_36, -1);  rsqrt_36 = None
        unsqueeze_291: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_290, -1);  unsqueeze_290 = None
        sub_36: "f32[1, 20, 28, 28]" = torch.ops.aten.sub.Tensor(add_84, unsqueeze_289);  add_84 = unsqueeze_289 = None
        mul_74: "f32[1, 20, 28, 28]" = torch.ops.aten.mul.Tensor(sub_36, unsqueeze_291);  sub_36 = unsqueeze_291 = None
        unsqueeze_292: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg182_1, -1);  arg182_1 = None
        unsqueeze_293: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_292, -1);  unsqueeze_292 = None
        mul_75: "f32[1, 20, 28, 28]" = torch.ops.aten.mul.Tensor(mul_74, unsqueeze_293);  mul_74 = unsqueeze_293 = None
        unsqueeze_294: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg183_1, -1);  arg183_1 = None
        unsqueeze_295: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_294, -1);  unsqueeze_294 = None
        add_88: "f32[1, 20, 28, 28]" = torch.ops.aten.add.Tensor(mul_75, unsqueeze_295);  mul_75 = unsqueeze_295 = None
        add_89: "f32[1, 20, 28, 28]" = torch.ops.aten.add.Tensor(add_86, add_88);  add_86 = add_88 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:225 in forward, code: x += self.shortcut(shortcut)
        add_90: "f32[1, 20, 28, 28]" = torch.ops.aten.add.Tensor(add_89, add_74);  add_89 = add_74 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:71 in forward, code: x1 = self.primary_conv(x)
        convolution_31: "f32[1, 60, 28, 28]" = torch.ops.aten.convolution.default(add_90, arg184_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg184_1 = None
        add_91: "f32[60]" = torch.ops.aten.add.Tensor(arg186_1, 1e-05);  arg186_1 = None
        rsqrt_37: "f32[60]" = torch.ops.aten.rsqrt.default(add_91);  add_91 = None
        unsqueeze_296: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(arg185_1, -1);  arg185_1 = None
        unsqueeze_297: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_296, -1);  unsqueeze_296 = None
        unsqueeze_298: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_37, -1);  rsqrt_37 = None
        unsqueeze_299: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_298, -1);  unsqueeze_298 = None
        sub_37: "f32[1, 60, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_31, unsqueeze_297);  convolution_31 = unsqueeze_297 = None
        mul_76: "f32[1, 60, 28, 28]" = torch.ops.aten.mul.Tensor(sub_37, unsqueeze_299);  sub_37 = unsqueeze_299 = None
        unsqueeze_300: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(arg187_1, -1);  arg187_1 = None
        unsqueeze_301: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_300, -1);  unsqueeze_300 = None
        mul_77: "f32[1, 60, 28, 28]" = torch.ops.aten.mul.Tensor(mul_76, unsqueeze_301);  mul_76 = unsqueeze_301 = None
        unsqueeze_302: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(arg188_1, -1);  arg188_1 = None
        unsqueeze_303: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_302, -1);  unsqueeze_302 = None
        add_92: "f32[1, 60, 28, 28]" = torch.ops.aten.add.Tensor(mul_77, unsqueeze_303);  mul_77 = unsqueeze_303 = None
        relu_13: "f32[1, 60, 28, 28]" = torch.ops.aten.relu.default(add_92);  add_92 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:72 in forward, code: x2 = self.cheap_operation(x1)
        convolution_32: "f32[1, 60, 28, 28]" = torch.ops.aten.convolution.default(relu_13, arg189_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 60);  arg189_1 = None
        add_93: "f32[60]" = torch.ops.aten.add.Tensor(arg191_1, 1e-05);  arg191_1 = None
        rsqrt_38: "f32[60]" = torch.ops.aten.rsqrt.default(add_93);  add_93 = None
        unsqueeze_304: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(arg190_1, -1);  arg190_1 = None
        unsqueeze_305: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_304, -1);  unsqueeze_304 = None
        unsqueeze_306: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_38, -1);  rsqrt_38 = None
        unsqueeze_307: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_306, -1);  unsqueeze_306 = None
        sub_38: "f32[1, 60, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_32, unsqueeze_305);  convolution_32 = unsqueeze_305 = None
        mul_78: "f32[1, 60, 28, 28]" = torch.ops.aten.mul.Tensor(sub_38, unsqueeze_307);  sub_38 = unsqueeze_307 = None
        unsqueeze_308: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(arg192_1, -1);  arg192_1 = None
        unsqueeze_309: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_308, -1);  unsqueeze_308 = None
        mul_79: "f32[1, 60, 28, 28]" = torch.ops.aten.mul.Tensor(mul_78, unsqueeze_309);  mul_78 = unsqueeze_309 = None
        unsqueeze_310: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(arg193_1, -1);  arg193_1 = None
        unsqueeze_311: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_310, -1);  unsqueeze_310 = None
        add_94: "f32[1, 60, 28, 28]" = torch.ops.aten.add.Tensor(mul_79, unsqueeze_311);  mul_79 = unsqueeze_311 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:74 in forward, code: x2 = x2 + bn(conv(x1))
        add_95: "f32[60]" = torch.ops.aten.add.Tensor(arg195_1, 1e-05);  arg195_1 = None
        rsqrt_39: "f32[60]" = torch.ops.aten.rsqrt.default(add_95);  add_95 = None
        unsqueeze_312: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(arg194_1, -1);  arg194_1 = None
        unsqueeze_313: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_312, -1);  unsqueeze_312 = None
        unsqueeze_314: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_39, -1);  rsqrt_39 = None
        unsqueeze_315: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_314, -1);  unsqueeze_314 = None
        sub_39: "f32[1, 60, 28, 28]" = torch.ops.aten.sub.Tensor(relu_13, unsqueeze_313);  relu_13 = unsqueeze_313 = None
        mul_80: "f32[1, 60, 28, 28]" = torch.ops.aten.mul.Tensor(sub_39, unsqueeze_315);  sub_39 = unsqueeze_315 = None
        unsqueeze_316: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(arg196_1, -1);  arg196_1 = None
        unsqueeze_317: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_316, -1);  unsqueeze_316 = None
        mul_81: "f32[1, 60, 28, 28]" = torch.ops.aten.mul.Tensor(mul_80, unsqueeze_317);  mul_80 = unsqueeze_317 = None
        unsqueeze_318: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(arg197_1, -1);  arg197_1 = None
        unsqueeze_319: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_318, -1);  unsqueeze_318 = None
        add_96: "f32[1, 60, 28, 28]" = torch.ops.aten.add.Tensor(mul_81, unsqueeze_319);  mul_81 = unsqueeze_319 = None
        add_97: "f32[1, 60, 28, 28]" = torch.ops.aten.add.Tensor(add_94, add_96);  add_94 = add_96 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:75 in forward, code: return self.relu(x2)
        relu_14: "f32[1, 60, 28, 28]" = torch.ops.aten.relu.default(add_97);  add_97 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:215 in forward, code: x = self.conv_dw(x)
        convolution_33: "f32[1, 60, 14, 14]" = torch.ops.aten.convolution.default(relu_14, arg198_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 60);  relu_14 = arg198_1 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:216 in forward, code: x = self.bn_dw(x)
        add_98: "f32[60]" = torch.ops.aten.add.Tensor(arg200_1, 1e-05);  arg200_1 = None
        rsqrt_40: "f32[60]" = torch.ops.aten.rsqrt.default(add_98);  add_98 = None
        unsqueeze_320: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(arg199_1, -1);  arg199_1 = None
        unsqueeze_321: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_320, -1);  unsqueeze_320 = None
        unsqueeze_322: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_40, -1);  rsqrt_40 = None
        unsqueeze_323: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_322, -1);  unsqueeze_322 = None
        sub_40: "f32[1, 60, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_33, unsqueeze_321);  convolution_33 = unsqueeze_321 = None
        mul_82: "f32[1, 60, 14, 14]" = torch.ops.aten.mul.Tensor(sub_40, unsqueeze_323);  sub_40 = unsqueeze_323 = None
        unsqueeze_324: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(arg201_1, -1);  arg201_1 = None
        unsqueeze_325: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_324, -1);  unsqueeze_324 = None
        mul_83: "f32[1, 60, 14, 14]" = torch.ops.aten.mul.Tensor(mul_82, unsqueeze_325);  mul_82 = unsqueeze_325 = None
        unsqueeze_326: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(arg202_1, -1);  arg202_1 = None
        unsqueeze_327: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_326, -1);  unsqueeze_326 = None
        add_99: "f32[1, 60, 14, 14]" = torch.ops.aten.add.Tensor(mul_83, unsqueeze_327);  mul_83 = unsqueeze_327 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:71 in forward, code: x1 = self.primary_conv(x)
        convolution_34: "f32[1, 40, 14, 14]" = torch.ops.aten.convolution.default(add_99, arg203_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_99 = arg203_1 = None
        add_100: "f32[40]" = torch.ops.aten.add.Tensor(arg205_1, 1e-05);  arg205_1 = None
        rsqrt_41: "f32[40]" = torch.ops.aten.rsqrt.default(add_100);  add_100 = None
        unsqueeze_328: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg204_1, -1);  arg204_1 = None
        unsqueeze_329: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_328, -1);  unsqueeze_328 = None
        unsqueeze_330: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_41, -1);  rsqrt_41 = None
        unsqueeze_331: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_330, -1);  unsqueeze_330 = None
        sub_41: "f32[1, 40, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_34, unsqueeze_329);  convolution_34 = unsqueeze_329 = None
        mul_84: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(sub_41, unsqueeze_331);  sub_41 = unsqueeze_331 = None
        unsqueeze_332: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg206_1, -1);  arg206_1 = None
        unsqueeze_333: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_332, -1);  unsqueeze_332 = None
        mul_85: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(mul_84, unsqueeze_333);  mul_84 = unsqueeze_333 = None
        unsqueeze_334: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg207_1, -1);  arg207_1 = None
        unsqueeze_335: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_334, -1);  unsqueeze_334 = None
        add_101: "f32[1, 40, 14, 14]" = torch.ops.aten.add.Tensor(mul_85, unsqueeze_335);  mul_85 = unsqueeze_335 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:72 in forward, code: x2 = self.cheap_operation(x1)
        convolution_35: "f32[1, 40, 14, 14]" = torch.ops.aten.convolution.default(add_101, arg208_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 40);  arg208_1 = None
        add_102: "f32[40]" = torch.ops.aten.add.Tensor(arg210_1, 1e-05);  arg210_1 = None
        rsqrt_42: "f32[40]" = torch.ops.aten.rsqrt.default(add_102);  add_102 = None
        unsqueeze_336: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg209_1, -1);  arg209_1 = None
        unsqueeze_337: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_336, -1);  unsqueeze_336 = None
        unsqueeze_338: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_42, -1);  rsqrt_42 = None
        unsqueeze_339: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_338, -1);  unsqueeze_338 = None
        sub_42: "f32[1, 40, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_35, unsqueeze_337);  convolution_35 = unsqueeze_337 = None
        mul_86: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(sub_42, unsqueeze_339);  sub_42 = unsqueeze_339 = None
        unsqueeze_340: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg211_1, -1);  arg211_1 = None
        unsqueeze_341: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_340, -1);  unsqueeze_340 = None
        mul_87: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(mul_86, unsqueeze_341);  mul_86 = unsqueeze_341 = None
        unsqueeze_342: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg212_1, -1);  arg212_1 = None
        unsqueeze_343: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_342, -1);  unsqueeze_342 = None
        add_103: "f32[1, 40, 14, 14]" = torch.ops.aten.add.Tensor(mul_87, unsqueeze_343);  mul_87 = unsqueeze_343 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:74 in forward, code: x2 = x2 + bn(conv(x1))
        add_104: "f32[40]" = torch.ops.aten.add.Tensor(arg214_1, 1e-05);  arg214_1 = None
        rsqrt_43: "f32[40]" = torch.ops.aten.rsqrt.default(add_104);  add_104 = None
        unsqueeze_344: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg213_1, -1);  arg213_1 = None
        unsqueeze_345: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_344, -1);  unsqueeze_344 = None
        unsqueeze_346: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_43, -1);  rsqrt_43 = None
        unsqueeze_347: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_346, -1);  unsqueeze_346 = None
        sub_43: "f32[1, 40, 14, 14]" = torch.ops.aten.sub.Tensor(add_101, unsqueeze_345);  add_101 = unsqueeze_345 = None
        mul_88: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(sub_43, unsqueeze_347);  sub_43 = unsqueeze_347 = None
        unsqueeze_348: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg215_1, -1);  arg215_1 = None
        unsqueeze_349: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_348, -1);  unsqueeze_348 = None
        mul_89: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(mul_88, unsqueeze_349);  mul_88 = unsqueeze_349 = None
        unsqueeze_350: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg216_1, -1);  arg216_1 = None
        unsqueeze_351: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_350, -1);  unsqueeze_350 = None
        add_105: "f32[1, 40, 14, 14]" = torch.ops.aten.add.Tensor(mul_89, unsqueeze_351);  mul_89 = unsqueeze_351 = None
        add_106: "f32[1, 40, 14, 14]" = torch.ops.aten.add.Tensor(add_103, add_105);  add_103 = add_105 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:225 in forward, code: x += self.shortcut(shortcut)
        convolution_36: "f32[1, 20, 14, 14]" = torch.ops.aten.convolution.default(add_90, arg217_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 20);  add_90 = arg217_1 = None
        add_107: "f32[20]" = torch.ops.aten.add.Tensor(arg219_1, 1e-05);  arg219_1 = None
        rsqrt_44: "f32[20]" = torch.ops.aten.rsqrt.default(add_107);  add_107 = None
        unsqueeze_352: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg218_1, -1);  arg218_1 = None
        unsqueeze_353: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_352, -1);  unsqueeze_352 = None
        unsqueeze_354: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_44, -1);  rsqrt_44 = None
        unsqueeze_355: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_354, -1);  unsqueeze_354 = None
        sub_44: "f32[1, 20, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_36, unsqueeze_353);  convolution_36 = unsqueeze_353 = None
        mul_90: "f32[1, 20, 14, 14]" = torch.ops.aten.mul.Tensor(sub_44, unsqueeze_355);  sub_44 = unsqueeze_355 = None
        unsqueeze_356: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg220_1, -1);  arg220_1 = None
        unsqueeze_357: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_356, -1);  unsqueeze_356 = None
        mul_91: "f32[1, 20, 14, 14]" = torch.ops.aten.mul.Tensor(mul_90, unsqueeze_357);  mul_90 = unsqueeze_357 = None
        unsqueeze_358: "f32[20, 1]" = torch.ops.aten.unsqueeze.default(arg221_1, -1);  arg221_1 = None
        unsqueeze_359: "f32[20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_358, -1);  unsqueeze_358 = None
        add_108: "f32[1, 20, 14, 14]" = torch.ops.aten.add.Tensor(mul_91, unsqueeze_359);  mul_91 = unsqueeze_359 = None
        convolution_37: "f32[1, 40, 14, 14]" = torch.ops.aten.convolution.default(add_108, arg222_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_108 = arg222_1 = None
        add_109: "f32[40]" = torch.ops.aten.add.Tensor(arg224_1, 1e-05);  arg224_1 = None
        rsqrt_45: "f32[40]" = torch.ops.aten.rsqrt.default(add_109);  add_109 = None
        unsqueeze_360: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg223_1, -1);  arg223_1 = None
        unsqueeze_361: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_360, -1);  unsqueeze_360 = None
        unsqueeze_362: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_45, -1);  rsqrt_45 = None
        unsqueeze_363: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_362, -1);  unsqueeze_362 = None
        sub_45: "f32[1, 40, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_37, unsqueeze_361);  convolution_37 = unsqueeze_361 = None
        mul_92: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(sub_45, unsqueeze_363);  sub_45 = unsqueeze_363 = None
        unsqueeze_364: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg225_1, -1);  arg225_1 = None
        unsqueeze_365: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_364, -1);  unsqueeze_364 = None
        mul_93: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(mul_92, unsqueeze_365);  mul_92 = unsqueeze_365 = None
        unsqueeze_366: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg226_1, -1);  arg226_1 = None
        unsqueeze_367: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_366, -1);  unsqueeze_366 = None
        add_110: "f32[1, 40, 14, 14]" = torch.ops.aten.add.Tensor(mul_93, unsqueeze_367);  mul_93 = unsqueeze_367 = None
        add_111: "f32[1, 40, 14, 14]" = torch.ops.aten.add.Tensor(add_106, add_110);  add_106 = add_110 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:71 in forward, code: x1 = self.primary_conv(x)
        convolution_38: "f32[1, 52, 14, 14]" = torch.ops.aten.convolution.default(add_111, arg227_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg227_1 = None
        add_112: "f32[52]" = torch.ops.aten.add.Tensor(arg229_1, 1e-05);  arg229_1 = None
        rsqrt_46: "f32[52]" = torch.ops.aten.rsqrt.default(add_112);  add_112 = None
        unsqueeze_368: "f32[52, 1]" = torch.ops.aten.unsqueeze.default(arg228_1, -1);  arg228_1 = None
        unsqueeze_369: "f32[52, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_368, -1);  unsqueeze_368 = None
        unsqueeze_370: "f32[52, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_46, -1);  rsqrt_46 = None
        unsqueeze_371: "f32[52, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_370, -1);  unsqueeze_370 = None
        sub_46: "f32[1, 52, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_38, unsqueeze_369);  convolution_38 = unsqueeze_369 = None
        mul_94: "f32[1, 52, 14, 14]" = torch.ops.aten.mul.Tensor(sub_46, unsqueeze_371);  sub_46 = unsqueeze_371 = None
        unsqueeze_372: "f32[52, 1]" = torch.ops.aten.unsqueeze.default(arg230_1, -1);  arg230_1 = None
        unsqueeze_373: "f32[52, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_372, -1);  unsqueeze_372 = None
        mul_95: "f32[1, 52, 14, 14]" = torch.ops.aten.mul.Tensor(mul_94, unsqueeze_373);  mul_94 = unsqueeze_373 = None
        unsqueeze_374: "f32[52, 1]" = torch.ops.aten.unsqueeze.default(arg231_1, -1);  arg231_1 = None
        unsqueeze_375: "f32[52, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_374, -1);  unsqueeze_374 = None
        add_113: "f32[1, 52, 14, 14]" = torch.ops.aten.add.Tensor(mul_95, unsqueeze_375);  mul_95 = unsqueeze_375 = None
        relu_15: "f32[1, 52, 14, 14]" = torch.ops.aten.relu.default(add_113);  add_113 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:72 in forward, code: x2 = self.cheap_operation(x1)
        convolution_39: "f32[1, 52, 14, 14]" = torch.ops.aten.convolution.default(relu_15, arg232_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 52);  arg232_1 = None
        add_114: "f32[52]" = torch.ops.aten.add.Tensor(arg234_1, 1e-05);  arg234_1 = None
        rsqrt_47: "f32[52]" = torch.ops.aten.rsqrt.default(add_114);  add_114 = None
        unsqueeze_376: "f32[52, 1]" = torch.ops.aten.unsqueeze.default(arg233_1, -1);  arg233_1 = None
        unsqueeze_377: "f32[52, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_376, -1);  unsqueeze_376 = None
        unsqueeze_378: "f32[52, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_47, -1);  rsqrt_47 = None
        unsqueeze_379: "f32[52, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_378, -1);  unsqueeze_378 = None
        sub_47: "f32[1, 52, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_39, unsqueeze_377);  convolution_39 = unsqueeze_377 = None
        mul_96: "f32[1, 52, 14, 14]" = torch.ops.aten.mul.Tensor(sub_47, unsqueeze_379);  sub_47 = unsqueeze_379 = None
        unsqueeze_380: "f32[52, 1]" = torch.ops.aten.unsqueeze.default(arg235_1, -1);  arg235_1 = None
        unsqueeze_381: "f32[52, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_380, -1);  unsqueeze_380 = None
        mul_97: "f32[1, 52, 14, 14]" = torch.ops.aten.mul.Tensor(mul_96, unsqueeze_381);  mul_96 = unsqueeze_381 = None
        unsqueeze_382: "f32[52, 1]" = torch.ops.aten.unsqueeze.default(arg236_1, -1);  arg236_1 = None
        unsqueeze_383: "f32[52, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_382, -1);  unsqueeze_382 = None
        add_115: "f32[1, 52, 14, 14]" = torch.ops.aten.add.Tensor(mul_97, unsqueeze_383);  mul_97 = unsqueeze_383 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:74 in forward, code: x2 = x2 + bn(conv(x1))
        add_116: "f32[52]" = torch.ops.aten.add.Tensor(arg238_1, 1e-05);  arg238_1 = None
        rsqrt_48: "f32[52]" = torch.ops.aten.rsqrt.default(add_116);  add_116 = None
        unsqueeze_384: "f32[52, 1]" = torch.ops.aten.unsqueeze.default(arg237_1, -1);  arg237_1 = None
        unsqueeze_385: "f32[52, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_384, -1);  unsqueeze_384 = None
        unsqueeze_386: "f32[52, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_48, -1);  rsqrt_48 = None
        unsqueeze_387: "f32[52, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_386, -1);  unsqueeze_386 = None
        sub_48: "f32[1, 52, 14, 14]" = torch.ops.aten.sub.Tensor(relu_15, unsqueeze_385);  relu_15 = unsqueeze_385 = None
        mul_98: "f32[1, 52, 14, 14]" = torch.ops.aten.mul.Tensor(sub_48, unsqueeze_387);  sub_48 = unsqueeze_387 = None
        unsqueeze_388: "f32[52, 1]" = torch.ops.aten.unsqueeze.default(arg239_1, -1);  arg239_1 = None
        unsqueeze_389: "f32[52, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_388, -1);  unsqueeze_388 = None
        mul_99: "f32[1, 52, 14, 14]" = torch.ops.aten.mul.Tensor(mul_98, unsqueeze_389);  mul_98 = unsqueeze_389 = None
        unsqueeze_390: "f32[52, 1]" = torch.ops.aten.unsqueeze.default(arg240_1, -1);  arg240_1 = None
        unsqueeze_391: "f32[52, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_390, -1);  unsqueeze_390 = None
        add_117: "f32[1, 52, 14, 14]" = torch.ops.aten.add.Tensor(mul_99, unsqueeze_391);  mul_99 = unsqueeze_391 = None
        add_118: "f32[1, 52, 14, 14]" = torch.ops.aten.add.Tensor(add_115, add_117);  add_115 = add_117 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:75 in forward, code: return self.relu(x2)
        relu_16: "f32[1, 52, 14, 14]" = torch.ops.aten.relu.default(add_118);  add_118 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:71 in forward, code: x1 = self.primary_conv(x)
        convolution_40: "f32[1, 40, 14, 14]" = torch.ops.aten.convolution.default(relu_16, arg241_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_16 = arg241_1 = None
        add_119: "f32[40]" = torch.ops.aten.add.Tensor(arg243_1, 1e-05);  arg243_1 = None
        rsqrt_49: "f32[40]" = torch.ops.aten.rsqrt.default(add_119);  add_119 = None
        unsqueeze_392: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg242_1, -1);  arg242_1 = None
        unsqueeze_393: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_392, -1);  unsqueeze_392 = None
        unsqueeze_394: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_49, -1);  rsqrt_49 = None
        unsqueeze_395: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_394, -1);  unsqueeze_394 = None
        sub_49: "f32[1, 40, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_40, unsqueeze_393);  convolution_40 = unsqueeze_393 = None
        mul_100: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(sub_49, unsqueeze_395);  sub_49 = unsqueeze_395 = None
        unsqueeze_396: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg244_1, -1);  arg244_1 = None
        unsqueeze_397: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_396, -1);  unsqueeze_396 = None
        mul_101: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(mul_100, unsqueeze_397);  mul_100 = unsqueeze_397 = None
        unsqueeze_398: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg245_1, -1);  arg245_1 = None
        unsqueeze_399: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_398, -1);  unsqueeze_398 = None
        add_120: "f32[1, 40, 14, 14]" = torch.ops.aten.add.Tensor(mul_101, unsqueeze_399);  mul_101 = unsqueeze_399 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:72 in forward, code: x2 = self.cheap_operation(x1)
        convolution_41: "f32[1, 40, 14, 14]" = torch.ops.aten.convolution.default(add_120, arg246_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 40);  arg246_1 = None
        add_121: "f32[40]" = torch.ops.aten.add.Tensor(arg248_1, 1e-05);  arg248_1 = None
        rsqrt_50: "f32[40]" = torch.ops.aten.rsqrt.default(add_121);  add_121 = None
        unsqueeze_400: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg247_1, -1);  arg247_1 = None
        unsqueeze_401: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_400, -1);  unsqueeze_400 = None
        unsqueeze_402: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_50, -1);  rsqrt_50 = None
        unsqueeze_403: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_402, -1);  unsqueeze_402 = None
        sub_50: "f32[1, 40, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_41, unsqueeze_401);  convolution_41 = unsqueeze_401 = None
        mul_102: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(sub_50, unsqueeze_403);  sub_50 = unsqueeze_403 = None
        unsqueeze_404: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg249_1, -1);  arg249_1 = None
        unsqueeze_405: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_404, -1);  unsqueeze_404 = None
        mul_103: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(mul_102, unsqueeze_405);  mul_102 = unsqueeze_405 = None
        unsqueeze_406: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg250_1, -1);  arg250_1 = None
        unsqueeze_407: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_406, -1);  unsqueeze_406 = None
        add_122: "f32[1, 40, 14, 14]" = torch.ops.aten.add.Tensor(mul_103, unsqueeze_407);  mul_103 = unsqueeze_407 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:74 in forward, code: x2 = x2 + bn(conv(x1))
        add_123: "f32[40]" = torch.ops.aten.add.Tensor(arg252_1, 1e-05);  arg252_1 = None
        rsqrt_51: "f32[40]" = torch.ops.aten.rsqrt.default(add_123);  add_123 = None
        unsqueeze_408: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg251_1, -1);  arg251_1 = None
        unsqueeze_409: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_408, -1);  unsqueeze_408 = None
        unsqueeze_410: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_51, -1);  rsqrt_51 = None
        unsqueeze_411: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_410, -1);  unsqueeze_410 = None
        sub_51: "f32[1, 40, 14, 14]" = torch.ops.aten.sub.Tensor(add_120, unsqueeze_409);  add_120 = unsqueeze_409 = None
        mul_104: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(sub_51, unsqueeze_411);  sub_51 = unsqueeze_411 = None
        unsqueeze_412: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg253_1, -1);  arg253_1 = None
        unsqueeze_413: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_412, -1);  unsqueeze_412 = None
        mul_105: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(mul_104, unsqueeze_413);  mul_104 = unsqueeze_413 = None
        unsqueeze_414: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg254_1, -1);  arg254_1 = None
        unsqueeze_415: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_414, -1);  unsqueeze_414 = None
        add_124: "f32[1, 40, 14, 14]" = torch.ops.aten.add.Tensor(mul_105, unsqueeze_415);  mul_105 = unsqueeze_415 = None
        add_125: "f32[1, 40, 14, 14]" = torch.ops.aten.add.Tensor(add_122, add_124);  add_122 = add_124 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:225 in forward, code: x += self.shortcut(shortcut)
        add_126: "f32[1, 40, 14, 14]" = torch.ops.aten.add.Tensor(add_125, add_111);  add_125 = add_111 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:71 in forward, code: x1 = self.primary_conv(x)
        convolution_42: "f32[1, 60, 14, 14]" = torch.ops.aten.convolution.default(add_126, arg255_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg255_1 = None
        add_127: "f32[60]" = torch.ops.aten.add.Tensor(arg257_1, 1e-05);  arg257_1 = None
        rsqrt_52: "f32[60]" = torch.ops.aten.rsqrt.default(add_127);  add_127 = None
        unsqueeze_416: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(arg256_1, -1);  arg256_1 = None
        unsqueeze_417: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_416, -1);  unsqueeze_416 = None
        unsqueeze_418: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_52, -1);  rsqrt_52 = None
        unsqueeze_419: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_418, -1);  unsqueeze_418 = None
        sub_52: "f32[1, 60, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_42, unsqueeze_417);  convolution_42 = unsqueeze_417 = None
        mul_106: "f32[1, 60, 14, 14]" = torch.ops.aten.mul.Tensor(sub_52, unsqueeze_419);  sub_52 = unsqueeze_419 = None
        unsqueeze_420: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(arg258_1, -1);  arg258_1 = None
        unsqueeze_421: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_420, -1);  unsqueeze_420 = None
        mul_107: "f32[1, 60, 14, 14]" = torch.ops.aten.mul.Tensor(mul_106, unsqueeze_421);  mul_106 = unsqueeze_421 = None
        unsqueeze_422: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(arg259_1, -1);  arg259_1 = None
        unsqueeze_423: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_422, -1);  unsqueeze_422 = None
        add_128: "f32[1, 60, 14, 14]" = torch.ops.aten.add.Tensor(mul_107, unsqueeze_423);  mul_107 = unsqueeze_423 = None
        relu_17: "f32[1, 60, 14, 14]" = torch.ops.aten.relu.default(add_128);  add_128 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:72 in forward, code: x2 = self.cheap_operation(x1)
        convolution_43: "f32[1, 60, 14, 14]" = torch.ops.aten.convolution.default(relu_17, arg260_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 60);  arg260_1 = None
        add_129: "f32[60]" = torch.ops.aten.add.Tensor(arg262_1, 1e-05);  arg262_1 = None
        rsqrt_53: "f32[60]" = torch.ops.aten.rsqrt.default(add_129);  add_129 = None
        unsqueeze_424: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(arg261_1, -1);  arg261_1 = None
        unsqueeze_425: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_424, -1);  unsqueeze_424 = None
        unsqueeze_426: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_53, -1);  rsqrt_53 = None
        unsqueeze_427: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_426, -1);  unsqueeze_426 = None
        sub_53: "f32[1, 60, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_43, unsqueeze_425);  convolution_43 = unsqueeze_425 = None
        mul_108: "f32[1, 60, 14, 14]" = torch.ops.aten.mul.Tensor(sub_53, unsqueeze_427);  sub_53 = unsqueeze_427 = None
        unsqueeze_428: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(arg263_1, -1);  arg263_1 = None
        unsqueeze_429: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_428, -1);  unsqueeze_428 = None
        mul_109: "f32[1, 60, 14, 14]" = torch.ops.aten.mul.Tensor(mul_108, unsqueeze_429);  mul_108 = unsqueeze_429 = None
        unsqueeze_430: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(arg264_1, -1);  arg264_1 = None
        unsqueeze_431: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_430, -1);  unsqueeze_430 = None
        add_130: "f32[1, 60, 14, 14]" = torch.ops.aten.add.Tensor(mul_109, unsqueeze_431);  mul_109 = unsqueeze_431 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:74 in forward, code: x2 = x2 + bn(conv(x1))
        add_131: "f32[60]" = torch.ops.aten.add.Tensor(arg266_1, 1e-05);  arg266_1 = None
        rsqrt_54: "f32[60]" = torch.ops.aten.rsqrt.default(add_131);  add_131 = None
        unsqueeze_432: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(arg265_1, -1);  arg265_1 = None
        unsqueeze_433: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_432, -1);  unsqueeze_432 = None
        unsqueeze_434: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_54, -1);  rsqrt_54 = None
        unsqueeze_435: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_434, -1);  unsqueeze_434 = None
        sub_54: "f32[1, 60, 14, 14]" = torch.ops.aten.sub.Tensor(relu_17, unsqueeze_433);  relu_17 = unsqueeze_433 = None
        mul_110: "f32[1, 60, 14, 14]" = torch.ops.aten.mul.Tensor(sub_54, unsqueeze_435);  sub_54 = unsqueeze_435 = None
        unsqueeze_436: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(arg267_1, -1);  arg267_1 = None
        unsqueeze_437: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_436, -1);  unsqueeze_436 = None
        mul_111: "f32[1, 60, 14, 14]" = torch.ops.aten.mul.Tensor(mul_110, unsqueeze_437);  mul_110 = unsqueeze_437 = None
        unsqueeze_438: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(arg268_1, -1);  arg268_1 = None
        unsqueeze_439: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_438, -1);  unsqueeze_438 = None
        add_132: "f32[1, 60, 14, 14]" = torch.ops.aten.add.Tensor(mul_111, unsqueeze_439);  mul_111 = unsqueeze_439 = None
        add_133: "f32[1, 60, 14, 14]" = torch.ops.aten.add.Tensor(add_130, add_132);  add_130 = add_132 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:75 in forward, code: return self.relu(x2)
        relu_18: "f32[1, 60, 14, 14]" = torch.ops.aten.relu.default(add_133);  add_133 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:71 in forward, code: x1 = self.primary_conv(x)
        convolution_44: "f32[1, 40, 14, 14]" = torch.ops.aten.convolution.default(relu_18, arg269_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_18 = arg269_1 = None
        add_134: "f32[40]" = torch.ops.aten.add.Tensor(arg271_1, 1e-05);  arg271_1 = None
        rsqrt_55: "f32[40]" = torch.ops.aten.rsqrt.default(add_134);  add_134 = None
        unsqueeze_440: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg270_1, -1);  arg270_1 = None
        unsqueeze_441: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_440, -1);  unsqueeze_440 = None
        unsqueeze_442: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_55, -1);  rsqrt_55 = None
        unsqueeze_443: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_442, -1);  unsqueeze_442 = None
        sub_55: "f32[1, 40, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_44, unsqueeze_441);  convolution_44 = unsqueeze_441 = None
        mul_112: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(sub_55, unsqueeze_443);  sub_55 = unsqueeze_443 = None
        unsqueeze_444: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg272_1, -1);  arg272_1 = None
        unsqueeze_445: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_444, -1);  unsqueeze_444 = None
        mul_113: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(mul_112, unsqueeze_445);  mul_112 = unsqueeze_445 = None
        unsqueeze_446: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg273_1, -1);  arg273_1 = None
        unsqueeze_447: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_446, -1);  unsqueeze_446 = None
        add_135: "f32[1, 40, 14, 14]" = torch.ops.aten.add.Tensor(mul_113, unsqueeze_447);  mul_113 = unsqueeze_447 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:72 in forward, code: x2 = self.cheap_operation(x1)
        convolution_45: "f32[1, 40, 14, 14]" = torch.ops.aten.convolution.default(add_135, arg274_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 40);  arg274_1 = None
        add_136: "f32[40]" = torch.ops.aten.add.Tensor(arg276_1, 1e-05);  arg276_1 = None
        rsqrt_56: "f32[40]" = torch.ops.aten.rsqrt.default(add_136);  add_136 = None
        unsqueeze_448: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg275_1, -1);  arg275_1 = None
        unsqueeze_449: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_448, -1);  unsqueeze_448 = None
        unsqueeze_450: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_56, -1);  rsqrt_56 = None
        unsqueeze_451: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_450, -1);  unsqueeze_450 = None
        sub_56: "f32[1, 40, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_45, unsqueeze_449);  convolution_45 = unsqueeze_449 = None
        mul_114: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(sub_56, unsqueeze_451);  sub_56 = unsqueeze_451 = None
        unsqueeze_452: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg277_1, -1);  arg277_1 = None
        unsqueeze_453: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_452, -1);  unsqueeze_452 = None
        mul_115: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(mul_114, unsqueeze_453);  mul_114 = unsqueeze_453 = None
        unsqueeze_454: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg278_1, -1);  arg278_1 = None
        unsqueeze_455: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_454, -1);  unsqueeze_454 = None
        add_137: "f32[1, 40, 14, 14]" = torch.ops.aten.add.Tensor(mul_115, unsqueeze_455);  mul_115 = unsqueeze_455 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:74 in forward, code: x2 = x2 + bn(conv(x1))
        add_138: "f32[40]" = torch.ops.aten.add.Tensor(arg280_1, 1e-05);  arg280_1 = None
        rsqrt_57: "f32[40]" = torch.ops.aten.rsqrt.default(add_138);  add_138 = None
        unsqueeze_456: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg279_1, -1);  arg279_1 = None
        unsqueeze_457: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_456, -1);  unsqueeze_456 = None
        unsqueeze_458: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_57, -1);  rsqrt_57 = None
        unsqueeze_459: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_458, -1);  unsqueeze_458 = None
        sub_57: "f32[1, 40, 14, 14]" = torch.ops.aten.sub.Tensor(add_135, unsqueeze_457);  add_135 = unsqueeze_457 = None
        mul_116: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(sub_57, unsqueeze_459);  sub_57 = unsqueeze_459 = None
        unsqueeze_460: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg281_1, -1);  arg281_1 = None
        unsqueeze_461: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_460, -1);  unsqueeze_460 = None
        mul_117: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(mul_116, unsqueeze_461);  mul_116 = unsqueeze_461 = None
        unsqueeze_462: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg282_1, -1);  arg282_1 = None
        unsqueeze_463: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_462, -1);  unsqueeze_462 = None
        add_139: "f32[1, 40, 14, 14]" = torch.ops.aten.add.Tensor(mul_117, unsqueeze_463);  mul_117 = unsqueeze_463 = None
        add_140: "f32[1, 40, 14, 14]" = torch.ops.aten.add.Tensor(add_137, add_139);  add_137 = add_139 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:225 in forward, code: x += self.shortcut(shortcut)
        add_141: "f32[1, 40, 14, 14]" = torch.ops.aten.add.Tensor(add_140, add_126);  add_140 = add_126 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:71 in forward, code: x1 = self.primary_conv(x)
        convolution_46: "f32[1, 60, 14, 14]" = torch.ops.aten.convolution.default(add_141, arg283_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg283_1 = None
        add_142: "f32[60]" = torch.ops.aten.add.Tensor(arg285_1, 1e-05);  arg285_1 = None
        rsqrt_58: "f32[60]" = torch.ops.aten.rsqrt.default(add_142);  add_142 = None
        unsqueeze_464: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(arg284_1, -1);  arg284_1 = None
        unsqueeze_465: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_464, -1);  unsqueeze_464 = None
        unsqueeze_466: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_58, -1);  rsqrt_58 = None
        unsqueeze_467: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_466, -1);  unsqueeze_466 = None
        sub_58: "f32[1, 60, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_46, unsqueeze_465);  convolution_46 = unsqueeze_465 = None
        mul_118: "f32[1, 60, 14, 14]" = torch.ops.aten.mul.Tensor(sub_58, unsqueeze_467);  sub_58 = unsqueeze_467 = None
        unsqueeze_468: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(arg286_1, -1);  arg286_1 = None
        unsqueeze_469: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_468, -1);  unsqueeze_468 = None
        mul_119: "f32[1, 60, 14, 14]" = torch.ops.aten.mul.Tensor(mul_118, unsqueeze_469);  mul_118 = unsqueeze_469 = None
        unsqueeze_470: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(arg287_1, -1);  arg287_1 = None
        unsqueeze_471: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_470, -1);  unsqueeze_470 = None
        add_143: "f32[1, 60, 14, 14]" = torch.ops.aten.add.Tensor(mul_119, unsqueeze_471);  mul_119 = unsqueeze_471 = None
        relu_19: "f32[1, 60, 14, 14]" = torch.ops.aten.relu.default(add_143);  add_143 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:72 in forward, code: x2 = self.cheap_operation(x1)
        convolution_47: "f32[1, 60, 14, 14]" = torch.ops.aten.convolution.default(relu_19, arg288_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 60);  arg288_1 = None
        add_144: "f32[60]" = torch.ops.aten.add.Tensor(arg290_1, 1e-05);  arg290_1 = None
        rsqrt_59: "f32[60]" = torch.ops.aten.rsqrt.default(add_144);  add_144 = None
        unsqueeze_472: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(arg289_1, -1);  arg289_1 = None
        unsqueeze_473: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_472, -1);  unsqueeze_472 = None
        unsqueeze_474: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_59, -1);  rsqrt_59 = None
        unsqueeze_475: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_474, -1);  unsqueeze_474 = None
        sub_59: "f32[1, 60, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_47, unsqueeze_473);  convolution_47 = unsqueeze_473 = None
        mul_120: "f32[1, 60, 14, 14]" = torch.ops.aten.mul.Tensor(sub_59, unsqueeze_475);  sub_59 = unsqueeze_475 = None
        unsqueeze_476: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(arg291_1, -1);  arg291_1 = None
        unsqueeze_477: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_476, -1);  unsqueeze_476 = None
        mul_121: "f32[1, 60, 14, 14]" = torch.ops.aten.mul.Tensor(mul_120, unsqueeze_477);  mul_120 = unsqueeze_477 = None
        unsqueeze_478: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(arg292_1, -1);  arg292_1 = None
        unsqueeze_479: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_478, -1);  unsqueeze_478 = None
        add_145: "f32[1, 60, 14, 14]" = torch.ops.aten.add.Tensor(mul_121, unsqueeze_479);  mul_121 = unsqueeze_479 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:74 in forward, code: x2 = x2 + bn(conv(x1))
        add_146: "f32[60]" = torch.ops.aten.add.Tensor(arg294_1, 1e-05);  arg294_1 = None
        rsqrt_60: "f32[60]" = torch.ops.aten.rsqrt.default(add_146);  add_146 = None
        unsqueeze_480: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(arg293_1, -1);  arg293_1 = None
        unsqueeze_481: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_480, -1);  unsqueeze_480 = None
        unsqueeze_482: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_60, -1);  rsqrt_60 = None
        unsqueeze_483: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_482, -1);  unsqueeze_482 = None
        sub_60: "f32[1, 60, 14, 14]" = torch.ops.aten.sub.Tensor(relu_19, unsqueeze_481);  relu_19 = unsqueeze_481 = None
        mul_122: "f32[1, 60, 14, 14]" = torch.ops.aten.mul.Tensor(sub_60, unsqueeze_483);  sub_60 = unsqueeze_483 = None
        unsqueeze_484: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(arg295_1, -1);  arg295_1 = None
        unsqueeze_485: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_484, -1);  unsqueeze_484 = None
        mul_123: "f32[1, 60, 14, 14]" = torch.ops.aten.mul.Tensor(mul_122, unsqueeze_485);  mul_122 = unsqueeze_485 = None
        unsqueeze_486: "f32[60, 1]" = torch.ops.aten.unsqueeze.default(arg296_1, -1);  arg296_1 = None
        unsqueeze_487: "f32[60, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_486, -1);  unsqueeze_486 = None
        add_147: "f32[1, 60, 14, 14]" = torch.ops.aten.add.Tensor(mul_123, unsqueeze_487);  mul_123 = unsqueeze_487 = None
        add_148: "f32[1, 60, 14, 14]" = torch.ops.aten.add.Tensor(add_145, add_147);  add_145 = add_147 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:75 in forward, code: return self.relu(x2)
        relu_20: "f32[1, 60, 14, 14]" = torch.ops.aten.relu.default(add_148);  add_148 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:71 in forward, code: x1 = self.primary_conv(x)
        convolution_48: "f32[1, 40, 14, 14]" = torch.ops.aten.convolution.default(relu_20, arg297_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_20 = arg297_1 = None
        add_149: "f32[40]" = torch.ops.aten.add.Tensor(arg299_1, 1e-05);  arg299_1 = None
        rsqrt_61: "f32[40]" = torch.ops.aten.rsqrt.default(add_149);  add_149 = None
        unsqueeze_488: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg298_1, -1);  arg298_1 = None
        unsqueeze_489: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_488, -1);  unsqueeze_488 = None
        unsqueeze_490: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_61, -1);  rsqrt_61 = None
        unsqueeze_491: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_490, -1);  unsqueeze_490 = None
        sub_61: "f32[1, 40, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_48, unsqueeze_489);  convolution_48 = unsqueeze_489 = None
        mul_124: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(sub_61, unsqueeze_491);  sub_61 = unsqueeze_491 = None
        unsqueeze_492: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg300_1, -1);  arg300_1 = None
        unsqueeze_493: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_492, -1);  unsqueeze_492 = None
        mul_125: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(mul_124, unsqueeze_493);  mul_124 = unsqueeze_493 = None
        unsqueeze_494: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg301_1, -1);  arg301_1 = None
        unsqueeze_495: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_494, -1);  unsqueeze_494 = None
        add_150: "f32[1, 40, 14, 14]" = torch.ops.aten.add.Tensor(mul_125, unsqueeze_495);  mul_125 = unsqueeze_495 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:72 in forward, code: x2 = self.cheap_operation(x1)
        convolution_49: "f32[1, 40, 14, 14]" = torch.ops.aten.convolution.default(add_150, arg302_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 40);  arg302_1 = None
        add_151: "f32[40]" = torch.ops.aten.add.Tensor(arg304_1, 1e-05);  arg304_1 = None
        rsqrt_62: "f32[40]" = torch.ops.aten.rsqrt.default(add_151);  add_151 = None
        unsqueeze_496: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg303_1, -1);  arg303_1 = None
        unsqueeze_497: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_496, -1);  unsqueeze_496 = None
        unsqueeze_498: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_62, -1);  rsqrt_62 = None
        unsqueeze_499: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_498, -1);  unsqueeze_498 = None
        sub_62: "f32[1, 40, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_49, unsqueeze_497);  convolution_49 = unsqueeze_497 = None
        mul_126: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(sub_62, unsqueeze_499);  sub_62 = unsqueeze_499 = None
        unsqueeze_500: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg305_1, -1);  arg305_1 = None
        unsqueeze_501: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_500, -1);  unsqueeze_500 = None
        mul_127: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(mul_126, unsqueeze_501);  mul_126 = unsqueeze_501 = None
        unsqueeze_502: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg306_1, -1);  arg306_1 = None
        unsqueeze_503: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_502, -1);  unsqueeze_502 = None
        add_152: "f32[1, 40, 14, 14]" = torch.ops.aten.add.Tensor(mul_127, unsqueeze_503);  mul_127 = unsqueeze_503 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:74 in forward, code: x2 = x2 + bn(conv(x1))
        add_153: "f32[40]" = torch.ops.aten.add.Tensor(arg308_1, 1e-05);  arg308_1 = None
        rsqrt_63: "f32[40]" = torch.ops.aten.rsqrt.default(add_153);  add_153 = None
        unsqueeze_504: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg307_1, -1);  arg307_1 = None
        unsqueeze_505: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_504, -1);  unsqueeze_504 = None
        unsqueeze_506: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_63, -1);  rsqrt_63 = None
        unsqueeze_507: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_506, -1);  unsqueeze_506 = None
        sub_63: "f32[1, 40, 14, 14]" = torch.ops.aten.sub.Tensor(add_150, unsqueeze_505);  add_150 = unsqueeze_505 = None
        mul_128: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(sub_63, unsqueeze_507);  sub_63 = unsqueeze_507 = None
        unsqueeze_508: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg309_1, -1);  arg309_1 = None
        unsqueeze_509: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_508, -1);  unsqueeze_508 = None
        mul_129: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(mul_128, unsqueeze_509);  mul_128 = unsqueeze_509 = None
        unsqueeze_510: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg310_1, -1);  arg310_1 = None
        unsqueeze_511: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_510, -1);  unsqueeze_510 = None
        add_154: "f32[1, 40, 14, 14]" = torch.ops.aten.add.Tensor(mul_129, unsqueeze_511);  mul_129 = unsqueeze_511 = None
        add_155: "f32[1, 40, 14, 14]" = torch.ops.aten.add.Tensor(add_152, add_154);  add_152 = add_154 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:225 in forward, code: x += self.shortcut(shortcut)
        add_156: "f32[1, 40, 14, 14]" = torch.ops.aten.add.Tensor(add_155, add_141);  add_155 = add_141 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:71 in forward, code: x1 = self.primary_conv(x)
        convolution_50: "f32[1, 120, 14, 14]" = torch.ops.aten.convolution.default(add_156, arg311_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg311_1 = None
        add_157: "f32[120]" = torch.ops.aten.add.Tensor(arg313_1, 1e-05);  arg313_1 = None
        rsqrt_64: "f32[120]" = torch.ops.aten.rsqrt.default(add_157);  add_157 = None
        unsqueeze_512: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(arg312_1, -1);  arg312_1 = None
        unsqueeze_513: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_512, -1);  unsqueeze_512 = None
        unsqueeze_514: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_64, -1);  rsqrt_64 = None
        unsqueeze_515: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_514, -1);  unsqueeze_514 = None
        sub_64: "f32[1, 120, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_50, unsqueeze_513);  convolution_50 = unsqueeze_513 = None
        mul_130: "f32[1, 120, 14, 14]" = torch.ops.aten.mul.Tensor(sub_64, unsqueeze_515);  sub_64 = unsqueeze_515 = None
        unsqueeze_516: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(arg314_1, -1);  arg314_1 = None
        unsqueeze_517: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_516, -1);  unsqueeze_516 = None
        mul_131: "f32[1, 120, 14, 14]" = torch.ops.aten.mul.Tensor(mul_130, unsqueeze_517);  mul_130 = unsqueeze_517 = None
        unsqueeze_518: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(arg315_1, -1);  arg315_1 = None
        unsqueeze_519: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_518, -1);  unsqueeze_518 = None
        add_158: "f32[1, 120, 14, 14]" = torch.ops.aten.add.Tensor(mul_131, unsqueeze_519);  mul_131 = unsqueeze_519 = None
        relu_21: "f32[1, 120, 14, 14]" = torch.ops.aten.relu.default(add_158);  add_158 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:72 in forward, code: x2 = self.cheap_operation(x1)
        convolution_51: "f32[1, 120, 14, 14]" = torch.ops.aten.convolution.default(relu_21, arg316_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 120);  arg316_1 = None
        add_159: "f32[120]" = torch.ops.aten.add.Tensor(arg318_1, 1e-05);  arg318_1 = None
        rsqrt_65: "f32[120]" = torch.ops.aten.rsqrt.default(add_159);  add_159 = None
        unsqueeze_520: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(arg317_1, -1);  arg317_1 = None
        unsqueeze_521: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_520, -1);  unsqueeze_520 = None
        unsqueeze_522: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_65, -1);  rsqrt_65 = None
        unsqueeze_523: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_522, -1);  unsqueeze_522 = None
        sub_65: "f32[1, 120, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_51, unsqueeze_521);  convolution_51 = unsqueeze_521 = None
        mul_132: "f32[1, 120, 14, 14]" = torch.ops.aten.mul.Tensor(sub_65, unsqueeze_523);  sub_65 = unsqueeze_523 = None
        unsqueeze_524: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(arg319_1, -1);  arg319_1 = None
        unsqueeze_525: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_524, -1);  unsqueeze_524 = None
        mul_133: "f32[1, 120, 14, 14]" = torch.ops.aten.mul.Tensor(mul_132, unsqueeze_525);  mul_132 = unsqueeze_525 = None
        unsqueeze_526: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(arg320_1, -1);  arg320_1 = None
        unsqueeze_527: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_526, -1);  unsqueeze_526 = None
        add_160: "f32[1, 120, 14, 14]" = torch.ops.aten.add.Tensor(mul_133, unsqueeze_527);  mul_133 = unsqueeze_527 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:74 in forward, code: x2 = x2 + bn(conv(x1))
        add_161: "f32[120]" = torch.ops.aten.add.Tensor(arg322_1, 1e-05);  arg322_1 = None
        rsqrt_66: "f32[120]" = torch.ops.aten.rsqrt.default(add_161);  add_161 = None
        unsqueeze_528: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(arg321_1, -1);  arg321_1 = None
        unsqueeze_529: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_528, -1);  unsqueeze_528 = None
        unsqueeze_530: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_66, -1);  rsqrt_66 = None
        unsqueeze_531: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_530, -1);  unsqueeze_530 = None
        sub_66: "f32[1, 120, 14, 14]" = torch.ops.aten.sub.Tensor(relu_21, unsqueeze_529);  relu_21 = unsqueeze_529 = None
        mul_134: "f32[1, 120, 14, 14]" = torch.ops.aten.mul.Tensor(sub_66, unsqueeze_531);  sub_66 = unsqueeze_531 = None
        unsqueeze_532: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(arg323_1, -1);  arg323_1 = None
        unsqueeze_533: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_532, -1);  unsqueeze_532 = None
        mul_135: "f32[1, 120, 14, 14]" = torch.ops.aten.mul.Tensor(mul_134, unsqueeze_533);  mul_134 = unsqueeze_533 = None
        unsqueeze_534: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(arg324_1, -1);  arg324_1 = None
        unsqueeze_535: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_534, -1);  unsqueeze_534 = None
        add_162: "f32[1, 120, 14, 14]" = torch.ops.aten.add.Tensor(mul_135, unsqueeze_535);  mul_135 = unsqueeze_535 = None
        add_163: "f32[1, 120, 14, 14]" = torch.ops.aten.add.Tensor(add_160, add_162);  add_160 = add_162 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:75 in forward, code: return self.relu(x2)
        relu_22: "f32[1, 120, 14, 14]" = torch.ops.aten.relu.default(add_163);  add_163 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:79 in forward, code: x_se = x.mean((2, 3), keepdim=True)
        mean_2: "f32[1, 120, 1, 1]" = torch.ops.aten.mean.dim(relu_22, [2, 3], True)

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:80 in forward, code: x_se = self.conv_reduce(x_se)
        convolution_52: "f32[1, 32, 1, 1]" = torch.ops.aten.convolution.default(mean_2, arg325_1, arg326_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mean_2 = arg325_1 = arg326_1 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:81 in forward, code: x_se = self.act1(x_se)
        relu_23: "f32[1, 32, 1, 1]" = torch.ops.aten.relu.default(convolution_52);  convolution_52 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:82 in forward, code: x_se = self.conv_expand(x_se)
        convolution_53: "f32[1, 120, 1, 1]" = torch.ops.aten.convolution.default(relu_23, arg327_1, arg328_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_23 = arg327_1 = arg328_1 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:83 in forward, code: return x * self.gate(x_se)
        add_164: "f32[1, 120, 1, 1]" = torch.ops.aten.add.Tensor(convolution_53, 3);  convolution_53 = None
        clamp_min_2: "f32[1, 120, 1, 1]" = torch.ops.aten.clamp_min.default(add_164, 0);  add_164 = None
        clamp_max_2: "f32[1, 120, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_2, 6);  clamp_min_2 = None
        div_2: "f32[1, 120, 1, 1]" = torch.ops.aten.div.Tensor(clamp_max_2, 6);  clamp_max_2 = None
        mul_136: "f32[1, 120, 14, 14]" = torch.ops.aten.mul.Tensor(relu_22, div_2);  relu_22 = div_2 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:71 in forward, code: x1 = self.primary_conv(x)
        convolution_54: "f32[1, 56, 14, 14]" = torch.ops.aten.convolution.default(mul_136, arg329_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_136 = arg329_1 = None
        add_165: "f32[56]" = torch.ops.aten.add.Tensor(arg331_1, 1e-05);  arg331_1 = None
        rsqrt_67: "f32[56]" = torch.ops.aten.rsqrt.default(add_165);  add_165 = None
        unsqueeze_536: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(arg330_1, -1);  arg330_1 = None
        unsqueeze_537: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_536, -1);  unsqueeze_536 = None
        unsqueeze_538: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_67, -1);  rsqrt_67 = None
        unsqueeze_539: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_538, -1);  unsqueeze_538 = None
        sub_67: "f32[1, 56, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_54, unsqueeze_537);  convolution_54 = unsqueeze_537 = None
        mul_137: "f32[1, 56, 14, 14]" = torch.ops.aten.mul.Tensor(sub_67, unsqueeze_539);  sub_67 = unsqueeze_539 = None
        unsqueeze_540: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(arg332_1, -1);  arg332_1 = None
        unsqueeze_541: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_540, -1);  unsqueeze_540 = None
        mul_138: "f32[1, 56, 14, 14]" = torch.ops.aten.mul.Tensor(mul_137, unsqueeze_541);  mul_137 = unsqueeze_541 = None
        unsqueeze_542: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(arg333_1, -1);  arg333_1 = None
        unsqueeze_543: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_542, -1);  unsqueeze_542 = None
        add_166: "f32[1, 56, 14, 14]" = torch.ops.aten.add.Tensor(mul_138, unsqueeze_543);  mul_138 = unsqueeze_543 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:72 in forward, code: x2 = self.cheap_operation(x1)
        convolution_55: "f32[1, 56, 14, 14]" = torch.ops.aten.convolution.default(add_166, arg334_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 56);  arg334_1 = None
        add_167: "f32[56]" = torch.ops.aten.add.Tensor(arg336_1, 1e-05);  arg336_1 = None
        rsqrt_68: "f32[56]" = torch.ops.aten.rsqrt.default(add_167);  add_167 = None
        unsqueeze_544: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(arg335_1, -1);  arg335_1 = None
        unsqueeze_545: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_544, -1);  unsqueeze_544 = None
        unsqueeze_546: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_68, -1);  rsqrt_68 = None
        unsqueeze_547: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_546, -1);  unsqueeze_546 = None
        sub_68: "f32[1, 56, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_55, unsqueeze_545);  convolution_55 = unsqueeze_545 = None
        mul_139: "f32[1, 56, 14, 14]" = torch.ops.aten.mul.Tensor(sub_68, unsqueeze_547);  sub_68 = unsqueeze_547 = None
        unsqueeze_548: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(arg337_1, -1);  arg337_1 = None
        unsqueeze_549: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_548, -1);  unsqueeze_548 = None
        mul_140: "f32[1, 56, 14, 14]" = torch.ops.aten.mul.Tensor(mul_139, unsqueeze_549);  mul_139 = unsqueeze_549 = None
        unsqueeze_550: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(arg338_1, -1);  arg338_1 = None
        unsqueeze_551: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_550, -1);  unsqueeze_550 = None
        add_168: "f32[1, 56, 14, 14]" = torch.ops.aten.add.Tensor(mul_140, unsqueeze_551);  mul_140 = unsqueeze_551 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:74 in forward, code: x2 = x2 + bn(conv(x1))
        add_169: "f32[56]" = torch.ops.aten.add.Tensor(arg340_1, 1e-05);  arg340_1 = None
        rsqrt_69: "f32[56]" = torch.ops.aten.rsqrt.default(add_169);  add_169 = None
        unsqueeze_552: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(arg339_1, -1);  arg339_1 = None
        unsqueeze_553: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_552, -1);  unsqueeze_552 = None
        unsqueeze_554: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_69, -1);  rsqrt_69 = None
        unsqueeze_555: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_554, -1);  unsqueeze_554 = None
        sub_69: "f32[1, 56, 14, 14]" = torch.ops.aten.sub.Tensor(add_166, unsqueeze_553);  add_166 = unsqueeze_553 = None
        mul_141: "f32[1, 56, 14, 14]" = torch.ops.aten.mul.Tensor(sub_69, unsqueeze_555);  sub_69 = unsqueeze_555 = None
        unsqueeze_556: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(arg341_1, -1);  arg341_1 = None
        unsqueeze_557: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_556, -1);  unsqueeze_556 = None
        mul_142: "f32[1, 56, 14, 14]" = torch.ops.aten.mul.Tensor(mul_141, unsqueeze_557);  mul_141 = unsqueeze_557 = None
        unsqueeze_558: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(arg342_1, -1);  arg342_1 = None
        unsqueeze_559: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_558, -1);  unsqueeze_558 = None
        add_170: "f32[1, 56, 14, 14]" = torch.ops.aten.add.Tensor(mul_142, unsqueeze_559);  mul_142 = unsqueeze_559 = None
        add_171: "f32[1, 56, 14, 14]" = torch.ops.aten.add.Tensor(add_168, add_170);  add_168 = add_170 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:225 in forward, code: x += self.shortcut(shortcut)
        convolution_56: "f32[1, 40, 14, 14]" = torch.ops.aten.convolution.default(add_156, arg343_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 40);  add_156 = arg343_1 = None
        add_172: "f32[40]" = torch.ops.aten.add.Tensor(arg345_1, 1e-05);  arg345_1 = None
        rsqrt_70: "f32[40]" = torch.ops.aten.rsqrt.default(add_172);  add_172 = None
        unsqueeze_560: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg344_1, -1);  arg344_1 = None
        unsqueeze_561: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_560, -1);  unsqueeze_560 = None
        unsqueeze_562: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_70, -1);  rsqrt_70 = None
        unsqueeze_563: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_562, -1);  unsqueeze_562 = None
        sub_70: "f32[1, 40, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_56, unsqueeze_561);  convolution_56 = unsqueeze_561 = None
        mul_143: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(sub_70, unsqueeze_563);  sub_70 = unsqueeze_563 = None
        unsqueeze_564: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg346_1, -1);  arg346_1 = None
        unsqueeze_565: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_564, -1);  unsqueeze_564 = None
        mul_144: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(mul_143, unsqueeze_565);  mul_143 = unsqueeze_565 = None
        unsqueeze_566: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg347_1, -1);  arg347_1 = None
        unsqueeze_567: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_566, -1);  unsqueeze_566 = None
        add_173: "f32[1, 40, 14, 14]" = torch.ops.aten.add.Tensor(mul_144, unsqueeze_567);  mul_144 = unsqueeze_567 = None
        convolution_57: "f32[1, 56, 14, 14]" = torch.ops.aten.convolution.default(add_173, arg348_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_173 = arg348_1 = None
        add_174: "f32[56]" = torch.ops.aten.add.Tensor(arg350_1, 1e-05);  arg350_1 = None
        rsqrt_71: "f32[56]" = torch.ops.aten.rsqrt.default(add_174);  add_174 = None
        unsqueeze_568: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(arg349_1, -1);  arg349_1 = None
        unsqueeze_569: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_568, -1);  unsqueeze_568 = None
        unsqueeze_570: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_71, -1);  rsqrt_71 = None
        unsqueeze_571: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_570, -1);  unsqueeze_570 = None
        sub_71: "f32[1, 56, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_57, unsqueeze_569);  convolution_57 = unsqueeze_569 = None
        mul_145: "f32[1, 56, 14, 14]" = torch.ops.aten.mul.Tensor(sub_71, unsqueeze_571);  sub_71 = unsqueeze_571 = None
        unsqueeze_572: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(arg351_1, -1);  arg351_1 = None
        unsqueeze_573: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_572, -1);  unsqueeze_572 = None
        mul_146: "f32[1, 56, 14, 14]" = torch.ops.aten.mul.Tensor(mul_145, unsqueeze_573);  mul_145 = unsqueeze_573 = None
        unsqueeze_574: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(arg352_1, -1);  arg352_1 = None
        unsqueeze_575: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_574, -1);  unsqueeze_574 = None
        add_175: "f32[1, 56, 14, 14]" = torch.ops.aten.add.Tensor(mul_146, unsqueeze_575);  mul_146 = unsqueeze_575 = None
        add_176: "f32[1, 56, 14, 14]" = torch.ops.aten.add.Tensor(add_171, add_175);  add_171 = add_175 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:71 in forward, code: x1 = self.primary_conv(x)
        convolution_58: "f32[1, 168, 14, 14]" = torch.ops.aten.convolution.default(add_176, arg353_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg353_1 = None
        add_177: "f32[168]" = torch.ops.aten.add.Tensor(arg355_1, 1e-05);  arg355_1 = None
        rsqrt_72: "f32[168]" = torch.ops.aten.rsqrt.default(add_177);  add_177 = None
        unsqueeze_576: "f32[168, 1]" = torch.ops.aten.unsqueeze.default(arg354_1, -1);  arg354_1 = None
        unsqueeze_577: "f32[168, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_576, -1);  unsqueeze_576 = None
        unsqueeze_578: "f32[168, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_72, -1);  rsqrt_72 = None
        unsqueeze_579: "f32[168, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_578, -1);  unsqueeze_578 = None
        sub_72: "f32[1, 168, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_58, unsqueeze_577);  convolution_58 = unsqueeze_577 = None
        mul_147: "f32[1, 168, 14, 14]" = torch.ops.aten.mul.Tensor(sub_72, unsqueeze_579);  sub_72 = unsqueeze_579 = None
        unsqueeze_580: "f32[168, 1]" = torch.ops.aten.unsqueeze.default(arg356_1, -1);  arg356_1 = None
        unsqueeze_581: "f32[168, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_580, -1);  unsqueeze_580 = None
        mul_148: "f32[1, 168, 14, 14]" = torch.ops.aten.mul.Tensor(mul_147, unsqueeze_581);  mul_147 = unsqueeze_581 = None
        unsqueeze_582: "f32[168, 1]" = torch.ops.aten.unsqueeze.default(arg357_1, -1);  arg357_1 = None
        unsqueeze_583: "f32[168, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_582, -1);  unsqueeze_582 = None
        add_178: "f32[1, 168, 14, 14]" = torch.ops.aten.add.Tensor(mul_148, unsqueeze_583);  mul_148 = unsqueeze_583 = None
        relu_24: "f32[1, 168, 14, 14]" = torch.ops.aten.relu.default(add_178);  add_178 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:72 in forward, code: x2 = self.cheap_operation(x1)
        convolution_59: "f32[1, 168, 14, 14]" = torch.ops.aten.convolution.default(relu_24, arg358_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 168);  arg358_1 = None
        add_179: "f32[168]" = torch.ops.aten.add.Tensor(arg360_1, 1e-05);  arg360_1 = None
        rsqrt_73: "f32[168]" = torch.ops.aten.rsqrt.default(add_179);  add_179 = None
        unsqueeze_584: "f32[168, 1]" = torch.ops.aten.unsqueeze.default(arg359_1, -1);  arg359_1 = None
        unsqueeze_585: "f32[168, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_584, -1);  unsqueeze_584 = None
        unsqueeze_586: "f32[168, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_73, -1);  rsqrt_73 = None
        unsqueeze_587: "f32[168, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_586, -1);  unsqueeze_586 = None
        sub_73: "f32[1, 168, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_59, unsqueeze_585);  convolution_59 = unsqueeze_585 = None
        mul_149: "f32[1, 168, 14, 14]" = torch.ops.aten.mul.Tensor(sub_73, unsqueeze_587);  sub_73 = unsqueeze_587 = None
        unsqueeze_588: "f32[168, 1]" = torch.ops.aten.unsqueeze.default(arg361_1, -1);  arg361_1 = None
        unsqueeze_589: "f32[168, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_588, -1);  unsqueeze_588 = None
        mul_150: "f32[1, 168, 14, 14]" = torch.ops.aten.mul.Tensor(mul_149, unsqueeze_589);  mul_149 = unsqueeze_589 = None
        unsqueeze_590: "f32[168, 1]" = torch.ops.aten.unsqueeze.default(arg362_1, -1);  arg362_1 = None
        unsqueeze_591: "f32[168, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_590, -1);  unsqueeze_590 = None
        add_180: "f32[1, 168, 14, 14]" = torch.ops.aten.add.Tensor(mul_150, unsqueeze_591);  mul_150 = unsqueeze_591 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:74 in forward, code: x2 = x2 + bn(conv(x1))
        add_181: "f32[168]" = torch.ops.aten.add.Tensor(arg364_1, 1e-05);  arg364_1 = None
        rsqrt_74: "f32[168]" = torch.ops.aten.rsqrt.default(add_181);  add_181 = None
        unsqueeze_592: "f32[168, 1]" = torch.ops.aten.unsqueeze.default(arg363_1, -1);  arg363_1 = None
        unsqueeze_593: "f32[168, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_592, -1);  unsqueeze_592 = None
        unsqueeze_594: "f32[168, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_74, -1);  rsqrt_74 = None
        unsqueeze_595: "f32[168, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_594, -1);  unsqueeze_594 = None
        sub_74: "f32[1, 168, 14, 14]" = torch.ops.aten.sub.Tensor(relu_24, unsqueeze_593);  relu_24 = unsqueeze_593 = None
        mul_151: "f32[1, 168, 14, 14]" = torch.ops.aten.mul.Tensor(sub_74, unsqueeze_595);  sub_74 = unsqueeze_595 = None
        unsqueeze_596: "f32[168, 1]" = torch.ops.aten.unsqueeze.default(arg365_1, -1);  arg365_1 = None
        unsqueeze_597: "f32[168, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_596, -1);  unsqueeze_596 = None
        mul_152: "f32[1, 168, 14, 14]" = torch.ops.aten.mul.Tensor(mul_151, unsqueeze_597);  mul_151 = unsqueeze_597 = None
        unsqueeze_598: "f32[168, 1]" = torch.ops.aten.unsqueeze.default(arg366_1, -1);  arg366_1 = None
        unsqueeze_599: "f32[168, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_598, -1);  unsqueeze_598 = None
        add_182: "f32[1, 168, 14, 14]" = torch.ops.aten.add.Tensor(mul_152, unsqueeze_599);  mul_152 = unsqueeze_599 = None
        add_183: "f32[1, 168, 14, 14]" = torch.ops.aten.add.Tensor(add_180, add_182);  add_180 = add_182 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:75 in forward, code: return self.relu(x2)
        relu_25: "f32[1, 168, 14, 14]" = torch.ops.aten.relu.default(add_183);  add_183 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:79 in forward, code: x_se = x.mean((2, 3), keepdim=True)
        mean_3: "f32[1, 168, 1, 1]" = torch.ops.aten.mean.dim(relu_25, [2, 3], True)

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:80 in forward, code: x_se = self.conv_reduce(x_se)
        convolution_60: "f32[1, 44, 1, 1]" = torch.ops.aten.convolution.default(mean_3, arg367_1, arg368_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mean_3 = arg367_1 = arg368_1 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:81 in forward, code: x_se = self.act1(x_se)
        relu_26: "f32[1, 44, 1, 1]" = torch.ops.aten.relu.default(convolution_60);  convolution_60 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:82 in forward, code: x_se = self.conv_expand(x_se)
        convolution_61: "f32[1, 168, 1, 1]" = torch.ops.aten.convolution.default(relu_26, arg369_1, arg370_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_26 = arg369_1 = arg370_1 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:83 in forward, code: return x * self.gate(x_se)
        add_184: "f32[1, 168, 1, 1]" = torch.ops.aten.add.Tensor(convolution_61, 3);  convolution_61 = None
        clamp_min_3: "f32[1, 168, 1, 1]" = torch.ops.aten.clamp_min.default(add_184, 0);  add_184 = None
        clamp_max_3: "f32[1, 168, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_3, 6);  clamp_min_3 = None
        div_3: "f32[1, 168, 1, 1]" = torch.ops.aten.div.Tensor(clamp_max_3, 6);  clamp_max_3 = None
        mul_153: "f32[1, 168, 14, 14]" = torch.ops.aten.mul.Tensor(relu_25, div_3);  relu_25 = div_3 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:71 in forward, code: x1 = self.primary_conv(x)
        convolution_62: "f32[1, 56, 14, 14]" = torch.ops.aten.convolution.default(mul_153, arg371_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_153 = arg371_1 = None
        add_185: "f32[56]" = torch.ops.aten.add.Tensor(arg373_1, 1e-05);  arg373_1 = None
        rsqrt_75: "f32[56]" = torch.ops.aten.rsqrt.default(add_185);  add_185 = None
        unsqueeze_600: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(arg372_1, -1);  arg372_1 = None
        unsqueeze_601: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_600, -1);  unsqueeze_600 = None
        unsqueeze_602: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_75, -1);  rsqrt_75 = None
        unsqueeze_603: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_602, -1);  unsqueeze_602 = None
        sub_75: "f32[1, 56, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_62, unsqueeze_601);  convolution_62 = unsqueeze_601 = None
        mul_154: "f32[1, 56, 14, 14]" = torch.ops.aten.mul.Tensor(sub_75, unsqueeze_603);  sub_75 = unsqueeze_603 = None
        unsqueeze_604: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(arg374_1, -1);  arg374_1 = None
        unsqueeze_605: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_604, -1);  unsqueeze_604 = None
        mul_155: "f32[1, 56, 14, 14]" = torch.ops.aten.mul.Tensor(mul_154, unsqueeze_605);  mul_154 = unsqueeze_605 = None
        unsqueeze_606: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(arg375_1, -1);  arg375_1 = None
        unsqueeze_607: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_606, -1);  unsqueeze_606 = None
        add_186: "f32[1, 56, 14, 14]" = torch.ops.aten.add.Tensor(mul_155, unsqueeze_607);  mul_155 = unsqueeze_607 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:72 in forward, code: x2 = self.cheap_operation(x1)
        convolution_63: "f32[1, 56, 14, 14]" = torch.ops.aten.convolution.default(add_186, arg376_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 56);  arg376_1 = None
        add_187: "f32[56]" = torch.ops.aten.add.Tensor(arg378_1, 1e-05);  arg378_1 = None
        rsqrt_76: "f32[56]" = torch.ops.aten.rsqrt.default(add_187);  add_187 = None
        unsqueeze_608: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(arg377_1, -1);  arg377_1 = None
        unsqueeze_609: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_608, -1);  unsqueeze_608 = None
        unsqueeze_610: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_76, -1);  rsqrt_76 = None
        unsqueeze_611: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_610, -1);  unsqueeze_610 = None
        sub_76: "f32[1, 56, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_63, unsqueeze_609);  convolution_63 = unsqueeze_609 = None
        mul_156: "f32[1, 56, 14, 14]" = torch.ops.aten.mul.Tensor(sub_76, unsqueeze_611);  sub_76 = unsqueeze_611 = None
        unsqueeze_612: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(arg379_1, -1);  arg379_1 = None
        unsqueeze_613: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_612, -1);  unsqueeze_612 = None
        mul_157: "f32[1, 56, 14, 14]" = torch.ops.aten.mul.Tensor(mul_156, unsqueeze_613);  mul_156 = unsqueeze_613 = None
        unsqueeze_614: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(arg380_1, -1);  arg380_1 = None
        unsqueeze_615: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_614, -1);  unsqueeze_614 = None
        add_188: "f32[1, 56, 14, 14]" = torch.ops.aten.add.Tensor(mul_157, unsqueeze_615);  mul_157 = unsqueeze_615 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:74 in forward, code: x2 = x2 + bn(conv(x1))
        add_189: "f32[56]" = torch.ops.aten.add.Tensor(arg382_1, 1e-05);  arg382_1 = None
        rsqrt_77: "f32[56]" = torch.ops.aten.rsqrt.default(add_189);  add_189 = None
        unsqueeze_616: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(arg381_1, -1);  arg381_1 = None
        unsqueeze_617: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_616, -1);  unsqueeze_616 = None
        unsqueeze_618: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_77, -1);  rsqrt_77 = None
        unsqueeze_619: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_618, -1);  unsqueeze_618 = None
        sub_77: "f32[1, 56, 14, 14]" = torch.ops.aten.sub.Tensor(add_186, unsqueeze_617);  add_186 = unsqueeze_617 = None
        mul_158: "f32[1, 56, 14, 14]" = torch.ops.aten.mul.Tensor(sub_77, unsqueeze_619);  sub_77 = unsqueeze_619 = None
        unsqueeze_620: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(arg383_1, -1);  arg383_1 = None
        unsqueeze_621: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_620, -1);  unsqueeze_620 = None
        mul_159: "f32[1, 56, 14, 14]" = torch.ops.aten.mul.Tensor(mul_158, unsqueeze_621);  mul_158 = unsqueeze_621 = None
        unsqueeze_622: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(arg384_1, -1);  arg384_1 = None
        unsqueeze_623: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_622, -1);  unsqueeze_622 = None
        add_190: "f32[1, 56, 14, 14]" = torch.ops.aten.add.Tensor(mul_159, unsqueeze_623);  mul_159 = unsqueeze_623 = None
        add_191: "f32[1, 56, 14, 14]" = torch.ops.aten.add.Tensor(add_188, add_190);  add_188 = add_190 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:225 in forward, code: x += self.shortcut(shortcut)
        add_192: "f32[1, 56, 14, 14]" = torch.ops.aten.add.Tensor(add_191, add_176);  add_191 = add_176 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:71 in forward, code: x1 = self.primary_conv(x)
        convolution_64: "f32[1, 168, 14, 14]" = torch.ops.aten.convolution.default(add_192, arg385_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg385_1 = None
        add_193: "f32[168]" = torch.ops.aten.add.Tensor(arg387_1, 1e-05);  arg387_1 = None
        rsqrt_78: "f32[168]" = torch.ops.aten.rsqrt.default(add_193);  add_193 = None
        unsqueeze_624: "f32[168, 1]" = torch.ops.aten.unsqueeze.default(arg386_1, -1);  arg386_1 = None
        unsqueeze_625: "f32[168, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_624, -1);  unsqueeze_624 = None
        unsqueeze_626: "f32[168, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_78, -1);  rsqrt_78 = None
        unsqueeze_627: "f32[168, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_626, -1);  unsqueeze_626 = None
        sub_78: "f32[1, 168, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_64, unsqueeze_625);  convolution_64 = unsqueeze_625 = None
        mul_160: "f32[1, 168, 14, 14]" = torch.ops.aten.mul.Tensor(sub_78, unsqueeze_627);  sub_78 = unsqueeze_627 = None
        unsqueeze_628: "f32[168, 1]" = torch.ops.aten.unsqueeze.default(arg388_1, -1);  arg388_1 = None
        unsqueeze_629: "f32[168, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_628, -1);  unsqueeze_628 = None
        mul_161: "f32[1, 168, 14, 14]" = torch.ops.aten.mul.Tensor(mul_160, unsqueeze_629);  mul_160 = unsqueeze_629 = None
        unsqueeze_630: "f32[168, 1]" = torch.ops.aten.unsqueeze.default(arg389_1, -1);  arg389_1 = None
        unsqueeze_631: "f32[168, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_630, -1);  unsqueeze_630 = None
        add_194: "f32[1, 168, 14, 14]" = torch.ops.aten.add.Tensor(mul_161, unsqueeze_631);  mul_161 = unsqueeze_631 = None
        relu_27: "f32[1, 168, 14, 14]" = torch.ops.aten.relu.default(add_194);  add_194 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:72 in forward, code: x2 = self.cheap_operation(x1)
        convolution_65: "f32[1, 168, 14, 14]" = torch.ops.aten.convolution.default(relu_27, arg390_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 168);  arg390_1 = None
        add_195: "f32[168]" = torch.ops.aten.add.Tensor(arg392_1, 1e-05);  arg392_1 = None
        rsqrt_79: "f32[168]" = torch.ops.aten.rsqrt.default(add_195);  add_195 = None
        unsqueeze_632: "f32[168, 1]" = torch.ops.aten.unsqueeze.default(arg391_1, -1);  arg391_1 = None
        unsqueeze_633: "f32[168, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_632, -1);  unsqueeze_632 = None
        unsqueeze_634: "f32[168, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_79, -1);  rsqrt_79 = None
        unsqueeze_635: "f32[168, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_634, -1);  unsqueeze_634 = None
        sub_79: "f32[1, 168, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_65, unsqueeze_633);  convolution_65 = unsqueeze_633 = None
        mul_162: "f32[1, 168, 14, 14]" = torch.ops.aten.mul.Tensor(sub_79, unsqueeze_635);  sub_79 = unsqueeze_635 = None
        unsqueeze_636: "f32[168, 1]" = torch.ops.aten.unsqueeze.default(arg393_1, -1);  arg393_1 = None
        unsqueeze_637: "f32[168, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_636, -1);  unsqueeze_636 = None
        mul_163: "f32[1, 168, 14, 14]" = torch.ops.aten.mul.Tensor(mul_162, unsqueeze_637);  mul_162 = unsqueeze_637 = None
        unsqueeze_638: "f32[168, 1]" = torch.ops.aten.unsqueeze.default(arg394_1, -1);  arg394_1 = None
        unsqueeze_639: "f32[168, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_638, -1);  unsqueeze_638 = None
        add_196: "f32[1, 168, 14, 14]" = torch.ops.aten.add.Tensor(mul_163, unsqueeze_639);  mul_163 = unsqueeze_639 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:74 in forward, code: x2 = x2 + bn(conv(x1))
        add_197: "f32[168]" = torch.ops.aten.add.Tensor(arg396_1, 1e-05);  arg396_1 = None
        rsqrt_80: "f32[168]" = torch.ops.aten.rsqrt.default(add_197);  add_197 = None
        unsqueeze_640: "f32[168, 1]" = torch.ops.aten.unsqueeze.default(arg395_1, -1);  arg395_1 = None
        unsqueeze_641: "f32[168, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_640, -1);  unsqueeze_640 = None
        unsqueeze_642: "f32[168, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_80, -1);  rsqrt_80 = None
        unsqueeze_643: "f32[168, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_642, -1);  unsqueeze_642 = None
        sub_80: "f32[1, 168, 14, 14]" = torch.ops.aten.sub.Tensor(relu_27, unsqueeze_641);  relu_27 = unsqueeze_641 = None
        mul_164: "f32[1, 168, 14, 14]" = torch.ops.aten.mul.Tensor(sub_80, unsqueeze_643);  sub_80 = unsqueeze_643 = None
        unsqueeze_644: "f32[168, 1]" = torch.ops.aten.unsqueeze.default(arg397_1, -1);  arg397_1 = None
        unsqueeze_645: "f32[168, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_644, -1);  unsqueeze_644 = None
        mul_165: "f32[1, 168, 14, 14]" = torch.ops.aten.mul.Tensor(mul_164, unsqueeze_645);  mul_164 = unsqueeze_645 = None
        unsqueeze_646: "f32[168, 1]" = torch.ops.aten.unsqueeze.default(arg398_1, -1);  arg398_1 = None
        unsqueeze_647: "f32[168, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_646, -1);  unsqueeze_646 = None
        add_198: "f32[1, 168, 14, 14]" = torch.ops.aten.add.Tensor(mul_165, unsqueeze_647);  mul_165 = unsqueeze_647 = None
        add_199: "f32[1, 168, 14, 14]" = torch.ops.aten.add.Tensor(add_196, add_198);  add_196 = add_198 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:75 in forward, code: return self.relu(x2)
        relu_28: "f32[1, 168, 14, 14]" = torch.ops.aten.relu.default(add_199);  add_199 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:215 in forward, code: x = self.conv_dw(x)
        convolution_66: "f32[1, 168, 7, 7]" = torch.ops.aten.convolution.default(relu_28, arg399_1, None, [2, 2], [2, 2], [1, 1], False, [0, 0], 168);  relu_28 = arg399_1 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:216 in forward, code: x = self.bn_dw(x)
        add_200: "f32[168]" = torch.ops.aten.add.Tensor(arg401_1, 1e-05);  arg401_1 = None
        rsqrt_81: "f32[168]" = torch.ops.aten.rsqrt.default(add_200);  add_200 = None
        unsqueeze_648: "f32[168, 1]" = torch.ops.aten.unsqueeze.default(arg400_1, -1);  arg400_1 = None
        unsqueeze_649: "f32[168, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_648, -1);  unsqueeze_648 = None
        unsqueeze_650: "f32[168, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_81, -1);  rsqrt_81 = None
        unsqueeze_651: "f32[168, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_650, -1);  unsqueeze_650 = None
        sub_81: "f32[1, 168, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_66, unsqueeze_649);  convolution_66 = unsqueeze_649 = None
        mul_166: "f32[1, 168, 7, 7]" = torch.ops.aten.mul.Tensor(sub_81, unsqueeze_651);  sub_81 = unsqueeze_651 = None
        unsqueeze_652: "f32[168, 1]" = torch.ops.aten.unsqueeze.default(arg402_1, -1);  arg402_1 = None
        unsqueeze_653: "f32[168, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_652, -1);  unsqueeze_652 = None
        mul_167: "f32[1, 168, 7, 7]" = torch.ops.aten.mul.Tensor(mul_166, unsqueeze_653);  mul_166 = unsqueeze_653 = None
        unsqueeze_654: "f32[168, 1]" = torch.ops.aten.unsqueeze.default(arg403_1, -1);  arg403_1 = None
        unsqueeze_655: "f32[168, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_654, -1);  unsqueeze_654 = None
        add_201: "f32[1, 168, 7, 7]" = torch.ops.aten.add.Tensor(mul_167, unsqueeze_655);  mul_167 = unsqueeze_655 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:79 in forward, code: x_se = x.mean((2, 3), keepdim=True)
        mean_4: "f32[1, 168, 1, 1]" = torch.ops.aten.mean.dim(add_201, [2, 3], True)

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:80 in forward, code: x_se = self.conv_reduce(x_se)
        convolution_67: "f32[1, 44, 1, 1]" = torch.ops.aten.convolution.default(mean_4, arg404_1, arg405_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mean_4 = arg404_1 = arg405_1 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:81 in forward, code: x_se = self.act1(x_se)
        relu_29: "f32[1, 44, 1, 1]" = torch.ops.aten.relu.default(convolution_67);  convolution_67 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:82 in forward, code: x_se = self.conv_expand(x_se)
        convolution_68: "f32[1, 168, 1, 1]" = torch.ops.aten.convolution.default(relu_29, arg406_1, arg407_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_29 = arg406_1 = arg407_1 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:83 in forward, code: return x * self.gate(x_se)
        add_202: "f32[1, 168, 1, 1]" = torch.ops.aten.add.Tensor(convolution_68, 3);  convolution_68 = None
        clamp_min_4: "f32[1, 168, 1, 1]" = torch.ops.aten.clamp_min.default(add_202, 0);  add_202 = None
        clamp_max_4: "f32[1, 168, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_4, 6);  clamp_min_4 = None
        div_4: "f32[1, 168, 1, 1]" = torch.ops.aten.div.Tensor(clamp_max_4, 6);  clamp_max_4 = None
        mul_168: "f32[1, 168, 7, 7]" = torch.ops.aten.mul.Tensor(add_201, div_4);  add_201 = div_4 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:71 in forward, code: x1 = self.primary_conv(x)
        convolution_69: "f32[1, 80, 7, 7]" = torch.ops.aten.convolution.default(mul_168, arg408_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_168 = arg408_1 = None
        add_203: "f32[80]" = torch.ops.aten.add.Tensor(arg410_1, 1e-05);  arg410_1 = None
        rsqrt_82: "f32[80]" = torch.ops.aten.rsqrt.default(add_203);  add_203 = None
        unsqueeze_656: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg409_1, -1);  arg409_1 = None
        unsqueeze_657: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_656, -1);  unsqueeze_656 = None
        unsqueeze_658: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_82, -1);  rsqrt_82 = None
        unsqueeze_659: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_658, -1);  unsqueeze_658 = None
        sub_82: "f32[1, 80, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_69, unsqueeze_657);  convolution_69 = unsqueeze_657 = None
        mul_169: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(sub_82, unsqueeze_659);  sub_82 = unsqueeze_659 = None
        unsqueeze_660: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg411_1, -1);  arg411_1 = None
        unsqueeze_661: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_660, -1);  unsqueeze_660 = None
        mul_170: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(mul_169, unsqueeze_661);  mul_169 = unsqueeze_661 = None
        unsqueeze_662: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg412_1, -1);  arg412_1 = None
        unsqueeze_663: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_662, -1);  unsqueeze_662 = None
        add_204: "f32[1, 80, 7, 7]" = torch.ops.aten.add.Tensor(mul_170, unsqueeze_663);  mul_170 = unsqueeze_663 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:72 in forward, code: x2 = self.cheap_operation(x1)
        convolution_70: "f32[1, 80, 7, 7]" = torch.ops.aten.convolution.default(add_204, arg413_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 80);  arg413_1 = None
        add_205: "f32[80]" = torch.ops.aten.add.Tensor(arg415_1, 1e-05);  arg415_1 = None
        rsqrt_83: "f32[80]" = torch.ops.aten.rsqrt.default(add_205);  add_205 = None
        unsqueeze_664: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg414_1, -1);  arg414_1 = None
        unsqueeze_665: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_664, -1);  unsqueeze_664 = None
        unsqueeze_666: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_83, -1);  rsqrt_83 = None
        unsqueeze_667: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_666, -1);  unsqueeze_666 = None
        sub_83: "f32[1, 80, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_70, unsqueeze_665);  convolution_70 = unsqueeze_665 = None
        mul_171: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(sub_83, unsqueeze_667);  sub_83 = unsqueeze_667 = None
        unsqueeze_668: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg416_1, -1);  arg416_1 = None
        unsqueeze_669: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_668, -1);  unsqueeze_668 = None
        mul_172: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(mul_171, unsqueeze_669);  mul_171 = unsqueeze_669 = None
        unsqueeze_670: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg417_1, -1);  arg417_1 = None
        unsqueeze_671: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_670, -1);  unsqueeze_670 = None
        add_206: "f32[1, 80, 7, 7]" = torch.ops.aten.add.Tensor(mul_172, unsqueeze_671);  mul_172 = unsqueeze_671 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:74 in forward, code: x2 = x2 + bn(conv(x1))
        add_207: "f32[80]" = torch.ops.aten.add.Tensor(arg419_1, 1e-05);  arg419_1 = None
        rsqrt_84: "f32[80]" = torch.ops.aten.rsqrt.default(add_207);  add_207 = None
        unsqueeze_672: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg418_1, -1);  arg418_1 = None
        unsqueeze_673: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_672, -1);  unsqueeze_672 = None
        unsqueeze_674: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_84, -1);  rsqrt_84 = None
        unsqueeze_675: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_674, -1);  unsqueeze_674 = None
        sub_84: "f32[1, 80, 7, 7]" = torch.ops.aten.sub.Tensor(add_204, unsqueeze_673);  add_204 = unsqueeze_673 = None
        mul_173: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(sub_84, unsqueeze_675);  sub_84 = unsqueeze_675 = None
        unsqueeze_676: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg420_1, -1);  arg420_1 = None
        unsqueeze_677: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_676, -1);  unsqueeze_676 = None
        mul_174: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(mul_173, unsqueeze_677);  mul_173 = unsqueeze_677 = None
        unsqueeze_678: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg421_1, -1);  arg421_1 = None
        unsqueeze_679: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_678, -1);  unsqueeze_678 = None
        add_208: "f32[1, 80, 7, 7]" = torch.ops.aten.add.Tensor(mul_174, unsqueeze_679);  mul_174 = unsqueeze_679 = None
        add_209: "f32[1, 80, 7, 7]" = torch.ops.aten.add.Tensor(add_206, add_208);  add_206 = add_208 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:225 in forward, code: x += self.shortcut(shortcut)
        convolution_71: "f32[1, 56, 7, 7]" = torch.ops.aten.convolution.default(add_192, arg422_1, None, [2, 2], [2, 2], [1, 1], False, [0, 0], 56);  add_192 = arg422_1 = None
        add_210: "f32[56]" = torch.ops.aten.add.Tensor(arg424_1, 1e-05);  arg424_1 = None
        rsqrt_85: "f32[56]" = torch.ops.aten.rsqrt.default(add_210);  add_210 = None
        unsqueeze_680: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(arg423_1, -1);  arg423_1 = None
        unsqueeze_681: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_680, -1);  unsqueeze_680 = None
        unsqueeze_682: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_85, -1);  rsqrt_85 = None
        unsqueeze_683: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_682, -1);  unsqueeze_682 = None
        sub_85: "f32[1, 56, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_71, unsqueeze_681);  convolution_71 = unsqueeze_681 = None
        mul_175: "f32[1, 56, 7, 7]" = torch.ops.aten.mul.Tensor(sub_85, unsqueeze_683);  sub_85 = unsqueeze_683 = None
        unsqueeze_684: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(arg425_1, -1);  arg425_1 = None
        unsqueeze_685: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_684, -1);  unsqueeze_684 = None
        mul_176: "f32[1, 56, 7, 7]" = torch.ops.aten.mul.Tensor(mul_175, unsqueeze_685);  mul_175 = unsqueeze_685 = None
        unsqueeze_686: "f32[56, 1]" = torch.ops.aten.unsqueeze.default(arg426_1, -1);  arg426_1 = None
        unsqueeze_687: "f32[56, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_686, -1);  unsqueeze_686 = None
        add_211: "f32[1, 56, 7, 7]" = torch.ops.aten.add.Tensor(mul_176, unsqueeze_687);  mul_176 = unsqueeze_687 = None
        convolution_72: "f32[1, 80, 7, 7]" = torch.ops.aten.convolution.default(add_211, arg427_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_211 = arg427_1 = None
        add_212: "f32[80]" = torch.ops.aten.add.Tensor(arg429_1, 1e-05);  arg429_1 = None
        rsqrt_86: "f32[80]" = torch.ops.aten.rsqrt.default(add_212);  add_212 = None
        unsqueeze_688: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg428_1, -1);  arg428_1 = None
        unsqueeze_689: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_688, -1);  unsqueeze_688 = None
        unsqueeze_690: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_86, -1);  rsqrt_86 = None
        unsqueeze_691: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_690, -1);  unsqueeze_690 = None
        sub_86: "f32[1, 80, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_72, unsqueeze_689);  convolution_72 = unsqueeze_689 = None
        mul_177: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(sub_86, unsqueeze_691);  sub_86 = unsqueeze_691 = None
        unsqueeze_692: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg430_1, -1);  arg430_1 = None
        unsqueeze_693: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_692, -1);  unsqueeze_692 = None
        mul_178: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(mul_177, unsqueeze_693);  mul_177 = unsqueeze_693 = None
        unsqueeze_694: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg431_1, -1);  arg431_1 = None
        unsqueeze_695: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_694, -1);  unsqueeze_694 = None
        add_213: "f32[1, 80, 7, 7]" = torch.ops.aten.add.Tensor(mul_178, unsqueeze_695);  mul_178 = unsqueeze_695 = None
        add_214: "f32[1, 80, 7, 7]" = torch.ops.aten.add.Tensor(add_209, add_213);  add_209 = add_213 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:71 in forward, code: x1 = self.primary_conv(x)
        convolution_73: "f32[1, 240, 7, 7]" = torch.ops.aten.convolution.default(add_214, arg432_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg432_1 = None
        add_215: "f32[240]" = torch.ops.aten.add.Tensor(arg434_1, 1e-05);  arg434_1 = None
        rsqrt_87: "f32[240]" = torch.ops.aten.rsqrt.default(add_215);  add_215 = None
        unsqueeze_696: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg433_1, -1);  arg433_1 = None
        unsqueeze_697: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_696, -1);  unsqueeze_696 = None
        unsqueeze_698: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_87, -1);  rsqrt_87 = None
        unsqueeze_699: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_698, -1);  unsqueeze_698 = None
        sub_87: "f32[1, 240, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_73, unsqueeze_697);  convolution_73 = unsqueeze_697 = None
        mul_179: "f32[1, 240, 7, 7]" = torch.ops.aten.mul.Tensor(sub_87, unsqueeze_699);  sub_87 = unsqueeze_699 = None
        unsqueeze_700: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg435_1, -1);  arg435_1 = None
        unsqueeze_701: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_700, -1);  unsqueeze_700 = None
        mul_180: "f32[1, 240, 7, 7]" = torch.ops.aten.mul.Tensor(mul_179, unsqueeze_701);  mul_179 = unsqueeze_701 = None
        unsqueeze_702: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg436_1, -1);  arg436_1 = None
        unsqueeze_703: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_702, -1);  unsqueeze_702 = None
        add_216: "f32[1, 240, 7, 7]" = torch.ops.aten.add.Tensor(mul_180, unsqueeze_703);  mul_180 = unsqueeze_703 = None
        relu_30: "f32[1, 240, 7, 7]" = torch.ops.aten.relu.default(add_216);  add_216 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:72 in forward, code: x2 = self.cheap_operation(x1)
        convolution_74: "f32[1, 240, 7, 7]" = torch.ops.aten.convolution.default(relu_30, arg437_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 240);  arg437_1 = None
        add_217: "f32[240]" = torch.ops.aten.add.Tensor(arg439_1, 1e-05);  arg439_1 = None
        rsqrt_88: "f32[240]" = torch.ops.aten.rsqrt.default(add_217);  add_217 = None
        unsqueeze_704: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg438_1, -1);  arg438_1 = None
        unsqueeze_705: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_704, -1);  unsqueeze_704 = None
        unsqueeze_706: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_88, -1);  rsqrt_88 = None
        unsqueeze_707: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_706, -1);  unsqueeze_706 = None
        sub_88: "f32[1, 240, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_74, unsqueeze_705);  convolution_74 = unsqueeze_705 = None
        mul_181: "f32[1, 240, 7, 7]" = torch.ops.aten.mul.Tensor(sub_88, unsqueeze_707);  sub_88 = unsqueeze_707 = None
        unsqueeze_708: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg440_1, -1);  arg440_1 = None
        unsqueeze_709: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_708, -1);  unsqueeze_708 = None
        mul_182: "f32[1, 240, 7, 7]" = torch.ops.aten.mul.Tensor(mul_181, unsqueeze_709);  mul_181 = unsqueeze_709 = None
        unsqueeze_710: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg441_1, -1);  arg441_1 = None
        unsqueeze_711: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_710, -1);  unsqueeze_710 = None
        add_218: "f32[1, 240, 7, 7]" = torch.ops.aten.add.Tensor(mul_182, unsqueeze_711);  mul_182 = unsqueeze_711 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:74 in forward, code: x2 = x2 + bn(conv(x1))
        add_219: "f32[240]" = torch.ops.aten.add.Tensor(arg443_1, 1e-05);  arg443_1 = None
        rsqrt_89: "f32[240]" = torch.ops.aten.rsqrt.default(add_219);  add_219 = None
        unsqueeze_712: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg442_1, -1);  arg442_1 = None
        unsqueeze_713: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_712, -1);  unsqueeze_712 = None
        unsqueeze_714: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_89, -1);  rsqrt_89 = None
        unsqueeze_715: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_714, -1);  unsqueeze_714 = None
        sub_89: "f32[1, 240, 7, 7]" = torch.ops.aten.sub.Tensor(relu_30, unsqueeze_713);  relu_30 = unsqueeze_713 = None
        mul_183: "f32[1, 240, 7, 7]" = torch.ops.aten.mul.Tensor(sub_89, unsqueeze_715);  sub_89 = unsqueeze_715 = None
        unsqueeze_716: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg444_1, -1);  arg444_1 = None
        unsqueeze_717: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_716, -1);  unsqueeze_716 = None
        mul_184: "f32[1, 240, 7, 7]" = torch.ops.aten.mul.Tensor(mul_183, unsqueeze_717);  mul_183 = unsqueeze_717 = None
        unsqueeze_718: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg445_1, -1);  arg445_1 = None
        unsqueeze_719: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_718, -1);  unsqueeze_718 = None
        add_220: "f32[1, 240, 7, 7]" = torch.ops.aten.add.Tensor(mul_184, unsqueeze_719);  mul_184 = unsqueeze_719 = None
        add_221: "f32[1, 240, 7, 7]" = torch.ops.aten.add.Tensor(add_218, add_220);  add_218 = add_220 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:75 in forward, code: return self.relu(x2)
        relu_31: "f32[1, 240, 7, 7]" = torch.ops.aten.relu.default(add_221);  add_221 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:71 in forward, code: x1 = self.primary_conv(x)
        convolution_75: "f32[1, 80, 7, 7]" = torch.ops.aten.convolution.default(relu_31, arg446_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_31 = arg446_1 = None
        add_222: "f32[80]" = torch.ops.aten.add.Tensor(arg448_1, 1e-05);  arg448_1 = None
        rsqrt_90: "f32[80]" = torch.ops.aten.rsqrt.default(add_222);  add_222 = None
        unsqueeze_720: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg447_1, -1);  arg447_1 = None
        unsqueeze_721: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_720, -1);  unsqueeze_720 = None
        unsqueeze_722: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_90, -1);  rsqrt_90 = None
        unsqueeze_723: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_722, -1);  unsqueeze_722 = None
        sub_90: "f32[1, 80, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_75, unsqueeze_721);  convolution_75 = unsqueeze_721 = None
        mul_185: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(sub_90, unsqueeze_723);  sub_90 = unsqueeze_723 = None
        unsqueeze_724: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg449_1, -1);  arg449_1 = None
        unsqueeze_725: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_724, -1);  unsqueeze_724 = None
        mul_186: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(mul_185, unsqueeze_725);  mul_185 = unsqueeze_725 = None
        unsqueeze_726: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg450_1, -1);  arg450_1 = None
        unsqueeze_727: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_726, -1);  unsqueeze_726 = None
        add_223: "f32[1, 80, 7, 7]" = torch.ops.aten.add.Tensor(mul_186, unsqueeze_727);  mul_186 = unsqueeze_727 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:72 in forward, code: x2 = self.cheap_operation(x1)
        convolution_76: "f32[1, 80, 7, 7]" = torch.ops.aten.convolution.default(add_223, arg451_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 80);  arg451_1 = None
        add_224: "f32[80]" = torch.ops.aten.add.Tensor(arg453_1, 1e-05);  arg453_1 = None
        rsqrt_91: "f32[80]" = torch.ops.aten.rsqrt.default(add_224);  add_224 = None
        unsqueeze_728: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg452_1, -1);  arg452_1 = None
        unsqueeze_729: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_728, -1);  unsqueeze_728 = None
        unsqueeze_730: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_91, -1);  rsqrt_91 = None
        unsqueeze_731: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_730, -1);  unsqueeze_730 = None
        sub_91: "f32[1, 80, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_76, unsqueeze_729);  convolution_76 = unsqueeze_729 = None
        mul_187: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(sub_91, unsqueeze_731);  sub_91 = unsqueeze_731 = None
        unsqueeze_732: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg454_1, -1);  arg454_1 = None
        unsqueeze_733: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_732, -1);  unsqueeze_732 = None
        mul_188: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(mul_187, unsqueeze_733);  mul_187 = unsqueeze_733 = None
        unsqueeze_734: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg455_1, -1);  arg455_1 = None
        unsqueeze_735: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_734, -1);  unsqueeze_734 = None
        add_225: "f32[1, 80, 7, 7]" = torch.ops.aten.add.Tensor(mul_188, unsqueeze_735);  mul_188 = unsqueeze_735 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:74 in forward, code: x2 = x2 + bn(conv(x1))
        add_226: "f32[80]" = torch.ops.aten.add.Tensor(arg457_1, 1e-05);  arg457_1 = None
        rsqrt_92: "f32[80]" = torch.ops.aten.rsqrt.default(add_226);  add_226 = None
        unsqueeze_736: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg456_1, -1);  arg456_1 = None
        unsqueeze_737: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_736, -1);  unsqueeze_736 = None
        unsqueeze_738: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_92, -1);  rsqrt_92 = None
        unsqueeze_739: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_738, -1);  unsqueeze_738 = None
        sub_92: "f32[1, 80, 7, 7]" = torch.ops.aten.sub.Tensor(add_223, unsqueeze_737);  add_223 = unsqueeze_737 = None
        mul_189: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(sub_92, unsqueeze_739);  sub_92 = unsqueeze_739 = None
        unsqueeze_740: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg458_1, -1);  arg458_1 = None
        unsqueeze_741: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_740, -1);  unsqueeze_740 = None
        mul_190: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(mul_189, unsqueeze_741);  mul_189 = unsqueeze_741 = None
        unsqueeze_742: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg459_1, -1);  arg459_1 = None
        unsqueeze_743: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_742, -1);  unsqueeze_742 = None
        add_227: "f32[1, 80, 7, 7]" = torch.ops.aten.add.Tensor(mul_190, unsqueeze_743);  mul_190 = unsqueeze_743 = None
        add_228: "f32[1, 80, 7, 7]" = torch.ops.aten.add.Tensor(add_225, add_227);  add_225 = add_227 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:225 in forward, code: x += self.shortcut(shortcut)
        add_229: "f32[1, 80, 7, 7]" = torch.ops.aten.add.Tensor(add_228, add_214);  add_228 = add_214 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:71 in forward, code: x1 = self.primary_conv(x)
        convolution_77: "f32[1, 240, 7, 7]" = torch.ops.aten.convolution.default(add_229, arg460_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg460_1 = None
        add_230: "f32[240]" = torch.ops.aten.add.Tensor(arg462_1, 1e-05);  arg462_1 = None
        rsqrt_93: "f32[240]" = torch.ops.aten.rsqrt.default(add_230);  add_230 = None
        unsqueeze_744: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg461_1, -1);  arg461_1 = None
        unsqueeze_745: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_744, -1);  unsqueeze_744 = None
        unsqueeze_746: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_93, -1);  rsqrt_93 = None
        unsqueeze_747: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_746, -1);  unsqueeze_746 = None
        sub_93: "f32[1, 240, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_77, unsqueeze_745);  convolution_77 = unsqueeze_745 = None
        mul_191: "f32[1, 240, 7, 7]" = torch.ops.aten.mul.Tensor(sub_93, unsqueeze_747);  sub_93 = unsqueeze_747 = None
        unsqueeze_748: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg463_1, -1);  arg463_1 = None
        unsqueeze_749: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_748, -1);  unsqueeze_748 = None
        mul_192: "f32[1, 240, 7, 7]" = torch.ops.aten.mul.Tensor(mul_191, unsqueeze_749);  mul_191 = unsqueeze_749 = None
        unsqueeze_750: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg464_1, -1);  arg464_1 = None
        unsqueeze_751: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_750, -1);  unsqueeze_750 = None
        add_231: "f32[1, 240, 7, 7]" = torch.ops.aten.add.Tensor(mul_192, unsqueeze_751);  mul_192 = unsqueeze_751 = None
        relu_32: "f32[1, 240, 7, 7]" = torch.ops.aten.relu.default(add_231);  add_231 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:72 in forward, code: x2 = self.cheap_operation(x1)
        convolution_78: "f32[1, 240, 7, 7]" = torch.ops.aten.convolution.default(relu_32, arg465_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 240);  arg465_1 = None
        add_232: "f32[240]" = torch.ops.aten.add.Tensor(arg467_1, 1e-05);  arg467_1 = None
        rsqrt_94: "f32[240]" = torch.ops.aten.rsqrt.default(add_232);  add_232 = None
        unsqueeze_752: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg466_1, -1);  arg466_1 = None
        unsqueeze_753: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_752, -1);  unsqueeze_752 = None
        unsqueeze_754: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_94, -1);  rsqrt_94 = None
        unsqueeze_755: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_754, -1);  unsqueeze_754 = None
        sub_94: "f32[1, 240, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_78, unsqueeze_753);  convolution_78 = unsqueeze_753 = None
        mul_193: "f32[1, 240, 7, 7]" = torch.ops.aten.mul.Tensor(sub_94, unsqueeze_755);  sub_94 = unsqueeze_755 = None
        unsqueeze_756: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg468_1, -1);  arg468_1 = None
        unsqueeze_757: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_756, -1);  unsqueeze_756 = None
        mul_194: "f32[1, 240, 7, 7]" = torch.ops.aten.mul.Tensor(mul_193, unsqueeze_757);  mul_193 = unsqueeze_757 = None
        unsqueeze_758: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg469_1, -1);  arg469_1 = None
        unsqueeze_759: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_758, -1);  unsqueeze_758 = None
        add_233: "f32[1, 240, 7, 7]" = torch.ops.aten.add.Tensor(mul_194, unsqueeze_759);  mul_194 = unsqueeze_759 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:74 in forward, code: x2 = x2 + bn(conv(x1))
        add_234: "f32[240]" = torch.ops.aten.add.Tensor(arg471_1, 1e-05);  arg471_1 = None
        rsqrt_95: "f32[240]" = torch.ops.aten.rsqrt.default(add_234);  add_234 = None
        unsqueeze_760: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg470_1, -1);  arg470_1 = None
        unsqueeze_761: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_760, -1);  unsqueeze_760 = None
        unsqueeze_762: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_95, -1);  rsqrt_95 = None
        unsqueeze_763: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_762, -1);  unsqueeze_762 = None
        sub_95: "f32[1, 240, 7, 7]" = torch.ops.aten.sub.Tensor(relu_32, unsqueeze_761);  relu_32 = unsqueeze_761 = None
        mul_195: "f32[1, 240, 7, 7]" = torch.ops.aten.mul.Tensor(sub_95, unsqueeze_763);  sub_95 = unsqueeze_763 = None
        unsqueeze_764: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg472_1, -1);  arg472_1 = None
        unsqueeze_765: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_764, -1);  unsqueeze_764 = None
        mul_196: "f32[1, 240, 7, 7]" = torch.ops.aten.mul.Tensor(mul_195, unsqueeze_765);  mul_195 = unsqueeze_765 = None
        unsqueeze_766: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg473_1, -1);  arg473_1 = None
        unsqueeze_767: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_766, -1);  unsqueeze_766 = None
        add_235: "f32[1, 240, 7, 7]" = torch.ops.aten.add.Tensor(mul_196, unsqueeze_767);  mul_196 = unsqueeze_767 = None
        add_236: "f32[1, 240, 7, 7]" = torch.ops.aten.add.Tensor(add_233, add_235);  add_233 = add_235 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:75 in forward, code: return self.relu(x2)
        relu_33: "f32[1, 240, 7, 7]" = torch.ops.aten.relu.default(add_236);  add_236 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:79 in forward, code: x_se = x.mean((2, 3), keepdim=True)
        mean_5: "f32[1, 240, 1, 1]" = torch.ops.aten.mean.dim(relu_33, [2, 3], True)

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:80 in forward, code: x_se = self.conv_reduce(x_se)
        convolution_79: "f32[1, 60, 1, 1]" = torch.ops.aten.convolution.default(mean_5, arg474_1, arg475_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mean_5 = arg474_1 = arg475_1 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:81 in forward, code: x_se = self.act1(x_se)
        relu_34: "f32[1, 60, 1, 1]" = torch.ops.aten.relu.default(convolution_79);  convolution_79 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:82 in forward, code: x_se = self.conv_expand(x_se)
        convolution_80: "f32[1, 240, 1, 1]" = torch.ops.aten.convolution.default(relu_34, arg476_1, arg477_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_34 = arg476_1 = arg477_1 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:83 in forward, code: return x * self.gate(x_se)
        add_237: "f32[1, 240, 1, 1]" = torch.ops.aten.add.Tensor(convolution_80, 3);  convolution_80 = None
        clamp_min_5: "f32[1, 240, 1, 1]" = torch.ops.aten.clamp_min.default(add_237, 0);  add_237 = None
        clamp_max_5: "f32[1, 240, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_5, 6);  clamp_min_5 = None
        div_5: "f32[1, 240, 1, 1]" = torch.ops.aten.div.Tensor(clamp_max_5, 6);  clamp_max_5 = None
        mul_197: "f32[1, 240, 7, 7]" = torch.ops.aten.mul.Tensor(relu_33, div_5);  relu_33 = div_5 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:71 in forward, code: x1 = self.primary_conv(x)
        convolution_81: "f32[1, 80, 7, 7]" = torch.ops.aten.convolution.default(mul_197, arg478_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_197 = arg478_1 = None
        add_238: "f32[80]" = torch.ops.aten.add.Tensor(arg480_1, 1e-05);  arg480_1 = None
        rsqrt_96: "f32[80]" = torch.ops.aten.rsqrt.default(add_238);  add_238 = None
        unsqueeze_768: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg479_1, -1);  arg479_1 = None
        unsqueeze_769: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_768, -1);  unsqueeze_768 = None
        unsqueeze_770: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_96, -1);  rsqrt_96 = None
        unsqueeze_771: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_770, -1);  unsqueeze_770 = None
        sub_96: "f32[1, 80, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_81, unsqueeze_769);  convolution_81 = unsqueeze_769 = None
        mul_198: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(sub_96, unsqueeze_771);  sub_96 = unsqueeze_771 = None
        unsqueeze_772: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg481_1, -1);  arg481_1 = None
        unsqueeze_773: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_772, -1);  unsqueeze_772 = None
        mul_199: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(mul_198, unsqueeze_773);  mul_198 = unsqueeze_773 = None
        unsqueeze_774: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg482_1, -1);  arg482_1 = None
        unsqueeze_775: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_774, -1);  unsqueeze_774 = None
        add_239: "f32[1, 80, 7, 7]" = torch.ops.aten.add.Tensor(mul_199, unsqueeze_775);  mul_199 = unsqueeze_775 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:72 in forward, code: x2 = self.cheap_operation(x1)
        convolution_82: "f32[1, 80, 7, 7]" = torch.ops.aten.convolution.default(add_239, arg483_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 80);  arg483_1 = None
        add_240: "f32[80]" = torch.ops.aten.add.Tensor(arg485_1, 1e-05);  arg485_1 = None
        rsqrt_97: "f32[80]" = torch.ops.aten.rsqrt.default(add_240);  add_240 = None
        unsqueeze_776: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg484_1, -1);  arg484_1 = None
        unsqueeze_777: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_776, -1);  unsqueeze_776 = None
        unsqueeze_778: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_97, -1);  rsqrt_97 = None
        unsqueeze_779: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_778, -1);  unsqueeze_778 = None
        sub_97: "f32[1, 80, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_82, unsqueeze_777);  convolution_82 = unsqueeze_777 = None
        mul_200: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(sub_97, unsqueeze_779);  sub_97 = unsqueeze_779 = None
        unsqueeze_780: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg486_1, -1);  arg486_1 = None
        unsqueeze_781: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_780, -1);  unsqueeze_780 = None
        mul_201: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(mul_200, unsqueeze_781);  mul_200 = unsqueeze_781 = None
        unsqueeze_782: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg487_1, -1);  arg487_1 = None
        unsqueeze_783: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_782, -1);  unsqueeze_782 = None
        add_241: "f32[1, 80, 7, 7]" = torch.ops.aten.add.Tensor(mul_201, unsqueeze_783);  mul_201 = unsqueeze_783 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:74 in forward, code: x2 = x2 + bn(conv(x1))
        add_242: "f32[80]" = torch.ops.aten.add.Tensor(arg489_1, 1e-05);  arg489_1 = None
        rsqrt_98: "f32[80]" = torch.ops.aten.rsqrt.default(add_242);  add_242 = None
        unsqueeze_784: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg488_1, -1);  arg488_1 = None
        unsqueeze_785: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_784, -1);  unsqueeze_784 = None
        unsqueeze_786: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_98, -1);  rsqrt_98 = None
        unsqueeze_787: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_786, -1);  unsqueeze_786 = None
        sub_98: "f32[1, 80, 7, 7]" = torch.ops.aten.sub.Tensor(add_239, unsqueeze_785);  add_239 = unsqueeze_785 = None
        mul_202: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(sub_98, unsqueeze_787);  sub_98 = unsqueeze_787 = None
        unsqueeze_788: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg490_1, -1);  arg490_1 = None
        unsqueeze_789: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_788, -1);  unsqueeze_788 = None
        mul_203: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(mul_202, unsqueeze_789);  mul_202 = unsqueeze_789 = None
        unsqueeze_790: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg491_1, -1);  arg491_1 = None
        unsqueeze_791: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_790, -1);  unsqueeze_790 = None
        add_243: "f32[1, 80, 7, 7]" = torch.ops.aten.add.Tensor(mul_203, unsqueeze_791);  mul_203 = unsqueeze_791 = None
        add_244: "f32[1, 80, 7, 7]" = torch.ops.aten.add.Tensor(add_241, add_243);  add_241 = add_243 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:225 in forward, code: x += self.shortcut(shortcut)
        add_245: "f32[1, 80, 7, 7]" = torch.ops.aten.add.Tensor(add_244, add_229);  add_244 = add_229 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:71 in forward, code: x1 = self.primary_conv(x)
        convolution_83: "f32[1, 240, 7, 7]" = torch.ops.aten.convolution.default(add_245, arg492_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg492_1 = None
        add_246: "f32[240]" = torch.ops.aten.add.Tensor(arg494_1, 1e-05);  arg494_1 = None
        rsqrt_99: "f32[240]" = torch.ops.aten.rsqrt.default(add_246);  add_246 = None
        unsqueeze_792: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg493_1, -1);  arg493_1 = None
        unsqueeze_793: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_792, -1);  unsqueeze_792 = None
        unsqueeze_794: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_99, -1);  rsqrt_99 = None
        unsqueeze_795: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_794, -1);  unsqueeze_794 = None
        sub_99: "f32[1, 240, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_83, unsqueeze_793);  convolution_83 = unsqueeze_793 = None
        mul_204: "f32[1, 240, 7, 7]" = torch.ops.aten.mul.Tensor(sub_99, unsqueeze_795);  sub_99 = unsqueeze_795 = None
        unsqueeze_796: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg495_1, -1);  arg495_1 = None
        unsqueeze_797: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_796, -1);  unsqueeze_796 = None
        mul_205: "f32[1, 240, 7, 7]" = torch.ops.aten.mul.Tensor(mul_204, unsqueeze_797);  mul_204 = unsqueeze_797 = None
        unsqueeze_798: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg496_1, -1);  arg496_1 = None
        unsqueeze_799: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_798, -1);  unsqueeze_798 = None
        add_247: "f32[1, 240, 7, 7]" = torch.ops.aten.add.Tensor(mul_205, unsqueeze_799);  mul_205 = unsqueeze_799 = None
        relu_35: "f32[1, 240, 7, 7]" = torch.ops.aten.relu.default(add_247);  add_247 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:72 in forward, code: x2 = self.cheap_operation(x1)
        convolution_84: "f32[1, 240, 7, 7]" = torch.ops.aten.convolution.default(relu_35, arg497_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 240);  arg497_1 = None
        add_248: "f32[240]" = torch.ops.aten.add.Tensor(arg499_1, 1e-05);  arg499_1 = None
        rsqrt_100: "f32[240]" = torch.ops.aten.rsqrt.default(add_248);  add_248 = None
        unsqueeze_800: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg498_1, -1);  arg498_1 = None
        unsqueeze_801: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_800, -1);  unsqueeze_800 = None
        unsqueeze_802: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_100, -1);  rsqrt_100 = None
        unsqueeze_803: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_802, -1);  unsqueeze_802 = None
        sub_100: "f32[1, 240, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_84, unsqueeze_801);  convolution_84 = unsqueeze_801 = None
        mul_206: "f32[1, 240, 7, 7]" = torch.ops.aten.mul.Tensor(sub_100, unsqueeze_803);  sub_100 = unsqueeze_803 = None
        unsqueeze_804: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg500_1, -1);  arg500_1 = None
        unsqueeze_805: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_804, -1);  unsqueeze_804 = None
        mul_207: "f32[1, 240, 7, 7]" = torch.ops.aten.mul.Tensor(mul_206, unsqueeze_805);  mul_206 = unsqueeze_805 = None
        unsqueeze_806: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg501_1, -1);  arg501_1 = None
        unsqueeze_807: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_806, -1);  unsqueeze_806 = None
        add_249: "f32[1, 240, 7, 7]" = torch.ops.aten.add.Tensor(mul_207, unsqueeze_807);  mul_207 = unsqueeze_807 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:74 in forward, code: x2 = x2 + bn(conv(x1))
        add_250: "f32[240]" = torch.ops.aten.add.Tensor(arg503_1, 1e-05);  arg503_1 = None
        rsqrt_101: "f32[240]" = torch.ops.aten.rsqrt.default(add_250);  add_250 = None
        unsqueeze_808: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg502_1, -1);  arg502_1 = None
        unsqueeze_809: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_808, -1);  unsqueeze_808 = None
        unsqueeze_810: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_101, -1);  rsqrt_101 = None
        unsqueeze_811: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_810, -1);  unsqueeze_810 = None
        sub_101: "f32[1, 240, 7, 7]" = torch.ops.aten.sub.Tensor(relu_35, unsqueeze_809);  relu_35 = unsqueeze_809 = None
        mul_208: "f32[1, 240, 7, 7]" = torch.ops.aten.mul.Tensor(sub_101, unsqueeze_811);  sub_101 = unsqueeze_811 = None
        unsqueeze_812: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg504_1, -1);  arg504_1 = None
        unsqueeze_813: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_812, -1);  unsqueeze_812 = None
        mul_209: "f32[1, 240, 7, 7]" = torch.ops.aten.mul.Tensor(mul_208, unsqueeze_813);  mul_208 = unsqueeze_813 = None
        unsqueeze_814: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg505_1, -1);  arg505_1 = None
        unsqueeze_815: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_814, -1);  unsqueeze_814 = None
        add_251: "f32[1, 240, 7, 7]" = torch.ops.aten.add.Tensor(mul_209, unsqueeze_815);  mul_209 = unsqueeze_815 = None
        add_252: "f32[1, 240, 7, 7]" = torch.ops.aten.add.Tensor(add_249, add_251);  add_249 = add_251 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:75 in forward, code: return self.relu(x2)
        relu_36: "f32[1, 240, 7, 7]" = torch.ops.aten.relu.default(add_252);  add_252 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:71 in forward, code: x1 = self.primary_conv(x)
        convolution_85: "f32[1, 80, 7, 7]" = torch.ops.aten.convolution.default(relu_36, arg506_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_36 = arg506_1 = None
        add_253: "f32[80]" = torch.ops.aten.add.Tensor(arg508_1, 1e-05);  arg508_1 = None
        rsqrt_102: "f32[80]" = torch.ops.aten.rsqrt.default(add_253);  add_253 = None
        unsqueeze_816: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg507_1, -1);  arg507_1 = None
        unsqueeze_817: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_816, -1);  unsqueeze_816 = None
        unsqueeze_818: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_102, -1);  rsqrt_102 = None
        unsqueeze_819: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_818, -1);  unsqueeze_818 = None
        sub_102: "f32[1, 80, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_85, unsqueeze_817);  convolution_85 = unsqueeze_817 = None
        mul_210: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(sub_102, unsqueeze_819);  sub_102 = unsqueeze_819 = None
        unsqueeze_820: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg509_1, -1);  arg509_1 = None
        unsqueeze_821: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_820, -1);  unsqueeze_820 = None
        mul_211: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(mul_210, unsqueeze_821);  mul_210 = unsqueeze_821 = None
        unsqueeze_822: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg510_1, -1);  arg510_1 = None
        unsqueeze_823: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_822, -1);  unsqueeze_822 = None
        add_254: "f32[1, 80, 7, 7]" = torch.ops.aten.add.Tensor(mul_211, unsqueeze_823);  mul_211 = unsqueeze_823 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:72 in forward, code: x2 = self.cheap_operation(x1)
        convolution_86: "f32[1, 80, 7, 7]" = torch.ops.aten.convolution.default(add_254, arg511_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 80);  arg511_1 = None
        add_255: "f32[80]" = torch.ops.aten.add.Tensor(arg513_1, 1e-05);  arg513_1 = None
        rsqrt_103: "f32[80]" = torch.ops.aten.rsqrt.default(add_255);  add_255 = None
        unsqueeze_824: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg512_1, -1);  arg512_1 = None
        unsqueeze_825: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_824, -1);  unsqueeze_824 = None
        unsqueeze_826: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_103, -1);  rsqrt_103 = None
        unsqueeze_827: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_826, -1);  unsqueeze_826 = None
        sub_103: "f32[1, 80, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_86, unsqueeze_825);  convolution_86 = unsqueeze_825 = None
        mul_212: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(sub_103, unsqueeze_827);  sub_103 = unsqueeze_827 = None
        unsqueeze_828: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg514_1, -1);  arg514_1 = None
        unsqueeze_829: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_828, -1);  unsqueeze_828 = None
        mul_213: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(mul_212, unsqueeze_829);  mul_212 = unsqueeze_829 = None
        unsqueeze_830: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg515_1, -1);  arg515_1 = None
        unsqueeze_831: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_830, -1);  unsqueeze_830 = None
        add_256: "f32[1, 80, 7, 7]" = torch.ops.aten.add.Tensor(mul_213, unsqueeze_831);  mul_213 = unsqueeze_831 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:74 in forward, code: x2 = x2 + bn(conv(x1))
        add_257: "f32[80]" = torch.ops.aten.add.Tensor(arg517_1, 1e-05);  arg517_1 = None
        rsqrt_104: "f32[80]" = torch.ops.aten.rsqrt.default(add_257);  add_257 = None
        unsqueeze_832: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg516_1, -1);  arg516_1 = None
        unsqueeze_833: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_832, -1);  unsqueeze_832 = None
        unsqueeze_834: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_104, -1);  rsqrt_104 = None
        unsqueeze_835: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_834, -1);  unsqueeze_834 = None
        sub_104: "f32[1, 80, 7, 7]" = torch.ops.aten.sub.Tensor(add_254, unsqueeze_833);  add_254 = unsqueeze_833 = None
        mul_214: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(sub_104, unsqueeze_835);  sub_104 = unsqueeze_835 = None
        unsqueeze_836: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg518_1, -1);  arg518_1 = None
        unsqueeze_837: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_836, -1);  unsqueeze_836 = None
        mul_215: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(mul_214, unsqueeze_837);  mul_214 = unsqueeze_837 = None
        unsqueeze_838: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg519_1, -1);  arg519_1 = None
        unsqueeze_839: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_838, -1);  unsqueeze_838 = None
        add_258: "f32[1, 80, 7, 7]" = torch.ops.aten.add.Tensor(mul_215, unsqueeze_839);  mul_215 = unsqueeze_839 = None
        add_259: "f32[1, 80, 7, 7]" = torch.ops.aten.add.Tensor(add_256, add_258);  add_256 = add_258 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:225 in forward, code: x += self.shortcut(shortcut)
        add_260: "f32[1, 80, 7, 7]" = torch.ops.aten.add.Tensor(add_259, add_245);  add_259 = add_245 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:71 in forward, code: x1 = self.primary_conv(x)
        convolution_87: "f32[1, 240, 7, 7]" = torch.ops.aten.convolution.default(add_260, arg520_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg520_1 = None
        add_261: "f32[240]" = torch.ops.aten.add.Tensor(arg522_1, 1e-05);  arg522_1 = None
        rsqrt_105: "f32[240]" = torch.ops.aten.rsqrt.default(add_261);  add_261 = None
        unsqueeze_840: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg521_1, -1);  arg521_1 = None
        unsqueeze_841: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_840, -1);  unsqueeze_840 = None
        unsqueeze_842: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_105, -1);  rsqrt_105 = None
        unsqueeze_843: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_842, -1);  unsqueeze_842 = None
        sub_105: "f32[1, 240, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_87, unsqueeze_841);  convolution_87 = unsqueeze_841 = None
        mul_216: "f32[1, 240, 7, 7]" = torch.ops.aten.mul.Tensor(sub_105, unsqueeze_843);  sub_105 = unsqueeze_843 = None
        unsqueeze_844: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg523_1, -1);  arg523_1 = None
        unsqueeze_845: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_844, -1);  unsqueeze_844 = None
        mul_217: "f32[1, 240, 7, 7]" = torch.ops.aten.mul.Tensor(mul_216, unsqueeze_845);  mul_216 = unsqueeze_845 = None
        unsqueeze_846: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg524_1, -1);  arg524_1 = None
        unsqueeze_847: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_846, -1);  unsqueeze_846 = None
        add_262: "f32[1, 240, 7, 7]" = torch.ops.aten.add.Tensor(mul_217, unsqueeze_847);  mul_217 = unsqueeze_847 = None
        relu_37: "f32[1, 240, 7, 7]" = torch.ops.aten.relu.default(add_262);  add_262 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:72 in forward, code: x2 = self.cheap_operation(x1)
        convolution_88: "f32[1, 240, 7, 7]" = torch.ops.aten.convolution.default(relu_37, arg525_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 240);  arg525_1 = None
        add_263: "f32[240]" = torch.ops.aten.add.Tensor(arg527_1, 1e-05);  arg527_1 = None
        rsqrt_106: "f32[240]" = torch.ops.aten.rsqrt.default(add_263);  add_263 = None
        unsqueeze_848: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg526_1, -1);  arg526_1 = None
        unsqueeze_849: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_848, -1);  unsqueeze_848 = None
        unsqueeze_850: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_106, -1);  rsqrt_106 = None
        unsqueeze_851: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_850, -1);  unsqueeze_850 = None
        sub_106: "f32[1, 240, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_88, unsqueeze_849);  convolution_88 = unsqueeze_849 = None
        mul_218: "f32[1, 240, 7, 7]" = torch.ops.aten.mul.Tensor(sub_106, unsqueeze_851);  sub_106 = unsqueeze_851 = None
        unsqueeze_852: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg528_1, -1);  arg528_1 = None
        unsqueeze_853: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_852, -1);  unsqueeze_852 = None
        mul_219: "f32[1, 240, 7, 7]" = torch.ops.aten.mul.Tensor(mul_218, unsqueeze_853);  mul_218 = unsqueeze_853 = None
        unsqueeze_854: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg529_1, -1);  arg529_1 = None
        unsqueeze_855: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_854, -1);  unsqueeze_854 = None
        add_264: "f32[1, 240, 7, 7]" = torch.ops.aten.add.Tensor(mul_219, unsqueeze_855);  mul_219 = unsqueeze_855 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:74 in forward, code: x2 = x2 + bn(conv(x1))
        add_265: "f32[240]" = torch.ops.aten.add.Tensor(arg531_1, 1e-05);  arg531_1 = None
        rsqrt_107: "f32[240]" = torch.ops.aten.rsqrt.default(add_265);  add_265 = None
        unsqueeze_856: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg530_1, -1);  arg530_1 = None
        unsqueeze_857: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_856, -1);  unsqueeze_856 = None
        unsqueeze_858: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_107, -1);  rsqrt_107 = None
        unsqueeze_859: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_858, -1);  unsqueeze_858 = None
        sub_107: "f32[1, 240, 7, 7]" = torch.ops.aten.sub.Tensor(relu_37, unsqueeze_857);  relu_37 = unsqueeze_857 = None
        mul_220: "f32[1, 240, 7, 7]" = torch.ops.aten.mul.Tensor(sub_107, unsqueeze_859);  sub_107 = unsqueeze_859 = None
        unsqueeze_860: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg532_1, -1);  arg532_1 = None
        unsqueeze_861: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_860, -1);  unsqueeze_860 = None
        mul_221: "f32[1, 240, 7, 7]" = torch.ops.aten.mul.Tensor(mul_220, unsqueeze_861);  mul_220 = unsqueeze_861 = None
        unsqueeze_862: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg533_1, -1);  arg533_1 = None
        unsqueeze_863: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_862, -1);  unsqueeze_862 = None
        add_266: "f32[1, 240, 7, 7]" = torch.ops.aten.add.Tensor(mul_221, unsqueeze_863);  mul_221 = unsqueeze_863 = None
        add_267: "f32[1, 240, 7, 7]" = torch.ops.aten.add.Tensor(add_264, add_266);  add_264 = add_266 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:75 in forward, code: return self.relu(x2)
        relu_38: "f32[1, 240, 7, 7]" = torch.ops.aten.relu.default(add_267);  add_267 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:79 in forward, code: x_se = x.mean((2, 3), keepdim=True)
        mean_6: "f32[1, 240, 1, 1]" = torch.ops.aten.mean.dim(relu_38, [2, 3], True)

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:80 in forward, code: x_se = self.conv_reduce(x_se)
        convolution_89: "f32[1, 60, 1, 1]" = torch.ops.aten.convolution.default(mean_6, arg534_1, arg535_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mean_6 = arg534_1 = arg535_1 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:81 in forward, code: x_se = self.act1(x_se)
        relu_39: "f32[1, 60, 1, 1]" = torch.ops.aten.relu.default(convolution_89);  convolution_89 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:82 in forward, code: x_se = self.conv_expand(x_se)
        convolution_90: "f32[1, 240, 1, 1]" = torch.ops.aten.convolution.default(relu_39, arg536_1, arg537_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_39 = arg536_1 = arg537_1 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:83 in forward, code: return x * self.gate(x_se)
        add_268: "f32[1, 240, 1, 1]" = torch.ops.aten.add.Tensor(convolution_90, 3);  convolution_90 = None
        clamp_min_6: "f32[1, 240, 1, 1]" = torch.ops.aten.clamp_min.default(add_268, 0);  add_268 = None
        clamp_max_6: "f32[1, 240, 1, 1]" = torch.ops.aten.clamp_max.default(clamp_min_6, 6);  clamp_min_6 = None
        div_6: "f32[1, 240, 1, 1]" = torch.ops.aten.div.Tensor(clamp_max_6, 6);  clamp_max_6 = None
        mul_222: "f32[1, 240, 7, 7]" = torch.ops.aten.mul.Tensor(relu_38, div_6);  relu_38 = div_6 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:71 in forward, code: x1 = self.primary_conv(x)
        convolution_91: "f32[1, 80, 7, 7]" = torch.ops.aten.convolution.default(mul_222, arg538_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_222 = arg538_1 = None
        add_269: "f32[80]" = torch.ops.aten.add.Tensor(arg540_1, 1e-05);  arg540_1 = None
        rsqrt_108: "f32[80]" = torch.ops.aten.rsqrt.default(add_269);  add_269 = None
        unsqueeze_864: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg539_1, -1);  arg539_1 = None
        unsqueeze_865: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_864, -1);  unsqueeze_864 = None
        unsqueeze_866: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_108, -1);  rsqrt_108 = None
        unsqueeze_867: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_866, -1);  unsqueeze_866 = None
        sub_108: "f32[1, 80, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_91, unsqueeze_865);  convolution_91 = unsqueeze_865 = None
        mul_223: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(sub_108, unsqueeze_867);  sub_108 = unsqueeze_867 = None
        unsqueeze_868: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg541_1, -1);  arg541_1 = None
        unsqueeze_869: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_868, -1);  unsqueeze_868 = None
        mul_224: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(mul_223, unsqueeze_869);  mul_223 = unsqueeze_869 = None
        unsqueeze_870: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg542_1, -1);  arg542_1 = None
        unsqueeze_871: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_870, -1);  unsqueeze_870 = None
        add_270: "f32[1, 80, 7, 7]" = torch.ops.aten.add.Tensor(mul_224, unsqueeze_871);  mul_224 = unsqueeze_871 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:72 in forward, code: x2 = self.cheap_operation(x1)
        convolution_92: "f32[1, 80, 7, 7]" = torch.ops.aten.convolution.default(add_270, arg543_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 80);  arg543_1 = None
        add_271: "f32[80]" = torch.ops.aten.add.Tensor(arg545_1, 1e-05);  arg545_1 = None
        rsqrt_109: "f32[80]" = torch.ops.aten.rsqrt.default(add_271);  add_271 = None
        unsqueeze_872: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg544_1, -1);  arg544_1 = None
        unsqueeze_873: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_872, -1);  unsqueeze_872 = None
        unsqueeze_874: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_109, -1);  rsqrt_109 = None
        unsqueeze_875: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_874, -1);  unsqueeze_874 = None
        sub_109: "f32[1, 80, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_92, unsqueeze_873);  convolution_92 = unsqueeze_873 = None
        mul_225: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(sub_109, unsqueeze_875);  sub_109 = unsqueeze_875 = None
        unsqueeze_876: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg546_1, -1);  arg546_1 = None
        unsqueeze_877: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_876, -1);  unsqueeze_876 = None
        mul_226: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(mul_225, unsqueeze_877);  mul_225 = unsqueeze_877 = None
        unsqueeze_878: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg547_1, -1);  arg547_1 = None
        unsqueeze_879: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_878, -1);  unsqueeze_878 = None
        add_272: "f32[1, 80, 7, 7]" = torch.ops.aten.add.Tensor(mul_226, unsqueeze_879);  mul_226 = unsqueeze_879 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:74 in forward, code: x2 = x2 + bn(conv(x1))
        add_273: "f32[80]" = torch.ops.aten.add.Tensor(arg549_1, 1e-05);  arg549_1 = None
        rsqrt_110: "f32[80]" = torch.ops.aten.rsqrt.default(add_273);  add_273 = None
        unsqueeze_880: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg548_1, -1);  arg548_1 = None
        unsqueeze_881: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_880, -1);  unsqueeze_880 = None
        unsqueeze_882: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_110, -1);  rsqrt_110 = None
        unsqueeze_883: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_882, -1);  unsqueeze_882 = None
        sub_110: "f32[1, 80, 7, 7]" = torch.ops.aten.sub.Tensor(add_270, unsqueeze_881);  add_270 = unsqueeze_881 = None
        mul_227: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(sub_110, unsqueeze_883);  sub_110 = unsqueeze_883 = None
        unsqueeze_884: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg550_1, -1);  arg550_1 = None
        unsqueeze_885: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_884, -1);  unsqueeze_884 = None
        mul_228: "f32[1, 80, 7, 7]" = torch.ops.aten.mul.Tensor(mul_227, unsqueeze_885);  mul_227 = unsqueeze_885 = None
        unsqueeze_886: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg551_1, -1);  arg551_1 = None
        unsqueeze_887: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_886, -1);  unsqueeze_886 = None
        add_274: "f32[1, 80, 7, 7]" = torch.ops.aten.add.Tensor(mul_228, unsqueeze_887);  mul_228 = unsqueeze_887 = None
        add_275: "f32[1, 80, 7, 7]" = torch.ops.aten.add.Tensor(add_272, add_274);  add_272 = add_274 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:225 in forward, code: x += self.shortcut(shortcut)
        add_276: "f32[1, 80, 7, 7]" = torch.ops.aten.add.Tensor(add_275, add_260);  add_275 = add_260 = None

        # File: /workspace/work/survey/deps/timm/models/_efficientnet_blocks.py:135 in forward, code: x = self.conv(x)
        convolution_93: "f32[1, 480, 7, 7]" = torch.ops.aten.convolution.default(add_276, arg552_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_276 = arg552_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        add_277: "f32[480]" = torch.ops.aten.add.Tensor(arg554_1, 1e-05);  arg554_1 = None
        rsqrt_111: "f32[480]" = torch.ops.aten.rsqrt.default(add_277);  add_277 = None
        unsqueeze_888: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg553_1, -1);  arg553_1 = None
        unsqueeze_889: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_888, -1);  unsqueeze_888 = None
        unsqueeze_890: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_111, -1);  rsqrt_111 = None
        unsqueeze_891: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_890, -1);  unsqueeze_890 = None
        sub_111: "f32[1, 480, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_93, unsqueeze_889);  convolution_93 = unsqueeze_889 = None
        mul_229: "f32[1, 480, 7, 7]" = torch.ops.aten.mul.Tensor(sub_111, unsqueeze_891);  sub_111 = unsqueeze_891 = None
        unsqueeze_892: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg555_1, -1);  arg555_1 = None
        unsqueeze_893: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_892, -1);  unsqueeze_892 = None
        mul_230: "f32[1, 480, 7, 7]" = torch.ops.aten.mul.Tensor(mul_229, unsqueeze_893);  mul_229 = unsqueeze_893 = None
        unsqueeze_894: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg556_1, -1);  arg556_1 = None
        unsqueeze_895: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_894, -1);  unsqueeze_894 = None
        add_278: "f32[1, 480, 7, 7]" = torch.ops.aten.add.Tensor(mul_230, unsqueeze_895);  mul_230 = unsqueeze_895 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        relu_40: "f32[1, 480, 7, 7]" = torch.ops.aten.relu.default(add_278);  add_278 = None

        # File: /workspace/work/survey/deps/timm/layers/adaptive_avgmax_pool.py:172 in forward, code: x = self.pool(x)
        mean_7: "f32[1, 480, 1, 1]" = torch.ops.aten.mean.dim(relu_40, [-1, -2], True);  relu_40 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:428 in forward_head, code: x = self.conv_head(x)
        convolution_94: "f32[1, 1280, 1, 1]" = torch.ops.aten.convolution.default(mean_7, arg557_1, arg558_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mean_7 = arg557_1 = arg558_1 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:429 in forward_head, code: x = self.act2(x)
        relu_41: "f32[1, 1280, 1, 1]" = torch.ops.aten.relu.default(convolution_94);  convolution_94 = None

        # File: /workspace/work/survey/deps/timm/layers/linear.py:19 in forward, code: return F.linear(input, self.weight, self.bias)
        permute: "f32[1280, 1000]" = torch.ops.aten.permute.default(arg559_1, [1, 0]);  arg559_1 = None

        # File: /workspace/work/survey/deps/timm/models/repghost.py:430 in forward_head, code: x = self.flatten(x)
        view_1: "f32[1, 1280]" = torch.ops.aten.view.default(relu_41, [1, 1280]);  relu_41 = None

        # File: /workspace/work/survey/deps/timm/layers/linear.py:19 in forward, code: return F.linear(input, self.weight, self.bias)
        addmm: "f32[1, 1000]" = torch.ops.aten.addmm.default(arg560_1, view_1, permute);  arg560_1 = view_1 = permute = None
        return (addmm,)

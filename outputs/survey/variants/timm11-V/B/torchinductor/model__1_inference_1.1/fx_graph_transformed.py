class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[1, 3, 224, 224]", arg1_1: "f32[192, 3, 16, 16]", arg2_1: "f32[192]", arg3_1: "f32[1, 196, 192]", arg4_1: "f32[192]", arg5_1: "f32[192]", arg6_1: "f32[192]", arg7_1: "f32[576, 192]", arg8_1: "f32[576]", arg9_1: "f32[4, 4]", arg10_1: "f32[4]", arg11_1: "f32[4, 4]", arg12_1: "f32[4]", arg13_1: "f32[192, 192]", arg14_1: "f32[192]", arg15_1: "f32[192]", arg16_1: "f32[192]", arg17_1: "f32[192]", arg18_1: "f32[768, 192]", arg19_1: "f32[768]", arg20_1: "f32[192, 768]", arg21_1: "f32[192]", arg22_1: "f32[192]", arg23_1: "f32[192]", arg24_1: "f32[192]", arg25_1: "f32[576, 192]", arg26_1: "f32[576]", arg27_1: "f32[4, 4]", arg28_1: "f32[4]", arg29_1: "f32[4, 4]", arg30_1: "f32[4]", arg31_1: "f32[192, 192]", arg32_1: "f32[192]", arg33_1: "f32[192]", arg34_1: "f32[192]", arg35_1: "f32[192]", arg36_1: "f32[768, 192]", arg37_1: "f32[768]", arg38_1: "f32[192, 768]", arg39_1: "f32[192]", arg40_1: "f32[192]", arg41_1: "f32[192]", arg42_1: "f32[192]", arg43_1: "f32[576, 192]", arg44_1: "f32[576]", arg45_1: "f32[4, 4]", arg46_1: "f32[4]", arg47_1: "f32[4, 4]", arg48_1: "f32[4]", arg49_1: "f32[192, 192]", arg50_1: "f32[192]", arg51_1: "f32[192]", arg52_1: "f32[192]", arg53_1: "f32[192]", arg54_1: "f32[768, 192]", arg55_1: "f32[768]", arg56_1: "f32[192, 768]", arg57_1: "f32[192]", arg58_1: "f32[192]", arg59_1: "f32[192]", arg60_1: "f32[192]", arg61_1: "f32[576, 192]", arg62_1: "f32[576]", arg63_1: "f32[4, 4]", arg64_1: "f32[4]", arg65_1: "f32[4, 4]", arg66_1: "f32[4]", arg67_1: "f32[192, 192]", arg68_1: "f32[192]", arg69_1: "f32[192]", arg70_1: "f32[192]", arg71_1: "f32[192]", arg72_1: "f32[768, 192]", arg73_1: "f32[768]", arg74_1: "f32[192, 768]", arg75_1: "f32[192]", arg76_1: "f32[192]", arg77_1: "f32[192]", arg78_1: "f32[192]", arg79_1: "f32[576, 192]", arg80_1: "f32[576]", arg81_1: "f32[4, 4]", arg82_1: "f32[4]", arg83_1: "f32[4, 4]", arg84_1: "f32[4]", arg85_1: "f32[192, 192]", arg86_1: "f32[192]", arg87_1: "f32[192]", arg88_1: "f32[192]", arg89_1: "f32[192]", arg90_1: "f32[768, 192]", arg91_1: "f32[768]", arg92_1: "f32[192, 768]", arg93_1: "f32[192]", arg94_1: "f32[192]", arg95_1: "f32[192]", arg96_1: "f32[192]", arg97_1: "f32[576, 192]", arg98_1: "f32[576]", arg99_1: "f32[4, 4]", arg100_1: "f32[4]", arg101_1: "f32[4, 4]", arg102_1: "f32[4]", arg103_1: "f32[192, 192]", arg104_1: "f32[192]", arg105_1: "f32[192]", arg106_1: "f32[192]", arg107_1: "f32[192]", arg108_1: "f32[768, 192]", arg109_1: "f32[768]", arg110_1: "f32[192, 768]", arg111_1: "f32[192]", arg112_1: "f32[192]", arg113_1: "f32[192]", arg114_1: "f32[192]", arg115_1: "f32[576, 192]", arg116_1: "f32[576]", arg117_1: "f32[4, 4]", arg118_1: "f32[4]", arg119_1: "f32[4, 4]", arg120_1: "f32[4]", arg121_1: "f32[192, 192]", arg122_1: "f32[192]", arg123_1: "f32[192]", arg124_1: "f32[192]", arg125_1: "f32[192]", arg126_1: "f32[768, 192]", arg127_1: "f32[768]", arg128_1: "f32[192, 768]", arg129_1: "f32[192]", arg130_1: "f32[192]", arg131_1: "f32[192]", arg132_1: "f32[192]", arg133_1: "f32[576, 192]", arg134_1: "f32[576]", arg135_1: "f32[4, 4]", arg136_1: "f32[4]", arg137_1: "f32[4, 4]", arg138_1: "f32[4]", arg139_1: "f32[192, 192]", arg140_1: "f32[192]", arg141_1: "f32[192]", arg142_1: "f32[192]", arg143_1: "f32[192]", arg144_1: "f32[768, 192]", arg145_1: "f32[768]", arg146_1: "f32[192, 768]", arg147_1: "f32[192]", arg148_1: "f32[192]", arg149_1: "f32[192]", arg150_1: "f32[192]", arg151_1: "f32[576, 192]", arg152_1: "f32[576]", arg153_1: "f32[4, 4]", arg154_1: "f32[4]", arg155_1: "f32[4, 4]", arg156_1: "f32[4]", arg157_1: "f32[192, 192]", arg158_1: "f32[192]", arg159_1: "f32[192]", arg160_1: "f32[192]", arg161_1: "f32[192]", arg162_1: "f32[768, 192]", arg163_1: "f32[768]", arg164_1: "f32[192, 768]", arg165_1: "f32[192]", arg166_1: "f32[192]", arg167_1: "f32[192]", arg168_1: "f32[192]", arg169_1: "f32[576, 192]", arg170_1: "f32[576]", arg171_1: "f32[4, 4]", arg172_1: "f32[4]", arg173_1: "f32[4, 4]", arg174_1: "f32[4]", arg175_1: "f32[192, 192]", arg176_1: "f32[192]", arg177_1: "f32[192]", arg178_1: "f32[192]", arg179_1: "f32[192]", arg180_1: "f32[768, 192]", arg181_1: "f32[768]", arg182_1: "f32[192, 768]", arg183_1: "f32[192]", arg184_1: "f32[192]", arg185_1: "f32[192]", arg186_1: "f32[192]", arg187_1: "f32[576, 192]", arg188_1: "f32[576]", arg189_1: "f32[4, 4]", arg190_1: "f32[4]", arg191_1: "f32[4, 4]", arg192_1: "f32[4]", arg193_1: "f32[192, 192]", arg194_1: "f32[192]", arg195_1: "f32[192]", arg196_1: "f32[192]", arg197_1: "f32[192]", arg198_1: "f32[768, 192]", arg199_1: "f32[768]", arg200_1: "f32[192, 768]", arg201_1: "f32[192]", arg202_1: "f32[192]", arg203_1: "f32[192]", arg204_1: "f32[192]", arg205_1: "f32[576, 192]", arg206_1: "f32[576]", arg207_1: "f32[4, 4]", arg208_1: "f32[4]", arg209_1: "f32[4, 4]", arg210_1: "f32[4]", arg211_1: "f32[192, 192]", arg212_1: "f32[192]", arg213_1: "f32[192]", arg214_1: "f32[192]", arg215_1: "f32[192]", arg216_1: "f32[768, 192]", arg217_1: "f32[768]", arg218_1: "f32[192, 768]", arg219_1: "f32[192]", arg220_1: "f32[192]", arg221_1: "f32[192]", arg222_1: "f32[192]", arg223_1: "f32[576, 192]", arg224_1: "f32[576]", arg225_1: "f32[4, 4]", arg226_1: "f32[4]", arg227_1: "f32[4, 4]", arg228_1: "f32[4]", arg229_1: "f32[192, 192]", arg230_1: "f32[192]", arg231_1: "f32[192]", arg232_1: "f32[192]", arg233_1: "f32[192]", arg234_1: "f32[768, 192]", arg235_1: "f32[768]", arg236_1: "f32[192, 768]", arg237_1: "f32[192]", arg238_1: "f32[192]", arg239_1: "f32[192]", arg240_1: "f32[192]", arg241_1: "f32[576, 192]", arg242_1: "f32[576]", arg243_1: "f32[4, 4]", arg244_1: "f32[4]", arg245_1: "f32[4, 4]", arg246_1: "f32[4]", arg247_1: "f32[192, 192]", arg248_1: "f32[192]", arg249_1: "f32[192]", arg250_1: "f32[192]", arg251_1: "f32[192]", arg252_1: "f32[768, 192]", arg253_1: "f32[768]", arg254_1: "f32[192, 768]", arg255_1: "f32[192]", arg256_1: "f32[192]", arg257_1: "f32[192]", arg258_1: "f32[192]", arg259_1: "f32[576, 192]", arg260_1: "f32[576]", arg261_1: "f32[4, 4]", arg262_1: "f32[4]", arg263_1: "f32[4, 4]", arg264_1: "f32[4]", arg265_1: "f32[192, 192]", arg266_1: "f32[192]", arg267_1: "f32[192]", arg268_1: "f32[192]", arg269_1: "f32[192]", arg270_1: "f32[768, 192]", arg271_1: "f32[768]", arg272_1: "f32[192, 768]", arg273_1: "f32[192]", arg274_1: "f32[192]", arg275_1: "f32[192]", arg276_1: "f32[192]", arg277_1: "f32[576, 192]", arg278_1: "f32[576]", arg279_1: "f32[4, 4]", arg280_1: "f32[4]", arg281_1: "f32[4, 4]", arg282_1: "f32[4]", arg283_1: "f32[192, 192]", arg284_1: "f32[192]", arg285_1: "f32[192]", arg286_1: "f32[192]", arg287_1: "f32[192]", arg288_1: "f32[768, 192]", arg289_1: "f32[768]", arg290_1: "f32[192, 768]", arg291_1: "f32[192]", arg292_1: "f32[192]", arg293_1: "f32[192]", arg294_1: "f32[192]", arg295_1: "f32[576, 192]", arg296_1: "f32[576]", arg297_1: "f32[4, 4]", arg298_1: "f32[4]", arg299_1: "f32[4, 4]", arg300_1: "f32[4]", arg301_1: "f32[192, 192]", arg302_1: "f32[192]", arg303_1: "f32[192]", arg304_1: "f32[192]", arg305_1: "f32[192]", arg306_1: "f32[768, 192]", arg307_1: "f32[768]", arg308_1: "f32[192, 768]", arg309_1: "f32[192]", arg310_1: "f32[192]", arg311_1: "f32[192]", arg312_1: "f32[192]", arg313_1: "f32[576, 192]", arg314_1: "f32[576]", arg315_1: "f32[4, 4]", arg316_1: "f32[4]", arg317_1: "f32[4, 4]", arg318_1: "f32[4]", arg319_1: "f32[192, 192]", arg320_1: "f32[192]", arg321_1: "f32[192]", arg322_1: "f32[192]", arg323_1: "f32[192]", arg324_1: "f32[768, 192]", arg325_1: "f32[768]", arg326_1: "f32[192, 768]", arg327_1: "f32[192]", arg328_1: "f32[192]", arg329_1: "f32[192]", arg330_1: "f32[192]", arg331_1: "f32[576, 192]", arg332_1: "f32[576]", arg333_1: "f32[4, 4]", arg334_1: "f32[4]", arg335_1: "f32[4, 4]", arg336_1: "f32[4]", arg337_1: "f32[192, 192]", arg338_1: "f32[192]", arg339_1: "f32[192]", arg340_1: "f32[192]", arg341_1: "f32[192]", arg342_1: "f32[768, 192]", arg343_1: "f32[768]", arg344_1: "f32[192, 768]", arg345_1: "f32[192]", arg346_1: "f32[192]", arg347_1: "f32[192]", arg348_1: "f32[192]", arg349_1: "f32[576, 192]", arg350_1: "f32[576]", arg351_1: "f32[4, 4]", arg352_1: "f32[4]", arg353_1: "f32[4, 4]", arg354_1: "f32[4]", arg355_1: "f32[192, 192]", arg356_1: "f32[192]", arg357_1: "f32[192]", arg358_1: "f32[192]", arg359_1: "f32[192]", arg360_1: "f32[768, 192]", arg361_1: "f32[768]", arg362_1: "f32[192, 768]", arg363_1: "f32[192]", arg364_1: "f32[192]", arg365_1: "f32[192]", arg366_1: "f32[192]", arg367_1: "f32[576, 192]", arg368_1: "f32[576]", arg369_1: "f32[4, 4]", arg370_1: "f32[4]", arg371_1: "f32[4, 4]", arg372_1: "f32[4]", arg373_1: "f32[192, 192]", arg374_1: "f32[192]", arg375_1: "f32[192]", arg376_1: "f32[192]", arg377_1: "f32[192]", arg378_1: "f32[768, 192]", arg379_1: "f32[768]", arg380_1: "f32[192, 768]", arg381_1: "f32[192]", arg382_1: "f32[192]", arg383_1: "f32[192]", arg384_1: "f32[192]", arg385_1: "f32[576, 192]", arg386_1: "f32[576]", arg387_1: "f32[4, 4]", arg388_1: "f32[4]", arg389_1: "f32[4, 4]", arg390_1: "f32[4]", arg391_1: "f32[192, 192]", arg392_1: "f32[192]", arg393_1: "f32[192]", arg394_1: "f32[192]", arg395_1: "f32[192]", arg396_1: "f32[768, 192]", arg397_1: "f32[768]", arg398_1: "f32[192, 768]", arg399_1: "f32[192]", arg400_1: "f32[192]", arg401_1: "f32[192]", arg402_1: "f32[192]", arg403_1: "f32[576, 192]", arg404_1: "f32[576]", arg405_1: "f32[4, 4]", arg406_1: "f32[4]", arg407_1: "f32[4, 4]", arg408_1: "f32[4]", arg409_1: "f32[192, 192]", arg410_1: "f32[192]", arg411_1: "f32[192]", arg412_1: "f32[192]", arg413_1: "f32[192]", arg414_1: "f32[768, 192]", arg415_1: "f32[768]", arg416_1: "f32[192, 768]", arg417_1: "f32[192]", arg418_1: "f32[192]", arg419_1: "f32[192]", arg420_1: "f32[192]", arg421_1: "f32[576, 192]", arg422_1: "f32[576]", arg423_1: "f32[4, 4]", arg424_1: "f32[4]", arg425_1: "f32[4, 4]", arg426_1: "f32[4]", arg427_1: "f32[192, 192]", arg428_1: "f32[192]", arg429_1: "f32[192]", arg430_1: "f32[192]", arg431_1: "f32[192]", arg432_1: "f32[768, 192]", arg433_1: "f32[768]", arg434_1: "f32[192, 768]", arg435_1: "f32[192]", arg436_1: "f32[1, 1, 192]", arg437_1: "f32[192]", arg438_1: "f32[192]", arg439_1: "f32[192]", arg440_1: "f32[192, 192]", arg441_1: "f32[192]", arg442_1: "f32[192, 192]", arg443_1: "f32[192]", arg444_1: "f32[192, 192]", arg445_1: "f32[192]", arg446_1: "f32[192, 192]", arg447_1: "f32[192]", arg448_1: "f32[192]", arg449_1: "f32[192]", arg450_1: "f32[192]", arg451_1: "f32[768, 192]", arg452_1: "f32[768]", arg453_1: "f32[192, 768]", arg454_1: "f32[192]", arg455_1: "f32[192]", arg456_1: "f32[192]", arg457_1: "f32[192]", arg458_1: "f32[192, 192]", arg459_1: "f32[192]", arg460_1: "f32[192, 192]", arg461_1: "f32[192]", arg462_1: "f32[192, 192]", arg463_1: "f32[192]", arg464_1: "f32[192, 192]", arg465_1: "f32[192]", arg466_1: "f32[192]", arg467_1: "f32[192]", arg468_1: "f32[192]", arg469_1: "f32[768, 192]", arg470_1: "f32[768]", arg471_1: "f32[192, 768]", arg472_1: "f32[192]", arg473_1: "f32[192]", arg474_1: "f32[192]", arg475_1: "f32[1000, 192]", arg476_1: "f32[1000]"):
        # File: /workspace/work/survey/deps/timm/layers/patch_embed.py:139 in forward, code: x = self.proj(x)
        convolution: "f32[1, 192, 14, 14]" = torch.ops.aten.convolution.default(arg0_1, arg1_1, arg2_1, [16, 16], [0, 0], [1, 1], False, [0, 0], 1);  arg0_1 = arg1_1 = arg2_1 = None

        # File: /workspace/work/survey/deps/timm/layers/patch_embed.py:141 in forward, code: x = x.flatten(2).transpose(1, 2)  # NCHW -> NLC
        view: "f32[1, 192, 196]" = torch.ops.aten.reshape.default(convolution, [1, 192, 196]);  convolution = None
        permute: "f32[1, 196, 192]" = torch.ops.aten.permute.default(view, [0, 2, 1]);  view = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:464 in forward_features, code: x = x + self.pos_embed
        add: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(permute, arg3_1);  permute = arg3_1 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        clone: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add, memory_format = torch.contiguous_format)
        var_mean = torch.ops.aten.var_mean.correction(clone, [2], correction = 0, keepdim = True)
        getitem: "f32[1, 196, 1]" = var_mean[0]
        getitem_1: "f32[1, 196, 1]" = var_mean[1];  var_mean = None
        sub: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone, getitem_1);  clone = getitem_1 = None
        add_1: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem, 1e-06);  getitem = None
        rsqrt: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_1);  add_1 = None
        mul: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = rsqrt = None
        mul_1: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul, arg5_1);  mul = arg5_1 = None
        add_2: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_1, arg6_1);  mul_1 = arg6_1 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:167 in forward, code: qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        view_1: "f32[196, 192]" = torch.ops.aten.reshape.default(add_2, [196, 192]);  add_2 = None
        permute_1: "f32[192, 576]" = torch.ops.aten.permute.default(arg7_1, [1, 0]);  arg7_1 = None
        addmm: "f32[196, 576]" = torch.ops.aten.addmm.default(arg8_1, view_1, permute_1);  arg8_1 = view_1 = permute_1 = None
        view_2: "f32[1, 196, 576]" = torch.ops.aten.reshape.default(addmm, [1, 196, 576]);  addmm = None
        view_3: "f32[1, 196, 3, 4, 48]" = torch.ops.aten.reshape.default(view_2, [1, 196, 3, 4, 48]);  view_2 = None
        permute_2: "f32[3, 1, 4, 196, 48]" = torch.ops.aten.permute.default(view_3, [2, 0, 3, 1, 4]);  view_3 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_2, 0, 0)
        mul_2: "f32[1, 4, 196, 48]" = torch.ops.aten.mul.Tensor(select, 0.14433756729740643);  select = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        expand: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(mul_2, [1, 4, 196, 48]);  mul_2 = None
        view_4: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand, [4, 196, 48]);  expand = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_1: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_2, 0, 1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        permute_3: "f32[1, 4, 48, 196]" = torch.ops.aten.permute.default(select_1, [0, 1, 3, 2]);  select_1 = None
        expand_1: "f32[1, 4, 48, 196]" = torch.ops.aten.expand.default(permute_3, [1, 4, 48, 196]);  permute_3 = None
        view_5: "f32[4, 48, 196]" = torch.ops.aten.reshape.default(expand_1, [4, 48, 196]);  expand_1 = None
        bmm: "f32[4, 196, 196]" = torch.ops.aten.bmm.default(view_4, view_5);  view_4 = view_5 = None
        view_6: "f32[1, 4, 196, 196]" = torch.ops.aten.reshape.default(bmm, [1, 4, 196, 196]);  bmm = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_4: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(view_6, [0, 2, 3, 1]);  view_6 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_7: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_4, [38416, 4]);  permute_4 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_5: "f32[4, 4]" = torch.ops.aten.permute.default(arg9_1, [1, 0]);  arg9_1 = None
        mm: "f32[38416, 4]" = torch.ops.aten.mm.default(view_7, permute_5);  view_7 = permute_5 = None
        add_3: "f32[38416, 4]" = torch.ops.aten.add.Tensor(mm, arg10_1);  mm = arg10_1 = None
        view_8: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(add_3, [1, 196, 196, 4]);  add_3 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_6: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_8, [0, 3, 1, 2]);  view_8 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        clone_1: "f32[1, 4, 196, 196]" = torch.ops.aten.clone.default(permute_6, memory_format = torch.contiguous_format);  permute_6 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_23 = torch.ops.prims.prepare_softmax_online.default(clone_1, -1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        getitem_160: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_23[0]
        getitem_161: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_23[1];  prepare_softmax_online_default_23 = None
        sub_tensor_23: "f32[1, 4, 196, 196]" = torch.ops.aten.sub.Tensor(clone_1, getitem_160);  clone_1 = getitem_160 = None
        exp_default_23: "f32[1, 4, 196, 196]" = torch.ops.aten.exp.default(sub_tensor_23);  sub_tensor_23 = None
        div: "f32[1, 4, 196, 196]" = torch.ops.aten.div.Tensor(exp_default_23, getitem_161);  exp_default_23 = getitem_161 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_7: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(div, [0, 2, 3, 1]);  div = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_9: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_7, [38416, 4]);  permute_7 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_8: "f32[4, 4]" = torch.ops.aten.permute.default(arg11_1, [1, 0]);  arg11_1 = None
        addmm_default_23: "f32[38416, 4]" = torch.ops.aten.addmm.default(arg12_1, view_9, permute_8);  arg12_1 = view_9 = permute_8 = None
        view_10: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(addmm_default_23, [1, 196, 196, 4]);  addmm_default_23 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_9: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_10, [0, 3, 1, 2]);  view_10 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_2: "f32[1, 4, 196, 196]" = torch.ops.aten.expand.default(permute_9, [1, 4, 196, 196]);  permute_9 = None
        view_11: "f32[4, 196, 196]" = torch.ops.aten.reshape.default(expand_2, [4, 196, 196]);  expand_2 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_2: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_2, 0, 2);  permute_2 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_3: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(select_2, [1, 4, 196, 48]);  select_2 = None
        view_12: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_3, [4, 196, 48]);  expand_3 = None
        bmm_1: "f32[4, 196, 48]" = torch.ops.aten.bmm.default(view_11, view_12);  view_11 = view_12 = None
        view_13: "f32[1, 4, 196, 48]" = torch.ops.aten.reshape.default(bmm_1, [1, 4, 196, 48]);  bmm_1 = None
        permute_10: "f32[1, 196, 4, 48]" = torch.ops.aten.permute.default(view_13, [0, 2, 1, 3]);  view_13 = None
        clone_2: "f32[1, 196, 4, 48]" = torch.ops.aten.clone.default(permute_10, memory_format = torch.contiguous_format);  permute_10 = None
        view_14: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(clone_2, [1, 196, 192]);  clone_2 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:180 in forward, code: x = self.proj(x)
        view_15: "f32[196, 192]" = torch.ops.aten.reshape.default(view_14, [196, 192]);  view_14 = None
        permute_11: "f32[192, 192]" = torch.ops.aten.permute.default(arg13_1, [1, 0]);  arg13_1 = None
        mm_default_77: "f32[196, 192]" = torch.ops.aten.mm.default(view_15, permute_11);  view_15 = permute_11 = None
        add_tensor_77: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg14_1, mm_default_77);  arg14_1 = mm_default_77 = None
        view_16: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_77, [1, 196, 192]);  add_tensor_77 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        mul_3: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg4_1, view_16);  arg4_1 = view_16 = None
        add_5: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add, mul_3);  add = mul_3 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        clone_3: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_5, memory_format = torch.contiguous_format)
        var_mean_1 = torch.ops.aten.var_mean.correction(clone_3, [2], correction = 0, keepdim = True)
        getitem_2: "f32[1, 196, 1]" = var_mean_1[0]
        getitem_3: "f32[1, 196, 1]" = var_mean_1[1];  var_mean_1 = None
        sub_2: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_3, getitem_3);  clone_3 = getitem_3 = None
        add_6: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_2, 1e-06);  getitem_2 = None
        rsqrt_1: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_6);  add_6 = None
        mul_4: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_2, rsqrt_1);  sub_2 = rsqrt_1 = None
        mul_5: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_4, arg16_1);  mul_4 = arg16_1 = None
        add_7: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_5, arg17_1);  mul_5 = arg17_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_17: "f32[196, 192]" = torch.ops.aten.reshape.default(add_7, [196, 192]);  add_7 = None
        permute_12: "f32[192, 768]" = torch.ops.aten.permute.default(arg18_1, [1, 0]);  arg18_1 = None
        mm_default_76: "f32[196, 768]" = torch.ops.aten.mm.default(view_17, permute_12);  view_17 = permute_12 = None
        add_tensor_76: "f32[196, 768]" = torch.ops.aten.add.Tensor(arg19_1, mm_default_76);  arg19_1 = mm_default_76 = None
        view_18: "f32[1, 196, 768]" = torch.ops.aten.reshape.default(add_tensor_76, [1, 196, 768]);  add_tensor_76 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        mul_6: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_18, 0.5)
        mul_7: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_18, 0.7071067811865476);  view_18 = None
        erf: "f32[1, 196, 768]" = torch.ops.aten.erf.default(mul_7);  mul_7 = None
        add_8: "f32[1, 196, 768]" = torch.ops.aten.add.Tensor(erf, 1);  erf = None
        mul_8: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(mul_6, add_8);  mul_6 = add_8 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_19: "f32[196, 768]" = torch.ops.aten.reshape.default(mul_8, [196, 768]);  mul_8 = None
        permute_13: "f32[768, 192]" = torch.ops.aten.permute.default(arg20_1, [1, 0]);  arg20_1 = None
        mm_default_75: "f32[196, 192]" = torch.ops.aten.mm.default(view_19, permute_13);  view_19 = permute_13 = None
        add_tensor_75: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg21_1, mm_default_75);  arg21_1 = mm_default_75 = None
        view_20: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_75, [1, 196, 192]);  add_tensor_75 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        mul_9: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg15_1, view_20);  arg15_1 = view_20 = None
        add_9: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_5, mul_9);  add_5 = mul_9 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        clone_4: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_9, memory_format = torch.contiguous_format)
        var_mean_2 = torch.ops.aten.var_mean.correction(clone_4, [2], correction = 0, keepdim = True)
        getitem_4: "f32[1, 196, 1]" = var_mean_2[0]
        getitem_5: "f32[1, 196, 1]" = var_mean_2[1];  var_mean_2 = None
        sub_3: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_4, getitem_5);  clone_4 = getitem_5 = None
        add_10: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_4, 1e-06);  getitem_4 = None
        rsqrt_2: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_10);  add_10 = None
        mul_10: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_3, rsqrt_2);  sub_3 = rsqrt_2 = None
        mul_11: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_10, arg23_1);  mul_10 = arg23_1 = None
        add_11: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_11, arg24_1);  mul_11 = arg24_1 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:167 in forward, code: qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        view_21: "f32[196, 192]" = torch.ops.aten.reshape.default(add_11, [196, 192]);  add_11 = None
        permute_14: "f32[192, 576]" = torch.ops.aten.permute.default(arg25_1, [1, 0]);  arg25_1 = None
        addmm_4: "f32[196, 576]" = torch.ops.aten.addmm.default(arg26_1, view_21, permute_14);  arg26_1 = view_21 = permute_14 = None
        view_22: "f32[1, 196, 576]" = torch.ops.aten.reshape.default(addmm_4, [1, 196, 576]);  addmm_4 = None
        view_23: "f32[1, 196, 3, 4, 48]" = torch.ops.aten.reshape.default(view_22, [1, 196, 3, 4, 48]);  view_22 = None
        permute_15: "f32[3, 1, 4, 196, 48]" = torch.ops.aten.permute.default(view_23, [2, 0, 3, 1, 4]);  view_23 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_3: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_15, 0, 0)
        mul_12: "f32[1, 4, 196, 48]" = torch.ops.aten.mul.Tensor(select_3, 0.14433756729740643);  select_3 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        expand_4: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(mul_12, [1, 4, 196, 48]);  mul_12 = None
        view_24: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_4, [4, 196, 48]);  expand_4 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_4: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_15, 0, 1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        permute_16: "f32[1, 4, 48, 196]" = torch.ops.aten.permute.default(select_4, [0, 1, 3, 2]);  select_4 = None
        expand_5: "f32[1, 4, 48, 196]" = torch.ops.aten.expand.default(permute_16, [1, 4, 48, 196]);  permute_16 = None
        view_25: "f32[4, 48, 196]" = torch.ops.aten.reshape.default(expand_5, [4, 48, 196]);  expand_5 = None
        bmm_2: "f32[4, 196, 196]" = torch.ops.aten.bmm.default(view_24, view_25);  view_24 = view_25 = None
        view_26: "f32[1, 4, 196, 196]" = torch.ops.aten.reshape.default(bmm_2, [1, 4, 196, 196]);  bmm_2 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_17: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(view_26, [0, 2, 3, 1]);  view_26 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_27: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_17, [38416, 4]);  permute_17 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_18: "f32[4, 4]" = torch.ops.aten.permute.default(arg27_1, [1, 0]);  arg27_1 = None
        mm_2: "f32[38416, 4]" = torch.ops.aten.mm.default(view_27, permute_18);  view_27 = permute_18 = None
        add_12: "f32[38416, 4]" = torch.ops.aten.add.Tensor(mm_2, arg28_1);  mm_2 = arg28_1 = None
        view_28: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(add_12, [1, 196, 196, 4]);  add_12 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_19: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_28, [0, 3, 1, 2]);  view_28 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        clone_5: "f32[1, 4, 196, 196]" = torch.ops.aten.clone.default(permute_19, memory_format = torch.contiguous_format);  permute_19 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_22 = torch.ops.prims.prepare_softmax_online.default(clone_5, -1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        getitem_158: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_22[0]
        getitem_159: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_22[1];  prepare_softmax_online_default_22 = None
        sub_tensor_22: "f32[1, 4, 196, 196]" = torch.ops.aten.sub.Tensor(clone_5, getitem_158);  clone_5 = getitem_158 = None
        exp_default_22: "f32[1, 4, 196, 196]" = torch.ops.aten.exp.default(sub_tensor_22);  sub_tensor_22 = None
        div_1: "f32[1, 4, 196, 196]" = torch.ops.aten.div.Tensor(exp_default_22, getitem_159);  exp_default_22 = getitem_159 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_20: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(div_1, [0, 2, 3, 1]);  div_1 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_29: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_20, [38416, 4]);  permute_20 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_21: "f32[4, 4]" = torch.ops.aten.permute.default(arg29_1, [1, 0]);  arg29_1 = None
        addmm_default_22: "f32[38416, 4]" = torch.ops.aten.addmm.default(arg30_1, view_29, permute_21);  arg30_1 = view_29 = permute_21 = None
        view_30: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(addmm_default_22, [1, 196, 196, 4]);  addmm_default_22 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_22: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_30, [0, 3, 1, 2]);  view_30 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_6: "f32[1, 4, 196, 196]" = torch.ops.aten.expand.default(permute_22, [1, 4, 196, 196]);  permute_22 = None
        view_31: "f32[4, 196, 196]" = torch.ops.aten.reshape.default(expand_6, [4, 196, 196]);  expand_6 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_5: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_15, 0, 2);  permute_15 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_7: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(select_5, [1, 4, 196, 48]);  select_5 = None
        view_32: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_7, [4, 196, 48]);  expand_7 = None
        bmm_3: "f32[4, 196, 48]" = torch.ops.aten.bmm.default(view_31, view_32);  view_31 = view_32 = None
        view_33: "f32[1, 4, 196, 48]" = torch.ops.aten.reshape.default(bmm_3, [1, 4, 196, 48]);  bmm_3 = None
        permute_23: "f32[1, 196, 4, 48]" = torch.ops.aten.permute.default(view_33, [0, 2, 1, 3]);  view_33 = None
        clone_6: "f32[1, 196, 4, 48]" = torch.ops.aten.clone.default(permute_23, memory_format = torch.contiguous_format);  permute_23 = None
        view_34: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(clone_6, [1, 196, 192]);  clone_6 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:180 in forward, code: x = self.proj(x)
        view_35: "f32[196, 192]" = torch.ops.aten.reshape.default(view_34, [196, 192]);  view_34 = None
        permute_24: "f32[192, 192]" = torch.ops.aten.permute.default(arg31_1, [1, 0]);  arg31_1 = None
        mm_default_74: "f32[196, 192]" = torch.ops.aten.mm.default(view_35, permute_24);  view_35 = permute_24 = None
        add_tensor_74: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg32_1, mm_default_74);  arg32_1 = mm_default_74 = None
        view_36: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_74, [1, 196, 192]);  add_tensor_74 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        mul_13: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg22_1, view_36);  arg22_1 = view_36 = None
        add_14: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_9, mul_13);  add_9 = mul_13 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        clone_7: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_14, memory_format = torch.contiguous_format)
        var_mean_3 = torch.ops.aten.var_mean.correction(clone_7, [2], correction = 0, keepdim = True)
        getitem_6: "f32[1, 196, 1]" = var_mean_3[0]
        getitem_7: "f32[1, 196, 1]" = var_mean_3[1];  var_mean_3 = None
        sub_5: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_7, getitem_7);  clone_7 = getitem_7 = None
        add_15: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_6, 1e-06);  getitem_6 = None
        rsqrt_3: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_15);  add_15 = None
        mul_14: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_5, rsqrt_3);  sub_5 = rsqrt_3 = None
        mul_15: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_14, arg34_1);  mul_14 = arg34_1 = None
        add_16: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_15, arg35_1);  mul_15 = arg35_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_37: "f32[196, 192]" = torch.ops.aten.reshape.default(add_16, [196, 192]);  add_16 = None
        permute_25: "f32[192, 768]" = torch.ops.aten.permute.default(arg36_1, [1, 0]);  arg36_1 = None
        mm_default_73: "f32[196, 768]" = torch.ops.aten.mm.default(view_37, permute_25);  view_37 = permute_25 = None
        add_tensor_73: "f32[196, 768]" = torch.ops.aten.add.Tensor(arg37_1, mm_default_73);  arg37_1 = mm_default_73 = None
        view_38: "f32[1, 196, 768]" = torch.ops.aten.reshape.default(add_tensor_73, [1, 196, 768]);  add_tensor_73 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        mul_16: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_38, 0.5)
        mul_17: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_38, 0.7071067811865476);  view_38 = None
        erf_1: "f32[1, 196, 768]" = torch.ops.aten.erf.default(mul_17);  mul_17 = None
        add_17: "f32[1, 196, 768]" = torch.ops.aten.add.Tensor(erf_1, 1);  erf_1 = None
        mul_18: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(mul_16, add_17);  mul_16 = add_17 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_39: "f32[196, 768]" = torch.ops.aten.reshape.default(mul_18, [196, 768]);  mul_18 = None
        permute_26: "f32[768, 192]" = torch.ops.aten.permute.default(arg38_1, [1, 0]);  arg38_1 = None
        mm_default_72: "f32[196, 192]" = torch.ops.aten.mm.default(view_39, permute_26);  view_39 = permute_26 = None
        add_tensor_72: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg39_1, mm_default_72);  arg39_1 = mm_default_72 = None
        view_40: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_72, [1, 196, 192]);  add_tensor_72 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        mul_19: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg33_1, view_40);  arg33_1 = view_40 = None
        add_18: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_14, mul_19);  add_14 = mul_19 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        clone_8: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_18, memory_format = torch.contiguous_format)
        var_mean_4 = torch.ops.aten.var_mean.correction(clone_8, [2], correction = 0, keepdim = True)
        getitem_8: "f32[1, 196, 1]" = var_mean_4[0]
        getitem_9: "f32[1, 196, 1]" = var_mean_4[1];  var_mean_4 = None
        sub_6: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_8, getitem_9);  clone_8 = getitem_9 = None
        add_19: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_8, 1e-06);  getitem_8 = None
        rsqrt_4: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_19);  add_19 = None
        mul_20: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_6, rsqrt_4);  sub_6 = rsqrt_4 = None
        mul_21: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_20, arg41_1);  mul_20 = arg41_1 = None
        add_20: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_21, arg42_1);  mul_21 = arg42_1 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:167 in forward, code: qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        view_41: "f32[196, 192]" = torch.ops.aten.reshape.default(add_20, [196, 192]);  add_20 = None
        permute_27: "f32[192, 576]" = torch.ops.aten.permute.default(arg43_1, [1, 0]);  arg43_1 = None
        addmm_8: "f32[196, 576]" = torch.ops.aten.addmm.default(arg44_1, view_41, permute_27);  arg44_1 = view_41 = permute_27 = None
        view_42: "f32[1, 196, 576]" = torch.ops.aten.reshape.default(addmm_8, [1, 196, 576]);  addmm_8 = None
        view_43: "f32[1, 196, 3, 4, 48]" = torch.ops.aten.reshape.default(view_42, [1, 196, 3, 4, 48]);  view_42 = None
        permute_28: "f32[3, 1, 4, 196, 48]" = torch.ops.aten.permute.default(view_43, [2, 0, 3, 1, 4]);  view_43 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_6: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_28, 0, 0)
        mul_22: "f32[1, 4, 196, 48]" = torch.ops.aten.mul.Tensor(select_6, 0.14433756729740643);  select_6 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        expand_8: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(mul_22, [1, 4, 196, 48]);  mul_22 = None
        view_44: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_8, [4, 196, 48]);  expand_8 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_7: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_28, 0, 1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        permute_29: "f32[1, 4, 48, 196]" = torch.ops.aten.permute.default(select_7, [0, 1, 3, 2]);  select_7 = None
        expand_9: "f32[1, 4, 48, 196]" = torch.ops.aten.expand.default(permute_29, [1, 4, 48, 196]);  permute_29 = None
        view_45: "f32[4, 48, 196]" = torch.ops.aten.reshape.default(expand_9, [4, 48, 196]);  expand_9 = None
        bmm_4: "f32[4, 196, 196]" = torch.ops.aten.bmm.default(view_44, view_45);  view_44 = view_45 = None
        view_46: "f32[1, 4, 196, 196]" = torch.ops.aten.reshape.default(bmm_4, [1, 4, 196, 196]);  bmm_4 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_30: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(view_46, [0, 2, 3, 1]);  view_46 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_47: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_30, [38416, 4]);  permute_30 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_31: "f32[4, 4]" = torch.ops.aten.permute.default(arg45_1, [1, 0]);  arg45_1 = None
        mm_4: "f32[38416, 4]" = torch.ops.aten.mm.default(view_47, permute_31);  view_47 = permute_31 = None
        add_21: "f32[38416, 4]" = torch.ops.aten.add.Tensor(mm_4, arg46_1);  mm_4 = arg46_1 = None
        view_48: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(add_21, [1, 196, 196, 4]);  add_21 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_32: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_48, [0, 3, 1, 2]);  view_48 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        clone_9: "f32[1, 4, 196, 196]" = torch.ops.aten.clone.default(permute_32, memory_format = torch.contiguous_format);  permute_32 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_21 = torch.ops.prims.prepare_softmax_online.default(clone_9, -1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        getitem_156: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_21[0]
        getitem_157: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_21[1];  prepare_softmax_online_default_21 = None
        sub_tensor_21: "f32[1, 4, 196, 196]" = torch.ops.aten.sub.Tensor(clone_9, getitem_156);  clone_9 = getitem_156 = None
        exp_default_21: "f32[1, 4, 196, 196]" = torch.ops.aten.exp.default(sub_tensor_21);  sub_tensor_21 = None
        div_2: "f32[1, 4, 196, 196]" = torch.ops.aten.div.Tensor(exp_default_21, getitem_157);  exp_default_21 = getitem_157 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_33: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(div_2, [0, 2, 3, 1]);  div_2 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_49: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_33, [38416, 4]);  permute_33 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_34: "f32[4, 4]" = torch.ops.aten.permute.default(arg47_1, [1, 0]);  arg47_1 = None
        addmm_default_21: "f32[38416, 4]" = torch.ops.aten.addmm.default(arg48_1, view_49, permute_34);  arg48_1 = view_49 = permute_34 = None
        view_50: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(addmm_default_21, [1, 196, 196, 4]);  addmm_default_21 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_35: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_50, [0, 3, 1, 2]);  view_50 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_10: "f32[1, 4, 196, 196]" = torch.ops.aten.expand.default(permute_35, [1, 4, 196, 196]);  permute_35 = None
        view_51: "f32[4, 196, 196]" = torch.ops.aten.reshape.default(expand_10, [4, 196, 196]);  expand_10 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_8: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_28, 0, 2);  permute_28 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_11: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(select_8, [1, 4, 196, 48]);  select_8 = None
        view_52: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_11, [4, 196, 48]);  expand_11 = None
        bmm_5: "f32[4, 196, 48]" = torch.ops.aten.bmm.default(view_51, view_52);  view_51 = view_52 = None
        view_53: "f32[1, 4, 196, 48]" = torch.ops.aten.reshape.default(bmm_5, [1, 4, 196, 48]);  bmm_5 = None
        permute_36: "f32[1, 196, 4, 48]" = torch.ops.aten.permute.default(view_53, [0, 2, 1, 3]);  view_53 = None
        clone_10: "f32[1, 196, 4, 48]" = torch.ops.aten.clone.default(permute_36, memory_format = torch.contiguous_format);  permute_36 = None
        view_54: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(clone_10, [1, 196, 192]);  clone_10 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:180 in forward, code: x = self.proj(x)
        view_55: "f32[196, 192]" = torch.ops.aten.reshape.default(view_54, [196, 192]);  view_54 = None
        permute_37: "f32[192, 192]" = torch.ops.aten.permute.default(arg49_1, [1, 0]);  arg49_1 = None
        mm_default_71: "f32[196, 192]" = torch.ops.aten.mm.default(view_55, permute_37);  view_55 = permute_37 = None
        add_tensor_71: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg50_1, mm_default_71);  arg50_1 = mm_default_71 = None
        view_56: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_71, [1, 196, 192]);  add_tensor_71 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        mul_23: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg40_1, view_56);  arg40_1 = view_56 = None
        add_23: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_18, mul_23);  add_18 = mul_23 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        clone_11: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_23, memory_format = torch.contiguous_format)
        var_mean_5 = torch.ops.aten.var_mean.correction(clone_11, [2], correction = 0, keepdim = True)
        getitem_10: "f32[1, 196, 1]" = var_mean_5[0]
        getitem_11: "f32[1, 196, 1]" = var_mean_5[1];  var_mean_5 = None
        sub_8: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_11, getitem_11);  clone_11 = getitem_11 = None
        add_24: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_10, 1e-06);  getitem_10 = None
        rsqrt_5: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_24);  add_24 = None
        mul_24: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_8, rsqrt_5);  sub_8 = rsqrt_5 = None
        mul_25: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_24, arg52_1);  mul_24 = arg52_1 = None
        add_25: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_25, arg53_1);  mul_25 = arg53_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_57: "f32[196, 192]" = torch.ops.aten.reshape.default(add_25, [196, 192]);  add_25 = None
        permute_38: "f32[192, 768]" = torch.ops.aten.permute.default(arg54_1, [1, 0]);  arg54_1 = None
        mm_default_70: "f32[196, 768]" = torch.ops.aten.mm.default(view_57, permute_38);  view_57 = permute_38 = None
        add_tensor_70: "f32[196, 768]" = torch.ops.aten.add.Tensor(arg55_1, mm_default_70);  arg55_1 = mm_default_70 = None
        view_58: "f32[1, 196, 768]" = torch.ops.aten.reshape.default(add_tensor_70, [1, 196, 768]);  add_tensor_70 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        mul_26: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_58, 0.5)
        mul_27: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_58, 0.7071067811865476);  view_58 = None
        erf_2: "f32[1, 196, 768]" = torch.ops.aten.erf.default(mul_27);  mul_27 = None
        add_26: "f32[1, 196, 768]" = torch.ops.aten.add.Tensor(erf_2, 1);  erf_2 = None
        mul_28: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(mul_26, add_26);  mul_26 = add_26 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_59: "f32[196, 768]" = torch.ops.aten.reshape.default(mul_28, [196, 768]);  mul_28 = None
        permute_39: "f32[768, 192]" = torch.ops.aten.permute.default(arg56_1, [1, 0]);  arg56_1 = None
        mm_default_69: "f32[196, 192]" = torch.ops.aten.mm.default(view_59, permute_39);  view_59 = permute_39 = None
        add_tensor_69: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg57_1, mm_default_69);  arg57_1 = mm_default_69 = None
        view_60: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_69, [1, 196, 192]);  add_tensor_69 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        mul_29: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg51_1, view_60);  arg51_1 = view_60 = None
        add_27: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_23, mul_29);  add_23 = mul_29 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        clone_12: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_27, memory_format = torch.contiguous_format)
        var_mean_6 = torch.ops.aten.var_mean.correction(clone_12, [2], correction = 0, keepdim = True)
        getitem_12: "f32[1, 196, 1]" = var_mean_6[0]
        getitem_13: "f32[1, 196, 1]" = var_mean_6[1];  var_mean_6 = None
        sub_9: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_12, getitem_13);  clone_12 = getitem_13 = None
        add_28: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_12, 1e-06);  getitem_12 = None
        rsqrt_6: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_28);  add_28 = None
        mul_30: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_9, rsqrt_6);  sub_9 = rsqrt_6 = None
        mul_31: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_30, arg59_1);  mul_30 = arg59_1 = None
        add_29: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_31, arg60_1);  mul_31 = arg60_1 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:167 in forward, code: qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        view_61: "f32[196, 192]" = torch.ops.aten.reshape.default(add_29, [196, 192]);  add_29 = None
        permute_40: "f32[192, 576]" = torch.ops.aten.permute.default(arg61_1, [1, 0]);  arg61_1 = None
        addmm_12: "f32[196, 576]" = torch.ops.aten.addmm.default(arg62_1, view_61, permute_40);  arg62_1 = view_61 = permute_40 = None
        view_62: "f32[1, 196, 576]" = torch.ops.aten.reshape.default(addmm_12, [1, 196, 576]);  addmm_12 = None
        view_63: "f32[1, 196, 3, 4, 48]" = torch.ops.aten.reshape.default(view_62, [1, 196, 3, 4, 48]);  view_62 = None
        permute_41: "f32[3, 1, 4, 196, 48]" = torch.ops.aten.permute.default(view_63, [2, 0, 3, 1, 4]);  view_63 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_9: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_41, 0, 0)
        mul_32: "f32[1, 4, 196, 48]" = torch.ops.aten.mul.Tensor(select_9, 0.14433756729740643);  select_9 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        expand_12: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(mul_32, [1, 4, 196, 48]);  mul_32 = None
        view_64: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_12, [4, 196, 48]);  expand_12 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_10: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_41, 0, 1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        permute_42: "f32[1, 4, 48, 196]" = torch.ops.aten.permute.default(select_10, [0, 1, 3, 2]);  select_10 = None
        expand_13: "f32[1, 4, 48, 196]" = torch.ops.aten.expand.default(permute_42, [1, 4, 48, 196]);  permute_42 = None
        view_65: "f32[4, 48, 196]" = torch.ops.aten.reshape.default(expand_13, [4, 48, 196]);  expand_13 = None
        bmm_6: "f32[4, 196, 196]" = torch.ops.aten.bmm.default(view_64, view_65);  view_64 = view_65 = None
        view_66: "f32[1, 4, 196, 196]" = torch.ops.aten.reshape.default(bmm_6, [1, 4, 196, 196]);  bmm_6 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_43: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(view_66, [0, 2, 3, 1]);  view_66 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_67: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_43, [38416, 4]);  permute_43 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_44: "f32[4, 4]" = torch.ops.aten.permute.default(arg63_1, [1, 0]);  arg63_1 = None
        mm_6: "f32[38416, 4]" = torch.ops.aten.mm.default(view_67, permute_44);  view_67 = permute_44 = None
        add_30: "f32[38416, 4]" = torch.ops.aten.add.Tensor(mm_6, arg64_1);  mm_6 = arg64_1 = None
        view_68: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(add_30, [1, 196, 196, 4]);  add_30 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_45: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_68, [0, 3, 1, 2]);  view_68 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        clone_13: "f32[1, 4, 196, 196]" = torch.ops.aten.clone.default(permute_45, memory_format = torch.contiguous_format);  permute_45 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_20 = torch.ops.prims.prepare_softmax_online.default(clone_13, -1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        getitem_154: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_20[0]
        getitem_155: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_20[1];  prepare_softmax_online_default_20 = None
        sub_tensor_20: "f32[1, 4, 196, 196]" = torch.ops.aten.sub.Tensor(clone_13, getitem_154);  clone_13 = getitem_154 = None
        exp_default_20: "f32[1, 4, 196, 196]" = torch.ops.aten.exp.default(sub_tensor_20);  sub_tensor_20 = None
        div_3: "f32[1, 4, 196, 196]" = torch.ops.aten.div.Tensor(exp_default_20, getitem_155);  exp_default_20 = getitem_155 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_46: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(div_3, [0, 2, 3, 1]);  div_3 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_69: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_46, [38416, 4]);  permute_46 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_47: "f32[4, 4]" = torch.ops.aten.permute.default(arg65_1, [1, 0]);  arg65_1 = None
        addmm_default_20: "f32[38416, 4]" = torch.ops.aten.addmm.default(arg66_1, view_69, permute_47);  arg66_1 = view_69 = permute_47 = None
        view_70: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(addmm_default_20, [1, 196, 196, 4]);  addmm_default_20 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_48: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_70, [0, 3, 1, 2]);  view_70 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_14: "f32[1, 4, 196, 196]" = torch.ops.aten.expand.default(permute_48, [1, 4, 196, 196]);  permute_48 = None
        view_71: "f32[4, 196, 196]" = torch.ops.aten.reshape.default(expand_14, [4, 196, 196]);  expand_14 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_11: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_41, 0, 2);  permute_41 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_15: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(select_11, [1, 4, 196, 48]);  select_11 = None
        view_72: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_15, [4, 196, 48]);  expand_15 = None
        bmm_7: "f32[4, 196, 48]" = torch.ops.aten.bmm.default(view_71, view_72);  view_71 = view_72 = None
        view_73: "f32[1, 4, 196, 48]" = torch.ops.aten.reshape.default(bmm_7, [1, 4, 196, 48]);  bmm_7 = None
        permute_49: "f32[1, 196, 4, 48]" = torch.ops.aten.permute.default(view_73, [0, 2, 1, 3]);  view_73 = None
        clone_14: "f32[1, 196, 4, 48]" = torch.ops.aten.clone.default(permute_49, memory_format = torch.contiguous_format);  permute_49 = None
        view_74: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(clone_14, [1, 196, 192]);  clone_14 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:180 in forward, code: x = self.proj(x)
        view_75: "f32[196, 192]" = torch.ops.aten.reshape.default(view_74, [196, 192]);  view_74 = None
        permute_50: "f32[192, 192]" = torch.ops.aten.permute.default(arg67_1, [1, 0]);  arg67_1 = None
        mm_default_68: "f32[196, 192]" = torch.ops.aten.mm.default(view_75, permute_50);  view_75 = permute_50 = None
        add_tensor_68: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg68_1, mm_default_68);  arg68_1 = mm_default_68 = None
        view_76: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_68, [1, 196, 192]);  add_tensor_68 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        mul_33: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg58_1, view_76);  arg58_1 = view_76 = None
        add_32: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_27, mul_33);  add_27 = mul_33 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        clone_15: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_32, memory_format = torch.contiguous_format)
        var_mean_7 = torch.ops.aten.var_mean.correction(clone_15, [2], correction = 0, keepdim = True)
        getitem_14: "f32[1, 196, 1]" = var_mean_7[0]
        getitem_15: "f32[1, 196, 1]" = var_mean_7[1];  var_mean_7 = None
        sub_11: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_15, getitem_15);  clone_15 = getitem_15 = None
        add_33: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_14, 1e-06);  getitem_14 = None
        rsqrt_7: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_33);  add_33 = None
        mul_34: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_11, rsqrt_7);  sub_11 = rsqrt_7 = None
        mul_35: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_34, arg70_1);  mul_34 = arg70_1 = None
        add_34: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_35, arg71_1);  mul_35 = arg71_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_77: "f32[196, 192]" = torch.ops.aten.reshape.default(add_34, [196, 192]);  add_34 = None
        permute_51: "f32[192, 768]" = torch.ops.aten.permute.default(arg72_1, [1, 0]);  arg72_1 = None
        mm_default_67: "f32[196, 768]" = torch.ops.aten.mm.default(view_77, permute_51);  view_77 = permute_51 = None
        add_tensor_67: "f32[196, 768]" = torch.ops.aten.add.Tensor(arg73_1, mm_default_67);  arg73_1 = mm_default_67 = None
        view_78: "f32[1, 196, 768]" = torch.ops.aten.reshape.default(add_tensor_67, [1, 196, 768]);  add_tensor_67 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        mul_36: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_78, 0.5)
        mul_37: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_78, 0.7071067811865476);  view_78 = None
        erf_3: "f32[1, 196, 768]" = torch.ops.aten.erf.default(mul_37);  mul_37 = None
        add_35: "f32[1, 196, 768]" = torch.ops.aten.add.Tensor(erf_3, 1);  erf_3 = None
        mul_38: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(mul_36, add_35);  mul_36 = add_35 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_79: "f32[196, 768]" = torch.ops.aten.reshape.default(mul_38, [196, 768]);  mul_38 = None
        permute_52: "f32[768, 192]" = torch.ops.aten.permute.default(arg74_1, [1, 0]);  arg74_1 = None
        mm_default_66: "f32[196, 192]" = torch.ops.aten.mm.default(view_79, permute_52);  view_79 = permute_52 = None
        add_tensor_66: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg75_1, mm_default_66);  arg75_1 = mm_default_66 = None
        view_80: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_66, [1, 196, 192]);  add_tensor_66 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        mul_39: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg69_1, view_80);  arg69_1 = view_80 = None
        add_36: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_32, mul_39);  add_32 = mul_39 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        clone_16: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_36, memory_format = torch.contiguous_format)
        var_mean_8 = torch.ops.aten.var_mean.correction(clone_16, [2], correction = 0, keepdim = True)
        getitem_16: "f32[1, 196, 1]" = var_mean_8[0]
        getitem_17: "f32[1, 196, 1]" = var_mean_8[1];  var_mean_8 = None
        sub_12: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_16, getitem_17);  clone_16 = getitem_17 = None
        add_37: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_16, 1e-06);  getitem_16 = None
        rsqrt_8: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_37);  add_37 = None
        mul_40: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_12, rsqrt_8);  sub_12 = rsqrt_8 = None
        mul_41: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_40, arg77_1);  mul_40 = arg77_1 = None
        add_38: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_41, arg78_1);  mul_41 = arg78_1 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:167 in forward, code: qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        view_81: "f32[196, 192]" = torch.ops.aten.reshape.default(add_38, [196, 192]);  add_38 = None
        permute_53: "f32[192, 576]" = torch.ops.aten.permute.default(arg79_1, [1, 0]);  arg79_1 = None
        addmm_16: "f32[196, 576]" = torch.ops.aten.addmm.default(arg80_1, view_81, permute_53);  arg80_1 = view_81 = permute_53 = None
        view_82: "f32[1, 196, 576]" = torch.ops.aten.reshape.default(addmm_16, [1, 196, 576]);  addmm_16 = None
        view_83: "f32[1, 196, 3, 4, 48]" = torch.ops.aten.reshape.default(view_82, [1, 196, 3, 4, 48]);  view_82 = None
        permute_54: "f32[3, 1, 4, 196, 48]" = torch.ops.aten.permute.default(view_83, [2, 0, 3, 1, 4]);  view_83 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_12: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_54, 0, 0)
        mul_42: "f32[1, 4, 196, 48]" = torch.ops.aten.mul.Tensor(select_12, 0.14433756729740643);  select_12 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        expand_16: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(mul_42, [1, 4, 196, 48]);  mul_42 = None
        view_84: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_16, [4, 196, 48]);  expand_16 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_13: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_54, 0, 1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        permute_55: "f32[1, 4, 48, 196]" = torch.ops.aten.permute.default(select_13, [0, 1, 3, 2]);  select_13 = None
        expand_17: "f32[1, 4, 48, 196]" = torch.ops.aten.expand.default(permute_55, [1, 4, 48, 196]);  permute_55 = None
        view_85: "f32[4, 48, 196]" = torch.ops.aten.reshape.default(expand_17, [4, 48, 196]);  expand_17 = None
        bmm_8: "f32[4, 196, 196]" = torch.ops.aten.bmm.default(view_84, view_85);  view_84 = view_85 = None
        view_86: "f32[1, 4, 196, 196]" = torch.ops.aten.reshape.default(bmm_8, [1, 4, 196, 196]);  bmm_8 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_56: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(view_86, [0, 2, 3, 1]);  view_86 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_87: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_56, [38416, 4]);  permute_56 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_57: "f32[4, 4]" = torch.ops.aten.permute.default(arg81_1, [1, 0]);  arg81_1 = None
        mm_8: "f32[38416, 4]" = torch.ops.aten.mm.default(view_87, permute_57);  view_87 = permute_57 = None
        add_39: "f32[38416, 4]" = torch.ops.aten.add.Tensor(mm_8, arg82_1);  mm_8 = arg82_1 = None
        view_88: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(add_39, [1, 196, 196, 4]);  add_39 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_58: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_88, [0, 3, 1, 2]);  view_88 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        clone_17: "f32[1, 4, 196, 196]" = torch.ops.aten.clone.default(permute_58, memory_format = torch.contiguous_format);  permute_58 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_19 = torch.ops.prims.prepare_softmax_online.default(clone_17, -1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        getitem_152: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_19[0]
        getitem_153: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_19[1];  prepare_softmax_online_default_19 = None
        sub_tensor_19: "f32[1, 4, 196, 196]" = torch.ops.aten.sub.Tensor(clone_17, getitem_152);  clone_17 = getitem_152 = None
        exp_default_19: "f32[1, 4, 196, 196]" = torch.ops.aten.exp.default(sub_tensor_19);  sub_tensor_19 = None
        div_4: "f32[1, 4, 196, 196]" = torch.ops.aten.div.Tensor(exp_default_19, getitem_153);  exp_default_19 = getitem_153 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_59: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(div_4, [0, 2, 3, 1]);  div_4 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_89: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_59, [38416, 4]);  permute_59 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_60: "f32[4, 4]" = torch.ops.aten.permute.default(arg83_1, [1, 0]);  arg83_1 = None
        addmm_default_19: "f32[38416, 4]" = torch.ops.aten.addmm.default(arg84_1, view_89, permute_60);  arg84_1 = view_89 = permute_60 = None
        view_90: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(addmm_default_19, [1, 196, 196, 4]);  addmm_default_19 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_61: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_90, [0, 3, 1, 2]);  view_90 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_18: "f32[1, 4, 196, 196]" = torch.ops.aten.expand.default(permute_61, [1, 4, 196, 196]);  permute_61 = None
        view_91: "f32[4, 196, 196]" = torch.ops.aten.reshape.default(expand_18, [4, 196, 196]);  expand_18 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_14: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_54, 0, 2);  permute_54 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_19: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(select_14, [1, 4, 196, 48]);  select_14 = None
        view_92: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_19, [4, 196, 48]);  expand_19 = None
        bmm_9: "f32[4, 196, 48]" = torch.ops.aten.bmm.default(view_91, view_92);  view_91 = view_92 = None
        view_93: "f32[1, 4, 196, 48]" = torch.ops.aten.reshape.default(bmm_9, [1, 4, 196, 48]);  bmm_9 = None
        permute_62: "f32[1, 196, 4, 48]" = torch.ops.aten.permute.default(view_93, [0, 2, 1, 3]);  view_93 = None
        clone_18: "f32[1, 196, 4, 48]" = torch.ops.aten.clone.default(permute_62, memory_format = torch.contiguous_format);  permute_62 = None
        view_94: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(clone_18, [1, 196, 192]);  clone_18 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:180 in forward, code: x = self.proj(x)
        view_95: "f32[196, 192]" = torch.ops.aten.reshape.default(view_94, [196, 192]);  view_94 = None
        permute_63: "f32[192, 192]" = torch.ops.aten.permute.default(arg85_1, [1, 0]);  arg85_1 = None
        mm_default_65: "f32[196, 192]" = torch.ops.aten.mm.default(view_95, permute_63);  view_95 = permute_63 = None
        add_tensor_65: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg86_1, mm_default_65);  arg86_1 = mm_default_65 = None
        view_96: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_65, [1, 196, 192]);  add_tensor_65 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        mul_43: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg76_1, view_96);  arg76_1 = view_96 = None
        add_41: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_36, mul_43);  add_36 = mul_43 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        clone_19: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_41, memory_format = torch.contiguous_format)
        var_mean_9 = torch.ops.aten.var_mean.correction(clone_19, [2], correction = 0, keepdim = True)
        getitem_18: "f32[1, 196, 1]" = var_mean_9[0]
        getitem_19: "f32[1, 196, 1]" = var_mean_9[1];  var_mean_9 = None
        sub_14: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_19, getitem_19);  clone_19 = getitem_19 = None
        add_42: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_18, 1e-06);  getitem_18 = None
        rsqrt_9: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_42);  add_42 = None
        mul_44: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_14, rsqrt_9);  sub_14 = rsqrt_9 = None
        mul_45: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_44, arg88_1);  mul_44 = arg88_1 = None
        add_43: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_45, arg89_1);  mul_45 = arg89_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_97: "f32[196, 192]" = torch.ops.aten.reshape.default(add_43, [196, 192]);  add_43 = None
        permute_64: "f32[192, 768]" = torch.ops.aten.permute.default(arg90_1, [1, 0]);  arg90_1 = None
        mm_default_64: "f32[196, 768]" = torch.ops.aten.mm.default(view_97, permute_64);  view_97 = permute_64 = None
        add_tensor_64: "f32[196, 768]" = torch.ops.aten.add.Tensor(arg91_1, mm_default_64);  arg91_1 = mm_default_64 = None
        view_98: "f32[1, 196, 768]" = torch.ops.aten.reshape.default(add_tensor_64, [1, 196, 768]);  add_tensor_64 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        mul_46: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_98, 0.5)
        mul_47: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_98, 0.7071067811865476);  view_98 = None
        erf_4: "f32[1, 196, 768]" = torch.ops.aten.erf.default(mul_47);  mul_47 = None
        add_44: "f32[1, 196, 768]" = torch.ops.aten.add.Tensor(erf_4, 1);  erf_4 = None
        mul_48: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(mul_46, add_44);  mul_46 = add_44 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_99: "f32[196, 768]" = torch.ops.aten.reshape.default(mul_48, [196, 768]);  mul_48 = None
        permute_65: "f32[768, 192]" = torch.ops.aten.permute.default(arg92_1, [1, 0]);  arg92_1 = None
        mm_default_63: "f32[196, 192]" = torch.ops.aten.mm.default(view_99, permute_65);  view_99 = permute_65 = None
        add_tensor_63: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg93_1, mm_default_63);  arg93_1 = mm_default_63 = None
        view_100: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_63, [1, 196, 192]);  add_tensor_63 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        mul_49: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg87_1, view_100);  arg87_1 = view_100 = None
        add_45: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_41, mul_49);  add_41 = mul_49 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        clone_20: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_45, memory_format = torch.contiguous_format)
        var_mean_10 = torch.ops.aten.var_mean.correction(clone_20, [2], correction = 0, keepdim = True)
        getitem_20: "f32[1, 196, 1]" = var_mean_10[0]
        getitem_21: "f32[1, 196, 1]" = var_mean_10[1];  var_mean_10 = None
        sub_15: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_20, getitem_21);  clone_20 = getitem_21 = None
        add_46: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_20, 1e-06);  getitem_20 = None
        rsqrt_10: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_46);  add_46 = None
        mul_50: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_15, rsqrt_10);  sub_15 = rsqrt_10 = None
        mul_51: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_50, arg95_1);  mul_50 = arg95_1 = None
        add_47: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_51, arg96_1);  mul_51 = arg96_1 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:167 in forward, code: qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        view_101: "f32[196, 192]" = torch.ops.aten.reshape.default(add_47, [196, 192]);  add_47 = None
        permute_66: "f32[192, 576]" = torch.ops.aten.permute.default(arg97_1, [1, 0]);  arg97_1 = None
        addmm_20: "f32[196, 576]" = torch.ops.aten.addmm.default(arg98_1, view_101, permute_66);  arg98_1 = view_101 = permute_66 = None
        view_102: "f32[1, 196, 576]" = torch.ops.aten.reshape.default(addmm_20, [1, 196, 576]);  addmm_20 = None
        view_103: "f32[1, 196, 3, 4, 48]" = torch.ops.aten.reshape.default(view_102, [1, 196, 3, 4, 48]);  view_102 = None
        permute_67: "f32[3, 1, 4, 196, 48]" = torch.ops.aten.permute.default(view_103, [2, 0, 3, 1, 4]);  view_103 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_15: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_67, 0, 0)
        mul_52: "f32[1, 4, 196, 48]" = torch.ops.aten.mul.Tensor(select_15, 0.14433756729740643);  select_15 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        expand_20: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(mul_52, [1, 4, 196, 48]);  mul_52 = None
        view_104: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_20, [4, 196, 48]);  expand_20 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_16: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_67, 0, 1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        permute_68: "f32[1, 4, 48, 196]" = torch.ops.aten.permute.default(select_16, [0, 1, 3, 2]);  select_16 = None
        expand_21: "f32[1, 4, 48, 196]" = torch.ops.aten.expand.default(permute_68, [1, 4, 48, 196]);  permute_68 = None
        view_105: "f32[4, 48, 196]" = torch.ops.aten.reshape.default(expand_21, [4, 48, 196]);  expand_21 = None
        bmm_10: "f32[4, 196, 196]" = torch.ops.aten.bmm.default(view_104, view_105);  view_104 = view_105 = None
        view_106: "f32[1, 4, 196, 196]" = torch.ops.aten.reshape.default(bmm_10, [1, 4, 196, 196]);  bmm_10 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_69: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(view_106, [0, 2, 3, 1]);  view_106 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_107: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_69, [38416, 4]);  permute_69 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_70: "f32[4, 4]" = torch.ops.aten.permute.default(arg99_1, [1, 0]);  arg99_1 = None
        mm_10: "f32[38416, 4]" = torch.ops.aten.mm.default(view_107, permute_70);  view_107 = permute_70 = None
        add_48: "f32[38416, 4]" = torch.ops.aten.add.Tensor(mm_10, arg100_1);  mm_10 = arg100_1 = None
        view_108: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(add_48, [1, 196, 196, 4]);  add_48 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_71: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_108, [0, 3, 1, 2]);  view_108 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        clone_21: "f32[1, 4, 196, 196]" = torch.ops.aten.clone.default(permute_71, memory_format = torch.contiguous_format);  permute_71 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_18 = torch.ops.prims.prepare_softmax_online.default(clone_21, -1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        getitem_150: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_18[0]
        getitem_151: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_18[1];  prepare_softmax_online_default_18 = None
        sub_tensor_18: "f32[1, 4, 196, 196]" = torch.ops.aten.sub.Tensor(clone_21, getitem_150);  clone_21 = getitem_150 = None
        exp_default_18: "f32[1, 4, 196, 196]" = torch.ops.aten.exp.default(sub_tensor_18);  sub_tensor_18 = None
        div_5: "f32[1, 4, 196, 196]" = torch.ops.aten.div.Tensor(exp_default_18, getitem_151);  exp_default_18 = getitem_151 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_72: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(div_5, [0, 2, 3, 1]);  div_5 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_109: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_72, [38416, 4]);  permute_72 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_73: "f32[4, 4]" = torch.ops.aten.permute.default(arg101_1, [1, 0]);  arg101_1 = None
        addmm_default_18: "f32[38416, 4]" = torch.ops.aten.addmm.default(arg102_1, view_109, permute_73);  arg102_1 = view_109 = permute_73 = None
        view_110: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(addmm_default_18, [1, 196, 196, 4]);  addmm_default_18 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_74: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_110, [0, 3, 1, 2]);  view_110 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_22: "f32[1, 4, 196, 196]" = torch.ops.aten.expand.default(permute_74, [1, 4, 196, 196]);  permute_74 = None
        view_111: "f32[4, 196, 196]" = torch.ops.aten.reshape.default(expand_22, [4, 196, 196]);  expand_22 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_17: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_67, 0, 2);  permute_67 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_23: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(select_17, [1, 4, 196, 48]);  select_17 = None
        view_112: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_23, [4, 196, 48]);  expand_23 = None
        bmm_11: "f32[4, 196, 48]" = torch.ops.aten.bmm.default(view_111, view_112);  view_111 = view_112 = None
        view_113: "f32[1, 4, 196, 48]" = torch.ops.aten.reshape.default(bmm_11, [1, 4, 196, 48]);  bmm_11 = None
        permute_75: "f32[1, 196, 4, 48]" = torch.ops.aten.permute.default(view_113, [0, 2, 1, 3]);  view_113 = None
        clone_22: "f32[1, 196, 4, 48]" = torch.ops.aten.clone.default(permute_75, memory_format = torch.contiguous_format);  permute_75 = None
        view_114: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(clone_22, [1, 196, 192]);  clone_22 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:180 in forward, code: x = self.proj(x)
        view_115: "f32[196, 192]" = torch.ops.aten.reshape.default(view_114, [196, 192]);  view_114 = None
        permute_76: "f32[192, 192]" = torch.ops.aten.permute.default(arg103_1, [1, 0]);  arg103_1 = None
        mm_default_62: "f32[196, 192]" = torch.ops.aten.mm.default(view_115, permute_76);  view_115 = permute_76 = None
        add_tensor_62: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg104_1, mm_default_62);  arg104_1 = mm_default_62 = None
        view_116: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_62, [1, 196, 192]);  add_tensor_62 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        mul_53: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg94_1, view_116);  arg94_1 = view_116 = None
        add_50: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_45, mul_53);  add_45 = mul_53 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        clone_23: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_50, memory_format = torch.contiguous_format)
        var_mean_11 = torch.ops.aten.var_mean.correction(clone_23, [2], correction = 0, keepdim = True)
        getitem_22: "f32[1, 196, 1]" = var_mean_11[0]
        getitem_23: "f32[1, 196, 1]" = var_mean_11[1];  var_mean_11 = None
        sub_17: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_23, getitem_23);  clone_23 = getitem_23 = None
        add_51: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_22, 1e-06);  getitem_22 = None
        rsqrt_11: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_51);  add_51 = None
        mul_54: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_17, rsqrt_11);  sub_17 = rsqrt_11 = None
        mul_55: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_54, arg106_1);  mul_54 = arg106_1 = None
        add_52: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_55, arg107_1);  mul_55 = arg107_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_117: "f32[196, 192]" = torch.ops.aten.reshape.default(add_52, [196, 192]);  add_52 = None
        permute_77: "f32[192, 768]" = torch.ops.aten.permute.default(arg108_1, [1, 0]);  arg108_1 = None
        mm_default_61: "f32[196, 768]" = torch.ops.aten.mm.default(view_117, permute_77);  view_117 = permute_77 = None
        add_tensor_61: "f32[196, 768]" = torch.ops.aten.add.Tensor(arg109_1, mm_default_61);  arg109_1 = mm_default_61 = None
        view_118: "f32[1, 196, 768]" = torch.ops.aten.reshape.default(add_tensor_61, [1, 196, 768]);  add_tensor_61 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        mul_56: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_118, 0.5)
        mul_57: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_118, 0.7071067811865476);  view_118 = None
        erf_5: "f32[1, 196, 768]" = torch.ops.aten.erf.default(mul_57);  mul_57 = None
        add_53: "f32[1, 196, 768]" = torch.ops.aten.add.Tensor(erf_5, 1);  erf_5 = None
        mul_58: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(mul_56, add_53);  mul_56 = add_53 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_119: "f32[196, 768]" = torch.ops.aten.reshape.default(mul_58, [196, 768]);  mul_58 = None
        permute_78: "f32[768, 192]" = torch.ops.aten.permute.default(arg110_1, [1, 0]);  arg110_1 = None
        mm_default_60: "f32[196, 192]" = torch.ops.aten.mm.default(view_119, permute_78);  view_119 = permute_78 = None
        add_tensor_60: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg111_1, mm_default_60);  arg111_1 = mm_default_60 = None
        view_120: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_60, [1, 196, 192]);  add_tensor_60 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        mul_59: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg105_1, view_120);  arg105_1 = view_120 = None
        add_54: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_50, mul_59);  add_50 = mul_59 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        clone_24: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_54, memory_format = torch.contiguous_format)
        var_mean_12 = torch.ops.aten.var_mean.correction(clone_24, [2], correction = 0, keepdim = True)
        getitem_24: "f32[1, 196, 1]" = var_mean_12[0]
        getitem_25: "f32[1, 196, 1]" = var_mean_12[1];  var_mean_12 = None
        sub_18: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_24, getitem_25);  clone_24 = getitem_25 = None
        add_55: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_24, 1e-06);  getitem_24 = None
        rsqrt_12: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_55);  add_55 = None
        mul_60: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_18, rsqrt_12);  sub_18 = rsqrt_12 = None
        mul_61: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_60, arg113_1);  mul_60 = arg113_1 = None
        add_56: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_61, arg114_1);  mul_61 = arg114_1 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:167 in forward, code: qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        view_121: "f32[196, 192]" = torch.ops.aten.reshape.default(add_56, [196, 192]);  add_56 = None
        permute_79: "f32[192, 576]" = torch.ops.aten.permute.default(arg115_1, [1, 0]);  arg115_1 = None
        addmm_24: "f32[196, 576]" = torch.ops.aten.addmm.default(arg116_1, view_121, permute_79);  arg116_1 = view_121 = permute_79 = None
        view_122: "f32[1, 196, 576]" = torch.ops.aten.reshape.default(addmm_24, [1, 196, 576]);  addmm_24 = None
        view_123: "f32[1, 196, 3, 4, 48]" = torch.ops.aten.reshape.default(view_122, [1, 196, 3, 4, 48]);  view_122 = None
        permute_80: "f32[3, 1, 4, 196, 48]" = torch.ops.aten.permute.default(view_123, [2, 0, 3, 1, 4]);  view_123 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_18: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_80, 0, 0)
        mul_62: "f32[1, 4, 196, 48]" = torch.ops.aten.mul.Tensor(select_18, 0.14433756729740643);  select_18 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        expand_24: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(mul_62, [1, 4, 196, 48]);  mul_62 = None
        view_124: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_24, [4, 196, 48]);  expand_24 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_19: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_80, 0, 1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        permute_81: "f32[1, 4, 48, 196]" = torch.ops.aten.permute.default(select_19, [0, 1, 3, 2]);  select_19 = None
        expand_25: "f32[1, 4, 48, 196]" = torch.ops.aten.expand.default(permute_81, [1, 4, 48, 196]);  permute_81 = None
        view_125: "f32[4, 48, 196]" = torch.ops.aten.reshape.default(expand_25, [4, 48, 196]);  expand_25 = None
        bmm_12: "f32[4, 196, 196]" = torch.ops.aten.bmm.default(view_124, view_125);  view_124 = view_125 = None
        view_126: "f32[1, 4, 196, 196]" = torch.ops.aten.reshape.default(bmm_12, [1, 4, 196, 196]);  bmm_12 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_82: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(view_126, [0, 2, 3, 1]);  view_126 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_127: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_82, [38416, 4]);  permute_82 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_83: "f32[4, 4]" = torch.ops.aten.permute.default(arg117_1, [1, 0]);  arg117_1 = None
        mm_12: "f32[38416, 4]" = torch.ops.aten.mm.default(view_127, permute_83);  view_127 = permute_83 = None
        add_57: "f32[38416, 4]" = torch.ops.aten.add.Tensor(mm_12, arg118_1);  mm_12 = arg118_1 = None
        view_128: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(add_57, [1, 196, 196, 4]);  add_57 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_84: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_128, [0, 3, 1, 2]);  view_128 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        clone_25: "f32[1, 4, 196, 196]" = torch.ops.aten.clone.default(permute_84, memory_format = torch.contiguous_format);  permute_84 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_17 = torch.ops.prims.prepare_softmax_online.default(clone_25, -1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        getitem_148: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_17[0]
        getitem_149: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_17[1];  prepare_softmax_online_default_17 = None
        sub_tensor_17: "f32[1, 4, 196, 196]" = torch.ops.aten.sub.Tensor(clone_25, getitem_148);  clone_25 = getitem_148 = None
        exp_default_17: "f32[1, 4, 196, 196]" = torch.ops.aten.exp.default(sub_tensor_17);  sub_tensor_17 = None
        div_6: "f32[1, 4, 196, 196]" = torch.ops.aten.div.Tensor(exp_default_17, getitem_149);  exp_default_17 = getitem_149 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_85: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(div_6, [0, 2, 3, 1]);  div_6 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_129: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_85, [38416, 4]);  permute_85 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_86: "f32[4, 4]" = torch.ops.aten.permute.default(arg119_1, [1, 0]);  arg119_1 = None
        addmm_default_17: "f32[38416, 4]" = torch.ops.aten.addmm.default(arg120_1, view_129, permute_86);  arg120_1 = view_129 = permute_86 = None
        view_130: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(addmm_default_17, [1, 196, 196, 4]);  addmm_default_17 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_87: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_130, [0, 3, 1, 2]);  view_130 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_26: "f32[1, 4, 196, 196]" = torch.ops.aten.expand.default(permute_87, [1, 4, 196, 196]);  permute_87 = None
        view_131: "f32[4, 196, 196]" = torch.ops.aten.reshape.default(expand_26, [4, 196, 196]);  expand_26 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_20: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_80, 0, 2);  permute_80 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_27: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(select_20, [1, 4, 196, 48]);  select_20 = None
        view_132: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_27, [4, 196, 48]);  expand_27 = None
        bmm_13: "f32[4, 196, 48]" = torch.ops.aten.bmm.default(view_131, view_132);  view_131 = view_132 = None
        view_133: "f32[1, 4, 196, 48]" = torch.ops.aten.reshape.default(bmm_13, [1, 4, 196, 48]);  bmm_13 = None
        permute_88: "f32[1, 196, 4, 48]" = torch.ops.aten.permute.default(view_133, [0, 2, 1, 3]);  view_133 = None
        clone_26: "f32[1, 196, 4, 48]" = torch.ops.aten.clone.default(permute_88, memory_format = torch.contiguous_format);  permute_88 = None
        view_134: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(clone_26, [1, 196, 192]);  clone_26 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:180 in forward, code: x = self.proj(x)
        view_135: "f32[196, 192]" = torch.ops.aten.reshape.default(view_134, [196, 192]);  view_134 = None
        permute_89: "f32[192, 192]" = torch.ops.aten.permute.default(arg121_1, [1, 0]);  arg121_1 = None
        mm_default_59: "f32[196, 192]" = torch.ops.aten.mm.default(view_135, permute_89);  view_135 = permute_89 = None
        add_tensor_59: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg122_1, mm_default_59);  arg122_1 = mm_default_59 = None
        view_136: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_59, [1, 196, 192]);  add_tensor_59 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        mul_63: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg112_1, view_136);  arg112_1 = view_136 = None
        add_59: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_54, mul_63);  add_54 = mul_63 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        clone_27: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_59, memory_format = torch.contiguous_format)
        var_mean_13 = torch.ops.aten.var_mean.correction(clone_27, [2], correction = 0, keepdim = True)
        getitem_26: "f32[1, 196, 1]" = var_mean_13[0]
        getitem_27: "f32[1, 196, 1]" = var_mean_13[1];  var_mean_13 = None
        sub_20: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_27, getitem_27);  clone_27 = getitem_27 = None
        add_60: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_26, 1e-06);  getitem_26 = None
        rsqrt_13: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_60);  add_60 = None
        mul_64: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_20, rsqrt_13);  sub_20 = rsqrt_13 = None
        mul_65: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_64, arg124_1);  mul_64 = arg124_1 = None
        add_61: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_65, arg125_1);  mul_65 = arg125_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_137: "f32[196, 192]" = torch.ops.aten.reshape.default(add_61, [196, 192]);  add_61 = None
        permute_90: "f32[192, 768]" = torch.ops.aten.permute.default(arg126_1, [1, 0]);  arg126_1 = None
        mm_default_58: "f32[196, 768]" = torch.ops.aten.mm.default(view_137, permute_90);  view_137 = permute_90 = None
        add_tensor_58: "f32[196, 768]" = torch.ops.aten.add.Tensor(arg127_1, mm_default_58);  arg127_1 = mm_default_58 = None
        view_138: "f32[1, 196, 768]" = torch.ops.aten.reshape.default(add_tensor_58, [1, 196, 768]);  add_tensor_58 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        mul_66: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_138, 0.5)
        mul_67: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_138, 0.7071067811865476);  view_138 = None
        erf_6: "f32[1, 196, 768]" = torch.ops.aten.erf.default(mul_67);  mul_67 = None
        add_62: "f32[1, 196, 768]" = torch.ops.aten.add.Tensor(erf_6, 1);  erf_6 = None
        mul_68: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(mul_66, add_62);  mul_66 = add_62 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_139: "f32[196, 768]" = torch.ops.aten.reshape.default(mul_68, [196, 768]);  mul_68 = None
        permute_91: "f32[768, 192]" = torch.ops.aten.permute.default(arg128_1, [1, 0]);  arg128_1 = None
        mm_default_57: "f32[196, 192]" = torch.ops.aten.mm.default(view_139, permute_91);  view_139 = permute_91 = None
        add_tensor_57: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg129_1, mm_default_57);  arg129_1 = mm_default_57 = None
        view_140: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_57, [1, 196, 192]);  add_tensor_57 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        mul_69: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg123_1, view_140);  arg123_1 = view_140 = None
        add_63: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_59, mul_69);  add_59 = mul_69 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        clone_28: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_63, memory_format = torch.contiguous_format)
        var_mean_14 = torch.ops.aten.var_mean.correction(clone_28, [2], correction = 0, keepdim = True)
        getitem_28: "f32[1, 196, 1]" = var_mean_14[0]
        getitem_29: "f32[1, 196, 1]" = var_mean_14[1];  var_mean_14 = None
        sub_21: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_28, getitem_29);  clone_28 = getitem_29 = None
        add_64: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_28, 1e-06);  getitem_28 = None
        rsqrt_14: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_64);  add_64 = None
        mul_70: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_21, rsqrt_14);  sub_21 = rsqrt_14 = None
        mul_71: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_70, arg131_1);  mul_70 = arg131_1 = None
        add_65: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_71, arg132_1);  mul_71 = arg132_1 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:167 in forward, code: qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        view_141: "f32[196, 192]" = torch.ops.aten.reshape.default(add_65, [196, 192]);  add_65 = None
        permute_92: "f32[192, 576]" = torch.ops.aten.permute.default(arg133_1, [1, 0]);  arg133_1 = None
        addmm_28: "f32[196, 576]" = torch.ops.aten.addmm.default(arg134_1, view_141, permute_92);  arg134_1 = view_141 = permute_92 = None
        view_142: "f32[1, 196, 576]" = torch.ops.aten.reshape.default(addmm_28, [1, 196, 576]);  addmm_28 = None
        view_143: "f32[1, 196, 3, 4, 48]" = torch.ops.aten.reshape.default(view_142, [1, 196, 3, 4, 48]);  view_142 = None
        permute_93: "f32[3, 1, 4, 196, 48]" = torch.ops.aten.permute.default(view_143, [2, 0, 3, 1, 4]);  view_143 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_21: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_93, 0, 0)
        mul_72: "f32[1, 4, 196, 48]" = torch.ops.aten.mul.Tensor(select_21, 0.14433756729740643);  select_21 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        expand_28: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(mul_72, [1, 4, 196, 48]);  mul_72 = None
        view_144: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_28, [4, 196, 48]);  expand_28 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_22: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_93, 0, 1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        permute_94: "f32[1, 4, 48, 196]" = torch.ops.aten.permute.default(select_22, [0, 1, 3, 2]);  select_22 = None
        expand_29: "f32[1, 4, 48, 196]" = torch.ops.aten.expand.default(permute_94, [1, 4, 48, 196]);  permute_94 = None
        view_145: "f32[4, 48, 196]" = torch.ops.aten.reshape.default(expand_29, [4, 48, 196]);  expand_29 = None
        bmm_14: "f32[4, 196, 196]" = torch.ops.aten.bmm.default(view_144, view_145);  view_144 = view_145 = None
        view_146: "f32[1, 4, 196, 196]" = torch.ops.aten.reshape.default(bmm_14, [1, 4, 196, 196]);  bmm_14 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_95: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(view_146, [0, 2, 3, 1]);  view_146 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_147: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_95, [38416, 4]);  permute_95 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_96: "f32[4, 4]" = torch.ops.aten.permute.default(arg135_1, [1, 0]);  arg135_1 = None
        mm_14: "f32[38416, 4]" = torch.ops.aten.mm.default(view_147, permute_96);  view_147 = permute_96 = None
        add_66: "f32[38416, 4]" = torch.ops.aten.add.Tensor(mm_14, arg136_1);  mm_14 = arg136_1 = None
        view_148: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(add_66, [1, 196, 196, 4]);  add_66 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_97: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_148, [0, 3, 1, 2]);  view_148 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        clone_29: "f32[1, 4, 196, 196]" = torch.ops.aten.clone.default(permute_97, memory_format = torch.contiguous_format);  permute_97 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_16 = torch.ops.prims.prepare_softmax_online.default(clone_29, -1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        getitem_146: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_16[0]
        getitem_147: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_16[1];  prepare_softmax_online_default_16 = None
        sub_tensor_16: "f32[1, 4, 196, 196]" = torch.ops.aten.sub.Tensor(clone_29, getitem_146);  clone_29 = getitem_146 = None
        exp_default_16: "f32[1, 4, 196, 196]" = torch.ops.aten.exp.default(sub_tensor_16);  sub_tensor_16 = None
        div_7: "f32[1, 4, 196, 196]" = torch.ops.aten.div.Tensor(exp_default_16, getitem_147);  exp_default_16 = getitem_147 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_98: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(div_7, [0, 2, 3, 1]);  div_7 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_149: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_98, [38416, 4]);  permute_98 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_99: "f32[4, 4]" = torch.ops.aten.permute.default(arg137_1, [1, 0]);  arg137_1 = None
        addmm_default_16: "f32[38416, 4]" = torch.ops.aten.addmm.default(arg138_1, view_149, permute_99);  arg138_1 = view_149 = permute_99 = None
        view_150: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(addmm_default_16, [1, 196, 196, 4]);  addmm_default_16 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_100: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_150, [0, 3, 1, 2]);  view_150 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_30: "f32[1, 4, 196, 196]" = torch.ops.aten.expand.default(permute_100, [1, 4, 196, 196]);  permute_100 = None
        view_151: "f32[4, 196, 196]" = torch.ops.aten.reshape.default(expand_30, [4, 196, 196]);  expand_30 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_23: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_93, 0, 2);  permute_93 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_31: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(select_23, [1, 4, 196, 48]);  select_23 = None
        view_152: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_31, [4, 196, 48]);  expand_31 = None
        bmm_15: "f32[4, 196, 48]" = torch.ops.aten.bmm.default(view_151, view_152);  view_151 = view_152 = None
        view_153: "f32[1, 4, 196, 48]" = torch.ops.aten.reshape.default(bmm_15, [1, 4, 196, 48]);  bmm_15 = None
        permute_101: "f32[1, 196, 4, 48]" = torch.ops.aten.permute.default(view_153, [0, 2, 1, 3]);  view_153 = None
        clone_30: "f32[1, 196, 4, 48]" = torch.ops.aten.clone.default(permute_101, memory_format = torch.contiguous_format);  permute_101 = None
        view_154: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(clone_30, [1, 196, 192]);  clone_30 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:180 in forward, code: x = self.proj(x)
        view_155: "f32[196, 192]" = torch.ops.aten.reshape.default(view_154, [196, 192]);  view_154 = None
        permute_102: "f32[192, 192]" = torch.ops.aten.permute.default(arg139_1, [1, 0]);  arg139_1 = None
        mm_default_56: "f32[196, 192]" = torch.ops.aten.mm.default(view_155, permute_102);  view_155 = permute_102 = None
        add_tensor_56: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg140_1, mm_default_56);  arg140_1 = mm_default_56 = None
        view_156: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_56, [1, 196, 192]);  add_tensor_56 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        mul_73: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg130_1, view_156);  arg130_1 = view_156 = None
        add_68: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_63, mul_73);  add_63 = mul_73 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        clone_31: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_68, memory_format = torch.contiguous_format)
        var_mean_15 = torch.ops.aten.var_mean.correction(clone_31, [2], correction = 0, keepdim = True)
        getitem_30: "f32[1, 196, 1]" = var_mean_15[0]
        getitem_31: "f32[1, 196, 1]" = var_mean_15[1];  var_mean_15 = None
        sub_23: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_31, getitem_31);  clone_31 = getitem_31 = None
        add_69: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_30, 1e-06);  getitem_30 = None
        rsqrt_15: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_69);  add_69 = None
        mul_74: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_23, rsqrt_15);  sub_23 = rsqrt_15 = None
        mul_75: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_74, arg142_1);  mul_74 = arg142_1 = None
        add_70: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_75, arg143_1);  mul_75 = arg143_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_157: "f32[196, 192]" = torch.ops.aten.reshape.default(add_70, [196, 192]);  add_70 = None
        permute_103: "f32[192, 768]" = torch.ops.aten.permute.default(arg144_1, [1, 0]);  arg144_1 = None
        mm_default_55: "f32[196, 768]" = torch.ops.aten.mm.default(view_157, permute_103);  view_157 = permute_103 = None
        add_tensor_55: "f32[196, 768]" = torch.ops.aten.add.Tensor(arg145_1, mm_default_55);  arg145_1 = mm_default_55 = None
        view_158: "f32[1, 196, 768]" = torch.ops.aten.reshape.default(add_tensor_55, [1, 196, 768]);  add_tensor_55 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        mul_76: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_158, 0.5)
        mul_77: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_158, 0.7071067811865476);  view_158 = None
        erf_7: "f32[1, 196, 768]" = torch.ops.aten.erf.default(mul_77);  mul_77 = None
        add_71: "f32[1, 196, 768]" = torch.ops.aten.add.Tensor(erf_7, 1);  erf_7 = None
        mul_78: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(mul_76, add_71);  mul_76 = add_71 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_159: "f32[196, 768]" = torch.ops.aten.reshape.default(mul_78, [196, 768]);  mul_78 = None
        permute_104: "f32[768, 192]" = torch.ops.aten.permute.default(arg146_1, [1, 0]);  arg146_1 = None
        mm_default_54: "f32[196, 192]" = torch.ops.aten.mm.default(view_159, permute_104);  view_159 = permute_104 = None
        add_tensor_54: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg147_1, mm_default_54);  arg147_1 = mm_default_54 = None
        view_160: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_54, [1, 196, 192]);  add_tensor_54 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        mul_79: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg141_1, view_160);  arg141_1 = view_160 = None
        add_72: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_68, mul_79);  add_68 = mul_79 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        clone_32: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_72, memory_format = torch.contiguous_format)
        var_mean_16 = torch.ops.aten.var_mean.correction(clone_32, [2], correction = 0, keepdim = True)
        getitem_32: "f32[1, 196, 1]" = var_mean_16[0]
        getitem_33: "f32[1, 196, 1]" = var_mean_16[1];  var_mean_16 = None
        sub_24: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_32, getitem_33);  clone_32 = getitem_33 = None
        add_73: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_32, 1e-06);  getitem_32 = None
        rsqrt_16: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_73);  add_73 = None
        mul_80: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_24, rsqrt_16);  sub_24 = rsqrt_16 = None
        mul_81: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_80, arg149_1);  mul_80 = arg149_1 = None
        add_74: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_81, arg150_1);  mul_81 = arg150_1 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:167 in forward, code: qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        view_161: "f32[196, 192]" = torch.ops.aten.reshape.default(add_74, [196, 192]);  add_74 = None
        permute_105: "f32[192, 576]" = torch.ops.aten.permute.default(arg151_1, [1, 0]);  arg151_1 = None
        addmm_32: "f32[196, 576]" = torch.ops.aten.addmm.default(arg152_1, view_161, permute_105);  arg152_1 = view_161 = permute_105 = None
        view_162: "f32[1, 196, 576]" = torch.ops.aten.reshape.default(addmm_32, [1, 196, 576]);  addmm_32 = None
        view_163: "f32[1, 196, 3, 4, 48]" = torch.ops.aten.reshape.default(view_162, [1, 196, 3, 4, 48]);  view_162 = None
        permute_106: "f32[3, 1, 4, 196, 48]" = torch.ops.aten.permute.default(view_163, [2, 0, 3, 1, 4]);  view_163 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_24: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_106, 0, 0)
        mul_82: "f32[1, 4, 196, 48]" = torch.ops.aten.mul.Tensor(select_24, 0.14433756729740643);  select_24 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        expand_32: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(mul_82, [1, 4, 196, 48]);  mul_82 = None
        view_164: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_32, [4, 196, 48]);  expand_32 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_25: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_106, 0, 1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        permute_107: "f32[1, 4, 48, 196]" = torch.ops.aten.permute.default(select_25, [0, 1, 3, 2]);  select_25 = None
        expand_33: "f32[1, 4, 48, 196]" = torch.ops.aten.expand.default(permute_107, [1, 4, 48, 196]);  permute_107 = None
        view_165: "f32[4, 48, 196]" = torch.ops.aten.reshape.default(expand_33, [4, 48, 196]);  expand_33 = None
        bmm_16: "f32[4, 196, 196]" = torch.ops.aten.bmm.default(view_164, view_165);  view_164 = view_165 = None
        view_166: "f32[1, 4, 196, 196]" = torch.ops.aten.reshape.default(bmm_16, [1, 4, 196, 196]);  bmm_16 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_108: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(view_166, [0, 2, 3, 1]);  view_166 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_167: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_108, [38416, 4]);  permute_108 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_109: "f32[4, 4]" = torch.ops.aten.permute.default(arg153_1, [1, 0]);  arg153_1 = None
        mm_16: "f32[38416, 4]" = torch.ops.aten.mm.default(view_167, permute_109);  view_167 = permute_109 = None
        add_75: "f32[38416, 4]" = torch.ops.aten.add.Tensor(mm_16, arg154_1);  mm_16 = arg154_1 = None
        view_168: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(add_75, [1, 196, 196, 4]);  add_75 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_110: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_168, [0, 3, 1, 2]);  view_168 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        clone_33: "f32[1, 4, 196, 196]" = torch.ops.aten.clone.default(permute_110, memory_format = torch.contiguous_format);  permute_110 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_15 = torch.ops.prims.prepare_softmax_online.default(clone_33, -1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        getitem_144: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_15[0]
        getitem_145: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_15[1];  prepare_softmax_online_default_15 = None
        sub_tensor_15: "f32[1, 4, 196, 196]" = torch.ops.aten.sub.Tensor(clone_33, getitem_144);  clone_33 = getitem_144 = None
        exp_default_15: "f32[1, 4, 196, 196]" = torch.ops.aten.exp.default(sub_tensor_15);  sub_tensor_15 = None
        div_8: "f32[1, 4, 196, 196]" = torch.ops.aten.div.Tensor(exp_default_15, getitem_145);  exp_default_15 = getitem_145 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_111: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(div_8, [0, 2, 3, 1]);  div_8 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_169: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_111, [38416, 4]);  permute_111 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_112: "f32[4, 4]" = torch.ops.aten.permute.default(arg155_1, [1, 0]);  arg155_1 = None
        addmm_default_15: "f32[38416, 4]" = torch.ops.aten.addmm.default(arg156_1, view_169, permute_112);  arg156_1 = view_169 = permute_112 = None
        view_170: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(addmm_default_15, [1, 196, 196, 4]);  addmm_default_15 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_113: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_170, [0, 3, 1, 2]);  view_170 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_34: "f32[1, 4, 196, 196]" = torch.ops.aten.expand.default(permute_113, [1, 4, 196, 196]);  permute_113 = None
        view_171: "f32[4, 196, 196]" = torch.ops.aten.reshape.default(expand_34, [4, 196, 196]);  expand_34 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_26: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_106, 0, 2);  permute_106 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_35: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(select_26, [1, 4, 196, 48]);  select_26 = None
        view_172: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_35, [4, 196, 48]);  expand_35 = None
        bmm_17: "f32[4, 196, 48]" = torch.ops.aten.bmm.default(view_171, view_172);  view_171 = view_172 = None
        view_173: "f32[1, 4, 196, 48]" = torch.ops.aten.reshape.default(bmm_17, [1, 4, 196, 48]);  bmm_17 = None
        permute_114: "f32[1, 196, 4, 48]" = torch.ops.aten.permute.default(view_173, [0, 2, 1, 3]);  view_173 = None
        clone_34: "f32[1, 196, 4, 48]" = torch.ops.aten.clone.default(permute_114, memory_format = torch.contiguous_format);  permute_114 = None
        view_174: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(clone_34, [1, 196, 192]);  clone_34 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:180 in forward, code: x = self.proj(x)
        view_175: "f32[196, 192]" = torch.ops.aten.reshape.default(view_174, [196, 192]);  view_174 = None
        permute_115: "f32[192, 192]" = torch.ops.aten.permute.default(arg157_1, [1, 0]);  arg157_1 = None
        mm_default_53: "f32[196, 192]" = torch.ops.aten.mm.default(view_175, permute_115);  view_175 = permute_115 = None
        add_tensor_53: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg158_1, mm_default_53);  arg158_1 = mm_default_53 = None
        view_176: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_53, [1, 196, 192]);  add_tensor_53 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        mul_83: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg148_1, view_176);  arg148_1 = view_176 = None
        add_77: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_72, mul_83);  add_72 = mul_83 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        clone_35: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_77, memory_format = torch.contiguous_format)
        var_mean_17 = torch.ops.aten.var_mean.correction(clone_35, [2], correction = 0, keepdim = True)
        getitem_34: "f32[1, 196, 1]" = var_mean_17[0]
        getitem_35: "f32[1, 196, 1]" = var_mean_17[1];  var_mean_17 = None
        sub_26: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_35, getitem_35);  clone_35 = getitem_35 = None
        add_78: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_34, 1e-06);  getitem_34 = None
        rsqrt_17: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_78);  add_78 = None
        mul_84: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_26, rsqrt_17);  sub_26 = rsqrt_17 = None
        mul_85: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_84, arg160_1);  mul_84 = arg160_1 = None
        add_79: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_85, arg161_1);  mul_85 = arg161_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_177: "f32[196, 192]" = torch.ops.aten.reshape.default(add_79, [196, 192]);  add_79 = None
        permute_116: "f32[192, 768]" = torch.ops.aten.permute.default(arg162_1, [1, 0]);  arg162_1 = None
        mm_default_52: "f32[196, 768]" = torch.ops.aten.mm.default(view_177, permute_116);  view_177 = permute_116 = None
        add_tensor_52: "f32[196, 768]" = torch.ops.aten.add.Tensor(arg163_1, mm_default_52);  arg163_1 = mm_default_52 = None
        view_178: "f32[1, 196, 768]" = torch.ops.aten.reshape.default(add_tensor_52, [1, 196, 768]);  add_tensor_52 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        mul_86: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_178, 0.5)
        mul_87: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_178, 0.7071067811865476);  view_178 = None
        erf_8: "f32[1, 196, 768]" = torch.ops.aten.erf.default(mul_87);  mul_87 = None
        add_80: "f32[1, 196, 768]" = torch.ops.aten.add.Tensor(erf_8, 1);  erf_8 = None
        mul_88: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(mul_86, add_80);  mul_86 = add_80 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_179: "f32[196, 768]" = torch.ops.aten.reshape.default(mul_88, [196, 768]);  mul_88 = None
        permute_117: "f32[768, 192]" = torch.ops.aten.permute.default(arg164_1, [1, 0]);  arg164_1 = None
        mm_default_51: "f32[196, 192]" = torch.ops.aten.mm.default(view_179, permute_117);  view_179 = permute_117 = None
        add_tensor_51: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg165_1, mm_default_51);  arg165_1 = mm_default_51 = None
        view_180: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_51, [1, 196, 192]);  add_tensor_51 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        mul_89: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg159_1, view_180);  arg159_1 = view_180 = None
        add_81: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_77, mul_89);  add_77 = mul_89 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        clone_36: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_81, memory_format = torch.contiguous_format)
        var_mean_18 = torch.ops.aten.var_mean.correction(clone_36, [2], correction = 0, keepdim = True)
        getitem_36: "f32[1, 196, 1]" = var_mean_18[0]
        getitem_37: "f32[1, 196, 1]" = var_mean_18[1];  var_mean_18 = None
        sub_27: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_36, getitem_37);  clone_36 = getitem_37 = None
        add_82: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_36, 1e-06);  getitem_36 = None
        rsqrt_18: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_82);  add_82 = None
        mul_90: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_27, rsqrt_18);  sub_27 = rsqrt_18 = None
        mul_91: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_90, arg167_1);  mul_90 = arg167_1 = None
        add_83: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_91, arg168_1);  mul_91 = arg168_1 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:167 in forward, code: qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        view_181: "f32[196, 192]" = torch.ops.aten.reshape.default(add_83, [196, 192]);  add_83 = None
        permute_118: "f32[192, 576]" = torch.ops.aten.permute.default(arg169_1, [1, 0]);  arg169_1 = None
        addmm_36: "f32[196, 576]" = torch.ops.aten.addmm.default(arg170_1, view_181, permute_118);  arg170_1 = view_181 = permute_118 = None
        view_182: "f32[1, 196, 576]" = torch.ops.aten.reshape.default(addmm_36, [1, 196, 576]);  addmm_36 = None
        view_183: "f32[1, 196, 3, 4, 48]" = torch.ops.aten.reshape.default(view_182, [1, 196, 3, 4, 48]);  view_182 = None
        permute_119: "f32[3, 1, 4, 196, 48]" = torch.ops.aten.permute.default(view_183, [2, 0, 3, 1, 4]);  view_183 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_27: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_119, 0, 0)
        mul_92: "f32[1, 4, 196, 48]" = torch.ops.aten.mul.Tensor(select_27, 0.14433756729740643);  select_27 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        expand_36: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(mul_92, [1, 4, 196, 48]);  mul_92 = None
        view_184: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_36, [4, 196, 48]);  expand_36 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_28: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_119, 0, 1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        permute_120: "f32[1, 4, 48, 196]" = torch.ops.aten.permute.default(select_28, [0, 1, 3, 2]);  select_28 = None
        expand_37: "f32[1, 4, 48, 196]" = torch.ops.aten.expand.default(permute_120, [1, 4, 48, 196]);  permute_120 = None
        view_185: "f32[4, 48, 196]" = torch.ops.aten.reshape.default(expand_37, [4, 48, 196]);  expand_37 = None
        bmm_18: "f32[4, 196, 196]" = torch.ops.aten.bmm.default(view_184, view_185);  view_184 = view_185 = None
        view_186: "f32[1, 4, 196, 196]" = torch.ops.aten.reshape.default(bmm_18, [1, 4, 196, 196]);  bmm_18 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_121: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(view_186, [0, 2, 3, 1]);  view_186 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_187: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_121, [38416, 4]);  permute_121 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_122: "f32[4, 4]" = torch.ops.aten.permute.default(arg171_1, [1, 0]);  arg171_1 = None
        mm_18: "f32[38416, 4]" = torch.ops.aten.mm.default(view_187, permute_122);  view_187 = permute_122 = None
        add_84: "f32[38416, 4]" = torch.ops.aten.add.Tensor(mm_18, arg172_1);  mm_18 = arg172_1 = None
        view_188: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(add_84, [1, 196, 196, 4]);  add_84 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_123: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_188, [0, 3, 1, 2]);  view_188 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        clone_37: "f32[1, 4, 196, 196]" = torch.ops.aten.clone.default(permute_123, memory_format = torch.contiguous_format);  permute_123 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_14 = torch.ops.prims.prepare_softmax_online.default(clone_37, -1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        getitem_142: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_14[0]
        getitem_143: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_14[1];  prepare_softmax_online_default_14 = None
        sub_tensor_14: "f32[1, 4, 196, 196]" = torch.ops.aten.sub.Tensor(clone_37, getitem_142);  clone_37 = getitem_142 = None
        exp_default_14: "f32[1, 4, 196, 196]" = torch.ops.aten.exp.default(sub_tensor_14);  sub_tensor_14 = None
        div_9: "f32[1, 4, 196, 196]" = torch.ops.aten.div.Tensor(exp_default_14, getitem_143);  exp_default_14 = getitem_143 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_124: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(div_9, [0, 2, 3, 1]);  div_9 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_189: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_124, [38416, 4]);  permute_124 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_125: "f32[4, 4]" = torch.ops.aten.permute.default(arg173_1, [1, 0]);  arg173_1 = None
        addmm_default_14: "f32[38416, 4]" = torch.ops.aten.addmm.default(arg174_1, view_189, permute_125);  arg174_1 = view_189 = permute_125 = None
        view_190: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(addmm_default_14, [1, 196, 196, 4]);  addmm_default_14 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_126: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_190, [0, 3, 1, 2]);  view_190 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_38: "f32[1, 4, 196, 196]" = torch.ops.aten.expand.default(permute_126, [1, 4, 196, 196]);  permute_126 = None
        view_191: "f32[4, 196, 196]" = torch.ops.aten.reshape.default(expand_38, [4, 196, 196]);  expand_38 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_29: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_119, 0, 2);  permute_119 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_39: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(select_29, [1, 4, 196, 48]);  select_29 = None
        view_192: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_39, [4, 196, 48]);  expand_39 = None
        bmm_19: "f32[4, 196, 48]" = torch.ops.aten.bmm.default(view_191, view_192);  view_191 = view_192 = None
        view_193: "f32[1, 4, 196, 48]" = torch.ops.aten.reshape.default(bmm_19, [1, 4, 196, 48]);  bmm_19 = None
        permute_127: "f32[1, 196, 4, 48]" = torch.ops.aten.permute.default(view_193, [0, 2, 1, 3]);  view_193 = None
        clone_38: "f32[1, 196, 4, 48]" = torch.ops.aten.clone.default(permute_127, memory_format = torch.contiguous_format);  permute_127 = None
        view_194: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(clone_38, [1, 196, 192]);  clone_38 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:180 in forward, code: x = self.proj(x)
        view_195: "f32[196, 192]" = torch.ops.aten.reshape.default(view_194, [196, 192]);  view_194 = None
        permute_128: "f32[192, 192]" = torch.ops.aten.permute.default(arg175_1, [1, 0]);  arg175_1 = None
        mm_default_50: "f32[196, 192]" = torch.ops.aten.mm.default(view_195, permute_128);  view_195 = permute_128 = None
        add_tensor_50: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg176_1, mm_default_50);  arg176_1 = mm_default_50 = None
        view_196: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_50, [1, 196, 192]);  add_tensor_50 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        mul_93: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg166_1, view_196);  arg166_1 = view_196 = None
        add_86: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_81, mul_93);  add_81 = mul_93 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        clone_39: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_86, memory_format = torch.contiguous_format)
        var_mean_19 = torch.ops.aten.var_mean.correction(clone_39, [2], correction = 0, keepdim = True)
        getitem_38: "f32[1, 196, 1]" = var_mean_19[0]
        getitem_39: "f32[1, 196, 1]" = var_mean_19[1];  var_mean_19 = None
        sub_29: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_39, getitem_39);  clone_39 = getitem_39 = None
        add_87: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_38, 1e-06);  getitem_38 = None
        rsqrt_19: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_87);  add_87 = None
        mul_94: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_29, rsqrt_19);  sub_29 = rsqrt_19 = None
        mul_95: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_94, arg178_1);  mul_94 = arg178_1 = None
        add_88: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_95, arg179_1);  mul_95 = arg179_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_197: "f32[196, 192]" = torch.ops.aten.reshape.default(add_88, [196, 192]);  add_88 = None
        permute_129: "f32[192, 768]" = torch.ops.aten.permute.default(arg180_1, [1, 0]);  arg180_1 = None
        mm_default_49: "f32[196, 768]" = torch.ops.aten.mm.default(view_197, permute_129);  view_197 = permute_129 = None
        add_tensor_49: "f32[196, 768]" = torch.ops.aten.add.Tensor(arg181_1, mm_default_49);  arg181_1 = mm_default_49 = None
        view_198: "f32[1, 196, 768]" = torch.ops.aten.reshape.default(add_tensor_49, [1, 196, 768]);  add_tensor_49 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        mul_96: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_198, 0.5)
        mul_97: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_198, 0.7071067811865476);  view_198 = None
        erf_9: "f32[1, 196, 768]" = torch.ops.aten.erf.default(mul_97);  mul_97 = None
        add_89: "f32[1, 196, 768]" = torch.ops.aten.add.Tensor(erf_9, 1);  erf_9 = None
        mul_98: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(mul_96, add_89);  mul_96 = add_89 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_199: "f32[196, 768]" = torch.ops.aten.reshape.default(mul_98, [196, 768]);  mul_98 = None
        permute_130: "f32[768, 192]" = torch.ops.aten.permute.default(arg182_1, [1, 0]);  arg182_1 = None
        mm_default_48: "f32[196, 192]" = torch.ops.aten.mm.default(view_199, permute_130);  view_199 = permute_130 = None
        add_tensor_48: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg183_1, mm_default_48);  arg183_1 = mm_default_48 = None
        view_200: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_48, [1, 196, 192]);  add_tensor_48 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        mul_99: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg177_1, view_200);  arg177_1 = view_200 = None
        add_90: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_86, mul_99);  add_86 = mul_99 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        clone_40: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_90, memory_format = torch.contiguous_format)
        var_mean_20 = torch.ops.aten.var_mean.correction(clone_40, [2], correction = 0, keepdim = True)
        getitem_40: "f32[1, 196, 1]" = var_mean_20[0]
        getitem_41: "f32[1, 196, 1]" = var_mean_20[1];  var_mean_20 = None
        sub_30: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_40, getitem_41);  clone_40 = getitem_41 = None
        add_91: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_40, 1e-06);  getitem_40 = None
        rsqrt_20: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_91);  add_91 = None
        mul_100: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_30, rsqrt_20);  sub_30 = rsqrt_20 = None
        mul_101: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_100, arg185_1);  mul_100 = arg185_1 = None
        add_92: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_101, arg186_1);  mul_101 = arg186_1 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:167 in forward, code: qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        view_201: "f32[196, 192]" = torch.ops.aten.reshape.default(add_92, [196, 192]);  add_92 = None
        permute_131: "f32[192, 576]" = torch.ops.aten.permute.default(arg187_1, [1, 0]);  arg187_1 = None
        addmm_40: "f32[196, 576]" = torch.ops.aten.addmm.default(arg188_1, view_201, permute_131);  arg188_1 = view_201 = permute_131 = None
        view_202: "f32[1, 196, 576]" = torch.ops.aten.reshape.default(addmm_40, [1, 196, 576]);  addmm_40 = None
        view_203: "f32[1, 196, 3, 4, 48]" = torch.ops.aten.reshape.default(view_202, [1, 196, 3, 4, 48]);  view_202 = None
        permute_132: "f32[3, 1, 4, 196, 48]" = torch.ops.aten.permute.default(view_203, [2, 0, 3, 1, 4]);  view_203 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_30: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_132, 0, 0)
        mul_102: "f32[1, 4, 196, 48]" = torch.ops.aten.mul.Tensor(select_30, 0.14433756729740643);  select_30 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        expand_40: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(mul_102, [1, 4, 196, 48]);  mul_102 = None
        view_204: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_40, [4, 196, 48]);  expand_40 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_31: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_132, 0, 1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        permute_133: "f32[1, 4, 48, 196]" = torch.ops.aten.permute.default(select_31, [0, 1, 3, 2]);  select_31 = None
        expand_41: "f32[1, 4, 48, 196]" = torch.ops.aten.expand.default(permute_133, [1, 4, 48, 196]);  permute_133 = None
        view_205: "f32[4, 48, 196]" = torch.ops.aten.reshape.default(expand_41, [4, 48, 196]);  expand_41 = None
        bmm_20: "f32[4, 196, 196]" = torch.ops.aten.bmm.default(view_204, view_205);  view_204 = view_205 = None
        view_206: "f32[1, 4, 196, 196]" = torch.ops.aten.reshape.default(bmm_20, [1, 4, 196, 196]);  bmm_20 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_134: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(view_206, [0, 2, 3, 1]);  view_206 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_207: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_134, [38416, 4]);  permute_134 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_135: "f32[4, 4]" = torch.ops.aten.permute.default(arg189_1, [1, 0]);  arg189_1 = None
        mm_20: "f32[38416, 4]" = torch.ops.aten.mm.default(view_207, permute_135);  view_207 = permute_135 = None
        add_93: "f32[38416, 4]" = torch.ops.aten.add.Tensor(mm_20, arg190_1);  mm_20 = arg190_1 = None
        view_208: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(add_93, [1, 196, 196, 4]);  add_93 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_136: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_208, [0, 3, 1, 2]);  view_208 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        clone_41: "f32[1, 4, 196, 196]" = torch.ops.aten.clone.default(permute_136, memory_format = torch.contiguous_format);  permute_136 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_13 = torch.ops.prims.prepare_softmax_online.default(clone_41, -1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        getitem_140: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_13[0]
        getitem_141: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_13[1];  prepare_softmax_online_default_13 = None
        sub_tensor_13: "f32[1, 4, 196, 196]" = torch.ops.aten.sub.Tensor(clone_41, getitem_140);  clone_41 = getitem_140 = None
        exp_default_13: "f32[1, 4, 196, 196]" = torch.ops.aten.exp.default(sub_tensor_13);  sub_tensor_13 = None
        div_10: "f32[1, 4, 196, 196]" = torch.ops.aten.div.Tensor(exp_default_13, getitem_141);  exp_default_13 = getitem_141 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_137: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(div_10, [0, 2, 3, 1]);  div_10 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_209: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_137, [38416, 4]);  permute_137 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_138: "f32[4, 4]" = torch.ops.aten.permute.default(arg191_1, [1, 0]);  arg191_1 = None
        addmm_default_13: "f32[38416, 4]" = torch.ops.aten.addmm.default(arg192_1, view_209, permute_138);  arg192_1 = view_209 = permute_138 = None
        view_210: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(addmm_default_13, [1, 196, 196, 4]);  addmm_default_13 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_139: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_210, [0, 3, 1, 2]);  view_210 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_42: "f32[1, 4, 196, 196]" = torch.ops.aten.expand.default(permute_139, [1, 4, 196, 196]);  permute_139 = None
        view_211: "f32[4, 196, 196]" = torch.ops.aten.reshape.default(expand_42, [4, 196, 196]);  expand_42 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_32: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_132, 0, 2);  permute_132 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_43: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(select_32, [1, 4, 196, 48]);  select_32 = None
        view_212: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_43, [4, 196, 48]);  expand_43 = None
        bmm_21: "f32[4, 196, 48]" = torch.ops.aten.bmm.default(view_211, view_212);  view_211 = view_212 = None
        view_213: "f32[1, 4, 196, 48]" = torch.ops.aten.reshape.default(bmm_21, [1, 4, 196, 48]);  bmm_21 = None
        permute_140: "f32[1, 196, 4, 48]" = torch.ops.aten.permute.default(view_213, [0, 2, 1, 3]);  view_213 = None
        clone_42: "f32[1, 196, 4, 48]" = torch.ops.aten.clone.default(permute_140, memory_format = torch.contiguous_format);  permute_140 = None
        view_214: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(clone_42, [1, 196, 192]);  clone_42 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:180 in forward, code: x = self.proj(x)
        view_215: "f32[196, 192]" = torch.ops.aten.reshape.default(view_214, [196, 192]);  view_214 = None
        permute_141: "f32[192, 192]" = torch.ops.aten.permute.default(arg193_1, [1, 0]);  arg193_1 = None
        mm_default_47: "f32[196, 192]" = torch.ops.aten.mm.default(view_215, permute_141);  view_215 = permute_141 = None
        add_tensor_47: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg194_1, mm_default_47);  arg194_1 = mm_default_47 = None
        view_216: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_47, [1, 196, 192]);  add_tensor_47 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        mul_103: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg184_1, view_216);  arg184_1 = view_216 = None
        add_95: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_90, mul_103);  add_90 = mul_103 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        clone_43: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_95, memory_format = torch.contiguous_format)
        var_mean_21 = torch.ops.aten.var_mean.correction(clone_43, [2], correction = 0, keepdim = True)
        getitem_42: "f32[1, 196, 1]" = var_mean_21[0]
        getitem_43: "f32[1, 196, 1]" = var_mean_21[1];  var_mean_21 = None
        sub_32: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_43, getitem_43);  clone_43 = getitem_43 = None
        add_96: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_42, 1e-06);  getitem_42 = None
        rsqrt_21: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_96);  add_96 = None
        mul_104: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_32, rsqrt_21);  sub_32 = rsqrt_21 = None
        mul_105: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_104, arg196_1);  mul_104 = arg196_1 = None
        add_97: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_105, arg197_1);  mul_105 = arg197_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_217: "f32[196, 192]" = torch.ops.aten.reshape.default(add_97, [196, 192]);  add_97 = None
        permute_142: "f32[192, 768]" = torch.ops.aten.permute.default(arg198_1, [1, 0]);  arg198_1 = None
        mm_default_46: "f32[196, 768]" = torch.ops.aten.mm.default(view_217, permute_142);  view_217 = permute_142 = None
        add_tensor_46: "f32[196, 768]" = torch.ops.aten.add.Tensor(arg199_1, mm_default_46);  arg199_1 = mm_default_46 = None
        view_218: "f32[1, 196, 768]" = torch.ops.aten.reshape.default(add_tensor_46, [1, 196, 768]);  add_tensor_46 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        mul_106: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_218, 0.5)
        mul_107: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_218, 0.7071067811865476);  view_218 = None
        erf_10: "f32[1, 196, 768]" = torch.ops.aten.erf.default(mul_107);  mul_107 = None
        add_98: "f32[1, 196, 768]" = torch.ops.aten.add.Tensor(erf_10, 1);  erf_10 = None
        mul_108: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(mul_106, add_98);  mul_106 = add_98 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_219: "f32[196, 768]" = torch.ops.aten.reshape.default(mul_108, [196, 768]);  mul_108 = None
        permute_143: "f32[768, 192]" = torch.ops.aten.permute.default(arg200_1, [1, 0]);  arg200_1 = None
        mm_default_45: "f32[196, 192]" = torch.ops.aten.mm.default(view_219, permute_143);  view_219 = permute_143 = None
        add_tensor_45: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg201_1, mm_default_45);  arg201_1 = mm_default_45 = None
        view_220: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_45, [1, 196, 192]);  add_tensor_45 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        mul_109: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg195_1, view_220);  arg195_1 = view_220 = None
        add_99: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_95, mul_109);  add_95 = mul_109 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        clone_44: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_99, memory_format = torch.contiguous_format)
        var_mean_22 = torch.ops.aten.var_mean.correction(clone_44, [2], correction = 0, keepdim = True)
        getitem_44: "f32[1, 196, 1]" = var_mean_22[0]
        getitem_45: "f32[1, 196, 1]" = var_mean_22[1];  var_mean_22 = None
        sub_33: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_44, getitem_45);  clone_44 = getitem_45 = None
        add_100: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_44, 1e-06);  getitem_44 = None
        rsqrt_22: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_100);  add_100 = None
        mul_110: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_33, rsqrt_22);  sub_33 = rsqrt_22 = None
        mul_111: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_110, arg203_1);  mul_110 = arg203_1 = None
        add_101: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_111, arg204_1);  mul_111 = arg204_1 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:167 in forward, code: qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        view_221: "f32[196, 192]" = torch.ops.aten.reshape.default(add_101, [196, 192]);  add_101 = None
        permute_144: "f32[192, 576]" = torch.ops.aten.permute.default(arg205_1, [1, 0]);  arg205_1 = None
        addmm_44: "f32[196, 576]" = torch.ops.aten.addmm.default(arg206_1, view_221, permute_144);  arg206_1 = view_221 = permute_144 = None
        view_222: "f32[1, 196, 576]" = torch.ops.aten.reshape.default(addmm_44, [1, 196, 576]);  addmm_44 = None
        view_223: "f32[1, 196, 3, 4, 48]" = torch.ops.aten.reshape.default(view_222, [1, 196, 3, 4, 48]);  view_222 = None
        permute_145: "f32[3, 1, 4, 196, 48]" = torch.ops.aten.permute.default(view_223, [2, 0, 3, 1, 4]);  view_223 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_33: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_145, 0, 0)
        mul_112: "f32[1, 4, 196, 48]" = torch.ops.aten.mul.Tensor(select_33, 0.14433756729740643);  select_33 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        expand_44: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(mul_112, [1, 4, 196, 48]);  mul_112 = None
        view_224: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_44, [4, 196, 48]);  expand_44 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_34: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_145, 0, 1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        permute_146: "f32[1, 4, 48, 196]" = torch.ops.aten.permute.default(select_34, [0, 1, 3, 2]);  select_34 = None
        expand_45: "f32[1, 4, 48, 196]" = torch.ops.aten.expand.default(permute_146, [1, 4, 48, 196]);  permute_146 = None
        view_225: "f32[4, 48, 196]" = torch.ops.aten.reshape.default(expand_45, [4, 48, 196]);  expand_45 = None
        bmm_22: "f32[4, 196, 196]" = torch.ops.aten.bmm.default(view_224, view_225);  view_224 = view_225 = None
        view_226: "f32[1, 4, 196, 196]" = torch.ops.aten.reshape.default(bmm_22, [1, 4, 196, 196]);  bmm_22 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_147: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(view_226, [0, 2, 3, 1]);  view_226 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_227: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_147, [38416, 4]);  permute_147 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_148: "f32[4, 4]" = torch.ops.aten.permute.default(arg207_1, [1, 0]);  arg207_1 = None
        mm_22: "f32[38416, 4]" = torch.ops.aten.mm.default(view_227, permute_148);  view_227 = permute_148 = None
        add_102: "f32[38416, 4]" = torch.ops.aten.add.Tensor(mm_22, arg208_1);  mm_22 = arg208_1 = None
        view_228: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(add_102, [1, 196, 196, 4]);  add_102 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_149: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_228, [0, 3, 1, 2]);  view_228 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        clone_45: "f32[1, 4, 196, 196]" = torch.ops.aten.clone.default(permute_149, memory_format = torch.contiguous_format);  permute_149 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_12 = torch.ops.prims.prepare_softmax_online.default(clone_45, -1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        getitem_138: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_12[0]
        getitem_139: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_12[1];  prepare_softmax_online_default_12 = None
        sub_tensor_12: "f32[1, 4, 196, 196]" = torch.ops.aten.sub.Tensor(clone_45, getitem_138);  clone_45 = getitem_138 = None
        exp_default_12: "f32[1, 4, 196, 196]" = torch.ops.aten.exp.default(sub_tensor_12);  sub_tensor_12 = None
        div_11: "f32[1, 4, 196, 196]" = torch.ops.aten.div.Tensor(exp_default_12, getitem_139);  exp_default_12 = getitem_139 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_150: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(div_11, [0, 2, 3, 1]);  div_11 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_229: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_150, [38416, 4]);  permute_150 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_151: "f32[4, 4]" = torch.ops.aten.permute.default(arg209_1, [1, 0]);  arg209_1 = None
        addmm_default_12: "f32[38416, 4]" = torch.ops.aten.addmm.default(arg210_1, view_229, permute_151);  arg210_1 = view_229 = permute_151 = None
        view_230: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(addmm_default_12, [1, 196, 196, 4]);  addmm_default_12 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_152: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_230, [0, 3, 1, 2]);  view_230 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_46: "f32[1, 4, 196, 196]" = torch.ops.aten.expand.default(permute_152, [1, 4, 196, 196]);  permute_152 = None
        view_231: "f32[4, 196, 196]" = torch.ops.aten.reshape.default(expand_46, [4, 196, 196]);  expand_46 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_35: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_145, 0, 2);  permute_145 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_47: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(select_35, [1, 4, 196, 48]);  select_35 = None
        view_232: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_47, [4, 196, 48]);  expand_47 = None
        bmm_23: "f32[4, 196, 48]" = torch.ops.aten.bmm.default(view_231, view_232);  view_231 = view_232 = None
        view_233: "f32[1, 4, 196, 48]" = torch.ops.aten.reshape.default(bmm_23, [1, 4, 196, 48]);  bmm_23 = None
        permute_153: "f32[1, 196, 4, 48]" = torch.ops.aten.permute.default(view_233, [0, 2, 1, 3]);  view_233 = None
        clone_46: "f32[1, 196, 4, 48]" = torch.ops.aten.clone.default(permute_153, memory_format = torch.contiguous_format);  permute_153 = None
        view_234: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(clone_46, [1, 196, 192]);  clone_46 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:180 in forward, code: x = self.proj(x)
        view_235: "f32[196, 192]" = torch.ops.aten.reshape.default(view_234, [196, 192]);  view_234 = None
        permute_154: "f32[192, 192]" = torch.ops.aten.permute.default(arg211_1, [1, 0]);  arg211_1 = None
        mm_default_44: "f32[196, 192]" = torch.ops.aten.mm.default(view_235, permute_154);  view_235 = permute_154 = None
        add_tensor_44: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg212_1, mm_default_44);  arg212_1 = mm_default_44 = None
        view_236: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_44, [1, 196, 192]);  add_tensor_44 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        mul_113: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg202_1, view_236);  arg202_1 = view_236 = None
        add_104: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_99, mul_113);  add_99 = mul_113 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        clone_47: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_104, memory_format = torch.contiguous_format)
        var_mean_23 = torch.ops.aten.var_mean.correction(clone_47, [2], correction = 0, keepdim = True)
        getitem_46: "f32[1, 196, 1]" = var_mean_23[0]
        getitem_47: "f32[1, 196, 1]" = var_mean_23[1];  var_mean_23 = None
        sub_35: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_47, getitem_47);  clone_47 = getitem_47 = None
        add_105: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_46, 1e-06);  getitem_46 = None
        rsqrt_23: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_105);  add_105 = None
        mul_114: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_35, rsqrt_23);  sub_35 = rsqrt_23 = None
        mul_115: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_114, arg214_1);  mul_114 = arg214_1 = None
        add_106: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_115, arg215_1);  mul_115 = arg215_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_237: "f32[196, 192]" = torch.ops.aten.reshape.default(add_106, [196, 192]);  add_106 = None
        permute_155: "f32[192, 768]" = torch.ops.aten.permute.default(arg216_1, [1, 0]);  arg216_1 = None
        mm_default_43: "f32[196, 768]" = torch.ops.aten.mm.default(view_237, permute_155);  view_237 = permute_155 = None
        add_tensor_43: "f32[196, 768]" = torch.ops.aten.add.Tensor(arg217_1, mm_default_43);  arg217_1 = mm_default_43 = None
        view_238: "f32[1, 196, 768]" = torch.ops.aten.reshape.default(add_tensor_43, [1, 196, 768]);  add_tensor_43 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        mul_116: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_238, 0.5)
        mul_117: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_238, 0.7071067811865476);  view_238 = None
        erf_11: "f32[1, 196, 768]" = torch.ops.aten.erf.default(mul_117);  mul_117 = None
        add_107: "f32[1, 196, 768]" = torch.ops.aten.add.Tensor(erf_11, 1);  erf_11 = None
        mul_118: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(mul_116, add_107);  mul_116 = add_107 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_239: "f32[196, 768]" = torch.ops.aten.reshape.default(mul_118, [196, 768]);  mul_118 = None
        permute_156: "f32[768, 192]" = torch.ops.aten.permute.default(arg218_1, [1, 0]);  arg218_1 = None
        mm_default_42: "f32[196, 192]" = torch.ops.aten.mm.default(view_239, permute_156);  view_239 = permute_156 = None
        add_tensor_42: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg219_1, mm_default_42);  arg219_1 = mm_default_42 = None
        view_240: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_42, [1, 196, 192]);  add_tensor_42 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        mul_119: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg213_1, view_240);  arg213_1 = view_240 = None
        add_108: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_104, mul_119);  add_104 = mul_119 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        clone_48: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_108, memory_format = torch.contiguous_format)
        var_mean_24 = torch.ops.aten.var_mean.correction(clone_48, [2], correction = 0, keepdim = True)
        getitem_48: "f32[1, 196, 1]" = var_mean_24[0]
        getitem_49: "f32[1, 196, 1]" = var_mean_24[1];  var_mean_24 = None
        sub_36: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_48, getitem_49);  clone_48 = getitem_49 = None
        add_109: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_48, 1e-06);  getitem_48 = None
        rsqrt_24: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_109);  add_109 = None
        mul_120: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_36, rsqrt_24);  sub_36 = rsqrt_24 = None
        mul_121: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_120, arg221_1);  mul_120 = arg221_1 = None
        add_110: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_121, arg222_1);  mul_121 = arg222_1 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:167 in forward, code: qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        view_241: "f32[196, 192]" = torch.ops.aten.reshape.default(add_110, [196, 192]);  add_110 = None
        permute_157: "f32[192, 576]" = torch.ops.aten.permute.default(arg223_1, [1, 0]);  arg223_1 = None
        addmm_48: "f32[196, 576]" = torch.ops.aten.addmm.default(arg224_1, view_241, permute_157);  arg224_1 = view_241 = permute_157 = None
        view_242: "f32[1, 196, 576]" = torch.ops.aten.reshape.default(addmm_48, [1, 196, 576]);  addmm_48 = None
        view_243: "f32[1, 196, 3, 4, 48]" = torch.ops.aten.reshape.default(view_242, [1, 196, 3, 4, 48]);  view_242 = None
        permute_158: "f32[3, 1, 4, 196, 48]" = torch.ops.aten.permute.default(view_243, [2, 0, 3, 1, 4]);  view_243 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_36: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_158, 0, 0)
        mul_122: "f32[1, 4, 196, 48]" = torch.ops.aten.mul.Tensor(select_36, 0.14433756729740643);  select_36 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        expand_48: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(mul_122, [1, 4, 196, 48]);  mul_122 = None
        view_244: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_48, [4, 196, 48]);  expand_48 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_37: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_158, 0, 1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        permute_159: "f32[1, 4, 48, 196]" = torch.ops.aten.permute.default(select_37, [0, 1, 3, 2]);  select_37 = None
        expand_49: "f32[1, 4, 48, 196]" = torch.ops.aten.expand.default(permute_159, [1, 4, 48, 196]);  permute_159 = None
        view_245: "f32[4, 48, 196]" = torch.ops.aten.reshape.default(expand_49, [4, 48, 196]);  expand_49 = None
        bmm_24: "f32[4, 196, 196]" = torch.ops.aten.bmm.default(view_244, view_245);  view_244 = view_245 = None
        view_246: "f32[1, 4, 196, 196]" = torch.ops.aten.reshape.default(bmm_24, [1, 4, 196, 196]);  bmm_24 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_160: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(view_246, [0, 2, 3, 1]);  view_246 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_247: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_160, [38416, 4]);  permute_160 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_161: "f32[4, 4]" = torch.ops.aten.permute.default(arg225_1, [1, 0]);  arg225_1 = None
        mm_24: "f32[38416, 4]" = torch.ops.aten.mm.default(view_247, permute_161);  view_247 = permute_161 = None
        add_111: "f32[38416, 4]" = torch.ops.aten.add.Tensor(mm_24, arg226_1);  mm_24 = arg226_1 = None
        view_248: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(add_111, [1, 196, 196, 4]);  add_111 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_162: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_248, [0, 3, 1, 2]);  view_248 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        clone_49: "f32[1, 4, 196, 196]" = torch.ops.aten.clone.default(permute_162, memory_format = torch.contiguous_format);  permute_162 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_11 = torch.ops.prims.prepare_softmax_online.default(clone_49, -1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        getitem_136: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_11[0]
        getitem_137: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_11[1];  prepare_softmax_online_default_11 = None
        sub_tensor_11: "f32[1, 4, 196, 196]" = torch.ops.aten.sub.Tensor(clone_49, getitem_136);  clone_49 = getitem_136 = None
        exp_default_11: "f32[1, 4, 196, 196]" = torch.ops.aten.exp.default(sub_tensor_11);  sub_tensor_11 = None
        div_12: "f32[1, 4, 196, 196]" = torch.ops.aten.div.Tensor(exp_default_11, getitem_137);  exp_default_11 = getitem_137 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_163: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(div_12, [0, 2, 3, 1]);  div_12 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_249: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_163, [38416, 4]);  permute_163 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_164: "f32[4, 4]" = torch.ops.aten.permute.default(arg227_1, [1, 0]);  arg227_1 = None
        addmm_default_11: "f32[38416, 4]" = torch.ops.aten.addmm.default(arg228_1, view_249, permute_164);  arg228_1 = view_249 = permute_164 = None
        view_250: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(addmm_default_11, [1, 196, 196, 4]);  addmm_default_11 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_165: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_250, [0, 3, 1, 2]);  view_250 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_50: "f32[1, 4, 196, 196]" = torch.ops.aten.expand.default(permute_165, [1, 4, 196, 196]);  permute_165 = None
        view_251: "f32[4, 196, 196]" = torch.ops.aten.reshape.default(expand_50, [4, 196, 196]);  expand_50 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_38: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_158, 0, 2);  permute_158 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_51: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(select_38, [1, 4, 196, 48]);  select_38 = None
        view_252: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_51, [4, 196, 48]);  expand_51 = None
        bmm_25: "f32[4, 196, 48]" = torch.ops.aten.bmm.default(view_251, view_252);  view_251 = view_252 = None
        view_253: "f32[1, 4, 196, 48]" = torch.ops.aten.reshape.default(bmm_25, [1, 4, 196, 48]);  bmm_25 = None
        permute_166: "f32[1, 196, 4, 48]" = torch.ops.aten.permute.default(view_253, [0, 2, 1, 3]);  view_253 = None
        clone_50: "f32[1, 196, 4, 48]" = torch.ops.aten.clone.default(permute_166, memory_format = torch.contiguous_format);  permute_166 = None
        view_254: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(clone_50, [1, 196, 192]);  clone_50 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:180 in forward, code: x = self.proj(x)
        view_255: "f32[196, 192]" = torch.ops.aten.reshape.default(view_254, [196, 192]);  view_254 = None
        permute_167: "f32[192, 192]" = torch.ops.aten.permute.default(arg229_1, [1, 0]);  arg229_1 = None
        mm_default_41: "f32[196, 192]" = torch.ops.aten.mm.default(view_255, permute_167);  view_255 = permute_167 = None
        add_tensor_41: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg230_1, mm_default_41);  arg230_1 = mm_default_41 = None
        view_256: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_41, [1, 196, 192]);  add_tensor_41 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        mul_123: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg220_1, view_256);  arg220_1 = view_256 = None
        add_113: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_108, mul_123);  add_108 = mul_123 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        clone_51: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_113, memory_format = torch.contiguous_format)
        var_mean_25 = torch.ops.aten.var_mean.correction(clone_51, [2], correction = 0, keepdim = True)
        getitem_50: "f32[1, 196, 1]" = var_mean_25[0]
        getitem_51: "f32[1, 196, 1]" = var_mean_25[1];  var_mean_25 = None
        sub_38: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_51, getitem_51);  clone_51 = getitem_51 = None
        add_114: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_50, 1e-06);  getitem_50 = None
        rsqrt_25: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_114);  add_114 = None
        mul_124: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_38, rsqrt_25);  sub_38 = rsqrt_25 = None
        mul_125: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_124, arg232_1);  mul_124 = arg232_1 = None
        add_115: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_125, arg233_1);  mul_125 = arg233_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_257: "f32[196, 192]" = torch.ops.aten.reshape.default(add_115, [196, 192]);  add_115 = None
        permute_168: "f32[192, 768]" = torch.ops.aten.permute.default(arg234_1, [1, 0]);  arg234_1 = None
        mm_default_40: "f32[196, 768]" = torch.ops.aten.mm.default(view_257, permute_168);  view_257 = permute_168 = None
        add_tensor_40: "f32[196, 768]" = torch.ops.aten.add.Tensor(arg235_1, mm_default_40);  arg235_1 = mm_default_40 = None
        view_258: "f32[1, 196, 768]" = torch.ops.aten.reshape.default(add_tensor_40, [1, 196, 768]);  add_tensor_40 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        mul_126: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_258, 0.5)
        mul_127: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_258, 0.7071067811865476);  view_258 = None
        erf_12: "f32[1, 196, 768]" = torch.ops.aten.erf.default(mul_127);  mul_127 = None
        add_116: "f32[1, 196, 768]" = torch.ops.aten.add.Tensor(erf_12, 1);  erf_12 = None
        mul_128: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(mul_126, add_116);  mul_126 = add_116 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_259: "f32[196, 768]" = torch.ops.aten.reshape.default(mul_128, [196, 768]);  mul_128 = None
        permute_169: "f32[768, 192]" = torch.ops.aten.permute.default(arg236_1, [1, 0]);  arg236_1 = None
        mm_default_39: "f32[196, 192]" = torch.ops.aten.mm.default(view_259, permute_169);  view_259 = permute_169 = None
        add_tensor_39: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg237_1, mm_default_39);  arg237_1 = mm_default_39 = None
        view_260: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_39, [1, 196, 192]);  add_tensor_39 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        mul_129: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg231_1, view_260);  arg231_1 = view_260 = None
        add_117: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_113, mul_129);  add_113 = mul_129 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        clone_52: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_117, memory_format = torch.contiguous_format)
        var_mean_26 = torch.ops.aten.var_mean.correction(clone_52, [2], correction = 0, keepdim = True)
        getitem_52: "f32[1, 196, 1]" = var_mean_26[0]
        getitem_53: "f32[1, 196, 1]" = var_mean_26[1];  var_mean_26 = None
        sub_39: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_52, getitem_53);  clone_52 = getitem_53 = None
        add_118: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_52, 1e-06);  getitem_52 = None
        rsqrt_26: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_118);  add_118 = None
        mul_130: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_39, rsqrt_26);  sub_39 = rsqrt_26 = None
        mul_131: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_130, arg239_1);  mul_130 = arg239_1 = None
        add_119: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_131, arg240_1);  mul_131 = arg240_1 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:167 in forward, code: qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        view_261: "f32[196, 192]" = torch.ops.aten.reshape.default(add_119, [196, 192]);  add_119 = None
        permute_170: "f32[192, 576]" = torch.ops.aten.permute.default(arg241_1, [1, 0]);  arg241_1 = None
        addmm_52: "f32[196, 576]" = torch.ops.aten.addmm.default(arg242_1, view_261, permute_170);  arg242_1 = view_261 = permute_170 = None
        view_262: "f32[1, 196, 576]" = torch.ops.aten.reshape.default(addmm_52, [1, 196, 576]);  addmm_52 = None
        view_263: "f32[1, 196, 3, 4, 48]" = torch.ops.aten.reshape.default(view_262, [1, 196, 3, 4, 48]);  view_262 = None
        permute_171: "f32[3, 1, 4, 196, 48]" = torch.ops.aten.permute.default(view_263, [2, 0, 3, 1, 4]);  view_263 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_39: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_171, 0, 0)
        mul_132: "f32[1, 4, 196, 48]" = torch.ops.aten.mul.Tensor(select_39, 0.14433756729740643);  select_39 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        expand_52: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(mul_132, [1, 4, 196, 48]);  mul_132 = None
        view_264: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_52, [4, 196, 48]);  expand_52 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_40: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_171, 0, 1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        permute_172: "f32[1, 4, 48, 196]" = torch.ops.aten.permute.default(select_40, [0, 1, 3, 2]);  select_40 = None
        expand_53: "f32[1, 4, 48, 196]" = torch.ops.aten.expand.default(permute_172, [1, 4, 48, 196]);  permute_172 = None
        view_265: "f32[4, 48, 196]" = torch.ops.aten.reshape.default(expand_53, [4, 48, 196]);  expand_53 = None
        bmm_26: "f32[4, 196, 196]" = torch.ops.aten.bmm.default(view_264, view_265);  view_264 = view_265 = None
        view_266: "f32[1, 4, 196, 196]" = torch.ops.aten.reshape.default(bmm_26, [1, 4, 196, 196]);  bmm_26 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_173: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(view_266, [0, 2, 3, 1]);  view_266 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_267: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_173, [38416, 4]);  permute_173 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_174: "f32[4, 4]" = torch.ops.aten.permute.default(arg243_1, [1, 0]);  arg243_1 = None
        mm_26: "f32[38416, 4]" = torch.ops.aten.mm.default(view_267, permute_174);  view_267 = permute_174 = None
        add_120: "f32[38416, 4]" = torch.ops.aten.add.Tensor(mm_26, arg244_1);  mm_26 = arg244_1 = None
        view_268: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(add_120, [1, 196, 196, 4]);  add_120 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_175: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_268, [0, 3, 1, 2]);  view_268 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        clone_53: "f32[1, 4, 196, 196]" = torch.ops.aten.clone.default(permute_175, memory_format = torch.contiguous_format);  permute_175 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_10 = torch.ops.prims.prepare_softmax_online.default(clone_53, -1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        getitem_134: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_10[0]
        getitem_135: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_10[1];  prepare_softmax_online_default_10 = None
        sub_tensor_10: "f32[1, 4, 196, 196]" = torch.ops.aten.sub.Tensor(clone_53, getitem_134);  clone_53 = getitem_134 = None
        exp_default_10: "f32[1, 4, 196, 196]" = torch.ops.aten.exp.default(sub_tensor_10);  sub_tensor_10 = None
        div_13: "f32[1, 4, 196, 196]" = torch.ops.aten.div.Tensor(exp_default_10, getitem_135);  exp_default_10 = getitem_135 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_176: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(div_13, [0, 2, 3, 1]);  div_13 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_269: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_176, [38416, 4]);  permute_176 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_177: "f32[4, 4]" = torch.ops.aten.permute.default(arg245_1, [1, 0]);  arg245_1 = None
        addmm_default_10: "f32[38416, 4]" = torch.ops.aten.addmm.default(arg246_1, view_269, permute_177);  arg246_1 = view_269 = permute_177 = None
        view_270: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(addmm_default_10, [1, 196, 196, 4]);  addmm_default_10 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_178: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_270, [0, 3, 1, 2]);  view_270 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_54: "f32[1, 4, 196, 196]" = torch.ops.aten.expand.default(permute_178, [1, 4, 196, 196]);  permute_178 = None
        view_271: "f32[4, 196, 196]" = torch.ops.aten.reshape.default(expand_54, [4, 196, 196]);  expand_54 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_41: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_171, 0, 2);  permute_171 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_55: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(select_41, [1, 4, 196, 48]);  select_41 = None
        view_272: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_55, [4, 196, 48]);  expand_55 = None
        bmm_27: "f32[4, 196, 48]" = torch.ops.aten.bmm.default(view_271, view_272);  view_271 = view_272 = None
        view_273: "f32[1, 4, 196, 48]" = torch.ops.aten.reshape.default(bmm_27, [1, 4, 196, 48]);  bmm_27 = None
        permute_179: "f32[1, 196, 4, 48]" = torch.ops.aten.permute.default(view_273, [0, 2, 1, 3]);  view_273 = None
        clone_54: "f32[1, 196, 4, 48]" = torch.ops.aten.clone.default(permute_179, memory_format = torch.contiguous_format);  permute_179 = None
        view_274: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(clone_54, [1, 196, 192]);  clone_54 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:180 in forward, code: x = self.proj(x)
        view_275: "f32[196, 192]" = torch.ops.aten.reshape.default(view_274, [196, 192]);  view_274 = None
        permute_180: "f32[192, 192]" = torch.ops.aten.permute.default(arg247_1, [1, 0]);  arg247_1 = None
        mm_default_38: "f32[196, 192]" = torch.ops.aten.mm.default(view_275, permute_180);  view_275 = permute_180 = None
        add_tensor_38: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg248_1, mm_default_38);  arg248_1 = mm_default_38 = None
        view_276: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_38, [1, 196, 192]);  add_tensor_38 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        mul_133: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg238_1, view_276);  arg238_1 = view_276 = None
        add_122: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_117, mul_133);  add_117 = mul_133 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        clone_55: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_122, memory_format = torch.contiguous_format)
        var_mean_27 = torch.ops.aten.var_mean.correction(clone_55, [2], correction = 0, keepdim = True)
        getitem_54: "f32[1, 196, 1]" = var_mean_27[0]
        getitem_55: "f32[1, 196, 1]" = var_mean_27[1];  var_mean_27 = None
        sub_41: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_55, getitem_55);  clone_55 = getitem_55 = None
        add_123: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_54, 1e-06);  getitem_54 = None
        rsqrt_27: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_123);  add_123 = None
        mul_134: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_41, rsqrt_27);  sub_41 = rsqrt_27 = None
        mul_135: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_134, arg250_1);  mul_134 = arg250_1 = None
        add_124: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_135, arg251_1);  mul_135 = arg251_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_277: "f32[196, 192]" = torch.ops.aten.reshape.default(add_124, [196, 192]);  add_124 = None
        permute_181: "f32[192, 768]" = torch.ops.aten.permute.default(arg252_1, [1, 0]);  arg252_1 = None
        mm_default_37: "f32[196, 768]" = torch.ops.aten.mm.default(view_277, permute_181);  view_277 = permute_181 = None
        add_tensor_37: "f32[196, 768]" = torch.ops.aten.add.Tensor(arg253_1, mm_default_37);  arg253_1 = mm_default_37 = None
        view_278: "f32[1, 196, 768]" = torch.ops.aten.reshape.default(add_tensor_37, [1, 196, 768]);  add_tensor_37 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        mul_136: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_278, 0.5)
        mul_137: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_278, 0.7071067811865476);  view_278 = None
        erf_13: "f32[1, 196, 768]" = torch.ops.aten.erf.default(mul_137);  mul_137 = None
        add_125: "f32[1, 196, 768]" = torch.ops.aten.add.Tensor(erf_13, 1);  erf_13 = None
        mul_138: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(mul_136, add_125);  mul_136 = add_125 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_279: "f32[196, 768]" = torch.ops.aten.reshape.default(mul_138, [196, 768]);  mul_138 = None
        permute_182: "f32[768, 192]" = torch.ops.aten.permute.default(arg254_1, [1, 0]);  arg254_1 = None
        mm_default_36: "f32[196, 192]" = torch.ops.aten.mm.default(view_279, permute_182);  view_279 = permute_182 = None
        add_tensor_36: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg255_1, mm_default_36);  arg255_1 = mm_default_36 = None
        view_280: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_36, [1, 196, 192]);  add_tensor_36 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        mul_139: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg249_1, view_280);  arg249_1 = view_280 = None
        add_126: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_122, mul_139);  add_122 = mul_139 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        clone_56: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_126, memory_format = torch.contiguous_format)
        var_mean_28 = torch.ops.aten.var_mean.correction(clone_56, [2], correction = 0, keepdim = True)
        getitem_56: "f32[1, 196, 1]" = var_mean_28[0]
        getitem_57: "f32[1, 196, 1]" = var_mean_28[1];  var_mean_28 = None
        sub_42: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_56, getitem_57);  clone_56 = getitem_57 = None
        add_127: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_56, 1e-06);  getitem_56 = None
        rsqrt_28: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_127);  add_127 = None
        mul_140: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_42, rsqrt_28);  sub_42 = rsqrt_28 = None
        mul_141: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_140, arg257_1);  mul_140 = arg257_1 = None
        add_128: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_141, arg258_1);  mul_141 = arg258_1 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:167 in forward, code: qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        view_281: "f32[196, 192]" = torch.ops.aten.reshape.default(add_128, [196, 192]);  add_128 = None
        permute_183: "f32[192, 576]" = torch.ops.aten.permute.default(arg259_1, [1, 0]);  arg259_1 = None
        addmm_56: "f32[196, 576]" = torch.ops.aten.addmm.default(arg260_1, view_281, permute_183);  arg260_1 = view_281 = permute_183 = None
        view_282: "f32[1, 196, 576]" = torch.ops.aten.reshape.default(addmm_56, [1, 196, 576]);  addmm_56 = None
        view_283: "f32[1, 196, 3, 4, 48]" = torch.ops.aten.reshape.default(view_282, [1, 196, 3, 4, 48]);  view_282 = None
        permute_184: "f32[3, 1, 4, 196, 48]" = torch.ops.aten.permute.default(view_283, [2, 0, 3, 1, 4]);  view_283 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_42: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_184, 0, 0)
        mul_142: "f32[1, 4, 196, 48]" = torch.ops.aten.mul.Tensor(select_42, 0.14433756729740643);  select_42 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        expand_56: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(mul_142, [1, 4, 196, 48]);  mul_142 = None
        view_284: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_56, [4, 196, 48]);  expand_56 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_43: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_184, 0, 1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        permute_185: "f32[1, 4, 48, 196]" = torch.ops.aten.permute.default(select_43, [0, 1, 3, 2]);  select_43 = None
        expand_57: "f32[1, 4, 48, 196]" = torch.ops.aten.expand.default(permute_185, [1, 4, 48, 196]);  permute_185 = None
        view_285: "f32[4, 48, 196]" = torch.ops.aten.reshape.default(expand_57, [4, 48, 196]);  expand_57 = None
        bmm_28: "f32[4, 196, 196]" = torch.ops.aten.bmm.default(view_284, view_285);  view_284 = view_285 = None
        view_286: "f32[1, 4, 196, 196]" = torch.ops.aten.reshape.default(bmm_28, [1, 4, 196, 196]);  bmm_28 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_186: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(view_286, [0, 2, 3, 1]);  view_286 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_287: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_186, [38416, 4]);  permute_186 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_187: "f32[4, 4]" = torch.ops.aten.permute.default(arg261_1, [1, 0]);  arg261_1 = None
        mm_28: "f32[38416, 4]" = torch.ops.aten.mm.default(view_287, permute_187);  view_287 = permute_187 = None
        add_129: "f32[38416, 4]" = torch.ops.aten.add.Tensor(mm_28, arg262_1);  mm_28 = arg262_1 = None
        view_288: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(add_129, [1, 196, 196, 4]);  add_129 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_188: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_288, [0, 3, 1, 2]);  view_288 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        clone_57: "f32[1, 4, 196, 196]" = torch.ops.aten.clone.default(permute_188, memory_format = torch.contiguous_format);  permute_188 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_9 = torch.ops.prims.prepare_softmax_online.default(clone_57, -1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        getitem_132: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_9[0]
        getitem_133: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_9[1];  prepare_softmax_online_default_9 = None
        sub_tensor_9: "f32[1, 4, 196, 196]" = torch.ops.aten.sub.Tensor(clone_57, getitem_132);  clone_57 = getitem_132 = None
        exp_default_9: "f32[1, 4, 196, 196]" = torch.ops.aten.exp.default(sub_tensor_9);  sub_tensor_9 = None
        div_14: "f32[1, 4, 196, 196]" = torch.ops.aten.div.Tensor(exp_default_9, getitem_133);  exp_default_9 = getitem_133 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_189: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(div_14, [0, 2, 3, 1]);  div_14 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_289: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_189, [38416, 4]);  permute_189 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_190: "f32[4, 4]" = torch.ops.aten.permute.default(arg263_1, [1, 0]);  arg263_1 = None
        addmm_default_9: "f32[38416, 4]" = torch.ops.aten.addmm.default(arg264_1, view_289, permute_190);  arg264_1 = view_289 = permute_190 = None
        view_290: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(addmm_default_9, [1, 196, 196, 4]);  addmm_default_9 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_191: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_290, [0, 3, 1, 2]);  view_290 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_58: "f32[1, 4, 196, 196]" = torch.ops.aten.expand.default(permute_191, [1, 4, 196, 196]);  permute_191 = None
        view_291: "f32[4, 196, 196]" = torch.ops.aten.reshape.default(expand_58, [4, 196, 196]);  expand_58 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_44: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_184, 0, 2);  permute_184 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_59: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(select_44, [1, 4, 196, 48]);  select_44 = None
        view_292: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_59, [4, 196, 48]);  expand_59 = None
        bmm_29: "f32[4, 196, 48]" = torch.ops.aten.bmm.default(view_291, view_292);  view_291 = view_292 = None
        view_293: "f32[1, 4, 196, 48]" = torch.ops.aten.reshape.default(bmm_29, [1, 4, 196, 48]);  bmm_29 = None
        permute_192: "f32[1, 196, 4, 48]" = torch.ops.aten.permute.default(view_293, [0, 2, 1, 3]);  view_293 = None
        clone_58: "f32[1, 196, 4, 48]" = torch.ops.aten.clone.default(permute_192, memory_format = torch.contiguous_format);  permute_192 = None
        view_294: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(clone_58, [1, 196, 192]);  clone_58 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:180 in forward, code: x = self.proj(x)
        view_295: "f32[196, 192]" = torch.ops.aten.reshape.default(view_294, [196, 192]);  view_294 = None
        permute_193: "f32[192, 192]" = torch.ops.aten.permute.default(arg265_1, [1, 0]);  arg265_1 = None
        mm_default_35: "f32[196, 192]" = torch.ops.aten.mm.default(view_295, permute_193);  view_295 = permute_193 = None
        add_tensor_35: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg266_1, mm_default_35);  arg266_1 = mm_default_35 = None
        view_296: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_35, [1, 196, 192]);  add_tensor_35 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        mul_143: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg256_1, view_296);  arg256_1 = view_296 = None
        add_131: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_126, mul_143);  add_126 = mul_143 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        clone_59: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_131, memory_format = torch.contiguous_format)
        var_mean_29 = torch.ops.aten.var_mean.correction(clone_59, [2], correction = 0, keepdim = True)
        getitem_58: "f32[1, 196, 1]" = var_mean_29[0]
        getitem_59: "f32[1, 196, 1]" = var_mean_29[1];  var_mean_29 = None
        sub_44: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_59, getitem_59);  clone_59 = getitem_59 = None
        add_132: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_58, 1e-06);  getitem_58 = None
        rsqrt_29: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_132);  add_132 = None
        mul_144: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_44, rsqrt_29);  sub_44 = rsqrt_29 = None
        mul_145: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_144, arg268_1);  mul_144 = arg268_1 = None
        add_133: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_145, arg269_1);  mul_145 = arg269_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_297: "f32[196, 192]" = torch.ops.aten.reshape.default(add_133, [196, 192]);  add_133 = None
        permute_194: "f32[192, 768]" = torch.ops.aten.permute.default(arg270_1, [1, 0]);  arg270_1 = None
        mm_default_34: "f32[196, 768]" = torch.ops.aten.mm.default(view_297, permute_194);  view_297 = permute_194 = None
        add_tensor_34: "f32[196, 768]" = torch.ops.aten.add.Tensor(arg271_1, mm_default_34);  arg271_1 = mm_default_34 = None
        view_298: "f32[1, 196, 768]" = torch.ops.aten.reshape.default(add_tensor_34, [1, 196, 768]);  add_tensor_34 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        mul_146: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_298, 0.5)
        mul_147: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_298, 0.7071067811865476);  view_298 = None
        erf_14: "f32[1, 196, 768]" = torch.ops.aten.erf.default(mul_147);  mul_147 = None
        add_134: "f32[1, 196, 768]" = torch.ops.aten.add.Tensor(erf_14, 1);  erf_14 = None
        mul_148: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(mul_146, add_134);  mul_146 = add_134 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_299: "f32[196, 768]" = torch.ops.aten.reshape.default(mul_148, [196, 768]);  mul_148 = None
        permute_195: "f32[768, 192]" = torch.ops.aten.permute.default(arg272_1, [1, 0]);  arg272_1 = None
        mm_default_33: "f32[196, 192]" = torch.ops.aten.mm.default(view_299, permute_195);  view_299 = permute_195 = None
        add_tensor_33: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg273_1, mm_default_33);  arg273_1 = mm_default_33 = None
        view_300: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_33, [1, 196, 192]);  add_tensor_33 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        mul_149: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg267_1, view_300);  arg267_1 = view_300 = None
        add_135: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_131, mul_149);  add_131 = mul_149 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        clone_60: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_135, memory_format = torch.contiguous_format)
        var_mean_30 = torch.ops.aten.var_mean.correction(clone_60, [2], correction = 0, keepdim = True)
        getitem_60: "f32[1, 196, 1]" = var_mean_30[0]
        getitem_61: "f32[1, 196, 1]" = var_mean_30[1];  var_mean_30 = None
        sub_45: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_60, getitem_61);  clone_60 = getitem_61 = None
        add_136: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_60, 1e-06);  getitem_60 = None
        rsqrt_30: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_136);  add_136 = None
        mul_150: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_45, rsqrt_30);  sub_45 = rsqrt_30 = None
        mul_151: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_150, arg275_1);  mul_150 = arg275_1 = None
        add_137: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_151, arg276_1);  mul_151 = arg276_1 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:167 in forward, code: qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        view_301: "f32[196, 192]" = torch.ops.aten.reshape.default(add_137, [196, 192]);  add_137 = None
        permute_196: "f32[192, 576]" = torch.ops.aten.permute.default(arg277_1, [1, 0]);  arg277_1 = None
        addmm_60: "f32[196, 576]" = torch.ops.aten.addmm.default(arg278_1, view_301, permute_196);  arg278_1 = view_301 = permute_196 = None
        view_302: "f32[1, 196, 576]" = torch.ops.aten.reshape.default(addmm_60, [1, 196, 576]);  addmm_60 = None
        view_303: "f32[1, 196, 3, 4, 48]" = torch.ops.aten.reshape.default(view_302, [1, 196, 3, 4, 48]);  view_302 = None
        permute_197: "f32[3, 1, 4, 196, 48]" = torch.ops.aten.permute.default(view_303, [2, 0, 3, 1, 4]);  view_303 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_45: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_197, 0, 0)
        mul_152: "f32[1, 4, 196, 48]" = torch.ops.aten.mul.Tensor(select_45, 0.14433756729740643);  select_45 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        expand_60: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(mul_152, [1, 4, 196, 48]);  mul_152 = None
        view_304: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_60, [4, 196, 48]);  expand_60 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_46: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_197, 0, 1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        permute_198: "f32[1, 4, 48, 196]" = torch.ops.aten.permute.default(select_46, [0, 1, 3, 2]);  select_46 = None
        expand_61: "f32[1, 4, 48, 196]" = torch.ops.aten.expand.default(permute_198, [1, 4, 48, 196]);  permute_198 = None
        view_305: "f32[4, 48, 196]" = torch.ops.aten.reshape.default(expand_61, [4, 48, 196]);  expand_61 = None
        bmm_30: "f32[4, 196, 196]" = torch.ops.aten.bmm.default(view_304, view_305);  view_304 = view_305 = None
        view_306: "f32[1, 4, 196, 196]" = torch.ops.aten.reshape.default(bmm_30, [1, 4, 196, 196]);  bmm_30 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_199: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(view_306, [0, 2, 3, 1]);  view_306 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_307: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_199, [38416, 4]);  permute_199 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_200: "f32[4, 4]" = torch.ops.aten.permute.default(arg279_1, [1, 0]);  arg279_1 = None
        mm_30: "f32[38416, 4]" = torch.ops.aten.mm.default(view_307, permute_200);  view_307 = permute_200 = None
        add_138: "f32[38416, 4]" = torch.ops.aten.add.Tensor(mm_30, arg280_1);  mm_30 = arg280_1 = None
        view_308: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(add_138, [1, 196, 196, 4]);  add_138 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_201: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_308, [0, 3, 1, 2]);  view_308 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        clone_61: "f32[1, 4, 196, 196]" = torch.ops.aten.clone.default(permute_201, memory_format = torch.contiguous_format);  permute_201 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_8 = torch.ops.prims.prepare_softmax_online.default(clone_61, -1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        getitem_130: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_8[0]
        getitem_131: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_8[1];  prepare_softmax_online_default_8 = None
        sub_tensor_8: "f32[1, 4, 196, 196]" = torch.ops.aten.sub.Tensor(clone_61, getitem_130);  clone_61 = getitem_130 = None
        exp_default_8: "f32[1, 4, 196, 196]" = torch.ops.aten.exp.default(sub_tensor_8);  sub_tensor_8 = None
        div_15: "f32[1, 4, 196, 196]" = torch.ops.aten.div.Tensor(exp_default_8, getitem_131);  exp_default_8 = getitem_131 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_202: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(div_15, [0, 2, 3, 1]);  div_15 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_309: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_202, [38416, 4]);  permute_202 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_203: "f32[4, 4]" = torch.ops.aten.permute.default(arg281_1, [1, 0]);  arg281_1 = None
        addmm_default_8: "f32[38416, 4]" = torch.ops.aten.addmm.default(arg282_1, view_309, permute_203);  arg282_1 = view_309 = permute_203 = None
        view_310: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(addmm_default_8, [1, 196, 196, 4]);  addmm_default_8 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_204: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_310, [0, 3, 1, 2]);  view_310 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_62: "f32[1, 4, 196, 196]" = torch.ops.aten.expand.default(permute_204, [1, 4, 196, 196]);  permute_204 = None
        view_311: "f32[4, 196, 196]" = torch.ops.aten.reshape.default(expand_62, [4, 196, 196]);  expand_62 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_47: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_197, 0, 2);  permute_197 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_63: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(select_47, [1, 4, 196, 48]);  select_47 = None
        view_312: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_63, [4, 196, 48]);  expand_63 = None
        bmm_31: "f32[4, 196, 48]" = torch.ops.aten.bmm.default(view_311, view_312);  view_311 = view_312 = None
        view_313: "f32[1, 4, 196, 48]" = torch.ops.aten.reshape.default(bmm_31, [1, 4, 196, 48]);  bmm_31 = None
        permute_205: "f32[1, 196, 4, 48]" = torch.ops.aten.permute.default(view_313, [0, 2, 1, 3]);  view_313 = None
        clone_62: "f32[1, 196, 4, 48]" = torch.ops.aten.clone.default(permute_205, memory_format = torch.contiguous_format);  permute_205 = None
        view_314: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(clone_62, [1, 196, 192]);  clone_62 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:180 in forward, code: x = self.proj(x)
        view_315: "f32[196, 192]" = torch.ops.aten.reshape.default(view_314, [196, 192]);  view_314 = None
        permute_206: "f32[192, 192]" = torch.ops.aten.permute.default(arg283_1, [1, 0]);  arg283_1 = None
        mm_default_32: "f32[196, 192]" = torch.ops.aten.mm.default(view_315, permute_206);  view_315 = permute_206 = None
        add_tensor_32: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg284_1, mm_default_32);  arg284_1 = mm_default_32 = None
        view_316: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_32, [1, 196, 192]);  add_tensor_32 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        mul_153: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg274_1, view_316);  arg274_1 = view_316 = None
        add_140: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_135, mul_153);  add_135 = mul_153 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        clone_63: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_140, memory_format = torch.contiguous_format)
        var_mean_31 = torch.ops.aten.var_mean.correction(clone_63, [2], correction = 0, keepdim = True)
        getitem_62: "f32[1, 196, 1]" = var_mean_31[0]
        getitem_63: "f32[1, 196, 1]" = var_mean_31[1];  var_mean_31 = None
        sub_47: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_63, getitem_63);  clone_63 = getitem_63 = None
        add_141: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_62, 1e-06);  getitem_62 = None
        rsqrt_31: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_141);  add_141 = None
        mul_154: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_47, rsqrt_31);  sub_47 = rsqrt_31 = None
        mul_155: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_154, arg286_1);  mul_154 = arg286_1 = None
        add_142: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_155, arg287_1);  mul_155 = arg287_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_317: "f32[196, 192]" = torch.ops.aten.reshape.default(add_142, [196, 192]);  add_142 = None
        permute_207: "f32[192, 768]" = torch.ops.aten.permute.default(arg288_1, [1, 0]);  arg288_1 = None
        mm_default_31: "f32[196, 768]" = torch.ops.aten.mm.default(view_317, permute_207);  view_317 = permute_207 = None
        add_tensor_31: "f32[196, 768]" = torch.ops.aten.add.Tensor(arg289_1, mm_default_31);  arg289_1 = mm_default_31 = None
        view_318: "f32[1, 196, 768]" = torch.ops.aten.reshape.default(add_tensor_31, [1, 196, 768]);  add_tensor_31 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        mul_156: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_318, 0.5)
        mul_157: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_318, 0.7071067811865476);  view_318 = None
        erf_15: "f32[1, 196, 768]" = torch.ops.aten.erf.default(mul_157);  mul_157 = None
        add_143: "f32[1, 196, 768]" = torch.ops.aten.add.Tensor(erf_15, 1);  erf_15 = None
        mul_158: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(mul_156, add_143);  mul_156 = add_143 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_319: "f32[196, 768]" = torch.ops.aten.reshape.default(mul_158, [196, 768]);  mul_158 = None
        permute_208: "f32[768, 192]" = torch.ops.aten.permute.default(arg290_1, [1, 0]);  arg290_1 = None
        mm_default_30: "f32[196, 192]" = torch.ops.aten.mm.default(view_319, permute_208);  view_319 = permute_208 = None
        add_tensor_30: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg291_1, mm_default_30);  arg291_1 = mm_default_30 = None
        view_320: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_30, [1, 196, 192]);  add_tensor_30 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        mul_159: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg285_1, view_320);  arg285_1 = view_320 = None
        add_144: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_140, mul_159);  add_140 = mul_159 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        clone_64: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_144, memory_format = torch.contiguous_format)
        var_mean_32 = torch.ops.aten.var_mean.correction(clone_64, [2], correction = 0, keepdim = True)
        getitem_64: "f32[1, 196, 1]" = var_mean_32[0]
        getitem_65: "f32[1, 196, 1]" = var_mean_32[1];  var_mean_32 = None
        sub_48: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_64, getitem_65);  clone_64 = getitem_65 = None
        add_145: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_64, 1e-06);  getitem_64 = None
        rsqrt_32: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_145);  add_145 = None
        mul_160: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_48, rsqrt_32);  sub_48 = rsqrt_32 = None
        mul_161: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_160, arg293_1);  mul_160 = arg293_1 = None
        add_146: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_161, arg294_1);  mul_161 = arg294_1 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:167 in forward, code: qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        view_321: "f32[196, 192]" = torch.ops.aten.reshape.default(add_146, [196, 192]);  add_146 = None
        permute_209: "f32[192, 576]" = torch.ops.aten.permute.default(arg295_1, [1, 0]);  arg295_1 = None
        addmm_64: "f32[196, 576]" = torch.ops.aten.addmm.default(arg296_1, view_321, permute_209);  arg296_1 = view_321 = permute_209 = None
        view_322: "f32[1, 196, 576]" = torch.ops.aten.reshape.default(addmm_64, [1, 196, 576]);  addmm_64 = None
        view_323: "f32[1, 196, 3, 4, 48]" = torch.ops.aten.reshape.default(view_322, [1, 196, 3, 4, 48]);  view_322 = None
        permute_210: "f32[3, 1, 4, 196, 48]" = torch.ops.aten.permute.default(view_323, [2, 0, 3, 1, 4]);  view_323 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_48: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_210, 0, 0)
        mul_162: "f32[1, 4, 196, 48]" = torch.ops.aten.mul.Tensor(select_48, 0.14433756729740643);  select_48 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        expand_64: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(mul_162, [1, 4, 196, 48]);  mul_162 = None
        view_324: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_64, [4, 196, 48]);  expand_64 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_49: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_210, 0, 1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        permute_211: "f32[1, 4, 48, 196]" = torch.ops.aten.permute.default(select_49, [0, 1, 3, 2]);  select_49 = None
        expand_65: "f32[1, 4, 48, 196]" = torch.ops.aten.expand.default(permute_211, [1, 4, 48, 196]);  permute_211 = None
        view_325: "f32[4, 48, 196]" = torch.ops.aten.reshape.default(expand_65, [4, 48, 196]);  expand_65 = None
        bmm_32: "f32[4, 196, 196]" = torch.ops.aten.bmm.default(view_324, view_325);  view_324 = view_325 = None
        view_326: "f32[1, 4, 196, 196]" = torch.ops.aten.reshape.default(bmm_32, [1, 4, 196, 196]);  bmm_32 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_212: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(view_326, [0, 2, 3, 1]);  view_326 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_327: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_212, [38416, 4]);  permute_212 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_213: "f32[4, 4]" = torch.ops.aten.permute.default(arg297_1, [1, 0]);  arg297_1 = None
        mm_32: "f32[38416, 4]" = torch.ops.aten.mm.default(view_327, permute_213);  view_327 = permute_213 = None
        add_147: "f32[38416, 4]" = torch.ops.aten.add.Tensor(mm_32, arg298_1);  mm_32 = arg298_1 = None
        view_328: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(add_147, [1, 196, 196, 4]);  add_147 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_214: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_328, [0, 3, 1, 2]);  view_328 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        clone_65: "f32[1, 4, 196, 196]" = torch.ops.aten.clone.default(permute_214, memory_format = torch.contiguous_format);  permute_214 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_7 = torch.ops.prims.prepare_softmax_online.default(clone_65, -1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        getitem_128: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_7[0]
        getitem_129: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_7[1];  prepare_softmax_online_default_7 = None
        sub_tensor_7: "f32[1, 4, 196, 196]" = torch.ops.aten.sub.Tensor(clone_65, getitem_128);  clone_65 = getitem_128 = None
        exp_default_7: "f32[1, 4, 196, 196]" = torch.ops.aten.exp.default(sub_tensor_7);  sub_tensor_7 = None
        div_16: "f32[1, 4, 196, 196]" = torch.ops.aten.div.Tensor(exp_default_7, getitem_129);  exp_default_7 = getitem_129 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_215: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(div_16, [0, 2, 3, 1]);  div_16 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_329: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_215, [38416, 4]);  permute_215 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_216: "f32[4, 4]" = torch.ops.aten.permute.default(arg299_1, [1, 0]);  arg299_1 = None
        addmm_default_7: "f32[38416, 4]" = torch.ops.aten.addmm.default(arg300_1, view_329, permute_216);  arg300_1 = view_329 = permute_216 = None
        view_330: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(addmm_default_7, [1, 196, 196, 4]);  addmm_default_7 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_217: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_330, [0, 3, 1, 2]);  view_330 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_66: "f32[1, 4, 196, 196]" = torch.ops.aten.expand.default(permute_217, [1, 4, 196, 196]);  permute_217 = None
        view_331: "f32[4, 196, 196]" = torch.ops.aten.reshape.default(expand_66, [4, 196, 196]);  expand_66 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_50: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_210, 0, 2);  permute_210 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_67: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(select_50, [1, 4, 196, 48]);  select_50 = None
        view_332: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_67, [4, 196, 48]);  expand_67 = None
        bmm_33: "f32[4, 196, 48]" = torch.ops.aten.bmm.default(view_331, view_332);  view_331 = view_332 = None
        view_333: "f32[1, 4, 196, 48]" = torch.ops.aten.reshape.default(bmm_33, [1, 4, 196, 48]);  bmm_33 = None
        permute_218: "f32[1, 196, 4, 48]" = torch.ops.aten.permute.default(view_333, [0, 2, 1, 3]);  view_333 = None
        clone_66: "f32[1, 196, 4, 48]" = torch.ops.aten.clone.default(permute_218, memory_format = torch.contiguous_format);  permute_218 = None
        view_334: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(clone_66, [1, 196, 192]);  clone_66 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:180 in forward, code: x = self.proj(x)
        view_335: "f32[196, 192]" = torch.ops.aten.reshape.default(view_334, [196, 192]);  view_334 = None
        permute_219: "f32[192, 192]" = torch.ops.aten.permute.default(arg301_1, [1, 0]);  arg301_1 = None
        mm_default_29: "f32[196, 192]" = torch.ops.aten.mm.default(view_335, permute_219);  view_335 = permute_219 = None
        add_tensor_29: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg302_1, mm_default_29);  arg302_1 = mm_default_29 = None
        view_336: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_29, [1, 196, 192]);  add_tensor_29 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        mul_163: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg292_1, view_336);  arg292_1 = view_336 = None
        add_149: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_144, mul_163);  add_144 = mul_163 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        clone_67: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_149, memory_format = torch.contiguous_format)
        var_mean_33 = torch.ops.aten.var_mean.correction(clone_67, [2], correction = 0, keepdim = True)
        getitem_66: "f32[1, 196, 1]" = var_mean_33[0]
        getitem_67: "f32[1, 196, 1]" = var_mean_33[1];  var_mean_33 = None
        sub_50: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_67, getitem_67);  clone_67 = getitem_67 = None
        add_150: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_66, 1e-06);  getitem_66 = None
        rsqrt_33: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_150);  add_150 = None
        mul_164: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_50, rsqrt_33);  sub_50 = rsqrt_33 = None
        mul_165: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_164, arg304_1);  mul_164 = arg304_1 = None
        add_151: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_165, arg305_1);  mul_165 = arg305_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_337: "f32[196, 192]" = torch.ops.aten.reshape.default(add_151, [196, 192]);  add_151 = None
        permute_220: "f32[192, 768]" = torch.ops.aten.permute.default(arg306_1, [1, 0]);  arg306_1 = None
        mm_default_28: "f32[196, 768]" = torch.ops.aten.mm.default(view_337, permute_220);  view_337 = permute_220 = None
        add_tensor_28: "f32[196, 768]" = torch.ops.aten.add.Tensor(arg307_1, mm_default_28);  arg307_1 = mm_default_28 = None
        view_338: "f32[1, 196, 768]" = torch.ops.aten.reshape.default(add_tensor_28, [1, 196, 768]);  add_tensor_28 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        mul_166: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_338, 0.5)
        mul_167: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_338, 0.7071067811865476);  view_338 = None
        erf_16: "f32[1, 196, 768]" = torch.ops.aten.erf.default(mul_167);  mul_167 = None
        add_152: "f32[1, 196, 768]" = torch.ops.aten.add.Tensor(erf_16, 1);  erf_16 = None
        mul_168: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(mul_166, add_152);  mul_166 = add_152 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_339: "f32[196, 768]" = torch.ops.aten.reshape.default(mul_168, [196, 768]);  mul_168 = None
        permute_221: "f32[768, 192]" = torch.ops.aten.permute.default(arg308_1, [1, 0]);  arg308_1 = None
        mm_default_27: "f32[196, 192]" = torch.ops.aten.mm.default(view_339, permute_221);  view_339 = permute_221 = None
        add_tensor_27: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg309_1, mm_default_27);  arg309_1 = mm_default_27 = None
        view_340: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_27, [1, 196, 192]);  add_tensor_27 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        mul_169: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg303_1, view_340);  arg303_1 = view_340 = None
        add_153: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_149, mul_169);  add_149 = mul_169 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        clone_68: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_153, memory_format = torch.contiguous_format)
        var_mean_34 = torch.ops.aten.var_mean.correction(clone_68, [2], correction = 0, keepdim = True)
        getitem_68: "f32[1, 196, 1]" = var_mean_34[0]
        getitem_69: "f32[1, 196, 1]" = var_mean_34[1];  var_mean_34 = None
        sub_51: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_68, getitem_69);  clone_68 = getitem_69 = None
        add_154: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_68, 1e-06);  getitem_68 = None
        rsqrt_34: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_154);  add_154 = None
        mul_170: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_51, rsqrt_34);  sub_51 = rsqrt_34 = None
        mul_171: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_170, arg311_1);  mul_170 = arg311_1 = None
        add_155: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_171, arg312_1);  mul_171 = arg312_1 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:167 in forward, code: qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        view_341: "f32[196, 192]" = torch.ops.aten.reshape.default(add_155, [196, 192]);  add_155 = None
        permute_222: "f32[192, 576]" = torch.ops.aten.permute.default(arg313_1, [1, 0]);  arg313_1 = None
        addmm_68: "f32[196, 576]" = torch.ops.aten.addmm.default(arg314_1, view_341, permute_222);  arg314_1 = view_341 = permute_222 = None
        view_342: "f32[1, 196, 576]" = torch.ops.aten.reshape.default(addmm_68, [1, 196, 576]);  addmm_68 = None
        view_343: "f32[1, 196, 3, 4, 48]" = torch.ops.aten.reshape.default(view_342, [1, 196, 3, 4, 48]);  view_342 = None
        permute_223: "f32[3, 1, 4, 196, 48]" = torch.ops.aten.permute.default(view_343, [2, 0, 3, 1, 4]);  view_343 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_51: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_223, 0, 0)
        mul_172: "f32[1, 4, 196, 48]" = torch.ops.aten.mul.Tensor(select_51, 0.14433756729740643);  select_51 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        expand_68: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(mul_172, [1, 4, 196, 48]);  mul_172 = None
        view_344: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_68, [4, 196, 48]);  expand_68 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_52: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_223, 0, 1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        permute_224: "f32[1, 4, 48, 196]" = torch.ops.aten.permute.default(select_52, [0, 1, 3, 2]);  select_52 = None
        expand_69: "f32[1, 4, 48, 196]" = torch.ops.aten.expand.default(permute_224, [1, 4, 48, 196]);  permute_224 = None
        view_345: "f32[4, 48, 196]" = torch.ops.aten.reshape.default(expand_69, [4, 48, 196]);  expand_69 = None
        bmm_34: "f32[4, 196, 196]" = torch.ops.aten.bmm.default(view_344, view_345);  view_344 = view_345 = None
        view_346: "f32[1, 4, 196, 196]" = torch.ops.aten.reshape.default(bmm_34, [1, 4, 196, 196]);  bmm_34 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_225: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(view_346, [0, 2, 3, 1]);  view_346 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_347: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_225, [38416, 4]);  permute_225 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_226: "f32[4, 4]" = torch.ops.aten.permute.default(arg315_1, [1, 0]);  arg315_1 = None
        mm_34: "f32[38416, 4]" = torch.ops.aten.mm.default(view_347, permute_226);  view_347 = permute_226 = None
        add_156: "f32[38416, 4]" = torch.ops.aten.add.Tensor(mm_34, arg316_1);  mm_34 = arg316_1 = None
        view_348: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(add_156, [1, 196, 196, 4]);  add_156 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_227: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_348, [0, 3, 1, 2]);  view_348 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        clone_69: "f32[1, 4, 196, 196]" = torch.ops.aten.clone.default(permute_227, memory_format = torch.contiguous_format);  permute_227 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_6 = torch.ops.prims.prepare_softmax_online.default(clone_69, -1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        getitem_126: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_6[0]
        getitem_127: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_6[1];  prepare_softmax_online_default_6 = None
        sub_tensor_6: "f32[1, 4, 196, 196]" = torch.ops.aten.sub.Tensor(clone_69, getitem_126);  clone_69 = getitem_126 = None
        exp_default_6: "f32[1, 4, 196, 196]" = torch.ops.aten.exp.default(sub_tensor_6);  sub_tensor_6 = None
        div_17: "f32[1, 4, 196, 196]" = torch.ops.aten.div.Tensor(exp_default_6, getitem_127);  exp_default_6 = getitem_127 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_228: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(div_17, [0, 2, 3, 1]);  div_17 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_349: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_228, [38416, 4]);  permute_228 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_229: "f32[4, 4]" = torch.ops.aten.permute.default(arg317_1, [1, 0]);  arg317_1 = None
        addmm_default_6: "f32[38416, 4]" = torch.ops.aten.addmm.default(arg318_1, view_349, permute_229);  arg318_1 = view_349 = permute_229 = None
        view_350: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(addmm_default_6, [1, 196, 196, 4]);  addmm_default_6 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_230: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_350, [0, 3, 1, 2]);  view_350 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_70: "f32[1, 4, 196, 196]" = torch.ops.aten.expand.default(permute_230, [1, 4, 196, 196]);  permute_230 = None
        view_351: "f32[4, 196, 196]" = torch.ops.aten.reshape.default(expand_70, [4, 196, 196]);  expand_70 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_53: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_223, 0, 2);  permute_223 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_71: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(select_53, [1, 4, 196, 48]);  select_53 = None
        view_352: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_71, [4, 196, 48]);  expand_71 = None
        bmm_35: "f32[4, 196, 48]" = torch.ops.aten.bmm.default(view_351, view_352);  view_351 = view_352 = None
        view_353: "f32[1, 4, 196, 48]" = torch.ops.aten.reshape.default(bmm_35, [1, 4, 196, 48]);  bmm_35 = None
        permute_231: "f32[1, 196, 4, 48]" = torch.ops.aten.permute.default(view_353, [0, 2, 1, 3]);  view_353 = None
        clone_70: "f32[1, 196, 4, 48]" = torch.ops.aten.clone.default(permute_231, memory_format = torch.contiguous_format);  permute_231 = None
        view_354: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(clone_70, [1, 196, 192]);  clone_70 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:180 in forward, code: x = self.proj(x)
        view_355: "f32[196, 192]" = torch.ops.aten.reshape.default(view_354, [196, 192]);  view_354 = None
        permute_232: "f32[192, 192]" = torch.ops.aten.permute.default(arg319_1, [1, 0]);  arg319_1 = None
        mm_default_26: "f32[196, 192]" = torch.ops.aten.mm.default(view_355, permute_232);  view_355 = permute_232 = None
        add_tensor_26: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg320_1, mm_default_26);  arg320_1 = mm_default_26 = None
        view_356: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_26, [1, 196, 192]);  add_tensor_26 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        mul_173: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg310_1, view_356);  arg310_1 = view_356 = None
        add_158: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_153, mul_173);  add_153 = mul_173 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        clone_71: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_158, memory_format = torch.contiguous_format)
        var_mean_35 = torch.ops.aten.var_mean.correction(clone_71, [2], correction = 0, keepdim = True)
        getitem_70: "f32[1, 196, 1]" = var_mean_35[0]
        getitem_71: "f32[1, 196, 1]" = var_mean_35[1];  var_mean_35 = None
        sub_53: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_71, getitem_71);  clone_71 = getitem_71 = None
        add_159: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_70, 1e-06);  getitem_70 = None
        rsqrt_35: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_159);  add_159 = None
        mul_174: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_53, rsqrt_35);  sub_53 = rsqrt_35 = None
        mul_175: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_174, arg322_1);  mul_174 = arg322_1 = None
        add_160: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_175, arg323_1);  mul_175 = arg323_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_357: "f32[196, 192]" = torch.ops.aten.reshape.default(add_160, [196, 192]);  add_160 = None
        permute_233: "f32[192, 768]" = torch.ops.aten.permute.default(arg324_1, [1, 0]);  arg324_1 = None
        mm_default_25: "f32[196, 768]" = torch.ops.aten.mm.default(view_357, permute_233);  view_357 = permute_233 = None
        add_tensor_25: "f32[196, 768]" = torch.ops.aten.add.Tensor(arg325_1, mm_default_25);  arg325_1 = mm_default_25 = None
        view_358: "f32[1, 196, 768]" = torch.ops.aten.reshape.default(add_tensor_25, [1, 196, 768]);  add_tensor_25 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        mul_176: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_358, 0.5)
        mul_177: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_358, 0.7071067811865476);  view_358 = None
        erf_17: "f32[1, 196, 768]" = torch.ops.aten.erf.default(mul_177);  mul_177 = None
        add_161: "f32[1, 196, 768]" = torch.ops.aten.add.Tensor(erf_17, 1);  erf_17 = None
        mul_178: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(mul_176, add_161);  mul_176 = add_161 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_359: "f32[196, 768]" = torch.ops.aten.reshape.default(mul_178, [196, 768]);  mul_178 = None
        permute_234: "f32[768, 192]" = torch.ops.aten.permute.default(arg326_1, [1, 0]);  arg326_1 = None
        mm_default_24: "f32[196, 192]" = torch.ops.aten.mm.default(view_359, permute_234);  view_359 = permute_234 = None
        add_tensor_24: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg327_1, mm_default_24);  arg327_1 = mm_default_24 = None
        view_360: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_24, [1, 196, 192]);  add_tensor_24 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        mul_179: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg321_1, view_360);  arg321_1 = view_360 = None
        add_162: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_158, mul_179);  add_158 = mul_179 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        clone_72: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_162, memory_format = torch.contiguous_format)
        var_mean_36 = torch.ops.aten.var_mean.correction(clone_72, [2], correction = 0, keepdim = True)
        getitem_72: "f32[1, 196, 1]" = var_mean_36[0]
        getitem_73: "f32[1, 196, 1]" = var_mean_36[1];  var_mean_36 = None
        sub_54: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_72, getitem_73);  clone_72 = getitem_73 = None
        add_163: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_72, 1e-06);  getitem_72 = None
        rsqrt_36: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_163);  add_163 = None
        mul_180: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_54, rsqrt_36);  sub_54 = rsqrt_36 = None
        mul_181: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_180, arg329_1);  mul_180 = arg329_1 = None
        add_164: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_181, arg330_1);  mul_181 = arg330_1 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:167 in forward, code: qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        view_361: "f32[196, 192]" = torch.ops.aten.reshape.default(add_164, [196, 192]);  add_164 = None
        permute_235: "f32[192, 576]" = torch.ops.aten.permute.default(arg331_1, [1, 0]);  arg331_1 = None
        addmm_72: "f32[196, 576]" = torch.ops.aten.addmm.default(arg332_1, view_361, permute_235);  arg332_1 = view_361 = permute_235 = None
        view_362: "f32[1, 196, 576]" = torch.ops.aten.reshape.default(addmm_72, [1, 196, 576]);  addmm_72 = None
        view_363: "f32[1, 196, 3, 4, 48]" = torch.ops.aten.reshape.default(view_362, [1, 196, 3, 4, 48]);  view_362 = None
        permute_236: "f32[3, 1, 4, 196, 48]" = torch.ops.aten.permute.default(view_363, [2, 0, 3, 1, 4]);  view_363 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_54: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_236, 0, 0)
        mul_182: "f32[1, 4, 196, 48]" = torch.ops.aten.mul.Tensor(select_54, 0.14433756729740643);  select_54 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        expand_72: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(mul_182, [1, 4, 196, 48]);  mul_182 = None
        view_364: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_72, [4, 196, 48]);  expand_72 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_55: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_236, 0, 1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        permute_237: "f32[1, 4, 48, 196]" = torch.ops.aten.permute.default(select_55, [0, 1, 3, 2]);  select_55 = None
        expand_73: "f32[1, 4, 48, 196]" = torch.ops.aten.expand.default(permute_237, [1, 4, 48, 196]);  permute_237 = None
        view_365: "f32[4, 48, 196]" = torch.ops.aten.reshape.default(expand_73, [4, 48, 196]);  expand_73 = None
        bmm_36: "f32[4, 196, 196]" = torch.ops.aten.bmm.default(view_364, view_365);  view_364 = view_365 = None
        view_366: "f32[1, 4, 196, 196]" = torch.ops.aten.reshape.default(bmm_36, [1, 4, 196, 196]);  bmm_36 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_238: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(view_366, [0, 2, 3, 1]);  view_366 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_367: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_238, [38416, 4]);  permute_238 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_239: "f32[4, 4]" = torch.ops.aten.permute.default(arg333_1, [1, 0]);  arg333_1 = None
        mm_36: "f32[38416, 4]" = torch.ops.aten.mm.default(view_367, permute_239);  view_367 = permute_239 = None
        add_165: "f32[38416, 4]" = torch.ops.aten.add.Tensor(mm_36, arg334_1);  mm_36 = arg334_1 = None
        view_368: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(add_165, [1, 196, 196, 4]);  add_165 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_240: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_368, [0, 3, 1, 2]);  view_368 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        clone_73: "f32[1, 4, 196, 196]" = torch.ops.aten.clone.default(permute_240, memory_format = torch.contiguous_format);  permute_240 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_5 = torch.ops.prims.prepare_softmax_online.default(clone_73, -1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        getitem_124: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_5[0]
        getitem_125: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_5[1];  prepare_softmax_online_default_5 = None
        sub_tensor_5: "f32[1, 4, 196, 196]" = torch.ops.aten.sub.Tensor(clone_73, getitem_124);  clone_73 = getitem_124 = None
        exp_default_5: "f32[1, 4, 196, 196]" = torch.ops.aten.exp.default(sub_tensor_5);  sub_tensor_5 = None
        div_18: "f32[1, 4, 196, 196]" = torch.ops.aten.div.Tensor(exp_default_5, getitem_125);  exp_default_5 = getitem_125 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_241: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(div_18, [0, 2, 3, 1]);  div_18 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_369: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_241, [38416, 4]);  permute_241 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_242: "f32[4, 4]" = torch.ops.aten.permute.default(arg335_1, [1, 0]);  arg335_1 = None
        addmm_default_5: "f32[38416, 4]" = torch.ops.aten.addmm.default(arg336_1, view_369, permute_242);  arg336_1 = view_369 = permute_242 = None
        view_370: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(addmm_default_5, [1, 196, 196, 4]);  addmm_default_5 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_243: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_370, [0, 3, 1, 2]);  view_370 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_74: "f32[1, 4, 196, 196]" = torch.ops.aten.expand.default(permute_243, [1, 4, 196, 196]);  permute_243 = None
        view_371: "f32[4, 196, 196]" = torch.ops.aten.reshape.default(expand_74, [4, 196, 196]);  expand_74 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_56: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_236, 0, 2);  permute_236 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_75: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(select_56, [1, 4, 196, 48]);  select_56 = None
        view_372: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_75, [4, 196, 48]);  expand_75 = None
        bmm_37: "f32[4, 196, 48]" = torch.ops.aten.bmm.default(view_371, view_372);  view_371 = view_372 = None
        view_373: "f32[1, 4, 196, 48]" = torch.ops.aten.reshape.default(bmm_37, [1, 4, 196, 48]);  bmm_37 = None
        permute_244: "f32[1, 196, 4, 48]" = torch.ops.aten.permute.default(view_373, [0, 2, 1, 3]);  view_373 = None
        clone_74: "f32[1, 196, 4, 48]" = torch.ops.aten.clone.default(permute_244, memory_format = torch.contiguous_format);  permute_244 = None
        view_374: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(clone_74, [1, 196, 192]);  clone_74 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:180 in forward, code: x = self.proj(x)
        view_375: "f32[196, 192]" = torch.ops.aten.reshape.default(view_374, [196, 192]);  view_374 = None
        permute_245: "f32[192, 192]" = torch.ops.aten.permute.default(arg337_1, [1, 0]);  arg337_1 = None
        mm_default_23: "f32[196, 192]" = torch.ops.aten.mm.default(view_375, permute_245);  view_375 = permute_245 = None
        add_tensor_23: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg338_1, mm_default_23);  arg338_1 = mm_default_23 = None
        view_376: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_23, [1, 196, 192]);  add_tensor_23 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        mul_183: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg328_1, view_376);  arg328_1 = view_376 = None
        add_167: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_162, mul_183);  add_162 = mul_183 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        clone_75: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_167, memory_format = torch.contiguous_format)
        var_mean_37 = torch.ops.aten.var_mean.correction(clone_75, [2], correction = 0, keepdim = True)
        getitem_74: "f32[1, 196, 1]" = var_mean_37[0]
        getitem_75: "f32[1, 196, 1]" = var_mean_37[1];  var_mean_37 = None
        sub_56: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_75, getitem_75);  clone_75 = getitem_75 = None
        add_168: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_74, 1e-06);  getitem_74 = None
        rsqrt_37: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_168);  add_168 = None
        mul_184: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_56, rsqrt_37);  sub_56 = rsqrt_37 = None
        mul_185: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_184, arg340_1);  mul_184 = arg340_1 = None
        add_169: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_185, arg341_1);  mul_185 = arg341_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_377: "f32[196, 192]" = torch.ops.aten.reshape.default(add_169, [196, 192]);  add_169 = None
        permute_246: "f32[192, 768]" = torch.ops.aten.permute.default(arg342_1, [1, 0]);  arg342_1 = None
        mm_default_22: "f32[196, 768]" = torch.ops.aten.mm.default(view_377, permute_246);  view_377 = permute_246 = None
        add_tensor_22: "f32[196, 768]" = torch.ops.aten.add.Tensor(arg343_1, mm_default_22);  arg343_1 = mm_default_22 = None
        view_378: "f32[1, 196, 768]" = torch.ops.aten.reshape.default(add_tensor_22, [1, 196, 768]);  add_tensor_22 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        mul_186: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_378, 0.5)
        mul_187: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_378, 0.7071067811865476);  view_378 = None
        erf_18: "f32[1, 196, 768]" = torch.ops.aten.erf.default(mul_187);  mul_187 = None
        add_170: "f32[1, 196, 768]" = torch.ops.aten.add.Tensor(erf_18, 1);  erf_18 = None
        mul_188: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(mul_186, add_170);  mul_186 = add_170 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_379: "f32[196, 768]" = torch.ops.aten.reshape.default(mul_188, [196, 768]);  mul_188 = None
        permute_247: "f32[768, 192]" = torch.ops.aten.permute.default(arg344_1, [1, 0]);  arg344_1 = None
        mm_default_21: "f32[196, 192]" = torch.ops.aten.mm.default(view_379, permute_247);  view_379 = permute_247 = None
        add_tensor_21: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg345_1, mm_default_21);  arg345_1 = mm_default_21 = None
        view_380: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_21, [1, 196, 192]);  add_tensor_21 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        mul_189: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg339_1, view_380);  arg339_1 = view_380 = None
        add_171: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_167, mul_189);  add_167 = mul_189 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        clone_76: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_171, memory_format = torch.contiguous_format)
        var_mean_38 = torch.ops.aten.var_mean.correction(clone_76, [2], correction = 0, keepdim = True)
        getitem_76: "f32[1, 196, 1]" = var_mean_38[0]
        getitem_77: "f32[1, 196, 1]" = var_mean_38[1];  var_mean_38 = None
        sub_57: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_76, getitem_77);  clone_76 = getitem_77 = None
        add_172: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_76, 1e-06);  getitem_76 = None
        rsqrt_38: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_172);  add_172 = None
        mul_190: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_57, rsqrt_38);  sub_57 = rsqrt_38 = None
        mul_191: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_190, arg347_1);  mul_190 = arg347_1 = None
        add_173: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_191, arg348_1);  mul_191 = arg348_1 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:167 in forward, code: qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        view_381: "f32[196, 192]" = torch.ops.aten.reshape.default(add_173, [196, 192]);  add_173 = None
        permute_248: "f32[192, 576]" = torch.ops.aten.permute.default(arg349_1, [1, 0]);  arg349_1 = None
        addmm_76: "f32[196, 576]" = torch.ops.aten.addmm.default(arg350_1, view_381, permute_248);  arg350_1 = view_381 = permute_248 = None
        view_382: "f32[1, 196, 576]" = torch.ops.aten.reshape.default(addmm_76, [1, 196, 576]);  addmm_76 = None
        view_383: "f32[1, 196, 3, 4, 48]" = torch.ops.aten.reshape.default(view_382, [1, 196, 3, 4, 48]);  view_382 = None
        permute_249: "f32[3, 1, 4, 196, 48]" = torch.ops.aten.permute.default(view_383, [2, 0, 3, 1, 4]);  view_383 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_57: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_249, 0, 0)
        mul_192: "f32[1, 4, 196, 48]" = torch.ops.aten.mul.Tensor(select_57, 0.14433756729740643);  select_57 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        expand_76: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(mul_192, [1, 4, 196, 48]);  mul_192 = None
        view_384: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_76, [4, 196, 48]);  expand_76 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_58: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_249, 0, 1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        permute_250: "f32[1, 4, 48, 196]" = torch.ops.aten.permute.default(select_58, [0, 1, 3, 2]);  select_58 = None
        expand_77: "f32[1, 4, 48, 196]" = torch.ops.aten.expand.default(permute_250, [1, 4, 48, 196]);  permute_250 = None
        view_385: "f32[4, 48, 196]" = torch.ops.aten.reshape.default(expand_77, [4, 48, 196]);  expand_77 = None
        bmm_38: "f32[4, 196, 196]" = torch.ops.aten.bmm.default(view_384, view_385);  view_384 = view_385 = None
        view_386: "f32[1, 4, 196, 196]" = torch.ops.aten.reshape.default(bmm_38, [1, 4, 196, 196]);  bmm_38 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_251: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(view_386, [0, 2, 3, 1]);  view_386 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_387: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_251, [38416, 4]);  permute_251 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_252: "f32[4, 4]" = torch.ops.aten.permute.default(arg351_1, [1, 0]);  arg351_1 = None
        mm_38: "f32[38416, 4]" = torch.ops.aten.mm.default(view_387, permute_252);  view_387 = permute_252 = None
        add_174: "f32[38416, 4]" = torch.ops.aten.add.Tensor(mm_38, arg352_1);  mm_38 = arg352_1 = None
        view_388: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(add_174, [1, 196, 196, 4]);  add_174 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_253: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_388, [0, 3, 1, 2]);  view_388 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        clone_77: "f32[1, 4, 196, 196]" = torch.ops.aten.clone.default(permute_253, memory_format = torch.contiguous_format);  permute_253 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_4 = torch.ops.prims.prepare_softmax_online.default(clone_77, -1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        getitem_122: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_4[0]
        getitem_123: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_4[1];  prepare_softmax_online_default_4 = None
        sub_tensor_4: "f32[1, 4, 196, 196]" = torch.ops.aten.sub.Tensor(clone_77, getitem_122);  clone_77 = getitem_122 = None
        exp_default_4: "f32[1, 4, 196, 196]" = torch.ops.aten.exp.default(sub_tensor_4);  sub_tensor_4 = None
        div_19: "f32[1, 4, 196, 196]" = torch.ops.aten.div.Tensor(exp_default_4, getitem_123);  exp_default_4 = getitem_123 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_254: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(div_19, [0, 2, 3, 1]);  div_19 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_389: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_254, [38416, 4]);  permute_254 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_255: "f32[4, 4]" = torch.ops.aten.permute.default(arg353_1, [1, 0]);  arg353_1 = None
        addmm_default_4: "f32[38416, 4]" = torch.ops.aten.addmm.default(arg354_1, view_389, permute_255);  arg354_1 = view_389 = permute_255 = None
        view_390: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(addmm_default_4, [1, 196, 196, 4]);  addmm_default_4 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_256: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_390, [0, 3, 1, 2]);  view_390 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_78: "f32[1, 4, 196, 196]" = torch.ops.aten.expand.default(permute_256, [1, 4, 196, 196]);  permute_256 = None
        view_391: "f32[4, 196, 196]" = torch.ops.aten.reshape.default(expand_78, [4, 196, 196]);  expand_78 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_59: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_249, 0, 2);  permute_249 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_79: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(select_59, [1, 4, 196, 48]);  select_59 = None
        view_392: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_79, [4, 196, 48]);  expand_79 = None
        bmm_39: "f32[4, 196, 48]" = torch.ops.aten.bmm.default(view_391, view_392);  view_391 = view_392 = None
        view_393: "f32[1, 4, 196, 48]" = torch.ops.aten.reshape.default(bmm_39, [1, 4, 196, 48]);  bmm_39 = None
        permute_257: "f32[1, 196, 4, 48]" = torch.ops.aten.permute.default(view_393, [0, 2, 1, 3]);  view_393 = None
        clone_78: "f32[1, 196, 4, 48]" = torch.ops.aten.clone.default(permute_257, memory_format = torch.contiguous_format);  permute_257 = None
        view_394: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(clone_78, [1, 196, 192]);  clone_78 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:180 in forward, code: x = self.proj(x)
        view_395: "f32[196, 192]" = torch.ops.aten.reshape.default(view_394, [196, 192]);  view_394 = None
        permute_258: "f32[192, 192]" = torch.ops.aten.permute.default(arg355_1, [1, 0]);  arg355_1 = None
        mm_default_20: "f32[196, 192]" = torch.ops.aten.mm.default(view_395, permute_258);  view_395 = permute_258 = None
        add_tensor_20: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg356_1, mm_default_20);  arg356_1 = mm_default_20 = None
        view_396: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_20, [1, 196, 192]);  add_tensor_20 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        mul_193: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg346_1, view_396);  arg346_1 = view_396 = None
        add_176: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_171, mul_193);  add_171 = mul_193 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        clone_79: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_176, memory_format = torch.contiguous_format)
        var_mean_39 = torch.ops.aten.var_mean.correction(clone_79, [2], correction = 0, keepdim = True)
        getitem_78: "f32[1, 196, 1]" = var_mean_39[0]
        getitem_79: "f32[1, 196, 1]" = var_mean_39[1];  var_mean_39 = None
        sub_59: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_79, getitem_79);  clone_79 = getitem_79 = None
        add_177: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_78, 1e-06);  getitem_78 = None
        rsqrt_39: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_177);  add_177 = None
        mul_194: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_59, rsqrt_39);  sub_59 = rsqrt_39 = None
        mul_195: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_194, arg358_1);  mul_194 = arg358_1 = None
        add_178: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_195, arg359_1);  mul_195 = arg359_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_397: "f32[196, 192]" = torch.ops.aten.reshape.default(add_178, [196, 192]);  add_178 = None
        permute_259: "f32[192, 768]" = torch.ops.aten.permute.default(arg360_1, [1, 0]);  arg360_1 = None
        mm_default_19: "f32[196, 768]" = torch.ops.aten.mm.default(view_397, permute_259);  view_397 = permute_259 = None
        add_tensor_19: "f32[196, 768]" = torch.ops.aten.add.Tensor(arg361_1, mm_default_19);  arg361_1 = mm_default_19 = None
        view_398: "f32[1, 196, 768]" = torch.ops.aten.reshape.default(add_tensor_19, [1, 196, 768]);  add_tensor_19 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        mul_196: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_398, 0.5)
        mul_197: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_398, 0.7071067811865476);  view_398 = None
        erf_19: "f32[1, 196, 768]" = torch.ops.aten.erf.default(mul_197);  mul_197 = None
        add_179: "f32[1, 196, 768]" = torch.ops.aten.add.Tensor(erf_19, 1);  erf_19 = None
        mul_198: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(mul_196, add_179);  mul_196 = add_179 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_399: "f32[196, 768]" = torch.ops.aten.reshape.default(mul_198, [196, 768]);  mul_198 = None
        permute_260: "f32[768, 192]" = torch.ops.aten.permute.default(arg362_1, [1, 0]);  arg362_1 = None
        mm_default_18: "f32[196, 192]" = torch.ops.aten.mm.default(view_399, permute_260);  view_399 = permute_260 = None
        add_tensor_18: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg363_1, mm_default_18);  arg363_1 = mm_default_18 = None
        view_400: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_18, [1, 196, 192]);  add_tensor_18 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        mul_199: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg357_1, view_400);  arg357_1 = view_400 = None
        add_180: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_176, mul_199);  add_176 = mul_199 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        clone_80: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_180, memory_format = torch.contiguous_format)
        var_mean_40 = torch.ops.aten.var_mean.correction(clone_80, [2], correction = 0, keepdim = True)
        getitem_80: "f32[1, 196, 1]" = var_mean_40[0]
        getitem_81: "f32[1, 196, 1]" = var_mean_40[1];  var_mean_40 = None
        sub_60: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_80, getitem_81);  clone_80 = getitem_81 = None
        add_181: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_80, 1e-06);  getitem_80 = None
        rsqrt_40: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_181);  add_181 = None
        mul_200: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_60, rsqrt_40);  sub_60 = rsqrt_40 = None
        mul_201: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_200, arg365_1);  mul_200 = arg365_1 = None
        add_182: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_201, arg366_1);  mul_201 = arg366_1 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:167 in forward, code: qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        view_401: "f32[196, 192]" = torch.ops.aten.reshape.default(add_182, [196, 192]);  add_182 = None
        permute_261: "f32[192, 576]" = torch.ops.aten.permute.default(arg367_1, [1, 0]);  arg367_1 = None
        addmm_80: "f32[196, 576]" = torch.ops.aten.addmm.default(arg368_1, view_401, permute_261);  arg368_1 = view_401 = permute_261 = None
        view_402: "f32[1, 196, 576]" = torch.ops.aten.reshape.default(addmm_80, [1, 196, 576]);  addmm_80 = None
        view_403: "f32[1, 196, 3, 4, 48]" = torch.ops.aten.reshape.default(view_402, [1, 196, 3, 4, 48]);  view_402 = None
        permute_262: "f32[3, 1, 4, 196, 48]" = torch.ops.aten.permute.default(view_403, [2, 0, 3, 1, 4]);  view_403 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_60: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_262, 0, 0)
        mul_202: "f32[1, 4, 196, 48]" = torch.ops.aten.mul.Tensor(select_60, 0.14433756729740643);  select_60 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        expand_80: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(mul_202, [1, 4, 196, 48]);  mul_202 = None
        view_404: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_80, [4, 196, 48]);  expand_80 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_61: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_262, 0, 1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        permute_263: "f32[1, 4, 48, 196]" = torch.ops.aten.permute.default(select_61, [0, 1, 3, 2]);  select_61 = None
        expand_81: "f32[1, 4, 48, 196]" = torch.ops.aten.expand.default(permute_263, [1, 4, 48, 196]);  permute_263 = None
        view_405: "f32[4, 48, 196]" = torch.ops.aten.reshape.default(expand_81, [4, 48, 196]);  expand_81 = None
        bmm_40: "f32[4, 196, 196]" = torch.ops.aten.bmm.default(view_404, view_405);  view_404 = view_405 = None
        view_406: "f32[1, 4, 196, 196]" = torch.ops.aten.reshape.default(bmm_40, [1, 4, 196, 196]);  bmm_40 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_264: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(view_406, [0, 2, 3, 1]);  view_406 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_407: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_264, [38416, 4]);  permute_264 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_265: "f32[4, 4]" = torch.ops.aten.permute.default(arg369_1, [1, 0]);  arg369_1 = None
        mm_40: "f32[38416, 4]" = torch.ops.aten.mm.default(view_407, permute_265);  view_407 = permute_265 = None
        add_183: "f32[38416, 4]" = torch.ops.aten.add.Tensor(mm_40, arg370_1);  mm_40 = arg370_1 = None
        view_408: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(add_183, [1, 196, 196, 4]);  add_183 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_266: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_408, [0, 3, 1, 2]);  view_408 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        clone_81: "f32[1, 4, 196, 196]" = torch.ops.aten.clone.default(permute_266, memory_format = torch.contiguous_format);  permute_266 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_3 = torch.ops.prims.prepare_softmax_online.default(clone_81, -1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        getitem_120: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_3[0]
        getitem_121: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_3[1];  prepare_softmax_online_default_3 = None
        sub_tensor_3: "f32[1, 4, 196, 196]" = torch.ops.aten.sub.Tensor(clone_81, getitem_120);  clone_81 = getitem_120 = None
        exp_default_3: "f32[1, 4, 196, 196]" = torch.ops.aten.exp.default(sub_tensor_3);  sub_tensor_3 = None
        div_20: "f32[1, 4, 196, 196]" = torch.ops.aten.div.Tensor(exp_default_3, getitem_121);  exp_default_3 = getitem_121 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_267: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(div_20, [0, 2, 3, 1]);  div_20 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_409: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_267, [38416, 4]);  permute_267 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_268: "f32[4, 4]" = torch.ops.aten.permute.default(arg371_1, [1, 0]);  arg371_1 = None
        addmm_default_3: "f32[38416, 4]" = torch.ops.aten.addmm.default(arg372_1, view_409, permute_268);  arg372_1 = view_409 = permute_268 = None
        view_410: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(addmm_default_3, [1, 196, 196, 4]);  addmm_default_3 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_269: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_410, [0, 3, 1, 2]);  view_410 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_82: "f32[1, 4, 196, 196]" = torch.ops.aten.expand.default(permute_269, [1, 4, 196, 196]);  permute_269 = None
        view_411: "f32[4, 196, 196]" = torch.ops.aten.reshape.default(expand_82, [4, 196, 196]);  expand_82 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_62: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_262, 0, 2);  permute_262 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_83: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(select_62, [1, 4, 196, 48]);  select_62 = None
        view_412: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_83, [4, 196, 48]);  expand_83 = None
        bmm_41: "f32[4, 196, 48]" = torch.ops.aten.bmm.default(view_411, view_412);  view_411 = view_412 = None
        view_413: "f32[1, 4, 196, 48]" = torch.ops.aten.reshape.default(bmm_41, [1, 4, 196, 48]);  bmm_41 = None
        permute_270: "f32[1, 196, 4, 48]" = torch.ops.aten.permute.default(view_413, [0, 2, 1, 3]);  view_413 = None
        clone_82: "f32[1, 196, 4, 48]" = torch.ops.aten.clone.default(permute_270, memory_format = torch.contiguous_format);  permute_270 = None
        view_414: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(clone_82, [1, 196, 192]);  clone_82 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:180 in forward, code: x = self.proj(x)
        view_415: "f32[196, 192]" = torch.ops.aten.reshape.default(view_414, [196, 192]);  view_414 = None
        permute_271: "f32[192, 192]" = torch.ops.aten.permute.default(arg373_1, [1, 0]);  arg373_1 = None
        mm_default_17: "f32[196, 192]" = torch.ops.aten.mm.default(view_415, permute_271);  view_415 = permute_271 = None
        add_tensor_17: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg374_1, mm_default_17);  arg374_1 = mm_default_17 = None
        view_416: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_17, [1, 196, 192]);  add_tensor_17 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        mul_203: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg364_1, view_416);  arg364_1 = view_416 = None
        add_185: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_180, mul_203);  add_180 = mul_203 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        clone_83: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_185, memory_format = torch.contiguous_format)
        var_mean_41 = torch.ops.aten.var_mean.correction(clone_83, [2], correction = 0, keepdim = True)
        getitem_82: "f32[1, 196, 1]" = var_mean_41[0]
        getitem_83: "f32[1, 196, 1]" = var_mean_41[1];  var_mean_41 = None
        sub_62: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_83, getitem_83);  clone_83 = getitem_83 = None
        add_186: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_82, 1e-06);  getitem_82 = None
        rsqrt_41: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_186);  add_186 = None
        mul_204: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_62, rsqrt_41);  sub_62 = rsqrt_41 = None
        mul_205: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_204, arg376_1);  mul_204 = arg376_1 = None
        add_187: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_205, arg377_1);  mul_205 = arg377_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_417: "f32[196, 192]" = torch.ops.aten.reshape.default(add_187, [196, 192]);  add_187 = None
        permute_272: "f32[192, 768]" = torch.ops.aten.permute.default(arg378_1, [1, 0]);  arg378_1 = None
        mm_default_16: "f32[196, 768]" = torch.ops.aten.mm.default(view_417, permute_272);  view_417 = permute_272 = None
        add_tensor_16: "f32[196, 768]" = torch.ops.aten.add.Tensor(arg379_1, mm_default_16);  arg379_1 = mm_default_16 = None
        view_418: "f32[1, 196, 768]" = torch.ops.aten.reshape.default(add_tensor_16, [1, 196, 768]);  add_tensor_16 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        mul_206: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_418, 0.5)
        mul_207: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_418, 0.7071067811865476);  view_418 = None
        erf_20: "f32[1, 196, 768]" = torch.ops.aten.erf.default(mul_207);  mul_207 = None
        add_188: "f32[1, 196, 768]" = torch.ops.aten.add.Tensor(erf_20, 1);  erf_20 = None
        mul_208: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(mul_206, add_188);  mul_206 = add_188 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_419: "f32[196, 768]" = torch.ops.aten.reshape.default(mul_208, [196, 768]);  mul_208 = None
        permute_273: "f32[768, 192]" = torch.ops.aten.permute.default(arg380_1, [1, 0]);  arg380_1 = None
        mm_default_15: "f32[196, 192]" = torch.ops.aten.mm.default(view_419, permute_273);  view_419 = permute_273 = None
        add_tensor_15: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg381_1, mm_default_15);  arg381_1 = mm_default_15 = None
        view_420: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_15, [1, 196, 192]);  add_tensor_15 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        mul_209: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg375_1, view_420);  arg375_1 = view_420 = None
        add_189: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_185, mul_209);  add_185 = mul_209 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        clone_84: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_189, memory_format = torch.contiguous_format)
        var_mean_42 = torch.ops.aten.var_mean.correction(clone_84, [2], correction = 0, keepdim = True)
        getitem_84: "f32[1, 196, 1]" = var_mean_42[0]
        getitem_85: "f32[1, 196, 1]" = var_mean_42[1];  var_mean_42 = None
        sub_63: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_84, getitem_85);  clone_84 = getitem_85 = None
        add_190: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_84, 1e-06);  getitem_84 = None
        rsqrt_42: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_190);  add_190 = None
        mul_210: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_63, rsqrt_42);  sub_63 = rsqrt_42 = None
        mul_211: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_210, arg383_1);  mul_210 = arg383_1 = None
        add_191: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_211, arg384_1);  mul_211 = arg384_1 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:167 in forward, code: qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        view_421: "f32[196, 192]" = torch.ops.aten.reshape.default(add_191, [196, 192]);  add_191 = None
        permute_274: "f32[192, 576]" = torch.ops.aten.permute.default(arg385_1, [1, 0]);  arg385_1 = None
        addmm_84: "f32[196, 576]" = torch.ops.aten.addmm.default(arg386_1, view_421, permute_274);  arg386_1 = view_421 = permute_274 = None
        view_422: "f32[1, 196, 576]" = torch.ops.aten.reshape.default(addmm_84, [1, 196, 576]);  addmm_84 = None
        view_423: "f32[1, 196, 3, 4, 48]" = torch.ops.aten.reshape.default(view_422, [1, 196, 3, 4, 48]);  view_422 = None
        permute_275: "f32[3, 1, 4, 196, 48]" = torch.ops.aten.permute.default(view_423, [2, 0, 3, 1, 4]);  view_423 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_63: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_275, 0, 0)
        mul_212: "f32[1, 4, 196, 48]" = torch.ops.aten.mul.Tensor(select_63, 0.14433756729740643);  select_63 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        expand_84: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(mul_212, [1, 4, 196, 48]);  mul_212 = None
        view_424: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_84, [4, 196, 48]);  expand_84 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_64: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_275, 0, 1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        permute_276: "f32[1, 4, 48, 196]" = torch.ops.aten.permute.default(select_64, [0, 1, 3, 2]);  select_64 = None
        expand_85: "f32[1, 4, 48, 196]" = torch.ops.aten.expand.default(permute_276, [1, 4, 48, 196]);  permute_276 = None
        view_425: "f32[4, 48, 196]" = torch.ops.aten.reshape.default(expand_85, [4, 48, 196]);  expand_85 = None
        bmm_42: "f32[4, 196, 196]" = torch.ops.aten.bmm.default(view_424, view_425);  view_424 = view_425 = None
        view_426: "f32[1, 4, 196, 196]" = torch.ops.aten.reshape.default(bmm_42, [1, 4, 196, 196]);  bmm_42 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_277: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(view_426, [0, 2, 3, 1]);  view_426 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_427: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_277, [38416, 4]);  permute_277 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_278: "f32[4, 4]" = torch.ops.aten.permute.default(arg387_1, [1, 0]);  arg387_1 = None
        mm_42: "f32[38416, 4]" = torch.ops.aten.mm.default(view_427, permute_278);  view_427 = permute_278 = None
        add_192: "f32[38416, 4]" = torch.ops.aten.add.Tensor(mm_42, arg388_1);  mm_42 = arg388_1 = None
        view_428: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(add_192, [1, 196, 196, 4]);  add_192 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_279: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_428, [0, 3, 1, 2]);  view_428 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        clone_85: "f32[1, 4, 196, 196]" = torch.ops.aten.clone.default(permute_279, memory_format = torch.contiguous_format);  permute_279 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_2 = torch.ops.prims.prepare_softmax_online.default(clone_85, -1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        getitem_118: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_2[0]
        getitem_119: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_2[1];  prepare_softmax_online_default_2 = None
        sub_tensor_2: "f32[1, 4, 196, 196]" = torch.ops.aten.sub.Tensor(clone_85, getitem_118);  clone_85 = getitem_118 = None
        exp_default_2: "f32[1, 4, 196, 196]" = torch.ops.aten.exp.default(sub_tensor_2);  sub_tensor_2 = None
        div_21: "f32[1, 4, 196, 196]" = torch.ops.aten.div.Tensor(exp_default_2, getitem_119);  exp_default_2 = getitem_119 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_280: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(div_21, [0, 2, 3, 1]);  div_21 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_429: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_280, [38416, 4]);  permute_280 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_281: "f32[4, 4]" = torch.ops.aten.permute.default(arg389_1, [1, 0]);  arg389_1 = None
        addmm_default_2: "f32[38416, 4]" = torch.ops.aten.addmm.default(arg390_1, view_429, permute_281);  arg390_1 = view_429 = permute_281 = None
        view_430: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(addmm_default_2, [1, 196, 196, 4]);  addmm_default_2 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_282: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_430, [0, 3, 1, 2]);  view_430 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_86: "f32[1, 4, 196, 196]" = torch.ops.aten.expand.default(permute_282, [1, 4, 196, 196]);  permute_282 = None
        view_431: "f32[4, 196, 196]" = torch.ops.aten.reshape.default(expand_86, [4, 196, 196]);  expand_86 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_65: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_275, 0, 2);  permute_275 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_87: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(select_65, [1, 4, 196, 48]);  select_65 = None
        view_432: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_87, [4, 196, 48]);  expand_87 = None
        bmm_43: "f32[4, 196, 48]" = torch.ops.aten.bmm.default(view_431, view_432);  view_431 = view_432 = None
        view_433: "f32[1, 4, 196, 48]" = torch.ops.aten.reshape.default(bmm_43, [1, 4, 196, 48]);  bmm_43 = None
        permute_283: "f32[1, 196, 4, 48]" = torch.ops.aten.permute.default(view_433, [0, 2, 1, 3]);  view_433 = None
        clone_86: "f32[1, 196, 4, 48]" = torch.ops.aten.clone.default(permute_283, memory_format = torch.contiguous_format);  permute_283 = None
        view_434: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(clone_86, [1, 196, 192]);  clone_86 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:180 in forward, code: x = self.proj(x)
        view_435: "f32[196, 192]" = torch.ops.aten.reshape.default(view_434, [196, 192]);  view_434 = None
        permute_284: "f32[192, 192]" = torch.ops.aten.permute.default(arg391_1, [1, 0]);  arg391_1 = None
        mm_default_14: "f32[196, 192]" = torch.ops.aten.mm.default(view_435, permute_284);  view_435 = permute_284 = None
        add_tensor_14: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg392_1, mm_default_14);  arg392_1 = mm_default_14 = None
        view_436: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_14, [1, 196, 192]);  add_tensor_14 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        mul_213: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg382_1, view_436);  arg382_1 = view_436 = None
        add_194: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_189, mul_213);  add_189 = mul_213 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        clone_87: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_194, memory_format = torch.contiguous_format)
        var_mean_43 = torch.ops.aten.var_mean.correction(clone_87, [2], correction = 0, keepdim = True)
        getitem_86: "f32[1, 196, 1]" = var_mean_43[0]
        getitem_87: "f32[1, 196, 1]" = var_mean_43[1];  var_mean_43 = None
        sub_65: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_87, getitem_87);  clone_87 = getitem_87 = None
        add_195: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_86, 1e-06);  getitem_86 = None
        rsqrt_43: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_195);  add_195 = None
        mul_214: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_65, rsqrt_43);  sub_65 = rsqrt_43 = None
        mul_215: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_214, arg394_1);  mul_214 = arg394_1 = None
        add_196: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_215, arg395_1);  mul_215 = arg395_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_437: "f32[196, 192]" = torch.ops.aten.reshape.default(add_196, [196, 192]);  add_196 = None
        permute_285: "f32[192, 768]" = torch.ops.aten.permute.default(arg396_1, [1, 0]);  arg396_1 = None
        mm_default_13: "f32[196, 768]" = torch.ops.aten.mm.default(view_437, permute_285);  view_437 = permute_285 = None
        add_tensor_13: "f32[196, 768]" = torch.ops.aten.add.Tensor(arg397_1, mm_default_13);  arg397_1 = mm_default_13 = None
        view_438: "f32[1, 196, 768]" = torch.ops.aten.reshape.default(add_tensor_13, [1, 196, 768]);  add_tensor_13 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        mul_216: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_438, 0.5)
        mul_217: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_438, 0.7071067811865476);  view_438 = None
        erf_21: "f32[1, 196, 768]" = torch.ops.aten.erf.default(mul_217);  mul_217 = None
        add_197: "f32[1, 196, 768]" = torch.ops.aten.add.Tensor(erf_21, 1);  erf_21 = None
        mul_218: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(mul_216, add_197);  mul_216 = add_197 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_439: "f32[196, 768]" = torch.ops.aten.reshape.default(mul_218, [196, 768]);  mul_218 = None
        permute_286: "f32[768, 192]" = torch.ops.aten.permute.default(arg398_1, [1, 0]);  arg398_1 = None
        mm_default_12: "f32[196, 192]" = torch.ops.aten.mm.default(view_439, permute_286);  view_439 = permute_286 = None
        add_tensor_12: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg399_1, mm_default_12);  arg399_1 = mm_default_12 = None
        view_440: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_12, [1, 196, 192]);  add_tensor_12 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        mul_219: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg393_1, view_440);  arg393_1 = view_440 = None
        add_198: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_194, mul_219);  add_194 = mul_219 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        clone_88: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_198, memory_format = torch.contiguous_format)
        var_mean_44 = torch.ops.aten.var_mean.correction(clone_88, [2], correction = 0, keepdim = True)
        getitem_88: "f32[1, 196, 1]" = var_mean_44[0]
        getitem_89: "f32[1, 196, 1]" = var_mean_44[1];  var_mean_44 = None
        sub_66: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_88, getitem_89);  clone_88 = getitem_89 = None
        add_199: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_88, 1e-06);  getitem_88 = None
        rsqrt_44: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_199);  add_199 = None
        mul_220: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_66, rsqrt_44);  sub_66 = rsqrt_44 = None
        mul_221: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_220, arg401_1);  mul_220 = arg401_1 = None
        add_200: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_221, arg402_1);  mul_221 = arg402_1 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:167 in forward, code: qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        view_441: "f32[196, 192]" = torch.ops.aten.reshape.default(add_200, [196, 192]);  add_200 = None
        permute_287: "f32[192, 576]" = torch.ops.aten.permute.default(arg403_1, [1, 0]);  arg403_1 = None
        addmm_88: "f32[196, 576]" = torch.ops.aten.addmm.default(arg404_1, view_441, permute_287);  arg404_1 = view_441 = permute_287 = None
        view_442: "f32[1, 196, 576]" = torch.ops.aten.reshape.default(addmm_88, [1, 196, 576]);  addmm_88 = None
        view_443: "f32[1, 196, 3, 4, 48]" = torch.ops.aten.reshape.default(view_442, [1, 196, 3, 4, 48]);  view_442 = None
        permute_288: "f32[3, 1, 4, 196, 48]" = torch.ops.aten.permute.default(view_443, [2, 0, 3, 1, 4]);  view_443 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_66: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_288, 0, 0)
        mul_222: "f32[1, 4, 196, 48]" = torch.ops.aten.mul.Tensor(select_66, 0.14433756729740643);  select_66 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        expand_88: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(mul_222, [1, 4, 196, 48]);  mul_222 = None
        view_444: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_88, [4, 196, 48]);  expand_88 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_67: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_288, 0, 1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        permute_289: "f32[1, 4, 48, 196]" = torch.ops.aten.permute.default(select_67, [0, 1, 3, 2]);  select_67 = None
        expand_89: "f32[1, 4, 48, 196]" = torch.ops.aten.expand.default(permute_289, [1, 4, 48, 196]);  permute_289 = None
        view_445: "f32[4, 48, 196]" = torch.ops.aten.reshape.default(expand_89, [4, 48, 196]);  expand_89 = None
        bmm_44: "f32[4, 196, 196]" = torch.ops.aten.bmm.default(view_444, view_445);  view_444 = view_445 = None
        view_446: "f32[1, 4, 196, 196]" = torch.ops.aten.reshape.default(bmm_44, [1, 4, 196, 196]);  bmm_44 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_290: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(view_446, [0, 2, 3, 1]);  view_446 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_447: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_290, [38416, 4]);  permute_290 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_291: "f32[4, 4]" = torch.ops.aten.permute.default(arg405_1, [1, 0]);  arg405_1 = None
        mm_44: "f32[38416, 4]" = torch.ops.aten.mm.default(view_447, permute_291);  view_447 = permute_291 = None
        add_201: "f32[38416, 4]" = torch.ops.aten.add.Tensor(mm_44, arg406_1);  mm_44 = arg406_1 = None
        view_448: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(add_201, [1, 196, 196, 4]);  add_201 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_292: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_448, [0, 3, 1, 2]);  view_448 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        clone_89: "f32[1, 4, 196, 196]" = torch.ops.aten.clone.default(permute_292, memory_format = torch.contiguous_format);  permute_292 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_1 = torch.ops.prims.prepare_softmax_online.default(clone_89, -1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        getitem_116: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_1[0]
        getitem_117: "f32[1, 4, 196, 1]" = prepare_softmax_online_default_1[1];  prepare_softmax_online_default_1 = None
        sub_tensor_1: "f32[1, 4, 196, 196]" = torch.ops.aten.sub.Tensor(clone_89, getitem_116);  clone_89 = getitem_116 = None
        exp_default_1: "f32[1, 4, 196, 196]" = torch.ops.aten.exp.default(sub_tensor_1);  sub_tensor_1 = None
        div_22: "f32[1, 4, 196, 196]" = torch.ops.aten.div.Tensor(exp_default_1, getitem_117);  exp_default_1 = getitem_117 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_293: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(div_22, [0, 2, 3, 1]);  div_22 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_449: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_293, [38416, 4]);  permute_293 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_294: "f32[4, 4]" = torch.ops.aten.permute.default(arg407_1, [1, 0]);  arg407_1 = None
        addmm_default_1: "f32[38416, 4]" = torch.ops.aten.addmm.default(arg408_1, view_449, permute_294);  arg408_1 = view_449 = permute_294 = None
        view_450: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(addmm_default_1, [1, 196, 196, 4]);  addmm_default_1 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_295: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_450, [0, 3, 1, 2]);  view_450 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_90: "f32[1, 4, 196, 196]" = torch.ops.aten.expand.default(permute_295, [1, 4, 196, 196]);  permute_295 = None
        view_451: "f32[4, 196, 196]" = torch.ops.aten.reshape.default(expand_90, [4, 196, 196]);  expand_90 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_68: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_288, 0, 2);  permute_288 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_91: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(select_68, [1, 4, 196, 48]);  select_68 = None
        view_452: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_91, [4, 196, 48]);  expand_91 = None
        bmm_45: "f32[4, 196, 48]" = torch.ops.aten.bmm.default(view_451, view_452);  view_451 = view_452 = None
        view_453: "f32[1, 4, 196, 48]" = torch.ops.aten.reshape.default(bmm_45, [1, 4, 196, 48]);  bmm_45 = None
        permute_296: "f32[1, 196, 4, 48]" = torch.ops.aten.permute.default(view_453, [0, 2, 1, 3]);  view_453 = None
        clone_90: "f32[1, 196, 4, 48]" = torch.ops.aten.clone.default(permute_296, memory_format = torch.contiguous_format);  permute_296 = None
        view_454: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(clone_90, [1, 196, 192]);  clone_90 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:180 in forward, code: x = self.proj(x)
        view_455: "f32[196, 192]" = torch.ops.aten.reshape.default(view_454, [196, 192]);  view_454 = None
        permute_297: "f32[192, 192]" = torch.ops.aten.permute.default(arg409_1, [1, 0]);  arg409_1 = None
        mm_default_11: "f32[196, 192]" = torch.ops.aten.mm.default(view_455, permute_297);  view_455 = permute_297 = None
        add_tensor_11: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg410_1, mm_default_11);  arg410_1 = mm_default_11 = None
        view_456: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_11, [1, 196, 192]);  add_tensor_11 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        mul_223: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg400_1, view_456);  arg400_1 = view_456 = None
        add_203: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_198, mul_223);  add_198 = mul_223 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        clone_91: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_203, memory_format = torch.contiguous_format)
        var_mean_45 = torch.ops.aten.var_mean.correction(clone_91, [2], correction = 0, keepdim = True)
        getitem_90: "f32[1, 196, 1]" = var_mean_45[0]
        getitem_91: "f32[1, 196, 1]" = var_mean_45[1];  var_mean_45 = None
        sub_68: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_91, getitem_91);  clone_91 = getitem_91 = None
        add_204: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_90, 1e-06);  getitem_90 = None
        rsqrt_45: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_204);  add_204 = None
        mul_224: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_68, rsqrt_45);  sub_68 = rsqrt_45 = None
        mul_225: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_224, arg412_1);  mul_224 = arg412_1 = None
        add_205: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_225, arg413_1);  mul_225 = arg413_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_457: "f32[196, 192]" = torch.ops.aten.reshape.default(add_205, [196, 192]);  add_205 = None
        permute_298: "f32[192, 768]" = torch.ops.aten.permute.default(arg414_1, [1, 0]);  arg414_1 = None
        mm_default_10: "f32[196, 768]" = torch.ops.aten.mm.default(view_457, permute_298);  view_457 = permute_298 = None
        add_tensor_10: "f32[196, 768]" = torch.ops.aten.add.Tensor(arg415_1, mm_default_10);  arg415_1 = mm_default_10 = None
        view_458: "f32[1, 196, 768]" = torch.ops.aten.reshape.default(add_tensor_10, [1, 196, 768]);  add_tensor_10 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        mul_226: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_458, 0.5)
        mul_227: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_458, 0.7071067811865476);  view_458 = None
        erf_22: "f32[1, 196, 768]" = torch.ops.aten.erf.default(mul_227);  mul_227 = None
        add_206: "f32[1, 196, 768]" = torch.ops.aten.add.Tensor(erf_22, 1);  erf_22 = None
        mul_228: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(mul_226, add_206);  mul_226 = add_206 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_459: "f32[196, 768]" = torch.ops.aten.reshape.default(mul_228, [196, 768]);  mul_228 = None
        permute_299: "f32[768, 192]" = torch.ops.aten.permute.default(arg416_1, [1, 0]);  arg416_1 = None
        mm_default_9: "f32[196, 192]" = torch.ops.aten.mm.default(view_459, permute_299);  view_459 = permute_299 = None
        add_tensor_9: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg417_1, mm_default_9);  arg417_1 = mm_default_9 = None
        view_460: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_9, [1, 196, 192]);  add_tensor_9 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        mul_229: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg411_1, view_460);  arg411_1 = view_460 = None
        add_207: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_203, mul_229);  add_203 = mul_229 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        clone_92: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_207, memory_format = torch.contiguous_format)
        var_mean_46 = torch.ops.aten.var_mean.correction(clone_92, [2], correction = 0, keepdim = True)
        getitem_92: "f32[1, 196, 1]" = var_mean_46[0]
        getitem_93: "f32[1, 196, 1]" = var_mean_46[1];  var_mean_46 = None
        sub_69: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_92, getitem_93);  clone_92 = getitem_93 = None
        add_208: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_92, 1e-06);  getitem_92 = None
        rsqrt_46: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_208);  add_208 = None
        mul_230: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_69, rsqrt_46);  sub_69 = rsqrt_46 = None
        mul_231: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_230, arg419_1);  mul_230 = arg419_1 = None
        add_209: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_231, arg420_1);  mul_231 = arg420_1 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:167 in forward, code: qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        view_461: "f32[196, 192]" = torch.ops.aten.reshape.default(add_209, [196, 192]);  add_209 = None
        permute_300: "f32[192, 576]" = torch.ops.aten.permute.default(arg421_1, [1, 0]);  arg421_1 = None
        addmm_92: "f32[196, 576]" = torch.ops.aten.addmm.default(arg422_1, view_461, permute_300);  arg422_1 = view_461 = permute_300 = None
        view_462: "f32[1, 196, 576]" = torch.ops.aten.reshape.default(addmm_92, [1, 196, 576]);  addmm_92 = None
        view_463: "f32[1, 196, 3, 4, 48]" = torch.ops.aten.reshape.default(view_462, [1, 196, 3, 4, 48]);  view_462 = None
        permute_301: "f32[3, 1, 4, 196, 48]" = torch.ops.aten.permute.default(view_463, [2, 0, 3, 1, 4]);  view_463 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_69: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_301, 0, 0)
        mul_232: "f32[1, 4, 196, 48]" = torch.ops.aten.mul.Tensor(select_69, 0.14433756729740643);  select_69 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        expand_92: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(mul_232, [1, 4, 196, 48]);  mul_232 = None
        view_464: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_92, [4, 196, 48]);  expand_92 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_70: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_301, 0, 1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:170 in forward, code: attn = q @ k.transpose(-2, -1)
        permute_302: "f32[1, 4, 48, 196]" = torch.ops.aten.permute.default(select_70, [0, 1, 3, 2]);  select_70 = None
        expand_93: "f32[1, 4, 48, 196]" = torch.ops.aten.expand.default(permute_302, [1, 4, 48, 196]);  permute_302 = None
        view_465: "f32[4, 48, 196]" = torch.ops.aten.reshape.default(expand_93, [4, 48, 196]);  expand_93 = None
        bmm_46: "f32[4, 196, 196]" = torch.ops.aten.bmm.default(view_464, view_465);  view_464 = view_465 = None
        view_466: "f32[1, 4, 196, 196]" = torch.ops.aten.reshape.default(bmm_46, [1, 4, 196, 196]);  bmm_46 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_303: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(view_466, [0, 2, 3, 1]);  view_466 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_467: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_303, [38416, 4]);  permute_303 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_304: "f32[4, 4]" = torch.ops.aten.permute.default(arg423_1, [1, 0]);  arg423_1 = None
        mm_46: "f32[38416, 4]" = torch.ops.aten.mm.default(view_467, permute_304);  view_467 = permute_304 = None
        add_210: "f32[38416, 4]" = torch.ops.aten.add.Tensor(mm_46, arg424_1);  mm_46 = arg424_1 = None
        view_468: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(add_210, [1, 196, 196, 4]);  add_210 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:172 in forward, code: attn = self.proj_l(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_305: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_468, [0, 3, 1, 2]);  view_468 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        clone_93: "f32[1, 4, 196, 196]" = torch.ops.aten.clone.default(permute_305, memory_format = torch.contiguous_format);  permute_305 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default = torch.ops.prims.prepare_softmax_online.default(clone_93, -1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:174 in forward, code: attn = attn.softmax(dim=-1)
        getitem_114: "f32[1, 4, 196, 1]" = prepare_softmax_online_default[0]
        getitem_115: "f32[1, 4, 196, 1]" = prepare_softmax_online_default[1];  prepare_softmax_online_default = None
        sub_tensor: "f32[1, 4, 196, 196]" = torch.ops.aten.sub.Tensor(clone_93, getitem_114);  clone_93 = getitem_114 = None
        exp_default: "f32[1, 4, 196, 196]" = torch.ops.aten.exp.default(sub_tensor);  sub_tensor = None
        div_23: "f32[1, 4, 196, 196]" = torch.ops.aten.div.Tensor(exp_default, getitem_115);  exp_default = getitem_115 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_306: "f32[1, 196, 196, 4]" = torch.ops.aten.permute.default(div_23, [0, 2, 3, 1]);  div_23 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_469: "f32[38416, 4]" = torch.ops.aten.reshape.default(permute_306, [38416, 4]);  permute_306 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_307: "f32[4, 4]" = torch.ops.aten.permute.default(arg425_1, [1, 0]);  arg425_1 = None
        addmm_default: "f32[38416, 4]" = torch.ops.aten.addmm.default(arg426_1, view_469, permute_307);  arg426_1 = view_469 = permute_307 = None
        view_470: "f32[1, 196, 196, 4]" = torch.ops.aten.reshape.default(addmm_default, [1, 196, 196, 4]);  addmm_default = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:176 in forward, code: attn = self.proj_w(attn.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        permute_308: "f32[1, 4, 196, 196]" = torch.ops.aten.permute.default(view_470, [0, 3, 1, 2]);  view_470 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_94: "f32[1, 4, 196, 196]" = torch.ops.aten.expand.default(permute_308, [1, 4, 196, 196]);  permute_308 = None
        view_471: "f32[4, 196, 196]" = torch.ops.aten.reshape.default(expand_94, [4, 196, 196]);  expand_94 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:168 in forward, code: q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        select_71: "f32[1, 4, 196, 48]" = torch.ops.aten.select.int(permute_301, 0, 2);  permute_301 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:179 in forward, code: x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        expand_95: "f32[1, 4, 196, 48]" = torch.ops.aten.expand.default(select_71, [1, 4, 196, 48]);  select_71 = None
        view_472: "f32[4, 196, 48]" = torch.ops.aten.reshape.default(expand_95, [4, 196, 48]);  expand_95 = None
        bmm_47: "f32[4, 196, 48]" = torch.ops.aten.bmm.default(view_471, view_472);  view_471 = view_472 = None
        view_473: "f32[1, 4, 196, 48]" = torch.ops.aten.reshape.default(bmm_47, [1, 4, 196, 48]);  bmm_47 = None
        permute_309: "f32[1, 196, 4, 48]" = torch.ops.aten.permute.default(view_473, [0, 2, 1, 3]);  view_473 = None
        clone_94: "f32[1, 196, 4, 48]" = torch.ops.aten.clone.default(permute_309, memory_format = torch.contiguous_format);  permute_309 = None
        view_474: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(clone_94, [1, 196, 192]);  clone_94 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:180 in forward, code: x = self.proj(x)
        view_475: "f32[196, 192]" = torch.ops.aten.reshape.default(view_474, [196, 192]);  view_474 = None
        permute_310: "f32[192, 192]" = torch.ops.aten.permute.default(arg427_1, [1, 0]);  arg427_1 = None
        mm_default_8: "f32[196, 192]" = torch.ops.aten.mm.default(view_475, permute_310);  view_475 = permute_310 = None
        add_tensor_8: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg428_1, mm_default_8);  arg428_1 = mm_default_8 = None
        view_476: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_8, [1, 196, 192]);  add_tensor_8 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:230 in forward, code: x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
        mul_233: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg418_1, view_476);  arg418_1 = view_476 = None
        add_212: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_207, mul_233);  add_207 = mul_233 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        clone_95: "f32[1, 196, 192]" = torch.ops.aten.clone.default(add_212, memory_format = torch.contiguous_format)
        var_mean_47 = torch.ops.aten.var_mean.correction(clone_95, [2], correction = 0, keepdim = True)
        getitem_94: "f32[1, 196, 1]" = var_mean_47[0]
        getitem_95: "f32[1, 196, 1]" = var_mean_47[1];  var_mean_47 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:478 in forward_cls, code: cls_tokens = self.cls_token.expand(x.shape[0], -1, -1)
        expand_96: "f32[1, 1, 192]" = torch.ops.aten.expand.default(arg436_1, [1, -1, -1]);  arg436_1 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        sub_71: "f32[1, 196, 192]" = torch.ops.aten.sub.Tensor(clone_95, getitem_95);  clone_95 = getitem_95 = None
        add_213: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_94, 1e-06);  getitem_94 = None
        rsqrt_47: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_213);  add_213 = None
        mul_234: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(sub_71, rsqrt_47);  sub_71 = rsqrt_47 = None
        mul_235: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(mul_234, arg430_1);  mul_234 = arg430_1 = None
        add_214: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(mul_235, arg431_1);  mul_235 = arg431_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_477: "f32[196, 192]" = torch.ops.aten.reshape.default(add_214, [196, 192]);  add_214 = None
        permute_311: "f32[192, 768]" = torch.ops.aten.permute.default(arg432_1, [1, 0]);  arg432_1 = None
        mm_default_7: "f32[196, 768]" = torch.ops.aten.mm.default(view_477, permute_311);  view_477 = permute_311 = None
        add_tensor_7: "f32[196, 768]" = torch.ops.aten.add.Tensor(arg433_1, mm_default_7);  arg433_1 = mm_default_7 = None
        view_478: "f32[1, 196, 768]" = torch.ops.aten.reshape.default(add_tensor_7, [1, 196, 768]);  add_tensor_7 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        mul_236: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_478, 0.5)
        mul_237: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(view_478, 0.7071067811865476);  view_478 = None
        erf_23: "f32[1, 196, 768]" = torch.ops.aten.erf.default(mul_237);  mul_237 = None
        add_215: "f32[1, 196, 768]" = torch.ops.aten.add.Tensor(erf_23, 1);  erf_23 = None
        mul_238: "f32[1, 196, 768]" = torch.ops.aten.mul.Tensor(mul_236, add_215);  mul_236 = add_215 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_479: "f32[196, 768]" = torch.ops.aten.reshape.default(mul_238, [196, 768]);  mul_238 = None
        permute_312: "f32[768, 192]" = torch.ops.aten.permute.default(arg434_1, [1, 0]);  arg434_1 = None
        mm_default_6: "f32[196, 192]" = torch.ops.aten.mm.default(view_479, permute_312);  view_479 = permute_312 = None
        add_tensor_6: "f32[196, 192]" = torch.ops.aten.add.Tensor(arg435_1, mm_default_6);  arg435_1 = mm_default_6 = None
        view_480: "f32[1, 196, 192]" = torch.ops.aten.reshape.default(add_tensor_6, [1, 196, 192]);  add_tensor_6 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:231 in forward, code: x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        mul_239: "f32[1, 196, 192]" = torch.ops.aten.mul.Tensor(arg429_1, view_480);  arg429_1 = view_480 = None
        add_216: "f32[1, 196, 192]" = torch.ops.aten.add.Tensor(add_212, mul_239);  add_212 = mul_239 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:127 in forward, code: u = torch.cat((x_cls, x), dim=1)
        cat: "f32[1, 197, 192]" = torch.ops.aten.cat.default([expand_96, add_216], 1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:128 in forward, code: x_cls = x_cls + self.drop_path(self.gamma_1 * self.attn(self.norm1(u)))
        var_mean_48 = torch.ops.aten.var_mean.correction(cat, [2], correction = 0, keepdim = True)
        getitem_96: "f32[1, 197, 1]" = var_mean_48[0]
        getitem_97: "f32[1, 197, 1]" = var_mean_48[1];  var_mean_48 = None
        sub_72: "f32[1, 197, 192]" = torch.ops.aten.sub.Tensor(cat, getitem_97);  cat = getitem_97 = None
        add_217: "f32[1, 197, 1]" = torch.ops.aten.add.Tensor(getitem_96, 1e-06);  getitem_96 = None
        rsqrt_48: "f32[1, 197, 1]" = torch.ops.aten.rsqrt.default(add_217);  add_217 = None
        mul_240: "f32[1, 197, 192]" = torch.ops.aten.mul.Tensor(sub_72, rsqrt_48);  sub_72 = rsqrt_48 = None
        mul_241: "f32[1, 197, 192]" = torch.ops.aten.mul.Tensor(mul_240, arg438_1);  mul_240 = arg438_1 = None
        add_218: "f32[1, 197, 192]" = torch.ops.aten.add.Tensor(mul_241, arg439_1);  mul_241 = arg439_1 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:59 in forward, code: q = self.q(x[:, 0]).unsqueeze(1).reshape(B, 1, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        select_72: "f32[1, 192]" = torch.ops.aten.select.int(add_218, 1, 0)
        permute_313: "f32[192, 192]" = torch.ops.aten.permute.default(arg440_1, [1, 0]);  arg440_1 = None
        addmm_96: "f32[1, 192]" = torch.ops.aten.addmm.default(arg441_1, select_72, permute_313);  arg441_1 = select_72 = permute_313 = None
        unsqueeze: "f32[1, 1, 192]" = torch.ops.aten.unsqueeze.default(addmm_96, 1);  addmm_96 = None
        view_481: "f32[1, 1, 4, 48]" = torch.ops.aten.reshape.default(unsqueeze, [1, 1, 4, 48]);  unsqueeze = None
        permute_314: "f32[1, 4, 1, 48]" = torch.ops.aten.permute.default(view_481, [0, 2, 1, 3]);  view_481 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:60 in forward, code: k = self.k(x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        view_482: "f32[197, 192]" = torch.ops.aten.reshape.default(add_218, [197, 192])
        permute_315: "f32[192, 192]" = torch.ops.aten.permute.default(arg442_1, [1, 0]);  arg442_1 = None
        addmm_97: "f32[197, 192]" = torch.ops.aten.addmm.default(arg443_1, view_482, permute_315);  arg443_1 = view_482 = permute_315 = None
        view_483: "f32[1, 197, 192]" = torch.ops.aten.reshape.default(addmm_97, [1, 197, 192]);  addmm_97 = None
        view_484: "f32[1, 197, 4, 48]" = torch.ops.aten.reshape.default(view_483, [1, 197, 4, 48]);  view_483 = None
        permute_316: "f32[1, 4, 197, 48]" = torch.ops.aten.permute.default(view_484, [0, 2, 1, 3]);  view_484 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:61 in forward, code: v = self.v(x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        view_485: "f32[197, 192]" = torch.ops.aten.reshape.default(add_218, [197, 192]);  add_218 = None
        permute_317: "f32[192, 192]" = torch.ops.aten.permute.default(arg444_1, [1, 0]);  arg444_1 = None
        addmm_98: "f32[197, 192]" = torch.ops.aten.addmm.default(arg445_1, view_485, permute_317);  arg445_1 = view_485 = permute_317 = None
        view_486: "f32[1, 197, 192]" = torch.ops.aten.reshape.default(addmm_98, [1, 197, 192]);  addmm_98 = None
        view_487: "f32[1, 197, 4, 48]" = torch.ops.aten.reshape.default(view_486, [1, 197, 4, 48]);  view_486 = None
        permute_318: "f32[1, 4, 197, 48]" = torch.ops.aten.permute.default(view_487, [0, 2, 1, 3]);  view_487 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:64 in forward, code: x_cls = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_314, permute_316, permute_318, None, False);  permute_314 = permute_316 = permute_318 = None
        getitem_98: "f32[1, 4, 1, 48]" = _scaled_dot_product_efficient_attention[0];  _scaled_dot_product_efficient_attention = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:75 in forward, code: x_cls = x_cls.transpose(1, 2).reshape(B, 1, C)
        permute_319: "f32[1, 1, 4, 48]" = torch.ops.aten.permute.default(getitem_98, [0, 2, 1, 3]);  getitem_98 = None
        view_488: "f32[1, 1, 192]" = torch.ops.aten.reshape.default(permute_319, [1, 1, 192]);  permute_319 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:76 in forward, code: x_cls = self.proj(x_cls)
        view_489: "f32[1, 192]" = torch.ops.aten.reshape.default(view_488, [1, 192]);  view_488 = None
        permute_320: "f32[192, 192]" = torch.ops.aten.permute.default(arg446_1, [1, 0]);  arg446_1 = None
        mm_default_5: "f32[1, 192]" = torch.ops.aten.mm.default(view_489, permute_320);  view_489 = permute_320 = None
        add_tensor_5: "f32[1, 192]" = torch.ops.aten.add.Tensor(arg447_1, mm_default_5);  arg447_1 = mm_default_5 = None
        view_490: "f32[1, 1, 192]" = torch.ops.aten.reshape.default(add_tensor_5, [1, 1, 192]);  add_tensor_5 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:128 in forward, code: x_cls = x_cls + self.drop_path(self.gamma_1 * self.attn(self.norm1(u)))
        mul_242: "f32[1, 1, 192]" = torch.ops.aten.mul.Tensor(arg437_1, view_490);  arg437_1 = view_490 = None
        add_219: "f32[1, 1, 192]" = torch.ops.aten.add.Tensor(expand_96, mul_242);  expand_96 = mul_242 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:129 in forward, code: x_cls = x_cls + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x_cls)))
        var_mean_49 = torch.ops.aten.var_mean.correction(add_219, [2], correction = 0, keepdim = True)
        getitem_102: "f32[1, 1, 1]" = var_mean_49[0]
        getitem_103: "f32[1, 1, 1]" = var_mean_49[1];  var_mean_49 = None
        sub_73: "f32[1, 1, 192]" = torch.ops.aten.sub.Tensor(add_219, getitem_103);  getitem_103 = None
        add_220: "f32[1, 1, 1]" = torch.ops.aten.add.Tensor(getitem_102, 1e-06);  getitem_102 = None
        rsqrt_49: "f32[1, 1, 1]" = torch.ops.aten.rsqrt.default(add_220);  add_220 = None
        mul_243: "f32[1, 1, 192]" = torch.ops.aten.mul.Tensor(sub_73, rsqrt_49);  sub_73 = rsqrt_49 = None
        mul_244: "f32[1, 1, 192]" = torch.ops.aten.mul.Tensor(mul_243, arg449_1);  mul_243 = arg449_1 = None
        add_221: "f32[1, 1, 192]" = torch.ops.aten.add.Tensor(mul_244, arg450_1);  mul_244 = arg450_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_491: "f32[1, 192]" = torch.ops.aten.reshape.default(add_221, [1, 192]);  add_221 = None
        permute_321: "f32[192, 768]" = torch.ops.aten.permute.default(arg451_1, [1, 0]);  arg451_1 = None
        mm_default_4: "f32[1, 768]" = torch.ops.aten.mm.default(view_491, permute_321);  view_491 = permute_321 = None
        add_tensor_4: "f32[1, 768]" = torch.ops.aten.add.Tensor(arg452_1, mm_default_4);  arg452_1 = mm_default_4 = None
        view_492: "f32[1, 1, 768]" = torch.ops.aten.reshape.default(add_tensor_4, [1, 1, 768]);  add_tensor_4 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        mul_245: "f32[1, 1, 768]" = torch.ops.aten.mul.Tensor(view_492, 0.5)
        mul_246: "f32[1, 1, 768]" = torch.ops.aten.mul.Tensor(view_492, 0.7071067811865476);  view_492 = None
        erf_24: "f32[1, 1, 768]" = torch.ops.aten.erf.default(mul_246);  mul_246 = None
        add_222: "f32[1, 1, 768]" = torch.ops.aten.add.Tensor(erf_24, 1);  erf_24 = None
        mul_247: "f32[1, 1, 768]" = torch.ops.aten.mul.Tensor(mul_245, add_222);  mul_245 = add_222 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_493: "f32[1, 768]" = torch.ops.aten.reshape.default(mul_247, [1, 768]);  mul_247 = None
        permute_322: "f32[768, 192]" = torch.ops.aten.permute.default(arg453_1, [1, 0]);  arg453_1 = None
        mm_default_3: "f32[1, 192]" = torch.ops.aten.mm.default(view_493, permute_322);  view_493 = permute_322 = None
        add_tensor_3: "f32[1, 192]" = torch.ops.aten.add.Tensor(arg454_1, mm_default_3);  arg454_1 = mm_default_3 = None
        view_494: "f32[1, 1, 192]" = torch.ops.aten.reshape.default(add_tensor_3, [1, 1, 192]);  add_tensor_3 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:129 in forward, code: x_cls = x_cls + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x_cls)))
        mul_248: "f32[1, 1, 192]" = torch.ops.aten.mul.Tensor(arg448_1, view_494);  arg448_1 = view_494 = None
        add_223: "f32[1, 1, 192]" = torch.ops.aten.add.Tensor(add_219, mul_248);  add_219 = mul_248 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:127 in forward, code: u = torch.cat((x_cls, x), dim=1)
        cat_1: "f32[1, 197, 192]" = torch.ops.aten.cat.default([add_223, add_216], 1)

        # File: /workspace/work/survey/deps/timm/models/cait.py:128 in forward, code: x_cls = x_cls + self.drop_path(self.gamma_1 * self.attn(self.norm1(u)))
        var_mean_50 = torch.ops.aten.var_mean.correction(cat_1, [2], correction = 0, keepdim = True)
        getitem_104: "f32[1, 197, 1]" = var_mean_50[0]
        getitem_105: "f32[1, 197, 1]" = var_mean_50[1];  var_mean_50 = None
        sub_74: "f32[1, 197, 192]" = torch.ops.aten.sub.Tensor(cat_1, getitem_105);  cat_1 = getitem_105 = None
        add_224: "f32[1, 197, 1]" = torch.ops.aten.add.Tensor(getitem_104, 1e-06);  getitem_104 = None
        rsqrt_50: "f32[1, 197, 1]" = torch.ops.aten.rsqrt.default(add_224);  add_224 = None
        mul_249: "f32[1, 197, 192]" = torch.ops.aten.mul.Tensor(sub_74, rsqrt_50);  sub_74 = rsqrt_50 = None
        mul_250: "f32[1, 197, 192]" = torch.ops.aten.mul.Tensor(mul_249, arg456_1);  mul_249 = arg456_1 = None
        add_225: "f32[1, 197, 192]" = torch.ops.aten.add.Tensor(mul_250, arg457_1);  mul_250 = arg457_1 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:59 in forward, code: q = self.q(x[:, 0]).unsqueeze(1).reshape(B, 1, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        select_73: "f32[1, 192]" = torch.ops.aten.select.int(add_225, 1, 0)
        permute_323: "f32[192, 192]" = torch.ops.aten.permute.default(arg458_1, [1, 0]);  arg458_1 = None
        addmm_102: "f32[1, 192]" = torch.ops.aten.addmm.default(arg459_1, select_73, permute_323);  arg459_1 = select_73 = permute_323 = None
        unsqueeze_1: "f32[1, 1, 192]" = torch.ops.aten.unsqueeze.default(addmm_102, 1);  addmm_102 = None
        view_495: "f32[1, 1, 4, 48]" = torch.ops.aten.reshape.default(unsqueeze_1, [1, 1, 4, 48]);  unsqueeze_1 = None
        permute_324: "f32[1, 4, 1, 48]" = torch.ops.aten.permute.default(view_495, [0, 2, 1, 3]);  view_495 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:60 in forward, code: k = self.k(x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        view_496: "f32[197, 192]" = torch.ops.aten.reshape.default(add_225, [197, 192])
        permute_325: "f32[192, 192]" = torch.ops.aten.permute.default(arg460_1, [1, 0]);  arg460_1 = None
        addmm_103: "f32[197, 192]" = torch.ops.aten.addmm.default(arg461_1, view_496, permute_325);  arg461_1 = view_496 = permute_325 = None
        view_497: "f32[1, 197, 192]" = torch.ops.aten.reshape.default(addmm_103, [1, 197, 192]);  addmm_103 = None
        view_498: "f32[1, 197, 4, 48]" = torch.ops.aten.reshape.default(view_497, [1, 197, 4, 48]);  view_497 = None
        permute_326: "f32[1, 4, 197, 48]" = torch.ops.aten.permute.default(view_498, [0, 2, 1, 3]);  view_498 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:61 in forward, code: v = self.v(x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        view_499: "f32[197, 192]" = torch.ops.aten.reshape.default(add_225, [197, 192]);  add_225 = None
        permute_327: "f32[192, 192]" = torch.ops.aten.permute.default(arg462_1, [1, 0]);  arg462_1 = None
        addmm_104: "f32[197, 192]" = torch.ops.aten.addmm.default(arg463_1, view_499, permute_327);  arg463_1 = view_499 = permute_327 = None
        view_500: "f32[1, 197, 192]" = torch.ops.aten.reshape.default(addmm_104, [1, 197, 192]);  addmm_104 = None
        view_501: "f32[1, 197, 4, 48]" = torch.ops.aten.reshape.default(view_500, [1, 197, 4, 48]);  view_500 = None
        permute_328: "f32[1, 4, 197, 48]" = torch.ops.aten.permute.default(view_501, [0, 2, 1, 3]);  view_501 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:64 in forward, code: x_cls = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_1 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_324, permute_326, permute_328, None, False);  permute_324 = permute_326 = permute_328 = None
        getitem_106: "f32[1, 4, 1, 48]" = _scaled_dot_product_efficient_attention_1[0];  _scaled_dot_product_efficient_attention_1 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:75 in forward, code: x_cls = x_cls.transpose(1, 2).reshape(B, 1, C)
        permute_329: "f32[1, 1, 4, 48]" = torch.ops.aten.permute.default(getitem_106, [0, 2, 1, 3]);  getitem_106 = None
        view_502: "f32[1, 1, 192]" = torch.ops.aten.reshape.default(permute_329, [1, 1, 192]);  permute_329 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:76 in forward, code: x_cls = self.proj(x_cls)
        view_503: "f32[1, 192]" = torch.ops.aten.reshape.default(view_502, [1, 192]);  view_502 = None
        permute_330: "f32[192, 192]" = torch.ops.aten.permute.default(arg464_1, [1, 0]);  arg464_1 = None
        mm_default_2: "f32[1, 192]" = torch.ops.aten.mm.default(view_503, permute_330);  view_503 = permute_330 = None
        add_tensor_2: "f32[1, 192]" = torch.ops.aten.add.Tensor(arg465_1, mm_default_2);  arg465_1 = mm_default_2 = None
        view_504: "f32[1, 1, 192]" = torch.ops.aten.reshape.default(add_tensor_2, [1, 1, 192]);  add_tensor_2 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:128 in forward, code: x_cls = x_cls + self.drop_path(self.gamma_1 * self.attn(self.norm1(u)))
        mul_251: "f32[1, 1, 192]" = torch.ops.aten.mul.Tensor(arg455_1, view_504);  arg455_1 = view_504 = None
        add_226: "f32[1, 1, 192]" = torch.ops.aten.add.Tensor(add_223, mul_251);  add_223 = mul_251 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:129 in forward, code: x_cls = x_cls + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x_cls)))
        var_mean_51 = torch.ops.aten.var_mean.correction(add_226, [2], correction = 0, keepdim = True)
        getitem_110: "f32[1, 1, 1]" = var_mean_51[0]
        getitem_111: "f32[1, 1, 1]" = var_mean_51[1];  var_mean_51 = None
        sub_75: "f32[1, 1, 192]" = torch.ops.aten.sub.Tensor(add_226, getitem_111);  getitem_111 = None
        add_227: "f32[1, 1, 1]" = torch.ops.aten.add.Tensor(getitem_110, 1e-06);  getitem_110 = None
        rsqrt_51: "f32[1, 1, 1]" = torch.ops.aten.rsqrt.default(add_227);  add_227 = None
        mul_252: "f32[1, 1, 192]" = torch.ops.aten.mul.Tensor(sub_75, rsqrt_51);  sub_75 = rsqrt_51 = None
        mul_253: "f32[1, 1, 192]" = torch.ops.aten.mul.Tensor(mul_252, arg467_1);  mul_252 = arg467_1 = None
        add_228: "f32[1, 1, 192]" = torch.ops.aten.add.Tensor(mul_253, arg468_1);  mul_253 = arg468_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_505: "f32[1, 192]" = torch.ops.aten.reshape.default(add_228, [1, 192]);  add_228 = None
        permute_331: "f32[192, 768]" = torch.ops.aten.permute.default(arg469_1, [1, 0]);  arg469_1 = None
        mm_default_1: "f32[1, 768]" = torch.ops.aten.mm.default(view_505, permute_331);  view_505 = permute_331 = None
        add_tensor_1: "f32[1, 768]" = torch.ops.aten.add.Tensor(arg470_1, mm_default_1);  arg470_1 = mm_default_1 = None
        view_506: "f32[1, 1, 768]" = torch.ops.aten.reshape.default(add_tensor_1, [1, 1, 768]);  add_tensor_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        mul_254: "f32[1, 1, 768]" = torch.ops.aten.mul.Tensor(view_506, 0.5)
        mul_255: "f32[1, 1, 768]" = torch.ops.aten.mul.Tensor(view_506, 0.7071067811865476);  view_506 = None
        erf_25: "f32[1, 1, 768]" = torch.ops.aten.erf.default(mul_255);  mul_255 = None
        add_229: "f32[1, 1, 768]" = torch.ops.aten.add.Tensor(erf_25, 1);  erf_25 = None
        mul_256: "f32[1, 1, 768]" = torch.ops.aten.mul.Tensor(mul_254, add_229);  mul_254 = add_229 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_507: "f32[1, 768]" = torch.ops.aten.reshape.default(mul_256, [1, 768]);  mul_256 = None
        permute_332: "f32[768, 192]" = torch.ops.aten.permute.default(arg471_1, [1, 0]);  arg471_1 = None
        mm_default: "f32[1, 192]" = torch.ops.aten.mm.default(view_507, permute_332);  view_507 = permute_332 = None
        add_tensor: "f32[1, 192]" = torch.ops.aten.add.Tensor(arg472_1, mm_default);  arg472_1 = mm_default = None
        view_508: "f32[1, 1, 192]" = torch.ops.aten.reshape.default(add_tensor, [1, 1, 192]);  add_tensor = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:129 in forward, code: x_cls = x_cls + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x_cls)))
        mul_257: "f32[1, 1, 192]" = torch.ops.aten.mul.Tensor(arg466_1, view_508);  arg466_1 = view_508 = None
        add_230: "f32[1, 1, 192]" = torch.ops.aten.add.Tensor(add_226, mul_257);  add_226 = mul_257 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:481 in forward_cls, code: return torch.cat((cls_tokens, x), dim=1)
        cat_2: "f32[1, 197, 192]" = torch.ops.aten.cat.default([add_230, add_216], 1);  add_230 = add_216 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:472 in forward_features, code: x = self.norm(x)
        var_mean_52 = torch.ops.aten.var_mean.correction(cat_2, [2], correction = 0, keepdim = True)
        getitem_112: "f32[1, 197, 1]" = var_mean_52[0]
        getitem_113: "f32[1, 197, 1]" = var_mean_52[1];  var_mean_52 = None
        sub_76: "f32[1, 197, 192]" = torch.ops.aten.sub.Tensor(cat_2, getitem_113);  cat_2 = getitem_113 = None
        add_231: "f32[1, 197, 1]" = torch.ops.aten.add.Tensor(getitem_112, 1e-06);  getitem_112 = None
        rsqrt_52: "f32[1, 197, 1]" = torch.ops.aten.rsqrt.default(add_231);  add_231 = None
        mul_258: "f32[1, 197, 192]" = torch.ops.aten.mul.Tensor(sub_76, rsqrt_52);  sub_76 = rsqrt_52 = None
        mul_259: "f32[1, 197, 192]" = torch.ops.aten.mul.Tensor(mul_258, arg473_1);  mul_258 = arg473_1 = None
        add_232: "f32[1, 197, 192]" = torch.ops.aten.add.Tensor(mul_259, arg474_1);  mul_259 = arg474_1 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:485 in forward_head, code: x = x[:, self.num_prefix_tokens:].mean(dim=1) if self.global_pool == 'avg' else x[:, 0]
        select_74: "f32[1, 192]" = torch.ops.aten.select.int(add_232, 1, 0);  add_232 = None

        # File: /workspace/work/survey/deps/timm/models/cait.py:487 in forward_head, code: return x if pre_logits else self.head(x)
        permute_333: "f32[192, 1000]" = torch.ops.aten.permute.default(arg475_1, [1, 0]);  arg475_1 = None
        addmm_108: "f32[1, 1000]" = torch.ops.aten.addmm.default(arg476_1, select_74, permute_333);  arg476_1 = select_74 = permute_333 = None
        return (addmm_108,)

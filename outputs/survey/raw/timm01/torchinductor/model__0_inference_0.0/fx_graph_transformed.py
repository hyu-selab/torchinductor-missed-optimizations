class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[16, 3, 3, 3]", arg1_1: "f32[1, 3, 256, 256]", arg2_1: "f32[16]", arg3_1: "f32[16]", arg4_1: "f32[16]", arg5_1: "f32[16]", arg6_1: "f32[32, 16, 1, 1]", arg7_1: "f32[32]", arg8_1: "f32[32]", arg9_1: "f32[32]", arg10_1: "f32[32]", arg11_1: "f32[32, 1, 3, 3]", arg12_1: "f32[32]", arg13_1: "f32[32]", arg14_1: "f32[32]", arg15_1: "f32[32]", arg16_1: "f32[16, 32, 1, 1]", arg17_1: "f32[16]", arg18_1: "f32[16]", arg19_1: "f32[16]", arg20_1: "f32[16]", arg21_1: "f32[32, 16, 1, 1]", arg22_1: "f32[32]", arg23_1: "f32[32]", arg24_1: "f32[32]", arg25_1: "f32[32]", arg26_1: "f32[32, 1, 3, 3]", arg27_1: "f32[32]", arg28_1: "f32[32]", arg29_1: "f32[32]", arg30_1: "f32[32]", arg31_1: "f32[24, 32, 1, 1]", arg32_1: "f32[24]", arg33_1: "f32[24]", arg34_1: "f32[24]", arg35_1: "f32[24]", arg36_1: "f32[48, 24, 1, 1]", arg37_1: "f32[48]", arg38_1: "f32[48]", arg39_1: "f32[48]", arg40_1: "f32[48]", arg41_1: "f32[48, 1, 3, 3]", arg42_1: "f32[48]", arg43_1: "f32[48]", arg44_1: "f32[48]", arg45_1: "f32[48]", arg46_1: "f32[24, 48, 1, 1]", arg47_1: "f32[24]", arg48_1: "f32[24]", arg49_1: "f32[24]", arg50_1: "f32[24]", arg51_1: "f32[48, 24, 1, 1]", arg52_1: "f32[48]", arg53_1: "f32[48]", arg54_1: "f32[48]", arg55_1: "f32[48]", arg56_1: "f32[48, 1, 3, 3]", arg57_1: "f32[48]", arg58_1: "f32[48]", arg59_1: "f32[48]", arg60_1: "f32[48]", arg61_1: "f32[24, 48, 1, 1]", arg62_1: "f32[24]", arg63_1: "f32[24]", arg64_1: "f32[24]", arg65_1: "f32[24]", arg66_1: "f32[48, 24, 1, 1]", arg67_1: "f32[48]", arg68_1: "f32[48]", arg69_1: "f32[48]", arg70_1: "f32[48]", arg71_1: "f32[48, 1, 3, 3]", arg72_1: "f32[48]", arg73_1: "f32[48]", arg74_1: "f32[48]", arg75_1: "f32[48]", arg76_1: "f32[48, 48, 1, 1]", arg77_1: "f32[48]", arg78_1: "f32[48]", arg79_1: "f32[48]", arg80_1: "f32[48]", arg81_1: "f32[48, 48, 3, 3]", arg82_1: "f32[48]", arg83_1: "f32[48]", arg84_1: "f32[48]", arg85_1: "f32[48]", arg86_1: "f32[64, 48, 1, 1]", arg87_1: "f32[64]", arg88_1: "f32[64]", arg89_1: "f32[192, 64]", arg90_1: "f32[192]", arg91_1: "f32[64, 64]", arg92_1: "f32[64]", arg93_1: "f32[64]", arg94_1: "f32[64]", arg95_1: "f32[128, 64]", arg96_1: "f32[128]", arg97_1: "f32[64, 128]", arg98_1: "f32[64]", arg99_1: "f32[64]", arg100_1: "f32[64]", arg101_1: "f32[192, 64]", arg102_1: "f32[192]", arg103_1: "f32[64, 64]", arg104_1: "f32[64]", arg105_1: "f32[64]", arg106_1: "f32[64]", arg107_1: "f32[128, 64]", arg108_1: "f32[128]", arg109_1: "f32[64, 128]", arg110_1: "f32[64]", arg111_1: "f32[64]", arg112_1: "f32[64]", arg113_1: "f32[48, 64, 1, 1]", arg114_1: "f32[48]", arg115_1: "f32[48]", arg116_1: "f32[48]", arg117_1: "f32[48]", arg118_1: "f32[48, 96, 3, 3]", arg119_1: "f32[48]", arg120_1: "f32[48]", arg121_1: "f32[48]", arg122_1: "f32[48]", arg123_1: "f32[96, 48, 1, 1]", arg124_1: "f32[96]", arg125_1: "f32[96]", arg126_1: "f32[96]", arg127_1: "f32[96]", arg128_1: "f32[96, 1, 3, 3]", arg129_1: "f32[96]", arg130_1: "f32[96]", arg131_1: "f32[96]", arg132_1: "f32[96]", arg133_1: "f32[64, 96, 1, 1]", arg134_1: "f32[64]", arg135_1: "f32[64]", arg136_1: "f32[64]", arg137_1: "f32[64]", arg138_1: "f32[64, 64, 3, 3]", arg139_1: "f32[64]", arg140_1: "f32[64]", arg141_1: "f32[64]", arg142_1: "f32[64]", arg143_1: "f32[80, 64, 1, 1]", arg144_1: "f32[80]", arg145_1: "f32[80]", arg146_1: "f32[240, 80]", arg147_1: "f32[240]", arg148_1: "f32[80, 80]", arg149_1: "f32[80]", arg150_1: "f32[80]", arg151_1: "f32[80]", arg152_1: "f32[160, 80]", arg153_1: "f32[160]", arg154_1: "f32[80, 160]", arg155_1: "f32[80]", arg156_1: "f32[80]", arg157_1: "f32[80]", arg158_1: "f32[240, 80]", arg159_1: "f32[240]", arg160_1: "f32[80, 80]", arg161_1: "f32[80]", arg162_1: "f32[80]", arg163_1: "f32[80]", arg164_1: "f32[160, 80]", arg165_1: "f32[160]", arg166_1: "f32[80, 160]", arg167_1: "f32[80]", arg168_1: "f32[80]", arg169_1: "f32[80]", arg170_1: "f32[240, 80]", arg171_1: "f32[240]", arg172_1: "f32[80, 80]", arg173_1: "f32[80]", arg174_1: "f32[80]", arg175_1: "f32[80]", arg176_1: "f32[160, 80]", arg177_1: "f32[160]", arg178_1: "f32[80, 160]", arg179_1: "f32[80]", arg180_1: "f32[80]", arg181_1: "f32[80]", arg182_1: "f32[240, 80]", arg183_1: "f32[240]", arg184_1: "f32[80, 80]", arg185_1: "f32[80]", arg186_1: "f32[80]", arg187_1: "f32[80]", arg188_1: "f32[160, 80]", arg189_1: "f32[160]", arg190_1: "f32[80, 160]", arg191_1: "f32[80]", arg192_1: "f32[80]", arg193_1: "f32[80]", arg194_1: "f32[64, 80, 1, 1]", arg195_1: "f32[64]", arg196_1: "f32[64]", arg197_1: "f32[64]", arg198_1: "f32[64]", arg199_1: "f32[64, 128, 3, 3]", arg200_1: "f32[64]", arg201_1: "f32[64]", arg202_1: "f32[64]", arg203_1: "f32[64]", arg204_1: "f32[128, 64, 1, 1]", arg205_1: "f32[128]", arg206_1: "f32[128]", arg207_1: "f32[128]", arg208_1: "f32[128]", arg209_1: "f32[128, 1, 3, 3]", arg210_1: "f32[128]", arg211_1: "f32[128]", arg212_1: "f32[128]", arg213_1: "f32[128]", arg214_1: "f32[80, 128, 1, 1]", arg215_1: "f32[80]", arg216_1: "f32[80]", arg217_1: "f32[80]", arg218_1: "f32[80]", arg219_1: "f32[80, 80, 3, 3]", arg220_1: "f32[80]", arg221_1: "f32[80]", arg222_1: "f32[80]", arg223_1: "f32[80]", arg224_1: "f32[96, 80, 1, 1]", arg225_1: "f32[96]", arg226_1: "f32[96]", arg227_1: "f32[288, 96]", arg228_1: "f32[288]", arg229_1: "f32[96, 96]", arg230_1: "f32[96]", arg231_1: "f32[96]", arg232_1: "f32[96]", arg233_1: "f32[192, 96]", arg234_1: "f32[192]", arg235_1: "f32[96, 192]", arg236_1: "f32[96]", arg237_1: "f32[96]", arg238_1: "f32[96]", arg239_1: "f32[288, 96]", arg240_1: "f32[288]", arg241_1: "f32[96, 96]", arg242_1: "f32[96]", arg243_1: "f32[96]", arg244_1: "f32[96]", arg245_1: "f32[192, 96]", arg246_1: "f32[192]", arg247_1: "f32[96, 192]", arg248_1: "f32[96]", arg249_1: "f32[96]", arg250_1: "f32[96]", arg251_1: "f32[288, 96]", arg252_1: "f32[288]", arg253_1: "f32[96, 96]", arg254_1: "f32[96]", arg255_1: "f32[96]", arg256_1: "f32[96]", arg257_1: "f32[192, 96]", arg258_1: "f32[192]", arg259_1: "f32[96, 192]", arg260_1: "f32[96]", arg261_1: "f32[96]", arg262_1: "f32[96]", arg263_1: "f32[80, 96, 1, 1]", arg264_1: "f32[80]", arg265_1: "f32[80]", arg266_1: "f32[80]", arg267_1: "f32[80]", arg268_1: "f32[80, 160, 3, 3]", arg269_1: "f32[80]", arg270_1: "f32[80]", arg271_1: "f32[80]", arg272_1: "f32[80]", arg273_1: "f32[320, 80, 1, 1]", arg274_1: "f32[320]", arg275_1: "f32[320]", arg276_1: "f32[320]", arg277_1: "f32[320]", arg278_1: "f32[1000, 320]", arg279_1: "f32[1000]"):
        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution: "f32[1, 16, 128, 128]" = torch.ops.aten.convolution.default(arg1_1, arg0_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 1);  arg1_1 = arg0_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg2_1, -1);  arg2_1 = None
        unsqueeze_1: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze, -1);  unsqueeze = None
        sub: "f32[1, 16, 128, 128]" = torch.ops.aten.sub.Tensor(convolution, unsqueeze_1);  convolution = unsqueeze_1 = None
        add: "f32[16]" = torch.ops.aten.add.Tensor(arg3_1, 1e-05);  arg3_1 = None
        rsqrt: "f32[16]" = torch.ops.aten.rsqrt.default(add);  add = None
        unsqueeze_2: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(rsqrt, -1);  rsqrt = None
        unsqueeze_3: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_2, -1);  unsqueeze_2 = None
        mul: "f32[1, 16, 128, 128]" = torch.ops.aten.mul.Tensor(sub, unsqueeze_3);  sub = unsqueeze_3 = None
        unsqueeze_4: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg4_1, -1);  arg4_1 = None
        unsqueeze_5: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_4, -1);  unsqueeze_4 = None
        mul_1: "f32[1, 16, 128, 128]" = torch.ops.aten.mul.Tensor(mul, unsqueeze_5);  mul = unsqueeze_5 = None
        unsqueeze_6: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg5_1, -1);  arg5_1 = None
        unsqueeze_7: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_6, -1);  unsqueeze_6 = None
        add_1: "f32[1, 16, 128, 128]" = torch.ops.aten.add.Tensor(mul_1, unsqueeze_7);  mul_1 = unsqueeze_7 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        neg: "f32[1, 16, 128, 128]" = torch.ops.aten.neg.default(add_1)
        exp: "f32[1, 16, 128, 128]" = torch.ops.aten.exp.default(neg);  neg = None
        add_2: "f32[1, 16, 128, 128]" = torch.ops.aten.add.Tensor(exp, 1);  exp = None
        div: "f32[1, 16, 128, 128]" = torch.ops.aten.div.Tensor(add_1, add_2);  add_1 = add_2 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_1: "f32[1, 32, 128, 128]" = torch.ops.aten.convolution.default(div, arg6_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg6_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_8: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg7_1, -1);  arg7_1 = None
        unsqueeze_9: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_8, -1);  unsqueeze_8 = None
        sub_1: "f32[1, 32, 128, 128]" = torch.ops.aten.sub.Tensor(convolution_1, unsqueeze_9);  convolution_1 = unsqueeze_9 = None
        add_3: "f32[32]" = torch.ops.aten.add.Tensor(arg8_1, 1e-05);  arg8_1 = None
        rsqrt_1: "f32[32]" = torch.ops.aten.rsqrt.default(add_3);  add_3 = None
        unsqueeze_10: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_1, -1);  rsqrt_1 = None
        unsqueeze_11: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_10, -1);  unsqueeze_10 = None
        mul_2: "f32[1, 32, 128, 128]" = torch.ops.aten.mul.Tensor(sub_1, unsqueeze_11);  sub_1 = unsqueeze_11 = None
        unsqueeze_12: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg9_1, -1);  arg9_1 = None
        unsqueeze_13: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_12, -1);  unsqueeze_12 = None
        mul_3: "f32[1, 32, 128, 128]" = torch.ops.aten.mul.Tensor(mul_2, unsqueeze_13);  mul_2 = unsqueeze_13 = None
        unsqueeze_14: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg10_1, -1);  arg10_1 = None
        unsqueeze_15: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_14, -1);  unsqueeze_14 = None
        add_4: "f32[1, 32, 128, 128]" = torch.ops.aten.add.Tensor(mul_3, unsqueeze_15);  mul_3 = unsqueeze_15 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        neg_1: "f32[1, 32, 128, 128]" = torch.ops.aten.neg.default(add_4)
        exp_1: "f32[1, 32, 128, 128]" = torch.ops.aten.exp.default(neg_1);  neg_1 = None
        add_5: "f32[1, 32, 128, 128]" = torch.ops.aten.add.Tensor(exp_1, 1);  exp_1 = None
        div_1: "f32[1, 32, 128, 128]" = torch.ops.aten.div.Tensor(add_4, add_5);  add_4 = add_5 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_2: "f32[1, 32, 128, 128]" = torch.ops.aten.convolution.default(div_1, arg11_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 32);  div_1 = arg11_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_16: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg12_1, -1);  arg12_1 = None
        unsqueeze_17: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_16, -1);  unsqueeze_16 = None
        sub_2: "f32[1, 32, 128, 128]" = torch.ops.aten.sub.Tensor(convolution_2, unsqueeze_17);  convolution_2 = unsqueeze_17 = None
        add_6: "f32[32]" = torch.ops.aten.add.Tensor(arg13_1, 1e-05);  arg13_1 = None
        rsqrt_2: "f32[32]" = torch.ops.aten.rsqrt.default(add_6);  add_6 = None
        unsqueeze_18: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_2, -1);  rsqrt_2 = None
        unsqueeze_19: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_18, -1);  unsqueeze_18 = None
        mul_4: "f32[1, 32, 128, 128]" = torch.ops.aten.mul.Tensor(sub_2, unsqueeze_19);  sub_2 = unsqueeze_19 = None
        unsqueeze_20: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg14_1, -1);  arg14_1 = None
        unsqueeze_21: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_20, -1);  unsqueeze_20 = None
        mul_5: "f32[1, 32, 128, 128]" = torch.ops.aten.mul.Tensor(mul_4, unsqueeze_21);  mul_4 = unsqueeze_21 = None
        unsqueeze_22: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg15_1, -1);  arg15_1 = None
        unsqueeze_23: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_22, -1);  unsqueeze_22 = None
        add_7: "f32[1, 32, 128, 128]" = torch.ops.aten.add.Tensor(mul_5, unsqueeze_23);  mul_5 = unsqueeze_23 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        neg_2: "f32[1, 32, 128, 128]" = torch.ops.aten.neg.default(add_7)
        exp_2: "f32[1, 32, 128, 128]" = torch.ops.aten.exp.default(neg_2);  neg_2 = None
        add_8: "f32[1, 32, 128, 128]" = torch.ops.aten.add.Tensor(exp_2, 1);  exp_2 = None
        div_2: "f32[1, 32, 128, 128]" = torch.ops.aten.div.Tensor(add_7, add_8);  add_7 = add_8 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_3: "f32[1, 16, 128, 128]" = torch.ops.aten.convolution.default(div_2, arg16_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_2 = arg16_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_24: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg17_1, -1);  arg17_1 = None
        unsqueeze_25: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_24, -1);  unsqueeze_24 = None
        sub_3: "f32[1, 16, 128, 128]" = torch.ops.aten.sub.Tensor(convolution_3, unsqueeze_25);  convolution_3 = unsqueeze_25 = None
        add_9: "f32[16]" = torch.ops.aten.add.Tensor(arg18_1, 1e-05);  arg18_1 = None
        rsqrt_3: "f32[16]" = torch.ops.aten.rsqrt.default(add_9);  add_9 = None
        unsqueeze_26: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_3, -1);  rsqrt_3 = None
        unsqueeze_27: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_26, -1);  unsqueeze_26 = None
        mul_6: "f32[1, 16, 128, 128]" = torch.ops.aten.mul.Tensor(sub_3, unsqueeze_27);  sub_3 = unsqueeze_27 = None
        unsqueeze_28: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg19_1, -1);  arg19_1 = None
        unsqueeze_29: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_28, -1);  unsqueeze_28 = None
        mul_7: "f32[1, 16, 128, 128]" = torch.ops.aten.mul.Tensor(mul_6, unsqueeze_29);  mul_6 = unsqueeze_29 = None
        unsqueeze_30: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg20_1, -1);  arg20_1 = None
        unsqueeze_31: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_30, -1);  unsqueeze_30 = None
        add_10: "f32[1, 16, 128, 128]" = torch.ops.aten.add.Tensor(mul_7, unsqueeze_31);  mul_7 = unsqueeze_31 = None

        # File: /workspace/work/survey/deps/timm/models/byobnet.py:509 in forward, code: x = x + self.shortcut(shortcut)
        add_11: "f32[1, 16, 128, 128]" = torch.ops.aten.add.Tensor(add_10, div);  add_10 = div = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_4: "f32[1, 32, 128, 128]" = torch.ops.aten.convolution.default(add_11, arg21_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_11 = arg21_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_32: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg22_1, -1);  arg22_1 = None
        unsqueeze_33: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_32, -1);  unsqueeze_32 = None
        sub_4: "f32[1, 32, 128, 128]" = torch.ops.aten.sub.Tensor(convolution_4, unsqueeze_33);  convolution_4 = unsqueeze_33 = None
        add_12: "f32[32]" = torch.ops.aten.add.Tensor(arg23_1, 1e-05);  arg23_1 = None
        rsqrt_4: "f32[32]" = torch.ops.aten.rsqrt.default(add_12);  add_12 = None
        unsqueeze_34: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_4, -1);  rsqrt_4 = None
        unsqueeze_35: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_34, -1);  unsqueeze_34 = None
        mul_8: "f32[1, 32, 128, 128]" = torch.ops.aten.mul.Tensor(sub_4, unsqueeze_35);  sub_4 = unsqueeze_35 = None
        unsqueeze_36: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg24_1, -1);  arg24_1 = None
        unsqueeze_37: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_36, -1);  unsqueeze_36 = None
        mul_9: "f32[1, 32, 128, 128]" = torch.ops.aten.mul.Tensor(mul_8, unsqueeze_37);  mul_8 = unsqueeze_37 = None
        unsqueeze_38: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg25_1, -1);  arg25_1 = None
        unsqueeze_39: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_38, -1);  unsqueeze_38 = None
        add_13: "f32[1, 32, 128, 128]" = torch.ops.aten.add.Tensor(mul_9, unsqueeze_39);  mul_9 = unsqueeze_39 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        neg_3: "f32[1, 32, 128, 128]" = torch.ops.aten.neg.default(add_13)
        exp_3: "f32[1, 32, 128, 128]" = torch.ops.aten.exp.default(neg_3);  neg_3 = None
        add_14: "f32[1, 32, 128, 128]" = torch.ops.aten.add.Tensor(exp_3, 1);  exp_3 = None
        div_3: "f32[1, 32, 128, 128]" = torch.ops.aten.div.Tensor(add_13, add_14);  add_13 = add_14 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_5: "f32[1, 32, 64, 64]" = torch.ops.aten.convolution.default(div_3, arg26_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 32);  div_3 = arg26_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_40: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg27_1, -1);  arg27_1 = None
        unsqueeze_41: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_40, -1);  unsqueeze_40 = None
        sub_5: "f32[1, 32, 64, 64]" = torch.ops.aten.sub.Tensor(convolution_5, unsqueeze_41);  convolution_5 = unsqueeze_41 = None
        add_15: "f32[32]" = torch.ops.aten.add.Tensor(arg28_1, 1e-05);  arg28_1 = None
        rsqrt_5: "f32[32]" = torch.ops.aten.rsqrt.default(add_15);  add_15 = None
        unsqueeze_42: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_5, -1);  rsqrt_5 = None
        unsqueeze_43: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_42, -1);  unsqueeze_42 = None
        mul_10: "f32[1, 32, 64, 64]" = torch.ops.aten.mul.Tensor(sub_5, unsqueeze_43);  sub_5 = unsqueeze_43 = None
        unsqueeze_44: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg29_1, -1);  arg29_1 = None
        unsqueeze_45: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_44, -1);  unsqueeze_44 = None
        mul_11: "f32[1, 32, 64, 64]" = torch.ops.aten.mul.Tensor(mul_10, unsqueeze_45);  mul_10 = unsqueeze_45 = None
        unsqueeze_46: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg30_1, -1);  arg30_1 = None
        unsqueeze_47: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_46, -1);  unsqueeze_46 = None
        add_16: "f32[1, 32, 64, 64]" = torch.ops.aten.add.Tensor(mul_11, unsqueeze_47);  mul_11 = unsqueeze_47 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        neg_4: "f32[1, 32, 64, 64]" = torch.ops.aten.neg.default(add_16)
        exp_4: "f32[1, 32, 64, 64]" = torch.ops.aten.exp.default(neg_4);  neg_4 = None
        add_17: "f32[1, 32, 64, 64]" = torch.ops.aten.add.Tensor(exp_4, 1);  exp_4 = None
        div_4: "f32[1, 32, 64, 64]" = torch.ops.aten.div.Tensor(add_16, add_17);  add_16 = add_17 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_6: "f32[1, 24, 64, 64]" = torch.ops.aten.convolution.default(div_4, arg31_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_4 = arg31_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_48: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg32_1, -1);  arg32_1 = None
        unsqueeze_49: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_48, -1);  unsqueeze_48 = None
        sub_6: "f32[1, 24, 64, 64]" = torch.ops.aten.sub.Tensor(convolution_6, unsqueeze_49);  convolution_6 = unsqueeze_49 = None
        add_18: "f32[24]" = torch.ops.aten.add.Tensor(arg33_1, 1e-05);  arg33_1 = None
        rsqrt_6: "f32[24]" = torch.ops.aten.rsqrt.default(add_18);  add_18 = None
        unsqueeze_50: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_6, -1);  rsqrt_6 = None
        unsqueeze_51: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_50, -1);  unsqueeze_50 = None
        mul_12: "f32[1, 24, 64, 64]" = torch.ops.aten.mul.Tensor(sub_6, unsqueeze_51);  sub_6 = unsqueeze_51 = None
        unsqueeze_52: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg34_1, -1);  arg34_1 = None
        unsqueeze_53: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_52, -1);  unsqueeze_52 = None
        mul_13: "f32[1, 24, 64, 64]" = torch.ops.aten.mul.Tensor(mul_12, unsqueeze_53);  mul_12 = unsqueeze_53 = None
        unsqueeze_54: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg35_1, -1);  arg35_1 = None
        unsqueeze_55: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_54, -1);  unsqueeze_54 = None
        add_19: "f32[1, 24, 64, 64]" = torch.ops.aten.add.Tensor(mul_13, unsqueeze_55);  mul_13 = unsqueeze_55 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_7: "f32[1, 48, 64, 64]" = torch.ops.aten.convolution.default(add_19, arg36_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg36_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_56: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg37_1, -1);  arg37_1 = None
        unsqueeze_57: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_56, -1);  unsqueeze_56 = None
        sub_7: "f32[1, 48, 64, 64]" = torch.ops.aten.sub.Tensor(convolution_7, unsqueeze_57);  convolution_7 = unsqueeze_57 = None
        add_20: "f32[48]" = torch.ops.aten.add.Tensor(arg38_1, 1e-05);  arg38_1 = None
        rsqrt_7: "f32[48]" = torch.ops.aten.rsqrt.default(add_20);  add_20 = None
        unsqueeze_58: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_7, -1);  rsqrt_7 = None
        unsqueeze_59: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_58, -1);  unsqueeze_58 = None
        mul_14: "f32[1, 48, 64, 64]" = torch.ops.aten.mul.Tensor(sub_7, unsqueeze_59);  sub_7 = unsqueeze_59 = None
        unsqueeze_60: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg39_1, -1);  arg39_1 = None
        unsqueeze_61: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_60, -1);  unsqueeze_60 = None
        mul_15: "f32[1, 48, 64, 64]" = torch.ops.aten.mul.Tensor(mul_14, unsqueeze_61);  mul_14 = unsqueeze_61 = None
        unsqueeze_62: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg40_1, -1);  arg40_1 = None
        unsqueeze_63: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_62, -1);  unsqueeze_62 = None
        add_21: "f32[1, 48, 64, 64]" = torch.ops.aten.add.Tensor(mul_15, unsqueeze_63);  mul_15 = unsqueeze_63 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        neg_5: "f32[1, 48, 64, 64]" = torch.ops.aten.neg.default(add_21)
        exp_5: "f32[1, 48, 64, 64]" = torch.ops.aten.exp.default(neg_5);  neg_5 = None
        add_22: "f32[1, 48, 64, 64]" = torch.ops.aten.add.Tensor(exp_5, 1);  exp_5 = None
        div_5: "f32[1, 48, 64, 64]" = torch.ops.aten.div.Tensor(add_21, add_22);  add_21 = add_22 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_8: "f32[1, 48, 64, 64]" = torch.ops.aten.convolution.default(div_5, arg41_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 48);  div_5 = arg41_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_64: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg42_1, -1);  arg42_1 = None
        unsqueeze_65: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_64, -1);  unsqueeze_64 = None
        sub_8: "f32[1, 48, 64, 64]" = torch.ops.aten.sub.Tensor(convolution_8, unsqueeze_65);  convolution_8 = unsqueeze_65 = None
        add_23: "f32[48]" = torch.ops.aten.add.Tensor(arg43_1, 1e-05);  arg43_1 = None
        rsqrt_8: "f32[48]" = torch.ops.aten.rsqrt.default(add_23);  add_23 = None
        unsqueeze_66: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_8, -1);  rsqrt_8 = None
        unsqueeze_67: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_66, -1);  unsqueeze_66 = None
        mul_16: "f32[1, 48, 64, 64]" = torch.ops.aten.mul.Tensor(sub_8, unsqueeze_67);  sub_8 = unsqueeze_67 = None
        unsqueeze_68: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg44_1, -1);  arg44_1 = None
        unsqueeze_69: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_68, -1);  unsqueeze_68 = None
        mul_17: "f32[1, 48, 64, 64]" = torch.ops.aten.mul.Tensor(mul_16, unsqueeze_69);  mul_16 = unsqueeze_69 = None
        unsqueeze_70: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg45_1, -1);  arg45_1 = None
        unsqueeze_71: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_70, -1);  unsqueeze_70 = None
        add_24: "f32[1, 48, 64, 64]" = torch.ops.aten.add.Tensor(mul_17, unsqueeze_71);  mul_17 = unsqueeze_71 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        neg_6: "f32[1, 48, 64, 64]" = torch.ops.aten.neg.default(add_24)
        exp_6: "f32[1, 48, 64, 64]" = torch.ops.aten.exp.default(neg_6);  neg_6 = None
        add_25: "f32[1, 48, 64, 64]" = torch.ops.aten.add.Tensor(exp_6, 1);  exp_6 = None
        div_6: "f32[1, 48, 64, 64]" = torch.ops.aten.div.Tensor(add_24, add_25);  add_24 = add_25 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_9: "f32[1, 24, 64, 64]" = torch.ops.aten.convolution.default(div_6, arg46_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_6 = arg46_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_72: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg47_1, -1);  arg47_1 = None
        unsqueeze_73: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_72, -1);  unsqueeze_72 = None
        sub_9: "f32[1, 24, 64, 64]" = torch.ops.aten.sub.Tensor(convolution_9, unsqueeze_73);  convolution_9 = unsqueeze_73 = None
        add_26: "f32[24]" = torch.ops.aten.add.Tensor(arg48_1, 1e-05);  arg48_1 = None
        rsqrt_9: "f32[24]" = torch.ops.aten.rsqrt.default(add_26);  add_26 = None
        unsqueeze_74: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_9, -1);  rsqrt_9 = None
        unsqueeze_75: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_74, -1);  unsqueeze_74 = None
        mul_18: "f32[1, 24, 64, 64]" = torch.ops.aten.mul.Tensor(sub_9, unsqueeze_75);  sub_9 = unsqueeze_75 = None
        unsqueeze_76: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg49_1, -1);  arg49_1 = None
        unsqueeze_77: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_76, -1);  unsqueeze_76 = None
        mul_19: "f32[1, 24, 64, 64]" = torch.ops.aten.mul.Tensor(mul_18, unsqueeze_77);  mul_18 = unsqueeze_77 = None
        unsqueeze_78: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg50_1, -1);  arg50_1 = None
        unsqueeze_79: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_78, -1);  unsqueeze_78 = None
        add_27: "f32[1, 24, 64, 64]" = torch.ops.aten.add.Tensor(mul_19, unsqueeze_79);  mul_19 = unsqueeze_79 = None

        # File: /workspace/work/survey/deps/timm/models/byobnet.py:509 in forward, code: x = x + self.shortcut(shortcut)
        add_28: "f32[1, 24, 64, 64]" = torch.ops.aten.add.Tensor(add_27, add_19);  add_27 = add_19 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_10: "f32[1, 48, 64, 64]" = torch.ops.aten.convolution.default(add_28, arg51_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg51_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_80: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg52_1, -1);  arg52_1 = None
        unsqueeze_81: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_80, -1);  unsqueeze_80 = None
        sub_10: "f32[1, 48, 64, 64]" = torch.ops.aten.sub.Tensor(convolution_10, unsqueeze_81);  convolution_10 = unsqueeze_81 = None
        add_29: "f32[48]" = torch.ops.aten.add.Tensor(arg53_1, 1e-05);  arg53_1 = None
        rsqrt_10: "f32[48]" = torch.ops.aten.rsqrt.default(add_29);  add_29 = None
        unsqueeze_82: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_10, -1);  rsqrt_10 = None
        unsqueeze_83: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_82, -1);  unsqueeze_82 = None
        mul_20: "f32[1, 48, 64, 64]" = torch.ops.aten.mul.Tensor(sub_10, unsqueeze_83);  sub_10 = unsqueeze_83 = None
        unsqueeze_84: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg54_1, -1);  arg54_1 = None
        unsqueeze_85: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_84, -1);  unsqueeze_84 = None
        mul_21: "f32[1, 48, 64, 64]" = torch.ops.aten.mul.Tensor(mul_20, unsqueeze_85);  mul_20 = unsqueeze_85 = None
        unsqueeze_86: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg55_1, -1);  arg55_1 = None
        unsqueeze_87: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_86, -1);  unsqueeze_86 = None
        add_30: "f32[1, 48, 64, 64]" = torch.ops.aten.add.Tensor(mul_21, unsqueeze_87);  mul_21 = unsqueeze_87 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        neg_7: "f32[1, 48, 64, 64]" = torch.ops.aten.neg.default(add_30)
        exp_7: "f32[1, 48, 64, 64]" = torch.ops.aten.exp.default(neg_7);  neg_7 = None
        add_31: "f32[1, 48, 64, 64]" = torch.ops.aten.add.Tensor(exp_7, 1);  exp_7 = None
        div_7: "f32[1, 48, 64, 64]" = torch.ops.aten.div.Tensor(add_30, add_31);  add_30 = add_31 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_11: "f32[1, 48, 64, 64]" = torch.ops.aten.convolution.default(div_7, arg56_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 48);  div_7 = arg56_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_88: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg57_1, -1);  arg57_1 = None
        unsqueeze_89: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_88, -1);  unsqueeze_88 = None
        sub_11: "f32[1, 48, 64, 64]" = torch.ops.aten.sub.Tensor(convolution_11, unsqueeze_89);  convolution_11 = unsqueeze_89 = None
        add_32: "f32[48]" = torch.ops.aten.add.Tensor(arg58_1, 1e-05);  arg58_1 = None
        rsqrt_11: "f32[48]" = torch.ops.aten.rsqrt.default(add_32);  add_32 = None
        unsqueeze_90: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_11, -1);  rsqrt_11 = None
        unsqueeze_91: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_90, -1);  unsqueeze_90 = None
        mul_22: "f32[1, 48, 64, 64]" = torch.ops.aten.mul.Tensor(sub_11, unsqueeze_91);  sub_11 = unsqueeze_91 = None
        unsqueeze_92: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg59_1, -1);  arg59_1 = None
        unsqueeze_93: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_92, -1);  unsqueeze_92 = None
        mul_23: "f32[1, 48, 64, 64]" = torch.ops.aten.mul.Tensor(mul_22, unsqueeze_93);  mul_22 = unsqueeze_93 = None
        unsqueeze_94: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg60_1, -1);  arg60_1 = None
        unsqueeze_95: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_94, -1);  unsqueeze_94 = None
        add_33: "f32[1, 48, 64, 64]" = torch.ops.aten.add.Tensor(mul_23, unsqueeze_95);  mul_23 = unsqueeze_95 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        neg_8: "f32[1, 48, 64, 64]" = torch.ops.aten.neg.default(add_33)
        exp_8: "f32[1, 48, 64, 64]" = torch.ops.aten.exp.default(neg_8);  neg_8 = None
        add_34: "f32[1, 48, 64, 64]" = torch.ops.aten.add.Tensor(exp_8, 1);  exp_8 = None
        div_8: "f32[1, 48, 64, 64]" = torch.ops.aten.div.Tensor(add_33, add_34);  add_33 = add_34 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_12: "f32[1, 24, 64, 64]" = torch.ops.aten.convolution.default(div_8, arg61_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_8 = arg61_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_96: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg62_1, -1);  arg62_1 = None
        unsqueeze_97: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_96, -1);  unsqueeze_96 = None
        sub_12: "f32[1, 24, 64, 64]" = torch.ops.aten.sub.Tensor(convolution_12, unsqueeze_97);  convolution_12 = unsqueeze_97 = None
        add_35: "f32[24]" = torch.ops.aten.add.Tensor(arg63_1, 1e-05);  arg63_1 = None
        rsqrt_12: "f32[24]" = torch.ops.aten.rsqrt.default(add_35);  add_35 = None
        unsqueeze_98: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_12, -1);  rsqrt_12 = None
        unsqueeze_99: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_98, -1);  unsqueeze_98 = None
        mul_24: "f32[1, 24, 64, 64]" = torch.ops.aten.mul.Tensor(sub_12, unsqueeze_99);  sub_12 = unsqueeze_99 = None
        unsqueeze_100: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg64_1, -1);  arg64_1 = None
        unsqueeze_101: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_100, -1);  unsqueeze_100 = None
        mul_25: "f32[1, 24, 64, 64]" = torch.ops.aten.mul.Tensor(mul_24, unsqueeze_101);  mul_24 = unsqueeze_101 = None
        unsqueeze_102: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg65_1, -1);  arg65_1 = None
        unsqueeze_103: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_102, -1);  unsqueeze_102 = None
        add_36: "f32[1, 24, 64, 64]" = torch.ops.aten.add.Tensor(mul_25, unsqueeze_103);  mul_25 = unsqueeze_103 = None

        # File: /workspace/work/survey/deps/timm/models/byobnet.py:509 in forward, code: x = x + self.shortcut(shortcut)
        add_37: "f32[1, 24, 64, 64]" = torch.ops.aten.add.Tensor(add_36, add_28);  add_36 = add_28 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_13: "f32[1, 48, 64, 64]" = torch.ops.aten.convolution.default(add_37, arg66_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_37 = arg66_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_104: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg67_1, -1);  arg67_1 = None
        unsqueeze_105: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_104, -1);  unsqueeze_104 = None
        sub_13: "f32[1, 48, 64, 64]" = torch.ops.aten.sub.Tensor(convolution_13, unsqueeze_105);  convolution_13 = unsqueeze_105 = None
        add_38: "f32[48]" = torch.ops.aten.add.Tensor(arg68_1, 1e-05);  arg68_1 = None
        rsqrt_13: "f32[48]" = torch.ops.aten.rsqrt.default(add_38);  add_38 = None
        unsqueeze_106: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_13, -1);  rsqrt_13 = None
        unsqueeze_107: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_106, -1);  unsqueeze_106 = None
        mul_26: "f32[1, 48, 64, 64]" = torch.ops.aten.mul.Tensor(sub_13, unsqueeze_107);  sub_13 = unsqueeze_107 = None
        unsqueeze_108: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg69_1, -1);  arg69_1 = None
        unsqueeze_109: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_108, -1);  unsqueeze_108 = None
        mul_27: "f32[1, 48, 64, 64]" = torch.ops.aten.mul.Tensor(mul_26, unsqueeze_109);  mul_26 = unsqueeze_109 = None
        unsqueeze_110: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg70_1, -1);  arg70_1 = None
        unsqueeze_111: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_110, -1);  unsqueeze_110 = None
        add_39: "f32[1, 48, 64, 64]" = torch.ops.aten.add.Tensor(mul_27, unsqueeze_111);  mul_27 = unsqueeze_111 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        neg_9: "f32[1, 48, 64, 64]" = torch.ops.aten.neg.default(add_39)
        exp_9: "f32[1, 48, 64, 64]" = torch.ops.aten.exp.default(neg_9);  neg_9 = None
        add_40: "f32[1, 48, 64, 64]" = torch.ops.aten.add.Tensor(exp_9, 1);  exp_9 = None
        div_9: "f32[1, 48, 64, 64]" = torch.ops.aten.div.Tensor(add_39, add_40);  add_39 = add_40 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_14: "f32[1, 48, 32, 32]" = torch.ops.aten.convolution.default(div_9, arg71_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 48);  div_9 = arg71_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_112: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg72_1, -1);  arg72_1 = None
        unsqueeze_113: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_112, -1);  unsqueeze_112 = None
        sub_14: "f32[1, 48, 32, 32]" = torch.ops.aten.sub.Tensor(convolution_14, unsqueeze_113);  convolution_14 = unsqueeze_113 = None
        add_41: "f32[48]" = torch.ops.aten.add.Tensor(arg73_1, 1e-05);  arg73_1 = None
        rsqrt_14: "f32[48]" = torch.ops.aten.rsqrt.default(add_41);  add_41 = None
        unsqueeze_114: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_14, -1);  rsqrt_14 = None
        unsqueeze_115: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_114, -1);  unsqueeze_114 = None
        mul_28: "f32[1, 48, 32, 32]" = torch.ops.aten.mul.Tensor(sub_14, unsqueeze_115);  sub_14 = unsqueeze_115 = None
        unsqueeze_116: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg74_1, -1);  arg74_1 = None
        unsqueeze_117: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_116, -1);  unsqueeze_116 = None
        mul_29: "f32[1, 48, 32, 32]" = torch.ops.aten.mul.Tensor(mul_28, unsqueeze_117);  mul_28 = unsqueeze_117 = None
        unsqueeze_118: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg75_1, -1);  arg75_1 = None
        unsqueeze_119: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_118, -1);  unsqueeze_118 = None
        add_42: "f32[1, 48, 32, 32]" = torch.ops.aten.add.Tensor(mul_29, unsqueeze_119);  mul_29 = unsqueeze_119 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        neg_10: "f32[1, 48, 32, 32]" = torch.ops.aten.neg.default(add_42)
        exp_10: "f32[1, 48, 32, 32]" = torch.ops.aten.exp.default(neg_10);  neg_10 = None
        add_43: "f32[1, 48, 32, 32]" = torch.ops.aten.add.Tensor(exp_10, 1);  exp_10 = None
        div_10: "f32[1, 48, 32, 32]" = torch.ops.aten.div.Tensor(add_42, add_43);  add_42 = add_43 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_15: "f32[1, 48, 32, 32]" = torch.ops.aten.convolution.default(div_10, arg76_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_10 = arg76_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_120: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg77_1, -1);  arg77_1 = None
        unsqueeze_121: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_120, -1);  unsqueeze_120 = None
        sub_15: "f32[1, 48, 32, 32]" = torch.ops.aten.sub.Tensor(convolution_15, unsqueeze_121);  convolution_15 = unsqueeze_121 = None
        add_44: "f32[48]" = torch.ops.aten.add.Tensor(arg78_1, 1e-05);  arg78_1 = None
        rsqrt_15: "f32[48]" = torch.ops.aten.rsqrt.default(add_44);  add_44 = None
        unsqueeze_122: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_15, -1);  rsqrt_15 = None
        unsqueeze_123: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_122, -1);  unsqueeze_122 = None
        mul_30: "f32[1, 48, 32, 32]" = torch.ops.aten.mul.Tensor(sub_15, unsqueeze_123);  sub_15 = unsqueeze_123 = None
        unsqueeze_124: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg79_1, -1);  arg79_1 = None
        unsqueeze_125: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_124, -1);  unsqueeze_124 = None
        mul_31: "f32[1, 48, 32, 32]" = torch.ops.aten.mul.Tensor(mul_30, unsqueeze_125);  mul_30 = unsqueeze_125 = None
        unsqueeze_126: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg80_1, -1);  arg80_1 = None
        unsqueeze_127: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_126, -1);  unsqueeze_126 = None
        add_45: "f32[1, 48, 32, 32]" = torch.ops.aten.add.Tensor(mul_31, unsqueeze_127);  mul_31 = unsqueeze_127 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_16: "f32[1, 48, 32, 32]" = torch.ops.aten.convolution.default(add_45, arg81_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  arg81_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_128: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg82_1, -1);  arg82_1 = None
        unsqueeze_129: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_128, -1);  unsqueeze_128 = None
        sub_16: "f32[1, 48, 32, 32]" = torch.ops.aten.sub.Tensor(convolution_16, unsqueeze_129);  convolution_16 = unsqueeze_129 = None
        add_46: "f32[48]" = torch.ops.aten.add.Tensor(arg83_1, 1e-05);  arg83_1 = None
        rsqrt_16: "f32[48]" = torch.ops.aten.rsqrt.default(add_46);  add_46 = None
        unsqueeze_130: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_16, -1);  rsqrt_16 = None
        unsqueeze_131: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_130, -1);  unsqueeze_130 = None
        mul_32: "f32[1, 48, 32, 32]" = torch.ops.aten.mul.Tensor(sub_16, unsqueeze_131);  sub_16 = unsqueeze_131 = None
        unsqueeze_132: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg84_1, -1);  arg84_1 = None
        unsqueeze_133: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_132, -1);  unsqueeze_132 = None
        mul_33: "f32[1, 48, 32, 32]" = torch.ops.aten.mul.Tensor(mul_32, unsqueeze_133);  mul_32 = unsqueeze_133 = None
        unsqueeze_134: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg85_1, -1);  arg85_1 = None
        unsqueeze_135: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_134, -1);  unsqueeze_134 = None
        add_47: "f32[1, 48, 32, 32]" = torch.ops.aten.add.Tensor(mul_33, unsqueeze_135);  mul_33 = unsqueeze_135 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        neg_11: "f32[1, 48, 32, 32]" = torch.ops.aten.neg.default(add_47)
        exp_11: "f32[1, 48, 32, 32]" = torch.ops.aten.exp.default(neg_11);  neg_11 = None
        add_48: "f32[1, 48, 32, 32]" = torch.ops.aten.add.Tensor(exp_11, 1);  exp_11 = None
        div_11: "f32[1, 48, 32, 32]" = torch.ops.aten.div.Tensor(add_47, add_48);  add_47 = add_48 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:243 in forward, code: x = self.conv_1x1(x)
        convolution_17: "f32[1, 64, 32, 32]" = torch.ops.aten.convolution.default(div_11, arg86_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_11 = arg86_1 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:258 in forward, code: x = x.reshape(B * C * num_patch_h, patch_h, num_patch_w, patch_w).transpose(1, 2)
        view: "f32[1024, 2, 16, 2]" = torch.ops.aten.reshape.default(convolution_17, [1024, 2, 16, 2]);  convolution_17 = None
        permute: "f32[1024, 16, 2, 2]" = torch.ops.aten.permute.default(view, [0, 2, 1, 3]);  view = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:260 in forward, code: x = x.reshape(B, C, num_patches, self.patch_area).transpose(1, 3).reshape(B * self.patch_area, num_patches, -1)
        clone: "f32[1024, 16, 2, 2]" = torch.ops.aten.clone.default(permute, memory_format = torch.contiguous_format);  permute = None
        view_1: "f32[1, 64, 256, 4]" = torch.ops.aten.reshape.default(clone, [1, 64, 256, 4]);  clone = None
        permute_1: "f32[1, 4, 256, 64]" = torch.ops.aten.permute.default(view_1, [0, 3, 2, 1]);  view_1 = None
        view_2: "f32[4, 256, 64]" = torch.ops.aten.reshape.default(permute_1, [4, 256, 64]);  permute_1 = None

        # File: /workspace/work/survey/deps/timm/models/vision_transformer.py:250 in forward, code: x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x), attn_mask=attn_mask, is_causal=is_causal)))
        clone_1: "f32[4, 256, 64]" = torch.ops.aten.clone.default(view_2, memory_format = torch.contiguous_format)
        var_mean = torch.ops.aten.var_mean.correction(clone_1, [2], correction = 0, keepdim = True)
        getitem: "f32[4, 256, 1]" = var_mean[0]
        getitem_1: "f32[4, 256, 1]" = var_mean[1];  var_mean = None
        sub_17: "f32[4, 256, 64]" = torch.ops.aten.sub.Tensor(clone_1, getitem_1);  clone_1 = getitem_1 = None
        add_49: "f32[4, 256, 1]" = torch.ops.aten.add.Tensor(getitem, 1e-05);  getitem = None
        rsqrt_17: "f32[4, 256, 1]" = torch.ops.aten.rsqrt.default(add_49);  add_49 = None
        mul_34: "f32[4, 256, 64]" = torch.ops.aten.mul.Tensor(sub_17, rsqrt_17);  sub_17 = rsqrt_17 = None
        mul_35: "f32[4, 256, 64]" = torch.ops.aten.mul.Tensor(mul_34, arg87_1);  mul_34 = arg87_1 = None
        add_50: "f32[4, 256, 64]" = torch.ops.aten.add.Tensor(mul_35, arg88_1);  mul_35 = arg88_1 = None

        # File: /workspace/work/survey/deps/timm/layers/attention.py:119 in forward, code: qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        view_3: "f32[1024, 64]" = torch.ops.aten.reshape.default(add_50, [1024, 64]);  add_50 = None
        permute_2: "f32[64, 192]" = torch.ops.aten.permute.default(arg89_1, [1, 0]);  arg89_1 = None
        addmm: "f32[1024, 192]" = torch.ops.aten.addmm.default(arg90_1, view_3, permute_2);  arg90_1 = view_3 = permute_2 = None
        view_4: "f32[4, 256, 192]" = torch.ops.aten.reshape.default(addmm, [4, 256, 192]);  addmm = None
        view_5: "f32[4, 256, 3, 4, 16]" = torch.ops.aten.reshape.default(view_4, [4, 256, 3, 4, 16]);  view_4 = None
        permute_3: "f32[3, 4, 4, 256, 16]" = torch.ops.aten.permute.default(view_5, [2, 0, 3, 1, 4]);  view_5 = None

        # File: /workspace/work/survey/deps/timm/layers/attention.py:120 in forward, code: q, k, v = qkv.unbind(0)
        unbind = torch.ops.aten.unbind.int(permute_3);  permute_3 = None
        getitem_2: "f32[4, 4, 256, 16]" = unbind[0]
        getitem_3: "f32[4, 4, 256, 16]" = unbind[1]
        getitem_4: "f32[4, 4, 256, 16]" = unbind[2];  unbind = None

        # File: /workspace/work/survey/deps/timm/layers/attention.py:124 in forward, code: x = F.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention = torch.ops.aten._scaled_dot_product_efficient_attention.default(getitem_2, getitem_3, getitem_4, None, False);  getitem_2 = getitem_3 = getitem_4 = None
        getitem_5: "f32[4, 4, 256, 16]" = _scaled_dot_product_efficient_attention[0];  _scaled_dot_product_efficient_attention = None

        # File: /workspace/work/survey/deps/timm/layers/attention.py:139 in forward, code: x = x.transpose(1, 2).reshape(B, N, self.attn_dim)
        permute_4: "f32[4, 256, 4, 16]" = torch.ops.aten.permute.default(getitem_5, [0, 2, 1, 3]);  getitem_5 = None
        view_6: "f32[4, 256, 64]" = torch.ops.aten.reshape.default(permute_4, [4, 256, 64]);  permute_4 = None

        # File: /workspace/work/survey/deps/timm/layers/attention.py:143 in forward, code: x = self.proj(x)
        view_7: "f32[1024, 64]" = torch.ops.aten.reshape.default(view_6, [1024, 64]);  view_6 = None
        permute_5: "f32[64, 64]" = torch.ops.aten.permute.default(arg91_1, [1, 0]);  arg91_1 = None
        mm_default_26: "f32[1024, 64]" = torch.ops.aten.mm.default(view_7, permute_5);  view_7 = permute_5 = None
        add_tensor_26: "f32[1024, 64]" = torch.ops.aten.add.Tensor(arg92_1, mm_default_26);  arg92_1 = mm_default_26 = None
        view_8: "f32[4, 256, 64]" = torch.ops.aten.reshape.default(add_tensor_26, [4, 256, 64]);  add_tensor_26 = None

        # File: /workspace/work/survey/deps/timm/models/vision_transformer.py:250 in forward, code: x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x), attn_mask=attn_mask, is_causal=is_causal)))
        add_51: "f32[4, 256, 64]" = torch.ops.aten.add.Tensor(view_2, view_8);  view_2 = view_8 = None

        # File: /workspace/work/survey/deps/timm/models/vision_transformer.py:251 in forward, code: x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        clone_2: "f32[4, 256, 64]" = torch.ops.aten.clone.default(add_51, memory_format = torch.contiguous_format)
        var_mean_1 = torch.ops.aten.var_mean.correction(clone_2, [2], correction = 0, keepdim = True)
        getitem_9: "f32[4, 256, 1]" = var_mean_1[0]
        getitem_10: "f32[4, 256, 1]" = var_mean_1[1];  var_mean_1 = None
        sub_18: "f32[4, 256, 64]" = torch.ops.aten.sub.Tensor(clone_2, getitem_10);  clone_2 = getitem_10 = None
        add_52: "f32[4, 256, 1]" = torch.ops.aten.add.Tensor(getitem_9, 1e-05);  getitem_9 = None
        rsqrt_18: "f32[4, 256, 1]" = torch.ops.aten.rsqrt.default(add_52);  add_52 = None
        mul_36: "f32[4, 256, 64]" = torch.ops.aten.mul.Tensor(sub_18, rsqrt_18);  sub_18 = rsqrt_18 = None
        mul_37: "f32[4, 256, 64]" = torch.ops.aten.mul.Tensor(mul_36, arg93_1);  mul_36 = arg93_1 = None
        add_53: "f32[4, 256, 64]" = torch.ops.aten.add.Tensor(mul_37, arg94_1);  mul_37 = arg94_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_9: "f32[1024, 64]" = torch.ops.aten.reshape.default(add_53, [1024, 64]);  add_53 = None
        permute_6: "f32[64, 128]" = torch.ops.aten.permute.default(arg95_1, [1, 0]);  arg95_1 = None
        mm_default_25: "f32[1024, 128]" = torch.ops.aten.mm.default(view_9, permute_6);  view_9 = permute_6 = None
        add_tensor_25: "f32[1024, 128]" = torch.ops.aten.add.Tensor(arg96_1, mm_default_25);  arg96_1 = mm_default_25 = None
        view_10: "f32[4, 256, 128]" = torch.ops.aten.reshape.default(add_tensor_25, [4, 256, 128]);  add_tensor_25 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        neg_12: "f32[4, 256, 128]" = torch.ops.aten.neg.default(view_10)
        exp_12: "f32[4, 256, 128]" = torch.ops.aten.exp.default(neg_12);  neg_12 = None
        add_54: "f32[4, 256, 128]" = torch.ops.aten.add.Tensor(exp_12, 1);  exp_12 = None
        div_12: "f32[4, 256, 128]" = torch.ops.aten.div.Tensor(view_10, add_54);  view_10 = add_54 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_11: "f32[1024, 128]" = torch.ops.aten.reshape.default(div_12, [1024, 128]);  div_12 = None
        permute_7: "f32[128, 64]" = torch.ops.aten.permute.default(arg97_1, [1, 0]);  arg97_1 = None
        mm_default_24: "f32[1024, 64]" = torch.ops.aten.mm.default(view_11, permute_7);  view_11 = permute_7 = None
        add_tensor_24: "f32[1024, 64]" = torch.ops.aten.add.Tensor(arg98_1, mm_default_24);  arg98_1 = mm_default_24 = None
        view_12: "f32[4, 256, 64]" = torch.ops.aten.reshape.default(add_tensor_24, [4, 256, 64]);  add_tensor_24 = None

        # File: /workspace/work/survey/deps/timm/models/vision_transformer.py:251 in forward, code: x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        add_55: "f32[4, 256, 64]" = torch.ops.aten.add.Tensor(add_51, view_12);  add_51 = view_12 = None

        # File: /workspace/work/survey/deps/timm/models/vision_transformer.py:250 in forward, code: x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x), attn_mask=attn_mask, is_causal=is_causal)))
        clone_3: "f32[4, 256, 64]" = torch.ops.aten.clone.default(add_55, memory_format = torch.contiguous_format)
        var_mean_2 = torch.ops.aten.var_mean.correction(clone_3, [2], correction = 0, keepdim = True)
        getitem_11: "f32[4, 256, 1]" = var_mean_2[0]
        getitem_12: "f32[4, 256, 1]" = var_mean_2[1];  var_mean_2 = None
        sub_19: "f32[4, 256, 64]" = torch.ops.aten.sub.Tensor(clone_3, getitem_12);  clone_3 = getitem_12 = None
        add_56: "f32[4, 256, 1]" = torch.ops.aten.add.Tensor(getitem_11, 1e-05);  getitem_11 = None
        rsqrt_19: "f32[4, 256, 1]" = torch.ops.aten.rsqrt.default(add_56);  add_56 = None
        mul_38: "f32[4, 256, 64]" = torch.ops.aten.mul.Tensor(sub_19, rsqrt_19);  sub_19 = rsqrt_19 = None
        mul_39: "f32[4, 256, 64]" = torch.ops.aten.mul.Tensor(mul_38, arg99_1);  mul_38 = arg99_1 = None
        add_57: "f32[4, 256, 64]" = torch.ops.aten.add.Tensor(mul_39, arg100_1);  mul_39 = arg100_1 = None

        # File: /workspace/work/survey/deps/timm/layers/attention.py:119 in forward, code: qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        view_13: "f32[1024, 64]" = torch.ops.aten.reshape.default(add_57, [1024, 64]);  add_57 = None
        permute_8: "f32[64, 192]" = torch.ops.aten.permute.default(arg101_1, [1, 0]);  arg101_1 = None
        addmm_4: "f32[1024, 192]" = torch.ops.aten.addmm.default(arg102_1, view_13, permute_8);  arg102_1 = view_13 = permute_8 = None
        view_14: "f32[4, 256, 192]" = torch.ops.aten.reshape.default(addmm_4, [4, 256, 192]);  addmm_4 = None
        view_15: "f32[4, 256, 3, 4, 16]" = torch.ops.aten.reshape.default(view_14, [4, 256, 3, 4, 16]);  view_14 = None
        permute_9: "f32[3, 4, 4, 256, 16]" = torch.ops.aten.permute.default(view_15, [2, 0, 3, 1, 4]);  view_15 = None

        # File: /workspace/work/survey/deps/timm/layers/attention.py:120 in forward, code: q, k, v = qkv.unbind(0)
        unbind_1 = torch.ops.aten.unbind.int(permute_9);  permute_9 = None
        getitem_13: "f32[4, 4, 256, 16]" = unbind_1[0]
        getitem_14: "f32[4, 4, 256, 16]" = unbind_1[1]
        getitem_15: "f32[4, 4, 256, 16]" = unbind_1[2];  unbind_1 = None

        # File: /workspace/work/survey/deps/timm/layers/attention.py:124 in forward, code: x = F.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_1 = torch.ops.aten._scaled_dot_product_efficient_attention.default(getitem_13, getitem_14, getitem_15, None, False);  getitem_13 = getitem_14 = getitem_15 = None
        getitem_16: "f32[4, 4, 256, 16]" = _scaled_dot_product_efficient_attention_1[0];  _scaled_dot_product_efficient_attention_1 = None

        # File: /workspace/work/survey/deps/timm/layers/attention.py:139 in forward, code: x = x.transpose(1, 2).reshape(B, N, self.attn_dim)
        permute_10: "f32[4, 256, 4, 16]" = torch.ops.aten.permute.default(getitem_16, [0, 2, 1, 3]);  getitem_16 = None
        view_16: "f32[4, 256, 64]" = torch.ops.aten.reshape.default(permute_10, [4, 256, 64]);  permute_10 = None

        # File: /workspace/work/survey/deps/timm/layers/attention.py:143 in forward, code: x = self.proj(x)
        view_17: "f32[1024, 64]" = torch.ops.aten.reshape.default(view_16, [1024, 64]);  view_16 = None
        permute_11: "f32[64, 64]" = torch.ops.aten.permute.default(arg103_1, [1, 0]);  arg103_1 = None
        mm_default_23: "f32[1024, 64]" = torch.ops.aten.mm.default(view_17, permute_11);  view_17 = permute_11 = None
        add_tensor_23: "f32[1024, 64]" = torch.ops.aten.add.Tensor(arg104_1, mm_default_23);  arg104_1 = mm_default_23 = None
        view_18: "f32[4, 256, 64]" = torch.ops.aten.reshape.default(add_tensor_23, [4, 256, 64]);  add_tensor_23 = None

        # File: /workspace/work/survey/deps/timm/models/vision_transformer.py:250 in forward, code: x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x), attn_mask=attn_mask, is_causal=is_causal)))
        add_58: "f32[4, 256, 64]" = torch.ops.aten.add.Tensor(add_55, view_18);  add_55 = view_18 = None

        # File: /workspace/work/survey/deps/timm/models/vision_transformer.py:251 in forward, code: x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        clone_4: "f32[4, 256, 64]" = torch.ops.aten.clone.default(add_58, memory_format = torch.contiguous_format)
        var_mean_3 = torch.ops.aten.var_mean.correction(clone_4, [2], correction = 0, keepdim = True)
        getitem_20: "f32[4, 256, 1]" = var_mean_3[0]
        getitem_21: "f32[4, 256, 1]" = var_mean_3[1];  var_mean_3 = None
        sub_20: "f32[4, 256, 64]" = torch.ops.aten.sub.Tensor(clone_4, getitem_21);  clone_4 = getitem_21 = None
        add_59: "f32[4, 256, 1]" = torch.ops.aten.add.Tensor(getitem_20, 1e-05);  getitem_20 = None
        rsqrt_20: "f32[4, 256, 1]" = torch.ops.aten.rsqrt.default(add_59);  add_59 = None
        mul_40: "f32[4, 256, 64]" = torch.ops.aten.mul.Tensor(sub_20, rsqrt_20);  sub_20 = rsqrt_20 = None
        mul_41: "f32[4, 256, 64]" = torch.ops.aten.mul.Tensor(mul_40, arg105_1);  mul_40 = arg105_1 = None
        add_60: "f32[4, 256, 64]" = torch.ops.aten.add.Tensor(mul_41, arg106_1);  mul_41 = arg106_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_19: "f32[1024, 64]" = torch.ops.aten.reshape.default(add_60, [1024, 64]);  add_60 = None
        permute_12: "f32[64, 128]" = torch.ops.aten.permute.default(arg107_1, [1, 0]);  arg107_1 = None
        mm_default_22: "f32[1024, 128]" = torch.ops.aten.mm.default(view_19, permute_12);  view_19 = permute_12 = None
        add_tensor_22: "f32[1024, 128]" = torch.ops.aten.add.Tensor(arg108_1, mm_default_22);  arg108_1 = mm_default_22 = None
        view_20: "f32[4, 256, 128]" = torch.ops.aten.reshape.default(add_tensor_22, [4, 256, 128]);  add_tensor_22 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        neg_13: "f32[4, 256, 128]" = torch.ops.aten.neg.default(view_20)
        exp_13: "f32[4, 256, 128]" = torch.ops.aten.exp.default(neg_13);  neg_13 = None
        add_61: "f32[4, 256, 128]" = torch.ops.aten.add.Tensor(exp_13, 1);  exp_13 = None
        div_13: "f32[4, 256, 128]" = torch.ops.aten.div.Tensor(view_20, add_61);  view_20 = add_61 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_21: "f32[1024, 128]" = torch.ops.aten.reshape.default(div_13, [1024, 128]);  div_13 = None
        permute_13: "f32[128, 64]" = torch.ops.aten.permute.default(arg109_1, [1, 0]);  arg109_1 = None
        mm_default_21: "f32[1024, 64]" = torch.ops.aten.mm.default(view_21, permute_13);  view_21 = permute_13 = None
        add_tensor_21: "f32[1024, 64]" = torch.ops.aten.add.Tensor(arg110_1, mm_default_21);  arg110_1 = mm_default_21 = None
        view_22: "f32[4, 256, 64]" = torch.ops.aten.reshape.default(add_tensor_21, [4, 256, 64]);  add_tensor_21 = None

        # File: /workspace/work/survey/deps/timm/models/vision_transformer.py:251 in forward, code: x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        add_62: "f32[4, 256, 64]" = torch.ops.aten.add.Tensor(add_58, view_22);  add_58 = view_22 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:264 in forward, code: x = self.norm(x)
        clone_5: "f32[4, 256, 64]" = torch.ops.aten.clone.default(add_62, memory_format = torch.contiguous_format);  add_62 = None
        var_mean_4 = torch.ops.aten.var_mean.correction(clone_5, [2], correction = 0, keepdim = True)
        getitem_22: "f32[4, 256, 1]" = var_mean_4[0]
        getitem_23: "f32[4, 256, 1]" = var_mean_4[1];  var_mean_4 = None
        sub_21: "f32[4, 256, 64]" = torch.ops.aten.sub.Tensor(clone_5, getitem_23);  clone_5 = getitem_23 = None
        add_63: "f32[4, 256, 1]" = torch.ops.aten.add.Tensor(getitem_22, 1e-05);  getitem_22 = None
        rsqrt_21: "f32[4, 256, 1]" = torch.ops.aten.rsqrt.default(add_63);  add_63 = None
        mul_42: "f32[4, 256, 64]" = torch.ops.aten.mul.Tensor(sub_21, rsqrt_21);  sub_21 = rsqrt_21 = None
        mul_43: "f32[4, 256, 64]" = torch.ops.aten.mul.Tensor(mul_42, arg111_1);  mul_42 = arg111_1 = None
        add_64: "f32[4, 256, 64]" = torch.ops.aten.add.Tensor(mul_43, arg112_1);  mul_43 = arg112_1 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:268 in forward, code: x = x.contiguous().view(B, self.patch_area, num_patches, -1)
        view_23: "f32[1, 4, 256, 64]" = torch.ops.aten.reshape.default(add_64, [1, 4, 256, -1]);  add_64 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:269 in forward, code: x = x.transpose(1, 3).reshape(B * C * num_patch_h, num_patch_w, patch_h, patch_w)
        permute_14: "f32[1, 64, 256, 4]" = torch.ops.aten.permute.default(view_23, [0, 3, 2, 1]);  view_23 = None
        clone_6: "f32[1, 64, 256, 4]" = torch.ops.aten.clone.default(permute_14, memory_format = torch.contiguous_format);  permute_14 = None
        view_24: "f32[1024, 16, 2, 2]" = torch.ops.aten.reshape.default(clone_6, [1024, 16, 2, 2]);  clone_6 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:271 in forward, code: x = x.transpose(1, 2).reshape(B, C, num_patch_h * patch_h, num_patch_w * patch_w)
        permute_15: "f32[1024, 2, 16, 2]" = torch.ops.aten.permute.default(view_24, [0, 2, 1, 3]);  view_24 = None
        clone_7: "f32[1024, 2, 16, 2]" = torch.ops.aten.clone.default(permute_15, memory_format = torch.contiguous_format);  permute_15 = None
        view_25: "f32[1, 64, 32, 32]" = torch.ops.aten.reshape.default(clone_7, [1, 64, 32, 32]);  clone_7 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_18: "f32[1, 48, 32, 32]" = torch.ops.aten.convolution.default(view_25, arg113_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  view_25 = arg113_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_136: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg114_1, -1);  arg114_1 = None
        unsqueeze_137: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_136, -1);  unsqueeze_136 = None
        sub_22: "f32[1, 48, 32, 32]" = torch.ops.aten.sub.Tensor(convolution_18, unsqueeze_137);  convolution_18 = unsqueeze_137 = None
        add_65: "f32[48]" = torch.ops.aten.add.Tensor(arg115_1, 1e-05);  arg115_1 = None
        rsqrt_22: "f32[48]" = torch.ops.aten.rsqrt.default(add_65);  add_65 = None
        unsqueeze_138: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_22, -1);  rsqrt_22 = None
        unsqueeze_139: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_138, -1);  unsqueeze_138 = None
        mul_44: "f32[1, 48, 32, 32]" = torch.ops.aten.mul.Tensor(sub_22, unsqueeze_139);  sub_22 = unsqueeze_139 = None
        unsqueeze_140: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg116_1, -1);  arg116_1 = None
        unsqueeze_141: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_140, -1);  unsqueeze_140 = None
        mul_45: "f32[1, 48, 32, 32]" = torch.ops.aten.mul.Tensor(mul_44, unsqueeze_141);  mul_44 = unsqueeze_141 = None
        unsqueeze_142: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg117_1, -1);  arg117_1 = None
        unsqueeze_143: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_142, -1);  unsqueeze_142 = None
        add_66: "f32[1, 48, 32, 32]" = torch.ops.aten.add.Tensor(mul_45, unsqueeze_143);  mul_45 = unsqueeze_143 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        neg_14: "f32[1, 48, 32, 32]" = torch.ops.aten.neg.default(add_66)
        exp_14: "f32[1, 48, 32, 32]" = torch.ops.aten.exp.default(neg_14);  neg_14 = None
        add_67: "f32[1, 48, 32, 32]" = torch.ops.aten.add.Tensor(exp_14, 1);  exp_14 = None
        div_14: "f32[1, 48, 32, 32]" = torch.ops.aten.div.Tensor(add_66, add_67);  add_66 = add_67 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:277 in forward, code: x = self.conv_fusion(torch.cat((shortcut, x), dim=1))
        cat: "f32[1, 96, 32, 32]" = torch.ops.aten.cat.default([add_45, div_14], 1);  add_45 = div_14 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_19: "f32[1, 48, 32, 32]" = torch.ops.aten.convolution.default(cat, arg118_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  cat = arg118_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_144: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg119_1, -1);  arg119_1 = None
        unsqueeze_145: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_144, -1);  unsqueeze_144 = None
        sub_23: "f32[1, 48, 32, 32]" = torch.ops.aten.sub.Tensor(convolution_19, unsqueeze_145);  convolution_19 = unsqueeze_145 = None
        add_68: "f32[48]" = torch.ops.aten.add.Tensor(arg120_1, 1e-05);  arg120_1 = None
        rsqrt_23: "f32[48]" = torch.ops.aten.rsqrt.default(add_68);  add_68 = None
        unsqueeze_146: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_23, -1);  rsqrt_23 = None
        unsqueeze_147: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_146, -1);  unsqueeze_146 = None
        mul_46: "f32[1, 48, 32, 32]" = torch.ops.aten.mul.Tensor(sub_23, unsqueeze_147);  sub_23 = unsqueeze_147 = None
        unsqueeze_148: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg121_1, -1);  arg121_1 = None
        unsqueeze_149: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_148, -1);  unsqueeze_148 = None
        mul_47: "f32[1, 48, 32, 32]" = torch.ops.aten.mul.Tensor(mul_46, unsqueeze_149);  mul_46 = unsqueeze_149 = None
        unsqueeze_150: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg122_1, -1);  arg122_1 = None
        unsqueeze_151: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_150, -1);  unsqueeze_150 = None
        add_69: "f32[1, 48, 32, 32]" = torch.ops.aten.add.Tensor(mul_47, unsqueeze_151);  mul_47 = unsqueeze_151 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        neg_15: "f32[1, 48, 32, 32]" = torch.ops.aten.neg.default(add_69)
        exp_15: "f32[1, 48, 32, 32]" = torch.ops.aten.exp.default(neg_15);  neg_15 = None
        add_70: "f32[1, 48, 32, 32]" = torch.ops.aten.add.Tensor(exp_15, 1);  exp_15 = None
        div_15: "f32[1, 48, 32, 32]" = torch.ops.aten.div.Tensor(add_69, add_70);  add_69 = add_70 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_20: "f32[1, 96, 32, 32]" = torch.ops.aten.convolution.default(div_15, arg123_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_15 = arg123_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_152: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg124_1, -1);  arg124_1 = None
        unsqueeze_153: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_152, -1);  unsqueeze_152 = None
        sub_24: "f32[1, 96, 32, 32]" = torch.ops.aten.sub.Tensor(convolution_20, unsqueeze_153);  convolution_20 = unsqueeze_153 = None
        add_71: "f32[96]" = torch.ops.aten.add.Tensor(arg125_1, 1e-05);  arg125_1 = None
        rsqrt_24: "f32[96]" = torch.ops.aten.rsqrt.default(add_71);  add_71 = None
        unsqueeze_154: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_24, -1);  rsqrt_24 = None
        unsqueeze_155: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_154, -1);  unsqueeze_154 = None
        mul_48: "f32[1, 96, 32, 32]" = torch.ops.aten.mul.Tensor(sub_24, unsqueeze_155);  sub_24 = unsqueeze_155 = None
        unsqueeze_156: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg126_1, -1);  arg126_1 = None
        unsqueeze_157: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_156, -1);  unsqueeze_156 = None
        mul_49: "f32[1, 96, 32, 32]" = torch.ops.aten.mul.Tensor(mul_48, unsqueeze_157);  mul_48 = unsqueeze_157 = None
        unsqueeze_158: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg127_1, -1);  arg127_1 = None
        unsqueeze_159: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_158, -1);  unsqueeze_158 = None
        add_72: "f32[1, 96, 32, 32]" = torch.ops.aten.add.Tensor(mul_49, unsqueeze_159);  mul_49 = unsqueeze_159 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        neg_16: "f32[1, 96, 32, 32]" = torch.ops.aten.neg.default(add_72)
        exp_16: "f32[1, 96, 32, 32]" = torch.ops.aten.exp.default(neg_16);  neg_16 = None
        add_73: "f32[1, 96, 32, 32]" = torch.ops.aten.add.Tensor(exp_16, 1);  exp_16 = None
        div_16: "f32[1, 96, 32, 32]" = torch.ops.aten.div.Tensor(add_72, add_73);  add_72 = add_73 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_21: "f32[1, 96, 16, 16]" = torch.ops.aten.convolution.default(div_16, arg128_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 96);  div_16 = arg128_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_160: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg129_1, -1);  arg129_1 = None
        unsqueeze_161: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_160, -1);  unsqueeze_160 = None
        sub_25: "f32[1, 96, 16, 16]" = torch.ops.aten.sub.Tensor(convolution_21, unsqueeze_161);  convolution_21 = unsqueeze_161 = None
        add_74: "f32[96]" = torch.ops.aten.add.Tensor(arg130_1, 1e-05);  arg130_1 = None
        rsqrt_25: "f32[96]" = torch.ops.aten.rsqrt.default(add_74);  add_74 = None
        unsqueeze_162: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_25, -1);  rsqrt_25 = None
        unsqueeze_163: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_162, -1);  unsqueeze_162 = None
        mul_50: "f32[1, 96, 16, 16]" = torch.ops.aten.mul.Tensor(sub_25, unsqueeze_163);  sub_25 = unsqueeze_163 = None
        unsqueeze_164: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg131_1, -1);  arg131_1 = None
        unsqueeze_165: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_164, -1);  unsqueeze_164 = None
        mul_51: "f32[1, 96, 16, 16]" = torch.ops.aten.mul.Tensor(mul_50, unsqueeze_165);  mul_50 = unsqueeze_165 = None
        unsqueeze_166: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg132_1, -1);  arg132_1 = None
        unsqueeze_167: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_166, -1);  unsqueeze_166 = None
        add_75: "f32[1, 96, 16, 16]" = torch.ops.aten.add.Tensor(mul_51, unsqueeze_167);  mul_51 = unsqueeze_167 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        neg_17: "f32[1, 96, 16, 16]" = torch.ops.aten.neg.default(add_75)
        exp_17: "f32[1, 96, 16, 16]" = torch.ops.aten.exp.default(neg_17);  neg_17 = None
        add_76: "f32[1, 96, 16, 16]" = torch.ops.aten.add.Tensor(exp_17, 1);  exp_17 = None
        div_17: "f32[1, 96, 16, 16]" = torch.ops.aten.div.Tensor(add_75, add_76);  add_75 = add_76 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_22: "f32[1, 64, 16, 16]" = torch.ops.aten.convolution.default(div_17, arg133_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_17 = arg133_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_168: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg134_1, -1);  arg134_1 = None
        unsqueeze_169: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_168, -1);  unsqueeze_168 = None
        sub_26: "f32[1, 64, 16, 16]" = torch.ops.aten.sub.Tensor(convolution_22, unsqueeze_169);  convolution_22 = unsqueeze_169 = None
        add_77: "f32[64]" = torch.ops.aten.add.Tensor(arg135_1, 1e-05);  arg135_1 = None
        rsqrt_26: "f32[64]" = torch.ops.aten.rsqrt.default(add_77);  add_77 = None
        unsqueeze_170: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_26, -1);  rsqrt_26 = None
        unsqueeze_171: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_170, -1);  unsqueeze_170 = None
        mul_52: "f32[1, 64, 16, 16]" = torch.ops.aten.mul.Tensor(sub_26, unsqueeze_171);  sub_26 = unsqueeze_171 = None
        unsqueeze_172: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg136_1, -1);  arg136_1 = None
        unsqueeze_173: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_172, -1);  unsqueeze_172 = None
        mul_53: "f32[1, 64, 16, 16]" = torch.ops.aten.mul.Tensor(mul_52, unsqueeze_173);  mul_52 = unsqueeze_173 = None
        unsqueeze_174: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg137_1, -1);  arg137_1 = None
        unsqueeze_175: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_174, -1);  unsqueeze_174 = None
        add_78: "f32[1, 64, 16, 16]" = torch.ops.aten.add.Tensor(mul_53, unsqueeze_175);  mul_53 = unsqueeze_175 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_23: "f32[1, 64, 16, 16]" = torch.ops.aten.convolution.default(add_78, arg138_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  arg138_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_176: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg139_1, -1);  arg139_1 = None
        unsqueeze_177: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_176, -1);  unsqueeze_176 = None
        sub_27: "f32[1, 64, 16, 16]" = torch.ops.aten.sub.Tensor(convolution_23, unsqueeze_177);  convolution_23 = unsqueeze_177 = None
        add_79: "f32[64]" = torch.ops.aten.add.Tensor(arg140_1, 1e-05);  arg140_1 = None
        rsqrt_27: "f32[64]" = torch.ops.aten.rsqrt.default(add_79);  add_79 = None
        unsqueeze_178: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_27, -1);  rsqrt_27 = None
        unsqueeze_179: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_178, -1);  unsqueeze_178 = None
        mul_54: "f32[1, 64, 16, 16]" = torch.ops.aten.mul.Tensor(sub_27, unsqueeze_179);  sub_27 = unsqueeze_179 = None
        unsqueeze_180: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg141_1, -1);  arg141_1 = None
        unsqueeze_181: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_180, -1);  unsqueeze_180 = None
        mul_55: "f32[1, 64, 16, 16]" = torch.ops.aten.mul.Tensor(mul_54, unsqueeze_181);  mul_54 = unsqueeze_181 = None
        unsqueeze_182: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg142_1, -1);  arg142_1 = None
        unsqueeze_183: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_182, -1);  unsqueeze_182 = None
        add_80: "f32[1, 64, 16, 16]" = torch.ops.aten.add.Tensor(mul_55, unsqueeze_183);  mul_55 = unsqueeze_183 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        neg_18: "f32[1, 64, 16, 16]" = torch.ops.aten.neg.default(add_80)
        exp_18: "f32[1, 64, 16, 16]" = torch.ops.aten.exp.default(neg_18);  neg_18 = None
        add_81: "f32[1, 64, 16, 16]" = torch.ops.aten.add.Tensor(exp_18, 1);  exp_18 = None
        div_18: "f32[1, 64, 16, 16]" = torch.ops.aten.div.Tensor(add_80, add_81);  add_80 = add_81 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:243 in forward, code: x = self.conv_1x1(x)
        convolution_24: "f32[1, 80, 16, 16]" = torch.ops.aten.convolution.default(div_18, arg143_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_18 = arg143_1 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:258 in forward, code: x = x.reshape(B * C * num_patch_h, patch_h, num_patch_w, patch_w).transpose(1, 2)
        view_26: "f32[640, 2, 8, 2]" = torch.ops.aten.reshape.default(convolution_24, [640, 2, 8, 2]);  convolution_24 = None
        permute_16: "f32[640, 8, 2, 2]" = torch.ops.aten.permute.default(view_26, [0, 2, 1, 3]);  view_26 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:260 in forward, code: x = x.reshape(B, C, num_patches, self.patch_area).transpose(1, 3).reshape(B * self.patch_area, num_patches, -1)
        clone_8: "f32[640, 8, 2, 2]" = torch.ops.aten.clone.default(permute_16, memory_format = torch.contiguous_format);  permute_16 = None
        view_27: "f32[1, 80, 64, 4]" = torch.ops.aten.reshape.default(clone_8, [1, 80, 64, 4]);  clone_8 = None
        permute_17: "f32[1, 4, 64, 80]" = torch.ops.aten.permute.default(view_27, [0, 3, 2, 1]);  view_27 = None
        view_28: "f32[4, 64, 80]" = torch.ops.aten.reshape.default(permute_17, [4, 64, 80]);  permute_17 = None

        # File: /workspace/work/survey/deps/timm/models/vision_transformer.py:250 in forward, code: x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x), attn_mask=attn_mask, is_causal=is_causal)))
        clone_9: "f32[4, 64, 80]" = torch.ops.aten.clone.default(view_28, memory_format = torch.contiguous_format)
        var_mean_5 = torch.ops.aten.var_mean.correction(clone_9, [2], correction = 0, keepdim = True)
        getitem_24: "f32[4, 64, 1]" = var_mean_5[0]
        getitem_25: "f32[4, 64, 1]" = var_mean_5[1];  var_mean_5 = None
        sub_28: "f32[4, 64, 80]" = torch.ops.aten.sub.Tensor(clone_9, getitem_25);  clone_9 = getitem_25 = None
        add_82: "f32[4, 64, 1]" = torch.ops.aten.add.Tensor(getitem_24, 1e-05);  getitem_24 = None
        rsqrt_28: "f32[4, 64, 1]" = torch.ops.aten.rsqrt.default(add_82);  add_82 = None
        mul_56: "f32[4, 64, 80]" = torch.ops.aten.mul.Tensor(sub_28, rsqrt_28);  sub_28 = rsqrt_28 = None
        mul_57: "f32[4, 64, 80]" = torch.ops.aten.mul.Tensor(mul_56, arg144_1);  mul_56 = arg144_1 = None
        add_83: "f32[4, 64, 80]" = torch.ops.aten.add.Tensor(mul_57, arg145_1);  mul_57 = arg145_1 = None

        # File: /workspace/work/survey/deps/timm/layers/attention.py:119 in forward, code: qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        view_29: "f32[256, 80]" = torch.ops.aten.reshape.default(add_83, [256, 80]);  add_83 = None
        permute_18: "f32[80, 240]" = torch.ops.aten.permute.default(arg146_1, [1, 0]);  arg146_1 = None
        addmm_8: "f32[256, 240]" = torch.ops.aten.addmm.default(arg147_1, view_29, permute_18);  arg147_1 = view_29 = permute_18 = None
        view_30: "f32[4, 64, 240]" = torch.ops.aten.reshape.default(addmm_8, [4, 64, 240]);  addmm_8 = None
        view_31: "f32[4, 64, 3, 4, 20]" = torch.ops.aten.reshape.default(view_30, [4, 64, 3, 4, 20]);  view_30 = None
        permute_19: "f32[3, 4, 4, 64, 20]" = torch.ops.aten.permute.default(view_31, [2, 0, 3, 1, 4]);  view_31 = None

        # File: /workspace/work/survey/deps/timm/layers/attention.py:120 in forward, code: q, k, v = qkv.unbind(0)
        unbind_2 = torch.ops.aten.unbind.int(permute_19);  permute_19 = None
        getitem_26: "f32[4, 4, 64, 20]" = unbind_2[0]
        getitem_27: "f32[4, 4, 64, 20]" = unbind_2[1]
        getitem_28: "f32[4, 4, 64, 20]" = unbind_2[2];  unbind_2 = None

        # File: /workspace/work/survey/deps/timm/layers/attention.py:124 in forward, code: x = F.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_2 = torch.ops.aten._scaled_dot_product_efficient_attention.default(getitem_26, getitem_27, getitem_28, None, False);  getitem_26 = getitem_27 = getitem_28 = None
        getitem_29: "f32[4, 4, 64, 20]" = _scaled_dot_product_efficient_attention_2[0];  _scaled_dot_product_efficient_attention_2 = None

        # File: /workspace/work/survey/deps/timm/layers/attention.py:139 in forward, code: x = x.transpose(1, 2).reshape(B, N, self.attn_dim)
        permute_20: "f32[4, 64, 4, 20]" = torch.ops.aten.permute.default(getitem_29, [0, 2, 1, 3]);  getitem_29 = None
        view_32: "f32[4, 64, 80]" = torch.ops.aten.reshape.default(permute_20, [4, 64, 80]);  permute_20 = None

        # File: /workspace/work/survey/deps/timm/layers/attention.py:143 in forward, code: x = self.proj(x)
        view_33: "f32[256, 80]" = torch.ops.aten.reshape.default(view_32, [256, 80]);  view_32 = None
        permute_21: "f32[80, 80]" = torch.ops.aten.permute.default(arg148_1, [1, 0]);  arg148_1 = None
        mm_default_20: "f32[256, 80]" = torch.ops.aten.mm.default(view_33, permute_21);  view_33 = permute_21 = None
        add_tensor_20: "f32[256, 80]" = torch.ops.aten.add.Tensor(arg149_1, mm_default_20);  arg149_1 = mm_default_20 = None
        view_34: "f32[4, 64, 80]" = torch.ops.aten.reshape.default(add_tensor_20, [4, 64, 80]);  add_tensor_20 = None

        # File: /workspace/work/survey/deps/timm/models/vision_transformer.py:250 in forward, code: x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x), attn_mask=attn_mask, is_causal=is_causal)))
        add_84: "f32[4, 64, 80]" = torch.ops.aten.add.Tensor(view_28, view_34);  view_28 = view_34 = None

        # File: /workspace/work/survey/deps/timm/models/vision_transformer.py:251 in forward, code: x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        clone_10: "f32[4, 64, 80]" = torch.ops.aten.clone.default(add_84, memory_format = torch.contiguous_format)
        var_mean_6 = torch.ops.aten.var_mean.correction(clone_10, [2], correction = 0, keepdim = True)
        getitem_33: "f32[4, 64, 1]" = var_mean_6[0]
        getitem_34: "f32[4, 64, 1]" = var_mean_6[1];  var_mean_6 = None
        sub_29: "f32[4, 64, 80]" = torch.ops.aten.sub.Tensor(clone_10, getitem_34);  clone_10 = getitem_34 = None
        add_85: "f32[4, 64, 1]" = torch.ops.aten.add.Tensor(getitem_33, 1e-05);  getitem_33 = None
        rsqrt_29: "f32[4, 64, 1]" = torch.ops.aten.rsqrt.default(add_85);  add_85 = None
        mul_58: "f32[4, 64, 80]" = torch.ops.aten.mul.Tensor(sub_29, rsqrt_29);  sub_29 = rsqrt_29 = None
        mul_59: "f32[4, 64, 80]" = torch.ops.aten.mul.Tensor(mul_58, arg150_1);  mul_58 = arg150_1 = None
        add_86: "f32[4, 64, 80]" = torch.ops.aten.add.Tensor(mul_59, arg151_1);  mul_59 = arg151_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_35: "f32[256, 80]" = torch.ops.aten.reshape.default(add_86, [256, 80]);  add_86 = None
        permute_22: "f32[80, 160]" = torch.ops.aten.permute.default(arg152_1, [1, 0]);  arg152_1 = None
        mm_default_19: "f32[256, 160]" = torch.ops.aten.mm.default(view_35, permute_22);  view_35 = permute_22 = None
        add_tensor_19: "f32[256, 160]" = torch.ops.aten.add.Tensor(arg153_1, mm_default_19);  arg153_1 = mm_default_19 = None
        view_36: "f32[4, 64, 160]" = torch.ops.aten.reshape.default(add_tensor_19, [4, 64, 160]);  add_tensor_19 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        neg_19: "f32[4, 64, 160]" = torch.ops.aten.neg.default(view_36)
        exp_19: "f32[4, 64, 160]" = torch.ops.aten.exp.default(neg_19);  neg_19 = None
        add_87: "f32[4, 64, 160]" = torch.ops.aten.add.Tensor(exp_19, 1);  exp_19 = None
        div_19: "f32[4, 64, 160]" = torch.ops.aten.div.Tensor(view_36, add_87);  view_36 = add_87 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_37: "f32[256, 160]" = torch.ops.aten.reshape.default(div_19, [256, 160]);  div_19 = None
        permute_23: "f32[160, 80]" = torch.ops.aten.permute.default(arg154_1, [1, 0]);  arg154_1 = None
        mm_default_18: "f32[256, 80]" = torch.ops.aten.mm.default(view_37, permute_23);  view_37 = permute_23 = None
        add_tensor_18: "f32[256, 80]" = torch.ops.aten.add.Tensor(arg155_1, mm_default_18);  arg155_1 = mm_default_18 = None
        view_38: "f32[4, 64, 80]" = torch.ops.aten.reshape.default(add_tensor_18, [4, 64, 80]);  add_tensor_18 = None

        # File: /workspace/work/survey/deps/timm/models/vision_transformer.py:251 in forward, code: x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        add_88: "f32[4, 64, 80]" = torch.ops.aten.add.Tensor(add_84, view_38);  add_84 = view_38 = None

        # File: /workspace/work/survey/deps/timm/models/vision_transformer.py:250 in forward, code: x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x), attn_mask=attn_mask, is_causal=is_causal)))
        clone_11: "f32[4, 64, 80]" = torch.ops.aten.clone.default(add_88, memory_format = torch.contiguous_format)
        var_mean_7 = torch.ops.aten.var_mean.correction(clone_11, [2], correction = 0, keepdim = True)
        getitem_35: "f32[4, 64, 1]" = var_mean_7[0]
        getitem_36: "f32[4, 64, 1]" = var_mean_7[1];  var_mean_7 = None
        sub_30: "f32[4, 64, 80]" = torch.ops.aten.sub.Tensor(clone_11, getitem_36);  clone_11 = getitem_36 = None
        add_89: "f32[4, 64, 1]" = torch.ops.aten.add.Tensor(getitem_35, 1e-05);  getitem_35 = None
        rsqrt_30: "f32[4, 64, 1]" = torch.ops.aten.rsqrt.default(add_89);  add_89 = None
        mul_60: "f32[4, 64, 80]" = torch.ops.aten.mul.Tensor(sub_30, rsqrt_30);  sub_30 = rsqrt_30 = None
        mul_61: "f32[4, 64, 80]" = torch.ops.aten.mul.Tensor(mul_60, arg156_1);  mul_60 = arg156_1 = None
        add_90: "f32[4, 64, 80]" = torch.ops.aten.add.Tensor(mul_61, arg157_1);  mul_61 = arg157_1 = None

        # File: /workspace/work/survey/deps/timm/layers/attention.py:119 in forward, code: qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        view_39: "f32[256, 80]" = torch.ops.aten.reshape.default(add_90, [256, 80]);  add_90 = None
        permute_24: "f32[80, 240]" = torch.ops.aten.permute.default(arg158_1, [1, 0]);  arg158_1 = None
        addmm_12: "f32[256, 240]" = torch.ops.aten.addmm.default(arg159_1, view_39, permute_24);  arg159_1 = view_39 = permute_24 = None
        view_40: "f32[4, 64, 240]" = torch.ops.aten.reshape.default(addmm_12, [4, 64, 240]);  addmm_12 = None
        view_41: "f32[4, 64, 3, 4, 20]" = torch.ops.aten.reshape.default(view_40, [4, 64, 3, 4, 20]);  view_40 = None
        permute_25: "f32[3, 4, 4, 64, 20]" = torch.ops.aten.permute.default(view_41, [2, 0, 3, 1, 4]);  view_41 = None

        # File: /workspace/work/survey/deps/timm/layers/attention.py:120 in forward, code: q, k, v = qkv.unbind(0)
        unbind_3 = torch.ops.aten.unbind.int(permute_25);  permute_25 = None
        getitem_37: "f32[4, 4, 64, 20]" = unbind_3[0]
        getitem_38: "f32[4, 4, 64, 20]" = unbind_3[1]
        getitem_39: "f32[4, 4, 64, 20]" = unbind_3[2];  unbind_3 = None

        # File: /workspace/work/survey/deps/timm/layers/attention.py:124 in forward, code: x = F.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_3 = torch.ops.aten._scaled_dot_product_efficient_attention.default(getitem_37, getitem_38, getitem_39, None, False);  getitem_37 = getitem_38 = getitem_39 = None
        getitem_40: "f32[4, 4, 64, 20]" = _scaled_dot_product_efficient_attention_3[0];  _scaled_dot_product_efficient_attention_3 = None

        # File: /workspace/work/survey/deps/timm/layers/attention.py:139 in forward, code: x = x.transpose(1, 2).reshape(B, N, self.attn_dim)
        permute_26: "f32[4, 64, 4, 20]" = torch.ops.aten.permute.default(getitem_40, [0, 2, 1, 3]);  getitem_40 = None
        view_42: "f32[4, 64, 80]" = torch.ops.aten.reshape.default(permute_26, [4, 64, 80]);  permute_26 = None

        # File: /workspace/work/survey/deps/timm/layers/attention.py:143 in forward, code: x = self.proj(x)
        view_43: "f32[256, 80]" = torch.ops.aten.reshape.default(view_42, [256, 80]);  view_42 = None
        permute_27: "f32[80, 80]" = torch.ops.aten.permute.default(arg160_1, [1, 0]);  arg160_1 = None
        mm_default_17: "f32[256, 80]" = torch.ops.aten.mm.default(view_43, permute_27);  view_43 = permute_27 = None
        add_tensor_17: "f32[256, 80]" = torch.ops.aten.add.Tensor(arg161_1, mm_default_17);  arg161_1 = mm_default_17 = None
        view_44: "f32[4, 64, 80]" = torch.ops.aten.reshape.default(add_tensor_17, [4, 64, 80]);  add_tensor_17 = None

        # File: /workspace/work/survey/deps/timm/models/vision_transformer.py:250 in forward, code: x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x), attn_mask=attn_mask, is_causal=is_causal)))
        add_91: "f32[4, 64, 80]" = torch.ops.aten.add.Tensor(add_88, view_44);  add_88 = view_44 = None

        # File: /workspace/work/survey/deps/timm/models/vision_transformer.py:251 in forward, code: x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        clone_12: "f32[4, 64, 80]" = torch.ops.aten.clone.default(add_91, memory_format = torch.contiguous_format)
        var_mean_8 = torch.ops.aten.var_mean.correction(clone_12, [2], correction = 0, keepdim = True)
        getitem_44: "f32[4, 64, 1]" = var_mean_8[0]
        getitem_45: "f32[4, 64, 1]" = var_mean_8[1];  var_mean_8 = None
        sub_31: "f32[4, 64, 80]" = torch.ops.aten.sub.Tensor(clone_12, getitem_45);  clone_12 = getitem_45 = None
        add_92: "f32[4, 64, 1]" = torch.ops.aten.add.Tensor(getitem_44, 1e-05);  getitem_44 = None
        rsqrt_31: "f32[4, 64, 1]" = torch.ops.aten.rsqrt.default(add_92);  add_92 = None
        mul_62: "f32[4, 64, 80]" = torch.ops.aten.mul.Tensor(sub_31, rsqrt_31);  sub_31 = rsqrt_31 = None
        mul_63: "f32[4, 64, 80]" = torch.ops.aten.mul.Tensor(mul_62, arg162_1);  mul_62 = arg162_1 = None
        add_93: "f32[4, 64, 80]" = torch.ops.aten.add.Tensor(mul_63, arg163_1);  mul_63 = arg163_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_45: "f32[256, 80]" = torch.ops.aten.reshape.default(add_93, [256, 80]);  add_93 = None
        permute_28: "f32[80, 160]" = torch.ops.aten.permute.default(arg164_1, [1, 0]);  arg164_1 = None
        mm_default_16: "f32[256, 160]" = torch.ops.aten.mm.default(view_45, permute_28);  view_45 = permute_28 = None
        add_tensor_16: "f32[256, 160]" = torch.ops.aten.add.Tensor(arg165_1, mm_default_16);  arg165_1 = mm_default_16 = None
        view_46: "f32[4, 64, 160]" = torch.ops.aten.reshape.default(add_tensor_16, [4, 64, 160]);  add_tensor_16 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        neg_20: "f32[4, 64, 160]" = torch.ops.aten.neg.default(view_46)
        exp_20: "f32[4, 64, 160]" = torch.ops.aten.exp.default(neg_20);  neg_20 = None
        add_94: "f32[4, 64, 160]" = torch.ops.aten.add.Tensor(exp_20, 1);  exp_20 = None
        div_20: "f32[4, 64, 160]" = torch.ops.aten.div.Tensor(view_46, add_94);  view_46 = add_94 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_47: "f32[256, 160]" = torch.ops.aten.reshape.default(div_20, [256, 160]);  div_20 = None
        permute_29: "f32[160, 80]" = torch.ops.aten.permute.default(arg166_1, [1, 0]);  arg166_1 = None
        mm_default_15: "f32[256, 80]" = torch.ops.aten.mm.default(view_47, permute_29);  view_47 = permute_29 = None
        add_tensor_15: "f32[256, 80]" = torch.ops.aten.add.Tensor(arg167_1, mm_default_15);  arg167_1 = mm_default_15 = None
        view_48: "f32[4, 64, 80]" = torch.ops.aten.reshape.default(add_tensor_15, [4, 64, 80]);  add_tensor_15 = None

        # File: /workspace/work/survey/deps/timm/models/vision_transformer.py:251 in forward, code: x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        add_95: "f32[4, 64, 80]" = torch.ops.aten.add.Tensor(add_91, view_48);  add_91 = view_48 = None

        # File: /workspace/work/survey/deps/timm/models/vision_transformer.py:250 in forward, code: x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x), attn_mask=attn_mask, is_causal=is_causal)))
        clone_13: "f32[4, 64, 80]" = torch.ops.aten.clone.default(add_95, memory_format = torch.contiguous_format)
        var_mean_9 = torch.ops.aten.var_mean.correction(clone_13, [2], correction = 0, keepdim = True)
        getitem_46: "f32[4, 64, 1]" = var_mean_9[0]
        getitem_47: "f32[4, 64, 1]" = var_mean_9[1];  var_mean_9 = None
        sub_32: "f32[4, 64, 80]" = torch.ops.aten.sub.Tensor(clone_13, getitem_47);  clone_13 = getitem_47 = None
        add_96: "f32[4, 64, 1]" = torch.ops.aten.add.Tensor(getitem_46, 1e-05);  getitem_46 = None
        rsqrt_32: "f32[4, 64, 1]" = torch.ops.aten.rsqrt.default(add_96);  add_96 = None
        mul_64: "f32[4, 64, 80]" = torch.ops.aten.mul.Tensor(sub_32, rsqrt_32);  sub_32 = rsqrt_32 = None
        mul_65: "f32[4, 64, 80]" = torch.ops.aten.mul.Tensor(mul_64, arg168_1);  mul_64 = arg168_1 = None
        add_97: "f32[4, 64, 80]" = torch.ops.aten.add.Tensor(mul_65, arg169_1);  mul_65 = arg169_1 = None

        # File: /workspace/work/survey/deps/timm/layers/attention.py:119 in forward, code: qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        view_49: "f32[256, 80]" = torch.ops.aten.reshape.default(add_97, [256, 80]);  add_97 = None
        permute_30: "f32[80, 240]" = torch.ops.aten.permute.default(arg170_1, [1, 0]);  arg170_1 = None
        addmm_16: "f32[256, 240]" = torch.ops.aten.addmm.default(arg171_1, view_49, permute_30);  arg171_1 = view_49 = permute_30 = None
        view_50: "f32[4, 64, 240]" = torch.ops.aten.reshape.default(addmm_16, [4, 64, 240]);  addmm_16 = None
        view_51: "f32[4, 64, 3, 4, 20]" = torch.ops.aten.reshape.default(view_50, [4, 64, 3, 4, 20]);  view_50 = None
        permute_31: "f32[3, 4, 4, 64, 20]" = torch.ops.aten.permute.default(view_51, [2, 0, 3, 1, 4]);  view_51 = None

        # File: /workspace/work/survey/deps/timm/layers/attention.py:120 in forward, code: q, k, v = qkv.unbind(0)
        unbind_4 = torch.ops.aten.unbind.int(permute_31);  permute_31 = None
        getitem_48: "f32[4, 4, 64, 20]" = unbind_4[0]
        getitem_49: "f32[4, 4, 64, 20]" = unbind_4[1]
        getitem_50: "f32[4, 4, 64, 20]" = unbind_4[2];  unbind_4 = None

        # File: /workspace/work/survey/deps/timm/layers/attention.py:124 in forward, code: x = F.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_4 = torch.ops.aten._scaled_dot_product_efficient_attention.default(getitem_48, getitem_49, getitem_50, None, False);  getitem_48 = getitem_49 = getitem_50 = None
        getitem_51: "f32[4, 4, 64, 20]" = _scaled_dot_product_efficient_attention_4[0];  _scaled_dot_product_efficient_attention_4 = None

        # File: /workspace/work/survey/deps/timm/layers/attention.py:139 in forward, code: x = x.transpose(1, 2).reshape(B, N, self.attn_dim)
        permute_32: "f32[4, 64, 4, 20]" = torch.ops.aten.permute.default(getitem_51, [0, 2, 1, 3]);  getitem_51 = None
        view_52: "f32[4, 64, 80]" = torch.ops.aten.reshape.default(permute_32, [4, 64, 80]);  permute_32 = None

        # File: /workspace/work/survey/deps/timm/layers/attention.py:143 in forward, code: x = self.proj(x)
        view_53: "f32[256, 80]" = torch.ops.aten.reshape.default(view_52, [256, 80]);  view_52 = None
        permute_33: "f32[80, 80]" = torch.ops.aten.permute.default(arg172_1, [1, 0]);  arg172_1 = None
        mm_default_14: "f32[256, 80]" = torch.ops.aten.mm.default(view_53, permute_33);  view_53 = permute_33 = None
        add_tensor_14: "f32[256, 80]" = torch.ops.aten.add.Tensor(arg173_1, mm_default_14);  arg173_1 = mm_default_14 = None
        view_54: "f32[4, 64, 80]" = torch.ops.aten.reshape.default(add_tensor_14, [4, 64, 80]);  add_tensor_14 = None

        # File: /workspace/work/survey/deps/timm/models/vision_transformer.py:250 in forward, code: x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x), attn_mask=attn_mask, is_causal=is_causal)))
        add_98: "f32[4, 64, 80]" = torch.ops.aten.add.Tensor(add_95, view_54);  add_95 = view_54 = None

        # File: /workspace/work/survey/deps/timm/models/vision_transformer.py:251 in forward, code: x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        clone_14: "f32[4, 64, 80]" = torch.ops.aten.clone.default(add_98, memory_format = torch.contiguous_format)
        var_mean_10 = torch.ops.aten.var_mean.correction(clone_14, [2], correction = 0, keepdim = True)
        getitem_55: "f32[4, 64, 1]" = var_mean_10[0]
        getitem_56: "f32[4, 64, 1]" = var_mean_10[1];  var_mean_10 = None
        sub_33: "f32[4, 64, 80]" = torch.ops.aten.sub.Tensor(clone_14, getitem_56);  clone_14 = getitem_56 = None
        add_99: "f32[4, 64, 1]" = torch.ops.aten.add.Tensor(getitem_55, 1e-05);  getitem_55 = None
        rsqrt_33: "f32[4, 64, 1]" = torch.ops.aten.rsqrt.default(add_99);  add_99 = None
        mul_66: "f32[4, 64, 80]" = torch.ops.aten.mul.Tensor(sub_33, rsqrt_33);  sub_33 = rsqrt_33 = None
        mul_67: "f32[4, 64, 80]" = torch.ops.aten.mul.Tensor(mul_66, arg174_1);  mul_66 = arg174_1 = None
        add_100: "f32[4, 64, 80]" = torch.ops.aten.add.Tensor(mul_67, arg175_1);  mul_67 = arg175_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_55: "f32[256, 80]" = torch.ops.aten.reshape.default(add_100, [256, 80]);  add_100 = None
        permute_34: "f32[80, 160]" = torch.ops.aten.permute.default(arg176_1, [1, 0]);  arg176_1 = None
        mm_default_13: "f32[256, 160]" = torch.ops.aten.mm.default(view_55, permute_34);  view_55 = permute_34 = None
        add_tensor_13: "f32[256, 160]" = torch.ops.aten.add.Tensor(arg177_1, mm_default_13);  arg177_1 = mm_default_13 = None
        view_56: "f32[4, 64, 160]" = torch.ops.aten.reshape.default(add_tensor_13, [4, 64, 160]);  add_tensor_13 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        neg_21: "f32[4, 64, 160]" = torch.ops.aten.neg.default(view_56)
        exp_21: "f32[4, 64, 160]" = torch.ops.aten.exp.default(neg_21);  neg_21 = None
        add_101: "f32[4, 64, 160]" = torch.ops.aten.add.Tensor(exp_21, 1);  exp_21 = None
        div_21: "f32[4, 64, 160]" = torch.ops.aten.div.Tensor(view_56, add_101);  view_56 = add_101 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_57: "f32[256, 160]" = torch.ops.aten.reshape.default(div_21, [256, 160]);  div_21 = None
        permute_35: "f32[160, 80]" = torch.ops.aten.permute.default(arg178_1, [1, 0]);  arg178_1 = None
        mm_default_12: "f32[256, 80]" = torch.ops.aten.mm.default(view_57, permute_35);  view_57 = permute_35 = None
        add_tensor_12: "f32[256, 80]" = torch.ops.aten.add.Tensor(arg179_1, mm_default_12);  arg179_1 = mm_default_12 = None
        view_58: "f32[4, 64, 80]" = torch.ops.aten.reshape.default(add_tensor_12, [4, 64, 80]);  add_tensor_12 = None

        # File: /workspace/work/survey/deps/timm/models/vision_transformer.py:251 in forward, code: x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        add_102: "f32[4, 64, 80]" = torch.ops.aten.add.Tensor(add_98, view_58);  add_98 = view_58 = None

        # File: /workspace/work/survey/deps/timm/models/vision_transformer.py:250 in forward, code: x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x), attn_mask=attn_mask, is_causal=is_causal)))
        clone_15: "f32[4, 64, 80]" = torch.ops.aten.clone.default(add_102, memory_format = torch.contiguous_format)
        var_mean_11 = torch.ops.aten.var_mean.correction(clone_15, [2], correction = 0, keepdim = True)
        getitem_57: "f32[4, 64, 1]" = var_mean_11[0]
        getitem_58: "f32[4, 64, 1]" = var_mean_11[1];  var_mean_11 = None
        sub_34: "f32[4, 64, 80]" = torch.ops.aten.sub.Tensor(clone_15, getitem_58);  clone_15 = getitem_58 = None
        add_103: "f32[4, 64, 1]" = torch.ops.aten.add.Tensor(getitem_57, 1e-05);  getitem_57 = None
        rsqrt_34: "f32[4, 64, 1]" = torch.ops.aten.rsqrt.default(add_103);  add_103 = None
        mul_68: "f32[4, 64, 80]" = torch.ops.aten.mul.Tensor(sub_34, rsqrt_34);  sub_34 = rsqrt_34 = None
        mul_69: "f32[4, 64, 80]" = torch.ops.aten.mul.Tensor(mul_68, arg180_1);  mul_68 = arg180_1 = None
        add_104: "f32[4, 64, 80]" = torch.ops.aten.add.Tensor(mul_69, arg181_1);  mul_69 = arg181_1 = None

        # File: /workspace/work/survey/deps/timm/layers/attention.py:119 in forward, code: qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        view_59: "f32[256, 80]" = torch.ops.aten.reshape.default(add_104, [256, 80]);  add_104 = None
        permute_36: "f32[80, 240]" = torch.ops.aten.permute.default(arg182_1, [1, 0]);  arg182_1 = None
        addmm_20: "f32[256, 240]" = torch.ops.aten.addmm.default(arg183_1, view_59, permute_36);  arg183_1 = view_59 = permute_36 = None
        view_60: "f32[4, 64, 240]" = torch.ops.aten.reshape.default(addmm_20, [4, 64, 240]);  addmm_20 = None
        view_61: "f32[4, 64, 3, 4, 20]" = torch.ops.aten.reshape.default(view_60, [4, 64, 3, 4, 20]);  view_60 = None
        permute_37: "f32[3, 4, 4, 64, 20]" = torch.ops.aten.permute.default(view_61, [2, 0, 3, 1, 4]);  view_61 = None

        # File: /workspace/work/survey/deps/timm/layers/attention.py:120 in forward, code: q, k, v = qkv.unbind(0)
        unbind_5 = torch.ops.aten.unbind.int(permute_37);  permute_37 = None
        getitem_59: "f32[4, 4, 64, 20]" = unbind_5[0]
        getitem_60: "f32[4, 4, 64, 20]" = unbind_5[1]
        getitem_61: "f32[4, 4, 64, 20]" = unbind_5[2];  unbind_5 = None

        # File: /workspace/work/survey/deps/timm/layers/attention.py:124 in forward, code: x = F.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_5 = torch.ops.aten._scaled_dot_product_efficient_attention.default(getitem_59, getitem_60, getitem_61, None, False);  getitem_59 = getitem_60 = getitem_61 = None
        getitem_62: "f32[4, 4, 64, 20]" = _scaled_dot_product_efficient_attention_5[0];  _scaled_dot_product_efficient_attention_5 = None

        # File: /workspace/work/survey/deps/timm/layers/attention.py:139 in forward, code: x = x.transpose(1, 2).reshape(B, N, self.attn_dim)
        permute_38: "f32[4, 64, 4, 20]" = torch.ops.aten.permute.default(getitem_62, [0, 2, 1, 3]);  getitem_62 = None
        view_62: "f32[4, 64, 80]" = torch.ops.aten.reshape.default(permute_38, [4, 64, 80]);  permute_38 = None

        # File: /workspace/work/survey/deps/timm/layers/attention.py:143 in forward, code: x = self.proj(x)
        view_63: "f32[256, 80]" = torch.ops.aten.reshape.default(view_62, [256, 80]);  view_62 = None
        permute_39: "f32[80, 80]" = torch.ops.aten.permute.default(arg184_1, [1, 0]);  arg184_1 = None
        mm_default_11: "f32[256, 80]" = torch.ops.aten.mm.default(view_63, permute_39);  view_63 = permute_39 = None
        add_tensor_11: "f32[256, 80]" = torch.ops.aten.add.Tensor(arg185_1, mm_default_11);  arg185_1 = mm_default_11 = None
        view_64: "f32[4, 64, 80]" = torch.ops.aten.reshape.default(add_tensor_11, [4, 64, 80]);  add_tensor_11 = None

        # File: /workspace/work/survey/deps/timm/models/vision_transformer.py:250 in forward, code: x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x), attn_mask=attn_mask, is_causal=is_causal)))
        add_105: "f32[4, 64, 80]" = torch.ops.aten.add.Tensor(add_102, view_64);  add_102 = view_64 = None

        # File: /workspace/work/survey/deps/timm/models/vision_transformer.py:251 in forward, code: x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        clone_16: "f32[4, 64, 80]" = torch.ops.aten.clone.default(add_105, memory_format = torch.contiguous_format)
        var_mean_12 = torch.ops.aten.var_mean.correction(clone_16, [2], correction = 0, keepdim = True)
        getitem_66: "f32[4, 64, 1]" = var_mean_12[0]
        getitem_67: "f32[4, 64, 1]" = var_mean_12[1];  var_mean_12 = None
        sub_35: "f32[4, 64, 80]" = torch.ops.aten.sub.Tensor(clone_16, getitem_67);  clone_16 = getitem_67 = None
        add_106: "f32[4, 64, 1]" = torch.ops.aten.add.Tensor(getitem_66, 1e-05);  getitem_66 = None
        rsqrt_35: "f32[4, 64, 1]" = torch.ops.aten.rsqrt.default(add_106);  add_106 = None
        mul_70: "f32[4, 64, 80]" = torch.ops.aten.mul.Tensor(sub_35, rsqrt_35);  sub_35 = rsqrt_35 = None
        mul_71: "f32[4, 64, 80]" = torch.ops.aten.mul.Tensor(mul_70, arg186_1);  mul_70 = arg186_1 = None
        add_107: "f32[4, 64, 80]" = torch.ops.aten.add.Tensor(mul_71, arg187_1);  mul_71 = arg187_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_65: "f32[256, 80]" = torch.ops.aten.reshape.default(add_107, [256, 80]);  add_107 = None
        permute_40: "f32[80, 160]" = torch.ops.aten.permute.default(arg188_1, [1, 0]);  arg188_1 = None
        mm_default_10: "f32[256, 160]" = torch.ops.aten.mm.default(view_65, permute_40);  view_65 = permute_40 = None
        add_tensor_10: "f32[256, 160]" = torch.ops.aten.add.Tensor(arg189_1, mm_default_10);  arg189_1 = mm_default_10 = None
        view_66: "f32[4, 64, 160]" = torch.ops.aten.reshape.default(add_tensor_10, [4, 64, 160]);  add_tensor_10 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        neg_22: "f32[4, 64, 160]" = torch.ops.aten.neg.default(view_66)
        exp_22: "f32[4, 64, 160]" = torch.ops.aten.exp.default(neg_22);  neg_22 = None
        add_108: "f32[4, 64, 160]" = torch.ops.aten.add.Tensor(exp_22, 1);  exp_22 = None
        div_22: "f32[4, 64, 160]" = torch.ops.aten.div.Tensor(view_66, add_108);  view_66 = add_108 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_67: "f32[256, 160]" = torch.ops.aten.reshape.default(div_22, [256, 160]);  div_22 = None
        permute_41: "f32[160, 80]" = torch.ops.aten.permute.default(arg190_1, [1, 0]);  arg190_1 = None
        mm_default_9: "f32[256, 80]" = torch.ops.aten.mm.default(view_67, permute_41);  view_67 = permute_41 = None
        add_tensor_9: "f32[256, 80]" = torch.ops.aten.add.Tensor(arg191_1, mm_default_9);  arg191_1 = mm_default_9 = None
        view_68: "f32[4, 64, 80]" = torch.ops.aten.reshape.default(add_tensor_9, [4, 64, 80]);  add_tensor_9 = None

        # File: /workspace/work/survey/deps/timm/models/vision_transformer.py:251 in forward, code: x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        add_109: "f32[4, 64, 80]" = torch.ops.aten.add.Tensor(add_105, view_68);  add_105 = view_68 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:264 in forward, code: x = self.norm(x)
        clone_17: "f32[4, 64, 80]" = torch.ops.aten.clone.default(add_109, memory_format = torch.contiguous_format);  add_109 = None
        var_mean_13 = torch.ops.aten.var_mean.correction(clone_17, [2], correction = 0, keepdim = True)
        getitem_68: "f32[4, 64, 1]" = var_mean_13[0]
        getitem_69: "f32[4, 64, 1]" = var_mean_13[1];  var_mean_13 = None
        sub_36: "f32[4, 64, 80]" = torch.ops.aten.sub.Tensor(clone_17, getitem_69);  clone_17 = getitem_69 = None
        add_110: "f32[4, 64, 1]" = torch.ops.aten.add.Tensor(getitem_68, 1e-05);  getitem_68 = None
        rsqrt_36: "f32[4, 64, 1]" = torch.ops.aten.rsqrt.default(add_110);  add_110 = None
        mul_72: "f32[4, 64, 80]" = torch.ops.aten.mul.Tensor(sub_36, rsqrt_36);  sub_36 = rsqrt_36 = None
        mul_73: "f32[4, 64, 80]" = torch.ops.aten.mul.Tensor(mul_72, arg192_1);  mul_72 = arg192_1 = None
        add_111: "f32[4, 64, 80]" = torch.ops.aten.add.Tensor(mul_73, arg193_1);  mul_73 = arg193_1 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:268 in forward, code: x = x.contiguous().view(B, self.patch_area, num_patches, -1)
        view_69: "f32[1, 4, 64, 80]" = torch.ops.aten.reshape.default(add_111, [1, 4, 64, -1]);  add_111 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:269 in forward, code: x = x.transpose(1, 3).reshape(B * C * num_patch_h, num_patch_w, patch_h, patch_w)
        permute_42: "f32[1, 80, 64, 4]" = torch.ops.aten.permute.default(view_69, [0, 3, 2, 1]);  view_69 = None
        clone_18: "f32[1, 80, 64, 4]" = torch.ops.aten.clone.default(permute_42, memory_format = torch.contiguous_format);  permute_42 = None
        view_70: "f32[640, 8, 2, 2]" = torch.ops.aten.reshape.default(clone_18, [640, 8, 2, 2]);  clone_18 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:271 in forward, code: x = x.transpose(1, 2).reshape(B, C, num_patch_h * patch_h, num_patch_w * patch_w)
        permute_43: "f32[640, 2, 8, 2]" = torch.ops.aten.permute.default(view_70, [0, 2, 1, 3]);  view_70 = None
        clone_19: "f32[640, 2, 8, 2]" = torch.ops.aten.clone.default(permute_43, memory_format = torch.contiguous_format);  permute_43 = None
        view_71: "f32[1, 80, 16, 16]" = torch.ops.aten.reshape.default(clone_19, [1, 80, 16, 16]);  clone_19 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_25: "f32[1, 64, 16, 16]" = torch.ops.aten.convolution.default(view_71, arg194_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  view_71 = arg194_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_184: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg195_1, -1);  arg195_1 = None
        unsqueeze_185: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_184, -1);  unsqueeze_184 = None
        sub_37: "f32[1, 64, 16, 16]" = torch.ops.aten.sub.Tensor(convolution_25, unsqueeze_185);  convolution_25 = unsqueeze_185 = None
        add_112: "f32[64]" = torch.ops.aten.add.Tensor(arg196_1, 1e-05);  arg196_1 = None
        rsqrt_37: "f32[64]" = torch.ops.aten.rsqrt.default(add_112);  add_112 = None
        unsqueeze_186: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_37, -1);  rsqrt_37 = None
        unsqueeze_187: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_186, -1);  unsqueeze_186 = None
        mul_74: "f32[1, 64, 16, 16]" = torch.ops.aten.mul.Tensor(sub_37, unsqueeze_187);  sub_37 = unsqueeze_187 = None
        unsqueeze_188: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg197_1, -1);  arg197_1 = None
        unsqueeze_189: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_188, -1);  unsqueeze_188 = None
        mul_75: "f32[1, 64, 16, 16]" = torch.ops.aten.mul.Tensor(mul_74, unsqueeze_189);  mul_74 = unsqueeze_189 = None
        unsqueeze_190: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg198_1, -1);  arg198_1 = None
        unsqueeze_191: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_190, -1);  unsqueeze_190 = None
        add_113: "f32[1, 64, 16, 16]" = torch.ops.aten.add.Tensor(mul_75, unsqueeze_191);  mul_75 = unsqueeze_191 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        neg_23: "f32[1, 64, 16, 16]" = torch.ops.aten.neg.default(add_113)
        exp_23: "f32[1, 64, 16, 16]" = torch.ops.aten.exp.default(neg_23);  neg_23 = None
        add_114: "f32[1, 64, 16, 16]" = torch.ops.aten.add.Tensor(exp_23, 1);  exp_23 = None
        div_23: "f32[1, 64, 16, 16]" = torch.ops.aten.div.Tensor(add_113, add_114);  add_113 = add_114 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:277 in forward, code: x = self.conv_fusion(torch.cat((shortcut, x), dim=1))
        cat_1: "f32[1, 128, 16, 16]" = torch.ops.aten.cat.default([add_78, div_23], 1);  add_78 = div_23 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_26: "f32[1, 64, 16, 16]" = torch.ops.aten.convolution.default(cat_1, arg199_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  cat_1 = arg199_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_192: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg200_1, -1);  arg200_1 = None
        unsqueeze_193: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_192, -1);  unsqueeze_192 = None
        sub_38: "f32[1, 64, 16, 16]" = torch.ops.aten.sub.Tensor(convolution_26, unsqueeze_193);  convolution_26 = unsqueeze_193 = None
        add_115: "f32[64]" = torch.ops.aten.add.Tensor(arg201_1, 1e-05);  arg201_1 = None
        rsqrt_38: "f32[64]" = torch.ops.aten.rsqrt.default(add_115);  add_115 = None
        unsqueeze_194: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_38, -1);  rsqrt_38 = None
        unsqueeze_195: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_194, -1);  unsqueeze_194 = None
        mul_76: "f32[1, 64, 16, 16]" = torch.ops.aten.mul.Tensor(sub_38, unsqueeze_195);  sub_38 = unsqueeze_195 = None
        unsqueeze_196: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg202_1, -1);  arg202_1 = None
        unsqueeze_197: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_196, -1);  unsqueeze_196 = None
        mul_77: "f32[1, 64, 16, 16]" = torch.ops.aten.mul.Tensor(mul_76, unsqueeze_197);  mul_76 = unsqueeze_197 = None
        unsqueeze_198: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg203_1, -1);  arg203_1 = None
        unsqueeze_199: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_198, -1);  unsqueeze_198 = None
        add_116: "f32[1, 64, 16, 16]" = torch.ops.aten.add.Tensor(mul_77, unsqueeze_199);  mul_77 = unsqueeze_199 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        neg_24: "f32[1, 64, 16, 16]" = torch.ops.aten.neg.default(add_116)
        exp_24: "f32[1, 64, 16, 16]" = torch.ops.aten.exp.default(neg_24);  neg_24 = None
        add_117: "f32[1, 64, 16, 16]" = torch.ops.aten.add.Tensor(exp_24, 1);  exp_24 = None
        div_24: "f32[1, 64, 16, 16]" = torch.ops.aten.div.Tensor(add_116, add_117);  add_116 = add_117 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_27: "f32[1, 128, 16, 16]" = torch.ops.aten.convolution.default(div_24, arg204_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_24 = arg204_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_200: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg205_1, -1);  arg205_1 = None
        unsqueeze_201: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_200, -1);  unsqueeze_200 = None
        sub_39: "f32[1, 128, 16, 16]" = torch.ops.aten.sub.Tensor(convolution_27, unsqueeze_201);  convolution_27 = unsqueeze_201 = None
        add_118: "f32[128]" = torch.ops.aten.add.Tensor(arg206_1, 1e-05);  arg206_1 = None
        rsqrt_39: "f32[128]" = torch.ops.aten.rsqrt.default(add_118);  add_118 = None
        unsqueeze_202: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_39, -1);  rsqrt_39 = None
        unsqueeze_203: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_202, -1);  unsqueeze_202 = None
        mul_78: "f32[1, 128, 16, 16]" = torch.ops.aten.mul.Tensor(sub_39, unsqueeze_203);  sub_39 = unsqueeze_203 = None
        unsqueeze_204: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg207_1, -1);  arg207_1 = None
        unsqueeze_205: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_204, -1);  unsqueeze_204 = None
        mul_79: "f32[1, 128, 16, 16]" = torch.ops.aten.mul.Tensor(mul_78, unsqueeze_205);  mul_78 = unsqueeze_205 = None
        unsqueeze_206: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg208_1, -1);  arg208_1 = None
        unsqueeze_207: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_206, -1);  unsqueeze_206 = None
        add_119: "f32[1, 128, 16, 16]" = torch.ops.aten.add.Tensor(mul_79, unsqueeze_207);  mul_79 = unsqueeze_207 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        neg_25: "f32[1, 128, 16, 16]" = torch.ops.aten.neg.default(add_119)
        exp_25: "f32[1, 128, 16, 16]" = torch.ops.aten.exp.default(neg_25);  neg_25 = None
        add_120: "f32[1, 128, 16, 16]" = torch.ops.aten.add.Tensor(exp_25, 1);  exp_25 = None
        div_25: "f32[1, 128, 16, 16]" = torch.ops.aten.div.Tensor(add_119, add_120);  add_119 = add_120 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_28: "f32[1, 128, 8, 8]" = torch.ops.aten.convolution.default(div_25, arg209_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 128);  div_25 = arg209_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_208: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg210_1, -1);  arg210_1 = None
        unsqueeze_209: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_208, -1);  unsqueeze_208 = None
        sub_40: "f32[1, 128, 8, 8]" = torch.ops.aten.sub.Tensor(convolution_28, unsqueeze_209);  convolution_28 = unsqueeze_209 = None
        add_121: "f32[128]" = torch.ops.aten.add.Tensor(arg211_1, 1e-05);  arg211_1 = None
        rsqrt_40: "f32[128]" = torch.ops.aten.rsqrt.default(add_121);  add_121 = None
        unsqueeze_210: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_40, -1);  rsqrt_40 = None
        unsqueeze_211: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_210, -1);  unsqueeze_210 = None
        mul_80: "f32[1, 128, 8, 8]" = torch.ops.aten.mul.Tensor(sub_40, unsqueeze_211);  sub_40 = unsqueeze_211 = None
        unsqueeze_212: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg212_1, -1);  arg212_1 = None
        unsqueeze_213: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_212, -1);  unsqueeze_212 = None
        mul_81: "f32[1, 128, 8, 8]" = torch.ops.aten.mul.Tensor(mul_80, unsqueeze_213);  mul_80 = unsqueeze_213 = None
        unsqueeze_214: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg213_1, -1);  arg213_1 = None
        unsqueeze_215: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_214, -1);  unsqueeze_214 = None
        add_122: "f32[1, 128, 8, 8]" = torch.ops.aten.add.Tensor(mul_81, unsqueeze_215);  mul_81 = unsqueeze_215 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        neg_26: "f32[1, 128, 8, 8]" = torch.ops.aten.neg.default(add_122)
        exp_26: "f32[1, 128, 8, 8]" = torch.ops.aten.exp.default(neg_26);  neg_26 = None
        add_123: "f32[1, 128, 8, 8]" = torch.ops.aten.add.Tensor(exp_26, 1);  exp_26 = None
        div_26: "f32[1, 128, 8, 8]" = torch.ops.aten.div.Tensor(add_122, add_123);  add_122 = add_123 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_29: "f32[1, 80, 8, 8]" = torch.ops.aten.convolution.default(div_26, arg214_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_26 = arg214_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_216: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg215_1, -1);  arg215_1 = None
        unsqueeze_217: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_216, -1);  unsqueeze_216 = None
        sub_41: "f32[1, 80, 8, 8]" = torch.ops.aten.sub.Tensor(convolution_29, unsqueeze_217);  convolution_29 = unsqueeze_217 = None
        add_124: "f32[80]" = torch.ops.aten.add.Tensor(arg216_1, 1e-05);  arg216_1 = None
        rsqrt_41: "f32[80]" = torch.ops.aten.rsqrt.default(add_124);  add_124 = None
        unsqueeze_218: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_41, -1);  rsqrt_41 = None
        unsqueeze_219: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_218, -1);  unsqueeze_218 = None
        mul_82: "f32[1, 80, 8, 8]" = torch.ops.aten.mul.Tensor(sub_41, unsqueeze_219);  sub_41 = unsqueeze_219 = None
        unsqueeze_220: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg217_1, -1);  arg217_1 = None
        unsqueeze_221: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_220, -1);  unsqueeze_220 = None
        mul_83: "f32[1, 80, 8, 8]" = torch.ops.aten.mul.Tensor(mul_82, unsqueeze_221);  mul_82 = unsqueeze_221 = None
        unsqueeze_222: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg218_1, -1);  arg218_1 = None
        unsqueeze_223: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_222, -1);  unsqueeze_222 = None
        add_125: "f32[1, 80, 8, 8]" = torch.ops.aten.add.Tensor(mul_83, unsqueeze_223);  mul_83 = unsqueeze_223 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_30: "f32[1, 80, 8, 8]" = torch.ops.aten.convolution.default(add_125, arg219_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  arg219_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_224: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg220_1, -1);  arg220_1 = None
        unsqueeze_225: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_224, -1);  unsqueeze_224 = None
        sub_42: "f32[1, 80, 8, 8]" = torch.ops.aten.sub.Tensor(convolution_30, unsqueeze_225);  convolution_30 = unsqueeze_225 = None
        add_126: "f32[80]" = torch.ops.aten.add.Tensor(arg221_1, 1e-05);  arg221_1 = None
        rsqrt_42: "f32[80]" = torch.ops.aten.rsqrt.default(add_126);  add_126 = None
        unsqueeze_226: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_42, -1);  rsqrt_42 = None
        unsqueeze_227: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_226, -1);  unsqueeze_226 = None
        mul_84: "f32[1, 80, 8, 8]" = torch.ops.aten.mul.Tensor(sub_42, unsqueeze_227);  sub_42 = unsqueeze_227 = None
        unsqueeze_228: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg222_1, -1);  arg222_1 = None
        unsqueeze_229: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_228, -1);  unsqueeze_228 = None
        mul_85: "f32[1, 80, 8, 8]" = torch.ops.aten.mul.Tensor(mul_84, unsqueeze_229);  mul_84 = unsqueeze_229 = None
        unsqueeze_230: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg223_1, -1);  arg223_1 = None
        unsqueeze_231: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_230, -1);  unsqueeze_230 = None
        add_127: "f32[1, 80, 8, 8]" = torch.ops.aten.add.Tensor(mul_85, unsqueeze_231);  mul_85 = unsqueeze_231 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        neg_27: "f32[1, 80, 8, 8]" = torch.ops.aten.neg.default(add_127)
        exp_27: "f32[1, 80, 8, 8]" = torch.ops.aten.exp.default(neg_27);  neg_27 = None
        add_128: "f32[1, 80, 8, 8]" = torch.ops.aten.add.Tensor(exp_27, 1);  exp_27 = None
        div_27: "f32[1, 80, 8, 8]" = torch.ops.aten.div.Tensor(add_127, add_128);  add_127 = add_128 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:243 in forward, code: x = self.conv_1x1(x)
        convolution_31: "f32[1, 96, 8, 8]" = torch.ops.aten.convolution.default(div_27, arg224_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_27 = arg224_1 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:258 in forward, code: x = x.reshape(B * C * num_patch_h, patch_h, num_patch_w, patch_w).transpose(1, 2)
        view_72: "f32[384, 2, 4, 2]" = torch.ops.aten.reshape.default(convolution_31, [384, 2, 4, 2]);  convolution_31 = None
        permute_44: "f32[384, 4, 2, 2]" = torch.ops.aten.permute.default(view_72, [0, 2, 1, 3]);  view_72 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:260 in forward, code: x = x.reshape(B, C, num_patches, self.patch_area).transpose(1, 3).reshape(B * self.patch_area, num_patches, -1)
        clone_20: "f32[384, 4, 2, 2]" = torch.ops.aten.clone.default(permute_44, memory_format = torch.contiguous_format);  permute_44 = None
        view_73: "f32[1, 96, 16, 4]" = torch.ops.aten.reshape.default(clone_20, [1, 96, 16, 4]);  clone_20 = None
        permute_45: "f32[1, 4, 16, 96]" = torch.ops.aten.permute.default(view_73, [0, 3, 2, 1]);  view_73 = None
        view_74: "f32[4, 16, 96]" = torch.ops.aten.reshape.default(permute_45, [4, 16, 96]);  permute_45 = None

        # File: /workspace/work/survey/deps/timm/models/vision_transformer.py:250 in forward, code: x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x), attn_mask=attn_mask, is_causal=is_causal)))
        clone_21: "f32[4, 16, 96]" = torch.ops.aten.clone.default(view_74, memory_format = torch.contiguous_format)
        var_mean_14 = torch.ops.aten.var_mean.correction(clone_21, [2], correction = 0, keepdim = True)
        getitem_70: "f32[4, 16, 1]" = var_mean_14[0]
        getitem_71: "f32[4, 16, 1]" = var_mean_14[1];  var_mean_14 = None
        sub_43: "f32[4, 16, 96]" = torch.ops.aten.sub.Tensor(clone_21, getitem_71);  clone_21 = getitem_71 = None
        add_129: "f32[4, 16, 1]" = torch.ops.aten.add.Tensor(getitem_70, 1e-05);  getitem_70 = None
        rsqrt_43: "f32[4, 16, 1]" = torch.ops.aten.rsqrt.default(add_129);  add_129 = None
        mul_86: "f32[4, 16, 96]" = torch.ops.aten.mul.Tensor(sub_43, rsqrt_43);  sub_43 = rsqrt_43 = None
        mul_87: "f32[4, 16, 96]" = torch.ops.aten.mul.Tensor(mul_86, arg225_1);  mul_86 = arg225_1 = None
        add_130: "f32[4, 16, 96]" = torch.ops.aten.add.Tensor(mul_87, arg226_1);  mul_87 = arg226_1 = None

        # File: /workspace/work/survey/deps/timm/layers/attention.py:119 in forward, code: qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        view_75: "f32[64, 96]" = torch.ops.aten.reshape.default(add_130, [64, 96]);  add_130 = None
        permute_46: "f32[96, 288]" = torch.ops.aten.permute.default(arg227_1, [1, 0]);  arg227_1 = None
        addmm_24: "f32[64, 288]" = torch.ops.aten.addmm.default(arg228_1, view_75, permute_46);  arg228_1 = view_75 = permute_46 = None
        view_76: "f32[4, 16, 288]" = torch.ops.aten.reshape.default(addmm_24, [4, 16, 288]);  addmm_24 = None
        view_77: "f32[4, 16, 3, 4, 24]" = torch.ops.aten.reshape.default(view_76, [4, 16, 3, 4, 24]);  view_76 = None
        permute_47: "f32[3, 4, 4, 16, 24]" = torch.ops.aten.permute.default(view_77, [2, 0, 3, 1, 4]);  view_77 = None

        # File: /workspace/work/survey/deps/timm/layers/attention.py:120 in forward, code: q, k, v = qkv.unbind(0)
        unbind_6 = torch.ops.aten.unbind.int(permute_47);  permute_47 = None
        getitem_72: "f32[4, 4, 16, 24]" = unbind_6[0]
        getitem_73: "f32[4, 4, 16, 24]" = unbind_6[1]
        getitem_74: "f32[4, 4, 16, 24]" = unbind_6[2];  unbind_6 = None

        # File: /workspace/work/survey/deps/timm/layers/attention.py:124 in forward, code: x = F.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_6 = torch.ops.aten._scaled_dot_product_efficient_attention.default(getitem_72, getitem_73, getitem_74, None, False);  getitem_72 = getitem_73 = getitem_74 = None
        getitem_75: "f32[4, 4, 16, 24]" = _scaled_dot_product_efficient_attention_6[0];  _scaled_dot_product_efficient_attention_6 = None

        # File: /workspace/work/survey/deps/timm/layers/attention.py:139 in forward, code: x = x.transpose(1, 2).reshape(B, N, self.attn_dim)
        permute_48: "f32[4, 16, 4, 24]" = torch.ops.aten.permute.default(getitem_75, [0, 2, 1, 3]);  getitem_75 = None
        view_78: "f32[4, 16, 96]" = torch.ops.aten.reshape.default(permute_48, [4, 16, 96]);  permute_48 = None

        # File: /workspace/work/survey/deps/timm/layers/attention.py:143 in forward, code: x = self.proj(x)
        view_79: "f32[64, 96]" = torch.ops.aten.reshape.default(view_78, [64, 96]);  view_78 = None
        permute_49: "f32[96, 96]" = torch.ops.aten.permute.default(arg229_1, [1, 0]);  arg229_1 = None
        mm_default_8: "f32[64, 96]" = torch.ops.aten.mm.default(view_79, permute_49);  view_79 = permute_49 = None
        add_tensor_8: "f32[64, 96]" = torch.ops.aten.add.Tensor(arg230_1, mm_default_8);  arg230_1 = mm_default_8 = None
        view_80: "f32[4, 16, 96]" = torch.ops.aten.reshape.default(add_tensor_8, [4, 16, 96]);  add_tensor_8 = None

        # File: /workspace/work/survey/deps/timm/models/vision_transformer.py:250 in forward, code: x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x), attn_mask=attn_mask, is_causal=is_causal)))
        add_131: "f32[4, 16, 96]" = torch.ops.aten.add.Tensor(view_74, view_80);  view_74 = view_80 = None

        # File: /workspace/work/survey/deps/timm/models/vision_transformer.py:251 in forward, code: x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        clone_22: "f32[4, 16, 96]" = torch.ops.aten.clone.default(add_131, memory_format = torch.contiguous_format)
        var_mean_15 = torch.ops.aten.var_mean.correction(clone_22, [2], correction = 0, keepdim = True)
        getitem_79: "f32[4, 16, 1]" = var_mean_15[0]
        getitem_80: "f32[4, 16, 1]" = var_mean_15[1];  var_mean_15 = None
        sub_44: "f32[4, 16, 96]" = torch.ops.aten.sub.Tensor(clone_22, getitem_80);  clone_22 = getitem_80 = None
        add_132: "f32[4, 16, 1]" = torch.ops.aten.add.Tensor(getitem_79, 1e-05);  getitem_79 = None
        rsqrt_44: "f32[4, 16, 1]" = torch.ops.aten.rsqrt.default(add_132);  add_132 = None
        mul_88: "f32[4, 16, 96]" = torch.ops.aten.mul.Tensor(sub_44, rsqrt_44);  sub_44 = rsqrt_44 = None
        mul_89: "f32[4, 16, 96]" = torch.ops.aten.mul.Tensor(mul_88, arg231_1);  mul_88 = arg231_1 = None
        add_133: "f32[4, 16, 96]" = torch.ops.aten.add.Tensor(mul_89, arg232_1);  mul_89 = arg232_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_81: "f32[64, 96]" = torch.ops.aten.reshape.default(add_133, [64, 96]);  add_133 = None
        permute_50: "f32[96, 192]" = torch.ops.aten.permute.default(arg233_1, [1, 0]);  arg233_1 = None
        mm_default_7: "f32[64, 192]" = torch.ops.aten.mm.default(view_81, permute_50);  view_81 = permute_50 = None
        add_tensor_7: "f32[64, 192]" = torch.ops.aten.add.Tensor(arg234_1, mm_default_7);  arg234_1 = mm_default_7 = None
        view_82: "f32[4, 16, 192]" = torch.ops.aten.reshape.default(add_tensor_7, [4, 16, 192]);  add_tensor_7 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        neg_28: "f32[4, 16, 192]" = torch.ops.aten.neg.default(view_82)
        exp_28: "f32[4, 16, 192]" = torch.ops.aten.exp.default(neg_28);  neg_28 = None
        add_134: "f32[4, 16, 192]" = torch.ops.aten.add.Tensor(exp_28, 1);  exp_28 = None
        div_28: "f32[4, 16, 192]" = torch.ops.aten.div.Tensor(view_82, add_134);  view_82 = add_134 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_83: "f32[64, 192]" = torch.ops.aten.reshape.default(div_28, [64, 192]);  div_28 = None
        permute_51: "f32[192, 96]" = torch.ops.aten.permute.default(arg235_1, [1, 0]);  arg235_1 = None
        mm_default_6: "f32[64, 96]" = torch.ops.aten.mm.default(view_83, permute_51);  view_83 = permute_51 = None
        add_tensor_6: "f32[64, 96]" = torch.ops.aten.add.Tensor(arg236_1, mm_default_6);  arg236_1 = mm_default_6 = None
        view_84: "f32[4, 16, 96]" = torch.ops.aten.reshape.default(add_tensor_6, [4, 16, 96]);  add_tensor_6 = None

        # File: /workspace/work/survey/deps/timm/models/vision_transformer.py:251 in forward, code: x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        add_135: "f32[4, 16, 96]" = torch.ops.aten.add.Tensor(add_131, view_84);  add_131 = view_84 = None

        # File: /workspace/work/survey/deps/timm/models/vision_transformer.py:250 in forward, code: x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x), attn_mask=attn_mask, is_causal=is_causal)))
        clone_23: "f32[4, 16, 96]" = torch.ops.aten.clone.default(add_135, memory_format = torch.contiguous_format)
        var_mean_16 = torch.ops.aten.var_mean.correction(clone_23, [2], correction = 0, keepdim = True)
        getitem_81: "f32[4, 16, 1]" = var_mean_16[0]
        getitem_82: "f32[4, 16, 1]" = var_mean_16[1];  var_mean_16 = None
        sub_45: "f32[4, 16, 96]" = torch.ops.aten.sub.Tensor(clone_23, getitem_82);  clone_23 = getitem_82 = None
        add_136: "f32[4, 16, 1]" = torch.ops.aten.add.Tensor(getitem_81, 1e-05);  getitem_81 = None
        rsqrt_45: "f32[4, 16, 1]" = torch.ops.aten.rsqrt.default(add_136);  add_136 = None
        mul_90: "f32[4, 16, 96]" = torch.ops.aten.mul.Tensor(sub_45, rsqrt_45);  sub_45 = rsqrt_45 = None
        mul_91: "f32[4, 16, 96]" = torch.ops.aten.mul.Tensor(mul_90, arg237_1);  mul_90 = arg237_1 = None
        add_137: "f32[4, 16, 96]" = torch.ops.aten.add.Tensor(mul_91, arg238_1);  mul_91 = arg238_1 = None

        # File: /workspace/work/survey/deps/timm/layers/attention.py:119 in forward, code: qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        view_85: "f32[64, 96]" = torch.ops.aten.reshape.default(add_137, [64, 96]);  add_137 = None
        permute_52: "f32[96, 288]" = torch.ops.aten.permute.default(arg239_1, [1, 0]);  arg239_1 = None
        addmm_28: "f32[64, 288]" = torch.ops.aten.addmm.default(arg240_1, view_85, permute_52);  arg240_1 = view_85 = permute_52 = None
        view_86: "f32[4, 16, 288]" = torch.ops.aten.reshape.default(addmm_28, [4, 16, 288]);  addmm_28 = None
        view_87: "f32[4, 16, 3, 4, 24]" = torch.ops.aten.reshape.default(view_86, [4, 16, 3, 4, 24]);  view_86 = None
        permute_53: "f32[3, 4, 4, 16, 24]" = torch.ops.aten.permute.default(view_87, [2, 0, 3, 1, 4]);  view_87 = None

        # File: /workspace/work/survey/deps/timm/layers/attention.py:120 in forward, code: q, k, v = qkv.unbind(0)
        unbind_7 = torch.ops.aten.unbind.int(permute_53);  permute_53 = None
        getitem_83: "f32[4, 4, 16, 24]" = unbind_7[0]
        getitem_84: "f32[4, 4, 16, 24]" = unbind_7[1]
        getitem_85: "f32[4, 4, 16, 24]" = unbind_7[2];  unbind_7 = None

        # File: /workspace/work/survey/deps/timm/layers/attention.py:124 in forward, code: x = F.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_7 = torch.ops.aten._scaled_dot_product_efficient_attention.default(getitem_83, getitem_84, getitem_85, None, False);  getitem_83 = getitem_84 = getitem_85 = None
        getitem_86: "f32[4, 4, 16, 24]" = _scaled_dot_product_efficient_attention_7[0];  _scaled_dot_product_efficient_attention_7 = None

        # File: /workspace/work/survey/deps/timm/layers/attention.py:139 in forward, code: x = x.transpose(1, 2).reshape(B, N, self.attn_dim)
        permute_54: "f32[4, 16, 4, 24]" = torch.ops.aten.permute.default(getitem_86, [0, 2, 1, 3]);  getitem_86 = None
        view_88: "f32[4, 16, 96]" = torch.ops.aten.reshape.default(permute_54, [4, 16, 96]);  permute_54 = None

        # File: /workspace/work/survey/deps/timm/layers/attention.py:143 in forward, code: x = self.proj(x)
        view_89: "f32[64, 96]" = torch.ops.aten.reshape.default(view_88, [64, 96]);  view_88 = None
        permute_55: "f32[96, 96]" = torch.ops.aten.permute.default(arg241_1, [1, 0]);  arg241_1 = None
        mm_default_5: "f32[64, 96]" = torch.ops.aten.mm.default(view_89, permute_55);  view_89 = permute_55 = None
        add_tensor_5: "f32[64, 96]" = torch.ops.aten.add.Tensor(arg242_1, mm_default_5);  arg242_1 = mm_default_5 = None
        view_90: "f32[4, 16, 96]" = torch.ops.aten.reshape.default(add_tensor_5, [4, 16, 96]);  add_tensor_5 = None

        # File: /workspace/work/survey/deps/timm/models/vision_transformer.py:250 in forward, code: x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x), attn_mask=attn_mask, is_causal=is_causal)))
        add_138: "f32[4, 16, 96]" = torch.ops.aten.add.Tensor(add_135, view_90);  add_135 = view_90 = None

        # File: /workspace/work/survey/deps/timm/models/vision_transformer.py:251 in forward, code: x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        clone_24: "f32[4, 16, 96]" = torch.ops.aten.clone.default(add_138, memory_format = torch.contiguous_format)
        var_mean_17 = torch.ops.aten.var_mean.correction(clone_24, [2], correction = 0, keepdim = True)
        getitem_90: "f32[4, 16, 1]" = var_mean_17[0]
        getitem_91: "f32[4, 16, 1]" = var_mean_17[1];  var_mean_17 = None
        sub_46: "f32[4, 16, 96]" = torch.ops.aten.sub.Tensor(clone_24, getitem_91);  clone_24 = getitem_91 = None
        add_139: "f32[4, 16, 1]" = torch.ops.aten.add.Tensor(getitem_90, 1e-05);  getitem_90 = None
        rsqrt_46: "f32[4, 16, 1]" = torch.ops.aten.rsqrt.default(add_139);  add_139 = None
        mul_92: "f32[4, 16, 96]" = torch.ops.aten.mul.Tensor(sub_46, rsqrt_46);  sub_46 = rsqrt_46 = None
        mul_93: "f32[4, 16, 96]" = torch.ops.aten.mul.Tensor(mul_92, arg243_1);  mul_92 = arg243_1 = None
        add_140: "f32[4, 16, 96]" = torch.ops.aten.add.Tensor(mul_93, arg244_1);  mul_93 = arg244_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_91: "f32[64, 96]" = torch.ops.aten.reshape.default(add_140, [64, 96]);  add_140 = None
        permute_56: "f32[96, 192]" = torch.ops.aten.permute.default(arg245_1, [1, 0]);  arg245_1 = None
        mm_default_4: "f32[64, 192]" = torch.ops.aten.mm.default(view_91, permute_56);  view_91 = permute_56 = None
        add_tensor_4: "f32[64, 192]" = torch.ops.aten.add.Tensor(arg246_1, mm_default_4);  arg246_1 = mm_default_4 = None
        view_92: "f32[4, 16, 192]" = torch.ops.aten.reshape.default(add_tensor_4, [4, 16, 192]);  add_tensor_4 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        neg_29: "f32[4, 16, 192]" = torch.ops.aten.neg.default(view_92)
        exp_29: "f32[4, 16, 192]" = torch.ops.aten.exp.default(neg_29);  neg_29 = None
        add_141: "f32[4, 16, 192]" = torch.ops.aten.add.Tensor(exp_29, 1);  exp_29 = None
        div_29: "f32[4, 16, 192]" = torch.ops.aten.div.Tensor(view_92, add_141);  view_92 = add_141 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_93: "f32[64, 192]" = torch.ops.aten.reshape.default(div_29, [64, 192]);  div_29 = None
        permute_57: "f32[192, 96]" = torch.ops.aten.permute.default(arg247_1, [1, 0]);  arg247_1 = None
        mm_default_3: "f32[64, 96]" = torch.ops.aten.mm.default(view_93, permute_57);  view_93 = permute_57 = None
        add_tensor_3: "f32[64, 96]" = torch.ops.aten.add.Tensor(arg248_1, mm_default_3);  arg248_1 = mm_default_3 = None
        view_94: "f32[4, 16, 96]" = torch.ops.aten.reshape.default(add_tensor_3, [4, 16, 96]);  add_tensor_3 = None

        # File: /workspace/work/survey/deps/timm/models/vision_transformer.py:251 in forward, code: x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        add_142: "f32[4, 16, 96]" = torch.ops.aten.add.Tensor(add_138, view_94);  add_138 = view_94 = None

        # File: /workspace/work/survey/deps/timm/models/vision_transformer.py:250 in forward, code: x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x), attn_mask=attn_mask, is_causal=is_causal)))
        clone_25: "f32[4, 16, 96]" = torch.ops.aten.clone.default(add_142, memory_format = torch.contiguous_format)
        var_mean_18 = torch.ops.aten.var_mean.correction(clone_25, [2], correction = 0, keepdim = True)
        getitem_92: "f32[4, 16, 1]" = var_mean_18[0]
        getitem_93: "f32[4, 16, 1]" = var_mean_18[1];  var_mean_18 = None
        sub_47: "f32[4, 16, 96]" = torch.ops.aten.sub.Tensor(clone_25, getitem_93);  clone_25 = getitem_93 = None
        add_143: "f32[4, 16, 1]" = torch.ops.aten.add.Tensor(getitem_92, 1e-05);  getitem_92 = None
        rsqrt_47: "f32[4, 16, 1]" = torch.ops.aten.rsqrt.default(add_143);  add_143 = None
        mul_94: "f32[4, 16, 96]" = torch.ops.aten.mul.Tensor(sub_47, rsqrt_47);  sub_47 = rsqrt_47 = None
        mul_95: "f32[4, 16, 96]" = torch.ops.aten.mul.Tensor(mul_94, arg249_1);  mul_94 = arg249_1 = None
        add_144: "f32[4, 16, 96]" = torch.ops.aten.add.Tensor(mul_95, arg250_1);  mul_95 = arg250_1 = None

        # File: /workspace/work/survey/deps/timm/layers/attention.py:119 in forward, code: qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        view_95: "f32[64, 96]" = torch.ops.aten.reshape.default(add_144, [64, 96]);  add_144 = None
        permute_58: "f32[96, 288]" = torch.ops.aten.permute.default(arg251_1, [1, 0]);  arg251_1 = None
        addmm_32: "f32[64, 288]" = torch.ops.aten.addmm.default(arg252_1, view_95, permute_58);  arg252_1 = view_95 = permute_58 = None
        view_96: "f32[4, 16, 288]" = torch.ops.aten.reshape.default(addmm_32, [4, 16, 288]);  addmm_32 = None
        view_97: "f32[4, 16, 3, 4, 24]" = torch.ops.aten.reshape.default(view_96, [4, 16, 3, 4, 24]);  view_96 = None
        permute_59: "f32[3, 4, 4, 16, 24]" = torch.ops.aten.permute.default(view_97, [2, 0, 3, 1, 4]);  view_97 = None

        # File: /workspace/work/survey/deps/timm/layers/attention.py:120 in forward, code: q, k, v = qkv.unbind(0)
        unbind_8 = torch.ops.aten.unbind.int(permute_59);  permute_59 = None
        getitem_94: "f32[4, 4, 16, 24]" = unbind_8[0]
        getitem_95: "f32[4, 4, 16, 24]" = unbind_8[1]
        getitem_96: "f32[4, 4, 16, 24]" = unbind_8[2];  unbind_8 = None

        # File: /workspace/work/survey/deps/timm/layers/attention.py:124 in forward, code: x = F.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_8 = torch.ops.aten._scaled_dot_product_efficient_attention.default(getitem_94, getitem_95, getitem_96, None, False);  getitem_94 = getitem_95 = getitem_96 = None
        getitem_97: "f32[4, 4, 16, 24]" = _scaled_dot_product_efficient_attention_8[0];  _scaled_dot_product_efficient_attention_8 = None

        # File: /workspace/work/survey/deps/timm/layers/attention.py:139 in forward, code: x = x.transpose(1, 2).reshape(B, N, self.attn_dim)
        permute_60: "f32[4, 16, 4, 24]" = torch.ops.aten.permute.default(getitem_97, [0, 2, 1, 3]);  getitem_97 = None
        view_98: "f32[4, 16, 96]" = torch.ops.aten.reshape.default(permute_60, [4, 16, 96]);  permute_60 = None

        # File: /workspace/work/survey/deps/timm/layers/attention.py:143 in forward, code: x = self.proj(x)
        view_99: "f32[64, 96]" = torch.ops.aten.reshape.default(view_98, [64, 96]);  view_98 = None
        permute_61: "f32[96, 96]" = torch.ops.aten.permute.default(arg253_1, [1, 0]);  arg253_1 = None
        mm_default_2: "f32[64, 96]" = torch.ops.aten.mm.default(view_99, permute_61);  view_99 = permute_61 = None
        add_tensor_2: "f32[64, 96]" = torch.ops.aten.add.Tensor(arg254_1, mm_default_2);  arg254_1 = mm_default_2 = None
        view_100: "f32[4, 16, 96]" = torch.ops.aten.reshape.default(add_tensor_2, [4, 16, 96]);  add_tensor_2 = None

        # File: /workspace/work/survey/deps/timm/models/vision_transformer.py:250 in forward, code: x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x), attn_mask=attn_mask, is_causal=is_causal)))
        add_145: "f32[4, 16, 96]" = torch.ops.aten.add.Tensor(add_142, view_100);  add_142 = view_100 = None

        # File: /workspace/work/survey/deps/timm/models/vision_transformer.py:251 in forward, code: x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        clone_26: "f32[4, 16, 96]" = torch.ops.aten.clone.default(add_145, memory_format = torch.contiguous_format)
        var_mean_19 = torch.ops.aten.var_mean.correction(clone_26, [2], correction = 0, keepdim = True)
        getitem_101: "f32[4, 16, 1]" = var_mean_19[0]
        getitem_102: "f32[4, 16, 1]" = var_mean_19[1];  var_mean_19 = None
        sub_48: "f32[4, 16, 96]" = torch.ops.aten.sub.Tensor(clone_26, getitem_102);  clone_26 = getitem_102 = None
        add_146: "f32[4, 16, 1]" = torch.ops.aten.add.Tensor(getitem_101, 1e-05);  getitem_101 = None
        rsqrt_48: "f32[4, 16, 1]" = torch.ops.aten.rsqrt.default(add_146);  add_146 = None
        mul_96: "f32[4, 16, 96]" = torch.ops.aten.mul.Tensor(sub_48, rsqrt_48);  sub_48 = rsqrt_48 = None
        mul_97: "f32[4, 16, 96]" = torch.ops.aten.mul.Tensor(mul_96, arg255_1);  mul_96 = arg255_1 = None
        add_147: "f32[4, 16, 96]" = torch.ops.aten.add.Tensor(mul_97, arg256_1);  mul_97 = arg256_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_101: "f32[64, 96]" = torch.ops.aten.reshape.default(add_147, [64, 96]);  add_147 = None
        permute_62: "f32[96, 192]" = torch.ops.aten.permute.default(arg257_1, [1, 0]);  arg257_1 = None
        mm_default_1: "f32[64, 192]" = torch.ops.aten.mm.default(view_101, permute_62);  view_101 = permute_62 = None
        add_tensor_1: "f32[64, 192]" = torch.ops.aten.add.Tensor(arg258_1, mm_default_1);  arg258_1 = mm_default_1 = None
        view_102: "f32[4, 16, 192]" = torch.ops.aten.reshape.default(add_tensor_1, [4, 16, 192]);  add_tensor_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        neg_30: "f32[4, 16, 192]" = torch.ops.aten.neg.default(view_102)
        exp_30: "f32[4, 16, 192]" = torch.ops.aten.exp.default(neg_30);  neg_30 = None
        add_148: "f32[4, 16, 192]" = torch.ops.aten.add.Tensor(exp_30, 1);  exp_30 = None
        div_30: "f32[4, 16, 192]" = torch.ops.aten.div.Tensor(view_102, add_148);  view_102 = add_148 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_103: "f32[64, 192]" = torch.ops.aten.reshape.default(div_30, [64, 192]);  div_30 = None
        permute_63: "f32[192, 96]" = torch.ops.aten.permute.default(arg259_1, [1, 0]);  arg259_1 = None
        mm_default: "f32[64, 96]" = torch.ops.aten.mm.default(view_103, permute_63);  view_103 = permute_63 = None
        add_tensor: "f32[64, 96]" = torch.ops.aten.add.Tensor(arg260_1, mm_default);  arg260_1 = mm_default = None
        view_104: "f32[4, 16, 96]" = torch.ops.aten.reshape.default(add_tensor, [4, 16, 96]);  add_tensor = None

        # File: /workspace/work/survey/deps/timm/models/vision_transformer.py:251 in forward, code: x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        add_149: "f32[4, 16, 96]" = torch.ops.aten.add.Tensor(add_145, view_104);  add_145 = view_104 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:264 in forward, code: x = self.norm(x)
        clone_27: "f32[4, 16, 96]" = torch.ops.aten.clone.default(add_149, memory_format = torch.contiguous_format);  add_149 = None
        var_mean_20 = torch.ops.aten.var_mean.correction(clone_27, [2], correction = 0, keepdim = True)
        getitem_103: "f32[4, 16, 1]" = var_mean_20[0]
        getitem_104: "f32[4, 16, 1]" = var_mean_20[1];  var_mean_20 = None
        sub_49: "f32[4, 16, 96]" = torch.ops.aten.sub.Tensor(clone_27, getitem_104);  clone_27 = getitem_104 = None
        add_150: "f32[4, 16, 1]" = torch.ops.aten.add.Tensor(getitem_103, 1e-05);  getitem_103 = None
        rsqrt_49: "f32[4, 16, 1]" = torch.ops.aten.rsqrt.default(add_150);  add_150 = None
        mul_98: "f32[4, 16, 96]" = torch.ops.aten.mul.Tensor(sub_49, rsqrt_49);  sub_49 = rsqrt_49 = None
        mul_99: "f32[4, 16, 96]" = torch.ops.aten.mul.Tensor(mul_98, arg261_1);  mul_98 = arg261_1 = None
        add_151: "f32[4, 16, 96]" = torch.ops.aten.add.Tensor(mul_99, arg262_1);  mul_99 = arg262_1 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:268 in forward, code: x = x.contiguous().view(B, self.patch_area, num_patches, -1)
        view_105: "f32[1, 4, 16, 96]" = torch.ops.aten.reshape.default(add_151, [1, 4, 16, -1]);  add_151 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:269 in forward, code: x = x.transpose(1, 3).reshape(B * C * num_patch_h, num_patch_w, patch_h, patch_w)
        permute_64: "f32[1, 96, 16, 4]" = torch.ops.aten.permute.default(view_105, [0, 3, 2, 1]);  view_105 = None
        clone_28: "f32[1, 96, 16, 4]" = torch.ops.aten.clone.default(permute_64, memory_format = torch.contiguous_format);  permute_64 = None
        view_106: "f32[384, 4, 2, 2]" = torch.ops.aten.reshape.default(clone_28, [384, 4, 2, 2]);  clone_28 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:271 in forward, code: x = x.transpose(1, 2).reshape(B, C, num_patch_h * patch_h, num_patch_w * patch_w)
        permute_65: "f32[384, 2, 4, 2]" = torch.ops.aten.permute.default(view_106, [0, 2, 1, 3]);  view_106 = None
        clone_29: "f32[384, 2, 4, 2]" = torch.ops.aten.clone.default(permute_65, memory_format = torch.contiguous_format);  permute_65 = None
        view_107: "f32[1, 96, 8, 8]" = torch.ops.aten.reshape.default(clone_29, [1, 96, 8, 8]);  clone_29 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_32: "f32[1, 80, 8, 8]" = torch.ops.aten.convolution.default(view_107, arg263_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  view_107 = arg263_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_232: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg264_1, -1);  arg264_1 = None
        unsqueeze_233: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_232, -1);  unsqueeze_232 = None
        sub_50: "f32[1, 80, 8, 8]" = torch.ops.aten.sub.Tensor(convolution_32, unsqueeze_233);  convolution_32 = unsqueeze_233 = None
        add_152: "f32[80]" = torch.ops.aten.add.Tensor(arg265_1, 1e-05);  arg265_1 = None
        rsqrt_50: "f32[80]" = torch.ops.aten.rsqrt.default(add_152);  add_152 = None
        unsqueeze_234: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_50, -1);  rsqrt_50 = None
        unsqueeze_235: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_234, -1);  unsqueeze_234 = None
        mul_100: "f32[1, 80, 8, 8]" = torch.ops.aten.mul.Tensor(sub_50, unsqueeze_235);  sub_50 = unsqueeze_235 = None
        unsqueeze_236: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg266_1, -1);  arg266_1 = None
        unsqueeze_237: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_236, -1);  unsqueeze_236 = None
        mul_101: "f32[1, 80, 8, 8]" = torch.ops.aten.mul.Tensor(mul_100, unsqueeze_237);  mul_100 = unsqueeze_237 = None
        unsqueeze_238: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg267_1, -1);  arg267_1 = None
        unsqueeze_239: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_238, -1);  unsqueeze_238 = None
        add_153: "f32[1, 80, 8, 8]" = torch.ops.aten.add.Tensor(mul_101, unsqueeze_239);  mul_101 = unsqueeze_239 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        neg_31: "f32[1, 80, 8, 8]" = torch.ops.aten.neg.default(add_153)
        exp_31: "f32[1, 80, 8, 8]" = torch.ops.aten.exp.default(neg_31);  neg_31 = None
        add_154: "f32[1, 80, 8, 8]" = torch.ops.aten.add.Tensor(exp_31, 1);  exp_31 = None
        div_31: "f32[1, 80, 8, 8]" = torch.ops.aten.div.Tensor(add_153, add_154);  add_153 = add_154 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:277 in forward, code: x = self.conv_fusion(torch.cat((shortcut, x), dim=1))
        cat_2: "f32[1, 160, 8, 8]" = torch.ops.aten.cat.default([add_125, div_31], 1);  add_125 = div_31 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_33: "f32[1, 80, 8, 8]" = torch.ops.aten.convolution.default(cat_2, arg268_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  cat_2 = arg268_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_240: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg269_1, -1);  arg269_1 = None
        unsqueeze_241: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_240, -1);  unsqueeze_240 = None
        sub_51: "f32[1, 80, 8, 8]" = torch.ops.aten.sub.Tensor(convolution_33, unsqueeze_241);  convolution_33 = unsqueeze_241 = None
        add_155: "f32[80]" = torch.ops.aten.add.Tensor(arg270_1, 1e-05);  arg270_1 = None
        rsqrt_51: "f32[80]" = torch.ops.aten.rsqrt.default(add_155);  add_155 = None
        unsqueeze_242: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_51, -1);  rsqrt_51 = None
        unsqueeze_243: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_242, -1);  unsqueeze_242 = None
        mul_102: "f32[1, 80, 8, 8]" = torch.ops.aten.mul.Tensor(sub_51, unsqueeze_243);  sub_51 = unsqueeze_243 = None
        unsqueeze_244: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg271_1, -1);  arg271_1 = None
        unsqueeze_245: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_244, -1);  unsqueeze_244 = None
        mul_103: "f32[1, 80, 8, 8]" = torch.ops.aten.mul.Tensor(mul_102, unsqueeze_245);  mul_102 = unsqueeze_245 = None
        unsqueeze_246: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg272_1, -1);  arg272_1 = None
        unsqueeze_247: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_246, -1);  unsqueeze_246 = None
        add_156: "f32[1, 80, 8, 8]" = torch.ops.aten.add.Tensor(mul_103, unsqueeze_247);  mul_103 = unsqueeze_247 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        neg_32: "f32[1, 80, 8, 8]" = torch.ops.aten.neg.default(add_156)
        exp_32: "f32[1, 80, 8, 8]" = torch.ops.aten.exp.default(neg_32);  neg_32 = None
        add_157: "f32[1, 80, 8, 8]" = torch.ops.aten.add.Tensor(exp_32, 1);  exp_32 = None
        div_32: "f32[1, 80, 8, 8]" = torch.ops.aten.div.Tensor(add_156, add_157);  add_156 = add_157 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_34: "f32[1, 320, 8, 8]" = torch.ops.aten.convolution.default(div_32, arg273_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_32 = arg273_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_248: "f32[320, 1]" = torch.ops.aten.unsqueeze.default(arg274_1, -1);  arg274_1 = None
        unsqueeze_249: "f32[320, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_248, -1);  unsqueeze_248 = None
        sub_52: "f32[1, 320, 8, 8]" = torch.ops.aten.sub.Tensor(convolution_34, unsqueeze_249);  convolution_34 = unsqueeze_249 = None
        add_158: "f32[320]" = torch.ops.aten.add.Tensor(arg275_1, 1e-05);  arg275_1 = None
        rsqrt_52: "f32[320]" = torch.ops.aten.rsqrt.default(add_158);  add_158 = None
        unsqueeze_250: "f32[320, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_52, -1);  rsqrt_52 = None
        unsqueeze_251: "f32[320, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_250, -1);  unsqueeze_250 = None
        mul_104: "f32[1, 320, 8, 8]" = torch.ops.aten.mul.Tensor(sub_52, unsqueeze_251);  sub_52 = unsqueeze_251 = None
        unsqueeze_252: "f32[320, 1]" = torch.ops.aten.unsqueeze.default(arg276_1, -1);  arg276_1 = None
        unsqueeze_253: "f32[320, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_252, -1);  unsqueeze_252 = None
        mul_105: "f32[1, 320, 8, 8]" = torch.ops.aten.mul.Tensor(mul_104, unsqueeze_253);  mul_104 = unsqueeze_253 = None
        unsqueeze_254: "f32[320, 1]" = torch.ops.aten.unsqueeze.default(arg277_1, -1);  arg277_1 = None
        unsqueeze_255: "f32[320, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_254, -1);  unsqueeze_254 = None
        add_159: "f32[1, 320, 8, 8]" = torch.ops.aten.add.Tensor(mul_105, unsqueeze_255);  mul_105 = unsqueeze_255 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        neg_33: "f32[1, 320, 8, 8]" = torch.ops.aten.neg.default(add_159)
        exp_33: "f32[1, 320, 8, 8]" = torch.ops.aten.exp.default(neg_33);  neg_33 = None
        add_160: "f32[1, 320, 8, 8]" = torch.ops.aten.add.Tensor(exp_33, 1);  exp_33 = None
        div_33: "f32[1, 320, 8, 8]" = torch.ops.aten.div.Tensor(add_159, add_160);  add_159 = add_160 = None

        # File: /workspace/work/survey/deps/timm/layers/adaptive_avgmax_pool.py:172 in forward, code: x = self.pool(x)
        mean: "f32[1, 320, 1, 1]" = torch.ops.aten.mean.dim(div_33, [-1, -2], True);  div_33 = None

        # File: /workspace/work/survey/deps/timm/layers/adaptive_avgmax_pool.py:173 in forward, code: x = self.flatten(x)
        view_108: "f32[1, 320]" = torch.ops.aten.reshape.default(mean, [1, 320]);  mean = None

        # File: /workspace/work/survey/deps/timm/layers/classifier.py:167 in forward, code: x = self.fc(x)
        permute_66: "f32[320, 1000]" = torch.ops.aten.permute.default(arg278_1, [1, 0]);  arg278_1 = None
        addmm_36: "f32[1, 1000]" = torch.ops.aten.addmm.default(arg279_1, view_108, permute_66);  arg279_1 = view_108 = permute_66 = None
        return (addmm_36,)

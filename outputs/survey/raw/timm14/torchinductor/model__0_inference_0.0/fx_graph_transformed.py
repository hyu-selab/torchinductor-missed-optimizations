class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[16, 3, 3, 3]", arg1_1: "f32[1, 3, 256, 256]", arg2_1: "f32[16]", arg3_1: "f32[16]", arg4_1: "f32[16]", arg5_1: "f32[16]", arg6_1: "f32[32, 16, 1, 1]", arg7_1: "f32[32]", arg8_1: "f32[32]", arg9_1: "f32[32]", arg10_1: "f32[32]", arg11_1: "f32[32, 1, 3, 3]", arg12_1: "f32[32]", arg13_1: "f32[32]", arg14_1: "f32[32]", arg15_1: "f32[32]", arg16_1: "f32[32, 32, 1, 1]", arg17_1: "f32[32]", arg18_1: "f32[32]", arg19_1: "f32[32]", arg20_1: "f32[32]", arg21_1: "f32[64, 32, 1, 1]", arg22_1: "f32[64]", arg23_1: "f32[64]", arg24_1: "f32[64]", arg25_1: "f32[64]", arg26_1: "f32[64, 1, 3, 3]", arg27_1: "f32[64]", arg28_1: "f32[64]", arg29_1: "f32[64]", arg30_1: "f32[64]", arg31_1: "f32[64, 64, 1, 1]", arg32_1: "f32[64]", arg33_1: "f32[64]", arg34_1: "f32[64]", arg35_1: "f32[64]", arg36_1: "f32[128, 64, 1, 1]", arg37_1: "f32[128]", arg38_1: "f32[128]", arg39_1: "f32[128]", arg40_1: "f32[128]", arg41_1: "f32[128, 1, 3, 3]", arg42_1: "f32[128]", arg43_1: "f32[128]", arg44_1: "f32[128]", arg45_1: "f32[128]", arg46_1: "f32[64, 128, 1, 1]", arg47_1: "f32[64]", arg48_1: "f32[64]", arg49_1: "f32[64]", arg50_1: "f32[64]", arg51_1: "f32[128, 64, 1, 1]", arg52_1: "f32[128]", arg53_1: "f32[128]", arg54_1: "f32[128]", arg55_1: "f32[128]", arg56_1: "f32[128, 1, 3, 3]", arg57_1: "f32[128]", arg58_1: "f32[128]", arg59_1: "f32[128]", arg60_1: "f32[128]", arg61_1: "f32[128, 128, 1, 1]", arg62_1: "f32[128]", arg63_1: "f32[128]", arg64_1: "f32[128]", arg65_1: "f32[128]", arg66_1: "f32[128, 1, 3, 3]", arg67_1: "f32[128]", arg68_1: "f32[128]", arg69_1: "f32[128]", arg70_1: "f32[128]", arg71_1: "f32[64, 128, 1, 1]", arg72_1: "f32[64]", arg73_1: "f32[64]", arg74_1: "f32[129, 64, 1, 1]", arg75_1: "f32[129]", arg76_1: "f32[64, 64, 1, 1]", arg77_1: "f32[64]", arg78_1: "f32[64]", arg79_1: "f32[64]", arg80_1: "f32[128, 64, 1, 1]", arg81_1: "f32[128]", arg82_1: "f32[64, 128, 1, 1]", arg83_1: "f32[64]", arg84_1: "f32[64]", arg85_1: "f32[64]", arg86_1: "f32[129, 64, 1, 1]", arg87_1: "f32[129]", arg88_1: "f32[64, 64, 1, 1]", arg89_1: "f32[64]", arg90_1: "f32[64]", arg91_1: "f32[64]", arg92_1: "f32[128, 64, 1, 1]", arg93_1: "f32[128]", arg94_1: "f32[64, 128, 1, 1]", arg95_1: "f32[64]", arg96_1: "f32[64]", arg97_1: "f32[64]", arg98_1: "f32[128, 64, 1, 1]", arg99_1: "f32[128]", arg100_1: "f32[128]", arg101_1: "f32[128]", arg102_1: "f32[128]", arg103_1: "f32[256, 128, 1, 1]", arg104_1: "f32[256]", arg105_1: "f32[256]", arg106_1: "f32[256]", arg107_1: "f32[256]", arg108_1: "f32[256, 1, 3, 3]", arg109_1: "f32[256]", arg110_1: "f32[256]", arg111_1: "f32[256]", arg112_1: "f32[256]", arg113_1: "f32[192, 256, 1, 1]", arg114_1: "f32[192]", arg115_1: "f32[192]", arg116_1: "f32[192]", arg117_1: "f32[192]", arg118_1: "f32[192, 1, 3, 3]", arg119_1: "f32[192]", arg120_1: "f32[192]", arg121_1: "f32[192]", arg122_1: "f32[192]", arg123_1: "f32[96, 192, 1, 1]", arg124_1: "f32[96]", arg125_1: "f32[96]", arg126_1: "f32[193, 96, 1, 1]", arg127_1: "f32[193]", arg128_1: "f32[96, 96, 1, 1]", arg129_1: "f32[96]", arg130_1: "f32[96]", arg131_1: "f32[96]", arg132_1: "f32[192, 96, 1, 1]", arg133_1: "f32[192]", arg134_1: "f32[96, 192, 1, 1]", arg135_1: "f32[96]", arg136_1: "f32[96]", arg137_1: "f32[96]", arg138_1: "f32[193, 96, 1, 1]", arg139_1: "f32[193]", arg140_1: "f32[96, 96, 1, 1]", arg141_1: "f32[96]", arg142_1: "f32[96]", arg143_1: "f32[96]", arg144_1: "f32[192, 96, 1, 1]", arg145_1: "f32[192]", arg146_1: "f32[96, 192, 1, 1]", arg147_1: "f32[96]", arg148_1: "f32[96]", arg149_1: "f32[96]", arg150_1: "f32[193, 96, 1, 1]", arg151_1: "f32[193]", arg152_1: "f32[96, 96, 1, 1]", arg153_1: "f32[96]", arg154_1: "f32[96]", arg155_1: "f32[96]", arg156_1: "f32[192, 96, 1, 1]", arg157_1: "f32[192]", arg158_1: "f32[96, 192, 1, 1]", arg159_1: "f32[96]", arg160_1: "f32[96]", arg161_1: "f32[96]", arg162_1: "f32[193, 96, 1, 1]", arg163_1: "f32[193]", arg164_1: "f32[96, 96, 1, 1]", arg165_1: "f32[96]", arg166_1: "f32[96]", arg167_1: "f32[96]", arg168_1: "f32[192, 96, 1, 1]", arg169_1: "f32[192]", arg170_1: "f32[96, 192, 1, 1]", arg171_1: "f32[96]", arg172_1: "f32[96]", arg173_1: "f32[96]", arg174_1: "f32[192, 96, 1, 1]", arg175_1: "f32[192]", arg176_1: "f32[192]", arg177_1: "f32[192]", arg178_1: "f32[192]", arg179_1: "f32[384, 192, 1, 1]", arg180_1: "f32[384]", arg181_1: "f32[384]", arg182_1: "f32[384]", arg183_1: "f32[384]", arg184_1: "f32[384, 1, 3, 3]", arg185_1: "f32[384]", arg186_1: "f32[384]", arg187_1: "f32[384]", arg188_1: "f32[384]", arg189_1: "f32[256, 384, 1, 1]", arg190_1: "f32[256]", arg191_1: "f32[256]", arg192_1: "f32[256]", arg193_1: "f32[256]", arg194_1: "f32[256, 1, 3, 3]", arg195_1: "f32[256]", arg196_1: "f32[256]", arg197_1: "f32[256]", arg198_1: "f32[256]", arg199_1: "f32[128, 256, 1, 1]", arg200_1: "f32[128]", arg201_1: "f32[128]", arg202_1: "f32[257, 128, 1, 1]", arg203_1: "f32[257]", arg204_1: "f32[128, 128, 1, 1]", arg205_1: "f32[128]", arg206_1: "f32[128]", arg207_1: "f32[128]", arg208_1: "f32[256, 128, 1, 1]", arg209_1: "f32[256]", arg210_1: "f32[128, 256, 1, 1]", arg211_1: "f32[128]", arg212_1: "f32[128]", arg213_1: "f32[128]", arg214_1: "f32[257, 128, 1, 1]", arg215_1: "f32[257]", arg216_1: "f32[128, 128, 1, 1]", arg217_1: "f32[128]", arg218_1: "f32[128]", arg219_1: "f32[128]", arg220_1: "f32[256, 128, 1, 1]", arg221_1: "f32[256]", arg222_1: "f32[128, 256, 1, 1]", arg223_1: "f32[128]", arg224_1: "f32[128]", arg225_1: "f32[128]", arg226_1: "f32[257, 128, 1, 1]", arg227_1: "f32[257]", arg228_1: "f32[128, 128, 1, 1]", arg229_1: "f32[128]", arg230_1: "f32[128]", arg231_1: "f32[128]", arg232_1: "f32[256, 128, 1, 1]", arg233_1: "f32[256]", arg234_1: "f32[128, 256, 1, 1]", arg235_1: "f32[128]", arg236_1: "f32[128]", arg237_1: "f32[128]", arg238_1: "f32[256, 128, 1, 1]", arg239_1: "f32[256]", arg240_1: "f32[256]", arg241_1: "f32[256]", arg242_1: "f32[256]", arg243_1: "f32[1000, 256]", arg244_1: "f32[1000]"):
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
        convolution_1: "f32[1, 32, 128, 128]" = torch.ops.aten.convolution.default(div, arg6_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div = arg6_1 = None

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
        convolution_3: "f32[1, 32, 128, 128]" = torch.ops.aten.convolution.default(div_2, arg16_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_2 = arg16_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_24: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg17_1, -1);  arg17_1 = None
        unsqueeze_25: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_24, -1);  unsqueeze_24 = None
        sub_3: "f32[1, 32, 128, 128]" = torch.ops.aten.sub.Tensor(convolution_3, unsqueeze_25);  convolution_3 = unsqueeze_25 = None
        add_9: "f32[32]" = torch.ops.aten.add.Tensor(arg18_1, 1e-05);  arg18_1 = None
        rsqrt_3: "f32[32]" = torch.ops.aten.rsqrt.default(add_9);  add_9 = None
        unsqueeze_26: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_3, -1);  rsqrt_3 = None
        unsqueeze_27: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_26, -1);  unsqueeze_26 = None
        mul_6: "f32[1, 32, 128, 128]" = torch.ops.aten.mul.Tensor(sub_3, unsqueeze_27);  sub_3 = unsqueeze_27 = None
        unsqueeze_28: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg19_1, -1);  arg19_1 = None
        unsqueeze_29: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_28, -1);  unsqueeze_28 = None
        mul_7: "f32[1, 32, 128, 128]" = torch.ops.aten.mul.Tensor(mul_6, unsqueeze_29);  mul_6 = unsqueeze_29 = None
        unsqueeze_30: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg20_1, -1);  arg20_1 = None
        unsqueeze_31: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_30, -1);  unsqueeze_30 = None
        add_10: "f32[1, 32, 128, 128]" = torch.ops.aten.add.Tensor(mul_7, unsqueeze_31);  mul_7 = unsqueeze_31 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_4: "f32[1, 64, 128, 128]" = torch.ops.aten.convolution.default(add_10, arg21_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_10 = arg21_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_32: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg22_1, -1);  arg22_1 = None
        unsqueeze_33: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_32, -1);  unsqueeze_32 = None
        sub_4: "f32[1, 64, 128, 128]" = torch.ops.aten.sub.Tensor(convolution_4, unsqueeze_33);  convolution_4 = unsqueeze_33 = None
        add_11: "f32[64]" = torch.ops.aten.add.Tensor(arg23_1, 1e-05);  arg23_1 = None
        rsqrt_4: "f32[64]" = torch.ops.aten.rsqrt.default(add_11);  add_11 = None
        unsqueeze_34: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_4, -1);  rsqrt_4 = None
        unsqueeze_35: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_34, -1);  unsqueeze_34 = None
        mul_8: "f32[1, 64, 128, 128]" = torch.ops.aten.mul.Tensor(sub_4, unsqueeze_35);  sub_4 = unsqueeze_35 = None
        unsqueeze_36: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg24_1, -1);  arg24_1 = None
        unsqueeze_37: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_36, -1);  unsqueeze_36 = None
        mul_9: "f32[1, 64, 128, 128]" = torch.ops.aten.mul.Tensor(mul_8, unsqueeze_37);  mul_8 = unsqueeze_37 = None
        unsqueeze_38: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg25_1, -1);  arg25_1 = None
        unsqueeze_39: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_38, -1);  unsqueeze_38 = None
        add_12: "f32[1, 64, 128, 128]" = torch.ops.aten.add.Tensor(mul_9, unsqueeze_39);  mul_9 = unsqueeze_39 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        neg_3: "f32[1, 64, 128, 128]" = torch.ops.aten.neg.default(add_12)
        exp_3: "f32[1, 64, 128, 128]" = torch.ops.aten.exp.default(neg_3);  neg_3 = None
        add_13: "f32[1, 64, 128, 128]" = torch.ops.aten.add.Tensor(exp_3, 1);  exp_3 = None
        div_3: "f32[1, 64, 128, 128]" = torch.ops.aten.div.Tensor(add_12, add_13);  add_12 = add_13 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_5: "f32[1, 64, 64, 64]" = torch.ops.aten.convolution.default(div_3, arg26_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 64);  div_3 = arg26_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_40: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg27_1, -1);  arg27_1 = None
        unsqueeze_41: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_40, -1);  unsqueeze_40 = None
        sub_5: "f32[1, 64, 64, 64]" = torch.ops.aten.sub.Tensor(convolution_5, unsqueeze_41);  convolution_5 = unsqueeze_41 = None
        add_14: "f32[64]" = torch.ops.aten.add.Tensor(arg28_1, 1e-05);  arg28_1 = None
        rsqrt_5: "f32[64]" = torch.ops.aten.rsqrt.default(add_14);  add_14 = None
        unsqueeze_42: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_5, -1);  rsqrt_5 = None
        unsqueeze_43: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_42, -1);  unsqueeze_42 = None
        mul_10: "f32[1, 64, 64, 64]" = torch.ops.aten.mul.Tensor(sub_5, unsqueeze_43);  sub_5 = unsqueeze_43 = None
        unsqueeze_44: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg29_1, -1);  arg29_1 = None
        unsqueeze_45: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_44, -1);  unsqueeze_44 = None
        mul_11: "f32[1, 64, 64, 64]" = torch.ops.aten.mul.Tensor(mul_10, unsqueeze_45);  mul_10 = unsqueeze_45 = None
        unsqueeze_46: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg30_1, -1);  arg30_1 = None
        unsqueeze_47: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_46, -1);  unsqueeze_46 = None
        add_15: "f32[1, 64, 64, 64]" = torch.ops.aten.add.Tensor(mul_11, unsqueeze_47);  mul_11 = unsqueeze_47 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        neg_4: "f32[1, 64, 64, 64]" = torch.ops.aten.neg.default(add_15)
        exp_4: "f32[1, 64, 64, 64]" = torch.ops.aten.exp.default(neg_4);  neg_4 = None
        add_16: "f32[1, 64, 64, 64]" = torch.ops.aten.add.Tensor(exp_4, 1);  exp_4 = None
        div_4: "f32[1, 64, 64, 64]" = torch.ops.aten.div.Tensor(add_15, add_16);  add_15 = add_16 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_6: "f32[1, 64, 64, 64]" = torch.ops.aten.convolution.default(div_4, arg31_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_4 = arg31_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_48: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg32_1, -1);  arg32_1 = None
        unsqueeze_49: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_48, -1);  unsqueeze_48 = None
        sub_6: "f32[1, 64, 64, 64]" = torch.ops.aten.sub.Tensor(convolution_6, unsqueeze_49);  convolution_6 = unsqueeze_49 = None
        add_17: "f32[64]" = torch.ops.aten.add.Tensor(arg33_1, 1e-05);  arg33_1 = None
        rsqrt_6: "f32[64]" = torch.ops.aten.rsqrt.default(add_17);  add_17 = None
        unsqueeze_50: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_6, -1);  rsqrt_6 = None
        unsqueeze_51: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_50, -1);  unsqueeze_50 = None
        mul_12: "f32[1, 64, 64, 64]" = torch.ops.aten.mul.Tensor(sub_6, unsqueeze_51);  sub_6 = unsqueeze_51 = None
        unsqueeze_52: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg34_1, -1);  arg34_1 = None
        unsqueeze_53: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_52, -1);  unsqueeze_52 = None
        mul_13: "f32[1, 64, 64, 64]" = torch.ops.aten.mul.Tensor(mul_12, unsqueeze_53);  mul_12 = unsqueeze_53 = None
        unsqueeze_54: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg35_1, -1);  arg35_1 = None
        unsqueeze_55: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_54, -1);  unsqueeze_54 = None
        add_18: "f32[1, 64, 64, 64]" = torch.ops.aten.add.Tensor(mul_13, unsqueeze_55);  mul_13 = unsqueeze_55 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_7: "f32[1, 128, 64, 64]" = torch.ops.aten.convolution.default(add_18, arg36_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg36_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_56: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg37_1, -1);  arg37_1 = None
        unsqueeze_57: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_56, -1);  unsqueeze_56 = None
        sub_7: "f32[1, 128, 64, 64]" = torch.ops.aten.sub.Tensor(convolution_7, unsqueeze_57);  convolution_7 = unsqueeze_57 = None
        add_19: "f32[128]" = torch.ops.aten.add.Tensor(arg38_1, 1e-05);  arg38_1 = None
        rsqrt_7: "f32[128]" = torch.ops.aten.rsqrt.default(add_19);  add_19 = None
        unsqueeze_58: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_7, -1);  rsqrt_7 = None
        unsqueeze_59: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_58, -1);  unsqueeze_58 = None
        mul_14: "f32[1, 128, 64, 64]" = torch.ops.aten.mul.Tensor(sub_7, unsqueeze_59);  sub_7 = unsqueeze_59 = None
        unsqueeze_60: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg39_1, -1);  arg39_1 = None
        unsqueeze_61: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_60, -1);  unsqueeze_60 = None
        mul_15: "f32[1, 128, 64, 64]" = torch.ops.aten.mul.Tensor(mul_14, unsqueeze_61);  mul_14 = unsqueeze_61 = None
        unsqueeze_62: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg40_1, -1);  arg40_1 = None
        unsqueeze_63: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_62, -1);  unsqueeze_62 = None
        add_20: "f32[1, 128, 64, 64]" = torch.ops.aten.add.Tensor(mul_15, unsqueeze_63);  mul_15 = unsqueeze_63 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        neg_5: "f32[1, 128, 64, 64]" = torch.ops.aten.neg.default(add_20)
        exp_5: "f32[1, 128, 64, 64]" = torch.ops.aten.exp.default(neg_5);  neg_5 = None
        add_21: "f32[1, 128, 64, 64]" = torch.ops.aten.add.Tensor(exp_5, 1);  exp_5 = None
        div_5: "f32[1, 128, 64, 64]" = torch.ops.aten.div.Tensor(add_20, add_21);  add_20 = add_21 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_8: "f32[1, 128, 64, 64]" = torch.ops.aten.convolution.default(div_5, arg41_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 128);  div_5 = arg41_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_64: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg42_1, -1);  arg42_1 = None
        unsqueeze_65: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_64, -1);  unsqueeze_64 = None
        sub_8: "f32[1, 128, 64, 64]" = torch.ops.aten.sub.Tensor(convolution_8, unsqueeze_65);  convolution_8 = unsqueeze_65 = None
        add_22: "f32[128]" = torch.ops.aten.add.Tensor(arg43_1, 1e-05);  arg43_1 = None
        rsqrt_8: "f32[128]" = torch.ops.aten.rsqrt.default(add_22);  add_22 = None
        unsqueeze_66: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_8, -1);  rsqrt_8 = None
        unsqueeze_67: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_66, -1);  unsqueeze_66 = None
        mul_16: "f32[1, 128, 64, 64]" = torch.ops.aten.mul.Tensor(sub_8, unsqueeze_67);  sub_8 = unsqueeze_67 = None
        unsqueeze_68: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg44_1, -1);  arg44_1 = None
        unsqueeze_69: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_68, -1);  unsqueeze_68 = None
        mul_17: "f32[1, 128, 64, 64]" = torch.ops.aten.mul.Tensor(mul_16, unsqueeze_69);  mul_16 = unsqueeze_69 = None
        unsqueeze_70: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg45_1, -1);  arg45_1 = None
        unsqueeze_71: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_70, -1);  unsqueeze_70 = None
        add_23: "f32[1, 128, 64, 64]" = torch.ops.aten.add.Tensor(mul_17, unsqueeze_71);  mul_17 = unsqueeze_71 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        neg_6: "f32[1, 128, 64, 64]" = torch.ops.aten.neg.default(add_23)
        exp_6: "f32[1, 128, 64, 64]" = torch.ops.aten.exp.default(neg_6);  neg_6 = None
        add_24: "f32[1, 128, 64, 64]" = torch.ops.aten.add.Tensor(exp_6, 1);  exp_6 = None
        div_6: "f32[1, 128, 64, 64]" = torch.ops.aten.div.Tensor(add_23, add_24);  add_23 = add_24 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_9: "f32[1, 64, 64, 64]" = torch.ops.aten.convolution.default(div_6, arg46_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_6 = arg46_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_72: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg47_1, -1);  arg47_1 = None
        unsqueeze_73: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_72, -1);  unsqueeze_72 = None
        sub_9: "f32[1, 64, 64, 64]" = torch.ops.aten.sub.Tensor(convolution_9, unsqueeze_73);  convolution_9 = unsqueeze_73 = None
        add_25: "f32[64]" = torch.ops.aten.add.Tensor(arg48_1, 1e-05);  arg48_1 = None
        rsqrt_9: "f32[64]" = torch.ops.aten.rsqrt.default(add_25);  add_25 = None
        unsqueeze_74: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_9, -1);  rsqrt_9 = None
        unsqueeze_75: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_74, -1);  unsqueeze_74 = None
        mul_18: "f32[1, 64, 64, 64]" = torch.ops.aten.mul.Tensor(sub_9, unsqueeze_75);  sub_9 = unsqueeze_75 = None
        unsqueeze_76: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg49_1, -1);  arg49_1 = None
        unsqueeze_77: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_76, -1);  unsqueeze_76 = None
        mul_19: "f32[1, 64, 64, 64]" = torch.ops.aten.mul.Tensor(mul_18, unsqueeze_77);  mul_18 = unsqueeze_77 = None
        unsqueeze_78: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg50_1, -1);  arg50_1 = None
        unsqueeze_79: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_78, -1);  unsqueeze_78 = None
        add_26: "f32[1, 64, 64, 64]" = torch.ops.aten.add.Tensor(mul_19, unsqueeze_79);  mul_19 = unsqueeze_79 = None

        # File: /workspace/work/survey/deps/timm/models/byobnet.py:509 in forward, code: x = x + self.shortcut(shortcut)
        add_27: "f32[1, 64, 64, 64]" = torch.ops.aten.add.Tensor(add_26, add_18);  add_26 = add_18 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_10: "f32[1, 128, 64, 64]" = torch.ops.aten.convolution.default(add_27, arg51_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_27 = arg51_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_80: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg52_1, -1);  arg52_1 = None
        unsqueeze_81: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_80, -1);  unsqueeze_80 = None
        sub_10: "f32[1, 128, 64, 64]" = torch.ops.aten.sub.Tensor(convolution_10, unsqueeze_81);  convolution_10 = unsqueeze_81 = None
        add_28: "f32[128]" = torch.ops.aten.add.Tensor(arg53_1, 1e-05);  arg53_1 = None
        rsqrt_10: "f32[128]" = torch.ops.aten.rsqrt.default(add_28);  add_28 = None
        unsqueeze_82: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_10, -1);  rsqrt_10 = None
        unsqueeze_83: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_82, -1);  unsqueeze_82 = None
        mul_20: "f32[1, 128, 64, 64]" = torch.ops.aten.mul.Tensor(sub_10, unsqueeze_83);  sub_10 = unsqueeze_83 = None
        unsqueeze_84: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg54_1, -1);  arg54_1 = None
        unsqueeze_85: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_84, -1);  unsqueeze_84 = None
        mul_21: "f32[1, 128, 64, 64]" = torch.ops.aten.mul.Tensor(mul_20, unsqueeze_85);  mul_20 = unsqueeze_85 = None
        unsqueeze_86: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg55_1, -1);  arg55_1 = None
        unsqueeze_87: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_86, -1);  unsqueeze_86 = None
        add_29: "f32[1, 128, 64, 64]" = torch.ops.aten.add.Tensor(mul_21, unsqueeze_87);  mul_21 = unsqueeze_87 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        neg_7: "f32[1, 128, 64, 64]" = torch.ops.aten.neg.default(add_29)
        exp_7: "f32[1, 128, 64, 64]" = torch.ops.aten.exp.default(neg_7);  neg_7 = None
        add_30: "f32[1, 128, 64, 64]" = torch.ops.aten.add.Tensor(exp_7, 1);  exp_7 = None
        div_7: "f32[1, 128, 64, 64]" = torch.ops.aten.div.Tensor(add_29, add_30);  add_29 = add_30 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_11: "f32[1, 128, 32, 32]" = torch.ops.aten.convolution.default(div_7, arg56_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 128);  div_7 = arg56_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_88: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg57_1, -1);  arg57_1 = None
        unsqueeze_89: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_88, -1);  unsqueeze_88 = None
        sub_11: "f32[1, 128, 32, 32]" = torch.ops.aten.sub.Tensor(convolution_11, unsqueeze_89);  convolution_11 = unsqueeze_89 = None
        add_31: "f32[128]" = torch.ops.aten.add.Tensor(arg58_1, 1e-05);  arg58_1 = None
        rsqrt_11: "f32[128]" = torch.ops.aten.rsqrt.default(add_31);  add_31 = None
        unsqueeze_90: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_11, -1);  rsqrt_11 = None
        unsqueeze_91: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_90, -1);  unsqueeze_90 = None
        mul_22: "f32[1, 128, 32, 32]" = torch.ops.aten.mul.Tensor(sub_11, unsqueeze_91);  sub_11 = unsqueeze_91 = None
        unsqueeze_92: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg59_1, -1);  arg59_1 = None
        unsqueeze_93: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_92, -1);  unsqueeze_92 = None
        mul_23: "f32[1, 128, 32, 32]" = torch.ops.aten.mul.Tensor(mul_22, unsqueeze_93);  mul_22 = unsqueeze_93 = None
        unsqueeze_94: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg60_1, -1);  arg60_1 = None
        unsqueeze_95: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_94, -1);  unsqueeze_94 = None
        add_32: "f32[1, 128, 32, 32]" = torch.ops.aten.add.Tensor(mul_23, unsqueeze_95);  mul_23 = unsqueeze_95 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        neg_8: "f32[1, 128, 32, 32]" = torch.ops.aten.neg.default(add_32)
        exp_8: "f32[1, 128, 32, 32]" = torch.ops.aten.exp.default(neg_8);  neg_8 = None
        add_33: "f32[1, 128, 32, 32]" = torch.ops.aten.add.Tensor(exp_8, 1);  exp_8 = None
        div_8: "f32[1, 128, 32, 32]" = torch.ops.aten.div.Tensor(add_32, add_33);  add_32 = add_33 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_12: "f32[1, 128, 32, 32]" = torch.ops.aten.convolution.default(div_8, arg61_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_8 = arg61_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_96: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg62_1, -1);  arg62_1 = None
        unsqueeze_97: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_96, -1);  unsqueeze_96 = None
        sub_12: "f32[1, 128, 32, 32]" = torch.ops.aten.sub.Tensor(convolution_12, unsqueeze_97);  convolution_12 = unsqueeze_97 = None
        add_34: "f32[128]" = torch.ops.aten.add.Tensor(arg63_1, 1e-05);  arg63_1 = None
        rsqrt_12: "f32[128]" = torch.ops.aten.rsqrt.default(add_34);  add_34 = None
        unsqueeze_98: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_12, -1);  rsqrt_12 = None
        unsqueeze_99: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_98, -1);  unsqueeze_98 = None
        mul_24: "f32[1, 128, 32, 32]" = torch.ops.aten.mul.Tensor(sub_12, unsqueeze_99);  sub_12 = unsqueeze_99 = None
        unsqueeze_100: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg64_1, -1);  arg64_1 = None
        unsqueeze_101: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_100, -1);  unsqueeze_100 = None
        mul_25: "f32[1, 128, 32, 32]" = torch.ops.aten.mul.Tensor(mul_24, unsqueeze_101);  mul_24 = unsqueeze_101 = None
        unsqueeze_102: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg65_1, -1);  arg65_1 = None
        unsqueeze_103: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_102, -1);  unsqueeze_102 = None
        add_35: "f32[1, 128, 32, 32]" = torch.ops.aten.add.Tensor(mul_25, unsqueeze_103);  mul_25 = unsqueeze_103 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_13: "f32[1, 128, 32, 32]" = torch.ops.aten.convolution.default(add_35, arg66_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 128);  add_35 = arg66_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_104: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg67_1, -1);  arg67_1 = None
        unsqueeze_105: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_104, -1);  unsqueeze_104 = None
        sub_13: "f32[1, 128, 32, 32]" = torch.ops.aten.sub.Tensor(convolution_13, unsqueeze_105);  convolution_13 = unsqueeze_105 = None
        add_36: "f32[128]" = torch.ops.aten.add.Tensor(arg68_1, 1e-05);  arg68_1 = None
        rsqrt_13: "f32[128]" = torch.ops.aten.rsqrt.default(add_36);  add_36 = None
        unsqueeze_106: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_13, -1);  rsqrt_13 = None
        unsqueeze_107: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_106, -1);  unsqueeze_106 = None
        mul_26: "f32[1, 128, 32, 32]" = torch.ops.aten.mul.Tensor(sub_13, unsqueeze_107);  sub_13 = unsqueeze_107 = None
        unsqueeze_108: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg69_1, -1);  arg69_1 = None
        unsqueeze_109: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_108, -1);  unsqueeze_108 = None
        mul_27: "f32[1, 128, 32, 32]" = torch.ops.aten.mul.Tensor(mul_26, unsqueeze_109);  mul_26 = unsqueeze_109 = None
        unsqueeze_110: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg70_1, -1);  arg70_1 = None
        unsqueeze_111: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_110, -1);  unsqueeze_110 = None
        add_37: "f32[1, 128, 32, 32]" = torch.ops.aten.add.Tensor(mul_27, unsqueeze_111);  mul_27 = unsqueeze_111 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        neg_9: "f32[1, 128, 32, 32]" = torch.ops.aten.neg.default(add_37)
        exp_9: "f32[1, 128, 32, 32]" = torch.ops.aten.exp.default(neg_9);  neg_9 = None
        add_38: "f32[1, 128, 32, 32]" = torch.ops.aten.add.Tensor(exp_9, 1);  exp_9 = None
        div_9: "f32[1, 128, 32, 32]" = torch.ops.aten.div.Tensor(add_37, add_38);  add_37 = add_38 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:544 in forward, code: x = self.conv_1x1(x)
        convolution_14: "f32[1, 64, 32, 32]" = torch.ops.aten.convolution.default(div_9, arg71_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_9 = arg71_1 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:551 in forward, code: x = x.reshape(B, C, num_patch_h, patch_h, num_patch_w, patch_w).permute(0, 1, 3, 5, 2, 4)
        view: "f32[1, 64, 16, 2, 16, 2]" = torch.ops.aten.reshape.default(convolution_14, [1, 64, 16, 2, 16, 2]);  convolution_14 = None
        permute: "f32[1, 64, 2, 2, 16, 16]" = torch.ops.aten.permute.default(view, [0, 1, 3, 5, 2, 4]);  view = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:552 in forward, code: x = x.reshape(B, C, -1, num_patches)
        clone: "f32[1, 64, 2, 2, 16, 16]" = torch.ops.aten.clone.default(permute, memory_format = torch.contiguous_format);  permute = None
        view_1: "f32[1, 64, 4, 256]" = torch.ops.aten.reshape.default(clone, [1, 64, 4, 256]);  clone = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:67 in forward, code: return F.group_norm(x, self.num_groups, self.weight, self.bias, self.eps)
        view_2: "f32[1, 1, 64, 1024]" = torch.ops.aten.reshape.default(view_1, [1, 1, 64, 1024])
        var_mean = torch.ops.aten.var_mean.correction(view_2, [2, 3], correction = 0, keepdim = True)
        getitem: "f32[1, 1, 1, 1]" = var_mean[0]
        getitem_1: "f32[1, 1, 1, 1]" = var_mean[1];  var_mean = None
        sub_14: "f32[1, 1, 64, 1024]" = torch.ops.aten.sub.Tensor(view_2, getitem_1);  view_2 = getitem_1 = None
        add_39: "f32[1, 1, 1, 1]" = torch.ops.aten.add.Tensor(getitem, 1e-05);  getitem = None
        rsqrt_14: "f32[1, 1, 1, 1]" = torch.ops.aten.rsqrt.default(add_39);  add_39 = None
        mul_28: "f32[1, 1, 64, 1024]" = torch.ops.aten.mul.Tensor(sub_14, rsqrt_14);  sub_14 = rsqrt_14 = None
        view_3: "f32[1, 64, 4, 256]" = torch.ops.aten.reshape.default(mul_28, [1, 64, 4, 256]);  mul_28 = None
        unsqueeze_112: "f32[1, 64]" = torch.ops.aten.unsqueeze.default(arg72_1, 0);  arg72_1 = None
        unsqueeze_113: "f32[1, 64, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_112, 2);  unsqueeze_112 = None
        unsqueeze_114: "f32[1, 64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_113, 3);  unsqueeze_113 = None
        mul_29: "f32[1, 64, 4, 256]" = torch.ops.aten.mul.Tensor(view_3, unsqueeze_114);  view_3 = unsqueeze_114 = None
        unsqueeze_115: "f32[1, 64]" = torch.ops.aten.unsqueeze.default(arg73_1, 0);  arg73_1 = None
        unsqueeze_116: "f32[1, 64, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_115, 2);  unsqueeze_115 = None
        unsqueeze_117: "f32[1, 64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_116, 3);  unsqueeze_116 = None
        add_40: "f32[1, 64, 4, 256]" = torch.ops.aten.add.Tensor(mul_29, unsqueeze_117);  mul_29 = unsqueeze_117 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:333 in _forward_self_attn, code: qkv = self.qkv_proj(x)
        convolution_15: "f32[1, 129, 4, 256]" = torch.ops.aten.convolution.default(add_40, arg74_1, arg75_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_40 = arg74_1 = arg75_1 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:338 in _forward_self_attn, code: query, key, value = qkv.split([1, self.embed_dim, self.embed_dim], dim=1)
        split_with_sizes = torch.ops.aten.split_with_sizes.default(convolution_15, [1, 64, 64], 1);  convolution_15 = None
        getitem_2: "f32[1, 1, 4, 256]" = split_with_sizes[0]
        getitem_3: "f32[1, 64, 4, 256]" = split_with_sizes[1]
        getitem_4: "f32[1, 64, 4, 256]" = split_with_sizes[2];  split_with_sizes = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:350 in _forward_self_attn, code: out = F.relu(value) * context_vector.expand_as(value)
        relu: "f32[1, 64, 4, 256]" = torch.ops.aten.relu.default(getitem_4);  getitem_4 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_8 = torch.ops.prims.prepare_softmax_online.default(getitem_2, -1)

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:341 in _forward_self_attn, code: context_scores = F.softmax(query, dim=-1)
        getitem_85: "f32[1, 1, 4, 1]" = prepare_softmax_online_default_8[0]
        getitem_86: "f32[1, 1, 4, 1]" = prepare_softmax_online_default_8[1];  prepare_softmax_online_default_8 = None
        sub_tensor_8: "f32[1, 1, 4, 256]" = torch.ops.aten.sub.Tensor(getitem_2, getitem_85);  getitem_2 = getitem_85 = None
        exp_default_8: "f32[1, 1, 4, 256]" = torch.ops.aten.exp.default(sub_tensor_8);  sub_tensor_8 = None
        div_10: "f32[1, 1, 4, 256]" = torch.ops.aten.div.Tensor(exp_default_8, getitem_86);  exp_default_8 = getitem_86 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:346 in _forward_self_attn, code: context_vector = (key * context_scores).sum(dim=-1, keepdim=True)
        mul_30: "f32[1, 64, 4, 256]" = torch.ops.aten.mul.Tensor(getitem_3, div_10);  getitem_3 = div_10 = None
        sum_2: "f32[1, 64, 4, 1]" = torch.ops.aten.sum.dim_IntList(mul_30, [-1], True);  mul_30 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:350 in _forward_self_attn, code: out = F.relu(value) * context_vector.expand_as(value)
        expand: "f32[1, 64, 4, 256]" = torch.ops.aten.expand.default(sum_2, [1, 64, 4, 256]);  sum_2 = None
        mul_31: "f32[1, 64, 4, 256]" = torch.ops.aten.mul.Tensor(relu, expand);  relu = expand = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:351 in _forward_self_attn, code: out = self.out_proj(out)
        convolution_16: "f32[1, 64, 4, 256]" = torch.ops.aten.convolution.default(mul_31, arg76_1, arg77_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_31 = arg76_1 = arg77_1 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:454 in forward, code: x = x + self.drop_path1(self.attn(self.norm1(x)))
        add_41: "f32[1, 64, 4, 256]" = torch.ops.aten.add.Tensor(view_1, convolution_16);  view_1 = convolution_16 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:67 in forward, code: return F.group_norm(x, self.num_groups, self.weight, self.bias, self.eps)
        view_4: "f32[1, 1, 64, 1024]" = torch.ops.aten.reshape.default(add_41, [1, 1, 64, 1024])
        var_mean_1 = torch.ops.aten.var_mean.correction(view_4, [2, 3], correction = 0, keepdim = True)
        getitem_5: "f32[1, 1, 1, 1]" = var_mean_1[0]
        getitem_6: "f32[1, 1, 1, 1]" = var_mean_1[1];  var_mean_1 = None
        sub_16: "f32[1, 1, 64, 1024]" = torch.ops.aten.sub.Tensor(view_4, getitem_6);  view_4 = getitem_6 = None
        add_42: "f32[1, 1, 1, 1]" = torch.ops.aten.add.Tensor(getitem_5, 1e-05);  getitem_5 = None
        rsqrt_15: "f32[1, 1, 1, 1]" = torch.ops.aten.rsqrt.default(add_42);  add_42 = None
        mul_32: "f32[1, 1, 64, 1024]" = torch.ops.aten.mul.Tensor(sub_16, rsqrt_15);  sub_16 = rsqrt_15 = None
        view_5: "f32[1, 64, 4, 256]" = torch.ops.aten.reshape.default(mul_32, [1, 64, 4, 256]);  mul_32 = None
        unsqueeze_118: "f32[1, 64]" = torch.ops.aten.unsqueeze.default(arg78_1, 0);  arg78_1 = None
        unsqueeze_119: "f32[1, 64, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_118, 2);  unsqueeze_118 = None
        unsqueeze_120: "f32[1, 64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_119, 3);  unsqueeze_119 = None
        mul_33: "f32[1, 64, 4, 256]" = torch.ops.aten.mul.Tensor(view_5, unsqueeze_120);  view_5 = unsqueeze_120 = None
        unsqueeze_121: "f32[1, 64]" = torch.ops.aten.unsqueeze.default(arg79_1, 0);  arg79_1 = None
        unsqueeze_122: "f32[1, 64, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_121, 2);  unsqueeze_121 = None
        unsqueeze_123: "f32[1, 64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_122, 3);  unsqueeze_122 = None
        add_43: "f32[1, 64, 4, 256]" = torch.ops.aten.add.Tensor(mul_33, unsqueeze_123);  mul_33 = unsqueeze_123 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:243 in forward, code: x = self.fc1(x)
        convolution_17: "f32[1, 128, 4, 256]" = torch.ops.aten.convolution.default(add_43, arg80_1, arg81_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_43 = arg80_1 = arg81_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:245 in forward, code: x = self.act(x)
        neg_10: "f32[1, 128, 4, 256]" = torch.ops.aten.neg.default(convolution_17)
        exp_11: "f32[1, 128, 4, 256]" = torch.ops.aten.exp.default(neg_10);  neg_10 = None
        add_44: "f32[1, 128, 4, 256]" = torch.ops.aten.add.Tensor(exp_11, 1);  exp_11 = None
        div_11: "f32[1, 128, 4, 256]" = torch.ops.aten.div.Tensor(convolution_17, add_44);  convolution_17 = add_44 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:247 in forward, code: x = self.fc2(x)
        convolution_18: "f32[1, 64, 4, 256]" = torch.ops.aten.convolution.default(div_11, arg82_1, arg83_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_11 = arg82_1 = arg83_1 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:463 in forward, code: x = x + self.drop_path2(self.mlp(self.norm2(x)))
        add_45: "f32[1, 64, 4, 256]" = torch.ops.aten.add.Tensor(add_41, convolution_18);  add_41 = convolution_18 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:67 in forward, code: return F.group_norm(x, self.num_groups, self.weight, self.bias, self.eps)
        view_6: "f32[1, 1, 64, 1024]" = torch.ops.aten.reshape.default(add_45, [1, 1, 64, 1024])
        var_mean_2 = torch.ops.aten.var_mean.correction(view_6, [2, 3], correction = 0, keepdim = True)
        getitem_7: "f32[1, 1, 1, 1]" = var_mean_2[0]
        getitem_8: "f32[1, 1, 1, 1]" = var_mean_2[1];  var_mean_2 = None
        sub_17: "f32[1, 1, 64, 1024]" = torch.ops.aten.sub.Tensor(view_6, getitem_8);  view_6 = getitem_8 = None
        add_46: "f32[1, 1, 1, 1]" = torch.ops.aten.add.Tensor(getitem_7, 1e-05);  getitem_7 = None
        rsqrt_16: "f32[1, 1, 1, 1]" = torch.ops.aten.rsqrt.default(add_46);  add_46 = None
        mul_34: "f32[1, 1, 64, 1024]" = torch.ops.aten.mul.Tensor(sub_17, rsqrt_16);  sub_17 = rsqrt_16 = None
        view_7: "f32[1, 64, 4, 256]" = torch.ops.aten.reshape.default(mul_34, [1, 64, 4, 256]);  mul_34 = None
        unsqueeze_124: "f32[1, 64]" = torch.ops.aten.unsqueeze.default(arg84_1, 0);  arg84_1 = None
        unsqueeze_125: "f32[1, 64, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_124, 2);  unsqueeze_124 = None
        unsqueeze_126: "f32[1, 64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_125, 3);  unsqueeze_125 = None
        mul_35: "f32[1, 64, 4, 256]" = torch.ops.aten.mul.Tensor(view_7, unsqueeze_126);  view_7 = unsqueeze_126 = None
        unsqueeze_127: "f32[1, 64]" = torch.ops.aten.unsqueeze.default(arg85_1, 0);  arg85_1 = None
        unsqueeze_128: "f32[1, 64, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_127, 2);  unsqueeze_127 = None
        unsqueeze_129: "f32[1, 64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_128, 3);  unsqueeze_128 = None
        add_47: "f32[1, 64, 4, 256]" = torch.ops.aten.add.Tensor(mul_35, unsqueeze_129);  mul_35 = unsqueeze_129 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:333 in _forward_self_attn, code: qkv = self.qkv_proj(x)
        convolution_19: "f32[1, 129, 4, 256]" = torch.ops.aten.convolution.default(add_47, arg86_1, arg87_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_47 = arg86_1 = arg87_1 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:338 in _forward_self_attn, code: query, key, value = qkv.split([1, self.embed_dim, self.embed_dim], dim=1)
        split_with_sizes_1 = torch.ops.aten.split_with_sizes.default(convolution_19, [1, 64, 64], 1);  convolution_19 = None
        getitem_9: "f32[1, 1, 4, 256]" = split_with_sizes_1[0]
        getitem_10: "f32[1, 64, 4, 256]" = split_with_sizes_1[1]
        getitem_11: "f32[1, 64, 4, 256]" = split_with_sizes_1[2];  split_with_sizes_1 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:350 in _forward_self_attn, code: out = F.relu(value) * context_vector.expand_as(value)
        relu_1: "f32[1, 64, 4, 256]" = torch.ops.aten.relu.default(getitem_11);  getitem_11 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_7 = torch.ops.prims.prepare_softmax_online.default(getitem_9, -1)

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:341 in _forward_self_attn, code: context_scores = F.softmax(query, dim=-1)
        getitem_83: "f32[1, 1, 4, 1]" = prepare_softmax_online_default_7[0]
        getitem_84: "f32[1, 1, 4, 1]" = prepare_softmax_online_default_7[1];  prepare_softmax_online_default_7 = None
        sub_tensor_7: "f32[1, 1, 4, 256]" = torch.ops.aten.sub.Tensor(getitem_9, getitem_83);  getitem_9 = getitem_83 = None
        exp_default_7: "f32[1, 1, 4, 256]" = torch.ops.aten.exp.default(sub_tensor_7);  sub_tensor_7 = None
        div_12: "f32[1, 1, 4, 256]" = torch.ops.aten.div.Tensor(exp_default_7, getitem_84);  exp_default_7 = getitem_84 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:346 in _forward_self_attn, code: context_vector = (key * context_scores).sum(dim=-1, keepdim=True)
        mul_36: "f32[1, 64, 4, 256]" = torch.ops.aten.mul.Tensor(getitem_10, div_12);  getitem_10 = div_12 = None
        sum_4: "f32[1, 64, 4, 1]" = torch.ops.aten.sum.dim_IntList(mul_36, [-1], True);  mul_36 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:350 in _forward_self_attn, code: out = F.relu(value) * context_vector.expand_as(value)
        expand_1: "f32[1, 64, 4, 256]" = torch.ops.aten.expand.default(sum_4, [1, 64, 4, 256]);  sum_4 = None
        mul_37: "f32[1, 64, 4, 256]" = torch.ops.aten.mul.Tensor(relu_1, expand_1);  relu_1 = expand_1 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:351 in _forward_self_attn, code: out = self.out_proj(out)
        convolution_20: "f32[1, 64, 4, 256]" = torch.ops.aten.convolution.default(mul_37, arg88_1, arg89_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_37 = arg88_1 = arg89_1 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:454 in forward, code: x = x + self.drop_path1(self.attn(self.norm1(x)))
        add_48: "f32[1, 64, 4, 256]" = torch.ops.aten.add.Tensor(add_45, convolution_20);  add_45 = convolution_20 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:67 in forward, code: return F.group_norm(x, self.num_groups, self.weight, self.bias, self.eps)
        view_8: "f32[1, 1, 64, 1024]" = torch.ops.aten.reshape.default(add_48, [1, 1, 64, 1024])
        var_mean_3 = torch.ops.aten.var_mean.correction(view_8, [2, 3], correction = 0, keepdim = True)
        getitem_12: "f32[1, 1, 1, 1]" = var_mean_3[0]
        getitem_13: "f32[1, 1, 1, 1]" = var_mean_3[1];  var_mean_3 = None
        sub_19: "f32[1, 1, 64, 1024]" = torch.ops.aten.sub.Tensor(view_8, getitem_13);  view_8 = getitem_13 = None
        add_49: "f32[1, 1, 1, 1]" = torch.ops.aten.add.Tensor(getitem_12, 1e-05);  getitem_12 = None
        rsqrt_17: "f32[1, 1, 1, 1]" = torch.ops.aten.rsqrt.default(add_49);  add_49 = None
        mul_38: "f32[1, 1, 64, 1024]" = torch.ops.aten.mul.Tensor(sub_19, rsqrt_17);  sub_19 = rsqrt_17 = None
        view_9: "f32[1, 64, 4, 256]" = torch.ops.aten.reshape.default(mul_38, [1, 64, 4, 256]);  mul_38 = None
        unsqueeze_130: "f32[1, 64]" = torch.ops.aten.unsqueeze.default(arg90_1, 0);  arg90_1 = None
        unsqueeze_131: "f32[1, 64, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_130, 2);  unsqueeze_130 = None
        unsqueeze_132: "f32[1, 64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_131, 3);  unsqueeze_131 = None
        mul_39: "f32[1, 64, 4, 256]" = torch.ops.aten.mul.Tensor(view_9, unsqueeze_132);  view_9 = unsqueeze_132 = None
        unsqueeze_133: "f32[1, 64]" = torch.ops.aten.unsqueeze.default(arg91_1, 0);  arg91_1 = None
        unsqueeze_134: "f32[1, 64, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_133, 2);  unsqueeze_133 = None
        unsqueeze_135: "f32[1, 64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_134, 3);  unsqueeze_134 = None
        add_50: "f32[1, 64, 4, 256]" = torch.ops.aten.add.Tensor(mul_39, unsqueeze_135);  mul_39 = unsqueeze_135 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:243 in forward, code: x = self.fc1(x)
        convolution_21: "f32[1, 128, 4, 256]" = torch.ops.aten.convolution.default(add_50, arg92_1, arg93_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_50 = arg92_1 = arg93_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:245 in forward, code: x = self.act(x)
        neg_11: "f32[1, 128, 4, 256]" = torch.ops.aten.neg.default(convolution_21)
        exp_13: "f32[1, 128, 4, 256]" = torch.ops.aten.exp.default(neg_11);  neg_11 = None
        add_51: "f32[1, 128, 4, 256]" = torch.ops.aten.add.Tensor(exp_13, 1);  exp_13 = None
        div_13: "f32[1, 128, 4, 256]" = torch.ops.aten.div.Tensor(convolution_21, add_51);  convolution_21 = add_51 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:247 in forward, code: x = self.fc2(x)
        convolution_22: "f32[1, 64, 4, 256]" = torch.ops.aten.convolution.default(div_13, arg94_1, arg95_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_13 = arg94_1 = arg95_1 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:463 in forward, code: x = x + self.drop_path2(self.mlp(self.norm2(x)))
        add_52: "f32[1, 64, 4, 256]" = torch.ops.aten.add.Tensor(add_48, convolution_22);  add_48 = convolution_22 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:67 in forward, code: return F.group_norm(x, self.num_groups, self.weight, self.bias, self.eps)
        view_10: "f32[1, 1, 64, 1024]" = torch.ops.aten.reshape.default(add_52, [1, 1, 64, 1024]);  add_52 = None
        var_mean_4 = torch.ops.aten.var_mean.correction(view_10, [2, 3], correction = 0, keepdim = True)
        getitem_14: "f32[1, 1, 1, 1]" = var_mean_4[0]
        getitem_15: "f32[1, 1, 1, 1]" = var_mean_4[1];  var_mean_4 = None
        sub_20: "f32[1, 1, 64, 1024]" = torch.ops.aten.sub.Tensor(view_10, getitem_15);  view_10 = getitem_15 = None
        add_53: "f32[1, 1, 1, 1]" = torch.ops.aten.add.Tensor(getitem_14, 1e-05);  getitem_14 = None
        rsqrt_18: "f32[1, 1, 1, 1]" = torch.ops.aten.rsqrt.default(add_53);  add_53 = None
        mul_40: "f32[1, 1, 64, 1024]" = torch.ops.aten.mul.Tensor(sub_20, rsqrt_18);  sub_20 = rsqrt_18 = None
        view_11: "f32[1, 64, 4, 256]" = torch.ops.aten.reshape.default(mul_40, [1, 64, 4, 256]);  mul_40 = None
        unsqueeze_136: "f32[1, 64]" = torch.ops.aten.unsqueeze.default(arg96_1, 0);  arg96_1 = None
        unsqueeze_137: "f32[1, 64, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_136, 2);  unsqueeze_136 = None
        unsqueeze_138: "f32[1, 64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_137, 3);  unsqueeze_137 = None
        mul_41: "f32[1, 64, 4, 256]" = torch.ops.aten.mul.Tensor(view_11, unsqueeze_138);  view_11 = unsqueeze_138 = None
        unsqueeze_139: "f32[1, 64]" = torch.ops.aten.unsqueeze.default(arg97_1, 0);  arg97_1 = None
        unsqueeze_140: "f32[1, 64, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_139, 2);  unsqueeze_139 = None
        unsqueeze_141: "f32[1, 64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_140, 3);  unsqueeze_140 = None
        add_54: "f32[1, 64, 4, 256]" = torch.ops.aten.add.Tensor(mul_41, unsqueeze_141);  mul_41 = unsqueeze_141 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:564 in forward, code: x = x.reshape(B, C, patch_h, patch_w, num_patch_h, num_patch_w).permute(0, 1, 4, 2, 5, 3)
        view_12: "f32[1, 64, 2, 2, 16, 16]" = torch.ops.aten.reshape.default(add_54, [1, 64, 2, 2, 16, 16]);  add_54 = None
        permute_1: "f32[1, 64, 16, 2, 16, 2]" = torch.ops.aten.permute.default(view_12, [0, 1, 4, 2, 5, 3]);  view_12 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:565 in forward, code: x = x.reshape(B, C, num_patch_h * patch_h, num_patch_w * patch_w)
        clone_1: "f32[1, 64, 16, 2, 16, 2]" = torch.ops.aten.clone.default(permute_1, memory_format = torch.contiguous_format);  permute_1 = None
        view_13: "f32[1, 64, 32, 32]" = torch.ops.aten.reshape.default(clone_1, [1, 64, 32, 32]);  clone_1 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_23: "f32[1, 128, 32, 32]" = torch.ops.aten.convolution.default(view_13, arg98_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  view_13 = arg98_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_142: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg99_1, -1);  arg99_1 = None
        unsqueeze_143: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_142, -1);  unsqueeze_142 = None
        sub_21: "f32[1, 128, 32, 32]" = torch.ops.aten.sub.Tensor(convolution_23, unsqueeze_143);  convolution_23 = unsqueeze_143 = None
        add_55: "f32[128]" = torch.ops.aten.add.Tensor(arg100_1, 1e-05);  arg100_1 = None
        rsqrt_19: "f32[128]" = torch.ops.aten.rsqrt.default(add_55);  add_55 = None
        unsqueeze_144: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_19, -1);  rsqrt_19 = None
        unsqueeze_145: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_144, -1);  unsqueeze_144 = None
        mul_42: "f32[1, 128, 32, 32]" = torch.ops.aten.mul.Tensor(sub_21, unsqueeze_145);  sub_21 = unsqueeze_145 = None
        unsqueeze_146: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg101_1, -1);  arg101_1 = None
        unsqueeze_147: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_146, -1);  unsqueeze_146 = None
        mul_43: "f32[1, 128, 32, 32]" = torch.ops.aten.mul.Tensor(mul_42, unsqueeze_147);  mul_42 = unsqueeze_147 = None
        unsqueeze_148: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg102_1, -1);  arg102_1 = None
        unsqueeze_149: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_148, -1);  unsqueeze_148 = None
        add_56: "f32[1, 128, 32, 32]" = torch.ops.aten.add.Tensor(mul_43, unsqueeze_149);  mul_43 = unsqueeze_149 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_24: "f32[1, 256, 32, 32]" = torch.ops.aten.convolution.default(add_56, arg103_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_56 = arg103_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_150: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg104_1, -1);  arg104_1 = None
        unsqueeze_151: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_150, -1);  unsqueeze_150 = None
        sub_22: "f32[1, 256, 32, 32]" = torch.ops.aten.sub.Tensor(convolution_24, unsqueeze_151);  convolution_24 = unsqueeze_151 = None
        add_57: "f32[256]" = torch.ops.aten.add.Tensor(arg105_1, 1e-05);  arg105_1 = None
        rsqrt_20: "f32[256]" = torch.ops.aten.rsqrt.default(add_57);  add_57 = None
        unsqueeze_152: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_20, -1);  rsqrt_20 = None
        unsqueeze_153: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_152, -1);  unsqueeze_152 = None
        mul_44: "f32[1, 256, 32, 32]" = torch.ops.aten.mul.Tensor(sub_22, unsqueeze_153);  sub_22 = unsqueeze_153 = None
        unsqueeze_154: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg106_1, -1);  arg106_1 = None
        unsqueeze_155: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_154, -1);  unsqueeze_154 = None
        mul_45: "f32[1, 256, 32, 32]" = torch.ops.aten.mul.Tensor(mul_44, unsqueeze_155);  mul_44 = unsqueeze_155 = None
        unsqueeze_156: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg107_1, -1);  arg107_1 = None
        unsqueeze_157: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_156, -1);  unsqueeze_156 = None
        add_58: "f32[1, 256, 32, 32]" = torch.ops.aten.add.Tensor(mul_45, unsqueeze_157);  mul_45 = unsqueeze_157 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        neg_12: "f32[1, 256, 32, 32]" = torch.ops.aten.neg.default(add_58)
        exp_14: "f32[1, 256, 32, 32]" = torch.ops.aten.exp.default(neg_12);  neg_12 = None
        add_59: "f32[1, 256, 32, 32]" = torch.ops.aten.add.Tensor(exp_14, 1);  exp_14 = None
        div_14: "f32[1, 256, 32, 32]" = torch.ops.aten.div.Tensor(add_58, add_59);  add_58 = add_59 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_25: "f32[1, 256, 16, 16]" = torch.ops.aten.convolution.default(div_14, arg108_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 256);  div_14 = arg108_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_158: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg109_1, -1);  arg109_1 = None
        unsqueeze_159: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_158, -1);  unsqueeze_158 = None
        sub_23: "f32[1, 256, 16, 16]" = torch.ops.aten.sub.Tensor(convolution_25, unsqueeze_159);  convolution_25 = unsqueeze_159 = None
        add_60: "f32[256]" = torch.ops.aten.add.Tensor(arg110_1, 1e-05);  arg110_1 = None
        rsqrt_21: "f32[256]" = torch.ops.aten.rsqrt.default(add_60);  add_60 = None
        unsqueeze_160: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_21, -1);  rsqrt_21 = None
        unsqueeze_161: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_160, -1);  unsqueeze_160 = None
        mul_46: "f32[1, 256, 16, 16]" = torch.ops.aten.mul.Tensor(sub_23, unsqueeze_161);  sub_23 = unsqueeze_161 = None
        unsqueeze_162: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg111_1, -1);  arg111_1 = None
        unsqueeze_163: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_162, -1);  unsqueeze_162 = None
        mul_47: "f32[1, 256, 16, 16]" = torch.ops.aten.mul.Tensor(mul_46, unsqueeze_163);  mul_46 = unsqueeze_163 = None
        unsqueeze_164: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg112_1, -1);  arg112_1 = None
        unsqueeze_165: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_164, -1);  unsqueeze_164 = None
        add_61: "f32[1, 256, 16, 16]" = torch.ops.aten.add.Tensor(mul_47, unsqueeze_165);  mul_47 = unsqueeze_165 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        neg_13: "f32[1, 256, 16, 16]" = torch.ops.aten.neg.default(add_61)
        exp_15: "f32[1, 256, 16, 16]" = torch.ops.aten.exp.default(neg_13);  neg_13 = None
        add_62: "f32[1, 256, 16, 16]" = torch.ops.aten.add.Tensor(exp_15, 1);  exp_15 = None
        div_15: "f32[1, 256, 16, 16]" = torch.ops.aten.div.Tensor(add_61, add_62);  add_61 = add_62 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_26: "f32[1, 192, 16, 16]" = torch.ops.aten.convolution.default(div_15, arg113_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_15 = arg113_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_166: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg114_1, -1);  arg114_1 = None
        unsqueeze_167: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_166, -1);  unsqueeze_166 = None
        sub_24: "f32[1, 192, 16, 16]" = torch.ops.aten.sub.Tensor(convolution_26, unsqueeze_167);  convolution_26 = unsqueeze_167 = None
        add_63: "f32[192]" = torch.ops.aten.add.Tensor(arg115_1, 1e-05);  arg115_1 = None
        rsqrt_22: "f32[192]" = torch.ops.aten.rsqrt.default(add_63);  add_63 = None
        unsqueeze_168: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_22, -1);  rsqrt_22 = None
        unsqueeze_169: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_168, -1);  unsqueeze_168 = None
        mul_48: "f32[1, 192, 16, 16]" = torch.ops.aten.mul.Tensor(sub_24, unsqueeze_169);  sub_24 = unsqueeze_169 = None
        unsqueeze_170: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg116_1, -1);  arg116_1 = None
        unsqueeze_171: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_170, -1);  unsqueeze_170 = None
        mul_49: "f32[1, 192, 16, 16]" = torch.ops.aten.mul.Tensor(mul_48, unsqueeze_171);  mul_48 = unsqueeze_171 = None
        unsqueeze_172: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg117_1, -1);  arg117_1 = None
        unsqueeze_173: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_172, -1);  unsqueeze_172 = None
        add_64: "f32[1, 192, 16, 16]" = torch.ops.aten.add.Tensor(mul_49, unsqueeze_173);  mul_49 = unsqueeze_173 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_27: "f32[1, 192, 16, 16]" = torch.ops.aten.convolution.default(add_64, arg118_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 192);  add_64 = arg118_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_174: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg119_1, -1);  arg119_1 = None
        unsqueeze_175: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_174, -1);  unsqueeze_174 = None
        sub_25: "f32[1, 192, 16, 16]" = torch.ops.aten.sub.Tensor(convolution_27, unsqueeze_175);  convolution_27 = unsqueeze_175 = None
        add_65: "f32[192]" = torch.ops.aten.add.Tensor(arg120_1, 1e-05);  arg120_1 = None
        rsqrt_23: "f32[192]" = torch.ops.aten.rsqrt.default(add_65);  add_65 = None
        unsqueeze_176: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_23, -1);  rsqrt_23 = None
        unsqueeze_177: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_176, -1);  unsqueeze_176 = None
        mul_50: "f32[1, 192, 16, 16]" = torch.ops.aten.mul.Tensor(sub_25, unsqueeze_177);  sub_25 = unsqueeze_177 = None
        unsqueeze_178: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg121_1, -1);  arg121_1 = None
        unsqueeze_179: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_178, -1);  unsqueeze_178 = None
        mul_51: "f32[1, 192, 16, 16]" = torch.ops.aten.mul.Tensor(mul_50, unsqueeze_179);  mul_50 = unsqueeze_179 = None
        unsqueeze_180: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg122_1, -1);  arg122_1 = None
        unsqueeze_181: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_180, -1);  unsqueeze_180 = None
        add_66: "f32[1, 192, 16, 16]" = torch.ops.aten.add.Tensor(mul_51, unsqueeze_181);  mul_51 = unsqueeze_181 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        neg_14: "f32[1, 192, 16, 16]" = torch.ops.aten.neg.default(add_66)
        exp_16: "f32[1, 192, 16, 16]" = torch.ops.aten.exp.default(neg_14);  neg_14 = None
        add_67: "f32[1, 192, 16, 16]" = torch.ops.aten.add.Tensor(exp_16, 1);  exp_16 = None
        div_16: "f32[1, 192, 16, 16]" = torch.ops.aten.div.Tensor(add_66, add_67);  add_66 = add_67 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:544 in forward, code: x = self.conv_1x1(x)
        convolution_28: "f32[1, 96, 16, 16]" = torch.ops.aten.convolution.default(div_16, arg123_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_16 = arg123_1 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:551 in forward, code: x = x.reshape(B, C, num_patch_h, patch_h, num_patch_w, patch_w).permute(0, 1, 3, 5, 2, 4)
        view_14: "f32[1, 96, 8, 2, 8, 2]" = torch.ops.aten.reshape.default(convolution_28, [1, 96, 8, 2, 8, 2]);  convolution_28 = None
        permute_2: "f32[1, 96, 2, 2, 8, 8]" = torch.ops.aten.permute.default(view_14, [0, 1, 3, 5, 2, 4]);  view_14 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:552 in forward, code: x = x.reshape(B, C, -1, num_patches)
        clone_2: "f32[1, 96, 2, 2, 8, 8]" = torch.ops.aten.clone.default(permute_2, memory_format = torch.contiguous_format);  permute_2 = None
        view_15: "f32[1, 96, 4, 64]" = torch.ops.aten.reshape.default(clone_2, [1, 96, 4, 64]);  clone_2 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:67 in forward, code: return F.group_norm(x, self.num_groups, self.weight, self.bias, self.eps)
        view_16: "f32[1, 1, 96, 256]" = torch.ops.aten.reshape.default(view_15, [1, 1, 96, 256])
        var_mean_5 = torch.ops.aten.var_mean.correction(view_16, [2, 3], correction = 0, keepdim = True)
        getitem_16: "f32[1, 1, 1, 1]" = var_mean_5[0]
        getitem_17: "f32[1, 1, 1, 1]" = var_mean_5[1];  var_mean_5 = None
        sub_26: "f32[1, 1, 96, 256]" = torch.ops.aten.sub.Tensor(view_16, getitem_17);  view_16 = getitem_17 = None
        add_68: "f32[1, 1, 1, 1]" = torch.ops.aten.add.Tensor(getitem_16, 1e-05);  getitem_16 = None
        rsqrt_24: "f32[1, 1, 1, 1]" = torch.ops.aten.rsqrt.default(add_68);  add_68 = None
        mul_52: "f32[1, 1, 96, 256]" = torch.ops.aten.mul.Tensor(sub_26, rsqrt_24);  sub_26 = rsqrt_24 = None
        view_17: "f32[1, 96, 4, 64]" = torch.ops.aten.reshape.default(mul_52, [1, 96, 4, 64]);  mul_52 = None
        unsqueeze_182: "f32[1, 96]" = torch.ops.aten.unsqueeze.default(arg124_1, 0);  arg124_1 = None
        unsqueeze_183: "f32[1, 96, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_182, 2);  unsqueeze_182 = None
        unsqueeze_184: "f32[1, 96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_183, 3);  unsqueeze_183 = None
        mul_53: "f32[1, 96, 4, 64]" = torch.ops.aten.mul.Tensor(view_17, unsqueeze_184);  view_17 = unsqueeze_184 = None
        unsqueeze_185: "f32[1, 96]" = torch.ops.aten.unsqueeze.default(arg125_1, 0);  arg125_1 = None
        unsqueeze_186: "f32[1, 96, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_185, 2);  unsqueeze_185 = None
        unsqueeze_187: "f32[1, 96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_186, 3);  unsqueeze_186 = None
        add_69: "f32[1, 96, 4, 64]" = torch.ops.aten.add.Tensor(mul_53, unsqueeze_187);  mul_53 = unsqueeze_187 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:333 in _forward_self_attn, code: qkv = self.qkv_proj(x)
        convolution_29: "f32[1, 193, 4, 64]" = torch.ops.aten.convolution.default(add_69, arg126_1, arg127_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_69 = arg126_1 = arg127_1 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:338 in _forward_self_attn, code: query, key, value = qkv.split([1, self.embed_dim, self.embed_dim], dim=1)
        split_with_sizes_2 = torch.ops.aten.split_with_sizes.default(convolution_29, [1, 96, 96], 1);  convolution_29 = None
        getitem_18: "f32[1, 1, 4, 64]" = split_with_sizes_2[0]
        getitem_19: "f32[1, 96, 4, 64]" = split_with_sizes_2[1]
        getitem_20: "f32[1, 96, 4, 64]" = split_with_sizes_2[2];  split_with_sizes_2 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:350 in _forward_self_attn, code: out = F.relu(value) * context_vector.expand_as(value)
        relu_2: "f32[1, 96, 4, 64]" = torch.ops.aten.relu.default(getitem_20);  getitem_20 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_6 = torch.ops.prims.prepare_softmax_online.default(getitem_18, -1)

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:341 in _forward_self_attn, code: context_scores = F.softmax(query, dim=-1)
        getitem_81: "f32[1, 1, 4, 1]" = prepare_softmax_online_default_6[0]
        getitem_82: "f32[1, 1, 4, 1]" = prepare_softmax_online_default_6[1];  prepare_softmax_online_default_6 = None
        sub_tensor_6: "f32[1, 1, 4, 64]" = torch.ops.aten.sub.Tensor(getitem_18, getitem_81);  getitem_18 = getitem_81 = None
        exp_default_6: "f32[1, 1, 4, 64]" = torch.ops.aten.exp.default(sub_tensor_6);  sub_tensor_6 = None
        div_17: "f32[1, 1, 4, 64]" = torch.ops.aten.div.Tensor(exp_default_6, getitem_82);  exp_default_6 = getitem_82 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:346 in _forward_self_attn, code: context_vector = (key * context_scores).sum(dim=-1, keepdim=True)
        mul_54: "f32[1, 96, 4, 64]" = torch.ops.aten.mul.Tensor(getitem_19, div_17);  getitem_19 = div_17 = None
        sum_6: "f32[1, 96, 4, 1]" = torch.ops.aten.sum.dim_IntList(mul_54, [-1], True);  mul_54 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:350 in _forward_self_attn, code: out = F.relu(value) * context_vector.expand_as(value)
        expand_2: "f32[1, 96, 4, 64]" = torch.ops.aten.expand.default(sum_6, [1, 96, 4, 64]);  sum_6 = None
        mul_55: "f32[1, 96, 4, 64]" = torch.ops.aten.mul.Tensor(relu_2, expand_2);  relu_2 = expand_2 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:351 in _forward_self_attn, code: out = self.out_proj(out)
        convolution_30: "f32[1, 96, 4, 64]" = torch.ops.aten.convolution.default(mul_55, arg128_1, arg129_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_55 = arg128_1 = arg129_1 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:454 in forward, code: x = x + self.drop_path1(self.attn(self.norm1(x)))
        add_70: "f32[1, 96, 4, 64]" = torch.ops.aten.add.Tensor(view_15, convolution_30);  view_15 = convolution_30 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:67 in forward, code: return F.group_norm(x, self.num_groups, self.weight, self.bias, self.eps)
        view_18: "f32[1, 1, 96, 256]" = torch.ops.aten.reshape.default(add_70, [1, 1, 96, 256])
        var_mean_6 = torch.ops.aten.var_mean.correction(view_18, [2, 3], correction = 0, keepdim = True)
        getitem_21: "f32[1, 1, 1, 1]" = var_mean_6[0]
        getitem_22: "f32[1, 1, 1, 1]" = var_mean_6[1];  var_mean_6 = None
        sub_28: "f32[1, 1, 96, 256]" = torch.ops.aten.sub.Tensor(view_18, getitem_22);  view_18 = getitem_22 = None
        add_71: "f32[1, 1, 1, 1]" = torch.ops.aten.add.Tensor(getitem_21, 1e-05);  getitem_21 = None
        rsqrt_25: "f32[1, 1, 1, 1]" = torch.ops.aten.rsqrt.default(add_71);  add_71 = None
        mul_56: "f32[1, 1, 96, 256]" = torch.ops.aten.mul.Tensor(sub_28, rsqrt_25);  sub_28 = rsqrt_25 = None
        view_19: "f32[1, 96, 4, 64]" = torch.ops.aten.reshape.default(mul_56, [1, 96, 4, 64]);  mul_56 = None
        unsqueeze_188: "f32[1, 96]" = torch.ops.aten.unsqueeze.default(arg130_1, 0);  arg130_1 = None
        unsqueeze_189: "f32[1, 96, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_188, 2);  unsqueeze_188 = None
        unsqueeze_190: "f32[1, 96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_189, 3);  unsqueeze_189 = None
        mul_57: "f32[1, 96, 4, 64]" = torch.ops.aten.mul.Tensor(view_19, unsqueeze_190);  view_19 = unsqueeze_190 = None
        unsqueeze_191: "f32[1, 96]" = torch.ops.aten.unsqueeze.default(arg131_1, 0);  arg131_1 = None
        unsqueeze_192: "f32[1, 96, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_191, 2);  unsqueeze_191 = None
        unsqueeze_193: "f32[1, 96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_192, 3);  unsqueeze_192 = None
        add_72: "f32[1, 96, 4, 64]" = torch.ops.aten.add.Tensor(mul_57, unsqueeze_193);  mul_57 = unsqueeze_193 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:243 in forward, code: x = self.fc1(x)
        convolution_31: "f32[1, 192, 4, 64]" = torch.ops.aten.convolution.default(add_72, arg132_1, arg133_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_72 = arg132_1 = arg133_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:245 in forward, code: x = self.act(x)
        neg_15: "f32[1, 192, 4, 64]" = torch.ops.aten.neg.default(convolution_31)
        exp_18: "f32[1, 192, 4, 64]" = torch.ops.aten.exp.default(neg_15);  neg_15 = None
        add_73: "f32[1, 192, 4, 64]" = torch.ops.aten.add.Tensor(exp_18, 1);  exp_18 = None
        div_18: "f32[1, 192, 4, 64]" = torch.ops.aten.div.Tensor(convolution_31, add_73);  convolution_31 = add_73 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:247 in forward, code: x = self.fc2(x)
        convolution_32: "f32[1, 96, 4, 64]" = torch.ops.aten.convolution.default(div_18, arg134_1, arg135_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_18 = arg134_1 = arg135_1 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:463 in forward, code: x = x + self.drop_path2(self.mlp(self.norm2(x)))
        add_74: "f32[1, 96, 4, 64]" = torch.ops.aten.add.Tensor(add_70, convolution_32);  add_70 = convolution_32 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:67 in forward, code: return F.group_norm(x, self.num_groups, self.weight, self.bias, self.eps)
        view_20: "f32[1, 1, 96, 256]" = torch.ops.aten.reshape.default(add_74, [1, 1, 96, 256])
        var_mean_7 = torch.ops.aten.var_mean.correction(view_20, [2, 3], correction = 0, keepdim = True)
        getitem_23: "f32[1, 1, 1, 1]" = var_mean_7[0]
        getitem_24: "f32[1, 1, 1, 1]" = var_mean_7[1];  var_mean_7 = None
        sub_29: "f32[1, 1, 96, 256]" = torch.ops.aten.sub.Tensor(view_20, getitem_24);  view_20 = getitem_24 = None
        add_75: "f32[1, 1, 1, 1]" = torch.ops.aten.add.Tensor(getitem_23, 1e-05);  getitem_23 = None
        rsqrt_26: "f32[1, 1, 1, 1]" = torch.ops.aten.rsqrt.default(add_75);  add_75 = None
        mul_58: "f32[1, 1, 96, 256]" = torch.ops.aten.mul.Tensor(sub_29, rsqrt_26);  sub_29 = rsqrt_26 = None
        view_21: "f32[1, 96, 4, 64]" = torch.ops.aten.reshape.default(mul_58, [1, 96, 4, 64]);  mul_58 = None
        unsqueeze_194: "f32[1, 96]" = torch.ops.aten.unsqueeze.default(arg136_1, 0);  arg136_1 = None
        unsqueeze_195: "f32[1, 96, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_194, 2);  unsqueeze_194 = None
        unsqueeze_196: "f32[1, 96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_195, 3);  unsqueeze_195 = None
        mul_59: "f32[1, 96, 4, 64]" = torch.ops.aten.mul.Tensor(view_21, unsqueeze_196);  view_21 = unsqueeze_196 = None
        unsqueeze_197: "f32[1, 96]" = torch.ops.aten.unsqueeze.default(arg137_1, 0);  arg137_1 = None
        unsqueeze_198: "f32[1, 96, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_197, 2);  unsqueeze_197 = None
        unsqueeze_199: "f32[1, 96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_198, 3);  unsqueeze_198 = None
        add_76: "f32[1, 96, 4, 64]" = torch.ops.aten.add.Tensor(mul_59, unsqueeze_199);  mul_59 = unsqueeze_199 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:333 in _forward_self_attn, code: qkv = self.qkv_proj(x)
        convolution_33: "f32[1, 193, 4, 64]" = torch.ops.aten.convolution.default(add_76, arg138_1, arg139_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_76 = arg138_1 = arg139_1 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:338 in _forward_self_attn, code: query, key, value = qkv.split([1, self.embed_dim, self.embed_dim], dim=1)
        split_with_sizes_3 = torch.ops.aten.split_with_sizes.default(convolution_33, [1, 96, 96], 1);  convolution_33 = None
        getitem_25: "f32[1, 1, 4, 64]" = split_with_sizes_3[0]
        getitem_26: "f32[1, 96, 4, 64]" = split_with_sizes_3[1]
        getitem_27: "f32[1, 96, 4, 64]" = split_with_sizes_3[2];  split_with_sizes_3 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:350 in _forward_self_attn, code: out = F.relu(value) * context_vector.expand_as(value)
        relu_3: "f32[1, 96, 4, 64]" = torch.ops.aten.relu.default(getitem_27);  getitem_27 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_5 = torch.ops.prims.prepare_softmax_online.default(getitem_25, -1)

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:341 in _forward_self_attn, code: context_scores = F.softmax(query, dim=-1)
        getitem_79: "f32[1, 1, 4, 1]" = prepare_softmax_online_default_5[0]
        getitem_80: "f32[1, 1, 4, 1]" = prepare_softmax_online_default_5[1];  prepare_softmax_online_default_5 = None
        sub_tensor_5: "f32[1, 1, 4, 64]" = torch.ops.aten.sub.Tensor(getitem_25, getitem_79);  getitem_25 = getitem_79 = None
        exp_default_5: "f32[1, 1, 4, 64]" = torch.ops.aten.exp.default(sub_tensor_5);  sub_tensor_5 = None
        div_19: "f32[1, 1, 4, 64]" = torch.ops.aten.div.Tensor(exp_default_5, getitem_80);  exp_default_5 = getitem_80 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:346 in _forward_self_attn, code: context_vector = (key * context_scores).sum(dim=-1, keepdim=True)
        mul_60: "f32[1, 96, 4, 64]" = torch.ops.aten.mul.Tensor(getitem_26, div_19);  getitem_26 = div_19 = None
        sum_8: "f32[1, 96, 4, 1]" = torch.ops.aten.sum.dim_IntList(mul_60, [-1], True);  mul_60 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:350 in _forward_self_attn, code: out = F.relu(value) * context_vector.expand_as(value)
        expand_3: "f32[1, 96, 4, 64]" = torch.ops.aten.expand.default(sum_8, [1, 96, 4, 64]);  sum_8 = None
        mul_61: "f32[1, 96, 4, 64]" = torch.ops.aten.mul.Tensor(relu_3, expand_3);  relu_3 = expand_3 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:351 in _forward_self_attn, code: out = self.out_proj(out)
        convolution_34: "f32[1, 96, 4, 64]" = torch.ops.aten.convolution.default(mul_61, arg140_1, arg141_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_61 = arg140_1 = arg141_1 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:454 in forward, code: x = x + self.drop_path1(self.attn(self.norm1(x)))
        add_77: "f32[1, 96, 4, 64]" = torch.ops.aten.add.Tensor(add_74, convolution_34);  add_74 = convolution_34 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:67 in forward, code: return F.group_norm(x, self.num_groups, self.weight, self.bias, self.eps)
        view_22: "f32[1, 1, 96, 256]" = torch.ops.aten.reshape.default(add_77, [1, 1, 96, 256])
        var_mean_8 = torch.ops.aten.var_mean.correction(view_22, [2, 3], correction = 0, keepdim = True)
        getitem_28: "f32[1, 1, 1, 1]" = var_mean_8[0]
        getitem_29: "f32[1, 1, 1, 1]" = var_mean_8[1];  var_mean_8 = None
        sub_31: "f32[1, 1, 96, 256]" = torch.ops.aten.sub.Tensor(view_22, getitem_29);  view_22 = getitem_29 = None
        add_78: "f32[1, 1, 1, 1]" = torch.ops.aten.add.Tensor(getitem_28, 1e-05);  getitem_28 = None
        rsqrt_27: "f32[1, 1, 1, 1]" = torch.ops.aten.rsqrt.default(add_78);  add_78 = None
        mul_62: "f32[1, 1, 96, 256]" = torch.ops.aten.mul.Tensor(sub_31, rsqrt_27);  sub_31 = rsqrt_27 = None
        view_23: "f32[1, 96, 4, 64]" = torch.ops.aten.reshape.default(mul_62, [1, 96, 4, 64]);  mul_62 = None
        unsqueeze_200: "f32[1, 96]" = torch.ops.aten.unsqueeze.default(arg142_1, 0);  arg142_1 = None
        unsqueeze_201: "f32[1, 96, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_200, 2);  unsqueeze_200 = None
        unsqueeze_202: "f32[1, 96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_201, 3);  unsqueeze_201 = None
        mul_63: "f32[1, 96, 4, 64]" = torch.ops.aten.mul.Tensor(view_23, unsqueeze_202);  view_23 = unsqueeze_202 = None
        unsqueeze_203: "f32[1, 96]" = torch.ops.aten.unsqueeze.default(arg143_1, 0);  arg143_1 = None
        unsqueeze_204: "f32[1, 96, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_203, 2);  unsqueeze_203 = None
        unsqueeze_205: "f32[1, 96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_204, 3);  unsqueeze_204 = None
        add_79: "f32[1, 96, 4, 64]" = torch.ops.aten.add.Tensor(mul_63, unsqueeze_205);  mul_63 = unsqueeze_205 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:243 in forward, code: x = self.fc1(x)
        convolution_35: "f32[1, 192, 4, 64]" = torch.ops.aten.convolution.default(add_79, arg144_1, arg145_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_79 = arg144_1 = arg145_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:245 in forward, code: x = self.act(x)
        neg_16: "f32[1, 192, 4, 64]" = torch.ops.aten.neg.default(convolution_35)
        exp_20: "f32[1, 192, 4, 64]" = torch.ops.aten.exp.default(neg_16);  neg_16 = None
        add_80: "f32[1, 192, 4, 64]" = torch.ops.aten.add.Tensor(exp_20, 1);  exp_20 = None
        div_20: "f32[1, 192, 4, 64]" = torch.ops.aten.div.Tensor(convolution_35, add_80);  convolution_35 = add_80 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:247 in forward, code: x = self.fc2(x)
        convolution_36: "f32[1, 96, 4, 64]" = torch.ops.aten.convolution.default(div_20, arg146_1, arg147_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_20 = arg146_1 = arg147_1 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:463 in forward, code: x = x + self.drop_path2(self.mlp(self.norm2(x)))
        add_81: "f32[1, 96, 4, 64]" = torch.ops.aten.add.Tensor(add_77, convolution_36);  add_77 = convolution_36 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:67 in forward, code: return F.group_norm(x, self.num_groups, self.weight, self.bias, self.eps)
        view_24: "f32[1, 1, 96, 256]" = torch.ops.aten.reshape.default(add_81, [1, 1, 96, 256])
        var_mean_9 = torch.ops.aten.var_mean.correction(view_24, [2, 3], correction = 0, keepdim = True)
        getitem_30: "f32[1, 1, 1, 1]" = var_mean_9[0]
        getitem_31: "f32[1, 1, 1, 1]" = var_mean_9[1];  var_mean_9 = None
        sub_32: "f32[1, 1, 96, 256]" = torch.ops.aten.sub.Tensor(view_24, getitem_31);  view_24 = getitem_31 = None
        add_82: "f32[1, 1, 1, 1]" = torch.ops.aten.add.Tensor(getitem_30, 1e-05);  getitem_30 = None
        rsqrt_28: "f32[1, 1, 1, 1]" = torch.ops.aten.rsqrt.default(add_82);  add_82 = None
        mul_64: "f32[1, 1, 96, 256]" = torch.ops.aten.mul.Tensor(sub_32, rsqrt_28);  sub_32 = rsqrt_28 = None
        view_25: "f32[1, 96, 4, 64]" = torch.ops.aten.reshape.default(mul_64, [1, 96, 4, 64]);  mul_64 = None
        unsqueeze_206: "f32[1, 96]" = torch.ops.aten.unsqueeze.default(arg148_1, 0);  arg148_1 = None
        unsqueeze_207: "f32[1, 96, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_206, 2);  unsqueeze_206 = None
        unsqueeze_208: "f32[1, 96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_207, 3);  unsqueeze_207 = None
        mul_65: "f32[1, 96, 4, 64]" = torch.ops.aten.mul.Tensor(view_25, unsqueeze_208);  view_25 = unsqueeze_208 = None
        unsqueeze_209: "f32[1, 96]" = torch.ops.aten.unsqueeze.default(arg149_1, 0);  arg149_1 = None
        unsqueeze_210: "f32[1, 96, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_209, 2);  unsqueeze_209 = None
        unsqueeze_211: "f32[1, 96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_210, 3);  unsqueeze_210 = None
        add_83: "f32[1, 96, 4, 64]" = torch.ops.aten.add.Tensor(mul_65, unsqueeze_211);  mul_65 = unsqueeze_211 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:333 in _forward_self_attn, code: qkv = self.qkv_proj(x)
        convolution_37: "f32[1, 193, 4, 64]" = torch.ops.aten.convolution.default(add_83, arg150_1, arg151_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_83 = arg150_1 = arg151_1 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:338 in _forward_self_attn, code: query, key, value = qkv.split([1, self.embed_dim, self.embed_dim], dim=1)
        split_with_sizes_4 = torch.ops.aten.split_with_sizes.default(convolution_37, [1, 96, 96], 1);  convolution_37 = None
        getitem_32: "f32[1, 1, 4, 64]" = split_with_sizes_4[0]
        getitem_33: "f32[1, 96, 4, 64]" = split_with_sizes_4[1]
        getitem_34: "f32[1, 96, 4, 64]" = split_with_sizes_4[2];  split_with_sizes_4 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:350 in _forward_self_attn, code: out = F.relu(value) * context_vector.expand_as(value)
        relu_4: "f32[1, 96, 4, 64]" = torch.ops.aten.relu.default(getitem_34);  getitem_34 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_4 = torch.ops.prims.prepare_softmax_online.default(getitem_32, -1)

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:341 in _forward_self_attn, code: context_scores = F.softmax(query, dim=-1)
        getitem_77: "f32[1, 1, 4, 1]" = prepare_softmax_online_default_4[0]
        getitem_78: "f32[1, 1, 4, 1]" = prepare_softmax_online_default_4[1];  prepare_softmax_online_default_4 = None
        sub_tensor_4: "f32[1, 1, 4, 64]" = torch.ops.aten.sub.Tensor(getitem_32, getitem_77);  getitem_32 = getitem_77 = None
        exp_default_4: "f32[1, 1, 4, 64]" = torch.ops.aten.exp.default(sub_tensor_4);  sub_tensor_4 = None
        div_21: "f32[1, 1, 4, 64]" = torch.ops.aten.div.Tensor(exp_default_4, getitem_78);  exp_default_4 = getitem_78 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:346 in _forward_self_attn, code: context_vector = (key * context_scores).sum(dim=-1, keepdim=True)
        mul_66: "f32[1, 96, 4, 64]" = torch.ops.aten.mul.Tensor(getitem_33, div_21);  getitem_33 = div_21 = None
        sum_10: "f32[1, 96, 4, 1]" = torch.ops.aten.sum.dim_IntList(mul_66, [-1], True);  mul_66 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:350 in _forward_self_attn, code: out = F.relu(value) * context_vector.expand_as(value)
        expand_4: "f32[1, 96, 4, 64]" = torch.ops.aten.expand.default(sum_10, [1, 96, 4, 64]);  sum_10 = None
        mul_67: "f32[1, 96, 4, 64]" = torch.ops.aten.mul.Tensor(relu_4, expand_4);  relu_4 = expand_4 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:351 in _forward_self_attn, code: out = self.out_proj(out)
        convolution_38: "f32[1, 96, 4, 64]" = torch.ops.aten.convolution.default(mul_67, arg152_1, arg153_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_67 = arg152_1 = arg153_1 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:454 in forward, code: x = x + self.drop_path1(self.attn(self.norm1(x)))
        add_84: "f32[1, 96, 4, 64]" = torch.ops.aten.add.Tensor(add_81, convolution_38);  add_81 = convolution_38 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:67 in forward, code: return F.group_norm(x, self.num_groups, self.weight, self.bias, self.eps)
        view_26: "f32[1, 1, 96, 256]" = torch.ops.aten.reshape.default(add_84, [1, 1, 96, 256])
        var_mean_10 = torch.ops.aten.var_mean.correction(view_26, [2, 3], correction = 0, keepdim = True)
        getitem_35: "f32[1, 1, 1, 1]" = var_mean_10[0]
        getitem_36: "f32[1, 1, 1, 1]" = var_mean_10[1];  var_mean_10 = None
        sub_34: "f32[1, 1, 96, 256]" = torch.ops.aten.sub.Tensor(view_26, getitem_36);  view_26 = getitem_36 = None
        add_85: "f32[1, 1, 1, 1]" = torch.ops.aten.add.Tensor(getitem_35, 1e-05);  getitem_35 = None
        rsqrt_29: "f32[1, 1, 1, 1]" = torch.ops.aten.rsqrt.default(add_85);  add_85 = None
        mul_68: "f32[1, 1, 96, 256]" = torch.ops.aten.mul.Tensor(sub_34, rsqrt_29);  sub_34 = rsqrt_29 = None
        view_27: "f32[1, 96, 4, 64]" = torch.ops.aten.reshape.default(mul_68, [1, 96, 4, 64]);  mul_68 = None
        unsqueeze_212: "f32[1, 96]" = torch.ops.aten.unsqueeze.default(arg154_1, 0);  arg154_1 = None
        unsqueeze_213: "f32[1, 96, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_212, 2);  unsqueeze_212 = None
        unsqueeze_214: "f32[1, 96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_213, 3);  unsqueeze_213 = None
        mul_69: "f32[1, 96, 4, 64]" = torch.ops.aten.mul.Tensor(view_27, unsqueeze_214);  view_27 = unsqueeze_214 = None
        unsqueeze_215: "f32[1, 96]" = torch.ops.aten.unsqueeze.default(arg155_1, 0);  arg155_1 = None
        unsqueeze_216: "f32[1, 96, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_215, 2);  unsqueeze_215 = None
        unsqueeze_217: "f32[1, 96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_216, 3);  unsqueeze_216 = None
        add_86: "f32[1, 96, 4, 64]" = torch.ops.aten.add.Tensor(mul_69, unsqueeze_217);  mul_69 = unsqueeze_217 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:243 in forward, code: x = self.fc1(x)
        convolution_39: "f32[1, 192, 4, 64]" = torch.ops.aten.convolution.default(add_86, arg156_1, arg157_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_86 = arg156_1 = arg157_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:245 in forward, code: x = self.act(x)
        neg_17: "f32[1, 192, 4, 64]" = torch.ops.aten.neg.default(convolution_39)
        exp_22: "f32[1, 192, 4, 64]" = torch.ops.aten.exp.default(neg_17);  neg_17 = None
        add_87: "f32[1, 192, 4, 64]" = torch.ops.aten.add.Tensor(exp_22, 1);  exp_22 = None
        div_22: "f32[1, 192, 4, 64]" = torch.ops.aten.div.Tensor(convolution_39, add_87);  convolution_39 = add_87 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:247 in forward, code: x = self.fc2(x)
        convolution_40: "f32[1, 96, 4, 64]" = torch.ops.aten.convolution.default(div_22, arg158_1, arg159_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_22 = arg158_1 = arg159_1 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:463 in forward, code: x = x + self.drop_path2(self.mlp(self.norm2(x)))
        add_88: "f32[1, 96, 4, 64]" = torch.ops.aten.add.Tensor(add_84, convolution_40);  add_84 = convolution_40 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:67 in forward, code: return F.group_norm(x, self.num_groups, self.weight, self.bias, self.eps)
        view_28: "f32[1, 1, 96, 256]" = torch.ops.aten.reshape.default(add_88, [1, 1, 96, 256])
        var_mean_11 = torch.ops.aten.var_mean.correction(view_28, [2, 3], correction = 0, keepdim = True)
        getitem_37: "f32[1, 1, 1, 1]" = var_mean_11[0]
        getitem_38: "f32[1, 1, 1, 1]" = var_mean_11[1];  var_mean_11 = None
        sub_35: "f32[1, 1, 96, 256]" = torch.ops.aten.sub.Tensor(view_28, getitem_38);  view_28 = getitem_38 = None
        add_89: "f32[1, 1, 1, 1]" = torch.ops.aten.add.Tensor(getitem_37, 1e-05);  getitem_37 = None
        rsqrt_30: "f32[1, 1, 1, 1]" = torch.ops.aten.rsqrt.default(add_89);  add_89 = None
        mul_70: "f32[1, 1, 96, 256]" = torch.ops.aten.mul.Tensor(sub_35, rsqrt_30);  sub_35 = rsqrt_30 = None
        view_29: "f32[1, 96, 4, 64]" = torch.ops.aten.reshape.default(mul_70, [1, 96, 4, 64]);  mul_70 = None
        unsqueeze_218: "f32[1, 96]" = torch.ops.aten.unsqueeze.default(arg160_1, 0);  arg160_1 = None
        unsqueeze_219: "f32[1, 96, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_218, 2);  unsqueeze_218 = None
        unsqueeze_220: "f32[1, 96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_219, 3);  unsqueeze_219 = None
        mul_71: "f32[1, 96, 4, 64]" = torch.ops.aten.mul.Tensor(view_29, unsqueeze_220);  view_29 = unsqueeze_220 = None
        unsqueeze_221: "f32[1, 96]" = torch.ops.aten.unsqueeze.default(arg161_1, 0);  arg161_1 = None
        unsqueeze_222: "f32[1, 96, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_221, 2);  unsqueeze_221 = None
        unsqueeze_223: "f32[1, 96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_222, 3);  unsqueeze_222 = None
        add_90: "f32[1, 96, 4, 64]" = torch.ops.aten.add.Tensor(mul_71, unsqueeze_223);  mul_71 = unsqueeze_223 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:333 in _forward_self_attn, code: qkv = self.qkv_proj(x)
        convolution_41: "f32[1, 193, 4, 64]" = torch.ops.aten.convolution.default(add_90, arg162_1, arg163_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_90 = arg162_1 = arg163_1 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:338 in _forward_self_attn, code: query, key, value = qkv.split([1, self.embed_dim, self.embed_dim], dim=1)
        split_with_sizes_5 = torch.ops.aten.split_with_sizes.default(convolution_41, [1, 96, 96], 1);  convolution_41 = None
        getitem_39: "f32[1, 1, 4, 64]" = split_with_sizes_5[0]
        getitem_40: "f32[1, 96, 4, 64]" = split_with_sizes_5[1]
        getitem_41: "f32[1, 96, 4, 64]" = split_with_sizes_5[2];  split_with_sizes_5 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:350 in _forward_self_attn, code: out = F.relu(value) * context_vector.expand_as(value)
        relu_5: "f32[1, 96, 4, 64]" = torch.ops.aten.relu.default(getitem_41);  getitem_41 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_3 = torch.ops.prims.prepare_softmax_online.default(getitem_39, -1)

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:341 in _forward_self_attn, code: context_scores = F.softmax(query, dim=-1)
        getitem_75: "f32[1, 1, 4, 1]" = prepare_softmax_online_default_3[0]
        getitem_76: "f32[1, 1, 4, 1]" = prepare_softmax_online_default_3[1];  prepare_softmax_online_default_3 = None
        sub_tensor_3: "f32[1, 1, 4, 64]" = torch.ops.aten.sub.Tensor(getitem_39, getitem_75);  getitem_39 = getitem_75 = None
        exp_default_3: "f32[1, 1, 4, 64]" = torch.ops.aten.exp.default(sub_tensor_3);  sub_tensor_3 = None
        div_23: "f32[1, 1, 4, 64]" = torch.ops.aten.div.Tensor(exp_default_3, getitem_76);  exp_default_3 = getitem_76 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:346 in _forward_self_attn, code: context_vector = (key * context_scores).sum(dim=-1, keepdim=True)
        mul_72: "f32[1, 96, 4, 64]" = torch.ops.aten.mul.Tensor(getitem_40, div_23);  getitem_40 = div_23 = None
        sum_12: "f32[1, 96, 4, 1]" = torch.ops.aten.sum.dim_IntList(mul_72, [-1], True);  mul_72 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:350 in _forward_self_attn, code: out = F.relu(value) * context_vector.expand_as(value)
        expand_5: "f32[1, 96, 4, 64]" = torch.ops.aten.expand.default(sum_12, [1, 96, 4, 64]);  sum_12 = None
        mul_73: "f32[1, 96, 4, 64]" = torch.ops.aten.mul.Tensor(relu_5, expand_5);  relu_5 = expand_5 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:351 in _forward_self_attn, code: out = self.out_proj(out)
        convolution_42: "f32[1, 96, 4, 64]" = torch.ops.aten.convolution.default(mul_73, arg164_1, arg165_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_73 = arg164_1 = arg165_1 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:454 in forward, code: x = x + self.drop_path1(self.attn(self.norm1(x)))
        add_91: "f32[1, 96, 4, 64]" = torch.ops.aten.add.Tensor(add_88, convolution_42);  add_88 = convolution_42 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:67 in forward, code: return F.group_norm(x, self.num_groups, self.weight, self.bias, self.eps)
        view_30: "f32[1, 1, 96, 256]" = torch.ops.aten.reshape.default(add_91, [1, 1, 96, 256])
        var_mean_12 = torch.ops.aten.var_mean.correction(view_30, [2, 3], correction = 0, keepdim = True)
        getitem_42: "f32[1, 1, 1, 1]" = var_mean_12[0]
        getitem_43: "f32[1, 1, 1, 1]" = var_mean_12[1];  var_mean_12 = None
        sub_37: "f32[1, 1, 96, 256]" = torch.ops.aten.sub.Tensor(view_30, getitem_43);  view_30 = getitem_43 = None
        add_92: "f32[1, 1, 1, 1]" = torch.ops.aten.add.Tensor(getitem_42, 1e-05);  getitem_42 = None
        rsqrt_31: "f32[1, 1, 1, 1]" = torch.ops.aten.rsqrt.default(add_92);  add_92 = None
        mul_74: "f32[1, 1, 96, 256]" = torch.ops.aten.mul.Tensor(sub_37, rsqrt_31);  sub_37 = rsqrt_31 = None
        view_31: "f32[1, 96, 4, 64]" = torch.ops.aten.reshape.default(mul_74, [1, 96, 4, 64]);  mul_74 = None
        unsqueeze_224: "f32[1, 96]" = torch.ops.aten.unsqueeze.default(arg166_1, 0);  arg166_1 = None
        unsqueeze_225: "f32[1, 96, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_224, 2);  unsqueeze_224 = None
        unsqueeze_226: "f32[1, 96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_225, 3);  unsqueeze_225 = None
        mul_75: "f32[1, 96, 4, 64]" = torch.ops.aten.mul.Tensor(view_31, unsqueeze_226);  view_31 = unsqueeze_226 = None
        unsqueeze_227: "f32[1, 96]" = torch.ops.aten.unsqueeze.default(arg167_1, 0);  arg167_1 = None
        unsqueeze_228: "f32[1, 96, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_227, 2);  unsqueeze_227 = None
        unsqueeze_229: "f32[1, 96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_228, 3);  unsqueeze_228 = None
        add_93: "f32[1, 96, 4, 64]" = torch.ops.aten.add.Tensor(mul_75, unsqueeze_229);  mul_75 = unsqueeze_229 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:243 in forward, code: x = self.fc1(x)
        convolution_43: "f32[1, 192, 4, 64]" = torch.ops.aten.convolution.default(add_93, arg168_1, arg169_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_93 = arg168_1 = arg169_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:245 in forward, code: x = self.act(x)
        neg_18: "f32[1, 192, 4, 64]" = torch.ops.aten.neg.default(convolution_43)
        exp_24: "f32[1, 192, 4, 64]" = torch.ops.aten.exp.default(neg_18);  neg_18 = None
        add_94: "f32[1, 192, 4, 64]" = torch.ops.aten.add.Tensor(exp_24, 1);  exp_24 = None
        div_24: "f32[1, 192, 4, 64]" = torch.ops.aten.div.Tensor(convolution_43, add_94);  convolution_43 = add_94 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:247 in forward, code: x = self.fc2(x)
        convolution_44: "f32[1, 96, 4, 64]" = torch.ops.aten.convolution.default(div_24, arg170_1, arg171_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_24 = arg170_1 = arg171_1 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:463 in forward, code: x = x + self.drop_path2(self.mlp(self.norm2(x)))
        add_95: "f32[1, 96, 4, 64]" = torch.ops.aten.add.Tensor(add_91, convolution_44);  add_91 = convolution_44 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:67 in forward, code: return F.group_norm(x, self.num_groups, self.weight, self.bias, self.eps)
        view_32: "f32[1, 1, 96, 256]" = torch.ops.aten.reshape.default(add_95, [1, 1, 96, 256]);  add_95 = None
        var_mean_13 = torch.ops.aten.var_mean.correction(view_32, [2, 3], correction = 0, keepdim = True)
        getitem_44: "f32[1, 1, 1, 1]" = var_mean_13[0]
        getitem_45: "f32[1, 1, 1, 1]" = var_mean_13[1];  var_mean_13 = None
        sub_38: "f32[1, 1, 96, 256]" = torch.ops.aten.sub.Tensor(view_32, getitem_45);  view_32 = getitem_45 = None
        add_96: "f32[1, 1, 1, 1]" = torch.ops.aten.add.Tensor(getitem_44, 1e-05);  getitem_44 = None
        rsqrt_32: "f32[1, 1, 1, 1]" = torch.ops.aten.rsqrt.default(add_96);  add_96 = None
        mul_76: "f32[1, 1, 96, 256]" = torch.ops.aten.mul.Tensor(sub_38, rsqrt_32);  sub_38 = rsqrt_32 = None
        view_33: "f32[1, 96, 4, 64]" = torch.ops.aten.reshape.default(mul_76, [1, 96, 4, 64]);  mul_76 = None
        unsqueeze_230: "f32[1, 96]" = torch.ops.aten.unsqueeze.default(arg172_1, 0);  arg172_1 = None
        unsqueeze_231: "f32[1, 96, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_230, 2);  unsqueeze_230 = None
        unsqueeze_232: "f32[1, 96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_231, 3);  unsqueeze_231 = None
        mul_77: "f32[1, 96, 4, 64]" = torch.ops.aten.mul.Tensor(view_33, unsqueeze_232);  view_33 = unsqueeze_232 = None
        unsqueeze_233: "f32[1, 96]" = torch.ops.aten.unsqueeze.default(arg173_1, 0);  arg173_1 = None
        unsqueeze_234: "f32[1, 96, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_233, 2);  unsqueeze_233 = None
        unsqueeze_235: "f32[1, 96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_234, 3);  unsqueeze_234 = None
        add_97: "f32[1, 96, 4, 64]" = torch.ops.aten.add.Tensor(mul_77, unsqueeze_235);  mul_77 = unsqueeze_235 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:564 in forward, code: x = x.reshape(B, C, patch_h, patch_w, num_patch_h, num_patch_w).permute(0, 1, 4, 2, 5, 3)
        view_34: "f32[1, 96, 2, 2, 8, 8]" = torch.ops.aten.reshape.default(add_97, [1, 96, 2, 2, 8, 8]);  add_97 = None
        permute_3: "f32[1, 96, 8, 2, 8, 2]" = torch.ops.aten.permute.default(view_34, [0, 1, 4, 2, 5, 3]);  view_34 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:565 in forward, code: x = x.reshape(B, C, num_patch_h * patch_h, num_patch_w * patch_w)
        clone_3: "f32[1, 96, 8, 2, 8, 2]" = torch.ops.aten.clone.default(permute_3, memory_format = torch.contiguous_format);  permute_3 = None
        view_35: "f32[1, 96, 16, 16]" = torch.ops.aten.reshape.default(clone_3, [1, 96, 16, 16]);  clone_3 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_45: "f32[1, 192, 16, 16]" = torch.ops.aten.convolution.default(view_35, arg174_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  view_35 = arg174_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_236: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg175_1, -1);  arg175_1 = None
        unsqueeze_237: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_236, -1);  unsqueeze_236 = None
        sub_39: "f32[1, 192, 16, 16]" = torch.ops.aten.sub.Tensor(convolution_45, unsqueeze_237);  convolution_45 = unsqueeze_237 = None
        add_98: "f32[192]" = torch.ops.aten.add.Tensor(arg176_1, 1e-05);  arg176_1 = None
        rsqrt_33: "f32[192]" = torch.ops.aten.rsqrt.default(add_98);  add_98 = None
        unsqueeze_238: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_33, -1);  rsqrt_33 = None
        unsqueeze_239: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_238, -1);  unsqueeze_238 = None
        mul_78: "f32[1, 192, 16, 16]" = torch.ops.aten.mul.Tensor(sub_39, unsqueeze_239);  sub_39 = unsqueeze_239 = None
        unsqueeze_240: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg177_1, -1);  arg177_1 = None
        unsqueeze_241: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_240, -1);  unsqueeze_240 = None
        mul_79: "f32[1, 192, 16, 16]" = torch.ops.aten.mul.Tensor(mul_78, unsqueeze_241);  mul_78 = unsqueeze_241 = None
        unsqueeze_242: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg178_1, -1);  arg178_1 = None
        unsqueeze_243: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_242, -1);  unsqueeze_242 = None
        add_99: "f32[1, 192, 16, 16]" = torch.ops.aten.add.Tensor(mul_79, unsqueeze_243);  mul_79 = unsqueeze_243 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_46: "f32[1, 384, 16, 16]" = torch.ops.aten.convolution.default(add_99, arg179_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_99 = arg179_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_244: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg180_1, -1);  arg180_1 = None
        unsqueeze_245: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_244, -1);  unsqueeze_244 = None
        sub_40: "f32[1, 384, 16, 16]" = torch.ops.aten.sub.Tensor(convolution_46, unsqueeze_245);  convolution_46 = unsqueeze_245 = None
        add_100: "f32[384]" = torch.ops.aten.add.Tensor(arg181_1, 1e-05);  arg181_1 = None
        rsqrt_34: "f32[384]" = torch.ops.aten.rsqrt.default(add_100);  add_100 = None
        unsqueeze_246: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_34, -1);  rsqrt_34 = None
        unsqueeze_247: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_246, -1);  unsqueeze_246 = None
        mul_80: "f32[1, 384, 16, 16]" = torch.ops.aten.mul.Tensor(sub_40, unsqueeze_247);  sub_40 = unsqueeze_247 = None
        unsqueeze_248: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg182_1, -1);  arg182_1 = None
        unsqueeze_249: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_248, -1);  unsqueeze_248 = None
        mul_81: "f32[1, 384, 16, 16]" = torch.ops.aten.mul.Tensor(mul_80, unsqueeze_249);  mul_80 = unsqueeze_249 = None
        unsqueeze_250: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg183_1, -1);  arg183_1 = None
        unsqueeze_251: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_250, -1);  unsqueeze_250 = None
        add_101: "f32[1, 384, 16, 16]" = torch.ops.aten.add.Tensor(mul_81, unsqueeze_251);  mul_81 = unsqueeze_251 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        neg_19: "f32[1, 384, 16, 16]" = torch.ops.aten.neg.default(add_101)
        exp_25: "f32[1, 384, 16, 16]" = torch.ops.aten.exp.default(neg_19);  neg_19 = None
        add_102: "f32[1, 384, 16, 16]" = torch.ops.aten.add.Tensor(exp_25, 1);  exp_25 = None
        div_25: "f32[1, 384, 16, 16]" = torch.ops.aten.div.Tensor(add_101, add_102);  add_101 = add_102 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_47: "f32[1, 384, 8, 8]" = torch.ops.aten.convolution.default(div_25, arg184_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 384);  div_25 = arg184_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_252: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg185_1, -1);  arg185_1 = None
        unsqueeze_253: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_252, -1);  unsqueeze_252 = None
        sub_41: "f32[1, 384, 8, 8]" = torch.ops.aten.sub.Tensor(convolution_47, unsqueeze_253);  convolution_47 = unsqueeze_253 = None
        add_103: "f32[384]" = torch.ops.aten.add.Tensor(arg186_1, 1e-05);  arg186_1 = None
        rsqrt_35: "f32[384]" = torch.ops.aten.rsqrt.default(add_103);  add_103 = None
        unsqueeze_254: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_35, -1);  rsqrt_35 = None
        unsqueeze_255: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_254, -1);  unsqueeze_254 = None
        mul_82: "f32[1, 384, 8, 8]" = torch.ops.aten.mul.Tensor(sub_41, unsqueeze_255);  sub_41 = unsqueeze_255 = None
        unsqueeze_256: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg187_1, -1);  arg187_1 = None
        unsqueeze_257: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_256, -1);  unsqueeze_256 = None
        mul_83: "f32[1, 384, 8, 8]" = torch.ops.aten.mul.Tensor(mul_82, unsqueeze_257);  mul_82 = unsqueeze_257 = None
        unsqueeze_258: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg188_1, -1);  arg188_1 = None
        unsqueeze_259: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_258, -1);  unsqueeze_258 = None
        add_104: "f32[1, 384, 8, 8]" = torch.ops.aten.add.Tensor(mul_83, unsqueeze_259);  mul_83 = unsqueeze_259 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        neg_20: "f32[1, 384, 8, 8]" = torch.ops.aten.neg.default(add_104)
        exp_26: "f32[1, 384, 8, 8]" = torch.ops.aten.exp.default(neg_20);  neg_20 = None
        add_105: "f32[1, 384, 8, 8]" = torch.ops.aten.add.Tensor(exp_26, 1);  exp_26 = None
        div_26: "f32[1, 384, 8, 8]" = torch.ops.aten.div.Tensor(add_104, add_105);  add_104 = add_105 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_48: "f32[1, 256, 8, 8]" = torch.ops.aten.convolution.default(div_26, arg189_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_26 = arg189_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_260: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg190_1, -1);  arg190_1 = None
        unsqueeze_261: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_260, -1);  unsqueeze_260 = None
        sub_42: "f32[1, 256, 8, 8]" = torch.ops.aten.sub.Tensor(convolution_48, unsqueeze_261);  convolution_48 = unsqueeze_261 = None
        add_106: "f32[256]" = torch.ops.aten.add.Tensor(arg191_1, 1e-05);  arg191_1 = None
        rsqrt_36: "f32[256]" = torch.ops.aten.rsqrt.default(add_106);  add_106 = None
        unsqueeze_262: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_36, -1);  rsqrt_36 = None
        unsqueeze_263: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_262, -1);  unsqueeze_262 = None
        mul_84: "f32[1, 256, 8, 8]" = torch.ops.aten.mul.Tensor(sub_42, unsqueeze_263);  sub_42 = unsqueeze_263 = None
        unsqueeze_264: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg192_1, -1);  arg192_1 = None
        unsqueeze_265: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_264, -1);  unsqueeze_264 = None
        mul_85: "f32[1, 256, 8, 8]" = torch.ops.aten.mul.Tensor(mul_84, unsqueeze_265);  mul_84 = unsqueeze_265 = None
        unsqueeze_266: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg193_1, -1);  arg193_1 = None
        unsqueeze_267: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_266, -1);  unsqueeze_266 = None
        add_107: "f32[1, 256, 8, 8]" = torch.ops.aten.add.Tensor(mul_85, unsqueeze_267);  mul_85 = unsqueeze_267 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_49: "f32[1, 256, 8, 8]" = torch.ops.aten.convolution.default(add_107, arg194_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 256);  add_107 = arg194_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_268: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg195_1, -1);  arg195_1 = None
        unsqueeze_269: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_268, -1);  unsqueeze_268 = None
        sub_43: "f32[1, 256, 8, 8]" = torch.ops.aten.sub.Tensor(convolution_49, unsqueeze_269);  convolution_49 = unsqueeze_269 = None
        add_108: "f32[256]" = torch.ops.aten.add.Tensor(arg196_1, 1e-05);  arg196_1 = None
        rsqrt_37: "f32[256]" = torch.ops.aten.rsqrt.default(add_108);  add_108 = None
        unsqueeze_270: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_37, -1);  rsqrt_37 = None
        unsqueeze_271: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_270, -1);  unsqueeze_270 = None
        mul_86: "f32[1, 256, 8, 8]" = torch.ops.aten.mul.Tensor(sub_43, unsqueeze_271);  sub_43 = unsqueeze_271 = None
        unsqueeze_272: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg197_1, -1);  arg197_1 = None
        unsqueeze_273: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_272, -1);  unsqueeze_272 = None
        mul_87: "f32[1, 256, 8, 8]" = torch.ops.aten.mul.Tensor(mul_86, unsqueeze_273);  mul_86 = unsqueeze_273 = None
        unsqueeze_274: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg198_1, -1);  arg198_1 = None
        unsqueeze_275: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_274, -1);  unsqueeze_274 = None
        add_109: "f32[1, 256, 8, 8]" = torch.ops.aten.add.Tensor(mul_87, unsqueeze_275);  mul_87 = unsqueeze_275 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:148 in forward, code: x = self.act(x)
        neg_21: "f32[1, 256, 8, 8]" = torch.ops.aten.neg.default(add_109)
        exp_27: "f32[1, 256, 8, 8]" = torch.ops.aten.exp.default(neg_21);  neg_21 = None
        add_110: "f32[1, 256, 8, 8]" = torch.ops.aten.add.Tensor(exp_27, 1);  exp_27 = None
        div_27: "f32[1, 256, 8, 8]" = torch.ops.aten.div.Tensor(add_109, add_110);  add_109 = add_110 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:544 in forward, code: x = self.conv_1x1(x)
        convolution_50: "f32[1, 128, 8, 8]" = torch.ops.aten.convolution.default(div_27, arg199_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_27 = arg199_1 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:551 in forward, code: x = x.reshape(B, C, num_patch_h, patch_h, num_patch_w, patch_w).permute(0, 1, 3, 5, 2, 4)
        view_36: "f32[1, 128, 4, 2, 4, 2]" = torch.ops.aten.reshape.default(convolution_50, [1, 128, 4, 2, 4, 2]);  convolution_50 = None
        permute_4: "f32[1, 128, 2, 2, 4, 4]" = torch.ops.aten.permute.default(view_36, [0, 1, 3, 5, 2, 4]);  view_36 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:552 in forward, code: x = x.reshape(B, C, -1, num_patches)
        clone_4: "f32[1, 128, 2, 2, 4, 4]" = torch.ops.aten.clone.default(permute_4, memory_format = torch.contiguous_format);  permute_4 = None
        view_37: "f32[1, 128, 4, 16]" = torch.ops.aten.reshape.default(clone_4, [1, 128, 4, 16]);  clone_4 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:67 in forward, code: return F.group_norm(x, self.num_groups, self.weight, self.bias, self.eps)
        view_38: "f32[1, 1, 128, 64]" = torch.ops.aten.reshape.default(view_37, [1, 1, 128, 64])
        var_mean_14 = torch.ops.aten.var_mean.correction(view_38, [2, 3], correction = 0, keepdim = True)
        getitem_46: "f32[1, 1, 1, 1]" = var_mean_14[0]
        getitem_47: "f32[1, 1, 1, 1]" = var_mean_14[1];  var_mean_14 = None
        sub_44: "f32[1, 1, 128, 64]" = torch.ops.aten.sub.Tensor(view_38, getitem_47);  view_38 = getitem_47 = None
        add_111: "f32[1, 1, 1, 1]" = torch.ops.aten.add.Tensor(getitem_46, 1e-05);  getitem_46 = None
        rsqrt_38: "f32[1, 1, 1, 1]" = torch.ops.aten.rsqrt.default(add_111);  add_111 = None
        mul_88: "f32[1, 1, 128, 64]" = torch.ops.aten.mul.Tensor(sub_44, rsqrt_38);  sub_44 = rsqrt_38 = None
        view_39: "f32[1, 128, 4, 16]" = torch.ops.aten.reshape.default(mul_88, [1, 128, 4, 16]);  mul_88 = None
        unsqueeze_276: "f32[1, 128]" = torch.ops.aten.unsqueeze.default(arg200_1, 0);  arg200_1 = None
        unsqueeze_277: "f32[1, 128, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_276, 2);  unsqueeze_276 = None
        unsqueeze_278: "f32[1, 128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_277, 3);  unsqueeze_277 = None
        mul_89: "f32[1, 128, 4, 16]" = torch.ops.aten.mul.Tensor(view_39, unsqueeze_278);  view_39 = unsqueeze_278 = None
        unsqueeze_279: "f32[1, 128]" = torch.ops.aten.unsqueeze.default(arg201_1, 0);  arg201_1 = None
        unsqueeze_280: "f32[1, 128, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_279, 2);  unsqueeze_279 = None
        unsqueeze_281: "f32[1, 128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_280, 3);  unsqueeze_280 = None
        add_112: "f32[1, 128, 4, 16]" = torch.ops.aten.add.Tensor(mul_89, unsqueeze_281);  mul_89 = unsqueeze_281 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:333 in _forward_self_attn, code: qkv = self.qkv_proj(x)
        convolution_51: "f32[1, 257, 4, 16]" = torch.ops.aten.convolution.default(add_112, arg202_1, arg203_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_112 = arg202_1 = arg203_1 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:338 in _forward_self_attn, code: query, key, value = qkv.split([1, self.embed_dim, self.embed_dim], dim=1)
        split_with_sizes_6 = torch.ops.aten.split_with_sizes.default(convolution_51, [1, 128, 128], 1);  convolution_51 = None
        getitem_48: "f32[1, 1, 4, 16]" = split_with_sizes_6[0]
        getitem_49: "f32[1, 128, 4, 16]" = split_with_sizes_6[1]
        getitem_50: "f32[1, 128, 4, 16]" = split_with_sizes_6[2];  split_with_sizes_6 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:350 in _forward_self_attn, code: out = F.relu(value) * context_vector.expand_as(value)
        relu_6: "f32[1, 128, 4, 16]" = torch.ops.aten.relu.default(getitem_50);  getitem_50 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_2 = torch.ops.prims.prepare_softmax_online.default(getitem_48, -1)

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:341 in _forward_self_attn, code: context_scores = F.softmax(query, dim=-1)
        getitem_73: "f32[1, 1, 4, 1]" = prepare_softmax_online_default_2[0]
        getitem_74: "f32[1, 1, 4, 1]" = prepare_softmax_online_default_2[1];  prepare_softmax_online_default_2 = None
        sub_tensor_2: "f32[1, 1, 4, 16]" = torch.ops.aten.sub.Tensor(getitem_48, getitem_73);  getitem_48 = getitem_73 = None
        exp_default_2: "f32[1, 1, 4, 16]" = torch.ops.aten.exp.default(sub_tensor_2);  sub_tensor_2 = None
        div_28: "f32[1, 1, 4, 16]" = torch.ops.aten.div.Tensor(exp_default_2, getitem_74);  exp_default_2 = getitem_74 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:346 in _forward_self_attn, code: context_vector = (key * context_scores).sum(dim=-1, keepdim=True)
        mul_90: "f32[1, 128, 4, 16]" = torch.ops.aten.mul.Tensor(getitem_49, div_28);  getitem_49 = div_28 = None
        sum_14: "f32[1, 128, 4, 1]" = torch.ops.aten.sum.dim_IntList(mul_90, [-1], True);  mul_90 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:350 in _forward_self_attn, code: out = F.relu(value) * context_vector.expand_as(value)
        expand_6: "f32[1, 128, 4, 16]" = torch.ops.aten.expand.default(sum_14, [1, 128, 4, 16]);  sum_14 = None
        mul_91: "f32[1, 128, 4, 16]" = torch.ops.aten.mul.Tensor(relu_6, expand_6);  relu_6 = expand_6 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:351 in _forward_self_attn, code: out = self.out_proj(out)
        convolution_52: "f32[1, 128, 4, 16]" = torch.ops.aten.convolution.default(mul_91, arg204_1, arg205_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_91 = arg204_1 = arg205_1 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:454 in forward, code: x = x + self.drop_path1(self.attn(self.norm1(x)))
        add_113: "f32[1, 128, 4, 16]" = torch.ops.aten.add.Tensor(view_37, convolution_52);  view_37 = convolution_52 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:67 in forward, code: return F.group_norm(x, self.num_groups, self.weight, self.bias, self.eps)
        view_40: "f32[1, 1, 128, 64]" = torch.ops.aten.reshape.default(add_113, [1, 1, 128, 64])
        var_mean_15 = torch.ops.aten.var_mean.correction(view_40, [2, 3], correction = 0, keepdim = True)
        getitem_51: "f32[1, 1, 1, 1]" = var_mean_15[0]
        getitem_52: "f32[1, 1, 1, 1]" = var_mean_15[1];  var_mean_15 = None
        sub_46: "f32[1, 1, 128, 64]" = torch.ops.aten.sub.Tensor(view_40, getitem_52);  view_40 = getitem_52 = None
        add_114: "f32[1, 1, 1, 1]" = torch.ops.aten.add.Tensor(getitem_51, 1e-05);  getitem_51 = None
        rsqrt_39: "f32[1, 1, 1, 1]" = torch.ops.aten.rsqrt.default(add_114);  add_114 = None
        mul_92: "f32[1, 1, 128, 64]" = torch.ops.aten.mul.Tensor(sub_46, rsqrt_39);  sub_46 = rsqrt_39 = None
        view_41: "f32[1, 128, 4, 16]" = torch.ops.aten.reshape.default(mul_92, [1, 128, 4, 16]);  mul_92 = None
        unsqueeze_282: "f32[1, 128]" = torch.ops.aten.unsqueeze.default(arg206_1, 0);  arg206_1 = None
        unsqueeze_283: "f32[1, 128, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_282, 2);  unsqueeze_282 = None
        unsqueeze_284: "f32[1, 128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_283, 3);  unsqueeze_283 = None
        mul_93: "f32[1, 128, 4, 16]" = torch.ops.aten.mul.Tensor(view_41, unsqueeze_284);  view_41 = unsqueeze_284 = None
        unsqueeze_285: "f32[1, 128]" = torch.ops.aten.unsqueeze.default(arg207_1, 0);  arg207_1 = None
        unsqueeze_286: "f32[1, 128, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_285, 2);  unsqueeze_285 = None
        unsqueeze_287: "f32[1, 128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_286, 3);  unsqueeze_286 = None
        add_115: "f32[1, 128, 4, 16]" = torch.ops.aten.add.Tensor(mul_93, unsqueeze_287);  mul_93 = unsqueeze_287 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:243 in forward, code: x = self.fc1(x)
        convolution_53: "f32[1, 256, 4, 16]" = torch.ops.aten.convolution.default(add_115, arg208_1, arg209_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_115 = arg208_1 = arg209_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:245 in forward, code: x = self.act(x)
        neg_22: "f32[1, 256, 4, 16]" = torch.ops.aten.neg.default(convolution_53)
        exp_29: "f32[1, 256, 4, 16]" = torch.ops.aten.exp.default(neg_22);  neg_22 = None
        add_116: "f32[1, 256, 4, 16]" = torch.ops.aten.add.Tensor(exp_29, 1);  exp_29 = None
        div_29: "f32[1, 256, 4, 16]" = torch.ops.aten.div.Tensor(convolution_53, add_116);  convolution_53 = add_116 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:247 in forward, code: x = self.fc2(x)
        convolution_54: "f32[1, 128, 4, 16]" = torch.ops.aten.convolution.default(div_29, arg210_1, arg211_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_29 = arg210_1 = arg211_1 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:463 in forward, code: x = x + self.drop_path2(self.mlp(self.norm2(x)))
        add_117: "f32[1, 128, 4, 16]" = torch.ops.aten.add.Tensor(add_113, convolution_54);  add_113 = convolution_54 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:67 in forward, code: return F.group_norm(x, self.num_groups, self.weight, self.bias, self.eps)
        view_42: "f32[1, 1, 128, 64]" = torch.ops.aten.reshape.default(add_117, [1, 1, 128, 64])
        var_mean_16 = torch.ops.aten.var_mean.correction(view_42, [2, 3], correction = 0, keepdim = True)
        getitem_53: "f32[1, 1, 1, 1]" = var_mean_16[0]
        getitem_54: "f32[1, 1, 1, 1]" = var_mean_16[1];  var_mean_16 = None
        sub_47: "f32[1, 1, 128, 64]" = torch.ops.aten.sub.Tensor(view_42, getitem_54);  view_42 = getitem_54 = None
        add_118: "f32[1, 1, 1, 1]" = torch.ops.aten.add.Tensor(getitem_53, 1e-05);  getitem_53 = None
        rsqrt_40: "f32[1, 1, 1, 1]" = torch.ops.aten.rsqrt.default(add_118);  add_118 = None
        mul_94: "f32[1, 1, 128, 64]" = torch.ops.aten.mul.Tensor(sub_47, rsqrt_40);  sub_47 = rsqrt_40 = None
        view_43: "f32[1, 128, 4, 16]" = torch.ops.aten.reshape.default(mul_94, [1, 128, 4, 16]);  mul_94 = None
        unsqueeze_288: "f32[1, 128]" = torch.ops.aten.unsqueeze.default(arg212_1, 0);  arg212_1 = None
        unsqueeze_289: "f32[1, 128, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_288, 2);  unsqueeze_288 = None
        unsqueeze_290: "f32[1, 128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_289, 3);  unsqueeze_289 = None
        mul_95: "f32[1, 128, 4, 16]" = torch.ops.aten.mul.Tensor(view_43, unsqueeze_290);  view_43 = unsqueeze_290 = None
        unsqueeze_291: "f32[1, 128]" = torch.ops.aten.unsqueeze.default(arg213_1, 0);  arg213_1 = None
        unsqueeze_292: "f32[1, 128, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_291, 2);  unsqueeze_291 = None
        unsqueeze_293: "f32[1, 128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_292, 3);  unsqueeze_292 = None
        add_119: "f32[1, 128, 4, 16]" = torch.ops.aten.add.Tensor(mul_95, unsqueeze_293);  mul_95 = unsqueeze_293 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:333 in _forward_self_attn, code: qkv = self.qkv_proj(x)
        convolution_55: "f32[1, 257, 4, 16]" = torch.ops.aten.convolution.default(add_119, arg214_1, arg215_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_119 = arg214_1 = arg215_1 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:338 in _forward_self_attn, code: query, key, value = qkv.split([1, self.embed_dim, self.embed_dim], dim=1)
        split_with_sizes_7 = torch.ops.aten.split_with_sizes.default(convolution_55, [1, 128, 128], 1);  convolution_55 = None
        getitem_55: "f32[1, 1, 4, 16]" = split_with_sizes_7[0]
        getitem_56: "f32[1, 128, 4, 16]" = split_with_sizes_7[1]
        getitem_57: "f32[1, 128, 4, 16]" = split_with_sizes_7[2];  split_with_sizes_7 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:350 in _forward_self_attn, code: out = F.relu(value) * context_vector.expand_as(value)
        relu_7: "f32[1, 128, 4, 16]" = torch.ops.aten.relu.default(getitem_57);  getitem_57 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_1 = torch.ops.prims.prepare_softmax_online.default(getitem_55, -1)

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:341 in _forward_self_attn, code: context_scores = F.softmax(query, dim=-1)
        getitem_71: "f32[1, 1, 4, 1]" = prepare_softmax_online_default_1[0]
        getitem_72: "f32[1, 1, 4, 1]" = prepare_softmax_online_default_1[1];  prepare_softmax_online_default_1 = None
        sub_tensor_1: "f32[1, 1, 4, 16]" = torch.ops.aten.sub.Tensor(getitem_55, getitem_71);  getitem_55 = getitem_71 = None
        exp_default_1: "f32[1, 1, 4, 16]" = torch.ops.aten.exp.default(sub_tensor_1);  sub_tensor_1 = None
        div_30: "f32[1, 1, 4, 16]" = torch.ops.aten.div.Tensor(exp_default_1, getitem_72);  exp_default_1 = getitem_72 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:346 in _forward_self_attn, code: context_vector = (key * context_scores).sum(dim=-1, keepdim=True)
        mul_96: "f32[1, 128, 4, 16]" = torch.ops.aten.mul.Tensor(getitem_56, div_30);  getitem_56 = div_30 = None
        sum_16: "f32[1, 128, 4, 1]" = torch.ops.aten.sum.dim_IntList(mul_96, [-1], True);  mul_96 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:350 in _forward_self_attn, code: out = F.relu(value) * context_vector.expand_as(value)
        expand_7: "f32[1, 128, 4, 16]" = torch.ops.aten.expand.default(sum_16, [1, 128, 4, 16]);  sum_16 = None
        mul_97: "f32[1, 128, 4, 16]" = torch.ops.aten.mul.Tensor(relu_7, expand_7);  relu_7 = expand_7 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:351 in _forward_self_attn, code: out = self.out_proj(out)
        convolution_56: "f32[1, 128, 4, 16]" = torch.ops.aten.convolution.default(mul_97, arg216_1, arg217_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_97 = arg216_1 = arg217_1 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:454 in forward, code: x = x + self.drop_path1(self.attn(self.norm1(x)))
        add_120: "f32[1, 128, 4, 16]" = torch.ops.aten.add.Tensor(add_117, convolution_56);  add_117 = convolution_56 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:67 in forward, code: return F.group_norm(x, self.num_groups, self.weight, self.bias, self.eps)
        view_44: "f32[1, 1, 128, 64]" = torch.ops.aten.reshape.default(add_120, [1, 1, 128, 64])
        var_mean_17 = torch.ops.aten.var_mean.correction(view_44, [2, 3], correction = 0, keepdim = True)
        getitem_58: "f32[1, 1, 1, 1]" = var_mean_17[0]
        getitem_59: "f32[1, 1, 1, 1]" = var_mean_17[1];  var_mean_17 = None
        sub_49: "f32[1, 1, 128, 64]" = torch.ops.aten.sub.Tensor(view_44, getitem_59);  view_44 = getitem_59 = None
        add_121: "f32[1, 1, 1, 1]" = torch.ops.aten.add.Tensor(getitem_58, 1e-05);  getitem_58 = None
        rsqrt_41: "f32[1, 1, 1, 1]" = torch.ops.aten.rsqrt.default(add_121);  add_121 = None
        mul_98: "f32[1, 1, 128, 64]" = torch.ops.aten.mul.Tensor(sub_49, rsqrt_41);  sub_49 = rsqrt_41 = None
        view_45: "f32[1, 128, 4, 16]" = torch.ops.aten.reshape.default(mul_98, [1, 128, 4, 16]);  mul_98 = None
        unsqueeze_294: "f32[1, 128]" = torch.ops.aten.unsqueeze.default(arg218_1, 0);  arg218_1 = None
        unsqueeze_295: "f32[1, 128, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_294, 2);  unsqueeze_294 = None
        unsqueeze_296: "f32[1, 128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_295, 3);  unsqueeze_295 = None
        mul_99: "f32[1, 128, 4, 16]" = torch.ops.aten.mul.Tensor(view_45, unsqueeze_296);  view_45 = unsqueeze_296 = None
        unsqueeze_297: "f32[1, 128]" = torch.ops.aten.unsqueeze.default(arg219_1, 0);  arg219_1 = None
        unsqueeze_298: "f32[1, 128, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_297, 2);  unsqueeze_297 = None
        unsqueeze_299: "f32[1, 128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_298, 3);  unsqueeze_298 = None
        add_122: "f32[1, 128, 4, 16]" = torch.ops.aten.add.Tensor(mul_99, unsqueeze_299);  mul_99 = unsqueeze_299 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:243 in forward, code: x = self.fc1(x)
        convolution_57: "f32[1, 256, 4, 16]" = torch.ops.aten.convolution.default(add_122, arg220_1, arg221_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_122 = arg220_1 = arg221_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:245 in forward, code: x = self.act(x)
        neg_23: "f32[1, 256, 4, 16]" = torch.ops.aten.neg.default(convolution_57)
        exp_31: "f32[1, 256, 4, 16]" = torch.ops.aten.exp.default(neg_23);  neg_23 = None
        add_123: "f32[1, 256, 4, 16]" = torch.ops.aten.add.Tensor(exp_31, 1);  exp_31 = None
        div_31: "f32[1, 256, 4, 16]" = torch.ops.aten.div.Tensor(convolution_57, add_123);  convolution_57 = add_123 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:247 in forward, code: x = self.fc2(x)
        convolution_58: "f32[1, 128, 4, 16]" = torch.ops.aten.convolution.default(div_31, arg222_1, arg223_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_31 = arg222_1 = arg223_1 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:463 in forward, code: x = x + self.drop_path2(self.mlp(self.norm2(x)))
        add_124: "f32[1, 128, 4, 16]" = torch.ops.aten.add.Tensor(add_120, convolution_58);  add_120 = convolution_58 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:67 in forward, code: return F.group_norm(x, self.num_groups, self.weight, self.bias, self.eps)
        view_46: "f32[1, 1, 128, 64]" = torch.ops.aten.reshape.default(add_124, [1, 1, 128, 64])
        var_mean_18 = torch.ops.aten.var_mean.correction(view_46, [2, 3], correction = 0, keepdim = True)
        getitem_60: "f32[1, 1, 1, 1]" = var_mean_18[0]
        getitem_61: "f32[1, 1, 1, 1]" = var_mean_18[1];  var_mean_18 = None
        sub_50: "f32[1, 1, 128, 64]" = torch.ops.aten.sub.Tensor(view_46, getitem_61);  view_46 = getitem_61 = None
        add_125: "f32[1, 1, 1, 1]" = torch.ops.aten.add.Tensor(getitem_60, 1e-05);  getitem_60 = None
        rsqrt_42: "f32[1, 1, 1, 1]" = torch.ops.aten.rsqrt.default(add_125);  add_125 = None
        mul_100: "f32[1, 1, 128, 64]" = torch.ops.aten.mul.Tensor(sub_50, rsqrt_42);  sub_50 = rsqrt_42 = None
        view_47: "f32[1, 128, 4, 16]" = torch.ops.aten.reshape.default(mul_100, [1, 128, 4, 16]);  mul_100 = None
        unsqueeze_300: "f32[1, 128]" = torch.ops.aten.unsqueeze.default(arg224_1, 0);  arg224_1 = None
        unsqueeze_301: "f32[1, 128, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_300, 2);  unsqueeze_300 = None
        unsqueeze_302: "f32[1, 128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_301, 3);  unsqueeze_301 = None
        mul_101: "f32[1, 128, 4, 16]" = torch.ops.aten.mul.Tensor(view_47, unsqueeze_302);  view_47 = unsqueeze_302 = None
        unsqueeze_303: "f32[1, 128]" = torch.ops.aten.unsqueeze.default(arg225_1, 0);  arg225_1 = None
        unsqueeze_304: "f32[1, 128, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_303, 2);  unsqueeze_303 = None
        unsqueeze_305: "f32[1, 128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_304, 3);  unsqueeze_304 = None
        add_126: "f32[1, 128, 4, 16]" = torch.ops.aten.add.Tensor(mul_101, unsqueeze_305);  mul_101 = unsqueeze_305 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:333 in _forward_self_attn, code: qkv = self.qkv_proj(x)
        convolution_59: "f32[1, 257, 4, 16]" = torch.ops.aten.convolution.default(add_126, arg226_1, arg227_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_126 = arg226_1 = arg227_1 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:338 in _forward_self_attn, code: query, key, value = qkv.split([1, self.embed_dim, self.embed_dim], dim=1)
        split_with_sizes_8 = torch.ops.aten.split_with_sizes.default(convolution_59, [1, 128, 128], 1);  convolution_59 = None
        getitem_62: "f32[1, 1, 4, 16]" = split_with_sizes_8[0]
        getitem_63: "f32[1, 128, 4, 16]" = split_with_sizes_8[1]
        getitem_64: "f32[1, 128, 4, 16]" = split_with_sizes_8[2];  split_with_sizes_8 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:350 in _forward_self_attn, code: out = F.relu(value) * context_vector.expand_as(value)
        relu_8: "f32[1, 128, 4, 16]" = torch.ops.aten.relu.default(getitem_64);  getitem_64 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default = torch.ops.prims.prepare_softmax_online.default(getitem_62, -1)

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:341 in _forward_self_attn, code: context_scores = F.softmax(query, dim=-1)
        getitem_69: "f32[1, 1, 4, 1]" = prepare_softmax_online_default[0]
        getitem_70: "f32[1, 1, 4, 1]" = prepare_softmax_online_default[1];  prepare_softmax_online_default = None
        sub_tensor: "f32[1, 1, 4, 16]" = torch.ops.aten.sub.Tensor(getitem_62, getitem_69);  getitem_62 = getitem_69 = None
        exp_default: "f32[1, 1, 4, 16]" = torch.ops.aten.exp.default(sub_tensor);  sub_tensor = None
        div_32: "f32[1, 1, 4, 16]" = torch.ops.aten.div.Tensor(exp_default, getitem_70);  exp_default = getitem_70 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:346 in _forward_self_attn, code: context_vector = (key * context_scores).sum(dim=-1, keepdim=True)
        mul_102: "f32[1, 128, 4, 16]" = torch.ops.aten.mul.Tensor(getitem_63, div_32);  getitem_63 = div_32 = None
        sum_18: "f32[1, 128, 4, 1]" = torch.ops.aten.sum.dim_IntList(mul_102, [-1], True);  mul_102 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:350 in _forward_self_attn, code: out = F.relu(value) * context_vector.expand_as(value)
        expand_8: "f32[1, 128, 4, 16]" = torch.ops.aten.expand.default(sum_18, [1, 128, 4, 16]);  sum_18 = None
        mul_103: "f32[1, 128, 4, 16]" = torch.ops.aten.mul.Tensor(relu_8, expand_8);  relu_8 = expand_8 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:351 in _forward_self_attn, code: out = self.out_proj(out)
        convolution_60: "f32[1, 128, 4, 16]" = torch.ops.aten.convolution.default(mul_103, arg228_1, arg229_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_103 = arg228_1 = arg229_1 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:454 in forward, code: x = x + self.drop_path1(self.attn(self.norm1(x)))
        add_127: "f32[1, 128, 4, 16]" = torch.ops.aten.add.Tensor(add_124, convolution_60);  add_124 = convolution_60 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:67 in forward, code: return F.group_norm(x, self.num_groups, self.weight, self.bias, self.eps)
        view_48: "f32[1, 1, 128, 64]" = torch.ops.aten.reshape.default(add_127, [1, 1, 128, 64])
        var_mean_19 = torch.ops.aten.var_mean.correction(view_48, [2, 3], correction = 0, keepdim = True)
        getitem_65: "f32[1, 1, 1, 1]" = var_mean_19[0]
        getitem_66: "f32[1, 1, 1, 1]" = var_mean_19[1];  var_mean_19 = None
        sub_52: "f32[1, 1, 128, 64]" = torch.ops.aten.sub.Tensor(view_48, getitem_66);  view_48 = getitem_66 = None
        add_128: "f32[1, 1, 1, 1]" = torch.ops.aten.add.Tensor(getitem_65, 1e-05);  getitem_65 = None
        rsqrt_43: "f32[1, 1, 1, 1]" = torch.ops.aten.rsqrt.default(add_128);  add_128 = None
        mul_104: "f32[1, 1, 128, 64]" = torch.ops.aten.mul.Tensor(sub_52, rsqrt_43);  sub_52 = rsqrt_43 = None
        view_49: "f32[1, 128, 4, 16]" = torch.ops.aten.reshape.default(mul_104, [1, 128, 4, 16]);  mul_104 = None
        unsqueeze_306: "f32[1, 128]" = torch.ops.aten.unsqueeze.default(arg230_1, 0);  arg230_1 = None
        unsqueeze_307: "f32[1, 128, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_306, 2);  unsqueeze_306 = None
        unsqueeze_308: "f32[1, 128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_307, 3);  unsqueeze_307 = None
        mul_105: "f32[1, 128, 4, 16]" = torch.ops.aten.mul.Tensor(view_49, unsqueeze_308);  view_49 = unsqueeze_308 = None
        unsqueeze_309: "f32[1, 128]" = torch.ops.aten.unsqueeze.default(arg231_1, 0);  arg231_1 = None
        unsqueeze_310: "f32[1, 128, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_309, 2);  unsqueeze_309 = None
        unsqueeze_311: "f32[1, 128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_310, 3);  unsqueeze_310 = None
        add_129: "f32[1, 128, 4, 16]" = torch.ops.aten.add.Tensor(mul_105, unsqueeze_311);  mul_105 = unsqueeze_311 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:243 in forward, code: x = self.fc1(x)
        convolution_61: "f32[1, 256, 4, 16]" = torch.ops.aten.convolution.default(add_129, arg232_1, arg233_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_129 = arg232_1 = arg233_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:245 in forward, code: x = self.act(x)
        neg_24: "f32[1, 256, 4, 16]" = torch.ops.aten.neg.default(convolution_61)
        exp_33: "f32[1, 256, 4, 16]" = torch.ops.aten.exp.default(neg_24);  neg_24 = None
        add_130: "f32[1, 256, 4, 16]" = torch.ops.aten.add.Tensor(exp_33, 1);  exp_33 = None
        div_33: "f32[1, 256, 4, 16]" = torch.ops.aten.div.Tensor(convolution_61, add_130);  convolution_61 = add_130 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:247 in forward, code: x = self.fc2(x)
        convolution_62: "f32[1, 128, 4, 16]" = torch.ops.aten.convolution.default(div_33, arg234_1, arg235_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  div_33 = arg234_1 = arg235_1 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:463 in forward, code: x = x + self.drop_path2(self.mlp(self.norm2(x)))
        add_131: "f32[1, 128, 4, 16]" = torch.ops.aten.add.Tensor(add_127, convolution_62);  add_127 = convolution_62 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:67 in forward, code: return F.group_norm(x, self.num_groups, self.weight, self.bias, self.eps)
        view_50: "f32[1, 1, 128, 64]" = torch.ops.aten.reshape.default(add_131, [1, 1, 128, 64]);  add_131 = None
        var_mean_20 = torch.ops.aten.var_mean.correction(view_50, [2, 3], correction = 0, keepdim = True)
        getitem_67: "f32[1, 1, 1, 1]" = var_mean_20[0]
        getitem_68: "f32[1, 1, 1, 1]" = var_mean_20[1];  var_mean_20 = None
        sub_53: "f32[1, 1, 128, 64]" = torch.ops.aten.sub.Tensor(view_50, getitem_68);  view_50 = getitem_68 = None
        add_132: "f32[1, 1, 1, 1]" = torch.ops.aten.add.Tensor(getitem_67, 1e-05);  getitem_67 = None
        rsqrt_44: "f32[1, 1, 1, 1]" = torch.ops.aten.rsqrt.default(add_132);  add_132 = None
        mul_106: "f32[1, 1, 128, 64]" = torch.ops.aten.mul.Tensor(sub_53, rsqrt_44);  sub_53 = rsqrt_44 = None
        view_51: "f32[1, 128, 4, 16]" = torch.ops.aten.reshape.default(mul_106, [1, 128, 4, 16]);  mul_106 = None
        unsqueeze_312: "f32[1, 128]" = torch.ops.aten.unsqueeze.default(arg236_1, 0);  arg236_1 = None
        unsqueeze_313: "f32[1, 128, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_312, 2);  unsqueeze_312 = None
        unsqueeze_314: "f32[1, 128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_313, 3);  unsqueeze_313 = None
        mul_107: "f32[1, 128, 4, 16]" = torch.ops.aten.mul.Tensor(view_51, unsqueeze_314);  view_51 = unsqueeze_314 = None
        unsqueeze_315: "f32[1, 128]" = torch.ops.aten.unsqueeze.default(arg237_1, 0);  arg237_1 = None
        unsqueeze_316: "f32[1, 128, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_315, 2);  unsqueeze_315 = None
        unsqueeze_317: "f32[1, 128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_316, 3);  unsqueeze_316 = None
        add_133: "f32[1, 128, 4, 16]" = torch.ops.aten.add.Tensor(mul_107, unsqueeze_317);  mul_107 = unsqueeze_317 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:564 in forward, code: x = x.reshape(B, C, patch_h, patch_w, num_patch_h, num_patch_w).permute(0, 1, 4, 2, 5, 3)
        view_52: "f32[1, 128, 2, 2, 4, 4]" = torch.ops.aten.reshape.default(add_133, [1, 128, 2, 2, 4, 4]);  add_133 = None
        permute_5: "f32[1, 128, 4, 2, 4, 2]" = torch.ops.aten.permute.default(view_52, [0, 1, 4, 2, 5, 3]);  view_52 = None

        # File: /workspace/work/survey/deps/timm/models/mobilevit.py:565 in forward, code: x = x.reshape(B, C, num_patch_h * patch_h, num_patch_w * patch_w)
        clone_5: "f32[1, 128, 4, 2, 4, 2]" = torch.ops.aten.clone.default(permute_5, memory_format = torch.contiguous_format);  permute_5 = None
        view_53: "f32[1, 128, 8, 8]" = torch.ops.aten.reshape.default(clone_5, [1, 128, 8, 8]);  clone_5 = None

        # File: /workspace/work/survey/deps/timm/layers/conv_bn_act.py:93 in forward, code: x = self.conv(x)
        convolution_63: "f32[1, 256, 8, 8]" = torch.ops.aten.convolution.default(view_53, arg238_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  view_53 = arg238_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm_act.py:136 in forward, code: x = F.batch_norm(
        unsqueeze_318: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg239_1, -1);  arg239_1 = None
        unsqueeze_319: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_318, -1);  unsqueeze_318 = None
        sub_54: "f32[1, 256, 8, 8]" = torch.ops.aten.sub.Tensor(convolution_63, unsqueeze_319);  convolution_63 = unsqueeze_319 = None
        add_134: "f32[256]" = torch.ops.aten.add.Tensor(arg240_1, 1e-05);  arg240_1 = None
        rsqrt_45: "f32[256]" = torch.ops.aten.rsqrt.default(add_134);  add_134 = None
        unsqueeze_320: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_45, -1);  rsqrt_45 = None
        unsqueeze_321: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_320, -1);  unsqueeze_320 = None
        mul_108: "f32[1, 256, 8, 8]" = torch.ops.aten.mul.Tensor(sub_54, unsqueeze_321);  sub_54 = unsqueeze_321 = None
        unsqueeze_322: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg241_1, -1);  arg241_1 = None
        unsqueeze_323: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_322, -1);  unsqueeze_322 = None
        mul_109: "f32[1, 256, 8, 8]" = torch.ops.aten.mul.Tensor(mul_108, unsqueeze_323);  mul_108 = unsqueeze_323 = None
        unsqueeze_324: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg242_1, -1);  arg242_1 = None
        unsqueeze_325: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_324, -1);  unsqueeze_324 = None
        add_135: "f32[1, 256, 8, 8]" = torch.ops.aten.add.Tensor(mul_109, unsqueeze_325);  mul_109 = unsqueeze_325 = None

        # File: /workspace/work/survey/deps/timm/layers/adaptive_avgmax_pool.py:172 in forward, code: x = self.pool(x)
        mean: "f32[1, 256, 1, 1]" = torch.ops.aten.mean.dim(add_135, [-1, -2], True);  add_135 = None

        # File: /workspace/work/survey/deps/timm/layers/adaptive_avgmax_pool.py:173 in forward, code: x = self.flatten(x)
        view_54: "f32[1, 256]" = torch.ops.aten.reshape.default(mean, [1, 256]);  mean = None

        # File: /workspace/work/survey/deps/timm/layers/classifier.py:167 in forward, code: x = self.fc(x)
        permute_6: "f32[256, 1000]" = torch.ops.aten.permute.default(arg243_1, [1, 0]);  arg243_1 = None
        addmm: "f32[1, 1000]" = torch.ops.aten.addmm.default(arg244_1, view_54, permute_6);  arg244_1 = view_54 = permute_6 = None
        return (addmm,)

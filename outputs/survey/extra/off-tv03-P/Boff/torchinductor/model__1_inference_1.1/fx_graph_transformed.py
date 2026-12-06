class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[32, 3, 3, 3]", arg1_1: "f32[1, 3, 224, 224]", arg2_1: "f32[32]", arg3_1: "f32[32]", arg4_1: "f32[32]", arg5_1: "f32[32]", arg6_1: "f32[32, 1, 3, 3]", arg7_1: "f32[32]", arg8_1: "f32[32]", arg9_1: "f32[32]", arg10_1: "f32[32]", arg11_1: "f32[8, 32, 1, 1]", arg12_1: "f32[8]", arg13_1: "f32[32, 8, 1, 1]", arg14_1: "f32[32]", arg15_1: "f32[16, 32, 1, 1]", arg16_1: "f32[16]", arg17_1: "f32[16]", arg18_1: "f32[16]", arg19_1: "f32[16]", arg20_1: "f32[96, 16, 1, 1]", arg21_1: "f32[96]", arg22_1: "f32[96]", arg23_1: "f32[96]", arg24_1: "f32[96]", arg25_1: "f32[96, 1, 3, 3]", arg26_1: "f32[96]", arg27_1: "f32[96]", arg28_1: "f32[96]", arg29_1: "f32[96]", arg30_1: "f32[4, 96, 1, 1]", arg31_1: "f32[4]", arg32_1: "f32[96, 4, 1, 1]", arg33_1: "f32[96]", arg34_1: "f32[24, 96, 1, 1]", arg35_1: "f32[24]", arg36_1: "f32[24]", arg37_1: "f32[24]", arg38_1: "f32[24]", arg39_1: "f32[144, 24, 1, 1]", arg40_1: "f32[144]", arg41_1: "f32[144]", arg42_1: "f32[144]", arg43_1: "f32[144]", arg44_1: "f32[144, 1, 3, 3]", arg45_1: "f32[144]", arg46_1: "f32[144]", arg47_1: "f32[144]", arg48_1: "f32[144]", arg49_1: "f32[6, 144, 1, 1]", arg50_1: "f32[6]", arg51_1: "f32[144, 6, 1, 1]", arg52_1: "f32[144]", arg53_1: "f32[24, 144, 1, 1]", arg54_1: "f32[24]", arg55_1: "f32[24]", arg56_1: "f32[24]", arg57_1: "f32[24]", arg58_1: "f32[144, 24, 1, 1]", arg59_1: "f32[144]", arg60_1: "f32[144]", arg61_1: "f32[144]", arg62_1: "f32[144]", arg63_1: "f32[144, 1, 5, 5]", arg64_1: "f32[144]", arg65_1: "f32[144]", arg66_1: "f32[144]", arg67_1: "f32[144]", arg68_1: "f32[6, 144, 1, 1]", arg69_1: "f32[6]", arg70_1: "f32[144, 6, 1, 1]", arg71_1: "f32[144]", arg72_1: "f32[40, 144, 1, 1]", arg73_1: "f32[40]", arg74_1: "f32[40]", arg75_1: "f32[40]", arg76_1: "f32[40]", arg77_1: "f32[240, 40, 1, 1]", arg78_1: "f32[240]", arg79_1: "f32[240]", arg80_1: "f32[240]", arg81_1: "f32[240]", arg82_1: "f32[240, 1, 5, 5]", arg83_1: "f32[240]", arg84_1: "f32[240]", arg85_1: "f32[240]", arg86_1: "f32[240]", arg87_1: "f32[10, 240, 1, 1]", arg88_1: "f32[10]", arg89_1: "f32[240, 10, 1, 1]", arg90_1: "f32[240]", arg91_1: "f32[40, 240, 1, 1]", arg92_1: "f32[40]", arg93_1: "f32[40]", arg94_1: "f32[40]", arg95_1: "f32[40]", arg96_1: "f32[240, 40, 1, 1]", arg97_1: "f32[240]", arg98_1: "f32[240]", arg99_1: "f32[240]", arg100_1: "f32[240]", arg101_1: "f32[240, 1, 3, 3]", arg102_1: "f32[240]", arg103_1: "f32[240]", arg104_1: "f32[240]", arg105_1: "f32[240]", arg106_1: "f32[10, 240, 1, 1]", arg107_1: "f32[10]", arg108_1: "f32[240, 10, 1, 1]", arg109_1: "f32[240]", arg110_1: "f32[80, 240, 1, 1]", arg111_1: "f32[80]", arg112_1: "f32[80]", arg113_1: "f32[80]", arg114_1: "f32[80]", arg115_1: "f32[480, 80, 1, 1]", arg116_1: "f32[480]", arg117_1: "f32[480]", arg118_1: "f32[480]", arg119_1: "f32[480]", arg120_1: "f32[480, 1, 3, 3]", arg121_1: "f32[480]", arg122_1: "f32[480]", arg123_1: "f32[480]", arg124_1: "f32[480]", arg125_1: "f32[20, 480, 1, 1]", arg126_1: "f32[20]", arg127_1: "f32[480, 20, 1, 1]", arg128_1: "f32[480]", arg129_1: "f32[80, 480, 1, 1]", arg130_1: "f32[80]", arg131_1: "f32[80]", arg132_1: "f32[80]", arg133_1: "f32[80]", arg134_1: "f32[480, 80, 1, 1]", arg135_1: "f32[480]", arg136_1: "f32[480]", arg137_1: "f32[480]", arg138_1: "f32[480]", arg139_1: "f32[480, 1, 3, 3]", arg140_1: "f32[480]", arg141_1: "f32[480]", arg142_1: "f32[480]", arg143_1: "f32[480]", arg144_1: "f32[20, 480, 1, 1]", arg145_1: "f32[20]", arg146_1: "f32[480, 20, 1, 1]", arg147_1: "f32[480]", arg148_1: "f32[80, 480, 1, 1]", arg149_1: "f32[80]", arg150_1: "f32[80]", arg151_1: "f32[80]", arg152_1: "f32[80]", arg153_1: "f32[480, 80, 1, 1]", arg154_1: "f32[480]", arg155_1: "f32[480]", arg156_1: "f32[480]", arg157_1: "f32[480]", arg158_1: "f32[480, 1, 5, 5]", arg159_1: "f32[480]", arg160_1: "f32[480]", arg161_1: "f32[480]", arg162_1: "f32[480]", arg163_1: "f32[20, 480, 1, 1]", arg164_1: "f32[20]", arg165_1: "f32[480, 20, 1, 1]", arg166_1: "f32[480]", arg167_1: "f32[112, 480, 1, 1]", arg168_1: "f32[112]", arg169_1: "f32[112]", arg170_1: "f32[112]", arg171_1: "f32[112]", arg172_1: "f32[672, 112, 1, 1]", arg173_1: "f32[672]", arg174_1: "f32[672]", arg175_1: "f32[672]", arg176_1: "f32[672]", arg177_1: "f32[672, 1, 5, 5]", arg178_1: "f32[672]", arg179_1: "f32[672]", arg180_1: "f32[672]", arg181_1: "f32[672]", arg182_1: "f32[28, 672, 1, 1]", arg183_1: "f32[28]", arg184_1: "f32[672, 28, 1, 1]", arg185_1: "f32[672]", arg186_1: "f32[112, 672, 1, 1]", arg187_1: "f32[112]", arg188_1: "f32[112]", arg189_1: "f32[112]", arg190_1: "f32[112]", arg191_1: "f32[672, 112, 1, 1]", arg192_1: "f32[672]", arg193_1: "f32[672]", arg194_1: "f32[672]", arg195_1: "f32[672]", arg196_1: "f32[672, 1, 5, 5]", arg197_1: "f32[672]", arg198_1: "f32[672]", arg199_1: "f32[672]", arg200_1: "f32[672]", arg201_1: "f32[28, 672, 1, 1]", arg202_1: "f32[28]", arg203_1: "f32[672, 28, 1, 1]", arg204_1: "f32[672]", arg205_1: "f32[112, 672, 1, 1]", arg206_1: "f32[112]", arg207_1: "f32[112]", arg208_1: "f32[112]", arg209_1: "f32[112]", arg210_1: "f32[672, 112, 1, 1]", arg211_1: "f32[672]", arg212_1: "f32[672]", arg213_1: "f32[672]", arg214_1: "f32[672]", arg215_1: "f32[672, 1, 5, 5]", arg216_1: "f32[672]", arg217_1: "f32[672]", arg218_1: "f32[672]", arg219_1: "f32[672]", arg220_1: "f32[28, 672, 1, 1]", arg221_1: "f32[28]", arg222_1: "f32[672, 28, 1, 1]", arg223_1: "f32[672]", arg224_1: "f32[192, 672, 1, 1]", arg225_1: "f32[192]", arg226_1: "f32[192]", arg227_1: "f32[192]", arg228_1: "f32[192]", arg229_1: "f32[1152, 192, 1, 1]", arg230_1: "f32[1152]", arg231_1: "f32[1152]", arg232_1: "f32[1152]", arg233_1: "f32[1152]", arg234_1: "f32[1152, 1, 5, 5]", arg235_1: "f32[1152]", arg236_1: "f32[1152]", arg237_1: "f32[1152]", arg238_1: "f32[1152]", arg239_1: "f32[48, 1152, 1, 1]", arg240_1: "f32[48]", arg241_1: "f32[1152, 48, 1, 1]", arg242_1: "f32[1152]", arg243_1: "f32[192, 1152, 1, 1]", arg244_1: "f32[192]", arg245_1: "f32[192]", arg246_1: "f32[192]", arg247_1: "f32[192]", arg248_1: "f32[1152, 192, 1, 1]", arg249_1: "f32[1152]", arg250_1: "f32[1152]", arg251_1: "f32[1152]", arg252_1: "f32[1152]", arg253_1: "f32[1152, 1, 5, 5]", arg254_1: "f32[1152]", arg255_1: "f32[1152]", arg256_1: "f32[1152]", arg257_1: "f32[1152]", arg258_1: "f32[48, 1152, 1, 1]", arg259_1: "f32[48]", arg260_1: "f32[1152, 48, 1, 1]", arg261_1: "f32[1152]", arg262_1: "f32[192, 1152, 1, 1]", arg263_1: "f32[192]", arg264_1: "f32[192]", arg265_1: "f32[192]", arg266_1: "f32[192]", arg267_1: "f32[1152, 192, 1, 1]", arg268_1: "f32[1152]", arg269_1: "f32[1152]", arg270_1: "f32[1152]", arg271_1: "f32[1152]", arg272_1: "f32[1152, 1, 5, 5]", arg273_1: "f32[1152]", arg274_1: "f32[1152]", arg275_1: "f32[1152]", arg276_1: "f32[1152]", arg277_1: "f32[48, 1152, 1, 1]", arg278_1: "f32[48]", arg279_1: "f32[1152, 48, 1, 1]", arg280_1: "f32[1152]", arg281_1: "f32[192, 1152, 1, 1]", arg282_1: "f32[192]", arg283_1: "f32[192]", arg284_1: "f32[192]", arg285_1: "f32[192]", arg286_1: "f32[1152, 192, 1, 1]", arg287_1: "f32[1152]", arg288_1: "f32[1152]", arg289_1: "f32[1152]", arg290_1: "f32[1152]", arg291_1: "f32[1152, 1, 3, 3]", arg292_1: "f32[1152]", arg293_1: "f32[1152]", arg294_1: "f32[1152]", arg295_1: "f32[1152]", arg296_1: "f32[48, 1152, 1, 1]", arg297_1: "f32[48]", arg298_1: "f32[1152, 48, 1, 1]", arg299_1: "f32[1152]", arg300_1: "f32[320, 1152, 1, 1]", arg301_1: "f32[320]", arg302_1: "f32[320]", arg303_1: "f32[320]", arg304_1: "f32[320]", arg305_1: "f32[1280, 320, 1, 1]", arg306_1: "f32[1280]", arg307_1: "f32[1280]", arg308_1: "f32[1280]", arg309_1: "f32[1280]", arg310_1: "f32[1000, 1280]", arg311_1: "f32[1000]"):
        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:334 in _forward_impl, code: x = self.features(x)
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
        neg: "f32[1, 32, 112, 112]" = torch.ops.aten.neg.default(add_1)
        exp: "f32[1, 32, 112, 112]" = torch.ops.aten.exp.default(neg);  neg = None
        add_2: "f32[1, 32, 112, 112]" = torch.ops.aten.add.Tensor(exp, 1);  exp = None
        div: "f32[1, 32, 112, 112]" = torch.ops.aten.div.Tensor(add_1, add_2);  add_1 = add_2 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_1: "f32[1, 32, 112, 112]" = torch.ops.aten.convolution.default(div, arg6_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 32);  div = arg6_1 = None
        unsqueeze_8: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg7_1, -1);  arg7_1 = None
        unsqueeze_9: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_8, -1);  unsqueeze_8 = None
        sub_1: "f32[1, 32, 112, 112]" = torch.ops.aten.sub.Tensor(convolution_1, unsqueeze_9);  convolution_1 = unsqueeze_9 = None
        add_3: "f32[32]" = torch.ops.aten.add.Tensor(arg8_1, 1e-05);  arg8_1 = None
        rsqrt_1: "f32[32]" = torch.ops.aten.rsqrt.default(add_3);  add_3 = None
        unsqueeze_10: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_1, -1);  rsqrt_1 = None
        unsqueeze_11: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_10, -1);  unsqueeze_10 = None
        mul_2: "f32[1, 32, 112, 112]" = torch.ops.aten.mul.Tensor(sub_1, unsqueeze_11);  sub_1 = unsqueeze_11 = None
        unsqueeze_12: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg9_1, -1);  arg9_1 = None
        unsqueeze_13: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_12, -1);  unsqueeze_12 = None
        mul_3: "f32[1, 32, 112, 112]" = torch.ops.aten.mul.Tensor(mul_2, unsqueeze_13);  mul_2 = unsqueeze_13 = None
        unsqueeze_14: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg10_1, -1);  arg10_1 = None
        unsqueeze_15: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_14, -1);  unsqueeze_14 = None
        add_4: "f32[1, 32, 112, 112]" = torch.ops.aten.add.Tensor(mul_3, unsqueeze_15);  mul_3 = unsqueeze_15 = None
        neg_1: "f32[1, 32, 112, 112]" = torch.ops.aten.neg.default(add_4)
        exp_1: "f32[1, 32, 112, 112]" = torch.ops.aten.exp.default(neg_1);  neg_1 = None
        add_5: "f32[1, 32, 112, 112]" = torch.ops.aten.add.Tensor(exp_1, 1);  exp_1 = None
        div_1: "f32[1, 32, 112, 112]" = torch.ops.aten.div.Tensor(add_4, add_5);  add_4 = add_5 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean: "f32[1, 32, 1, 1]" = torch.ops.aten.mean.dim(div_1, [-1, -2], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view: "f32[1, 32]" = torch.ops.aten.reshape.default(mean, [1, 32]);  mean = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_16: "f32[1, 1, 32]" = torch.ops.aten.unsqueeze.default(view, 1);  view = None
        view_1: "f32[8, 32]" = torch.ops.aten.reshape.default(arg11_1, [8, 32]);  arg11_1 = None
        mul_4: "f32[1, 8, 32]" = torch.ops.aten.mul.Tensor(unsqueeze_16, view_1);  unsqueeze_16 = view_1 = None
        sum_1: "f32[1, 8]" = torch.ops.aten.sum.dim_IntList(mul_4, [-1]);  mul_4 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_6: "f32[1, 8]" = torch.ops.aten.add.Tensor(sum_1, arg12_1);  sum_1 = arg12_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_17: "f32[1, 8, 1]" = torch.ops.aten.unsqueeze.default(add_6, 2);  add_6 = None
        unsqueeze_18: "f32[1, 8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_17, 3);  unsqueeze_17 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        neg_2: "f32[1, 8, 1, 1]" = torch.ops.aten.neg.default(unsqueeze_18)
        exp_2: "f32[1, 8, 1, 1]" = torch.ops.aten.exp.default(neg_2);  neg_2 = None
        add_7: "f32[1, 8, 1, 1]" = torch.ops.aten.add.Tensor(exp_2, 1);  exp_2 = None
        div_2: "f32[1, 8, 1, 1]" = torch.ops.aten.div.Tensor(unsqueeze_18, add_7);  unsqueeze_18 = add_7 = None
        squeeze: "f32[1, 8, 1]" = torch.ops.aten.squeeze.dim(div_2, 3);  div_2 = None
        squeeze_1: "f32[1, 8]" = torch.ops.aten.squeeze.dim(squeeze, 2);  squeeze = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_25: "f32[1, 8, 1]" = torch.ops.aten.unsqueeze.default(squeeze_1, 2);  squeeze_1 = None
        unsqueeze_26: "f32[1, 8, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_25, 3);  unsqueeze_25 = None
        view_5: "f32[1, 8]" = torch.ops.aten.reshape.default(unsqueeze_26, [1, 8]);  unsqueeze_26 = None
        unsqueeze_27: "f32[1, 1, 8]" = torch.ops.aten.unsqueeze.default(view_5, 1);  view_5 = None
        view_4: "f32[32, 8]" = torch.ops.aten.reshape.default(arg13_1, [32, 8]);  arg13_1 = None
        mul_5: "f32[1, 32, 8]" = torch.ops.aten.mul.Tensor(unsqueeze_27, view_4);  unsqueeze_27 = view_4 = None
        sum_2: "f32[1, 32]" = torch.ops.aten.sum.dim_IntList(mul_5, [-1]);  mul_5 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_8: "f32[1, 32]" = torch.ops.aten.add.Tensor(sum_2, arg14_1);  sum_2 = arg14_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_28: "f32[1, 32, 1]" = torch.ops.aten.unsqueeze.default(add_8, 2);  add_8 = None
        unsqueeze_29: "f32[1, 32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_28, 3);  unsqueeze_28 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid: "f32[1, 32, 1, 1]" = torch.ops.aten.sigmoid.default(unsqueeze_29);  unsqueeze_29 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_6: "f32[1, 32, 112, 112]" = torch.ops.aten.mul.Tensor(sigmoid, div_1);  sigmoid = div_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_2: "f32[1, 16, 112, 112]" = torch.ops.aten.convolution.default(mul_6, arg15_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_6 = arg15_1 = None
        unsqueeze_30: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg16_1, -1);  arg16_1 = None
        unsqueeze_31: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_30, -1);  unsqueeze_30 = None
        sub_2: "f32[1, 16, 112, 112]" = torch.ops.aten.sub.Tensor(convolution_2, unsqueeze_31);  convolution_2 = unsqueeze_31 = None
        add_9: "f32[16]" = torch.ops.aten.add.Tensor(arg17_1, 1e-05);  arg17_1 = None
        rsqrt_2: "f32[16]" = torch.ops.aten.rsqrt.default(add_9);  add_9 = None
        unsqueeze_32: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_2, -1);  rsqrt_2 = None
        unsqueeze_33: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_32, -1);  unsqueeze_32 = None
        mul_7: "f32[1, 16, 112, 112]" = torch.ops.aten.mul.Tensor(sub_2, unsqueeze_33);  sub_2 = unsqueeze_33 = None
        unsqueeze_34: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg18_1, -1);  arg18_1 = None
        unsqueeze_35: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_34, -1);  unsqueeze_34 = None
        mul_8: "f32[1, 16, 112, 112]" = torch.ops.aten.mul.Tensor(mul_7, unsqueeze_35);  mul_7 = unsqueeze_35 = None
        unsqueeze_36: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg19_1, -1);  arg19_1 = None
        unsqueeze_37: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_36, -1);  unsqueeze_36 = None
        add_10: "f32[1, 16, 112, 112]" = torch.ops.aten.add.Tensor(mul_8, unsqueeze_37);  mul_8 = unsqueeze_37 = None
        convolution_3: "f32[1, 96, 112, 112]" = torch.ops.aten.convolution.default(add_10, arg20_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_10 = arg20_1 = None
        unsqueeze_38: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg21_1, -1);  arg21_1 = None
        unsqueeze_39: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_38, -1);  unsqueeze_38 = None
        sub_3: "f32[1, 96, 112, 112]" = torch.ops.aten.sub.Tensor(convolution_3, unsqueeze_39);  convolution_3 = unsqueeze_39 = None
        add_11: "f32[96]" = torch.ops.aten.add.Tensor(arg22_1, 1e-05);  arg22_1 = None
        rsqrt_3: "f32[96]" = torch.ops.aten.rsqrt.default(add_11);  add_11 = None
        unsqueeze_40: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_3, -1);  rsqrt_3 = None
        unsqueeze_41: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_40, -1);  unsqueeze_40 = None
        mul_9: "f32[1, 96, 112, 112]" = torch.ops.aten.mul.Tensor(sub_3, unsqueeze_41);  sub_3 = unsqueeze_41 = None
        unsqueeze_42: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg23_1, -1);  arg23_1 = None
        unsqueeze_43: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_42, -1);  unsqueeze_42 = None
        mul_10: "f32[1, 96, 112, 112]" = torch.ops.aten.mul.Tensor(mul_9, unsqueeze_43);  mul_9 = unsqueeze_43 = None
        unsqueeze_44: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg24_1, -1);  arg24_1 = None
        unsqueeze_45: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_44, -1);  unsqueeze_44 = None
        add_12: "f32[1, 96, 112, 112]" = torch.ops.aten.add.Tensor(mul_10, unsqueeze_45);  mul_10 = unsqueeze_45 = None
        neg_3: "f32[1, 96, 112, 112]" = torch.ops.aten.neg.default(add_12)
        exp_3: "f32[1, 96, 112, 112]" = torch.ops.aten.exp.default(neg_3);  neg_3 = None
        add_13: "f32[1, 96, 112, 112]" = torch.ops.aten.add.Tensor(exp_3, 1);  exp_3 = None
        div_3: "f32[1, 96, 112, 112]" = torch.ops.aten.div.Tensor(add_12, add_13);  add_12 = add_13 = None
        convolution_4: "f32[1, 96, 56, 56]" = torch.ops.aten.convolution.default(div_3, arg25_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 96);  div_3 = arg25_1 = None
        unsqueeze_46: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg26_1, -1);  arg26_1 = None
        unsqueeze_47: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_46, -1);  unsqueeze_46 = None
        sub_4: "f32[1, 96, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_4, unsqueeze_47);  convolution_4 = unsqueeze_47 = None
        add_14: "f32[96]" = torch.ops.aten.add.Tensor(arg27_1, 1e-05);  arg27_1 = None
        rsqrt_4: "f32[96]" = torch.ops.aten.rsqrt.default(add_14);  add_14 = None
        unsqueeze_48: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_4, -1);  rsqrt_4 = None
        unsqueeze_49: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_48, -1);  unsqueeze_48 = None
        mul_11: "f32[1, 96, 56, 56]" = torch.ops.aten.mul.Tensor(sub_4, unsqueeze_49);  sub_4 = unsqueeze_49 = None
        unsqueeze_50: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg28_1, -1);  arg28_1 = None
        unsqueeze_51: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_50, -1);  unsqueeze_50 = None
        mul_12: "f32[1, 96, 56, 56]" = torch.ops.aten.mul.Tensor(mul_11, unsqueeze_51);  mul_11 = unsqueeze_51 = None
        unsqueeze_52: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg29_1, -1);  arg29_1 = None
        unsqueeze_53: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_52, -1);  unsqueeze_52 = None
        add_15: "f32[1, 96, 56, 56]" = torch.ops.aten.add.Tensor(mul_12, unsqueeze_53);  mul_12 = unsqueeze_53 = None
        neg_4: "f32[1, 96, 56, 56]" = torch.ops.aten.neg.default(add_15)
        exp_4: "f32[1, 96, 56, 56]" = torch.ops.aten.exp.default(neg_4);  neg_4 = None
        add_16: "f32[1, 96, 56, 56]" = torch.ops.aten.add.Tensor(exp_4, 1);  exp_4 = None
        div_4: "f32[1, 96, 56, 56]" = torch.ops.aten.div.Tensor(add_15, add_16);  add_15 = add_16 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_1: "f32[1, 96, 1, 1]" = torch.ops.aten.mean.dim(div_4, [-1, -2], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_6: "f32[1, 96]" = torch.ops.aten.reshape.default(mean_1, [1, 96]);  mean_1 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_54: "f32[1, 1, 96]" = torch.ops.aten.unsqueeze.default(view_6, 1);  view_6 = None
        view_7: "f32[4, 96]" = torch.ops.aten.reshape.default(arg30_1, [4, 96]);  arg30_1 = None
        mul_13: "f32[1, 4, 96]" = torch.ops.aten.mul.Tensor(unsqueeze_54, view_7);  unsqueeze_54 = view_7 = None
        sum_3: "f32[1, 4]" = torch.ops.aten.sum.dim_IntList(mul_13, [-1]);  mul_13 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_17: "f32[1, 4]" = torch.ops.aten.add.Tensor(sum_3, arg31_1);  sum_3 = arg31_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_55: "f32[1, 4, 1]" = torch.ops.aten.unsqueeze.default(add_17, 2);  add_17 = None
        unsqueeze_56: "f32[1, 4, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_55, 3);  unsqueeze_55 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        neg_5: "f32[1, 4, 1, 1]" = torch.ops.aten.neg.default(unsqueeze_56)
        exp_5: "f32[1, 4, 1, 1]" = torch.ops.aten.exp.default(neg_5);  neg_5 = None
        add_18: "f32[1, 4, 1, 1]" = torch.ops.aten.add.Tensor(exp_5, 1);  exp_5 = None
        div_5: "f32[1, 4, 1, 1]" = torch.ops.aten.div.Tensor(unsqueeze_56, add_18);  unsqueeze_56 = add_18 = None
        squeeze_2: "f32[1, 4, 1]" = torch.ops.aten.squeeze.dim(div_5, 3);  div_5 = None
        squeeze_3: "f32[1, 4]" = torch.ops.aten.squeeze.dim(squeeze_2, 2);  squeeze_2 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_63: "f32[1, 4, 1]" = torch.ops.aten.unsqueeze.default(squeeze_3, 2);  squeeze_3 = None
        unsqueeze_64: "f32[1, 4, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_63, 3);  unsqueeze_63 = None
        view_11: "f32[1, 4]" = torch.ops.aten.reshape.default(unsqueeze_64, [1, 4]);  unsqueeze_64 = None
        unsqueeze_65: "f32[1, 1, 4]" = torch.ops.aten.unsqueeze.default(view_11, 1);  view_11 = None
        view_10: "f32[96, 4]" = torch.ops.aten.reshape.default(arg32_1, [96, 4]);  arg32_1 = None
        mul_14: "f32[1, 96, 4]" = torch.ops.aten.mul.Tensor(unsqueeze_65, view_10);  unsqueeze_65 = view_10 = None
        sum_4: "f32[1, 96]" = torch.ops.aten.sum.dim_IntList(mul_14, [-1]);  mul_14 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_19: "f32[1, 96]" = torch.ops.aten.add.Tensor(sum_4, arg33_1);  sum_4 = arg33_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_66: "f32[1, 96, 1]" = torch.ops.aten.unsqueeze.default(add_19, 2);  add_19 = None
        unsqueeze_67: "f32[1, 96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_66, 3);  unsqueeze_66 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_1: "f32[1, 96, 1, 1]" = torch.ops.aten.sigmoid.default(unsqueeze_67);  unsqueeze_67 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_15: "f32[1, 96, 56, 56]" = torch.ops.aten.mul.Tensor(sigmoid_1, div_4);  sigmoid_1 = div_4 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_5: "f32[1, 24, 56, 56]" = torch.ops.aten.convolution.default(mul_15, arg34_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_15 = arg34_1 = None
        unsqueeze_68: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg35_1, -1);  arg35_1 = None
        unsqueeze_69: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_68, -1);  unsqueeze_68 = None
        sub_5: "f32[1, 24, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_5, unsqueeze_69);  convolution_5 = unsqueeze_69 = None
        add_20: "f32[24]" = torch.ops.aten.add.Tensor(arg36_1, 1e-05);  arg36_1 = None
        rsqrt_5: "f32[24]" = torch.ops.aten.rsqrt.default(add_20);  add_20 = None
        unsqueeze_70: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_5, -1);  rsqrt_5 = None
        unsqueeze_71: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_70, -1);  unsqueeze_70 = None
        mul_16: "f32[1, 24, 56, 56]" = torch.ops.aten.mul.Tensor(sub_5, unsqueeze_71);  sub_5 = unsqueeze_71 = None
        unsqueeze_72: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg37_1, -1);  arg37_1 = None
        unsqueeze_73: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_72, -1);  unsqueeze_72 = None
        mul_17: "f32[1, 24, 56, 56]" = torch.ops.aten.mul.Tensor(mul_16, unsqueeze_73);  mul_16 = unsqueeze_73 = None
        unsqueeze_74: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg38_1, -1);  arg38_1 = None
        unsqueeze_75: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_74, -1);  unsqueeze_74 = None
        add_21: "f32[1, 24, 56, 56]" = torch.ops.aten.add.Tensor(mul_17, unsqueeze_75);  mul_17 = unsqueeze_75 = None
        convolution_6: "f32[1, 144, 56, 56]" = torch.ops.aten.convolution.default(add_21, arg39_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg39_1 = None
        unsqueeze_76: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(arg40_1, -1);  arg40_1 = None
        unsqueeze_77: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_76, -1);  unsqueeze_76 = None
        sub_6: "f32[1, 144, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_6, unsqueeze_77);  convolution_6 = unsqueeze_77 = None
        add_22: "f32[144]" = torch.ops.aten.add.Tensor(arg41_1, 1e-05);  arg41_1 = None
        rsqrt_6: "f32[144]" = torch.ops.aten.rsqrt.default(add_22);  add_22 = None
        unsqueeze_78: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_6, -1);  rsqrt_6 = None
        unsqueeze_79: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_78, -1);  unsqueeze_78 = None
        mul_18: "f32[1, 144, 56, 56]" = torch.ops.aten.mul.Tensor(sub_6, unsqueeze_79);  sub_6 = unsqueeze_79 = None
        unsqueeze_80: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(arg42_1, -1);  arg42_1 = None
        unsqueeze_81: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_80, -1);  unsqueeze_80 = None
        mul_19: "f32[1, 144, 56, 56]" = torch.ops.aten.mul.Tensor(mul_18, unsqueeze_81);  mul_18 = unsqueeze_81 = None
        unsqueeze_82: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(arg43_1, -1);  arg43_1 = None
        unsqueeze_83: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_82, -1);  unsqueeze_82 = None
        add_23: "f32[1, 144, 56, 56]" = torch.ops.aten.add.Tensor(mul_19, unsqueeze_83);  mul_19 = unsqueeze_83 = None
        neg_6: "f32[1, 144, 56, 56]" = torch.ops.aten.neg.default(add_23)
        exp_6: "f32[1, 144, 56, 56]" = torch.ops.aten.exp.default(neg_6);  neg_6 = None
        add_24: "f32[1, 144, 56, 56]" = torch.ops.aten.add.Tensor(exp_6, 1);  exp_6 = None
        div_6: "f32[1, 144, 56, 56]" = torch.ops.aten.div.Tensor(add_23, add_24);  add_23 = add_24 = None
        convolution_7: "f32[1, 144, 56, 56]" = torch.ops.aten.convolution.default(div_6, arg44_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 144);  div_6 = arg44_1 = None
        unsqueeze_84: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(arg45_1, -1);  arg45_1 = None
        unsqueeze_85: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_84, -1);  unsqueeze_84 = None
        sub_7: "f32[1, 144, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_7, unsqueeze_85);  convolution_7 = unsqueeze_85 = None
        add_25: "f32[144]" = torch.ops.aten.add.Tensor(arg46_1, 1e-05);  arg46_1 = None
        rsqrt_7: "f32[144]" = torch.ops.aten.rsqrt.default(add_25);  add_25 = None
        unsqueeze_86: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_7, -1);  rsqrt_7 = None
        unsqueeze_87: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_86, -1);  unsqueeze_86 = None
        mul_20: "f32[1, 144, 56, 56]" = torch.ops.aten.mul.Tensor(sub_7, unsqueeze_87);  sub_7 = unsqueeze_87 = None
        unsqueeze_88: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(arg47_1, -1);  arg47_1 = None
        unsqueeze_89: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_88, -1);  unsqueeze_88 = None
        mul_21: "f32[1, 144, 56, 56]" = torch.ops.aten.mul.Tensor(mul_20, unsqueeze_89);  mul_20 = unsqueeze_89 = None
        unsqueeze_90: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(arg48_1, -1);  arg48_1 = None
        unsqueeze_91: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_90, -1);  unsqueeze_90 = None
        add_26: "f32[1, 144, 56, 56]" = torch.ops.aten.add.Tensor(mul_21, unsqueeze_91);  mul_21 = unsqueeze_91 = None
        neg_7: "f32[1, 144, 56, 56]" = torch.ops.aten.neg.default(add_26)
        exp_7: "f32[1, 144, 56, 56]" = torch.ops.aten.exp.default(neg_7);  neg_7 = None
        add_27: "f32[1, 144, 56, 56]" = torch.ops.aten.add.Tensor(exp_7, 1);  exp_7 = None
        div_7: "f32[1, 144, 56, 56]" = torch.ops.aten.div.Tensor(add_26, add_27);  add_26 = add_27 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_2: "f32[1, 144, 1, 1]" = torch.ops.aten.mean.dim(div_7, [-1, -2], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_12: "f32[1, 144]" = torch.ops.aten.reshape.default(mean_2, [1, 144]);  mean_2 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_92: "f32[1, 1, 144]" = torch.ops.aten.unsqueeze.default(view_12, 1);  view_12 = None
        view_13: "f32[6, 144]" = torch.ops.aten.reshape.default(arg49_1, [6, 144]);  arg49_1 = None
        mul_22: "f32[1, 6, 144]" = torch.ops.aten.mul.Tensor(unsqueeze_92, view_13);  unsqueeze_92 = view_13 = None
        sum_5: "f32[1, 6]" = torch.ops.aten.sum.dim_IntList(mul_22, [-1]);  mul_22 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_28: "f32[1, 6]" = torch.ops.aten.add.Tensor(sum_5, arg50_1);  sum_5 = arg50_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_93: "f32[1, 6, 1]" = torch.ops.aten.unsqueeze.default(add_28, 2);  add_28 = None
        unsqueeze_94: "f32[1, 6, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_93, 3);  unsqueeze_93 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        neg_8: "f32[1, 6, 1, 1]" = torch.ops.aten.neg.default(unsqueeze_94)
        exp_8: "f32[1, 6, 1, 1]" = torch.ops.aten.exp.default(neg_8);  neg_8 = None
        add_29: "f32[1, 6, 1, 1]" = torch.ops.aten.add.Tensor(exp_8, 1);  exp_8 = None
        div_8: "f32[1, 6, 1, 1]" = torch.ops.aten.div.Tensor(unsqueeze_94, add_29);  unsqueeze_94 = add_29 = None
        squeeze_4: "f32[1, 6, 1]" = torch.ops.aten.squeeze.dim(div_8, 3);  div_8 = None
        squeeze_5: "f32[1, 6]" = torch.ops.aten.squeeze.dim(squeeze_4, 2);  squeeze_4 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_101: "f32[1, 6, 1]" = torch.ops.aten.unsqueeze.default(squeeze_5, 2);  squeeze_5 = None
        unsqueeze_102: "f32[1, 6, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_101, 3);  unsqueeze_101 = None
        view_17: "f32[1, 6]" = torch.ops.aten.reshape.default(unsqueeze_102, [1, 6]);  unsqueeze_102 = None
        unsqueeze_103: "f32[1, 1, 6]" = torch.ops.aten.unsqueeze.default(view_17, 1);  view_17 = None
        view_16: "f32[144, 6]" = torch.ops.aten.reshape.default(arg51_1, [144, 6]);  arg51_1 = None
        mul_23: "f32[1, 144, 6]" = torch.ops.aten.mul.Tensor(unsqueeze_103, view_16);  unsqueeze_103 = view_16 = None
        sum_6: "f32[1, 144]" = torch.ops.aten.sum.dim_IntList(mul_23, [-1]);  mul_23 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_30: "f32[1, 144]" = torch.ops.aten.add.Tensor(sum_6, arg52_1);  sum_6 = arg52_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_104: "f32[1, 144, 1]" = torch.ops.aten.unsqueeze.default(add_30, 2);  add_30 = None
        unsqueeze_105: "f32[1, 144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_104, 3);  unsqueeze_104 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_2: "f32[1, 144, 1, 1]" = torch.ops.aten.sigmoid.default(unsqueeze_105);  unsqueeze_105 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_24: "f32[1, 144, 56, 56]" = torch.ops.aten.mul.Tensor(sigmoid_2, div_7);  sigmoid_2 = div_7 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_8: "f32[1, 24, 56, 56]" = torch.ops.aten.convolution.default(mul_24, arg53_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_24 = arg53_1 = None
        unsqueeze_106: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg54_1, -1);  arg54_1 = None
        unsqueeze_107: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_106, -1);  unsqueeze_106 = None
        sub_8: "f32[1, 24, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_8, unsqueeze_107);  convolution_8 = unsqueeze_107 = None
        add_31: "f32[24]" = torch.ops.aten.add.Tensor(arg55_1, 1e-05);  arg55_1 = None
        rsqrt_8: "f32[24]" = torch.ops.aten.rsqrt.default(add_31);  add_31 = None
        unsqueeze_108: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_8, -1);  rsqrt_8 = None
        unsqueeze_109: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_108, -1);  unsqueeze_108 = None
        mul_25: "f32[1, 24, 56, 56]" = torch.ops.aten.mul.Tensor(sub_8, unsqueeze_109);  sub_8 = unsqueeze_109 = None
        unsqueeze_110: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg56_1, -1);  arg56_1 = None
        unsqueeze_111: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_110, -1);  unsqueeze_110 = None
        mul_26: "f32[1, 24, 56, 56]" = torch.ops.aten.mul.Tensor(mul_25, unsqueeze_111);  mul_25 = unsqueeze_111 = None
        unsqueeze_112: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg57_1, -1);  arg57_1 = None
        unsqueeze_113: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_112, -1);  unsqueeze_112 = None
        add_32: "f32[1, 24, 56, 56]" = torch.ops.aten.add.Tensor(mul_26, unsqueeze_113);  mul_26 = unsqueeze_113 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:168 in forward, code: result += input
        add_33: "f32[1, 24, 56, 56]" = torch.ops.aten.add.Tensor(add_32, add_21);  add_32 = add_21 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_9: "f32[1, 144, 56, 56]" = torch.ops.aten.convolution.default(add_33, arg58_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_33 = arg58_1 = None
        unsqueeze_114: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(arg59_1, -1);  arg59_1 = None
        unsqueeze_115: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_114, -1);  unsqueeze_114 = None
        sub_9: "f32[1, 144, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_9, unsqueeze_115);  convolution_9 = unsqueeze_115 = None
        add_34: "f32[144]" = torch.ops.aten.add.Tensor(arg60_1, 1e-05);  arg60_1 = None
        rsqrt_9: "f32[144]" = torch.ops.aten.rsqrt.default(add_34);  add_34 = None
        unsqueeze_116: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_9, -1);  rsqrt_9 = None
        unsqueeze_117: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_116, -1);  unsqueeze_116 = None
        mul_27: "f32[1, 144, 56, 56]" = torch.ops.aten.mul.Tensor(sub_9, unsqueeze_117);  sub_9 = unsqueeze_117 = None
        unsqueeze_118: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(arg61_1, -1);  arg61_1 = None
        unsqueeze_119: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_118, -1);  unsqueeze_118 = None
        mul_28: "f32[1, 144, 56, 56]" = torch.ops.aten.mul.Tensor(mul_27, unsqueeze_119);  mul_27 = unsqueeze_119 = None
        unsqueeze_120: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(arg62_1, -1);  arg62_1 = None
        unsqueeze_121: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_120, -1);  unsqueeze_120 = None
        add_35: "f32[1, 144, 56, 56]" = torch.ops.aten.add.Tensor(mul_28, unsqueeze_121);  mul_28 = unsqueeze_121 = None
        neg_9: "f32[1, 144, 56, 56]" = torch.ops.aten.neg.default(add_35)
        exp_9: "f32[1, 144, 56, 56]" = torch.ops.aten.exp.default(neg_9);  neg_9 = None
        add_36: "f32[1, 144, 56, 56]" = torch.ops.aten.add.Tensor(exp_9, 1);  exp_9 = None
        div_9: "f32[1, 144, 56, 56]" = torch.ops.aten.div.Tensor(add_35, add_36);  add_35 = add_36 = None
        convolution_10: "f32[1, 144, 28, 28]" = torch.ops.aten.convolution.default(div_9, arg63_1, None, [2, 2], [2, 2], [1, 1], False, [0, 0], 144);  div_9 = arg63_1 = None
        unsqueeze_122: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(arg64_1, -1);  arg64_1 = None
        unsqueeze_123: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_122, -1);  unsqueeze_122 = None
        sub_10: "f32[1, 144, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_10, unsqueeze_123);  convolution_10 = unsqueeze_123 = None
        add_37: "f32[144]" = torch.ops.aten.add.Tensor(arg65_1, 1e-05);  arg65_1 = None
        rsqrt_10: "f32[144]" = torch.ops.aten.rsqrt.default(add_37);  add_37 = None
        unsqueeze_124: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_10, -1);  rsqrt_10 = None
        unsqueeze_125: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_124, -1);  unsqueeze_124 = None
        mul_29: "f32[1, 144, 28, 28]" = torch.ops.aten.mul.Tensor(sub_10, unsqueeze_125);  sub_10 = unsqueeze_125 = None
        unsqueeze_126: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(arg66_1, -1);  arg66_1 = None
        unsqueeze_127: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_126, -1);  unsqueeze_126 = None
        mul_30: "f32[1, 144, 28, 28]" = torch.ops.aten.mul.Tensor(mul_29, unsqueeze_127);  mul_29 = unsqueeze_127 = None
        unsqueeze_128: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(arg67_1, -1);  arg67_1 = None
        unsqueeze_129: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_128, -1);  unsqueeze_128 = None
        add_38: "f32[1, 144, 28, 28]" = torch.ops.aten.add.Tensor(mul_30, unsqueeze_129);  mul_30 = unsqueeze_129 = None
        neg_10: "f32[1, 144, 28, 28]" = torch.ops.aten.neg.default(add_38)
        exp_10: "f32[1, 144, 28, 28]" = torch.ops.aten.exp.default(neg_10);  neg_10 = None
        add_39: "f32[1, 144, 28, 28]" = torch.ops.aten.add.Tensor(exp_10, 1);  exp_10 = None
        div_10: "f32[1, 144, 28, 28]" = torch.ops.aten.div.Tensor(add_38, add_39);  add_38 = add_39 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_3: "f32[1, 144, 1, 1]" = torch.ops.aten.mean.dim(div_10, [-1, -2], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_18: "f32[1, 144]" = torch.ops.aten.reshape.default(mean_3, [1, 144]);  mean_3 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_130: "f32[1, 1, 144]" = torch.ops.aten.unsqueeze.default(view_18, 1);  view_18 = None
        view_19: "f32[6, 144]" = torch.ops.aten.reshape.default(arg68_1, [6, 144]);  arg68_1 = None
        mul_31: "f32[1, 6, 144]" = torch.ops.aten.mul.Tensor(unsqueeze_130, view_19);  unsqueeze_130 = view_19 = None
        sum_7: "f32[1, 6]" = torch.ops.aten.sum.dim_IntList(mul_31, [-1]);  mul_31 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_40: "f32[1, 6]" = torch.ops.aten.add.Tensor(sum_7, arg69_1);  sum_7 = arg69_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_131: "f32[1, 6, 1]" = torch.ops.aten.unsqueeze.default(add_40, 2);  add_40 = None
        unsqueeze_132: "f32[1, 6, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_131, 3);  unsqueeze_131 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        neg_11: "f32[1, 6, 1, 1]" = torch.ops.aten.neg.default(unsqueeze_132)
        exp_11: "f32[1, 6, 1, 1]" = torch.ops.aten.exp.default(neg_11);  neg_11 = None
        add_41: "f32[1, 6, 1, 1]" = torch.ops.aten.add.Tensor(exp_11, 1);  exp_11 = None
        div_11: "f32[1, 6, 1, 1]" = torch.ops.aten.div.Tensor(unsqueeze_132, add_41);  unsqueeze_132 = add_41 = None
        squeeze_6: "f32[1, 6, 1]" = torch.ops.aten.squeeze.dim(div_11, 3);  div_11 = None
        squeeze_7: "f32[1, 6]" = torch.ops.aten.squeeze.dim(squeeze_6, 2);  squeeze_6 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_139: "f32[1, 6, 1]" = torch.ops.aten.unsqueeze.default(squeeze_7, 2);  squeeze_7 = None
        unsqueeze_140: "f32[1, 6, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_139, 3);  unsqueeze_139 = None
        view_23: "f32[1, 6]" = torch.ops.aten.reshape.default(unsqueeze_140, [1, 6]);  unsqueeze_140 = None
        unsqueeze_141: "f32[1, 1, 6]" = torch.ops.aten.unsqueeze.default(view_23, 1);  view_23 = None
        view_22: "f32[144, 6]" = torch.ops.aten.reshape.default(arg70_1, [144, 6]);  arg70_1 = None
        mul_32: "f32[1, 144, 6]" = torch.ops.aten.mul.Tensor(unsqueeze_141, view_22);  unsqueeze_141 = view_22 = None
        sum_8: "f32[1, 144]" = torch.ops.aten.sum.dim_IntList(mul_32, [-1]);  mul_32 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_42: "f32[1, 144]" = torch.ops.aten.add.Tensor(sum_8, arg71_1);  sum_8 = arg71_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_142: "f32[1, 144, 1]" = torch.ops.aten.unsqueeze.default(add_42, 2);  add_42 = None
        unsqueeze_143: "f32[1, 144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_142, 3);  unsqueeze_142 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_3: "f32[1, 144, 1, 1]" = torch.ops.aten.sigmoid.default(unsqueeze_143);  unsqueeze_143 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_33: "f32[1, 144, 28, 28]" = torch.ops.aten.mul.Tensor(sigmoid_3, div_10);  sigmoid_3 = div_10 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_11: "f32[1, 40, 28, 28]" = torch.ops.aten.convolution.default(mul_33, arg72_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_33 = arg72_1 = None
        unsqueeze_144: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg73_1, -1);  arg73_1 = None
        unsqueeze_145: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_144, -1);  unsqueeze_144 = None
        sub_11: "f32[1, 40, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_11, unsqueeze_145);  convolution_11 = unsqueeze_145 = None
        add_43: "f32[40]" = torch.ops.aten.add.Tensor(arg74_1, 1e-05);  arg74_1 = None
        rsqrt_11: "f32[40]" = torch.ops.aten.rsqrt.default(add_43);  add_43 = None
        unsqueeze_146: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_11, -1);  rsqrt_11 = None
        unsqueeze_147: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_146, -1);  unsqueeze_146 = None
        mul_34: "f32[1, 40, 28, 28]" = torch.ops.aten.mul.Tensor(sub_11, unsqueeze_147);  sub_11 = unsqueeze_147 = None
        unsqueeze_148: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg75_1, -1);  arg75_1 = None
        unsqueeze_149: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_148, -1);  unsqueeze_148 = None
        mul_35: "f32[1, 40, 28, 28]" = torch.ops.aten.mul.Tensor(mul_34, unsqueeze_149);  mul_34 = unsqueeze_149 = None
        unsqueeze_150: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg76_1, -1);  arg76_1 = None
        unsqueeze_151: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_150, -1);  unsqueeze_150 = None
        add_44: "f32[1, 40, 28, 28]" = torch.ops.aten.add.Tensor(mul_35, unsqueeze_151);  mul_35 = unsqueeze_151 = None
        convolution_12: "f32[1, 240, 28, 28]" = torch.ops.aten.convolution.default(add_44, arg77_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg77_1 = None
        unsqueeze_152: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg78_1, -1);  arg78_1 = None
        unsqueeze_153: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_152, -1);  unsqueeze_152 = None
        sub_12: "f32[1, 240, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_12, unsqueeze_153);  convolution_12 = unsqueeze_153 = None
        add_45: "f32[240]" = torch.ops.aten.add.Tensor(arg79_1, 1e-05);  arg79_1 = None
        rsqrt_12: "f32[240]" = torch.ops.aten.rsqrt.default(add_45);  add_45 = None
        unsqueeze_154: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_12, -1);  rsqrt_12 = None
        unsqueeze_155: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_154, -1);  unsqueeze_154 = None
        mul_36: "f32[1, 240, 28, 28]" = torch.ops.aten.mul.Tensor(sub_12, unsqueeze_155);  sub_12 = unsqueeze_155 = None
        unsqueeze_156: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg80_1, -1);  arg80_1 = None
        unsqueeze_157: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_156, -1);  unsqueeze_156 = None
        mul_37: "f32[1, 240, 28, 28]" = torch.ops.aten.mul.Tensor(mul_36, unsqueeze_157);  mul_36 = unsqueeze_157 = None
        unsqueeze_158: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg81_1, -1);  arg81_1 = None
        unsqueeze_159: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_158, -1);  unsqueeze_158 = None
        add_46: "f32[1, 240, 28, 28]" = torch.ops.aten.add.Tensor(mul_37, unsqueeze_159);  mul_37 = unsqueeze_159 = None
        neg_12: "f32[1, 240, 28, 28]" = torch.ops.aten.neg.default(add_46)
        exp_12: "f32[1, 240, 28, 28]" = torch.ops.aten.exp.default(neg_12);  neg_12 = None
        add_47: "f32[1, 240, 28, 28]" = torch.ops.aten.add.Tensor(exp_12, 1);  exp_12 = None
        div_12: "f32[1, 240, 28, 28]" = torch.ops.aten.div.Tensor(add_46, add_47);  add_46 = add_47 = None
        convolution_13: "f32[1, 240, 28, 28]" = torch.ops.aten.convolution.default(div_12, arg82_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 240);  div_12 = arg82_1 = None
        unsqueeze_160: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg83_1, -1);  arg83_1 = None
        unsqueeze_161: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_160, -1);  unsqueeze_160 = None
        sub_13: "f32[1, 240, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_13, unsqueeze_161);  convolution_13 = unsqueeze_161 = None
        add_48: "f32[240]" = torch.ops.aten.add.Tensor(arg84_1, 1e-05);  arg84_1 = None
        rsqrt_13: "f32[240]" = torch.ops.aten.rsqrt.default(add_48);  add_48 = None
        unsqueeze_162: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_13, -1);  rsqrt_13 = None
        unsqueeze_163: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_162, -1);  unsqueeze_162 = None
        mul_38: "f32[1, 240, 28, 28]" = torch.ops.aten.mul.Tensor(sub_13, unsqueeze_163);  sub_13 = unsqueeze_163 = None
        unsqueeze_164: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg85_1, -1);  arg85_1 = None
        unsqueeze_165: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_164, -1);  unsqueeze_164 = None
        mul_39: "f32[1, 240, 28, 28]" = torch.ops.aten.mul.Tensor(mul_38, unsqueeze_165);  mul_38 = unsqueeze_165 = None
        unsqueeze_166: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg86_1, -1);  arg86_1 = None
        unsqueeze_167: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_166, -1);  unsqueeze_166 = None
        add_49: "f32[1, 240, 28, 28]" = torch.ops.aten.add.Tensor(mul_39, unsqueeze_167);  mul_39 = unsqueeze_167 = None
        neg_13: "f32[1, 240, 28, 28]" = torch.ops.aten.neg.default(add_49)
        exp_13: "f32[1, 240, 28, 28]" = torch.ops.aten.exp.default(neg_13);  neg_13 = None
        add_50: "f32[1, 240, 28, 28]" = torch.ops.aten.add.Tensor(exp_13, 1);  exp_13 = None
        div_13: "f32[1, 240, 28, 28]" = torch.ops.aten.div.Tensor(add_49, add_50);  add_49 = add_50 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_4: "f32[1, 240, 1, 1]" = torch.ops.aten.mean.dim(div_13, [-1, -2], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_24: "f32[1, 240]" = torch.ops.aten.reshape.default(mean_4, [1, 240]);  mean_4 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_168: "f32[1, 1, 240]" = torch.ops.aten.unsqueeze.default(view_24, 1);  view_24 = None
        view_25: "f32[10, 240]" = torch.ops.aten.reshape.default(arg87_1, [10, 240]);  arg87_1 = None
        mul_40: "f32[1, 10, 240]" = torch.ops.aten.mul.Tensor(unsqueeze_168, view_25);  unsqueeze_168 = view_25 = None
        sum_9: "f32[1, 10]" = torch.ops.aten.sum.dim_IntList(mul_40, [-1]);  mul_40 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_51: "f32[1, 10]" = torch.ops.aten.add.Tensor(sum_9, arg88_1);  sum_9 = arg88_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_169: "f32[1, 10, 1]" = torch.ops.aten.unsqueeze.default(add_51, 2);  add_51 = None
        unsqueeze_170: "f32[1, 10, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_169, 3);  unsqueeze_169 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        neg_14: "f32[1, 10, 1, 1]" = torch.ops.aten.neg.default(unsqueeze_170)
        exp_14: "f32[1, 10, 1, 1]" = torch.ops.aten.exp.default(neg_14);  neg_14 = None
        add_52: "f32[1, 10, 1, 1]" = torch.ops.aten.add.Tensor(exp_14, 1);  exp_14 = None
        div_14: "f32[1, 10, 1, 1]" = torch.ops.aten.div.Tensor(unsqueeze_170, add_52);  unsqueeze_170 = add_52 = None
        squeeze_8: "f32[1, 10, 1]" = torch.ops.aten.squeeze.dim(div_14, 3);  div_14 = None
        squeeze_9: "f32[1, 10]" = torch.ops.aten.squeeze.dim(squeeze_8, 2);  squeeze_8 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_177: "f32[1, 10, 1]" = torch.ops.aten.unsqueeze.default(squeeze_9, 2);  squeeze_9 = None
        unsqueeze_178: "f32[1, 10, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_177, 3);  unsqueeze_177 = None
        view_29: "f32[1, 10]" = torch.ops.aten.reshape.default(unsqueeze_178, [1, 10]);  unsqueeze_178 = None
        unsqueeze_179: "f32[1, 1, 10]" = torch.ops.aten.unsqueeze.default(view_29, 1);  view_29 = None
        view_28: "f32[240, 10]" = torch.ops.aten.reshape.default(arg89_1, [240, 10]);  arg89_1 = None
        mul_41: "f32[1, 240, 10]" = torch.ops.aten.mul.Tensor(unsqueeze_179, view_28);  unsqueeze_179 = view_28 = None
        sum_10: "f32[1, 240]" = torch.ops.aten.sum.dim_IntList(mul_41, [-1]);  mul_41 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_53: "f32[1, 240]" = torch.ops.aten.add.Tensor(sum_10, arg90_1);  sum_10 = arg90_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_180: "f32[1, 240, 1]" = torch.ops.aten.unsqueeze.default(add_53, 2);  add_53 = None
        unsqueeze_181: "f32[1, 240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_180, 3);  unsqueeze_180 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_4: "f32[1, 240, 1, 1]" = torch.ops.aten.sigmoid.default(unsqueeze_181);  unsqueeze_181 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_42: "f32[1, 240, 28, 28]" = torch.ops.aten.mul.Tensor(sigmoid_4, div_13);  sigmoid_4 = div_13 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_14: "f32[1, 40, 28, 28]" = torch.ops.aten.convolution.default(mul_42, arg91_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_42 = arg91_1 = None
        unsqueeze_182: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg92_1, -1);  arg92_1 = None
        unsqueeze_183: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_182, -1);  unsqueeze_182 = None
        sub_14: "f32[1, 40, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_14, unsqueeze_183);  convolution_14 = unsqueeze_183 = None
        add_54: "f32[40]" = torch.ops.aten.add.Tensor(arg93_1, 1e-05);  arg93_1 = None
        rsqrt_14: "f32[40]" = torch.ops.aten.rsqrt.default(add_54);  add_54 = None
        unsqueeze_184: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_14, -1);  rsqrt_14 = None
        unsqueeze_185: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_184, -1);  unsqueeze_184 = None
        mul_43: "f32[1, 40, 28, 28]" = torch.ops.aten.mul.Tensor(sub_14, unsqueeze_185);  sub_14 = unsqueeze_185 = None
        unsqueeze_186: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg94_1, -1);  arg94_1 = None
        unsqueeze_187: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_186, -1);  unsqueeze_186 = None
        mul_44: "f32[1, 40, 28, 28]" = torch.ops.aten.mul.Tensor(mul_43, unsqueeze_187);  mul_43 = unsqueeze_187 = None
        unsqueeze_188: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg95_1, -1);  arg95_1 = None
        unsqueeze_189: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_188, -1);  unsqueeze_188 = None
        add_55: "f32[1, 40, 28, 28]" = torch.ops.aten.add.Tensor(mul_44, unsqueeze_189);  mul_44 = unsqueeze_189 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:168 in forward, code: result += input
        add_56: "f32[1, 40, 28, 28]" = torch.ops.aten.add.Tensor(add_55, add_44);  add_55 = add_44 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_15: "f32[1, 240, 28, 28]" = torch.ops.aten.convolution.default(add_56, arg96_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_56 = arg96_1 = None
        unsqueeze_190: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg97_1, -1);  arg97_1 = None
        unsqueeze_191: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_190, -1);  unsqueeze_190 = None
        sub_15: "f32[1, 240, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_15, unsqueeze_191);  convolution_15 = unsqueeze_191 = None
        add_57: "f32[240]" = torch.ops.aten.add.Tensor(arg98_1, 1e-05);  arg98_1 = None
        rsqrt_15: "f32[240]" = torch.ops.aten.rsqrt.default(add_57);  add_57 = None
        unsqueeze_192: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_15, -1);  rsqrt_15 = None
        unsqueeze_193: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_192, -1);  unsqueeze_192 = None
        mul_45: "f32[1, 240, 28, 28]" = torch.ops.aten.mul.Tensor(sub_15, unsqueeze_193);  sub_15 = unsqueeze_193 = None
        unsqueeze_194: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg99_1, -1);  arg99_1 = None
        unsqueeze_195: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_194, -1);  unsqueeze_194 = None
        mul_46: "f32[1, 240, 28, 28]" = torch.ops.aten.mul.Tensor(mul_45, unsqueeze_195);  mul_45 = unsqueeze_195 = None
        unsqueeze_196: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg100_1, -1);  arg100_1 = None
        unsqueeze_197: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_196, -1);  unsqueeze_196 = None
        add_58: "f32[1, 240, 28, 28]" = torch.ops.aten.add.Tensor(mul_46, unsqueeze_197);  mul_46 = unsqueeze_197 = None
        neg_15: "f32[1, 240, 28, 28]" = torch.ops.aten.neg.default(add_58)
        exp_15: "f32[1, 240, 28, 28]" = torch.ops.aten.exp.default(neg_15);  neg_15 = None
        add_59: "f32[1, 240, 28, 28]" = torch.ops.aten.add.Tensor(exp_15, 1);  exp_15 = None
        div_15: "f32[1, 240, 28, 28]" = torch.ops.aten.div.Tensor(add_58, add_59);  add_58 = add_59 = None
        convolution_16: "f32[1, 240, 14, 14]" = torch.ops.aten.convolution.default(div_15, arg101_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 240);  div_15 = arg101_1 = None
        unsqueeze_198: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg102_1, -1);  arg102_1 = None
        unsqueeze_199: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_198, -1);  unsqueeze_198 = None
        sub_16: "f32[1, 240, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_16, unsqueeze_199);  convolution_16 = unsqueeze_199 = None
        add_60: "f32[240]" = torch.ops.aten.add.Tensor(arg103_1, 1e-05);  arg103_1 = None
        rsqrt_16: "f32[240]" = torch.ops.aten.rsqrt.default(add_60);  add_60 = None
        unsqueeze_200: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_16, -1);  rsqrt_16 = None
        unsqueeze_201: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_200, -1);  unsqueeze_200 = None
        mul_47: "f32[1, 240, 14, 14]" = torch.ops.aten.mul.Tensor(sub_16, unsqueeze_201);  sub_16 = unsqueeze_201 = None
        unsqueeze_202: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg104_1, -1);  arg104_1 = None
        unsqueeze_203: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_202, -1);  unsqueeze_202 = None
        mul_48: "f32[1, 240, 14, 14]" = torch.ops.aten.mul.Tensor(mul_47, unsqueeze_203);  mul_47 = unsqueeze_203 = None
        unsqueeze_204: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg105_1, -1);  arg105_1 = None
        unsqueeze_205: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_204, -1);  unsqueeze_204 = None
        add_61: "f32[1, 240, 14, 14]" = torch.ops.aten.add.Tensor(mul_48, unsqueeze_205);  mul_48 = unsqueeze_205 = None
        neg_16: "f32[1, 240, 14, 14]" = torch.ops.aten.neg.default(add_61)
        exp_16: "f32[1, 240, 14, 14]" = torch.ops.aten.exp.default(neg_16);  neg_16 = None
        add_62: "f32[1, 240, 14, 14]" = torch.ops.aten.add.Tensor(exp_16, 1);  exp_16 = None
        div_16: "f32[1, 240, 14, 14]" = torch.ops.aten.div.Tensor(add_61, add_62);  add_61 = add_62 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_5: "f32[1, 240, 1, 1]" = torch.ops.aten.mean.dim(div_16, [-1, -2], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_30: "f32[1, 240]" = torch.ops.aten.reshape.default(mean_5, [1, 240]);  mean_5 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_206: "f32[1, 1, 240]" = torch.ops.aten.unsqueeze.default(view_30, 1);  view_30 = None
        view_31: "f32[10, 240]" = torch.ops.aten.reshape.default(arg106_1, [10, 240]);  arg106_1 = None
        mul_49: "f32[1, 10, 240]" = torch.ops.aten.mul.Tensor(unsqueeze_206, view_31);  unsqueeze_206 = view_31 = None
        sum_11: "f32[1, 10]" = torch.ops.aten.sum.dim_IntList(mul_49, [-1]);  mul_49 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_63: "f32[1, 10]" = torch.ops.aten.add.Tensor(sum_11, arg107_1);  sum_11 = arg107_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_207: "f32[1, 10, 1]" = torch.ops.aten.unsqueeze.default(add_63, 2);  add_63 = None
        unsqueeze_208: "f32[1, 10, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_207, 3);  unsqueeze_207 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        neg_17: "f32[1, 10, 1, 1]" = torch.ops.aten.neg.default(unsqueeze_208)
        exp_17: "f32[1, 10, 1, 1]" = torch.ops.aten.exp.default(neg_17);  neg_17 = None
        add_64: "f32[1, 10, 1, 1]" = torch.ops.aten.add.Tensor(exp_17, 1);  exp_17 = None
        div_17: "f32[1, 10, 1, 1]" = torch.ops.aten.div.Tensor(unsqueeze_208, add_64);  unsqueeze_208 = add_64 = None
        squeeze_10: "f32[1, 10, 1]" = torch.ops.aten.squeeze.dim(div_17, 3);  div_17 = None
        squeeze_11: "f32[1, 10]" = torch.ops.aten.squeeze.dim(squeeze_10, 2);  squeeze_10 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_215: "f32[1, 10, 1]" = torch.ops.aten.unsqueeze.default(squeeze_11, 2);  squeeze_11 = None
        unsqueeze_216: "f32[1, 10, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_215, 3);  unsqueeze_215 = None
        view_35: "f32[1, 10]" = torch.ops.aten.reshape.default(unsqueeze_216, [1, 10]);  unsqueeze_216 = None
        unsqueeze_217: "f32[1, 1, 10]" = torch.ops.aten.unsqueeze.default(view_35, 1);  view_35 = None
        view_34: "f32[240, 10]" = torch.ops.aten.reshape.default(arg108_1, [240, 10]);  arg108_1 = None
        mul_50: "f32[1, 240, 10]" = torch.ops.aten.mul.Tensor(unsqueeze_217, view_34);  unsqueeze_217 = view_34 = None
        sum_12: "f32[1, 240]" = torch.ops.aten.sum.dim_IntList(mul_50, [-1]);  mul_50 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_65: "f32[1, 240]" = torch.ops.aten.add.Tensor(sum_12, arg109_1);  sum_12 = arg109_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_218: "f32[1, 240, 1]" = torch.ops.aten.unsqueeze.default(add_65, 2);  add_65 = None
        unsqueeze_219: "f32[1, 240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_218, 3);  unsqueeze_218 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_5: "f32[1, 240, 1, 1]" = torch.ops.aten.sigmoid.default(unsqueeze_219);  unsqueeze_219 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_51: "f32[1, 240, 14, 14]" = torch.ops.aten.mul.Tensor(sigmoid_5, div_16);  sigmoid_5 = div_16 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_17: "f32[1, 80, 14, 14]" = torch.ops.aten.convolution.default(mul_51, arg110_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_51 = arg110_1 = None
        unsqueeze_220: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg111_1, -1);  arg111_1 = None
        unsqueeze_221: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_220, -1);  unsqueeze_220 = None
        sub_17: "f32[1, 80, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_17, unsqueeze_221);  convolution_17 = unsqueeze_221 = None
        add_66: "f32[80]" = torch.ops.aten.add.Tensor(arg112_1, 1e-05);  arg112_1 = None
        rsqrt_17: "f32[80]" = torch.ops.aten.rsqrt.default(add_66);  add_66 = None
        unsqueeze_222: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_17, -1);  rsqrt_17 = None
        unsqueeze_223: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_222, -1);  unsqueeze_222 = None
        mul_52: "f32[1, 80, 14, 14]" = torch.ops.aten.mul.Tensor(sub_17, unsqueeze_223);  sub_17 = unsqueeze_223 = None
        unsqueeze_224: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg113_1, -1);  arg113_1 = None
        unsqueeze_225: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_224, -1);  unsqueeze_224 = None
        mul_53: "f32[1, 80, 14, 14]" = torch.ops.aten.mul.Tensor(mul_52, unsqueeze_225);  mul_52 = unsqueeze_225 = None
        unsqueeze_226: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg114_1, -1);  arg114_1 = None
        unsqueeze_227: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_226, -1);  unsqueeze_226 = None
        add_67: "f32[1, 80, 14, 14]" = torch.ops.aten.add.Tensor(mul_53, unsqueeze_227);  mul_53 = unsqueeze_227 = None
        convolution_18: "f32[1, 480, 14, 14]" = torch.ops.aten.convolution.default(add_67, arg115_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg115_1 = None
        unsqueeze_228: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg116_1, -1);  arg116_1 = None
        unsqueeze_229: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_228, -1);  unsqueeze_228 = None
        sub_18: "f32[1, 480, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_18, unsqueeze_229);  convolution_18 = unsqueeze_229 = None
        add_68: "f32[480]" = torch.ops.aten.add.Tensor(arg117_1, 1e-05);  arg117_1 = None
        rsqrt_18: "f32[480]" = torch.ops.aten.rsqrt.default(add_68);  add_68 = None
        unsqueeze_230: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_18, -1);  rsqrt_18 = None
        unsqueeze_231: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_230, -1);  unsqueeze_230 = None
        mul_54: "f32[1, 480, 14, 14]" = torch.ops.aten.mul.Tensor(sub_18, unsqueeze_231);  sub_18 = unsqueeze_231 = None
        unsqueeze_232: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg118_1, -1);  arg118_1 = None
        unsqueeze_233: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_232, -1);  unsqueeze_232 = None
        mul_55: "f32[1, 480, 14, 14]" = torch.ops.aten.mul.Tensor(mul_54, unsqueeze_233);  mul_54 = unsqueeze_233 = None
        unsqueeze_234: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg119_1, -1);  arg119_1 = None
        unsqueeze_235: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_234, -1);  unsqueeze_234 = None
        add_69: "f32[1, 480, 14, 14]" = torch.ops.aten.add.Tensor(mul_55, unsqueeze_235);  mul_55 = unsqueeze_235 = None
        neg_18: "f32[1, 480, 14, 14]" = torch.ops.aten.neg.default(add_69)
        exp_18: "f32[1, 480, 14, 14]" = torch.ops.aten.exp.default(neg_18);  neg_18 = None
        add_70: "f32[1, 480, 14, 14]" = torch.ops.aten.add.Tensor(exp_18, 1);  exp_18 = None
        div_18: "f32[1, 480, 14, 14]" = torch.ops.aten.div.Tensor(add_69, add_70);  add_69 = add_70 = None
        convolution_19: "f32[1, 480, 14, 14]" = torch.ops.aten.convolution.default(div_18, arg120_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 480);  div_18 = arg120_1 = None
        unsqueeze_236: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg121_1, -1);  arg121_1 = None
        unsqueeze_237: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_236, -1);  unsqueeze_236 = None
        sub_19: "f32[1, 480, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_19, unsqueeze_237);  convolution_19 = unsqueeze_237 = None
        add_71: "f32[480]" = torch.ops.aten.add.Tensor(arg122_1, 1e-05);  arg122_1 = None
        rsqrt_19: "f32[480]" = torch.ops.aten.rsqrt.default(add_71);  add_71 = None
        unsqueeze_238: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_19, -1);  rsqrt_19 = None
        unsqueeze_239: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_238, -1);  unsqueeze_238 = None
        mul_56: "f32[1, 480, 14, 14]" = torch.ops.aten.mul.Tensor(sub_19, unsqueeze_239);  sub_19 = unsqueeze_239 = None
        unsqueeze_240: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg123_1, -1);  arg123_1 = None
        unsqueeze_241: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_240, -1);  unsqueeze_240 = None
        mul_57: "f32[1, 480, 14, 14]" = torch.ops.aten.mul.Tensor(mul_56, unsqueeze_241);  mul_56 = unsqueeze_241 = None
        unsqueeze_242: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg124_1, -1);  arg124_1 = None
        unsqueeze_243: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_242, -1);  unsqueeze_242 = None
        add_72: "f32[1, 480, 14, 14]" = torch.ops.aten.add.Tensor(mul_57, unsqueeze_243);  mul_57 = unsqueeze_243 = None
        neg_19: "f32[1, 480, 14, 14]" = torch.ops.aten.neg.default(add_72)
        exp_19: "f32[1, 480, 14, 14]" = torch.ops.aten.exp.default(neg_19);  neg_19 = None
        add_73: "f32[1, 480, 14, 14]" = torch.ops.aten.add.Tensor(exp_19, 1);  exp_19 = None
        div_19: "f32[1, 480, 14, 14]" = torch.ops.aten.div.Tensor(add_72, add_73);  add_72 = add_73 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_6: "f32[1, 480, 1, 1]" = torch.ops.aten.mean.dim(div_19, [-1, -2], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_36: "f32[1, 480]" = torch.ops.aten.reshape.default(mean_6, [1, 480]);  mean_6 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_244: "f32[1, 1, 480]" = torch.ops.aten.unsqueeze.default(view_36, 1);  view_36 = None
        view_37: "f32[20, 480]" = torch.ops.aten.reshape.default(arg125_1, [20, 480]);  arg125_1 = None
        mul_58: "f32[1, 20, 480]" = torch.ops.aten.mul.Tensor(unsqueeze_244, view_37);  unsqueeze_244 = view_37 = None
        sum_13: "f32[1, 20]" = torch.ops.aten.sum.dim_IntList(mul_58, [-1]);  mul_58 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_74: "f32[1, 20]" = torch.ops.aten.add.Tensor(sum_13, arg126_1);  sum_13 = arg126_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_245: "f32[1, 20, 1]" = torch.ops.aten.unsqueeze.default(add_74, 2);  add_74 = None
        unsqueeze_246: "f32[1, 20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_245, 3);  unsqueeze_245 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        neg_20: "f32[1, 20, 1, 1]" = torch.ops.aten.neg.default(unsqueeze_246)
        exp_20: "f32[1, 20, 1, 1]" = torch.ops.aten.exp.default(neg_20);  neg_20 = None
        add_75: "f32[1, 20, 1, 1]" = torch.ops.aten.add.Tensor(exp_20, 1);  exp_20 = None
        div_20: "f32[1, 20, 1, 1]" = torch.ops.aten.div.Tensor(unsqueeze_246, add_75);  unsqueeze_246 = add_75 = None
        squeeze_12: "f32[1, 20, 1]" = torch.ops.aten.squeeze.dim(div_20, 3);  div_20 = None
        squeeze_13: "f32[1, 20]" = torch.ops.aten.squeeze.dim(squeeze_12, 2);  squeeze_12 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_253: "f32[1, 20, 1]" = torch.ops.aten.unsqueeze.default(squeeze_13, 2);  squeeze_13 = None
        unsqueeze_254: "f32[1, 20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_253, 3);  unsqueeze_253 = None
        view_41: "f32[1, 20]" = torch.ops.aten.reshape.default(unsqueeze_254, [1, 20]);  unsqueeze_254 = None
        unsqueeze_255: "f32[1, 1, 20]" = torch.ops.aten.unsqueeze.default(view_41, 1);  view_41 = None
        view_40: "f32[480, 20]" = torch.ops.aten.reshape.default(arg127_1, [480, 20]);  arg127_1 = None
        mul_59: "f32[1, 480, 20]" = torch.ops.aten.mul.Tensor(unsqueeze_255, view_40);  unsqueeze_255 = view_40 = None
        sum_14: "f32[1, 480]" = torch.ops.aten.sum.dim_IntList(mul_59, [-1]);  mul_59 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_76: "f32[1, 480]" = torch.ops.aten.add.Tensor(sum_14, arg128_1);  sum_14 = arg128_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_256: "f32[1, 480, 1]" = torch.ops.aten.unsqueeze.default(add_76, 2);  add_76 = None
        unsqueeze_257: "f32[1, 480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_256, 3);  unsqueeze_256 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_6: "f32[1, 480, 1, 1]" = torch.ops.aten.sigmoid.default(unsqueeze_257);  unsqueeze_257 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_60: "f32[1, 480, 14, 14]" = torch.ops.aten.mul.Tensor(sigmoid_6, div_19);  sigmoid_6 = div_19 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_20: "f32[1, 80, 14, 14]" = torch.ops.aten.convolution.default(mul_60, arg129_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_60 = arg129_1 = None
        unsqueeze_258: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg130_1, -1);  arg130_1 = None
        unsqueeze_259: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_258, -1);  unsqueeze_258 = None
        sub_20: "f32[1, 80, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_20, unsqueeze_259);  convolution_20 = unsqueeze_259 = None
        add_77: "f32[80]" = torch.ops.aten.add.Tensor(arg131_1, 1e-05);  arg131_1 = None
        rsqrt_20: "f32[80]" = torch.ops.aten.rsqrt.default(add_77);  add_77 = None
        unsqueeze_260: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_20, -1);  rsqrt_20 = None
        unsqueeze_261: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_260, -1);  unsqueeze_260 = None
        mul_61: "f32[1, 80, 14, 14]" = torch.ops.aten.mul.Tensor(sub_20, unsqueeze_261);  sub_20 = unsqueeze_261 = None
        unsqueeze_262: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg132_1, -1);  arg132_1 = None
        unsqueeze_263: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_262, -1);  unsqueeze_262 = None
        mul_62: "f32[1, 80, 14, 14]" = torch.ops.aten.mul.Tensor(mul_61, unsqueeze_263);  mul_61 = unsqueeze_263 = None
        unsqueeze_264: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg133_1, -1);  arg133_1 = None
        unsqueeze_265: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_264, -1);  unsqueeze_264 = None
        add_78: "f32[1, 80, 14, 14]" = torch.ops.aten.add.Tensor(mul_62, unsqueeze_265);  mul_62 = unsqueeze_265 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:168 in forward, code: result += input
        add_79: "f32[1, 80, 14, 14]" = torch.ops.aten.add.Tensor(add_78, add_67);  add_78 = add_67 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_21: "f32[1, 480, 14, 14]" = torch.ops.aten.convolution.default(add_79, arg134_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg134_1 = None
        unsqueeze_266: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg135_1, -1);  arg135_1 = None
        unsqueeze_267: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_266, -1);  unsqueeze_266 = None
        sub_21: "f32[1, 480, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_21, unsqueeze_267);  convolution_21 = unsqueeze_267 = None
        add_80: "f32[480]" = torch.ops.aten.add.Tensor(arg136_1, 1e-05);  arg136_1 = None
        rsqrt_21: "f32[480]" = torch.ops.aten.rsqrt.default(add_80);  add_80 = None
        unsqueeze_268: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_21, -1);  rsqrt_21 = None
        unsqueeze_269: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_268, -1);  unsqueeze_268 = None
        mul_63: "f32[1, 480, 14, 14]" = torch.ops.aten.mul.Tensor(sub_21, unsqueeze_269);  sub_21 = unsqueeze_269 = None
        unsqueeze_270: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg137_1, -1);  arg137_1 = None
        unsqueeze_271: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_270, -1);  unsqueeze_270 = None
        mul_64: "f32[1, 480, 14, 14]" = torch.ops.aten.mul.Tensor(mul_63, unsqueeze_271);  mul_63 = unsqueeze_271 = None
        unsqueeze_272: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg138_1, -1);  arg138_1 = None
        unsqueeze_273: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_272, -1);  unsqueeze_272 = None
        add_81: "f32[1, 480, 14, 14]" = torch.ops.aten.add.Tensor(mul_64, unsqueeze_273);  mul_64 = unsqueeze_273 = None
        neg_21: "f32[1, 480, 14, 14]" = torch.ops.aten.neg.default(add_81)
        exp_21: "f32[1, 480, 14, 14]" = torch.ops.aten.exp.default(neg_21);  neg_21 = None
        add_82: "f32[1, 480, 14, 14]" = torch.ops.aten.add.Tensor(exp_21, 1);  exp_21 = None
        div_21: "f32[1, 480, 14, 14]" = torch.ops.aten.div.Tensor(add_81, add_82);  add_81 = add_82 = None
        convolution_22: "f32[1, 480, 14, 14]" = torch.ops.aten.convolution.default(div_21, arg139_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 480);  div_21 = arg139_1 = None
        unsqueeze_274: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg140_1, -1);  arg140_1 = None
        unsqueeze_275: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_274, -1);  unsqueeze_274 = None
        sub_22: "f32[1, 480, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_22, unsqueeze_275);  convolution_22 = unsqueeze_275 = None
        add_83: "f32[480]" = torch.ops.aten.add.Tensor(arg141_1, 1e-05);  arg141_1 = None
        rsqrt_22: "f32[480]" = torch.ops.aten.rsqrt.default(add_83);  add_83 = None
        unsqueeze_276: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_22, -1);  rsqrt_22 = None
        unsqueeze_277: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_276, -1);  unsqueeze_276 = None
        mul_65: "f32[1, 480, 14, 14]" = torch.ops.aten.mul.Tensor(sub_22, unsqueeze_277);  sub_22 = unsqueeze_277 = None
        unsqueeze_278: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg142_1, -1);  arg142_1 = None
        unsqueeze_279: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_278, -1);  unsqueeze_278 = None
        mul_66: "f32[1, 480, 14, 14]" = torch.ops.aten.mul.Tensor(mul_65, unsqueeze_279);  mul_65 = unsqueeze_279 = None
        unsqueeze_280: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg143_1, -1);  arg143_1 = None
        unsqueeze_281: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_280, -1);  unsqueeze_280 = None
        add_84: "f32[1, 480, 14, 14]" = torch.ops.aten.add.Tensor(mul_66, unsqueeze_281);  mul_66 = unsqueeze_281 = None
        neg_22: "f32[1, 480, 14, 14]" = torch.ops.aten.neg.default(add_84)
        exp_22: "f32[1, 480, 14, 14]" = torch.ops.aten.exp.default(neg_22);  neg_22 = None
        add_85: "f32[1, 480, 14, 14]" = torch.ops.aten.add.Tensor(exp_22, 1);  exp_22 = None
        div_22: "f32[1, 480, 14, 14]" = torch.ops.aten.div.Tensor(add_84, add_85);  add_84 = add_85 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_7: "f32[1, 480, 1, 1]" = torch.ops.aten.mean.dim(div_22, [-1, -2], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_42: "f32[1, 480]" = torch.ops.aten.reshape.default(mean_7, [1, 480]);  mean_7 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_282: "f32[1, 1, 480]" = torch.ops.aten.unsqueeze.default(view_42, 1);  view_42 = None
        view_43: "f32[20, 480]" = torch.ops.aten.reshape.default(arg144_1, [20, 480]);  arg144_1 = None
        mul_67: "f32[1, 20, 480]" = torch.ops.aten.mul.Tensor(unsqueeze_282, view_43);  unsqueeze_282 = view_43 = None
        sum_15: "f32[1, 20]" = torch.ops.aten.sum.dim_IntList(mul_67, [-1]);  mul_67 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_86: "f32[1, 20]" = torch.ops.aten.add.Tensor(sum_15, arg145_1);  sum_15 = arg145_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_283: "f32[1, 20, 1]" = torch.ops.aten.unsqueeze.default(add_86, 2);  add_86 = None
        unsqueeze_284: "f32[1, 20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_283, 3);  unsqueeze_283 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        neg_23: "f32[1, 20, 1, 1]" = torch.ops.aten.neg.default(unsqueeze_284)
        exp_23: "f32[1, 20, 1, 1]" = torch.ops.aten.exp.default(neg_23);  neg_23 = None
        add_87: "f32[1, 20, 1, 1]" = torch.ops.aten.add.Tensor(exp_23, 1);  exp_23 = None
        div_23: "f32[1, 20, 1, 1]" = torch.ops.aten.div.Tensor(unsqueeze_284, add_87);  unsqueeze_284 = add_87 = None
        squeeze_14: "f32[1, 20, 1]" = torch.ops.aten.squeeze.dim(div_23, 3);  div_23 = None
        squeeze_15: "f32[1, 20]" = torch.ops.aten.squeeze.dim(squeeze_14, 2);  squeeze_14 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_291: "f32[1, 20, 1]" = torch.ops.aten.unsqueeze.default(squeeze_15, 2);  squeeze_15 = None
        unsqueeze_292: "f32[1, 20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_291, 3);  unsqueeze_291 = None
        view_47: "f32[1, 20]" = torch.ops.aten.reshape.default(unsqueeze_292, [1, 20]);  unsqueeze_292 = None
        unsqueeze_293: "f32[1, 1, 20]" = torch.ops.aten.unsqueeze.default(view_47, 1);  view_47 = None
        view_46: "f32[480, 20]" = torch.ops.aten.reshape.default(arg146_1, [480, 20]);  arg146_1 = None
        mul_68: "f32[1, 480, 20]" = torch.ops.aten.mul.Tensor(unsqueeze_293, view_46);  unsqueeze_293 = view_46 = None
        sum_16: "f32[1, 480]" = torch.ops.aten.sum.dim_IntList(mul_68, [-1]);  mul_68 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_88: "f32[1, 480]" = torch.ops.aten.add.Tensor(sum_16, arg147_1);  sum_16 = arg147_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_294: "f32[1, 480, 1]" = torch.ops.aten.unsqueeze.default(add_88, 2);  add_88 = None
        unsqueeze_295: "f32[1, 480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_294, 3);  unsqueeze_294 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_7: "f32[1, 480, 1, 1]" = torch.ops.aten.sigmoid.default(unsqueeze_295);  unsqueeze_295 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_69: "f32[1, 480, 14, 14]" = torch.ops.aten.mul.Tensor(sigmoid_7, div_22);  sigmoid_7 = div_22 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_23: "f32[1, 80, 14, 14]" = torch.ops.aten.convolution.default(mul_69, arg148_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_69 = arg148_1 = None
        unsqueeze_296: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg149_1, -1);  arg149_1 = None
        unsqueeze_297: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_296, -1);  unsqueeze_296 = None
        sub_23: "f32[1, 80, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_23, unsqueeze_297);  convolution_23 = unsqueeze_297 = None
        add_89: "f32[80]" = torch.ops.aten.add.Tensor(arg150_1, 1e-05);  arg150_1 = None
        rsqrt_23: "f32[80]" = torch.ops.aten.rsqrt.default(add_89);  add_89 = None
        unsqueeze_298: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_23, -1);  rsqrt_23 = None
        unsqueeze_299: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_298, -1);  unsqueeze_298 = None
        mul_70: "f32[1, 80, 14, 14]" = torch.ops.aten.mul.Tensor(sub_23, unsqueeze_299);  sub_23 = unsqueeze_299 = None
        unsqueeze_300: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg151_1, -1);  arg151_1 = None
        unsqueeze_301: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_300, -1);  unsqueeze_300 = None
        mul_71: "f32[1, 80, 14, 14]" = torch.ops.aten.mul.Tensor(mul_70, unsqueeze_301);  mul_70 = unsqueeze_301 = None
        unsqueeze_302: "f32[80, 1]" = torch.ops.aten.unsqueeze.default(arg152_1, -1);  arg152_1 = None
        unsqueeze_303: "f32[80, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_302, -1);  unsqueeze_302 = None
        add_90: "f32[1, 80, 14, 14]" = torch.ops.aten.add.Tensor(mul_71, unsqueeze_303);  mul_71 = unsqueeze_303 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:168 in forward, code: result += input
        add_91: "f32[1, 80, 14, 14]" = torch.ops.aten.add.Tensor(add_90, add_79);  add_90 = add_79 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_24: "f32[1, 480, 14, 14]" = torch.ops.aten.convolution.default(add_91, arg153_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_91 = arg153_1 = None
        unsqueeze_304: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg154_1, -1);  arg154_1 = None
        unsqueeze_305: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_304, -1);  unsqueeze_304 = None
        sub_24: "f32[1, 480, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_24, unsqueeze_305);  convolution_24 = unsqueeze_305 = None
        add_92: "f32[480]" = torch.ops.aten.add.Tensor(arg155_1, 1e-05);  arg155_1 = None
        rsqrt_24: "f32[480]" = torch.ops.aten.rsqrt.default(add_92);  add_92 = None
        unsqueeze_306: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_24, -1);  rsqrt_24 = None
        unsqueeze_307: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_306, -1);  unsqueeze_306 = None
        mul_72: "f32[1, 480, 14, 14]" = torch.ops.aten.mul.Tensor(sub_24, unsqueeze_307);  sub_24 = unsqueeze_307 = None
        unsqueeze_308: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg156_1, -1);  arg156_1 = None
        unsqueeze_309: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_308, -1);  unsqueeze_308 = None
        mul_73: "f32[1, 480, 14, 14]" = torch.ops.aten.mul.Tensor(mul_72, unsqueeze_309);  mul_72 = unsqueeze_309 = None
        unsqueeze_310: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg157_1, -1);  arg157_1 = None
        unsqueeze_311: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_310, -1);  unsqueeze_310 = None
        add_93: "f32[1, 480, 14, 14]" = torch.ops.aten.add.Tensor(mul_73, unsqueeze_311);  mul_73 = unsqueeze_311 = None
        neg_24: "f32[1, 480, 14, 14]" = torch.ops.aten.neg.default(add_93)
        exp_24: "f32[1, 480, 14, 14]" = torch.ops.aten.exp.default(neg_24);  neg_24 = None
        add_94: "f32[1, 480, 14, 14]" = torch.ops.aten.add.Tensor(exp_24, 1);  exp_24 = None
        div_24: "f32[1, 480, 14, 14]" = torch.ops.aten.div.Tensor(add_93, add_94);  add_93 = add_94 = None
        convolution_25: "f32[1, 480, 14, 14]" = torch.ops.aten.convolution.default(div_24, arg158_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 480);  div_24 = arg158_1 = None
        unsqueeze_312: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg159_1, -1);  arg159_1 = None
        unsqueeze_313: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_312, -1);  unsqueeze_312 = None
        sub_25: "f32[1, 480, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_25, unsqueeze_313);  convolution_25 = unsqueeze_313 = None
        add_95: "f32[480]" = torch.ops.aten.add.Tensor(arg160_1, 1e-05);  arg160_1 = None
        rsqrt_25: "f32[480]" = torch.ops.aten.rsqrt.default(add_95);  add_95 = None
        unsqueeze_314: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_25, -1);  rsqrt_25 = None
        unsqueeze_315: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_314, -1);  unsqueeze_314 = None
        mul_74: "f32[1, 480, 14, 14]" = torch.ops.aten.mul.Tensor(sub_25, unsqueeze_315);  sub_25 = unsqueeze_315 = None
        unsqueeze_316: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg161_1, -1);  arg161_1 = None
        unsqueeze_317: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_316, -1);  unsqueeze_316 = None
        mul_75: "f32[1, 480, 14, 14]" = torch.ops.aten.mul.Tensor(mul_74, unsqueeze_317);  mul_74 = unsqueeze_317 = None
        unsqueeze_318: "f32[480, 1]" = torch.ops.aten.unsqueeze.default(arg162_1, -1);  arg162_1 = None
        unsqueeze_319: "f32[480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_318, -1);  unsqueeze_318 = None
        add_96: "f32[1, 480, 14, 14]" = torch.ops.aten.add.Tensor(mul_75, unsqueeze_319);  mul_75 = unsqueeze_319 = None
        neg_25: "f32[1, 480, 14, 14]" = torch.ops.aten.neg.default(add_96)
        exp_25: "f32[1, 480, 14, 14]" = torch.ops.aten.exp.default(neg_25);  neg_25 = None
        add_97: "f32[1, 480, 14, 14]" = torch.ops.aten.add.Tensor(exp_25, 1);  exp_25 = None
        div_25: "f32[1, 480, 14, 14]" = torch.ops.aten.div.Tensor(add_96, add_97);  add_96 = add_97 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_8: "f32[1, 480, 1, 1]" = torch.ops.aten.mean.dim(div_25, [-1, -2], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_48: "f32[1, 480]" = torch.ops.aten.reshape.default(mean_8, [1, 480]);  mean_8 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_320: "f32[1, 1, 480]" = torch.ops.aten.unsqueeze.default(view_48, 1);  view_48 = None
        view_49: "f32[20, 480]" = torch.ops.aten.reshape.default(arg163_1, [20, 480]);  arg163_1 = None
        mul_76: "f32[1, 20, 480]" = torch.ops.aten.mul.Tensor(unsqueeze_320, view_49);  unsqueeze_320 = view_49 = None
        sum_17: "f32[1, 20]" = torch.ops.aten.sum.dim_IntList(mul_76, [-1]);  mul_76 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_98: "f32[1, 20]" = torch.ops.aten.add.Tensor(sum_17, arg164_1);  sum_17 = arg164_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_321: "f32[1, 20, 1]" = torch.ops.aten.unsqueeze.default(add_98, 2);  add_98 = None
        unsqueeze_322: "f32[1, 20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_321, 3);  unsqueeze_321 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        neg_26: "f32[1, 20, 1, 1]" = torch.ops.aten.neg.default(unsqueeze_322)
        exp_26: "f32[1, 20, 1, 1]" = torch.ops.aten.exp.default(neg_26);  neg_26 = None
        add_99: "f32[1, 20, 1, 1]" = torch.ops.aten.add.Tensor(exp_26, 1);  exp_26 = None
        div_26: "f32[1, 20, 1, 1]" = torch.ops.aten.div.Tensor(unsqueeze_322, add_99);  unsqueeze_322 = add_99 = None
        squeeze_16: "f32[1, 20, 1]" = torch.ops.aten.squeeze.dim(div_26, 3);  div_26 = None
        squeeze_17: "f32[1, 20]" = torch.ops.aten.squeeze.dim(squeeze_16, 2);  squeeze_16 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_329: "f32[1, 20, 1]" = torch.ops.aten.unsqueeze.default(squeeze_17, 2);  squeeze_17 = None
        unsqueeze_330: "f32[1, 20, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_329, 3);  unsqueeze_329 = None
        view_53: "f32[1, 20]" = torch.ops.aten.reshape.default(unsqueeze_330, [1, 20]);  unsqueeze_330 = None
        unsqueeze_331: "f32[1, 1, 20]" = torch.ops.aten.unsqueeze.default(view_53, 1);  view_53 = None
        view_52: "f32[480, 20]" = torch.ops.aten.reshape.default(arg165_1, [480, 20]);  arg165_1 = None
        mul_77: "f32[1, 480, 20]" = torch.ops.aten.mul.Tensor(unsqueeze_331, view_52);  unsqueeze_331 = view_52 = None
        sum_18: "f32[1, 480]" = torch.ops.aten.sum.dim_IntList(mul_77, [-1]);  mul_77 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_100: "f32[1, 480]" = torch.ops.aten.add.Tensor(sum_18, arg166_1);  sum_18 = arg166_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_332: "f32[1, 480, 1]" = torch.ops.aten.unsqueeze.default(add_100, 2);  add_100 = None
        unsqueeze_333: "f32[1, 480, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_332, 3);  unsqueeze_332 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_8: "f32[1, 480, 1, 1]" = torch.ops.aten.sigmoid.default(unsqueeze_333);  unsqueeze_333 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_78: "f32[1, 480, 14, 14]" = torch.ops.aten.mul.Tensor(sigmoid_8, div_25);  sigmoid_8 = div_25 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_26: "f32[1, 112, 14, 14]" = torch.ops.aten.convolution.default(mul_78, arg167_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_78 = arg167_1 = None
        unsqueeze_334: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(arg168_1, -1);  arg168_1 = None
        unsqueeze_335: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_334, -1);  unsqueeze_334 = None
        sub_26: "f32[1, 112, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_26, unsqueeze_335);  convolution_26 = unsqueeze_335 = None
        add_101: "f32[112]" = torch.ops.aten.add.Tensor(arg169_1, 1e-05);  arg169_1 = None
        rsqrt_26: "f32[112]" = torch.ops.aten.rsqrt.default(add_101);  add_101 = None
        unsqueeze_336: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_26, -1);  rsqrt_26 = None
        unsqueeze_337: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_336, -1);  unsqueeze_336 = None
        mul_79: "f32[1, 112, 14, 14]" = torch.ops.aten.mul.Tensor(sub_26, unsqueeze_337);  sub_26 = unsqueeze_337 = None
        unsqueeze_338: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(arg170_1, -1);  arg170_1 = None
        unsqueeze_339: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_338, -1);  unsqueeze_338 = None
        mul_80: "f32[1, 112, 14, 14]" = torch.ops.aten.mul.Tensor(mul_79, unsqueeze_339);  mul_79 = unsqueeze_339 = None
        unsqueeze_340: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(arg171_1, -1);  arg171_1 = None
        unsqueeze_341: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_340, -1);  unsqueeze_340 = None
        add_102: "f32[1, 112, 14, 14]" = torch.ops.aten.add.Tensor(mul_80, unsqueeze_341);  mul_80 = unsqueeze_341 = None
        convolution_27: "f32[1, 672, 14, 14]" = torch.ops.aten.convolution.default(add_102, arg172_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg172_1 = None
        unsqueeze_342: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg173_1, -1);  arg173_1 = None
        unsqueeze_343: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_342, -1);  unsqueeze_342 = None
        sub_27: "f32[1, 672, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_27, unsqueeze_343);  convolution_27 = unsqueeze_343 = None
        add_103: "f32[672]" = torch.ops.aten.add.Tensor(arg174_1, 1e-05);  arg174_1 = None
        rsqrt_27: "f32[672]" = torch.ops.aten.rsqrt.default(add_103);  add_103 = None
        unsqueeze_344: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_27, -1);  rsqrt_27 = None
        unsqueeze_345: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_344, -1);  unsqueeze_344 = None
        mul_81: "f32[1, 672, 14, 14]" = torch.ops.aten.mul.Tensor(sub_27, unsqueeze_345);  sub_27 = unsqueeze_345 = None
        unsqueeze_346: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg175_1, -1);  arg175_1 = None
        unsqueeze_347: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_346, -1);  unsqueeze_346 = None
        mul_82: "f32[1, 672, 14, 14]" = torch.ops.aten.mul.Tensor(mul_81, unsqueeze_347);  mul_81 = unsqueeze_347 = None
        unsqueeze_348: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg176_1, -1);  arg176_1 = None
        unsqueeze_349: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_348, -1);  unsqueeze_348 = None
        add_104: "f32[1, 672, 14, 14]" = torch.ops.aten.add.Tensor(mul_82, unsqueeze_349);  mul_82 = unsqueeze_349 = None
        neg_27: "f32[1, 672, 14, 14]" = torch.ops.aten.neg.default(add_104)
        exp_27: "f32[1, 672, 14, 14]" = torch.ops.aten.exp.default(neg_27);  neg_27 = None
        add_105: "f32[1, 672, 14, 14]" = torch.ops.aten.add.Tensor(exp_27, 1);  exp_27 = None
        div_27: "f32[1, 672, 14, 14]" = torch.ops.aten.div.Tensor(add_104, add_105);  add_104 = add_105 = None
        convolution_28: "f32[1, 672, 14, 14]" = torch.ops.aten.convolution.default(div_27, arg177_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 672);  div_27 = arg177_1 = None
        unsqueeze_350: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg178_1, -1);  arg178_1 = None
        unsqueeze_351: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_350, -1);  unsqueeze_350 = None
        sub_28: "f32[1, 672, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_28, unsqueeze_351);  convolution_28 = unsqueeze_351 = None
        add_106: "f32[672]" = torch.ops.aten.add.Tensor(arg179_1, 1e-05);  arg179_1 = None
        rsqrt_28: "f32[672]" = torch.ops.aten.rsqrt.default(add_106);  add_106 = None
        unsqueeze_352: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_28, -1);  rsqrt_28 = None
        unsqueeze_353: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_352, -1);  unsqueeze_352 = None
        mul_83: "f32[1, 672, 14, 14]" = torch.ops.aten.mul.Tensor(sub_28, unsqueeze_353);  sub_28 = unsqueeze_353 = None
        unsqueeze_354: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg180_1, -1);  arg180_1 = None
        unsqueeze_355: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_354, -1);  unsqueeze_354 = None
        mul_84: "f32[1, 672, 14, 14]" = torch.ops.aten.mul.Tensor(mul_83, unsqueeze_355);  mul_83 = unsqueeze_355 = None
        unsqueeze_356: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg181_1, -1);  arg181_1 = None
        unsqueeze_357: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_356, -1);  unsqueeze_356 = None
        add_107: "f32[1, 672, 14, 14]" = torch.ops.aten.add.Tensor(mul_84, unsqueeze_357);  mul_84 = unsqueeze_357 = None
        neg_28: "f32[1, 672, 14, 14]" = torch.ops.aten.neg.default(add_107)
        exp_28: "f32[1, 672, 14, 14]" = torch.ops.aten.exp.default(neg_28);  neg_28 = None
        add_108: "f32[1, 672, 14, 14]" = torch.ops.aten.add.Tensor(exp_28, 1);  exp_28 = None
        div_28: "f32[1, 672, 14, 14]" = torch.ops.aten.div.Tensor(add_107, add_108);  add_107 = add_108 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_9: "f32[1, 672, 1, 1]" = torch.ops.aten.mean.dim(div_28, [-1, -2], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_54: "f32[1, 672]" = torch.ops.aten.reshape.default(mean_9, [1, 672]);  mean_9 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_358: "f32[1, 1, 672]" = torch.ops.aten.unsqueeze.default(view_54, 1);  view_54 = None
        view_55: "f32[28, 672]" = torch.ops.aten.reshape.default(arg182_1, [28, 672]);  arg182_1 = None
        mul_85: "f32[1, 28, 672]" = torch.ops.aten.mul.Tensor(unsqueeze_358, view_55);  unsqueeze_358 = view_55 = None
        sum_19: "f32[1, 28]" = torch.ops.aten.sum.dim_IntList(mul_85, [-1]);  mul_85 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_109: "f32[1, 28]" = torch.ops.aten.add.Tensor(sum_19, arg183_1);  sum_19 = arg183_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_359: "f32[1, 28, 1]" = torch.ops.aten.unsqueeze.default(add_109, 2);  add_109 = None
        unsqueeze_360: "f32[1, 28, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_359, 3);  unsqueeze_359 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        neg_29: "f32[1, 28, 1, 1]" = torch.ops.aten.neg.default(unsqueeze_360)
        exp_29: "f32[1, 28, 1, 1]" = torch.ops.aten.exp.default(neg_29);  neg_29 = None
        add_110: "f32[1, 28, 1, 1]" = torch.ops.aten.add.Tensor(exp_29, 1);  exp_29 = None
        div_29: "f32[1, 28, 1, 1]" = torch.ops.aten.div.Tensor(unsqueeze_360, add_110);  unsqueeze_360 = add_110 = None
        squeeze_18: "f32[1, 28, 1]" = torch.ops.aten.squeeze.dim(div_29, 3);  div_29 = None
        squeeze_19: "f32[1, 28]" = torch.ops.aten.squeeze.dim(squeeze_18, 2);  squeeze_18 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_367: "f32[1, 28, 1]" = torch.ops.aten.unsqueeze.default(squeeze_19, 2);  squeeze_19 = None
        unsqueeze_368: "f32[1, 28, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_367, 3);  unsqueeze_367 = None
        view_59: "f32[1, 28]" = torch.ops.aten.reshape.default(unsqueeze_368, [1, 28]);  unsqueeze_368 = None
        unsqueeze_369: "f32[1, 1, 28]" = torch.ops.aten.unsqueeze.default(view_59, 1);  view_59 = None
        view_58: "f32[672, 28]" = torch.ops.aten.reshape.default(arg184_1, [672, 28]);  arg184_1 = None
        mul_86: "f32[1, 672, 28]" = torch.ops.aten.mul.Tensor(unsqueeze_369, view_58);  unsqueeze_369 = view_58 = None
        sum_20: "f32[1, 672]" = torch.ops.aten.sum.dim_IntList(mul_86, [-1]);  mul_86 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_111: "f32[1, 672]" = torch.ops.aten.add.Tensor(sum_20, arg185_1);  sum_20 = arg185_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_370: "f32[1, 672, 1]" = torch.ops.aten.unsqueeze.default(add_111, 2);  add_111 = None
        unsqueeze_371: "f32[1, 672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_370, 3);  unsqueeze_370 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_9: "f32[1, 672, 1, 1]" = torch.ops.aten.sigmoid.default(unsqueeze_371);  unsqueeze_371 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_87: "f32[1, 672, 14, 14]" = torch.ops.aten.mul.Tensor(sigmoid_9, div_28);  sigmoid_9 = div_28 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_29: "f32[1, 112, 14, 14]" = torch.ops.aten.convolution.default(mul_87, arg186_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_87 = arg186_1 = None
        unsqueeze_372: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(arg187_1, -1);  arg187_1 = None
        unsqueeze_373: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_372, -1);  unsqueeze_372 = None
        sub_29: "f32[1, 112, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_29, unsqueeze_373);  convolution_29 = unsqueeze_373 = None
        add_112: "f32[112]" = torch.ops.aten.add.Tensor(arg188_1, 1e-05);  arg188_1 = None
        rsqrt_29: "f32[112]" = torch.ops.aten.rsqrt.default(add_112);  add_112 = None
        unsqueeze_374: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_29, -1);  rsqrt_29 = None
        unsqueeze_375: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_374, -1);  unsqueeze_374 = None
        mul_88: "f32[1, 112, 14, 14]" = torch.ops.aten.mul.Tensor(sub_29, unsqueeze_375);  sub_29 = unsqueeze_375 = None
        unsqueeze_376: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(arg189_1, -1);  arg189_1 = None
        unsqueeze_377: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_376, -1);  unsqueeze_376 = None
        mul_89: "f32[1, 112, 14, 14]" = torch.ops.aten.mul.Tensor(mul_88, unsqueeze_377);  mul_88 = unsqueeze_377 = None
        unsqueeze_378: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(arg190_1, -1);  arg190_1 = None
        unsqueeze_379: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_378, -1);  unsqueeze_378 = None
        add_113: "f32[1, 112, 14, 14]" = torch.ops.aten.add.Tensor(mul_89, unsqueeze_379);  mul_89 = unsqueeze_379 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:168 in forward, code: result += input
        add_114: "f32[1, 112, 14, 14]" = torch.ops.aten.add.Tensor(add_113, add_102);  add_113 = add_102 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_30: "f32[1, 672, 14, 14]" = torch.ops.aten.convolution.default(add_114, arg191_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg191_1 = None
        unsqueeze_380: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg192_1, -1);  arg192_1 = None
        unsqueeze_381: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_380, -1);  unsqueeze_380 = None
        sub_30: "f32[1, 672, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_30, unsqueeze_381);  convolution_30 = unsqueeze_381 = None
        add_115: "f32[672]" = torch.ops.aten.add.Tensor(arg193_1, 1e-05);  arg193_1 = None
        rsqrt_30: "f32[672]" = torch.ops.aten.rsqrt.default(add_115);  add_115 = None
        unsqueeze_382: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_30, -1);  rsqrt_30 = None
        unsqueeze_383: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_382, -1);  unsqueeze_382 = None
        mul_90: "f32[1, 672, 14, 14]" = torch.ops.aten.mul.Tensor(sub_30, unsqueeze_383);  sub_30 = unsqueeze_383 = None
        unsqueeze_384: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg194_1, -1);  arg194_1 = None
        unsqueeze_385: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_384, -1);  unsqueeze_384 = None
        mul_91: "f32[1, 672, 14, 14]" = torch.ops.aten.mul.Tensor(mul_90, unsqueeze_385);  mul_90 = unsqueeze_385 = None
        unsqueeze_386: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg195_1, -1);  arg195_1 = None
        unsqueeze_387: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_386, -1);  unsqueeze_386 = None
        add_116: "f32[1, 672, 14, 14]" = torch.ops.aten.add.Tensor(mul_91, unsqueeze_387);  mul_91 = unsqueeze_387 = None
        neg_30: "f32[1, 672, 14, 14]" = torch.ops.aten.neg.default(add_116)
        exp_30: "f32[1, 672, 14, 14]" = torch.ops.aten.exp.default(neg_30);  neg_30 = None
        add_117: "f32[1, 672, 14, 14]" = torch.ops.aten.add.Tensor(exp_30, 1);  exp_30 = None
        div_30: "f32[1, 672, 14, 14]" = torch.ops.aten.div.Tensor(add_116, add_117);  add_116 = add_117 = None
        convolution_31: "f32[1, 672, 14, 14]" = torch.ops.aten.convolution.default(div_30, arg196_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 672);  div_30 = arg196_1 = None
        unsqueeze_388: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg197_1, -1);  arg197_1 = None
        unsqueeze_389: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_388, -1);  unsqueeze_388 = None
        sub_31: "f32[1, 672, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_31, unsqueeze_389);  convolution_31 = unsqueeze_389 = None
        add_118: "f32[672]" = torch.ops.aten.add.Tensor(arg198_1, 1e-05);  arg198_1 = None
        rsqrt_31: "f32[672]" = torch.ops.aten.rsqrt.default(add_118);  add_118 = None
        unsqueeze_390: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_31, -1);  rsqrt_31 = None
        unsqueeze_391: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_390, -1);  unsqueeze_390 = None
        mul_92: "f32[1, 672, 14, 14]" = torch.ops.aten.mul.Tensor(sub_31, unsqueeze_391);  sub_31 = unsqueeze_391 = None
        unsqueeze_392: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg199_1, -1);  arg199_1 = None
        unsqueeze_393: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_392, -1);  unsqueeze_392 = None
        mul_93: "f32[1, 672, 14, 14]" = torch.ops.aten.mul.Tensor(mul_92, unsqueeze_393);  mul_92 = unsqueeze_393 = None
        unsqueeze_394: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg200_1, -1);  arg200_1 = None
        unsqueeze_395: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_394, -1);  unsqueeze_394 = None
        add_119: "f32[1, 672, 14, 14]" = torch.ops.aten.add.Tensor(mul_93, unsqueeze_395);  mul_93 = unsqueeze_395 = None
        neg_31: "f32[1, 672, 14, 14]" = torch.ops.aten.neg.default(add_119)
        exp_31: "f32[1, 672, 14, 14]" = torch.ops.aten.exp.default(neg_31);  neg_31 = None
        add_120: "f32[1, 672, 14, 14]" = torch.ops.aten.add.Tensor(exp_31, 1);  exp_31 = None
        div_31: "f32[1, 672, 14, 14]" = torch.ops.aten.div.Tensor(add_119, add_120);  add_119 = add_120 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_10: "f32[1, 672, 1, 1]" = torch.ops.aten.mean.dim(div_31, [-1, -2], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_60: "f32[1, 672]" = torch.ops.aten.reshape.default(mean_10, [1, 672]);  mean_10 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_396: "f32[1, 1, 672]" = torch.ops.aten.unsqueeze.default(view_60, 1);  view_60 = None
        view_61: "f32[28, 672]" = torch.ops.aten.reshape.default(arg201_1, [28, 672]);  arg201_1 = None
        mul_94: "f32[1, 28, 672]" = torch.ops.aten.mul.Tensor(unsqueeze_396, view_61);  unsqueeze_396 = view_61 = None
        sum_21: "f32[1, 28]" = torch.ops.aten.sum.dim_IntList(mul_94, [-1]);  mul_94 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_121: "f32[1, 28]" = torch.ops.aten.add.Tensor(sum_21, arg202_1);  sum_21 = arg202_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_397: "f32[1, 28, 1]" = torch.ops.aten.unsqueeze.default(add_121, 2);  add_121 = None
        unsqueeze_398: "f32[1, 28, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_397, 3);  unsqueeze_397 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        neg_32: "f32[1, 28, 1, 1]" = torch.ops.aten.neg.default(unsqueeze_398)
        exp_32: "f32[1, 28, 1, 1]" = torch.ops.aten.exp.default(neg_32);  neg_32 = None
        add_122: "f32[1, 28, 1, 1]" = torch.ops.aten.add.Tensor(exp_32, 1);  exp_32 = None
        div_32: "f32[1, 28, 1, 1]" = torch.ops.aten.div.Tensor(unsqueeze_398, add_122);  unsqueeze_398 = add_122 = None
        squeeze_20: "f32[1, 28, 1]" = torch.ops.aten.squeeze.dim(div_32, 3);  div_32 = None
        squeeze_21: "f32[1, 28]" = torch.ops.aten.squeeze.dim(squeeze_20, 2);  squeeze_20 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_405: "f32[1, 28, 1]" = torch.ops.aten.unsqueeze.default(squeeze_21, 2);  squeeze_21 = None
        unsqueeze_406: "f32[1, 28, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_405, 3);  unsqueeze_405 = None
        view_65: "f32[1, 28]" = torch.ops.aten.reshape.default(unsqueeze_406, [1, 28]);  unsqueeze_406 = None
        unsqueeze_407: "f32[1, 1, 28]" = torch.ops.aten.unsqueeze.default(view_65, 1);  view_65 = None
        view_64: "f32[672, 28]" = torch.ops.aten.reshape.default(arg203_1, [672, 28]);  arg203_1 = None
        mul_95: "f32[1, 672, 28]" = torch.ops.aten.mul.Tensor(unsqueeze_407, view_64);  unsqueeze_407 = view_64 = None
        sum_22: "f32[1, 672]" = torch.ops.aten.sum.dim_IntList(mul_95, [-1]);  mul_95 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_123: "f32[1, 672]" = torch.ops.aten.add.Tensor(sum_22, arg204_1);  sum_22 = arg204_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_408: "f32[1, 672, 1]" = torch.ops.aten.unsqueeze.default(add_123, 2);  add_123 = None
        unsqueeze_409: "f32[1, 672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_408, 3);  unsqueeze_408 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_10: "f32[1, 672, 1, 1]" = torch.ops.aten.sigmoid.default(unsqueeze_409);  unsqueeze_409 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_96: "f32[1, 672, 14, 14]" = torch.ops.aten.mul.Tensor(sigmoid_10, div_31);  sigmoid_10 = div_31 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_32: "f32[1, 112, 14, 14]" = torch.ops.aten.convolution.default(mul_96, arg205_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_96 = arg205_1 = None
        unsqueeze_410: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(arg206_1, -1);  arg206_1 = None
        unsqueeze_411: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_410, -1);  unsqueeze_410 = None
        sub_32: "f32[1, 112, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_32, unsqueeze_411);  convolution_32 = unsqueeze_411 = None
        add_124: "f32[112]" = torch.ops.aten.add.Tensor(arg207_1, 1e-05);  arg207_1 = None
        rsqrt_32: "f32[112]" = torch.ops.aten.rsqrt.default(add_124);  add_124 = None
        unsqueeze_412: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_32, -1);  rsqrt_32 = None
        unsqueeze_413: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_412, -1);  unsqueeze_412 = None
        mul_97: "f32[1, 112, 14, 14]" = torch.ops.aten.mul.Tensor(sub_32, unsqueeze_413);  sub_32 = unsqueeze_413 = None
        unsqueeze_414: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(arg208_1, -1);  arg208_1 = None
        unsqueeze_415: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_414, -1);  unsqueeze_414 = None
        mul_98: "f32[1, 112, 14, 14]" = torch.ops.aten.mul.Tensor(mul_97, unsqueeze_415);  mul_97 = unsqueeze_415 = None
        unsqueeze_416: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(arg209_1, -1);  arg209_1 = None
        unsqueeze_417: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_416, -1);  unsqueeze_416 = None
        add_125: "f32[1, 112, 14, 14]" = torch.ops.aten.add.Tensor(mul_98, unsqueeze_417);  mul_98 = unsqueeze_417 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:168 in forward, code: result += input
        add_126: "f32[1, 112, 14, 14]" = torch.ops.aten.add.Tensor(add_125, add_114);  add_125 = add_114 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_33: "f32[1, 672, 14, 14]" = torch.ops.aten.convolution.default(add_126, arg210_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_126 = arg210_1 = None
        unsqueeze_418: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg211_1, -1);  arg211_1 = None
        unsqueeze_419: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_418, -1);  unsqueeze_418 = None
        sub_33: "f32[1, 672, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_33, unsqueeze_419);  convolution_33 = unsqueeze_419 = None
        add_127: "f32[672]" = torch.ops.aten.add.Tensor(arg212_1, 1e-05);  arg212_1 = None
        rsqrt_33: "f32[672]" = torch.ops.aten.rsqrt.default(add_127);  add_127 = None
        unsqueeze_420: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_33, -1);  rsqrt_33 = None
        unsqueeze_421: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_420, -1);  unsqueeze_420 = None
        mul_99: "f32[1, 672, 14, 14]" = torch.ops.aten.mul.Tensor(sub_33, unsqueeze_421);  sub_33 = unsqueeze_421 = None
        unsqueeze_422: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg213_1, -1);  arg213_1 = None
        unsqueeze_423: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_422, -1);  unsqueeze_422 = None
        mul_100: "f32[1, 672, 14, 14]" = torch.ops.aten.mul.Tensor(mul_99, unsqueeze_423);  mul_99 = unsqueeze_423 = None
        unsqueeze_424: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg214_1, -1);  arg214_1 = None
        unsqueeze_425: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_424, -1);  unsqueeze_424 = None
        add_128: "f32[1, 672, 14, 14]" = torch.ops.aten.add.Tensor(mul_100, unsqueeze_425);  mul_100 = unsqueeze_425 = None
        neg_33: "f32[1, 672, 14, 14]" = torch.ops.aten.neg.default(add_128)
        exp_33: "f32[1, 672, 14, 14]" = torch.ops.aten.exp.default(neg_33);  neg_33 = None
        add_129: "f32[1, 672, 14, 14]" = torch.ops.aten.add.Tensor(exp_33, 1);  exp_33 = None
        div_33: "f32[1, 672, 14, 14]" = torch.ops.aten.div.Tensor(add_128, add_129);  add_128 = add_129 = None
        convolution_34: "f32[1, 672, 7, 7]" = torch.ops.aten.convolution.default(div_33, arg215_1, None, [2, 2], [2, 2], [1, 1], False, [0, 0], 672);  div_33 = arg215_1 = None
        unsqueeze_426: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg216_1, -1);  arg216_1 = None
        unsqueeze_427: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_426, -1);  unsqueeze_426 = None
        sub_34: "f32[1, 672, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_34, unsqueeze_427);  convolution_34 = unsqueeze_427 = None
        add_130: "f32[672]" = torch.ops.aten.add.Tensor(arg217_1, 1e-05);  arg217_1 = None
        rsqrt_34: "f32[672]" = torch.ops.aten.rsqrt.default(add_130);  add_130 = None
        unsqueeze_428: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_34, -1);  rsqrt_34 = None
        unsqueeze_429: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_428, -1);  unsqueeze_428 = None
        mul_101: "f32[1, 672, 7, 7]" = torch.ops.aten.mul.Tensor(sub_34, unsqueeze_429);  sub_34 = unsqueeze_429 = None
        unsqueeze_430: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg218_1, -1);  arg218_1 = None
        unsqueeze_431: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_430, -1);  unsqueeze_430 = None
        mul_102: "f32[1, 672, 7, 7]" = torch.ops.aten.mul.Tensor(mul_101, unsqueeze_431);  mul_101 = unsqueeze_431 = None
        unsqueeze_432: "f32[672, 1]" = torch.ops.aten.unsqueeze.default(arg219_1, -1);  arg219_1 = None
        unsqueeze_433: "f32[672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_432, -1);  unsqueeze_432 = None
        add_131: "f32[1, 672, 7, 7]" = torch.ops.aten.add.Tensor(mul_102, unsqueeze_433);  mul_102 = unsqueeze_433 = None
        neg_34: "f32[1, 672, 7, 7]" = torch.ops.aten.neg.default(add_131)
        exp_34: "f32[1, 672, 7, 7]" = torch.ops.aten.exp.default(neg_34);  neg_34 = None
        add_132: "f32[1, 672, 7, 7]" = torch.ops.aten.add.Tensor(exp_34, 1);  exp_34 = None
        div_34: "f32[1, 672, 7, 7]" = torch.ops.aten.div.Tensor(add_131, add_132);  add_131 = add_132 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_11: "f32[1, 672, 1, 1]" = torch.ops.aten.mean.dim(div_34, [-1, -2], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_66: "f32[1, 672]" = torch.ops.aten.reshape.default(mean_11, [1, 672]);  mean_11 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_434: "f32[1, 1, 672]" = torch.ops.aten.unsqueeze.default(view_66, 1);  view_66 = None
        view_67: "f32[28, 672]" = torch.ops.aten.reshape.default(arg220_1, [28, 672]);  arg220_1 = None
        mul_103: "f32[1, 28, 672]" = torch.ops.aten.mul.Tensor(unsqueeze_434, view_67);  unsqueeze_434 = view_67 = None
        sum_23: "f32[1, 28]" = torch.ops.aten.sum.dim_IntList(mul_103, [-1]);  mul_103 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_133: "f32[1, 28]" = torch.ops.aten.add.Tensor(sum_23, arg221_1);  sum_23 = arg221_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_435: "f32[1, 28, 1]" = torch.ops.aten.unsqueeze.default(add_133, 2);  add_133 = None
        unsqueeze_436: "f32[1, 28, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_435, 3);  unsqueeze_435 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        neg_35: "f32[1, 28, 1, 1]" = torch.ops.aten.neg.default(unsqueeze_436)
        exp_35: "f32[1, 28, 1, 1]" = torch.ops.aten.exp.default(neg_35);  neg_35 = None
        add_134: "f32[1, 28, 1, 1]" = torch.ops.aten.add.Tensor(exp_35, 1);  exp_35 = None
        div_35: "f32[1, 28, 1, 1]" = torch.ops.aten.div.Tensor(unsqueeze_436, add_134);  unsqueeze_436 = add_134 = None
        squeeze_22: "f32[1, 28, 1]" = torch.ops.aten.squeeze.dim(div_35, 3);  div_35 = None
        squeeze_23: "f32[1, 28]" = torch.ops.aten.squeeze.dim(squeeze_22, 2);  squeeze_22 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_443: "f32[1, 28, 1]" = torch.ops.aten.unsqueeze.default(squeeze_23, 2);  squeeze_23 = None
        unsqueeze_444: "f32[1, 28, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_443, 3);  unsqueeze_443 = None
        view_71: "f32[1, 28]" = torch.ops.aten.reshape.default(unsqueeze_444, [1, 28]);  unsqueeze_444 = None
        unsqueeze_445: "f32[1, 1, 28]" = torch.ops.aten.unsqueeze.default(view_71, 1);  view_71 = None
        view_70: "f32[672, 28]" = torch.ops.aten.reshape.default(arg222_1, [672, 28]);  arg222_1 = None
        mul_104: "f32[1, 672, 28]" = torch.ops.aten.mul.Tensor(unsqueeze_445, view_70);  unsqueeze_445 = view_70 = None
        sum_24: "f32[1, 672]" = torch.ops.aten.sum.dim_IntList(mul_104, [-1]);  mul_104 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_135: "f32[1, 672]" = torch.ops.aten.add.Tensor(sum_24, arg223_1);  sum_24 = arg223_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_446: "f32[1, 672, 1]" = torch.ops.aten.unsqueeze.default(add_135, 2);  add_135 = None
        unsqueeze_447: "f32[1, 672, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_446, 3);  unsqueeze_446 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_11: "f32[1, 672, 1, 1]" = torch.ops.aten.sigmoid.default(unsqueeze_447);  unsqueeze_447 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_105: "f32[1, 672, 7, 7]" = torch.ops.aten.mul.Tensor(sigmoid_11, div_34);  sigmoid_11 = div_34 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_35: "f32[1, 192, 7, 7]" = torch.ops.aten.convolution.default(mul_105, arg224_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_105 = arg224_1 = None
        unsqueeze_448: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg225_1, -1);  arg225_1 = None
        unsqueeze_449: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_448, -1);  unsqueeze_448 = None
        sub_35: "f32[1, 192, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_35, unsqueeze_449);  convolution_35 = unsqueeze_449 = None
        add_136: "f32[192]" = torch.ops.aten.add.Tensor(arg226_1, 1e-05);  arg226_1 = None
        rsqrt_35: "f32[192]" = torch.ops.aten.rsqrt.default(add_136);  add_136 = None
        unsqueeze_450: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_35, -1);  rsqrt_35 = None
        unsqueeze_451: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_450, -1);  unsqueeze_450 = None
        mul_106: "f32[1, 192, 7, 7]" = torch.ops.aten.mul.Tensor(sub_35, unsqueeze_451);  sub_35 = unsqueeze_451 = None
        unsqueeze_452: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg227_1, -1);  arg227_1 = None
        unsqueeze_453: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_452, -1);  unsqueeze_452 = None
        mul_107: "f32[1, 192, 7, 7]" = torch.ops.aten.mul.Tensor(mul_106, unsqueeze_453);  mul_106 = unsqueeze_453 = None
        unsqueeze_454: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg228_1, -1);  arg228_1 = None
        unsqueeze_455: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_454, -1);  unsqueeze_454 = None
        add_137: "f32[1, 192, 7, 7]" = torch.ops.aten.add.Tensor(mul_107, unsqueeze_455);  mul_107 = unsqueeze_455 = None
        convolution_36: "f32[1, 1152, 7, 7]" = torch.ops.aten.convolution.default(add_137, arg229_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg229_1 = None
        unsqueeze_456: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg230_1, -1);  arg230_1 = None
        unsqueeze_457: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_456, -1);  unsqueeze_456 = None
        sub_36: "f32[1, 1152, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_36, unsqueeze_457);  convolution_36 = unsqueeze_457 = None
        add_138: "f32[1152]" = torch.ops.aten.add.Tensor(arg231_1, 1e-05);  arg231_1 = None
        rsqrt_36: "f32[1152]" = torch.ops.aten.rsqrt.default(add_138);  add_138 = None
        unsqueeze_458: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_36, -1);  rsqrt_36 = None
        unsqueeze_459: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_458, -1);  unsqueeze_458 = None
        mul_108: "f32[1, 1152, 7, 7]" = torch.ops.aten.mul.Tensor(sub_36, unsqueeze_459);  sub_36 = unsqueeze_459 = None
        unsqueeze_460: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg232_1, -1);  arg232_1 = None
        unsqueeze_461: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_460, -1);  unsqueeze_460 = None
        mul_109: "f32[1, 1152, 7, 7]" = torch.ops.aten.mul.Tensor(mul_108, unsqueeze_461);  mul_108 = unsqueeze_461 = None
        unsqueeze_462: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg233_1, -1);  arg233_1 = None
        unsqueeze_463: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_462, -1);  unsqueeze_462 = None
        add_139: "f32[1, 1152, 7, 7]" = torch.ops.aten.add.Tensor(mul_109, unsqueeze_463);  mul_109 = unsqueeze_463 = None
        neg_36: "f32[1, 1152, 7, 7]" = torch.ops.aten.neg.default(add_139)
        exp_36: "f32[1, 1152, 7, 7]" = torch.ops.aten.exp.default(neg_36);  neg_36 = None
        add_140: "f32[1, 1152, 7, 7]" = torch.ops.aten.add.Tensor(exp_36, 1);  exp_36 = None
        div_36: "f32[1, 1152, 7, 7]" = torch.ops.aten.div.Tensor(add_139, add_140);  add_139 = add_140 = None
        convolution_37: "f32[1, 1152, 7, 7]" = torch.ops.aten.convolution.default(div_36, arg234_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 1152);  div_36 = arg234_1 = None
        unsqueeze_464: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg235_1, -1);  arg235_1 = None
        unsqueeze_465: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_464, -1);  unsqueeze_464 = None
        sub_37: "f32[1, 1152, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_37, unsqueeze_465);  convolution_37 = unsqueeze_465 = None
        add_141: "f32[1152]" = torch.ops.aten.add.Tensor(arg236_1, 1e-05);  arg236_1 = None
        rsqrt_37: "f32[1152]" = torch.ops.aten.rsqrt.default(add_141);  add_141 = None
        unsqueeze_466: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_37, -1);  rsqrt_37 = None
        unsqueeze_467: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_466, -1);  unsqueeze_466 = None
        mul_110: "f32[1, 1152, 7, 7]" = torch.ops.aten.mul.Tensor(sub_37, unsqueeze_467);  sub_37 = unsqueeze_467 = None
        unsqueeze_468: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg237_1, -1);  arg237_1 = None
        unsqueeze_469: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_468, -1);  unsqueeze_468 = None
        mul_111: "f32[1, 1152, 7, 7]" = torch.ops.aten.mul.Tensor(mul_110, unsqueeze_469);  mul_110 = unsqueeze_469 = None
        unsqueeze_470: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg238_1, -1);  arg238_1 = None
        unsqueeze_471: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_470, -1);  unsqueeze_470 = None
        add_142: "f32[1, 1152, 7, 7]" = torch.ops.aten.add.Tensor(mul_111, unsqueeze_471);  mul_111 = unsqueeze_471 = None
        neg_37: "f32[1, 1152, 7, 7]" = torch.ops.aten.neg.default(add_142)
        exp_37: "f32[1, 1152, 7, 7]" = torch.ops.aten.exp.default(neg_37);  neg_37 = None
        add_143: "f32[1, 1152, 7, 7]" = torch.ops.aten.add.Tensor(exp_37, 1);  exp_37 = None
        div_37: "f32[1, 1152, 7, 7]" = torch.ops.aten.div.Tensor(add_142, add_143);  add_142 = add_143 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_12: "f32[1, 1152, 1, 1]" = torch.ops.aten.mean.dim(div_37, [-1, -2], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_72: "f32[1, 1152]" = torch.ops.aten.reshape.default(mean_12, [1, 1152]);  mean_12 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_472: "f32[1, 1, 1152]" = torch.ops.aten.unsqueeze.default(view_72, 1);  view_72 = None
        view_73: "f32[48, 1152]" = torch.ops.aten.reshape.default(arg239_1, [48, 1152]);  arg239_1 = None
        mul_112: "f32[1, 48, 1152]" = torch.ops.aten.mul.Tensor(unsqueeze_472, view_73);  unsqueeze_472 = view_73 = None
        sum_25: "f32[1, 48]" = torch.ops.aten.sum.dim_IntList(mul_112, [-1]);  mul_112 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_144: "f32[1, 48]" = torch.ops.aten.add.Tensor(sum_25, arg240_1);  sum_25 = arg240_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_473: "f32[1, 48, 1]" = torch.ops.aten.unsqueeze.default(add_144, 2);  add_144 = None
        unsqueeze_474: "f32[1, 48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_473, 3);  unsqueeze_473 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        neg_38: "f32[1, 48, 1, 1]" = torch.ops.aten.neg.default(unsqueeze_474)
        exp_38: "f32[1, 48, 1, 1]" = torch.ops.aten.exp.default(neg_38);  neg_38 = None
        add_145: "f32[1, 48, 1, 1]" = torch.ops.aten.add.Tensor(exp_38, 1);  exp_38 = None
        div_38: "f32[1, 48, 1, 1]" = torch.ops.aten.div.Tensor(unsqueeze_474, add_145);  unsqueeze_474 = add_145 = None
        squeeze_24: "f32[1, 48, 1]" = torch.ops.aten.squeeze.dim(div_38, 3);  div_38 = None
        squeeze_25: "f32[1, 48]" = torch.ops.aten.squeeze.dim(squeeze_24, 2);  squeeze_24 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_481: "f32[1, 48, 1]" = torch.ops.aten.unsqueeze.default(squeeze_25, 2);  squeeze_25 = None
        unsqueeze_482: "f32[1, 48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_481, 3);  unsqueeze_481 = None
        view_77: "f32[1, 48]" = torch.ops.aten.reshape.default(unsqueeze_482, [1, 48]);  unsqueeze_482 = None
        unsqueeze_483: "f32[1, 1, 48]" = torch.ops.aten.unsqueeze.default(view_77, 1);  view_77 = None
        view_76: "f32[1152, 48]" = torch.ops.aten.reshape.default(arg241_1, [1152, 48]);  arg241_1 = None
        mul_113: "f32[1, 1152, 48]" = torch.ops.aten.mul.Tensor(unsqueeze_483, view_76);  unsqueeze_483 = view_76 = None
        sum_26: "f32[1, 1152]" = torch.ops.aten.sum.dim_IntList(mul_113, [-1]);  mul_113 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_146: "f32[1, 1152]" = torch.ops.aten.add.Tensor(sum_26, arg242_1);  sum_26 = arg242_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_484: "f32[1, 1152, 1]" = torch.ops.aten.unsqueeze.default(add_146, 2);  add_146 = None
        unsqueeze_485: "f32[1, 1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_484, 3);  unsqueeze_484 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_12: "f32[1, 1152, 1, 1]" = torch.ops.aten.sigmoid.default(unsqueeze_485);  unsqueeze_485 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_114: "f32[1, 1152, 7, 7]" = torch.ops.aten.mul.Tensor(sigmoid_12, div_37);  sigmoid_12 = div_37 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_38: "f32[1, 192, 7, 7]" = torch.ops.aten.convolution.default(mul_114, arg243_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_114 = arg243_1 = None
        unsqueeze_486: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg244_1, -1);  arg244_1 = None
        unsqueeze_487: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_486, -1);  unsqueeze_486 = None
        sub_38: "f32[1, 192, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_38, unsqueeze_487);  convolution_38 = unsqueeze_487 = None
        add_147: "f32[192]" = torch.ops.aten.add.Tensor(arg245_1, 1e-05);  arg245_1 = None
        rsqrt_38: "f32[192]" = torch.ops.aten.rsqrt.default(add_147);  add_147 = None
        unsqueeze_488: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_38, -1);  rsqrt_38 = None
        unsqueeze_489: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_488, -1);  unsqueeze_488 = None
        mul_115: "f32[1, 192, 7, 7]" = torch.ops.aten.mul.Tensor(sub_38, unsqueeze_489);  sub_38 = unsqueeze_489 = None
        unsqueeze_490: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg246_1, -1);  arg246_1 = None
        unsqueeze_491: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_490, -1);  unsqueeze_490 = None
        mul_116: "f32[1, 192, 7, 7]" = torch.ops.aten.mul.Tensor(mul_115, unsqueeze_491);  mul_115 = unsqueeze_491 = None
        unsqueeze_492: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg247_1, -1);  arg247_1 = None
        unsqueeze_493: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_492, -1);  unsqueeze_492 = None
        add_148: "f32[1, 192, 7, 7]" = torch.ops.aten.add.Tensor(mul_116, unsqueeze_493);  mul_116 = unsqueeze_493 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:168 in forward, code: result += input
        add_149: "f32[1, 192, 7, 7]" = torch.ops.aten.add.Tensor(add_148, add_137);  add_148 = add_137 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_39: "f32[1, 1152, 7, 7]" = torch.ops.aten.convolution.default(add_149, arg248_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg248_1 = None
        unsqueeze_494: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg249_1, -1);  arg249_1 = None
        unsqueeze_495: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_494, -1);  unsqueeze_494 = None
        sub_39: "f32[1, 1152, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_39, unsqueeze_495);  convolution_39 = unsqueeze_495 = None
        add_150: "f32[1152]" = torch.ops.aten.add.Tensor(arg250_1, 1e-05);  arg250_1 = None
        rsqrt_39: "f32[1152]" = torch.ops.aten.rsqrt.default(add_150);  add_150 = None
        unsqueeze_496: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_39, -1);  rsqrt_39 = None
        unsqueeze_497: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_496, -1);  unsqueeze_496 = None
        mul_117: "f32[1, 1152, 7, 7]" = torch.ops.aten.mul.Tensor(sub_39, unsqueeze_497);  sub_39 = unsqueeze_497 = None
        unsqueeze_498: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg251_1, -1);  arg251_1 = None
        unsqueeze_499: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_498, -1);  unsqueeze_498 = None
        mul_118: "f32[1, 1152, 7, 7]" = torch.ops.aten.mul.Tensor(mul_117, unsqueeze_499);  mul_117 = unsqueeze_499 = None
        unsqueeze_500: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg252_1, -1);  arg252_1 = None
        unsqueeze_501: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_500, -1);  unsqueeze_500 = None
        add_151: "f32[1, 1152, 7, 7]" = torch.ops.aten.add.Tensor(mul_118, unsqueeze_501);  mul_118 = unsqueeze_501 = None
        neg_39: "f32[1, 1152, 7, 7]" = torch.ops.aten.neg.default(add_151)
        exp_39: "f32[1, 1152, 7, 7]" = torch.ops.aten.exp.default(neg_39);  neg_39 = None
        add_152: "f32[1, 1152, 7, 7]" = torch.ops.aten.add.Tensor(exp_39, 1);  exp_39 = None
        div_39: "f32[1, 1152, 7, 7]" = torch.ops.aten.div.Tensor(add_151, add_152);  add_151 = add_152 = None
        convolution_40: "f32[1, 1152, 7, 7]" = torch.ops.aten.convolution.default(div_39, arg253_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 1152);  div_39 = arg253_1 = None
        unsqueeze_502: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg254_1, -1);  arg254_1 = None
        unsqueeze_503: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_502, -1);  unsqueeze_502 = None
        sub_40: "f32[1, 1152, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_40, unsqueeze_503);  convolution_40 = unsqueeze_503 = None
        add_153: "f32[1152]" = torch.ops.aten.add.Tensor(arg255_1, 1e-05);  arg255_1 = None
        rsqrt_40: "f32[1152]" = torch.ops.aten.rsqrt.default(add_153);  add_153 = None
        unsqueeze_504: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_40, -1);  rsqrt_40 = None
        unsqueeze_505: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_504, -1);  unsqueeze_504 = None
        mul_119: "f32[1, 1152, 7, 7]" = torch.ops.aten.mul.Tensor(sub_40, unsqueeze_505);  sub_40 = unsqueeze_505 = None
        unsqueeze_506: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg256_1, -1);  arg256_1 = None
        unsqueeze_507: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_506, -1);  unsqueeze_506 = None
        mul_120: "f32[1, 1152, 7, 7]" = torch.ops.aten.mul.Tensor(mul_119, unsqueeze_507);  mul_119 = unsqueeze_507 = None
        unsqueeze_508: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg257_1, -1);  arg257_1 = None
        unsqueeze_509: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_508, -1);  unsqueeze_508 = None
        add_154: "f32[1, 1152, 7, 7]" = torch.ops.aten.add.Tensor(mul_120, unsqueeze_509);  mul_120 = unsqueeze_509 = None
        neg_40: "f32[1, 1152, 7, 7]" = torch.ops.aten.neg.default(add_154)
        exp_40: "f32[1, 1152, 7, 7]" = torch.ops.aten.exp.default(neg_40);  neg_40 = None
        add_155: "f32[1, 1152, 7, 7]" = torch.ops.aten.add.Tensor(exp_40, 1);  exp_40 = None
        div_40: "f32[1, 1152, 7, 7]" = torch.ops.aten.div.Tensor(add_154, add_155);  add_154 = add_155 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_13: "f32[1, 1152, 1, 1]" = torch.ops.aten.mean.dim(div_40, [-1, -2], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_78: "f32[1, 1152]" = torch.ops.aten.reshape.default(mean_13, [1, 1152]);  mean_13 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_510: "f32[1, 1, 1152]" = torch.ops.aten.unsqueeze.default(view_78, 1);  view_78 = None
        view_79: "f32[48, 1152]" = torch.ops.aten.reshape.default(arg258_1, [48, 1152]);  arg258_1 = None
        mul_121: "f32[1, 48, 1152]" = torch.ops.aten.mul.Tensor(unsqueeze_510, view_79);  unsqueeze_510 = view_79 = None
        sum_27: "f32[1, 48]" = torch.ops.aten.sum.dim_IntList(mul_121, [-1]);  mul_121 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_156: "f32[1, 48]" = torch.ops.aten.add.Tensor(sum_27, arg259_1);  sum_27 = arg259_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_511: "f32[1, 48, 1]" = torch.ops.aten.unsqueeze.default(add_156, 2);  add_156 = None
        unsqueeze_512: "f32[1, 48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_511, 3);  unsqueeze_511 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        neg_41: "f32[1, 48, 1, 1]" = torch.ops.aten.neg.default(unsqueeze_512)
        exp_41: "f32[1, 48, 1, 1]" = torch.ops.aten.exp.default(neg_41);  neg_41 = None
        add_157: "f32[1, 48, 1, 1]" = torch.ops.aten.add.Tensor(exp_41, 1);  exp_41 = None
        div_41: "f32[1, 48, 1, 1]" = torch.ops.aten.div.Tensor(unsqueeze_512, add_157);  unsqueeze_512 = add_157 = None
        squeeze_26: "f32[1, 48, 1]" = torch.ops.aten.squeeze.dim(div_41, 3);  div_41 = None
        squeeze_27: "f32[1, 48]" = torch.ops.aten.squeeze.dim(squeeze_26, 2);  squeeze_26 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_519: "f32[1, 48, 1]" = torch.ops.aten.unsqueeze.default(squeeze_27, 2);  squeeze_27 = None
        unsqueeze_520: "f32[1, 48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_519, 3);  unsqueeze_519 = None
        view_83: "f32[1, 48]" = torch.ops.aten.reshape.default(unsqueeze_520, [1, 48]);  unsqueeze_520 = None
        unsqueeze_521: "f32[1, 1, 48]" = torch.ops.aten.unsqueeze.default(view_83, 1);  view_83 = None
        view_82: "f32[1152, 48]" = torch.ops.aten.reshape.default(arg260_1, [1152, 48]);  arg260_1 = None
        mul_122: "f32[1, 1152, 48]" = torch.ops.aten.mul.Tensor(unsqueeze_521, view_82);  unsqueeze_521 = view_82 = None
        sum_28: "f32[1, 1152]" = torch.ops.aten.sum.dim_IntList(mul_122, [-1]);  mul_122 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_158: "f32[1, 1152]" = torch.ops.aten.add.Tensor(sum_28, arg261_1);  sum_28 = arg261_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_522: "f32[1, 1152, 1]" = torch.ops.aten.unsqueeze.default(add_158, 2);  add_158 = None
        unsqueeze_523: "f32[1, 1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_522, 3);  unsqueeze_522 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_13: "f32[1, 1152, 1, 1]" = torch.ops.aten.sigmoid.default(unsqueeze_523);  unsqueeze_523 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_123: "f32[1, 1152, 7, 7]" = torch.ops.aten.mul.Tensor(sigmoid_13, div_40);  sigmoid_13 = div_40 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_41: "f32[1, 192, 7, 7]" = torch.ops.aten.convolution.default(mul_123, arg262_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_123 = arg262_1 = None
        unsqueeze_524: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg263_1, -1);  arg263_1 = None
        unsqueeze_525: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_524, -1);  unsqueeze_524 = None
        sub_41: "f32[1, 192, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_41, unsqueeze_525);  convolution_41 = unsqueeze_525 = None
        add_159: "f32[192]" = torch.ops.aten.add.Tensor(arg264_1, 1e-05);  arg264_1 = None
        rsqrt_41: "f32[192]" = torch.ops.aten.rsqrt.default(add_159);  add_159 = None
        unsqueeze_526: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_41, -1);  rsqrt_41 = None
        unsqueeze_527: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_526, -1);  unsqueeze_526 = None
        mul_124: "f32[1, 192, 7, 7]" = torch.ops.aten.mul.Tensor(sub_41, unsqueeze_527);  sub_41 = unsqueeze_527 = None
        unsqueeze_528: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg265_1, -1);  arg265_1 = None
        unsqueeze_529: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_528, -1);  unsqueeze_528 = None
        mul_125: "f32[1, 192, 7, 7]" = torch.ops.aten.mul.Tensor(mul_124, unsqueeze_529);  mul_124 = unsqueeze_529 = None
        unsqueeze_530: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg266_1, -1);  arg266_1 = None
        unsqueeze_531: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_530, -1);  unsqueeze_530 = None
        add_160: "f32[1, 192, 7, 7]" = torch.ops.aten.add.Tensor(mul_125, unsqueeze_531);  mul_125 = unsqueeze_531 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:168 in forward, code: result += input
        add_161: "f32[1, 192, 7, 7]" = torch.ops.aten.add.Tensor(add_160, add_149);  add_160 = add_149 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_42: "f32[1, 1152, 7, 7]" = torch.ops.aten.convolution.default(add_161, arg267_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg267_1 = None
        unsqueeze_532: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg268_1, -1);  arg268_1 = None
        unsqueeze_533: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_532, -1);  unsqueeze_532 = None
        sub_42: "f32[1, 1152, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_42, unsqueeze_533);  convolution_42 = unsqueeze_533 = None
        add_162: "f32[1152]" = torch.ops.aten.add.Tensor(arg269_1, 1e-05);  arg269_1 = None
        rsqrt_42: "f32[1152]" = torch.ops.aten.rsqrt.default(add_162);  add_162 = None
        unsqueeze_534: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_42, -1);  rsqrt_42 = None
        unsqueeze_535: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_534, -1);  unsqueeze_534 = None
        mul_126: "f32[1, 1152, 7, 7]" = torch.ops.aten.mul.Tensor(sub_42, unsqueeze_535);  sub_42 = unsqueeze_535 = None
        unsqueeze_536: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg270_1, -1);  arg270_1 = None
        unsqueeze_537: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_536, -1);  unsqueeze_536 = None
        mul_127: "f32[1, 1152, 7, 7]" = torch.ops.aten.mul.Tensor(mul_126, unsqueeze_537);  mul_126 = unsqueeze_537 = None
        unsqueeze_538: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg271_1, -1);  arg271_1 = None
        unsqueeze_539: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_538, -1);  unsqueeze_538 = None
        add_163: "f32[1, 1152, 7, 7]" = torch.ops.aten.add.Tensor(mul_127, unsqueeze_539);  mul_127 = unsqueeze_539 = None
        neg_42: "f32[1, 1152, 7, 7]" = torch.ops.aten.neg.default(add_163)
        exp_42: "f32[1, 1152, 7, 7]" = torch.ops.aten.exp.default(neg_42);  neg_42 = None
        add_164: "f32[1, 1152, 7, 7]" = torch.ops.aten.add.Tensor(exp_42, 1);  exp_42 = None
        div_42: "f32[1, 1152, 7, 7]" = torch.ops.aten.div.Tensor(add_163, add_164);  add_163 = add_164 = None
        convolution_43: "f32[1, 1152, 7, 7]" = torch.ops.aten.convolution.default(div_42, arg272_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 1152);  div_42 = arg272_1 = None
        unsqueeze_540: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg273_1, -1);  arg273_1 = None
        unsqueeze_541: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_540, -1);  unsqueeze_540 = None
        sub_43: "f32[1, 1152, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_43, unsqueeze_541);  convolution_43 = unsqueeze_541 = None
        add_165: "f32[1152]" = torch.ops.aten.add.Tensor(arg274_1, 1e-05);  arg274_1 = None
        rsqrt_43: "f32[1152]" = torch.ops.aten.rsqrt.default(add_165);  add_165 = None
        unsqueeze_542: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_43, -1);  rsqrt_43 = None
        unsqueeze_543: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_542, -1);  unsqueeze_542 = None
        mul_128: "f32[1, 1152, 7, 7]" = torch.ops.aten.mul.Tensor(sub_43, unsqueeze_543);  sub_43 = unsqueeze_543 = None
        unsqueeze_544: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg275_1, -1);  arg275_1 = None
        unsqueeze_545: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_544, -1);  unsqueeze_544 = None
        mul_129: "f32[1, 1152, 7, 7]" = torch.ops.aten.mul.Tensor(mul_128, unsqueeze_545);  mul_128 = unsqueeze_545 = None
        unsqueeze_546: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg276_1, -1);  arg276_1 = None
        unsqueeze_547: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_546, -1);  unsqueeze_546 = None
        add_166: "f32[1, 1152, 7, 7]" = torch.ops.aten.add.Tensor(mul_129, unsqueeze_547);  mul_129 = unsqueeze_547 = None
        neg_43: "f32[1, 1152, 7, 7]" = torch.ops.aten.neg.default(add_166)
        exp_43: "f32[1, 1152, 7, 7]" = torch.ops.aten.exp.default(neg_43);  neg_43 = None
        add_167: "f32[1, 1152, 7, 7]" = torch.ops.aten.add.Tensor(exp_43, 1);  exp_43 = None
        div_43: "f32[1, 1152, 7, 7]" = torch.ops.aten.div.Tensor(add_166, add_167);  add_166 = add_167 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_14: "f32[1, 1152, 1, 1]" = torch.ops.aten.mean.dim(div_43, [-1, -2], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_84: "f32[1, 1152]" = torch.ops.aten.reshape.default(mean_14, [1, 1152]);  mean_14 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_548: "f32[1, 1, 1152]" = torch.ops.aten.unsqueeze.default(view_84, 1);  view_84 = None
        view_85: "f32[48, 1152]" = torch.ops.aten.reshape.default(arg277_1, [48, 1152]);  arg277_1 = None
        mul_130: "f32[1, 48, 1152]" = torch.ops.aten.mul.Tensor(unsqueeze_548, view_85);  unsqueeze_548 = view_85 = None
        sum_29: "f32[1, 48]" = torch.ops.aten.sum.dim_IntList(mul_130, [-1]);  mul_130 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_168: "f32[1, 48]" = torch.ops.aten.add.Tensor(sum_29, arg278_1);  sum_29 = arg278_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_549: "f32[1, 48, 1]" = torch.ops.aten.unsqueeze.default(add_168, 2);  add_168 = None
        unsqueeze_550: "f32[1, 48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_549, 3);  unsqueeze_549 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        neg_44: "f32[1, 48, 1, 1]" = torch.ops.aten.neg.default(unsqueeze_550)
        exp_44: "f32[1, 48, 1, 1]" = torch.ops.aten.exp.default(neg_44);  neg_44 = None
        add_169: "f32[1, 48, 1, 1]" = torch.ops.aten.add.Tensor(exp_44, 1);  exp_44 = None
        div_44: "f32[1, 48, 1, 1]" = torch.ops.aten.div.Tensor(unsqueeze_550, add_169);  unsqueeze_550 = add_169 = None
        squeeze_28: "f32[1, 48, 1]" = torch.ops.aten.squeeze.dim(div_44, 3);  div_44 = None
        squeeze_29: "f32[1, 48]" = torch.ops.aten.squeeze.dim(squeeze_28, 2);  squeeze_28 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_557: "f32[1, 48, 1]" = torch.ops.aten.unsqueeze.default(squeeze_29, 2);  squeeze_29 = None
        unsqueeze_558: "f32[1, 48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_557, 3);  unsqueeze_557 = None
        view_89: "f32[1, 48]" = torch.ops.aten.reshape.default(unsqueeze_558, [1, 48]);  unsqueeze_558 = None
        unsqueeze_559: "f32[1, 1, 48]" = torch.ops.aten.unsqueeze.default(view_89, 1);  view_89 = None
        view_88: "f32[1152, 48]" = torch.ops.aten.reshape.default(arg279_1, [1152, 48]);  arg279_1 = None
        mul_131: "f32[1, 1152, 48]" = torch.ops.aten.mul.Tensor(unsqueeze_559, view_88);  unsqueeze_559 = view_88 = None
        sum_30: "f32[1, 1152]" = torch.ops.aten.sum.dim_IntList(mul_131, [-1]);  mul_131 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_170: "f32[1, 1152]" = torch.ops.aten.add.Tensor(sum_30, arg280_1);  sum_30 = arg280_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_560: "f32[1, 1152, 1]" = torch.ops.aten.unsqueeze.default(add_170, 2);  add_170 = None
        unsqueeze_561: "f32[1, 1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_560, 3);  unsqueeze_560 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_14: "f32[1, 1152, 1, 1]" = torch.ops.aten.sigmoid.default(unsqueeze_561);  unsqueeze_561 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_132: "f32[1, 1152, 7, 7]" = torch.ops.aten.mul.Tensor(sigmoid_14, div_43);  sigmoid_14 = div_43 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_44: "f32[1, 192, 7, 7]" = torch.ops.aten.convolution.default(mul_132, arg281_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_132 = arg281_1 = None
        unsqueeze_562: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg282_1, -1);  arg282_1 = None
        unsqueeze_563: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_562, -1);  unsqueeze_562 = None
        sub_44: "f32[1, 192, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_44, unsqueeze_563);  convolution_44 = unsqueeze_563 = None
        add_171: "f32[192]" = torch.ops.aten.add.Tensor(arg283_1, 1e-05);  arg283_1 = None
        rsqrt_44: "f32[192]" = torch.ops.aten.rsqrt.default(add_171);  add_171 = None
        unsqueeze_564: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_44, -1);  rsqrt_44 = None
        unsqueeze_565: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_564, -1);  unsqueeze_564 = None
        mul_133: "f32[1, 192, 7, 7]" = torch.ops.aten.mul.Tensor(sub_44, unsqueeze_565);  sub_44 = unsqueeze_565 = None
        unsqueeze_566: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg284_1, -1);  arg284_1 = None
        unsqueeze_567: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_566, -1);  unsqueeze_566 = None
        mul_134: "f32[1, 192, 7, 7]" = torch.ops.aten.mul.Tensor(mul_133, unsqueeze_567);  mul_133 = unsqueeze_567 = None
        unsqueeze_568: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg285_1, -1);  arg285_1 = None
        unsqueeze_569: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_568, -1);  unsqueeze_568 = None
        add_172: "f32[1, 192, 7, 7]" = torch.ops.aten.add.Tensor(mul_134, unsqueeze_569);  mul_134 = unsqueeze_569 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:168 in forward, code: result += input
        add_173: "f32[1, 192, 7, 7]" = torch.ops.aten.add.Tensor(add_172, add_161);  add_172 = add_161 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_45: "f32[1, 1152, 7, 7]" = torch.ops.aten.convolution.default(add_173, arg286_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_173 = arg286_1 = None
        unsqueeze_570: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg287_1, -1);  arg287_1 = None
        unsqueeze_571: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_570, -1);  unsqueeze_570 = None
        sub_45: "f32[1, 1152, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_45, unsqueeze_571);  convolution_45 = unsqueeze_571 = None
        add_174: "f32[1152]" = torch.ops.aten.add.Tensor(arg288_1, 1e-05);  arg288_1 = None
        rsqrt_45: "f32[1152]" = torch.ops.aten.rsqrt.default(add_174);  add_174 = None
        unsqueeze_572: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_45, -1);  rsqrt_45 = None
        unsqueeze_573: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_572, -1);  unsqueeze_572 = None
        mul_135: "f32[1, 1152, 7, 7]" = torch.ops.aten.mul.Tensor(sub_45, unsqueeze_573);  sub_45 = unsqueeze_573 = None
        unsqueeze_574: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg289_1, -1);  arg289_1 = None
        unsqueeze_575: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_574, -1);  unsqueeze_574 = None
        mul_136: "f32[1, 1152, 7, 7]" = torch.ops.aten.mul.Tensor(mul_135, unsqueeze_575);  mul_135 = unsqueeze_575 = None
        unsqueeze_576: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg290_1, -1);  arg290_1 = None
        unsqueeze_577: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_576, -1);  unsqueeze_576 = None
        add_175: "f32[1, 1152, 7, 7]" = torch.ops.aten.add.Tensor(mul_136, unsqueeze_577);  mul_136 = unsqueeze_577 = None
        neg_45: "f32[1, 1152, 7, 7]" = torch.ops.aten.neg.default(add_175)
        exp_45: "f32[1, 1152, 7, 7]" = torch.ops.aten.exp.default(neg_45);  neg_45 = None
        add_176: "f32[1, 1152, 7, 7]" = torch.ops.aten.add.Tensor(exp_45, 1);  exp_45 = None
        div_45: "f32[1, 1152, 7, 7]" = torch.ops.aten.div.Tensor(add_175, add_176);  add_175 = add_176 = None
        convolution_46: "f32[1, 1152, 7, 7]" = torch.ops.aten.convolution.default(div_45, arg291_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1152);  div_45 = arg291_1 = None
        unsqueeze_578: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg292_1, -1);  arg292_1 = None
        unsqueeze_579: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_578, -1);  unsqueeze_578 = None
        sub_46: "f32[1, 1152, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_46, unsqueeze_579);  convolution_46 = unsqueeze_579 = None
        add_177: "f32[1152]" = torch.ops.aten.add.Tensor(arg293_1, 1e-05);  arg293_1 = None
        rsqrt_46: "f32[1152]" = torch.ops.aten.rsqrt.default(add_177);  add_177 = None
        unsqueeze_580: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_46, -1);  rsqrt_46 = None
        unsqueeze_581: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_580, -1);  unsqueeze_580 = None
        mul_137: "f32[1, 1152, 7, 7]" = torch.ops.aten.mul.Tensor(sub_46, unsqueeze_581);  sub_46 = unsqueeze_581 = None
        unsqueeze_582: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg294_1, -1);  arg294_1 = None
        unsqueeze_583: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_582, -1);  unsqueeze_582 = None
        mul_138: "f32[1, 1152, 7, 7]" = torch.ops.aten.mul.Tensor(mul_137, unsqueeze_583);  mul_137 = unsqueeze_583 = None
        unsqueeze_584: "f32[1152, 1]" = torch.ops.aten.unsqueeze.default(arg295_1, -1);  arg295_1 = None
        unsqueeze_585: "f32[1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_584, -1);  unsqueeze_584 = None
        add_178: "f32[1, 1152, 7, 7]" = torch.ops.aten.add.Tensor(mul_138, unsqueeze_585);  mul_138 = unsqueeze_585 = None
        neg_46: "f32[1, 1152, 7, 7]" = torch.ops.aten.neg.default(add_178)
        exp_46: "f32[1, 1152, 7, 7]" = torch.ops.aten.exp.default(neg_46);  neg_46 = None
        add_179: "f32[1, 1152, 7, 7]" = torch.ops.aten.add.Tensor(exp_46, 1);  exp_46 = None
        div_46: "f32[1, 1152, 7, 7]" = torch.ops.aten.div.Tensor(add_178, add_179);  add_178 = add_179 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:253 in _scale, code: scale = self.avgpool(input)
        mean_15: "f32[1, 1152, 1, 1]" = torch.ops.aten.mean.dim(div_46, [-1, -2], True)

        # File: /workspace/outputs/survey/code/models.py:83 in channel_sum, code: v=x.flatten(1)
        view_90: "f32[1, 1152]" = torch.ops.aten.reshape.default(mean_15, [1, 1152]);  mean_15 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_586: "f32[1, 1, 1152]" = torch.ops.aten.unsqueeze.default(view_90, 1);  view_90 = None
        view_91: "f32[48, 1152]" = torch.ops.aten.reshape.default(arg296_1, [48, 1152]);  arg296_1 = None
        mul_139: "f32[1, 48, 1152]" = torch.ops.aten.mul.Tensor(unsqueeze_586, view_91);  unsqueeze_586 = view_91 = None
        sum_31: "f32[1, 48]" = torch.ops.aten.sum.dim_IntList(mul_139, [-1]);  mul_139 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_180: "f32[1, 48]" = torch.ops.aten.add.Tensor(sum_31, arg297_1);  sum_31 = arg297_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_587: "f32[1, 48, 1]" = torch.ops.aten.unsqueeze.default(add_180, 2);  add_180 = None
        unsqueeze_588: "f32[1, 48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_587, 3);  unsqueeze_587 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:255 in _scale, code: scale = self.activation(scale)
        neg_47: "f32[1, 48, 1, 1]" = torch.ops.aten.neg.default(unsqueeze_588)
        exp_47: "f32[1, 48, 1, 1]" = torch.ops.aten.exp.default(neg_47);  neg_47 = None
        add_181: "f32[1, 48, 1, 1]" = torch.ops.aten.add.Tensor(exp_47, 1);  exp_47 = None
        div_47: "f32[1, 48, 1, 1]" = torch.ops.aten.div.Tensor(unsqueeze_588, add_181);  unsqueeze_588 = add_181 = None
        squeeze_30: "f32[1, 48, 1]" = torch.ops.aten.squeeze.dim(div_47, 3);  div_47 = None
        squeeze_31: "f32[1, 48]" = torch.ops.aten.squeeze.dim(squeeze_30, 2);  squeeze_30 = None

        # File: /workspace/outputs/survey/code/models.py:84 in channel_sum, code: y=(v[:,None,:]*self.weight.flatten(1)).sum(dim=-1)
        unsqueeze_595: "f32[1, 48, 1]" = torch.ops.aten.unsqueeze.default(squeeze_31, 2);  squeeze_31 = None
        unsqueeze_596: "f32[1, 48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_595, 3);  unsqueeze_595 = None
        view_95: "f32[1, 48]" = torch.ops.aten.reshape.default(unsqueeze_596, [1, 48]);  unsqueeze_596 = None
        unsqueeze_597: "f32[1, 1, 48]" = torch.ops.aten.unsqueeze.default(view_95, 1);  view_95 = None
        view_94: "f32[1152, 48]" = torch.ops.aten.reshape.default(arg298_1, [1152, 48]);  arg298_1 = None
        mul_140: "f32[1, 1152, 48]" = torch.ops.aten.mul.Tensor(unsqueeze_597, view_94);  unsqueeze_597 = view_94 = None
        sum_32: "f32[1, 1152]" = torch.ops.aten.sum.dim_IntList(mul_140, [-1]);  mul_140 = None

        # File: /workspace/outputs/survey/code/models.py:85 in channel_sum, code: if self.bias is not None:y=y+self.bias
        add_182: "f32[1, 1152]" = torch.ops.aten.add.Tensor(sum_32, arg299_1);  sum_32 = arg299_1 = None

        # File: /workspace/outputs/survey/code/models.py:86 in channel_sum, code: return y[:,:,None,None]
        unsqueeze_598: "f32[1, 1152, 1]" = torch.ops.aten.unsqueeze.default(add_182, 2);  add_182 = None
        unsqueeze_599: "f32[1, 1152, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_598, 3);  unsqueeze_598 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:257 in _scale, code: return self.scale_activation(scale)
        sigmoid_15: "f32[1, 1152, 1, 1]" = torch.ops.aten.sigmoid.default(unsqueeze_599);  unsqueeze_599 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:261 in forward, code: return scale * input
        mul_141: "f32[1, 1152, 7, 7]" = torch.ops.aten.mul.Tensor(sigmoid_15, div_46);  sigmoid_15 = div_46 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:165 in forward, code: result = self.block(input)
        convolution_47: "f32[1, 320, 7, 7]" = torch.ops.aten.convolution.default(mul_141, arg300_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_141 = arg300_1 = None
        unsqueeze_600: "f32[320, 1]" = torch.ops.aten.unsqueeze.default(arg301_1, -1);  arg301_1 = None
        unsqueeze_601: "f32[320, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_600, -1);  unsqueeze_600 = None
        sub_47: "f32[1, 320, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_47, unsqueeze_601);  convolution_47 = unsqueeze_601 = None
        add_183: "f32[320]" = torch.ops.aten.add.Tensor(arg302_1, 1e-05);  arg302_1 = None
        rsqrt_47: "f32[320]" = torch.ops.aten.rsqrt.default(add_183);  add_183 = None
        unsqueeze_602: "f32[320, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_47, -1);  rsqrt_47 = None
        unsqueeze_603: "f32[320, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_602, -1);  unsqueeze_602 = None
        mul_142: "f32[1, 320, 7, 7]" = torch.ops.aten.mul.Tensor(sub_47, unsqueeze_603);  sub_47 = unsqueeze_603 = None
        unsqueeze_604: "f32[320, 1]" = torch.ops.aten.unsqueeze.default(arg303_1, -1);  arg303_1 = None
        unsqueeze_605: "f32[320, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_604, -1);  unsqueeze_604 = None
        mul_143: "f32[1, 320, 7, 7]" = torch.ops.aten.mul.Tensor(mul_142, unsqueeze_605);  mul_142 = unsqueeze_605 = None
        unsqueeze_606: "f32[320, 1]" = torch.ops.aten.unsqueeze.default(arg304_1, -1);  arg304_1 = None
        unsqueeze_607: "f32[320, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_606, -1);  unsqueeze_606 = None
        add_184: "f32[1, 320, 7, 7]" = torch.ops.aten.add.Tensor(mul_143, unsqueeze_607);  mul_143 = unsqueeze_607 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:334 in _forward_impl, code: x = self.features(x)
        convolution_48: "f32[1, 1280, 7, 7]" = torch.ops.aten.convolution.default(add_184, arg305_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_184 = arg305_1 = None
        unsqueeze_608: "f32[1280, 1]" = torch.ops.aten.unsqueeze.default(arg306_1, -1);  arg306_1 = None
        unsqueeze_609: "f32[1280, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_608, -1);  unsqueeze_608 = None
        sub_48: "f32[1, 1280, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_48, unsqueeze_609);  convolution_48 = unsqueeze_609 = None
        add_185: "f32[1280]" = torch.ops.aten.add.Tensor(arg307_1, 1e-05);  arg307_1 = None
        rsqrt_48: "f32[1280]" = torch.ops.aten.rsqrt.default(add_185);  add_185 = None
        unsqueeze_610: "f32[1280, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_48, -1);  rsqrt_48 = None
        unsqueeze_611: "f32[1280, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_610, -1);  unsqueeze_610 = None
        mul_144: "f32[1, 1280, 7, 7]" = torch.ops.aten.mul.Tensor(sub_48, unsqueeze_611);  sub_48 = unsqueeze_611 = None
        unsqueeze_612: "f32[1280, 1]" = torch.ops.aten.unsqueeze.default(arg308_1, -1);  arg308_1 = None
        unsqueeze_613: "f32[1280, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_612, -1);  unsqueeze_612 = None
        mul_145: "f32[1, 1280, 7, 7]" = torch.ops.aten.mul.Tensor(mul_144, unsqueeze_613);  mul_144 = unsqueeze_613 = None
        unsqueeze_614: "f32[1280, 1]" = torch.ops.aten.unsqueeze.default(arg309_1, -1);  arg309_1 = None
        unsqueeze_615: "f32[1280, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_614, -1);  unsqueeze_614 = None
        add_186: "f32[1, 1280, 7, 7]" = torch.ops.aten.add.Tensor(mul_145, unsqueeze_615);  mul_145 = unsqueeze_615 = None
        neg_48: "f32[1, 1280, 7, 7]" = torch.ops.aten.neg.default(add_186)
        exp_48: "f32[1, 1280, 7, 7]" = torch.ops.aten.exp.default(neg_48);  neg_48 = None
        add_187: "f32[1, 1280, 7, 7]" = torch.ops.aten.add.Tensor(exp_48, 1);  exp_48 = None
        div_48: "f32[1, 1280, 7, 7]" = torch.ops.aten.div.Tensor(add_186, add_187);  add_186 = add_187 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:336 in _forward_impl, code: x = self.avgpool(x)
        mean_16: "f32[1, 1280, 1, 1]" = torch.ops.aten.mean.dim(div_48, [-1, -2], True);  div_48 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:337 in _forward_impl, code: x = torch.flatten(x, 1)
        view_96: "f32[1, 1280]" = torch.ops.aten.reshape.default(mean_16, [1, 1280]);  mean_16 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/efficientnet.py:339 in _forward_impl, code: x = self.classifier(x)
        permute: "f32[1280, 1000]" = torch.ops.aten.permute.default(arg310_1, [1, 0]);  arg310_1 = None
        addmm: "f32[1, 1000]" = torch.ops.aten.addmm.default(arg311_1, view_96, permute);  arg311_1 = view_96 = permute = None
        return (addmm,)

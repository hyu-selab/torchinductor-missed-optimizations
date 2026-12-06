class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[16, 3, 3, 3]", arg1_1: "f32[1, 3, 224, 224]", arg2_1: "f32[16]", arg3_1: "f32[16]", arg4_1: "f32[16]", arg5_1: "f32[16]", arg6_1: "f32[16, 1, 3, 3]", arg7_1: "f32[16]", arg8_1: "f32[16]", arg9_1: "f32[16]", arg10_1: "f32[16]", arg11_1: "f32[8, 16, 1, 1]", arg12_1: "f32[16, 8, 1, 1]", arg13_1: "f32[8]", arg14_1: "f32[16]", arg15_1: "f32[16, 16, 1, 1]", arg16_1: "f32[16]", arg17_1: "f32[16]", arg18_1: "f32[16]", arg19_1: "f32[16]", arg20_1: "f32[72, 16, 1, 1]", arg21_1: "f32[72]", arg22_1: "f32[72]", arg23_1: "f32[72]", arg24_1: "f32[72]", arg25_1: "f32[72, 1, 3, 3]", arg26_1: "f32[72]", arg27_1: "f32[72]", arg28_1: "f32[72]", arg29_1: "f32[72]", arg30_1: "f32[24, 72, 1, 1]", arg31_1: "f32[24]", arg32_1: "f32[24]", arg33_1: "f32[24]", arg34_1: "f32[24]", arg35_1: "f32[88, 24, 1, 1]", arg36_1: "f32[88]", arg37_1: "f32[88]", arg38_1: "f32[88]", arg39_1: "f32[88]", arg40_1: "f32[88, 1, 3, 3]", arg41_1: "f32[88]", arg42_1: "f32[88]", arg43_1: "f32[88]", arg44_1: "f32[88]", arg45_1: "f32[24, 88, 1, 1]", arg46_1: "f32[24]", arg47_1: "f32[24]", arg48_1: "f32[24]", arg49_1: "f32[24]", arg50_1: "f32[96, 24, 1, 1]", arg51_1: "f32[96]", arg52_1: "f32[96]", arg53_1: "f32[96]", arg54_1: "f32[96]", arg55_1: "f32[96, 1, 5, 5]", arg56_1: "f32[96]", arg57_1: "f32[96]", arg58_1: "f32[96]", arg59_1: "f32[96]", arg60_1: "f32[24, 96, 1, 1]", arg61_1: "f32[96, 24, 1, 1]", arg62_1: "f32[24]", arg63_1: "f32[96]", arg64_1: "f32[40, 96, 1, 1]", arg65_1: "f32[40]", arg66_1: "f32[40]", arg67_1: "f32[40]", arg68_1: "f32[40]", arg69_1: "f32[240, 40, 1, 1]", arg70_1: "f32[240]", arg71_1: "f32[240]", arg72_1: "f32[240]", arg73_1: "f32[240]", arg74_1: "f32[240, 1, 5, 5]", arg75_1: "f32[240]", arg76_1: "f32[240]", arg77_1: "f32[240]", arg78_1: "f32[240]", arg79_1: "f32[64, 240, 1, 1]", arg80_1: "f32[240, 64, 1, 1]", arg81_1: "f32[64]", arg82_1: "f32[240]", arg83_1: "f32[40, 240, 1, 1]", arg84_1: "f32[40]", arg85_1: "f32[40]", arg86_1: "f32[40]", arg87_1: "f32[40]", arg88_1: "f32[240, 40, 1, 1]", arg89_1: "f32[240]", arg90_1: "f32[240]", arg91_1: "f32[240]", arg92_1: "f32[240]", arg93_1: "f32[240, 1, 5, 5]", arg94_1: "f32[240]", arg95_1: "f32[240]", arg96_1: "f32[240]", arg97_1: "f32[240]", arg98_1: "f32[64, 240, 1, 1]", arg99_1: "f32[240, 64, 1, 1]", arg100_1: "f32[64]", arg101_1: "f32[240]", arg102_1: "f32[40, 240, 1, 1]", arg103_1: "f32[40]", arg104_1: "f32[40]", arg105_1: "f32[40]", arg106_1: "f32[40]", arg107_1: "f32[120, 40, 1, 1]", arg108_1: "f32[120]", arg109_1: "f32[120]", arg110_1: "f32[120]", arg111_1: "f32[120]", arg112_1: "f32[120, 1, 5, 5]", arg113_1: "f32[120]", arg114_1: "f32[120]", arg115_1: "f32[120]", arg116_1: "f32[120]", arg117_1: "f32[32, 120, 1, 1]", arg118_1: "f32[120, 32, 1, 1]", arg119_1: "f32[32]", arg120_1: "f32[120]", arg121_1: "f32[48, 120, 1, 1]", arg122_1: "f32[48]", arg123_1: "f32[48]", arg124_1: "f32[48]", arg125_1: "f32[48]", arg126_1: "f32[144, 48, 1, 1]", arg127_1: "f32[144]", arg128_1: "f32[144]", arg129_1: "f32[144]", arg130_1: "f32[144]", arg131_1: "f32[144, 1, 5, 5]", arg132_1: "f32[144]", arg133_1: "f32[144]", arg134_1: "f32[144]", arg135_1: "f32[144]", arg136_1: "f32[40, 144, 1, 1]", arg137_1: "f32[144, 40, 1, 1]", arg138_1: "f32[40]", arg139_1: "f32[144]", arg140_1: "f32[48, 144, 1, 1]", arg141_1: "f32[48]", arg142_1: "f32[48]", arg143_1: "f32[48]", arg144_1: "f32[48]", arg145_1: "f32[288, 48, 1, 1]", arg146_1: "f32[288]", arg147_1: "f32[288]", arg148_1: "f32[288]", arg149_1: "f32[288]", arg150_1: "f32[288, 1, 5, 5]", arg151_1: "f32[288]", arg152_1: "f32[288]", arg153_1: "f32[288]", arg154_1: "f32[288]", arg155_1: "f32[72, 288, 1, 1]", arg156_1: "f32[288, 72, 1, 1]", arg157_1: "f32[72]", arg158_1: "f32[288]", arg159_1: "f32[96, 288, 1, 1]", arg160_1: "f32[96]", arg161_1: "f32[96]", arg162_1: "f32[96]", arg163_1: "f32[96]", arg164_1: "f32[576, 96, 1, 1]", arg165_1: "f32[576]", arg166_1: "f32[576]", arg167_1: "f32[576]", arg168_1: "f32[576]", arg169_1: "f32[576, 1, 5, 5]", arg170_1: "f32[576]", arg171_1: "f32[576]", arg172_1: "f32[576]", arg173_1: "f32[576]", arg174_1: "f32[144, 576, 1, 1]", arg175_1: "f32[576, 144, 1, 1]", arg176_1: "f32[144]", arg177_1: "f32[576]", arg178_1: "f32[96, 576, 1, 1]", arg179_1: "f32[96]", arg180_1: "f32[96]", arg181_1: "f32[96]", arg182_1: "f32[96]", arg183_1: "f32[576, 96, 1, 1]", arg184_1: "f32[576]", arg185_1: "f32[576]", arg186_1: "f32[576]", arg187_1: "f32[576]", arg188_1: "f32[576, 1, 5, 5]", arg189_1: "f32[576]", arg190_1: "f32[576]", arg191_1: "f32[576]", arg192_1: "f32[576]", arg193_1: "f32[144, 576, 1, 1]", arg194_1: "f32[576, 144, 1, 1]", arg195_1: "f32[144]", arg196_1: "f32[576]", arg197_1: "f32[96, 576, 1, 1]", arg198_1: "f32[96]", arg199_1: "f32[96]", arg200_1: "f32[96]", arg201_1: "f32[96]", arg202_1: "f32[576, 96, 1, 1]", arg203_1: "f32[576]", arg204_1: "f32[576]", arg205_1: "f32[576]", arg206_1: "f32[576]", arg207_1: "f32[1024, 576]", arg208_1: "f32[1024]", arg209_1: "f32[1000, 1024]", arg210_1: "f32[1000]"):
        # File: /artifact/work/vision-follow/deps/torchvision/models/mobilenetv3.py:211 in _forward_impl, code: x = self.features(x)
        convolution: "f32[1, 16, 112, 112]" = torch.ops.aten.convolution.default(arg1_1, arg0_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 1);  arg1_1 = arg0_1 = None
        unsqueeze: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg2_1, -1);  arg2_1 = None
        unsqueeze_1: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze, -1);  unsqueeze = None
        sub: "f32[1, 16, 112, 112]" = torch.ops.aten.sub.Tensor(convolution, unsqueeze_1);  convolution = unsqueeze_1 = None
        add: "f32[16]" = torch.ops.aten.add.Tensor(arg3_1, 0.001);  arg3_1 = None
        rsqrt: "f32[16]" = torch.ops.aten.rsqrt.default(add);  add = None
        unsqueeze_2: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(rsqrt, -1);  rsqrt = None
        unsqueeze_3: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_2, -1);  unsqueeze_2 = None
        mul: "f32[1, 16, 112, 112]" = torch.ops.aten.mul.Tensor(sub, unsqueeze_3);  sub = unsqueeze_3 = None
        unsqueeze_4: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg4_1, -1);  arg4_1 = None
        unsqueeze_5: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_4, -1);  unsqueeze_4 = None
        mul_1: "f32[1, 16, 112, 112]" = torch.ops.aten.mul.Tensor(mul, unsqueeze_5);  mul = unsqueeze_5 = None
        unsqueeze_6: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg5_1, -1);  arg5_1 = None
        unsqueeze_7: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_6, -1);  unsqueeze_6 = None
        add_1: "f32[1, 16, 112, 112]" = torch.ops.aten.add.Tensor(mul_1, unsqueeze_7);  mul_1 = unsqueeze_7 = None
        add_2: "f32[1, 16, 112, 112]" = torch.ops.aten.add.Tensor(add_1, 3)
        clamp_min: "f32[1, 16, 112, 112]" = torch.ops.aten.clamp_min.default(add_2, 0);  add_2 = None
        clamp_max: "f32[1, 16, 112, 112]" = torch.ops.aten.clamp_max.default(clamp_min, 6);  clamp_min = None
        mul_2: "f32[1, 16, 112, 112]" = torch.ops.aten.mul.Tensor(add_1, clamp_max);  add_1 = clamp_max = None
        div: "f32[1, 16, 112, 112]" = torch.ops.aten.div.Tensor(mul_2, 6);  mul_2 = None

        # File: /artifact/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        convolution_1: "f32[1, 16, 56, 56]" = torch.ops.aten.convolution.default(div, arg6_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 16);  div = arg6_1 = None
        unsqueeze_8: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg7_1, -1);  arg7_1 = None
        unsqueeze_9: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_8, -1);  unsqueeze_8 = None
        sub_1: "f32[1, 16, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_1, unsqueeze_9);  convolution_1 = unsqueeze_9 = None
        add_3: "f32[16]" = torch.ops.aten.add.Tensor(arg8_1, 0.001);  arg8_1 = None
        rsqrt_1: "f32[16]" = torch.ops.aten.rsqrt.default(add_3);  add_3 = None
        unsqueeze_10: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_1, -1);  rsqrt_1 = None
        unsqueeze_11: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_10, -1);  unsqueeze_10 = None
        mul_3: "f32[1, 16, 56, 56]" = torch.ops.aten.mul.Tensor(sub_1, unsqueeze_11);  sub_1 = unsqueeze_11 = None
        unsqueeze_12: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg9_1, -1);  arg9_1 = None
        unsqueeze_13: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_12, -1);  unsqueeze_12 = None
        mul_4: "f32[1, 16, 56, 56]" = torch.ops.aten.mul.Tensor(mul_3, unsqueeze_13);  mul_3 = unsqueeze_13 = None
        unsqueeze_14: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg10_1, -1);  arg10_1 = None
        unsqueeze_15: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_14, -1);  unsqueeze_14 = None
        add_4: "f32[1, 16, 56, 56]" = torch.ops.aten.add.Tensor(mul_4, unsqueeze_15);  mul_4 = unsqueeze_15 = None
        relu: "f32[1, 16, 56, 56]" = torch.ops.aten.relu.default(add_4);  add_4 = None

        # File: /artifact/outputs/followup/vision/run.py:39 in B_se_0, code: v = self.avgpool(x).flatten(1)
        mean: "f32[1, 16, 1, 1]" = torch.ops.aten.mean.dim(relu, [-1, -2], True)
        view: "f32[1, 16]" = torch.ops.aten.reshape.default(mean, [1, 16]);  mean = None

        # File: /artifact/outputs/followup/vision/run.py:41 in B_se_0, code: d1 = (v.unsqueeze(1) * w1).sum(-1) + self.fc1.bias
        unsqueeze_16: "f32[1, 1, 16]" = torch.ops.aten.unsqueeze.default(view, 1);  view = None

        # File: /artifact/outputs/followup/vision/run.py:40 in B_se_0, code: w1, w2 = self.fc1.weight.flatten(1), self.fc2.weight.flatten(1)
        view_1: "f32[8, 16]" = torch.ops.aten.reshape.default(arg11_1, [8, 16]);  arg11_1 = None

        # File: /artifact/outputs/followup/vision/run.py:41 in B_se_0, code: d1 = (v.unsqueeze(1) * w1).sum(-1) + self.fc1.bias
        mul_5: "f32[1, 8, 16]" = torch.ops.aten.mul.Tensor(unsqueeze_16, view_1);  unsqueeze_16 = view_1 = None
        sum_1: "f32[1, 8]" = torch.ops.aten.sum.dim_IntList(mul_5, [-1]);  mul_5 = None
        add_5: "f32[1, 8]" = torch.ops.aten.add.Tensor(sum_1, arg13_1);  sum_1 = arg13_1 = None

        # File: /artifact/outputs/followup/vision/run.py:42 in B_se_0, code: h = self.activation(d1)
        relu_1: "f32[1, 8]" = torch.ops.aten.relu.default(add_5);  add_5 = None

        # File: /artifact/outputs/followup/vision/run.py:43 in B_se_0, code: d2 = (h.unsqueeze(1) * w2).sum(-1) + self.fc2.bias
        unsqueeze_17: "f32[1, 1, 8]" = torch.ops.aten.unsqueeze.default(relu_1, 1);  relu_1 = None

        # File: /artifact/outputs/followup/vision/run.py:40 in B_se_0, code: w1, w2 = self.fc1.weight.flatten(1), self.fc2.weight.flatten(1)
        view_2: "f32[16, 8]" = torch.ops.aten.reshape.default(arg12_1, [16, 8]);  arg12_1 = None

        # File: /artifact/outputs/followup/vision/run.py:43 in B_se_0, code: d2 = (h.unsqueeze(1) * w2).sum(-1) + self.fc2.bias
        mul_6: "f32[1, 16, 8]" = torch.ops.aten.mul.Tensor(unsqueeze_17, view_2);  unsqueeze_17 = view_2 = None
        sum_2: "f32[1, 16]" = torch.ops.aten.sum.dim_IntList(mul_6, [-1]);  mul_6 = None
        add_6: "f32[1, 16]" = torch.ops.aten.add.Tensor(sum_2, arg14_1);  sum_2 = arg14_1 = None

        # File: /artifact/outputs/followup/vision/run.py:44 in B_se_0, code: return self.scale_activation(d2).reshape_as(v[:, :, None, None]) * x
        add_7: "f32[1, 16]" = torch.ops.aten.add.Tensor(add_6, 3);  add_6 = None
        clamp_min_1: "f32[1, 16]" = torch.ops.aten.clamp_min.default(add_7, 0);  add_7 = None
        clamp_max_1: "f32[1, 16]" = torch.ops.aten.clamp_max.default(clamp_min_1, 6);  clamp_min_1 = None
        div_1: "f32[1, 16]" = torch.ops.aten.div.Tensor(clamp_max_1, 6);  clamp_max_1 = None
        view_3: "f32[1, 16, 1, 1]" = torch.ops.aten.reshape.default(div_1, [1, 16, 1, 1]);  div_1 = None
        mul_7: "f32[1, 16, 56, 56]" = torch.ops.aten.mul.Tensor(view_3, relu);  view_3 = relu = None

        # File: /artifact/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        convolution_2: "f32[1, 16, 56, 56]" = torch.ops.aten.convolution.default(mul_7, arg15_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_7 = arg15_1 = None
        unsqueeze_20: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg16_1, -1);  arg16_1 = None
        unsqueeze_21: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_20, -1);  unsqueeze_20 = None
        sub_2: "f32[1, 16, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_2, unsqueeze_21);  convolution_2 = unsqueeze_21 = None
        add_8: "f32[16]" = torch.ops.aten.add.Tensor(arg17_1, 0.001);  arg17_1 = None
        rsqrt_2: "f32[16]" = torch.ops.aten.rsqrt.default(add_8);  add_8 = None
        unsqueeze_22: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_2, -1);  rsqrt_2 = None
        unsqueeze_23: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_22, -1);  unsqueeze_22 = None
        mul_8: "f32[1, 16, 56, 56]" = torch.ops.aten.mul.Tensor(sub_2, unsqueeze_23);  sub_2 = unsqueeze_23 = None
        unsqueeze_24: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg18_1, -1);  arg18_1 = None
        unsqueeze_25: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_24, -1);  unsqueeze_24 = None
        mul_9: "f32[1, 16, 56, 56]" = torch.ops.aten.mul.Tensor(mul_8, unsqueeze_25);  mul_8 = unsqueeze_25 = None
        unsqueeze_26: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg19_1, -1);  arg19_1 = None
        unsqueeze_27: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_26, -1);  unsqueeze_26 = None
        add_9: "f32[1, 16, 56, 56]" = torch.ops.aten.add.Tensor(mul_9, unsqueeze_27);  mul_9 = unsqueeze_27 = None
        convolution_3: "f32[1, 72, 56, 56]" = torch.ops.aten.convolution.default(add_9, arg20_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_9 = arg20_1 = None
        unsqueeze_28: "f32[72, 1]" = torch.ops.aten.unsqueeze.default(arg21_1, -1);  arg21_1 = None
        unsqueeze_29: "f32[72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_28, -1);  unsqueeze_28 = None
        sub_3: "f32[1, 72, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_3, unsqueeze_29);  convolution_3 = unsqueeze_29 = None
        add_10: "f32[72]" = torch.ops.aten.add.Tensor(arg22_1, 0.001);  arg22_1 = None
        rsqrt_3: "f32[72]" = torch.ops.aten.rsqrt.default(add_10);  add_10 = None
        unsqueeze_30: "f32[72, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_3, -1);  rsqrt_3 = None
        unsqueeze_31: "f32[72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_30, -1);  unsqueeze_30 = None
        mul_10: "f32[1, 72, 56, 56]" = torch.ops.aten.mul.Tensor(sub_3, unsqueeze_31);  sub_3 = unsqueeze_31 = None
        unsqueeze_32: "f32[72, 1]" = torch.ops.aten.unsqueeze.default(arg23_1, -1);  arg23_1 = None
        unsqueeze_33: "f32[72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_32, -1);  unsqueeze_32 = None
        mul_11: "f32[1, 72, 56, 56]" = torch.ops.aten.mul.Tensor(mul_10, unsqueeze_33);  mul_10 = unsqueeze_33 = None
        unsqueeze_34: "f32[72, 1]" = torch.ops.aten.unsqueeze.default(arg24_1, -1);  arg24_1 = None
        unsqueeze_35: "f32[72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_34, -1);  unsqueeze_34 = None
        add_11: "f32[1, 72, 56, 56]" = torch.ops.aten.add.Tensor(mul_11, unsqueeze_35);  mul_11 = unsqueeze_35 = None
        relu_2: "f32[1, 72, 56, 56]" = torch.ops.aten.relu.default(add_11);  add_11 = None
        convolution_4: "f32[1, 72, 28, 28]" = torch.ops.aten.convolution.default(relu_2, arg25_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 72);  relu_2 = arg25_1 = None
        unsqueeze_36: "f32[72, 1]" = torch.ops.aten.unsqueeze.default(arg26_1, -1);  arg26_1 = None
        unsqueeze_37: "f32[72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_36, -1);  unsqueeze_36 = None
        sub_4: "f32[1, 72, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_4, unsqueeze_37);  convolution_4 = unsqueeze_37 = None
        add_12: "f32[72]" = torch.ops.aten.add.Tensor(arg27_1, 0.001);  arg27_1 = None
        rsqrt_4: "f32[72]" = torch.ops.aten.rsqrt.default(add_12);  add_12 = None
        unsqueeze_38: "f32[72, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_4, -1);  rsqrt_4 = None
        unsqueeze_39: "f32[72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_38, -1);  unsqueeze_38 = None
        mul_12: "f32[1, 72, 28, 28]" = torch.ops.aten.mul.Tensor(sub_4, unsqueeze_39);  sub_4 = unsqueeze_39 = None
        unsqueeze_40: "f32[72, 1]" = torch.ops.aten.unsqueeze.default(arg28_1, -1);  arg28_1 = None
        unsqueeze_41: "f32[72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_40, -1);  unsqueeze_40 = None
        mul_13: "f32[1, 72, 28, 28]" = torch.ops.aten.mul.Tensor(mul_12, unsqueeze_41);  mul_12 = unsqueeze_41 = None
        unsqueeze_42: "f32[72, 1]" = torch.ops.aten.unsqueeze.default(arg29_1, -1);  arg29_1 = None
        unsqueeze_43: "f32[72, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_42, -1);  unsqueeze_42 = None
        add_13: "f32[1, 72, 28, 28]" = torch.ops.aten.add.Tensor(mul_13, unsqueeze_43);  mul_13 = unsqueeze_43 = None
        relu_3: "f32[1, 72, 28, 28]" = torch.ops.aten.relu.default(add_13);  add_13 = None
        convolution_5: "f32[1, 24, 28, 28]" = torch.ops.aten.convolution.default(relu_3, arg30_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_3 = arg30_1 = None
        unsqueeze_44: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg31_1, -1);  arg31_1 = None
        unsqueeze_45: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_44, -1);  unsqueeze_44 = None
        sub_5: "f32[1, 24, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_5, unsqueeze_45);  convolution_5 = unsqueeze_45 = None
        add_14: "f32[24]" = torch.ops.aten.add.Tensor(arg32_1, 0.001);  arg32_1 = None
        rsqrt_5: "f32[24]" = torch.ops.aten.rsqrt.default(add_14);  add_14 = None
        unsqueeze_46: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_5, -1);  rsqrt_5 = None
        unsqueeze_47: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_46, -1);  unsqueeze_46 = None
        mul_14: "f32[1, 24, 28, 28]" = torch.ops.aten.mul.Tensor(sub_5, unsqueeze_47);  sub_5 = unsqueeze_47 = None
        unsqueeze_48: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg33_1, -1);  arg33_1 = None
        unsqueeze_49: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_48, -1);  unsqueeze_48 = None
        mul_15: "f32[1, 24, 28, 28]" = torch.ops.aten.mul.Tensor(mul_14, unsqueeze_49);  mul_14 = unsqueeze_49 = None
        unsqueeze_50: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg34_1, -1);  arg34_1 = None
        unsqueeze_51: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_50, -1);  unsqueeze_50 = None
        add_15: "f32[1, 24, 28, 28]" = torch.ops.aten.add.Tensor(mul_15, unsqueeze_51);  mul_15 = unsqueeze_51 = None
        convolution_6: "f32[1, 88, 28, 28]" = torch.ops.aten.convolution.default(add_15, arg35_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg35_1 = None
        unsqueeze_52: "f32[88, 1]" = torch.ops.aten.unsqueeze.default(arg36_1, -1);  arg36_1 = None
        unsqueeze_53: "f32[88, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_52, -1);  unsqueeze_52 = None
        sub_6: "f32[1, 88, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_6, unsqueeze_53);  convolution_6 = unsqueeze_53 = None
        add_16: "f32[88]" = torch.ops.aten.add.Tensor(arg37_1, 0.001);  arg37_1 = None
        rsqrt_6: "f32[88]" = torch.ops.aten.rsqrt.default(add_16);  add_16 = None
        unsqueeze_54: "f32[88, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_6, -1);  rsqrt_6 = None
        unsqueeze_55: "f32[88, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_54, -1);  unsqueeze_54 = None
        mul_16: "f32[1, 88, 28, 28]" = torch.ops.aten.mul.Tensor(sub_6, unsqueeze_55);  sub_6 = unsqueeze_55 = None
        unsqueeze_56: "f32[88, 1]" = torch.ops.aten.unsqueeze.default(arg38_1, -1);  arg38_1 = None
        unsqueeze_57: "f32[88, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_56, -1);  unsqueeze_56 = None
        mul_17: "f32[1, 88, 28, 28]" = torch.ops.aten.mul.Tensor(mul_16, unsqueeze_57);  mul_16 = unsqueeze_57 = None
        unsqueeze_58: "f32[88, 1]" = torch.ops.aten.unsqueeze.default(arg39_1, -1);  arg39_1 = None
        unsqueeze_59: "f32[88, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_58, -1);  unsqueeze_58 = None
        add_17: "f32[1, 88, 28, 28]" = torch.ops.aten.add.Tensor(mul_17, unsqueeze_59);  mul_17 = unsqueeze_59 = None
        relu_4: "f32[1, 88, 28, 28]" = torch.ops.aten.relu.default(add_17);  add_17 = None
        convolution_7: "f32[1, 88, 28, 28]" = torch.ops.aten.convolution.default(relu_4, arg40_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 88);  relu_4 = arg40_1 = None
        unsqueeze_60: "f32[88, 1]" = torch.ops.aten.unsqueeze.default(arg41_1, -1);  arg41_1 = None
        unsqueeze_61: "f32[88, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_60, -1);  unsqueeze_60 = None
        sub_7: "f32[1, 88, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_7, unsqueeze_61);  convolution_7 = unsqueeze_61 = None
        add_18: "f32[88]" = torch.ops.aten.add.Tensor(arg42_1, 0.001);  arg42_1 = None
        rsqrt_7: "f32[88]" = torch.ops.aten.rsqrt.default(add_18);  add_18 = None
        unsqueeze_62: "f32[88, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_7, -1);  rsqrt_7 = None
        unsqueeze_63: "f32[88, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_62, -1);  unsqueeze_62 = None
        mul_18: "f32[1, 88, 28, 28]" = torch.ops.aten.mul.Tensor(sub_7, unsqueeze_63);  sub_7 = unsqueeze_63 = None
        unsqueeze_64: "f32[88, 1]" = torch.ops.aten.unsqueeze.default(arg43_1, -1);  arg43_1 = None
        unsqueeze_65: "f32[88, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_64, -1);  unsqueeze_64 = None
        mul_19: "f32[1, 88, 28, 28]" = torch.ops.aten.mul.Tensor(mul_18, unsqueeze_65);  mul_18 = unsqueeze_65 = None
        unsqueeze_66: "f32[88, 1]" = torch.ops.aten.unsqueeze.default(arg44_1, -1);  arg44_1 = None
        unsqueeze_67: "f32[88, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_66, -1);  unsqueeze_66 = None
        add_19: "f32[1, 88, 28, 28]" = torch.ops.aten.add.Tensor(mul_19, unsqueeze_67);  mul_19 = unsqueeze_67 = None
        relu_5: "f32[1, 88, 28, 28]" = torch.ops.aten.relu.default(add_19);  add_19 = None
        convolution_8: "f32[1, 24, 28, 28]" = torch.ops.aten.convolution.default(relu_5, arg45_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_5 = arg45_1 = None
        unsqueeze_68: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg46_1, -1);  arg46_1 = None
        unsqueeze_69: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_68, -1);  unsqueeze_68 = None
        sub_8: "f32[1, 24, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_8, unsqueeze_69);  convolution_8 = unsqueeze_69 = None
        add_20: "f32[24]" = torch.ops.aten.add.Tensor(arg47_1, 0.001);  arg47_1 = None
        rsqrt_8: "f32[24]" = torch.ops.aten.rsqrt.default(add_20);  add_20 = None
        unsqueeze_70: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_8, -1);  rsqrt_8 = None
        unsqueeze_71: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_70, -1);  unsqueeze_70 = None
        mul_20: "f32[1, 24, 28, 28]" = torch.ops.aten.mul.Tensor(sub_8, unsqueeze_71);  sub_8 = unsqueeze_71 = None
        unsqueeze_72: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg48_1, -1);  arg48_1 = None
        unsqueeze_73: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_72, -1);  unsqueeze_72 = None
        mul_21: "f32[1, 24, 28, 28]" = torch.ops.aten.mul.Tensor(mul_20, unsqueeze_73);  mul_20 = unsqueeze_73 = None
        unsqueeze_74: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg49_1, -1);  arg49_1 = None
        unsqueeze_75: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_74, -1);  unsqueeze_74 = None
        add_21: "f32[1, 24, 28, 28]" = torch.ops.aten.add.Tensor(mul_21, unsqueeze_75);  mul_21 = unsqueeze_75 = None

        # File: /artifact/work/vision-follow/deps/torchvision/models/mobilenetv3.py:114 in forward, code: result += input
        add_22: "f32[1, 24, 28, 28]" = torch.ops.aten.add.Tensor(add_21, add_15);  add_21 = add_15 = None

        # File: /artifact/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        convolution_9: "f32[1, 96, 28, 28]" = torch.ops.aten.convolution.default(add_22, arg50_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_22 = arg50_1 = None
        unsqueeze_76: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg51_1, -1);  arg51_1 = None
        unsqueeze_77: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_76, -1);  unsqueeze_76 = None
        sub_9: "f32[1, 96, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_9, unsqueeze_77);  convolution_9 = unsqueeze_77 = None
        add_23: "f32[96]" = torch.ops.aten.add.Tensor(arg52_1, 0.001);  arg52_1 = None
        rsqrt_9: "f32[96]" = torch.ops.aten.rsqrt.default(add_23);  add_23 = None
        unsqueeze_78: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_9, -1);  rsqrt_9 = None
        unsqueeze_79: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_78, -1);  unsqueeze_78 = None
        mul_22: "f32[1, 96, 28, 28]" = torch.ops.aten.mul.Tensor(sub_9, unsqueeze_79);  sub_9 = unsqueeze_79 = None
        unsqueeze_80: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg53_1, -1);  arg53_1 = None
        unsqueeze_81: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_80, -1);  unsqueeze_80 = None
        mul_23: "f32[1, 96, 28, 28]" = torch.ops.aten.mul.Tensor(mul_22, unsqueeze_81);  mul_22 = unsqueeze_81 = None
        unsqueeze_82: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg54_1, -1);  arg54_1 = None
        unsqueeze_83: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_82, -1);  unsqueeze_82 = None
        add_24: "f32[1, 96, 28, 28]" = torch.ops.aten.add.Tensor(mul_23, unsqueeze_83);  mul_23 = unsqueeze_83 = None
        add_25: "f32[1, 96, 28, 28]" = torch.ops.aten.add.Tensor(add_24, 3)
        clamp_min_2: "f32[1, 96, 28, 28]" = torch.ops.aten.clamp_min.default(add_25, 0);  add_25 = None
        clamp_max_2: "f32[1, 96, 28, 28]" = torch.ops.aten.clamp_max.default(clamp_min_2, 6);  clamp_min_2 = None
        mul_24: "f32[1, 96, 28, 28]" = torch.ops.aten.mul.Tensor(add_24, clamp_max_2);  add_24 = clamp_max_2 = None
        div_2: "f32[1, 96, 28, 28]" = torch.ops.aten.div.Tensor(mul_24, 6);  mul_24 = None
        convolution_10: "f32[1, 96, 14, 14]" = torch.ops.aten.convolution.default(div_2, arg55_1, None, [2, 2], [2, 2], [1, 1], False, [0, 0], 96);  div_2 = arg55_1 = None
        unsqueeze_84: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg56_1, -1);  arg56_1 = None
        unsqueeze_85: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_84, -1);  unsqueeze_84 = None
        sub_10: "f32[1, 96, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_10, unsqueeze_85);  convolution_10 = unsqueeze_85 = None
        add_26: "f32[96]" = torch.ops.aten.add.Tensor(arg57_1, 0.001);  arg57_1 = None
        rsqrt_10: "f32[96]" = torch.ops.aten.rsqrt.default(add_26);  add_26 = None
        unsqueeze_86: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_10, -1);  rsqrt_10 = None
        unsqueeze_87: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_86, -1);  unsqueeze_86 = None
        mul_25: "f32[1, 96, 14, 14]" = torch.ops.aten.mul.Tensor(sub_10, unsqueeze_87);  sub_10 = unsqueeze_87 = None
        unsqueeze_88: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg58_1, -1);  arg58_1 = None
        unsqueeze_89: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_88, -1);  unsqueeze_88 = None
        mul_26: "f32[1, 96, 14, 14]" = torch.ops.aten.mul.Tensor(mul_25, unsqueeze_89);  mul_25 = unsqueeze_89 = None
        unsqueeze_90: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg59_1, -1);  arg59_1 = None
        unsqueeze_91: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_90, -1);  unsqueeze_90 = None
        add_27: "f32[1, 96, 14, 14]" = torch.ops.aten.add.Tensor(mul_26, unsqueeze_91);  mul_26 = unsqueeze_91 = None
        add_28: "f32[1, 96, 14, 14]" = torch.ops.aten.add.Tensor(add_27, 3)
        clamp_min_3: "f32[1, 96, 14, 14]" = torch.ops.aten.clamp_min.default(add_28, 0);  add_28 = None
        clamp_max_3: "f32[1, 96, 14, 14]" = torch.ops.aten.clamp_max.default(clamp_min_3, 6);  clamp_min_3 = None
        mul_27: "f32[1, 96, 14, 14]" = torch.ops.aten.mul.Tensor(add_27, clamp_max_3);  add_27 = clamp_max_3 = None
        div_3: "f32[1, 96, 14, 14]" = torch.ops.aten.div.Tensor(mul_27, 6);  mul_27 = None

        # File: /artifact/outputs/followup/vision/run.py:39 in B_se_1, code: v = self.avgpool(x).flatten(1)
        mean_1: "f32[1, 96, 1, 1]" = torch.ops.aten.mean.dim(div_3, [-1, -2], True)
        view_4: "f32[1, 96]" = torch.ops.aten.reshape.default(mean_1, [1, 96]);  mean_1 = None

        # File: /artifact/outputs/followup/vision/run.py:41 in B_se_1, code: d1 = (v.unsqueeze(1) * w1).sum(-1) + self.fc1.bias
        unsqueeze_92: "f32[1, 1, 96]" = torch.ops.aten.unsqueeze.default(view_4, 1);  view_4 = None

        # File: /artifact/outputs/followup/vision/run.py:40 in B_se_1, code: w1, w2 = self.fc1.weight.flatten(1), self.fc2.weight.flatten(1)
        view_5: "f32[24, 96]" = torch.ops.aten.reshape.default(arg60_1, [24, 96]);  arg60_1 = None

        # File: /artifact/outputs/followup/vision/run.py:41 in B_se_1, code: d1 = (v.unsqueeze(1) * w1).sum(-1) + self.fc1.bias
        mul_28: "f32[1, 24, 96]" = torch.ops.aten.mul.Tensor(unsqueeze_92, view_5);  unsqueeze_92 = view_5 = None
        sum_3: "f32[1, 24]" = torch.ops.aten.sum.dim_IntList(mul_28, [-1]);  mul_28 = None
        add_29: "f32[1, 24]" = torch.ops.aten.add.Tensor(sum_3, arg62_1);  sum_3 = arg62_1 = None

        # File: /artifact/outputs/followup/vision/run.py:42 in B_se_1, code: h = self.activation(d1)
        relu_6: "f32[1, 24]" = torch.ops.aten.relu.default(add_29);  add_29 = None

        # File: /artifact/outputs/followup/vision/run.py:43 in B_se_1, code: d2 = (h.unsqueeze(1) * w2).sum(-1) + self.fc2.bias
        unsqueeze_93: "f32[1, 1, 24]" = torch.ops.aten.unsqueeze.default(relu_6, 1);  relu_6 = None

        # File: /artifact/outputs/followup/vision/run.py:40 in B_se_1, code: w1, w2 = self.fc1.weight.flatten(1), self.fc2.weight.flatten(1)
        view_6: "f32[96, 24]" = torch.ops.aten.reshape.default(arg61_1, [96, 24]);  arg61_1 = None

        # File: /artifact/outputs/followup/vision/run.py:43 in B_se_1, code: d2 = (h.unsqueeze(1) * w2).sum(-1) + self.fc2.bias
        mul_29: "f32[1, 96, 24]" = torch.ops.aten.mul.Tensor(unsqueeze_93, view_6);  unsqueeze_93 = view_6 = None
        sum_4: "f32[1, 96]" = torch.ops.aten.sum.dim_IntList(mul_29, [-1]);  mul_29 = None
        add_30: "f32[1, 96]" = torch.ops.aten.add.Tensor(sum_4, arg63_1);  sum_4 = arg63_1 = None

        # File: /artifact/outputs/followup/vision/run.py:44 in B_se_1, code: return self.scale_activation(d2).reshape_as(v[:, :, None, None]) * x
        add_31: "f32[1, 96]" = torch.ops.aten.add.Tensor(add_30, 3);  add_30 = None
        clamp_min_4: "f32[1, 96]" = torch.ops.aten.clamp_min.default(add_31, 0);  add_31 = None
        clamp_max_4: "f32[1, 96]" = torch.ops.aten.clamp_max.default(clamp_min_4, 6);  clamp_min_4 = None
        div_4: "f32[1, 96]" = torch.ops.aten.div.Tensor(clamp_max_4, 6);  clamp_max_4 = None
        view_7: "f32[1, 96, 1, 1]" = torch.ops.aten.reshape.default(div_4, [1, 96, 1, 1]);  div_4 = None
        mul_30: "f32[1, 96, 14, 14]" = torch.ops.aten.mul.Tensor(view_7, div_3);  view_7 = div_3 = None

        # File: /artifact/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        convolution_11: "f32[1, 40, 14, 14]" = torch.ops.aten.convolution.default(mul_30, arg64_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_30 = arg64_1 = None
        unsqueeze_96: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg65_1, -1);  arg65_1 = None
        unsqueeze_97: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_96, -1);  unsqueeze_96 = None
        sub_11: "f32[1, 40, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_11, unsqueeze_97);  convolution_11 = unsqueeze_97 = None
        add_32: "f32[40]" = torch.ops.aten.add.Tensor(arg66_1, 0.001);  arg66_1 = None
        rsqrt_11: "f32[40]" = torch.ops.aten.rsqrt.default(add_32);  add_32 = None
        unsqueeze_98: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_11, -1);  rsqrt_11 = None
        unsqueeze_99: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_98, -1);  unsqueeze_98 = None
        mul_31: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(sub_11, unsqueeze_99);  sub_11 = unsqueeze_99 = None
        unsqueeze_100: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg67_1, -1);  arg67_1 = None
        unsqueeze_101: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_100, -1);  unsqueeze_100 = None
        mul_32: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(mul_31, unsqueeze_101);  mul_31 = unsqueeze_101 = None
        unsqueeze_102: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg68_1, -1);  arg68_1 = None
        unsqueeze_103: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_102, -1);  unsqueeze_102 = None
        add_33: "f32[1, 40, 14, 14]" = torch.ops.aten.add.Tensor(mul_32, unsqueeze_103);  mul_32 = unsqueeze_103 = None
        convolution_12: "f32[1, 240, 14, 14]" = torch.ops.aten.convolution.default(add_33, arg69_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg69_1 = None
        unsqueeze_104: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg70_1, -1);  arg70_1 = None
        unsqueeze_105: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_104, -1);  unsqueeze_104 = None
        sub_12: "f32[1, 240, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_12, unsqueeze_105);  convolution_12 = unsqueeze_105 = None
        add_34: "f32[240]" = torch.ops.aten.add.Tensor(arg71_1, 0.001);  arg71_1 = None
        rsqrt_12: "f32[240]" = torch.ops.aten.rsqrt.default(add_34);  add_34 = None
        unsqueeze_106: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_12, -1);  rsqrt_12 = None
        unsqueeze_107: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_106, -1);  unsqueeze_106 = None
        mul_33: "f32[1, 240, 14, 14]" = torch.ops.aten.mul.Tensor(sub_12, unsqueeze_107);  sub_12 = unsqueeze_107 = None
        unsqueeze_108: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg72_1, -1);  arg72_1 = None
        unsqueeze_109: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_108, -1);  unsqueeze_108 = None
        mul_34: "f32[1, 240, 14, 14]" = torch.ops.aten.mul.Tensor(mul_33, unsqueeze_109);  mul_33 = unsqueeze_109 = None
        unsqueeze_110: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg73_1, -1);  arg73_1 = None
        unsqueeze_111: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_110, -1);  unsqueeze_110 = None
        add_35: "f32[1, 240, 14, 14]" = torch.ops.aten.add.Tensor(mul_34, unsqueeze_111);  mul_34 = unsqueeze_111 = None
        add_36: "f32[1, 240, 14, 14]" = torch.ops.aten.add.Tensor(add_35, 3)
        clamp_min_5: "f32[1, 240, 14, 14]" = torch.ops.aten.clamp_min.default(add_36, 0);  add_36 = None
        clamp_max_5: "f32[1, 240, 14, 14]" = torch.ops.aten.clamp_max.default(clamp_min_5, 6);  clamp_min_5 = None
        mul_35: "f32[1, 240, 14, 14]" = torch.ops.aten.mul.Tensor(add_35, clamp_max_5);  add_35 = clamp_max_5 = None
        div_5: "f32[1, 240, 14, 14]" = torch.ops.aten.div.Tensor(mul_35, 6);  mul_35 = None
        convolution_13: "f32[1, 240, 14, 14]" = torch.ops.aten.convolution.default(div_5, arg74_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 240);  div_5 = arg74_1 = None
        unsqueeze_112: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg75_1, -1);  arg75_1 = None
        unsqueeze_113: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_112, -1);  unsqueeze_112 = None
        sub_13: "f32[1, 240, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_13, unsqueeze_113);  convolution_13 = unsqueeze_113 = None
        add_37: "f32[240]" = torch.ops.aten.add.Tensor(arg76_1, 0.001);  arg76_1 = None
        rsqrt_13: "f32[240]" = torch.ops.aten.rsqrt.default(add_37);  add_37 = None
        unsqueeze_114: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_13, -1);  rsqrt_13 = None
        unsqueeze_115: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_114, -1);  unsqueeze_114 = None
        mul_36: "f32[1, 240, 14, 14]" = torch.ops.aten.mul.Tensor(sub_13, unsqueeze_115);  sub_13 = unsqueeze_115 = None
        unsqueeze_116: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg77_1, -1);  arg77_1 = None
        unsqueeze_117: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_116, -1);  unsqueeze_116 = None
        mul_37: "f32[1, 240, 14, 14]" = torch.ops.aten.mul.Tensor(mul_36, unsqueeze_117);  mul_36 = unsqueeze_117 = None
        unsqueeze_118: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg78_1, -1);  arg78_1 = None
        unsqueeze_119: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_118, -1);  unsqueeze_118 = None
        add_38: "f32[1, 240, 14, 14]" = torch.ops.aten.add.Tensor(mul_37, unsqueeze_119);  mul_37 = unsqueeze_119 = None
        add_39: "f32[1, 240, 14, 14]" = torch.ops.aten.add.Tensor(add_38, 3)
        clamp_min_6: "f32[1, 240, 14, 14]" = torch.ops.aten.clamp_min.default(add_39, 0);  add_39 = None
        clamp_max_6: "f32[1, 240, 14, 14]" = torch.ops.aten.clamp_max.default(clamp_min_6, 6);  clamp_min_6 = None
        mul_38: "f32[1, 240, 14, 14]" = torch.ops.aten.mul.Tensor(add_38, clamp_max_6);  add_38 = clamp_max_6 = None
        div_6: "f32[1, 240, 14, 14]" = torch.ops.aten.div.Tensor(mul_38, 6);  mul_38 = None

        # File: /artifact/outputs/followup/vision/run.py:39 in B_se_2, code: v = self.avgpool(x).flatten(1)
        mean_2: "f32[1, 240, 1, 1]" = torch.ops.aten.mean.dim(div_6, [-1, -2], True)
        view_8: "f32[1, 240]" = torch.ops.aten.reshape.default(mean_2, [1, 240]);  mean_2 = None

        # File: /artifact/outputs/followup/vision/run.py:41 in B_se_2, code: d1 = (v.unsqueeze(1) * w1).sum(-1) + self.fc1.bias
        unsqueeze_120: "f32[1, 1, 240]" = torch.ops.aten.unsqueeze.default(view_8, 1);  view_8 = None

        # File: /artifact/outputs/followup/vision/run.py:40 in B_se_2, code: w1, w2 = self.fc1.weight.flatten(1), self.fc2.weight.flatten(1)
        view_9: "f32[64, 240]" = torch.ops.aten.reshape.default(arg79_1, [64, 240]);  arg79_1 = None

        # File: /artifact/outputs/followup/vision/run.py:41 in B_se_2, code: d1 = (v.unsqueeze(1) * w1).sum(-1) + self.fc1.bias
        mul_39: "f32[1, 64, 240]" = torch.ops.aten.mul.Tensor(unsqueeze_120, view_9);  unsqueeze_120 = view_9 = None
        sum_5: "f32[1, 64]" = torch.ops.aten.sum.dim_IntList(mul_39, [-1]);  mul_39 = None
        add_40: "f32[1, 64]" = torch.ops.aten.add.Tensor(sum_5, arg81_1);  sum_5 = arg81_1 = None

        # File: /artifact/outputs/followup/vision/run.py:42 in B_se_2, code: h = self.activation(d1)
        relu_7: "f32[1, 64]" = torch.ops.aten.relu.default(add_40);  add_40 = None

        # File: /artifact/outputs/followup/vision/run.py:43 in B_se_2, code: d2 = (h.unsqueeze(1) * w2).sum(-1) + self.fc2.bias
        unsqueeze_121: "f32[1, 1, 64]" = torch.ops.aten.unsqueeze.default(relu_7, 1);  relu_7 = None

        # File: /artifact/outputs/followup/vision/run.py:40 in B_se_2, code: w1, w2 = self.fc1.weight.flatten(1), self.fc2.weight.flatten(1)
        view_10: "f32[240, 64]" = torch.ops.aten.reshape.default(arg80_1, [240, 64]);  arg80_1 = None

        # File: /artifact/outputs/followup/vision/run.py:43 in B_se_2, code: d2 = (h.unsqueeze(1) * w2).sum(-1) + self.fc2.bias
        mul_40: "f32[1, 240, 64]" = torch.ops.aten.mul.Tensor(unsqueeze_121, view_10);  unsqueeze_121 = view_10 = None
        sum_6: "f32[1, 240]" = torch.ops.aten.sum.dim_IntList(mul_40, [-1]);  mul_40 = None
        add_41: "f32[1, 240]" = torch.ops.aten.add.Tensor(sum_6, arg82_1);  sum_6 = arg82_1 = None

        # File: /artifact/outputs/followup/vision/run.py:44 in B_se_2, code: return self.scale_activation(d2).reshape_as(v[:, :, None, None]) * x
        add_42: "f32[1, 240]" = torch.ops.aten.add.Tensor(add_41, 3);  add_41 = None
        clamp_min_7: "f32[1, 240]" = torch.ops.aten.clamp_min.default(add_42, 0);  add_42 = None
        clamp_max_7: "f32[1, 240]" = torch.ops.aten.clamp_max.default(clamp_min_7, 6);  clamp_min_7 = None
        div_7: "f32[1, 240]" = torch.ops.aten.div.Tensor(clamp_max_7, 6);  clamp_max_7 = None
        view_11: "f32[1, 240, 1, 1]" = torch.ops.aten.reshape.default(div_7, [1, 240, 1, 1]);  div_7 = None
        mul_41: "f32[1, 240, 14, 14]" = torch.ops.aten.mul.Tensor(view_11, div_6);  view_11 = div_6 = None

        # File: /artifact/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        convolution_14: "f32[1, 40, 14, 14]" = torch.ops.aten.convolution.default(mul_41, arg83_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_41 = arg83_1 = None
        unsqueeze_124: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg84_1, -1);  arg84_1 = None
        unsqueeze_125: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_124, -1);  unsqueeze_124 = None
        sub_14: "f32[1, 40, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_14, unsqueeze_125);  convolution_14 = unsqueeze_125 = None
        add_43: "f32[40]" = torch.ops.aten.add.Tensor(arg85_1, 0.001);  arg85_1 = None
        rsqrt_14: "f32[40]" = torch.ops.aten.rsqrt.default(add_43);  add_43 = None
        unsqueeze_126: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_14, -1);  rsqrt_14 = None
        unsqueeze_127: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_126, -1);  unsqueeze_126 = None
        mul_42: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(sub_14, unsqueeze_127);  sub_14 = unsqueeze_127 = None
        unsqueeze_128: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg86_1, -1);  arg86_1 = None
        unsqueeze_129: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_128, -1);  unsqueeze_128 = None
        mul_43: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(mul_42, unsqueeze_129);  mul_42 = unsqueeze_129 = None
        unsqueeze_130: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg87_1, -1);  arg87_1 = None
        unsqueeze_131: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_130, -1);  unsqueeze_130 = None
        add_44: "f32[1, 40, 14, 14]" = torch.ops.aten.add.Tensor(mul_43, unsqueeze_131);  mul_43 = unsqueeze_131 = None

        # File: /artifact/work/vision-follow/deps/torchvision/models/mobilenetv3.py:114 in forward, code: result += input
        add_45: "f32[1, 40, 14, 14]" = torch.ops.aten.add.Tensor(add_44, add_33);  add_44 = add_33 = None

        # File: /artifact/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        convolution_15: "f32[1, 240, 14, 14]" = torch.ops.aten.convolution.default(add_45, arg88_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg88_1 = None
        unsqueeze_132: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg89_1, -1);  arg89_1 = None
        unsqueeze_133: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_132, -1);  unsqueeze_132 = None
        sub_15: "f32[1, 240, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_15, unsqueeze_133);  convolution_15 = unsqueeze_133 = None
        add_46: "f32[240]" = torch.ops.aten.add.Tensor(arg90_1, 0.001);  arg90_1 = None
        rsqrt_15: "f32[240]" = torch.ops.aten.rsqrt.default(add_46);  add_46 = None
        unsqueeze_134: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_15, -1);  rsqrt_15 = None
        unsqueeze_135: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_134, -1);  unsqueeze_134 = None
        mul_44: "f32[1, 240, 14, 14]" = torch.ops.aten.mul.Tensor(sub_15, unsqueeze_135);  sub_15 = unsqueeze_135 = None
        unsqueeze_136: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg91_1, -1);  arg91_1 = None
        unsqueeze_137: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_136, -1);  unsqueeze_136 = None
        mul_45: "f32[1, 240, 14, 14]" = torch.ops.aten.mul.Tensor(mul_44, unsqueeze_137);  mul_44 = unsqueeze_137 = None
        unsqueeze_138: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg92_1, -1);  arg92_1 = None
        unsqueeze_139: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_138, -1);  unsqueeze_138 = None
        add_47: "f32[1, 240, 14, 14]" = torch.ops.aten.add.Tensor(mul_45, unsqueeze_139);  mul_45 = unsqueeze_139 = None
        add_48: "f32[1, 240, 14, 14]" = torch.ops.aten.add.Tensor(add_47, 3)
        clamp_min_8: "f32[1, 240, 14, 14]" = torch.ops.aten.clamp_min.default(add_48, 0);  add_48 = None
        clamp_max_8: "f32[1, 240, 14, 14]" = torch.ops.aten.clamp_max.default(clamp_min_8, 6);  clamp_min_8 = None
        mul_46: "f32[1, 240, 14, 14]" = torch.ops.aten.mul.Tensor(add_47, clamp_max_8);  add_47 = clamp_max_8 = None
        div_8: "f32[1, 240, 14, 14]" = torch.ops.aten.div.Tensor(mul_46, 6);  mul_46 = None
        convolution_16: "f32[1, 240, 14, 14]" = torch.ops.aten.convolution.default(div_8, arg93_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 240);  div_8 = arg93_1 = None
        unsqueeze_140: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg94_1, -1);  arg94_1 = None
        unsqueeze_141: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_140, -1);  unsqueeze_140 = None
        sub_16: "f32[1, 240, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_16, unsqueeze_141);  convolution_16 = unsqueeze_141 = None
        add_49: "f32[240]" = torch.ops.aten.add.Tensor(arg95_1, 0.001);  arg95_1 = None
        rsqrt_16: "f32[240]" = torch.ops.aten.rsqrt.default(add_49);  add_49 = None
        unsqueeze_142: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_16, -1);  rsqrt_16 = None
        unsqueeze_143: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_142, -1);  unsqueeze_142 = None
        mul_47: "f32[1, 240, 14, 14]" = torch.ops.aten.mul.Tensor(sub_16, unsqueeze_143);  sub_16 = unsqueeze_143 = None
        unsqueeze_144: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg96_1, -1);  arg96_1 = None
        unsqueeze_145: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_144, -1);  unsqueeze_144 = None
        mul_48: "f32[1, 240, 14, 14]" = torch.ops.aten.mul.Tensor(mul_47, unsqueeze_145);  mul_47 = unsqueeze_145 = None
        unsqueeze_146: "f32[240, 1]" = torch.ops.aten.unsqueeze.default(arg97_1, -1);  arg97_1 = None
        unsqueeze_147: "f32[240, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_146, -1);  unsqueeze_146 = None
        add_50: "f32[1, 240, 14, 14]" = torch.ops.aten.add.Tensor(mul_48, unsqueeze_147);  mul_48 = unsqueeze_147 = None
        add_51: "f32[1, 240, 14, 14]" = torch.ops.aten.add.Tensor(add_50, 3)
        clamp_min_9: "f32[1, 240, 14, 14]" = torch.ops.aten.clamp_min.default(add_51, 0);  add_51 = None
        clamp_max_9: "f32[1, 240, 14, 14]" = torch.ops.aten.clamp_max.default(clamp_min_9, 6);  clamp_min_9 = None
        mul_49: "f32[1, 240, 14, 14]" = torch.ops.aten.mul.Tensor(add_50, clamp_max_9);  add_50 = clamp_max_9 = None
        div_9: "f32[1, 240, 14, 14]" = torch.ops.aten.div.Tensor(mul_49, 6);  mul_49 = None

        # File: /artifact/outputs/followup/vision/run.py:39 in B_se_3, code: v = self.avgpool(x).flatten(1)
        mean_3: "f32[1, 240, 1, 1]" = torch.ops.aten.mean.dim(div_9, [-1, -2], True)
        view_12: "f32[1, 240]" = torch.ops.aten.reshape.default(mean_3, [1, 240]);  mean_3 = None

        # File: /artifact/outputs/followup/vision/run.py:41 in B_se_3, code: d1 = (v.unsqueeze(1) * w1).sum(-1) + self.fc1.bias
        unsqueeze_148: "f32[1, 1, 240]" = torch.ops.aten.unsqueeze.default(view_12, 1);  view_12 = None

        # File: /artifact/outputs/followup/vision/run.py:40 in B_se_3, code: w1, w2 = self.fc1.weight.flatten(1), self.fc2.weight.flatten(1)
        view_13: "f32[64, 240]" = torch.ops.aten.reshape.default(arg98_1, [64, 240]);  arg98_1 = None

        # File: /artifact/outputs/followup/vision/run.py:41 in B_se_3, code: d1 = (v.unsqueeze(1) * w1).sum(-1) + self.fc1.bias
        mul_50: "f32[1, 64, 240]" = torch.ops.aten.mul.Tensor(unsqueeze_148, view_13);  unsqueeze_148 = view_13 = None
        sum_7: "f32[1, 64]" = torch.ops.aten.sum.dim_IntList(mul_50, [-1]);  mul_50 = None
        add_52: "f32[1, 64]" = torch.ops.aten.add.Tensor(sum_7, arg100_1);  sum_7 = arg100_1 = None

        # File: /artifact/outputs/followup/vision/run.py:42 in B_se_3, code: h = self.activation(d1)
        relu_8: "f32[1, 64]" = torch.ops.aten.relu.default(add_52);  add_52 = None

        # File: /artifact/outputs/followup/vision/run.py:43 in B_se_3, code: d2 = (h.unsqueeze(1) * w2).sum(-1) + self.fc2.bias
        unsqueeze_149: "f32[1, 1, 64]" = torch.ops.aten.unsqueeze.default(relu_8, 1);  relu_8 = None

        # File: /artifact/outputs/followup/vision/run.py:40 in B_se_3, code: w1, w2 = self.fc1.weight.flatten(1), self.fc2.weight.flatten(1)
        view_14: "f32[240, 64]" = torch.ops.aten.reshape.default(arg99_1, [240, 64]);  arg99_1 = None

        # File: /artifact/outputs/followup/vision/run.py:43 in B_se_3, code: d2 = (h.unsqueeze(1) * w2).sum(-1) + self.fc2.bias
        mul_51: "f32[1, 240, 64]" = torch.ops.aten.mul.Tensor(unsqueeze_149, view_14);  unsqueeze_149 = view_14 = None
        sum_8: "f32[1, 240]" = torch.ops.aten.sum.dim_IntList(mul_51, [-1]);  mul_51 = None
        add_53: "f32[1, 240]" = torch.ops.aten.add.Tensor(sum_8, arg101_1);  sum_8 = arg101_1 = None

        # File: /artifact/outputs/followup/vision/run.py:44 in B_se_3, code: return self.scale_activation(d2).reshape_as(v[:, :, None, None]) * x
        add_54: "f32[1, 240]" = torch.ops.aten.add.Tensor(add_53, 3);  add_53 = None
        clamp_min_10: "f32[1, 240]" = torch.ops.aten.clamp_min.default(add_54, 0);  add_54 = None
        clamp_max_10: "f32[1, 240]" = torch.ops.aten.clamp_max.default(clamp_min_10, 6);  clamp_min_10 = None
        div_10: "f32[1, 240]" = torch.ops.aten.div.Tensor(clamp_max_10, 6);  clamp_max_10 = None
        view_15: "f32[1, 240, 1, 1]" = torch.ops.aten.reshape.default(div_10, [1, 240, 1, 1]);  div_10 = None
        mul_52: "f32[1, 240, 14, 14]" = torch.ops.aten.mul.Tensor(view_15, div_9);  view_15 = div_9 = None

        # File: /artifact/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        convolution_17: "f32[1, 40, 14, 14]" = torch.ops.aten.convolution.default(mul_52, arg102_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_52 = arg102_1 = None
        unsqueeze_152: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg103_1, -1);  arg103_1 = None
        unsqueeze_153: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_152, -1);  unsqueeze_152 = None
        sub_17: "f32[1, 40, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_17, unsqueeze_153);  convolution_17 = unsqueeze_153 = None
        add_55: "f32[40]" = torch.ops.aten.add.Tensor(arg104_1, 0.001);  arg104_1 = None
        rsqrt_17: "f32[40]" = torch.ops.aten.rsqrt.default(add_55);  add_55 = None
        unsqueeze_154: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_17, -1);  rsqrt_17 = None
        unsqueeze_155: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_154, -1);  unsqueeze_154 = None
        mul_53: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(sub_17, unsqueeze_155);  sub_17 = unsqueeze_155 = None
        unsqueeze_156: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg105_1, -1);  arg105_1 = None
        unsqueeze_157: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_156, -1);  unsqueeze_156 = None
        mul_54: "f32[1, 40, 14, 14]" = torch.ops.aten.mul.Tensor(mul_53, unsqueeze_157);  mul_53 = unsqueeze_157 = None
        unsqueeze_158: "f32[40, 1]" = torch.ops.aten.unsqueeze.default(arg106_1, -1);  arg106_1 = None
        unsqueeze_159: "f32[40, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_158, -1);  unsqueeze_158 = None
        add_56: "f32[1, 40, 14, 14]" = torch.ops.aten.add.Tensor(mul_54, unsqueeze_159);  mul_54 = unsqueeze_159 = None

        # File: /artifact/work/vision-follow/deps/torchvision/models/mobilenetv3.py:114 in forward, code: result += input
        add_57: "f32[1, 40, 14, 14]" = torch.ops.aten.add.Tensor(add_56, add_45);  add_56 = add_45 = None

        # File: /artifact/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        convolution_18: "f32[1, 120, 14, 14]" = torch.ops.aten.convolution.default(add_57, arg107_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_57 = arg107_1 = None
        unsqueeze_160: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(arg108_1, -1);  arg108_1 = None
        unsqueeze_161: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_160, -1);  unsqueeze_160 = None
        sub_18: "f32[1, 120, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_18, unsqueeze_161);  convolution_18 = unsqueeze_161 = None
        add_58: "f32[120]" = torch.ops.aten.add.Tensor(arg109_1, 0.001);  arg109_1 = None
        rsqrt_18: "f32[120]" = torch.ops.aten.rsqrt.default(add_58);  add_58 = None
        unsqueeze_162: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_18, -1);  rsqrt_18 = None
        unsqueeze_163: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_162, -1);  unsqueeze_162 = None
        mul_55: "f32[1, 120, 14, 14]" = torch.ops.aten.mul.Tensor(sub_18, unsqueeze_163);  sub_18 = unsqueeze_163 = None
        unsqueeze_164: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(arg110_1, -1);  arg110_1 = None
        unsqueeze_165: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_164, -1);  unsqueeze_164 = None
        mul_56: "f32[1, 120, 14, 14]" = torch.ops.aten.mul.Tensor(mul_55, unsqueeze_165);  mul_55 = unsqueeze_165 = None
        unsqueeze_166: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(arg111_1, -1);  arg111_1 = None
        unsqueeze_167: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_166, -1);  unsqueeze_166 = None
        add_59: "f32[1, 120, 14, 14]" = torch.ops.aten.add.Tensor(mul_56, unsqueeze_167);  mul_56 = unsqueeze_167 = None
        add_60: "f32[1, 120, 14, 14]" = torch.ops.aten.add.Tensor(add_59, 3)
        clamp_min_11: "f32[1, 120, 14, 14]" = torch.ops.aten.clamp_min.default(add_60, 0);  add_60 = None
        clamp_max_11: "f32[1, 120, 14, 14]" = torch.ops.aten.clamp_max.default(clamp_min_11, 6);  clamp_min_11 = None
        mul_57: "f32[1, 120, 14, 14]" = torch.ops.aten.mul.Tensor(add_59, clamp_max_11);  add_59 = clamp_max_11 = None
        div_11: "f32[1, 120, 14, 14]" = torch.ops.aten.div.Tensor(mul_57, 6);  mul_57 = None
        convolution_19: "f32[1, 120, 14, 14]" = torch.ops.aten.convolution.default(div_11, arg112_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 120);  div_11 = arg112_1 = None
        unsqueeze_168: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(arg113_1, -1);  arg113_1 = None
        unsqueeze_169: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_168, -1);  unsqueeze_168 = None
        sub_19: "f32[1, 120, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_19, unsqueeze_169);  convolution_19 = unsqueeze_169 = None
        add_61: "f32[120]" = torch.ops.aten.add.Tensor(arg114_1, 0.001);  arg114_1 = None
        rsqrt_19: "f32[120]" = torch.ops.aten.rsqrt.default(add_61);  add_61 = None
        unsqueeze_170: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_19, -1);  rsqrt_19 = None
        unsqueeze_171: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_170, -1);  unsqueeze_170 = None
        mul_58: "f32[1, 120, 14, 14]" = torch.ops.aten.mul.Tensor(sub_19, unsqueeze_171);  sub_19 = unsqueeze_171 = None
        unsqueeze_172: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(arg115_1, -1);  arg115_1 = None
        unsqueeze_173: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_172, -1);  unsqueeze_172 = None
        mul_59: "f32[1, 120, 14, 14]" = torch.ops.aten.mul.Tensor(mul_58, unsqueeze_173);  mul_58 = unsqueeze_173 = None
        unsqueeze_174: "f32[120, 1]" = torch.ops.aten.unsqueeze.default(arg116_1, -1);  arg116_1 = None
        unsqueeze_175: "f32[120, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_174, -1);  unsqueeze_174 = None
        add_62: "f32[1, 120, 14, 14]" = torch.ops.aten.add.Tensor(mul_59, unsqueeze_175);  mul_59 = unsqueeze_175 = None
        add_63: "f32[1, 120, 14, 14]" = torch.ops.aten.add.Tensor(add_62, 3)
        clamp_min_12: "f32[1, 120, 14, 14]" = torch.ops.aten.clamp_min.default(add_63, 0);  add_63 = None
        clamp_max_12: "f32[1, 120, 14, 14]" = torch.ops.aten.clamp_max.default(clamp_min_12, 6);  clamp_min_12 = None
        mul_60: "f32[1, 120, 14, 14]" = torch.ops.aten.mul.Tensor(add_62, clamp_max_12);  add_62 = clamp_max_12 = None
        div_12: "f32[1, 120, 14, 14]" = torch.ops.aten.div.Tensor(mul_60, 6);  mul_60 = None

        # File: /artifact/outputs/followup/vision/run.py:39 in B_se_4, code: v = self.avgpool(x).flatten(1)
        mean_4: "f32[1, 120, 1, 1]" = torch.ops.aten.mean.dim(div_12, [-1, -2], True)
        view_16: "f32[1, 120]" = torch.ops.aten.reshape.default(mean_4, [1, 120]);  mean_4 = None

        # File: /artifact/outputs/followup/vision/run.py:41 in B_se_4, code: d1 = (v.unsqueeze(1) * w1).sum(-1) + self.fc1.bias
        unsqueeze_176: "f32[1, 1, 120]" = torch.ops.aten.unsqueeze.default(view_16, 1);  view_16 = None

        # File: /artifact/outputs/followup/vision/run.py:40 in B_se_4, code: w1, w2 = self.fc1.weight.flatten(1), self.fc2.weight.flatten(1)
        view_17: "f32[32, 120]" = torch.ops.aten.reshape.default(arg117_1, [32, 120]);  arg117_1 = None

        # File: /artifact/outputs/followup/vision/run.py:41 in B_se_4, code: d1 = (v.unsqueeze(1) * w1).sum(-1) + self.fc1.bias
        mul_61: "f32[1, 32, 120]" = torch.ops.aten.mul.Tensor(unsqueeze_176, view_17);  unsqueeze_176 = view_17 = None
        sum_9: "f32[1, 32]" = torch.ops.aten.sum.dim_IntList(mul_61, [-1]);  mul_61 = None
        add_64: "f32[1, 32]" = torch.ops.aten.add.Tensor(sum_9, arg119_1);  sum_9 = arg119_1 = None

        # File: /artifact/outputs/followup/vision/run.py:42 in B_se_4, code: h = self.activation(d1)
        relu_9: "f32[1, 32]" = torch.ops.aten.relu.default(add_64);  add_64 = None

        # File: /artifact/outputs/followup/vision/run.py:43 in B_se_4, code: d2 = (h.unsqueeze(1) * w2).sum(-1) + self.fc2.bias
        unsqueeze_177: "f32[1, 1, 32]" = torch.ops.aten.unsqueeze.default(relu_9, 1);  relu_9 = None

        # File: /artifact/outputs/followup/vision/run.py:40 in B_se_4, code: w1, w2 = self.fc1.weight.flatten(1), self.fc2.weight.flatten(1)
        view_18: "f32[120, 32]" = torch.ops.aten.reshape.default(arg118_1, [120, 32]);  arg118_1 = None

        # File: /artifact/outputs/followup/vision/run.py:43 in B_se_4, code: d2 = (h.unsqueeze(1) * w2).sum(-1) + self.fc2.bias
        mul_62: "f32[1, 120, 32]" = torch.ops.aten.mul.Tensor(unsqueeze_177, view_18);  unsqueeze_177 = view_18 = None
        sum_10: "f32[1, 120]" = torch.ops.aten.sum.dim_IntList(mul_62, [-1]);  mul_62 = None
        add_65: "f32[1, 120]" = torch.ops.aten.add.Tensor(sum_10, arg120_1);  sum_10 = arg120_1 = None

        # File: /artifact/outputs/followup/vision/run.py:44 in B_se_4, code: return self.scale_activation(d2).reshape_as(v[:, :, None, None]) * x
        add_66: "f32[1, 120]" = torch.ops.aten.add.Tensor(add_65, 3);  add_65 = None
        clamp_min_13: "f32[1, 120]" = torch.ops.aten.clamp_min.default(add_66, 0);  add_66 = None
        clamp_max_13: "f32[1, 120]" = torch.ops.aten.clamp_max.default(clamp_min_13, 6);  clamp_min_13 = None
        div_13: "f32[1, 120]" = torch.ops.aten.div.Tensor(clamp_max_13, 6);  clamp_max_13 = None
        view_19: "f32[1, 120, 1, 1]" = torch.ops.aten.reshape.default(div_13, [1, 120, 1, 1]);  div_13 = None
        mul_63: "f32[1, 120, 14, 14]" = torch.ops.aten.mul.Tensor(view_19, div_12);  view_19 = div_12 = None

        # File: /artifact/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        convolution_20: "f32[1, 48, 14, 14]" = torch.ops.aten.convolution.default(mul_63, arg121_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_63 = arg121_1 = None
        unsqueeze_180: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg122_1, -1);  arg122_1 = None
        unsqueeze_181: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_180, -1);  unsqueeze_180 = None
        sub_20: "f32[1, 48, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_20, unsqueeze_181);  convolution_20 = unsqueeze_181 = None
        add_67: "f32[48]" = torch.ops.aten.add.Tensor(arg123_1, 0.001);  arg123_1 = None
        rsqrt_20: "f32[48]" = torch.ops.aten.rsqrt.default(add_67);  add_67 = None
        unsqueeze_182: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_20, -1);  rsqrt_20 = None
        unsqueeze_183: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_182, -1);  unsqueeze_182 = None
        mul_64: "f32[1, 48, 14, 14]" = torch.ops.aten.mul.Tensor(sub_20, unsqueeze_183);  sub_20 = unsqueeze_183 = None
        unsqueeze_184: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg124_1, -1);  arg124_1 = None
        unsqueeze_185: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_184, -1);  unsqueeze_184 = None
        mul_65: "f32[1, 48, 14, 14]" = torch.ops.aten.mul.Tensor(mul_64, unsqueeze_185);  mul_64 = unsqueeze_185 = None
        unsqueeze_186: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg125_1, -1);  arg125_1 = None
        unsqueeze_187: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_186, -1);  unsqueeze_186 = None
        add_68: "f32[1, 48, 14, 14]" = torch.ops.aten.add.Tensor(mul_65, unsqueeze_187);  mul_65 = unsqueeze_187 = None
        convolution_21: "f32[1, 144, 14, 14]" = torch.ops.aten.convolution.default(add_68, arg126_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg126_1 = None
        unsqueeze_188: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(arg127_1, -1);  arg127_1 = None
        unsqueeze_189: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_188, -1);  unsqueeze_188 = None
        sub_21: "f32[1, 144, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_21, unsqueeze_189);  convolution_21 = unsqueeze_189 = None
        add_69: "f32[144]" = torch.ops.aten.add.Tensor(arg128_1, 0.001);  arg128_1 = None
        rsqrt_21: "f32[144]" = torch.ops.aten.rsqrt.default(add_69);  add_69 = None
        unsqueeze_190: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_21, -1);  rsqrt_21 = None
        unsqueeze_191: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_190, -1);  unsqueeze_190 = None
        mul_66: "f32[1, 144, 14, 14]" = torch.ops.aten.mul.Tensor(sub_21, unsqueeze_191);  sub_21 = unsqueeze_191 = None
        unsqueeze_192: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(arg129_1, -1);  arg129_1 = None
        unsqueeze_193: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_192, -1);  unsqueeze_192 = None
        mul_67: "f32[1, 144, 14, 14]" = torch.ops.aten.mul.Tensor(mul_66, unsqueeze_193);  mul_66 = unsqueeze_193 = None
        unsqueeze_194: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(arg130_1, -1);  arg130_1 = None
        unsqueeze_195: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_194, -1);  unsqueeze_194 = None
        add_70: "f32[1, 144, 14, 14]" = torch.ops.aten.add.Tensor(mul_67, unsqueeze_195);  mul_67 = unsqueeze_195 = None
        add_71: "f32[1, 144, 14, 14]" = torch.ops.aten.add.Tensor(add_70, 3)
        clamp_min_14: "f32[1, 144, 14, 14]" = torch.ops.aten.clamp_min.default(add_71, 0);  add_71 = None
        clamp_max_14: "f32[1, 144, 14, 14]" = torch.ops.aten.clamp_max.default(clamp_min_14, 6);  clamp_min_14 = None
        mul_68: "f32[1, 144, 14, 14]" = torch.ops.aten.mul.Tensor(add_70, clamp_max_14);  add_70 = clamp_max_14 = None
        div_14: "f32[1, 144, 14, 14]" = torch.ops.aten.div.Tensor(mul_68, 6);  mul_68 = None
        convolution_22: "f32[1, 144, 14, 14]" = torch.ops.aten.convolution.default(div_14, arg131_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 144);  div_14 = arg131_1 = None
        unsqueeze_196: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(arg132_1, -1);  arg132_1 = None
        unsqueeze_197: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_196, -1);  unsqueeze_196 = None
        sub_22: "f32[1, 144, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_22, unsqueeze_197);  convolution_22 = unsqueeze_197 = None
        add_72: "f32[144]" = torch.ops.aten.add.Tensor(arg133_1, 0.001);  arg133_1 = None
        rsqrt_22: "f32[144]" = torch.ops.aten.rsqrt.default(add_72);  add_72 = None
        unsqueeze_198: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_22, -1);  rsqrt_22 = None
        unsqueeze_199: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_198, -1);  unsqueeze_198 = None
        mul_69: "f32[1, 144, 14, 14]" = torch.ops.aten.mul.Tensor(sub_22, unsqueeze_199);  sub_22 = unsqueeze_199 = None
        unsqueeze_200: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(arg134_1, -1);  arg134_1 = None
        unsqueeze_201: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_200, -1);  unsqueeze_200 = None
        mul_70: "f32[1, 144, 14, 14]" = torch.ops.aten.mul.Tensor(mul_69, unsqueeze_201);  mul_69 = unsqueeze_201 = None
        unsqueeze_202: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(arg135_1, -1);  arg135_1 = None
        unsqueeze_203: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_202, -1);  unsqueeze_202 = None
        add_73: "f32[1, 144, 14, 14]" = torch.ops.aten.add.Tensor(mul_70, unsqueeze_203);  mul_70 = unsqueeze_203 = None
        add_74: "f32[1, 144, 14, 14]" = torch.ops.aten.add.Tensor(add_73, 3)
        clamp_min_15: "f32[1, 144, 14, 14]" = torch.ops.aten.clamp_min.default(add_74, 0);  add_74 = None
        clamp_max_15: "f32[1, 144, 14, 14]" = torch.ops.aten.clamp_max.default(clamp_min_15, 6);  clamp_min_15 = None
        mul_71: "f32[1, 144, 14, 14]" = torch.ops.aten.mul.Tensor(add_73, clamp_max_15);  add_73 = clamp_max_15 = None
        div_15: "f32[1, 144, 14, 14]" = torch.ops.aten.div.Tensor(mul_71, 6);  mul_71 = None

        # File: /artifact/outputs/followup/vision/run.py:39 in B_se_5, code: v = self.avgpool(x).flatten(1)
        mean_5: "f32[1, 144, 1, 1]" = torch.ops.aten.mean.dim(div_15, [-1, -2], True)
        view_20: "f32[1, 144]" = torch.ops.aten.reshape.default(mean_5, [1, 144]);  mean_5 = None

        # File: /artifact/outputs/followup/vision/run.py:41 in B_se_5, code: d1 = (v.unsqueeze(1) * w1).sum(-1) + self.fc1.bias
        unsqueeze_204: "f32[1, 1, 144]" = torch.ops.aten.unsqueeze.default(view_20, 1);  view_20 = None

        # File: /artifact/outputs/followup/vision/run.py:40 in B_se_5, code: w1, w2 = self.fc1.weight.flatten(1), self.fc2.weight.flatten(1)
        view_21: "f32[40, 144]" = torch.ops.aten.reshape.default(arg136_1, [40, 144]);  arg136_1 = None

        # File: /artifact/outputs/followup/vision/run.py:41 in B_se_5, code: d1 = (v.unsqueeze(1) * w1).sum(-1) + self.fc1.bias
        mul_72: "f32[1, 40, 144]" = torch.ops.aten.mul.Tensor(unsqueeze_204, view_21);  unsqueeze_204 = view_21 = None
        sum_11: "f32[1, 40]" = torch.ops.aten.sum.dim_IntList(mul_72, [-1]);  mul_72 = None
        add_75: "f32[1, 40]" = torch.ops.aten.add.Tensor(sum_11, arg138_1);  sum_11 = arg138_1 = None

        # File: /artifact/outputs/followup/vision/run.py:42 in B_se_5, code: h = self.activation(d1)
        relu_10: "f32[1, 40]" = torch.ops.aten.relu.default(add_75);  add_75 = None

        # File: /artifact/outputs/followup/vision/run.py:43 in B_se_5, code: d2 = (h.unsqueeze(1) * w2).sum(-1) + self.fc2.bias
        unsqueeze_205: "f32[1, 1, 40]" = torch.ops.aten.unsqueeze.default(relu_10, 1);  relu_10 = None

        # File: /artifact/outputs/followup/vision/run.py:40 in B_se_5, code: w1, w2 = self.fc1.weight.flatten(1), self.fc2.weight.flatten(1)
        view_22: "f32[144, 40]" = torch.ops.aten.reshape.default(arg137_1, [144, 40]);  arg137_1 = None

        # File: /artifact/outputs/followup/vision/run.py:43 in B_se_5, code: d2 = (h.unsqueeze(1) * w2).sum(-1) + self.fc2.bias
        mul_73: "f32[1, 144, 40]" = torch.ops.aten.mul.Tensor(unsqueeze_205, view_22);  unsqueeze_205 = view_22 = None
        sum_12: "f32[1, 144]" = torch.ops.aten.sum.dim_IntList(mul_73, [-1]);  mul_73 = None
        add_76: "f32[1, 144]" = torch.ops.aten.add.Tensor(sum_12, arg139_1);  sum_12 = arg139_1 = None

        # File: /artifact/outputs/followup/vision/run.py:44 in B_se_5, code: return self.scale_activation(d2).reshape_as(v[:, :, None, None]) * x
        add_77: "f32[1, 144]" = torch.ops.aten.add.Tensor(add_76, 3);  add_76 = None
        clamp_min_16: "f32[1, 144]" = torch.ops.aten.clamp_min.default(add_77, 0);  add_77 = None
        clamp_max_16: "f32[1, 144]" = torch.ops.aten.clamp_max.default(clamp_min_16, 6);  clamp_min_16 = None
        div_16: "f32[1, 144]" = torch.ops.aten.div.Tensor(clamp_max_16, 6);  clamp_max_16 = None
        view_23: "f32[1, 144, 1, 1]" = torch.ops.aten.reshape.default(div_16, [1, 144, 1, 1]);  div_16 = None
        mul_74: "f32[1, 144, 14, 14]" = torch.ops.aten.mul.Tensor(view_23, div_15);  view_23 = div_15 = None

        # File: /artifact/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        convolution_23: "f32[1, 48, 14, 14]" = torch.ops.aten.convolution.default(mul_74, arg140_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_74 = arg140_1 = None
        unsqueeze_208: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg141_1, -1);  arg141_1 = None
        unsqueeze_209: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_208, -1);  unsqueeze_208 = None
        sub_23: "f32[1, 48, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_23, unsqueeze_209);  convolution_23 = unsqueeze_209 = None
        add_78: "f32[48]" = torch.ops.aten.add.Tensor(arg142_1, 0.001);  arg142_1 = None
        rsqrt_23: "f32[48]" = torch.ops.aten.rsqrt.default(add_78);  add_78 = None
        unsqueeze_210: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_23, -1);  rsqrt_23 = None
        unsqueeze_211: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_210, -1);  unsqueeze_210 = None
        mul_75: "f32[1, 48, 14, 14]" = torch.ops.aten.mul.Tensor(sub_23, unsqueeze_211);  sub_23 = unsqueeze_211 = None
        unsqueeze_212: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg143_1, -1);  arg143_1 = None
        unsqueeze_213: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_212, -1);  unsqueeze_212 = None
        mul_76: "f32[1, 48, 14, 14]" = torch.ops.aten.mul.Tensor(mul_75, unsqueeze_213);  mul_75 = unsqueeze_213 = None
        unsqueeze_214: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg144_1, -1);  arg144_1 = None
        unsqueeze_215: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_214, -1);  unsqueeze_214 = None
        add_79: "f32[1, 48, 14, 14]" = torch.ops.aten.add.Tensor(mul_76, unsqueeze_215);  mul_76 = unsqueeze_215 = None

        # File: /artifact/work/vision-follow/deps/torchvision/models/mobilenetv3.py:114 in forward, code: result += input
        add_80: "f32[1, 48, 14, 14]" = torch.ops.aten.add.Tensor(add_79, add_68);  add_79 = add_68 = None

        # File: /artifact/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        convolution_24: "f32[1, 288, 14, 14]" = torch.ops.aten.convolution.default(add_80, arg145_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_80 = arg145_1 = None
        unsqueeze_216: "f32[288, 1]" = torch.ops.aten.unsqueeze.default(arg146_1, -1);  arg146_1 = None
        unsqueeze_217: "f32[288, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_216, -1);  unsqueeze_216 = None
        sub_24: "f32[1, 288, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_24, unsqueeze_217);  convolution_24 = unsqueeze_217 = None
        add_81: "f32[288]" = torch.ops.aten.add.Tensor(arg147_1, 0.001);  arg147_1 = None
        rsqrt_24: "f32[288]" = torch.ops.aten.rsqrt.default(add_81);  add_81 = None
        unsqueeze_218: "f32[288, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_24, -1);  rsqrt_24 = None
        unsqueeze_219: "f32[288, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_218, -1);  unsqueeze_218 = None
        mul_77: "f32[1, 288, 14, 14]" = torch.ops.aten.mul.Tensor(sub_24, unsqueeze_219);  sub_24 = unsqueeze_219 = None
        unsqueeze_220: "f32[288, 1]" = torch.ops.aten.unsqueeze.default(arg148_1, -1);  arg148_1 = None
        unsqueeze_221: "f32[288, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_220, -1);  unsqueeze_220 = None
        mul_78: "f32[1, 288, 14, 14]" = torch.ops.aten.mul.Tensor(mul_77, unsqueeze_221);  mul_77 = unsqueeze_221 = None
        unsqueeze_222: "f32[288, 1]" = torch.ops.aten.unsqueeze.default(arg149_1, -1);  arg149_1 = None
        unsqueeze_223: "f32[288, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_222, -1);  unsqueeze_222 = None
        add_82: "f32[1, 288, 14, 14]" = torch.ops.aten.add.Tensor(mul_78, unsqueeze_223);  mul_78 = unsqueeze_223 = None
        add_83: "f32[1, 288, 14, 14]" = torch.ops.aten.add.Tensor(add_82, 3)
        clamp_min_17: "f32[1, 288, 14, 14]" = torch.ops.aten.clamp_min.default(add_83, 0);  add_83 = None
        clamp_max_17: "f32[1, 288, 14, 14]" = torch.ops.aten.clamp_max.default(clamp_min_17, 6);  clamp_min_17 = None
        mul_79: "f32[1, 288, 14, 14]" = torch.ops.aten.mul.Tensor(add_82, clamp_max_17);  add_82 = clamp_max_17 = None
        div_17: "f32[1, 288, 14, 14]" = torch.ops.aten.div.Tensor(mul_79, 6);  mul_79 = None
        convolution_25: "f32[1, 288, 7, 7]" = torch.ops.aten.convolution.default(div_17, arg150_1, None, [2, 2], [2, 2], [1, 1], False, [0, 0], 288);  div_17 = arg150_1 = None
        unsqueeze_224: "f32[288, 1]" = torch.ops.aten.unsqueeze.default(arg151_1, -1);  arg151_1 = None
        unsqueeze_225: "f32[288, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_224, -1);  unsqueeze_224 = None
        sub_25: "f32[1, 288, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_25, unsqueeze_225);  convolution_25 = unsqueeze_225 = None
        add_84: "f32[288]" = torch.ops.aten.add.Tensor(arg152_1, 0.001);  arg152_1 = None
        rsqrt_25: "f32[288]" = torch.ops.aten.rsqrt.default(add_84);  add_84 = None
        unsqueeze_226: "f32[288, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_25, -1);  rsqrt_25 = None
        unsqueeze_227: "f32[288, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_226, -1);  unsqueeze_226 = None
        mul_80: "f32[1, 288, 7, 7]" = torch.ops.aten.mul.Tensor(sub_25, unsqueeze_227);  sub_25 = unsqueeze_227 = None
        unsqueeze_228: "f32[288, 1]" = torch.ops.aten.unsqueeze.default(arg153_1, -1);  arg153_1 = None
        unsqueeze_229: "f32[288, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_228, -1);  unsqueeze_228 = None
        mul_81: "f32[1, 288, 7, 7]" = torch.ops.aten.mul.Tensor(mul_80, unsqueeze_229);  mul_80 = unsqueeze_229 = None
        unsqueeze_230: "f32[288, 1]" = torch.ops.aten.unsqueeze.default(arg154_1, -1);  arg154_1 = None
        unsqueeze_231: "f32[288, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_230, -1);  unsqueeze_230 = None
        add_85: "f32[1, 288, 7, 7]" = torch.ops.aten.add.Tensor(mul_81, unsqueeze_231);  mul_81 = unsqueeze_231 = None
        add_86: "f32[1, 288, 7, 7]" = torch.ops.aten.add.Tensor(add_85, 3)
        clamp_min_18: "f32[1, 288, 7, 7]" = torch.ops.aten.clamp_min.default(add_86, 0);  add_86 = None
        clamp_max_18: "f32[1, 288, 7, 7]" = torch.ops.aten.clamp_max.default(clamp_min_18, 6);  clamp_min_18 = None
        mul_82: "f32[1, 288, 7, 7]" = torch.ops.aten.mul.Tensor(add_85, clamp_max_18);  add_85 = clamp_max_18 = None
        div_18: "f32[1, 288, 7, 7]" = torch.ops.aten.div.Tensor(mul_82, 6);  mul_82 = None

        # File: /artifact/outputs/followup/vision/run.py:39 in B_se_6, code: v = self.avgpool(x).flatten(1)
        mean_6: "f32[1, 288, 1, 1]" = torch.ops.aten.mean.dim(div_18, [-1, -2], True)
        view_24: "f32[1, 288]" = torch.ops.aten.reshape.default(mean_6, [1, 288]);  mean_6 = None

        # File: /artifact/outputs/followup/vision/run.py:41 in B_se_6, code: d1 = (v.unsqueeze(1) * w1).sum(-1) + self.fc1.bias
        unsqueeze_232: "f32[1, 1, 288]" = torch.ops.aten.unsqueeze.default(view_24, 1);  view_24 = None

        # File: /artifact/outputs/followup/vision/run.py:40 in B_se_6, code: w1, w2 = self.fc1.weight.flatten(1), self.fc2.weight.flatten(1)
        view_25: "f32[72, 288]" = torch.ops.aten.reshape.default(arg155_1, [72, 288]);  arg155_1 = None

        # File: /artifact/outputs/followup/vision/run.py:41 in B_se_6, code: d1 = (v.unsqueeze(1) * w1).sum(-1) + self.fc1.bias
        mul_83: "f32[1, 72, 288]" = torch.ops.aten.mul.Tensor(unsqueeze_232, view_25);  unsqueeze_232 = view_25 = None
        sum_13: "f32[1, 72]" = torch.ops.aten.sum.dim_IntList(mul_83, [-1]);  mul_83 = None
        add_87: "f32[1, 72]" = torch.ops.aten.add.Tensor(sum_13, arg157_1);  sum_13 = arg157_1 = None

        # File: /artifact/outputs/followup/vision/run.py:42 in B_se_6, code: h = self.activation(d1)
        relu_11: "f32[1, 72]" = torch.ops.aten.relu.default(add_87);  add_87 = None

        # File: /artifact/outputs/followup/vision/run.py:43 in B_se_6, code: d2 = (h.unsqueeze(1) * w2).sum(-1) + self.fc2.bias
        unsqueeze_233: "f32[1, 1, 72]" = torch.ops.aten.unsqueeze.default(relu_11, 1);  relu_11 = None

        # File: /artifact/outputs/followup/vision/run.py:40 in B_se_6, code: w1, w2 = self.fc1.weight.flatten(1), self.fc2.weight.flatten(1)
        view_26: "f32[288, 72]" = torch.ops.aten.reshape.default(arg156_1, [288, 72]);  arg156_1 = None

        # File: /artifact/outputs/followup/vision/run.py:43 in B_se_6, code: d2 = (h.unsqueeze(1) * w2).sum(-1) + self.fc2.bias
        mul_84: "f32[1, 288, 72]" = torch.ops.aten.mul.Tensor(unsqueeze_233, view_26);  unsqueeze_233 = view_26 = None
        sum_14: "f32[1, 288]" = torch.ops.aten.sum.dim_IntList(mul_84, [-1]);  mul_84 = None
        add_88: "f32[1, 288]" = torch.ops.aten.add.Tensor(sum_14, arg158_1);  sum_14 = arg158_1 = None

        # File: /artifact/outputs/followup/vision/run.py:44 in B_se_6, code: return self.scale_activation(d2).reshape_as(v[:, :, None, None]) * x
        add_89: "f32[1, 288]" = torch.ops.aten.add.Tensor(add_88, 3);  add_88 = None
        clamp_min_19: "f32[1, 288]" = torch.ops.aten.clamp_min.default(add_89, 0);  add_89 = None
        clamp_max_19: "f32[1, 288]" = torch.ops.aten.clamp_max.default(clamp_min_19, 6);  clamp_min_19 = None
        div_19: "f32[1, 288]" = torch.ops.aten.div.Tensor(clamp_max_19, 6);  clamp_max_19 = None
        view_27: "f32[1, 288, 1, 1]" = torch.ops.aten.reshape.default(div_19, [1, 288, 1, 1]);  div_19 = None
        mul_85: "f32[1, 288, 7, 7]" = torch.ops.aten.mul.Tensor(view_27, div_18);  view_27 = div_18 = None

        # File: /artifact/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        convolution_26: "f32[1, 96, 7, 7]" = torch.ops.aten.convolution.default(mul_85, arg159_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_85 = arg159_1 = None
        unsqueeze_236: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg160_1, -1);  arg160_1 = None
        unsqueeze_237: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_236, -1);  unsqueeze_236 = None
        sub_26: "f32[1, 96, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_26, unsqueeze_237);  convolution_26 = unsqueeze_237 = None
        add_90: "f32[96]" = torch.ops.aten.add.Tensor(arg161_1, 0.001);  arg161_1 = None
        rsqrt_26: "f32[96]" = torch.ops.aten.rsqrt.default(add_90);  add_90 = None
        unsqueeze_238: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_26, -1);  rsqrt_26 = None
        unsqueeze_239: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_238, -1);  unsqueeze_238 = None
        mul_86: "f32[1, 96, 7, 7]" = torch.ops.aten.mul.Tensor(sub_26, unsqueeze_239);  sub_26 = unsqueeze_239 = None
        unsqueeze_240: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg162_1, -1);  arg162_1 = None
        unsqueeze_241: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_240, -1);  unsqueeze_240 = None
        mul_87: "f32[1, 96, 7, 7]" = torch.ops.aten.mul.Tensor(mul_86, unsqueeze_241);  mul_86 = unsqueeze_241 = None
        unsqueeze_242: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg163_1, -1);  arg163_1 = None
        unsqueeze_243: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_242, -1);  unsqueeze_242 = None
        add_91: "f32[1, 96, 7, 7]" = torch.ops.aten.add.Tensor(mul_87, unsqueeze_243);  mul_87 = unsqueeze_243 = None
        convolution_27: "f32[1, 576, 7, 7]" = torch.ops.aten.convolution.default(add_91, arg164_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg164_1 = None
        unsqueeze_244: "f32[576, 1]" = torch.ops.aten.unsqueeze.default(arg165_1, -1);  arg165_1 = None
        unsqueeze_245: "f32[576, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_244, -1);  unsqueeze_244 = None
        sub_27: "f32[1, 576, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_27, unsqueeze_245);  convolution_27 = unsqueeze_245 = None
        add_92: "f32[576]" = torch.ops.aten.add.Tensor(arg166_1, 0.001);  arg166_1 = None
        rsqrt_27: "f32[576]" = torch.ops.aten.rsqrt.default(add_92);  add_92 = None
        unsqueeze_246: "f32[576, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_27, -1);  rsqrt_27 = None
        unsqueeze_247: "f32[576, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_246, -1);  unsqueeze_246 = None
        mul_88: "f32[1, 576, 7, 7]" = torch.ops.aten.mul.Tensor(sub_27, unsqueeze_247);  sub_27 = unsqueeze_247 = None
        unsqueeze_248: "f32[576, 1]" = torch.ops.aten.unsqueeze.default(arg167_1, -1);  arg167_1 = None
        unsqueeze_249: "f32[576, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_248, -1);  unsqueeze_248 = None
        mul_89: "f32[1, 576, 7, 7]" = torch.ops.aten.mul.Tensor(mul_88, unsqueeze_249);  mul_88 = unsqueeze_249 = None
        unsqueeze_250: "f32[576, 1]" = torch.ops.aten.unsqueeze.default(arg168_1, -1);  arg168_1 = None
        unsqueeze_251: "f32[576, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_250, -1);  unsqueeze_250 = None
        add_93: "f32[1, 576, 7, 7]" = torch.ops.aten.add.Tensor(mul_89, unsqueeze_251);  mul_89 = unsqueeze_251 = None
        add_94: "f32[1, 576, 7, 7]" = torch.ops.aten.add.Tensor(add_93, 3)
        clamp_min_20: "f32[1, 576, 7, 7]" = torch.ops.aten.clamp_min.default(add_94, 0);  add_94 = None
        clamp_max_20: "f32[1, 576, 7, 7]" = torch.ops.aten.clamp_max.default(clamp_min_20, 6);  clamp_min_20 = None
        mul_90: "f32[1, 576, 7, 7]" = torch.ops.aten.mul.Tensor(add_93, clamp_max_20);  add_93 = clamp_max_20 = None
        div_20: "f32[1, 576, 7, 7]" = torch.ops.aten.div.Tensor(mul_90, 6);  mul_90 = None
        convolution_28: "f32[1, 576, 7, 7]" = torch.ops.aten.convolution.default(div_20, arg169_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 576);  div_20 = arg169_1 = None
        unsqueeze_252: "f32[576, 1]" = torch.ops.aten.unsqueeze.default(arg170_1, -1);  arg170_1 = None
        unsqueeze_253: "f32[576, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_252, -1);  unsqueeze_252 = None
        sub_28: "f32[1, 576, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_28, unsqueeze_253);  convolution_28 = unsqueeze_253 = None
        add_95: "f32[576]" = torch.ops.aten.add.Tensor(arg171_1, 0.001);  arg171_1 = None
        rsqrt_28: "f32[576]" = torch.ops.aten.rsqrt.default(add_95);  add_95 = None
        unsqueeze_254: "f32[576, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_28, -1);  rsqrt_28 = None
        unsqueeze_255: "f32[576, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_254, -1);  unsqueeze_254 = None
        mul_91: "f32[1, 576, 7, 7]" = torch.ops.aten.mul.Tensor(sub_28, unsqueeze_255);  sub_28 = unsqueeze_255 = None
        unsqueeze_256: "f32[576, 1]" = torch.ops.aten.unsqueeze.default(arg172_1, -1);  arg172_1 = None
        unsqueeze_257: "f32[576, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_256, -1);  unsqueeze_256 = None
        mul_92: "f32[1, 576, 7, 7]" = torch.ops.aten.mul.Tensor(mul_91, unsqueeze_257);  mul_91 = unsqueeze_257 = None
        unsqueeze_258: "f32[576, 1]" = torch.ops.aten.unsqueeze.default(arg173_1, -1);  arg173_1 = None
        unsqueeze_259: "f32[576, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_258, -1);  unsqueeze_258 = None
        add_96: "f32[1, 576, 7, 7]" = torch.ops.aten.add.Tensor(mul_92, unsqueeze_259);  mul_92 = unsqueeze_259 = None
        add_97: "f32[1, 576, 7, 7]" = torch.ops.aten.add.Tensor(add_96, 3)
        clamp_min_21: "f32[1, 576, 7, 7]" = torch.ops.aten.clamp_min.default(add_97, 0);  add_97 = None
        clamp_max_21: "f32[1, 576, 7, 7]" = torch.ops.aten.clamp_max.default(clamp_min_21, 6);  clamp_min_21 = None
        mul_93: "f32[1, 576, 7, 7]" = torch.ops.aten.mul.Tensor(add_96, clamp_max_21);  add_96 = clamp_max_21 = None
        div_21: "f32[1, 576, 7, 7]" = torch.ops.aten.div.Tensor(mul_93, 6);  mul_93 = None

        # File: /artifact/outputs/followup/vision/run.py:39 in B_se_7, code: v = self.avgpool(x).flatten(1)
        mean_7: "f32[1, 576, 1, 1]" = torch.ops.aten.mean.dim(div_21, [-1, -2], True)
        view_28: "f32[1, 576]" = torch.ops.aten.reshape.default(mean_7, [1, 576]);  mean_7 = None

        # File: /artifact/outputs/followup/vision/run.py:41 in B_se_7, code: d1 = (v.unsqueeze(1) * w1).sum(-1) + self.fc1.bias
        unsqueeze_260: "f32[1, 1, 576]" = torch.ops.aten.unsqueeze.default(view_28, 1);  view_28 = None

        # File: /artifact/outputs/followup/vision/run.py:40 in B_se_7, code: w1, w2 = self.fc1.weight.flatten(1), self.fc2.weight.flatten(1)
        view_29: "f32[144, 576]" = torch.ops.aten.reshape.default(arg174_1, [144, 576]);  arg174_1 = None

        # File: /artifact/outputs/followup/vision/run.py:41 in B_se_7, code: d1 = (v.unsqueeze(1) * w1).sum(-1) + self.fc1.bias
        mul_94: "f32[1, 144, 576]" = torch.ops.aten.mul.Tensor(unsqueeze_260, view_29);  unsqueeze_260 = view_29 = None
        sum_15: "f32[1, 144]" = torch.ops.aten.sum.dim_IntList(mul_94, [-1]);  mul_94 = None
        add_98: "f32[1, 144]" = torch.ops.aten.add.Tensor(sum_15, arg176_1);  sum_15 = arg176_1 = None

        # File: /artifact/outputs/followup/vision/run.py:42 in B_se_7, code: h = self.activation(d1)
        relu_12: "f32[1, 144]" = torch.ops.aten.relu.default(add_98);  add_98 = None

        # File: /artifact/outputs/followup/vision/run.py:43 in B_se_7, code: d2 = (h.unsqueeze(1) * w2).sum(-1) + self.fc2.bias
        unsqueeze_261: "f32[1, 1, 144]" = torch.ops.aten.unsqueeze.default(relu_12, 1);  relu_12 = None

        # File: /artifact/outputs/followup/vision/run.py:40 in B_se_7, code: w1, w2 = self.fc1.weight.flatten(1), self.fc2.weight.flatten(1)
        view_30: "f32[576, 144]" = torch.ops.aten.reshape.default(arg175_1, [576, 144]);  arg175_1 = None

        # File: /artifact/outputs/followup/vision/run.py:43 in B_se_7, code: d2 = (h.unsqueeze(1) * w2).sum(-1) + self.fc2.bias
        mul_95: "f32[1, 576, 144]" = torch.ops.aten.mul.Tensor(unsqueeze_261, view_30);  unsqueeze_261 = view_30 = None
        sum_16: "f32[1, 576]" = torch.ops.aten.sum.dim_IntList(mul_95, [-1]);  mul_95 = None
        add_99: "f32[1, 576]" = torch.ops.aten.add.Tensor(sum_16, arg177_1);  sum_16 = arg177_1 = None

        # File: /artifact/outputs/followup/vision/run.py:44 in B_se_7, code: return self.scale_activation(d2).reshape_as(v[:, :, None, None]) * x
        add_100: "f32[1, 576]" = torch.ops.aten.add.Tensor(add_99, 3);  add_99 = None
        clamp_min_22: "f32[1, 576]" = torch.ops.aten.clamp_min.default(add_100, 0);  add_100 = None
        clamp_max_22: "f32[1, 576]" = torch.ops.aten.clamp_max.default(clamp_min_22, 6);  clamp_min_22 = None
        div_22: "f32[1, 576]" = torch.ops.aten.div.Tensor(clamp_max_22, 6);  clamp_max_22 = None
        view_31: "f32[1, 576, 1, 1]" = torch.ops.aten.reshape.default(div_22, [1, 576, 1, 1]);  div_22 = None
        mul_96: "f32[1, 576, 7, 7]" = torch.ops.aten.mul.Tensor(view_31, div_21);  view_31 = div_21 = None

        # File: /artifact/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        convolution_29: "f32[1, 96, 7, 7]" = torch.ops.aten.convolution.default(mul_96, arg178_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_96 = arg178_1 = None
        unsqueeze_264: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg179_1, -1);  arg179_1 = None
        unsqueeze_265: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_264, -1);  unsqueeze_264 = None
        sub_29: "f32[1, 96, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_29, unsqueeze_265);  convolution_29 = unsqueeze_265 = None
        add_101: "f32[96]" = torch.ops.aten.add.Tensor(arg180_1, 0.001);  arg180_1 = None
        rsqrt_29: "f32[96]" = torch.ops.aten.rsqrt.default(add_101);  add_101 = None
        unsqueeze_266: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_29, -1);  rsqrt_29 = None
        unsqueeze_267: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_266, -1);  unsqueeze_266 = None
        mul_97: "f32[1, 96, 7, 7]" = torch.ops.aten.mul.Tensor(sub_29, unsqueeze_267);  sub_29 = unsqueeze_267 = None
        unsqueeze_268: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg181_1, -1);  arg181_1 = None
        unsqueeze_269: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_268, -1);  unsqueeze_268 = None
        mul_98: "f32[1, 96, 7, 7]" = torch.ops.aten.mul.Tensor(mul_97, unsqueeze_269);  mul_97 = unsqueeze_269 = None
        unsqueeze_270: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg182_1, -1);  arg182_1 = None
        unsqueeze_271: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_270, -1);  unsqueeze_270 = None
        add_102: "f32[1, 96, 7, 7]" = torch.ops.aten.add.Tensor(mul_98, unsqueeze_271);  mul_98 = unsqueeze_271 = None

        # File: /artifact/work/vision-follow/deps/torchvision/models/mobilenetv3.py:114 in forward, code: result += input
        add_103: "f32[1, 96, 7, 7]" = torch.ops.aten.add.Tensor(add_102, add_91);  add_102 = add_91 = None

        # File: /artifact/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        convolution_30: "f32[1, 576, 7, 7]" = torch.ops.aten.convolution.default(add_103, arg183_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg183_1 = None
        unsqueeze_272: "f32[576, 1]" = torch.ops.aten.unsqueeze.default(arg184_1, -1);  arg184_1 = None
        unsqueeze_273: "f32[576, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_272, -1);  unsqueeze_272 = None
        sub_30: "f32[1, 576, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_30, unsqueeze_273);  convolution_30 = unsqueeze_273 = None
        add_104: "f32[576]" = torch.ops.aten.add.Tensor(arg185_1, 0.001);  arg185_1 = None
        rsqrt_30: "f32[576]" = torch.ops.aten.rsqrt.default(add_104);  add_104 = None
        unsqueeze_274: "f32[576, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_30, -1);  rsqrt_30 = None
        unsqueeze_275: "f32[576, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_274, -1);  unsqueeze_274 = None
        mul_99: "f32[1, 576, 7, 7]" = torch.ops.aten.mul.Tensor(sub_30, unsqueeze_275);  sub_30 = unsqueeze_275 = None
        unsqueeze_276: "f32[576, 1]" = torch.ops.aten.unsqueeze.default(arg186_1, -1);  arg186_1 = None
        unsqueeze_277: "f32[576, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_276, -1);  unsqueeze_276 = None
        mul_100: "f32[1, 576, 7, 7]" = torch.ops.aten.mul.Tensor(mul_99, unsqueeze_277);  mul_99 = unsqueeze_277 = None
        unsqueeze_278: "f32[576, 1]" = torch.ops.aten.unsqueeze.default(arg187_1, -1);  arg187_1 = None
        unsqueeze_279: "f32[576, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_278, -1);  unsqueeze_278 = None
        add_105: "f32[1, 576, 7, 7]" = torch.ops.aten.add.Tensor(mul_100, unsqueeze_279);  mul_100 = unsqueeze_279 = None
        add_106: "f32[1, 576, 7, 7]" = torch.ops.aten.add.Tensor(add_105, 3)
        clamp_min_23: "f32[1, 576, 7, 7]" = torch.ops.aten.clamp_min.default(add_106, 0);  add_106 = None
        clamp_max_23: "f32[1, 576, 7, 7]" = torch.ops.aten.clamp_max.default(clamp_min_23, 6);  clamp_min_23 = None
        mul_101: "f32[1, 576, 7, 7]" = torch.ops.aten.mul.Tensor(add_105, clamp_max_23);  add_105 = clamp_max_23 = None
        div_23: "f32[1, 576, 7, 7]" = torch.ops.aten.div.Tensor(mul_101, 6);  mul_101 = None
        convolution_31: "f32[1, 576, 7, 7]" = torch.ops.aten.convolution.default(div_23, arg188_1, None, [1, 1], [2, 2], [1, 1], False, [0, 0], 576);  div_23 = arg188_1 = None
        unsqueeze_280: "f32[576, 1]" = torch.ops.aten.unsqueeze.default(arg189_1, -1);  arg189_1 = None
        unsqueeze_281: "f32[576, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_280, -1);  unsqueeze_280 = None
        sub_31: "f32[1, 576, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_31, unsqueeze_281);  convolution_31 = unsqueeze_281 = None
        add_107: "f32[576]" = torch.ops.aten.add.Tensor(arg190_1, 0.001);  arg190_1 = None
        rsqrt_31: "f32[576]" = torch.ops.aten.rsqrt.default(add_107);  add_107 = None
        unsqueeze_282: "f32[576, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_31, -1);  rsqrt_31 = None
        unsqueeze_283: "f32[576, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_282, -1);  unsqueeze_282 = None
        mul_102: "f32[1, 576, 7, 7]" = torch.ops.aten.mul.Tensor(sub_31, unsqueeze_283);  sub_31 = unsqueeze_283 = None
        unsqueeze_284: "f32[576, 1]" = torch.ops.aten.unsqueeze.default(arg191_1, -1);  arg191_1 = None
        unsqueeze_285: "f32[576, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_284, -1);  unsqueeze_284 = None
        mul_103: "f32[1, 576, 7, 7]" = torch.ops.aten.mul.Tensor(mul_102, unsqueeze_285);  mul_102 = unsqueeze_285 = None
        unsqueeze_286: "f32[576, 1]" = torch.ops.aten.unsqueeze.default(arg192_1, -1);  arg192_1 = None
        unsqueeze_287: "f32[576, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_286, -1);  unsqueeze_286 = None
        add_108: "f32[1, 576, 7, 7]" = torch.ops.aten.add.Tensor(mul_103, unsqueeze_287);  mul_103 = unsqueeze_287 = None
        add_109: "f32[1, 576, 7, 7]" = torch.ops.aten.add.Tensor(add_108, 3)
        clamp_min_24: "f32[1, 576, 7, 7]" = torch.ops.aten.clamp_min.default(add_109, 0);  add_109 = None
        clamp_max_24: "f32[1, 576, 7, 7]" = torch.ops.aten.clamp_max.default(clamp_min_24, 6);  clamp_min_24 = None
        mul_104: "f32[1, 576, 7, 7]" = torch.ops.aten.mul.Tensor(add_108, clamp_max_24);  add_108 = clamp_max_24 = None
        div_24: "f32[1, 576, 7, 7]" = torch.ops.aten.div.Tensor(mul_104, 6);  mul_104 = None

        # File: /artifact/outputs/followup/vision/run.py:39 in B_se_8, code: v = self.avgpool(x).flatten(1)
        mean_8: "f32[1, 576, 1, 1]" = torch.ops.aten.mean.dim(div_24, [-1, -2], True)
        view_32: "f32[1, 576]" = torch.ops.aten.reshape.default(mean_8, [1, 576]);  mean_8 = None

        # File: /artifact/outputs/followup/vision/run.py:41 in B_se_8, code: d1 = (v.unsqueeze(1) * w1).sum(-1) + self.fc1.bias
        unsqueeze_288: "f32[1, 1, 576]" = torch.ops.aten.unsqueeze.default(view_32, 1);  view_32 = None

        # File: /artifact/outputs/followup/vision/run.py:40 in B_se_8, code: w1, w2 = self.fc1.weight.flatten(1), self.fc2.weight.flatten(1)
        view_33: "f32[144, 576]" = torch.ops.aten.reshape.default(arg193_1, [144, 576]);  arg193_1 = None

        # File: /artifact/outputs/followup/vision/run.py:41 in B_se_8, code: d1 = (v.unsqueeze(1) * w1).sum(-1) + self.fc1.bias
        mul_105: "f32[1, 144, 576]" = torch.ops.aten.mul.Tensor(unsqueeze_288, view_33);  unsqueeze_288 = view_33 = None
        sum_17: "f32[1, 144]" = torch.ops.aten.sum.dim_IntList(mul_105, [-1]);  mul_105 = None
        add_110: "f32[1, 144]" = torch.ops.aten.add.Tensor(sum_17, arg195_1);  sum_17 = arg195_1 = None

        # File: /artifact/outputs/followup/vision/run.py:42 in B_se_8, code: h = self.activation(d1)
        relu_13: "f32[1, 144]" = torch.ops.aten.relu.default(add_110);  add_110 = None

        # File: /artifact/outputs/followup/vision/run.py:43 in B_se_8, code: d2 = (h.unsqueeze(1) * w2).sum(-1) + self.fc2.bias
        unsqueeze_289: "f32[1, 1, 144]" = torch.ops.aten.unsqueeze.default(relu_13, 1);  relu_13 = None

        # File: /artifact/outputs/followup/vision/run.py:40 in B_se_8, code: w1, w2 = self.fc1.weight.flatten(1), self.fc2.weight.flatten(1)
        view_34: "f32[576, 144]" = torch.ops.aten.reshape.default(arg194_1, [576, 144]);  arg194_1 = None

        # File: /artifact/outputs/followup/vision/run.py:43 in B_se_8, code: d2 = (h.unsqueeze(1) * w2).sum(-1) + self.fc2.bias
        mul_106: "f32[1, 576, 144]" = torch.ops.aten.mul.Tensor(unsqueeze_289, view_34);  unsqueeze_289 = view_34 = None
        sum_18: "f32[1, 576]" = torch.ops.aten.sum.dim_IntList(mul_106, [-1]);  mul_106 = None
        add_111: "f32[1, 576]" = torch.ops.aten.add.Tensor(sum_18, arg196_1);  sum_18 = arg196_1 = None

        # File: /artifact/outputs/followup/vision/run.py:44 in B_se_8, code: return self.scale_activation(d2).reshape_as(v[:, :, None, None]) * x
        add_112: "f32[1, 576]" = torch.ops.aten.add.Tensor(add_111, 3);  add_111 = None
        clamp_min_25: "f32[1, 576]" = torch.ops.aten.clamp_min.default(add_112, 0);  add_112 = None
        clamp_max_25: "f32[1, 576]" = torch.ops.aten.clamp_max.default(clamp_min_25, 6);  clamp_min_25 = None
        div_25: "f32[1, 576]" = torch.ops.aten.div.Tensor(clamp_max_25, 6);  clamp_max_25 = None
        view_35: "f32[1, 576, 1, 1]" = torch.ops.aten.reshape.default(div_25, [1, 576, 1, 1]);  div_25 = None
        mul_107: "f32[1, 576, 7, 7]" = torch.ops.aten.mul.Tensor(view_35, div_24);  view_35 = div_24 = None

        # File: /artifact/work/vision-follow/deps/torchvision/models/mobilenetv3.py:112 in forward, code: result = self.block(input)
        convolution_32: "f32[1, 96, 7, 7]" = torch.ops.aten.convolution.default(mul_107, arg197_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_107 = arg197_1 = None
        unsqueeze_292: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg198_1, -1);  arg198_1 = None
        unsqueeze_293: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_292, -1);  unsqueeze_292 = None
        sub_32: "f32[1, 96, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_32, unsqueeze_293);  convolution_32 = unsqueeze_293 = None
        add_113: "f32[96]" = torch.ops.aten.add.Tensor(arg199_1, 0.001);  arg199_1 = None
        rsqrt_32: "f32[96]" = torch.ops.aten.rsqrt.default(add_113);  add_113 = None
        unsqueeze_294: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_32, -1);  rsqrt_32 = None
        unsqueeze_295: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_294, -1);  unsqueeze_294 = None
        mul_108: "f32[1, 96, 7, 7]" = torch.ops.aten.mul.Tensor(sub_32, unsqueeze_295);  sub_32 = unsqueeze_295 = None
        unsqueeze_296: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg200_1, -1);  arg200_1 = None
        unsqueeze_297: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_296, -1);  unsqueeze_296 = None
        mul_109: "f32[1, 96, 7, 7]" = torch.ops.aten.mul.Tensor(mul_108, unsqueeze_297);  mul_108 = unsqueeze_297 = None
        unsqueeze_298: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg201_1, -1);  arg201_1 = None
        unsqueeze_299: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_298, -1);  unsqueeze_298 = None
        add_114: "f32[1, 96, 7, 7]" = torch.ops.aten.add.Tensor(mul_109, unsqueeze_299);  mul_109 = unsqueeze_299 = None

        # File: /artifact/work/vision-follow/deps/torchvision/models/mobilenetv3.py:114 in forward, code: result += input
        add_115: "f32[1, 96, 7, 7]" = torch.ops.aten.add.Tensor(add_114, add_103);  add_114 = add_103 = None

        # File: /artifact/work/vision-follow/deps/torchvision/models/mobilenetv3.py:211 in _forward_impl, code: x = self.features(x)
        convolution_33: "f32[1, 576, 7, 7]" = torch.ops.aten.convolution.default(add_115, arg202_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  add_115 = arg202_1 = None
        unsqueeze_300: "f32[576, 1]" = torch.ops.aten.unsqueeze.default(arg203_1, -1);  arg203_1 = None
        unsqueeze_301: "f32[576, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_300, -1);  unsqueeze_300 = None
        sub_33: "f32[1, 576, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_33, unsqueeze_301);  convolution_33 = unsqueeze_301 = None
        add_116: "f32[576]" = torch.ops.aten.add.Tensor(arg204_1, 0.001);  arg204_1 = None
        rsqrt_33: "f32[576]" = torch.ops.aten.rsqrt.default(add_116);  add_116 = None
        unsqueeze_302: "f32[576, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_33, -1);  rsqrt_33 = None
        unsqueeze_303: "f32[576, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_302, -1);  unsqueeze_302 = None
        mul_110: "f32[1, 576, 7, 7]" = torch.ops.aten.mul.Tensor(sub_33, unsqueeze_303);  sub_33 = unsqueeze_303 = None
        unsqueeze_304: "f32[576, 1]" = torch.ops.aten.unsqueeze.default(arg205_1, -1);  arg205_1 = None
        unsqueeze_305: "f32[576, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_304, -1);  unsqueeze_304 = None
        mul_111: "f32[1, 576, 7, 7]" = torch.ops.aten.mul.Tensor(mul_110, unsqueeze_305);  mul_110 = unsqueeze_305 = None
        unsqueeze_306: "f32[576, 1]" = torch.ops.aten.unsqueeze.default(arg206_1, -1);  arg206_1 = None
        unsqueeze_307: "f32[576, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_306, -1);  unsqueeze_306 = None
        add_117: "f32[1, 576, 7, 7]" = torch.ops.aten.add.Tensor(mul_111, unsqueeze_307);  mul_111 = unsqueeze_307 = None
        add_118: "f32[1, 576, 7, 7]" = torch.ops.aten.add.Tensor(add_117, 3)
        clamp_min_26: "f32[1, 576, 7, 7]" = torch.ops.aten.clamp_min.default(add_118, 0);  add_118 = None
        clamp_max_26: "f32[1, 576, 7, 7]" = torch.ops.aten.clamp_max.default(clamp_min_26, 6);  clamp_min_26 = None
        mul_112: "f32[1, 576, 7, 7]" = torch.ops.aten.mul.Tensor(add_117, clamp_max_26);  add_117 = clamp_max_26 = None
        div_26: "f32[1, 576, 7, 7]" = torch.ops.aten.div.Tensor(mul_112, 6);  mul_112 = None

        # File: /artifact/work/vision-follow/deps/torchvision/models/mobilenetv3.py:213 in _forward_impl, code: x = self.avgpool(x)
        mean_9: "f32[1, 576, 1, 1]" = torch.ops.aten.mean.dim(div_26, [-1, -2], True);  div_26 = None

        # File: /artifact/work/vision-follow/deps/torchvision/models/mobilenetv3.py:214 in _forward_impl, code: x = torch.flatten(x, 1)
        view_36: "f32[1, 576]" = torch.ops.aten.reshape.default(mean_9, [1, 576]);  mean_9 = None

        # File: /artifact/work/vision-follow/deps/torchvision/models/mobilenetv3.py:216 in _forward_impl, code: x = self.classifier(x)
        permute: "f32[576, 1024]" = torch.ops.aten.permute.default(arg207_1, [1, 0]);  arg207_1 = None
        mm_default: "f32[1, 1024]" = torch.ops.aten.mm.default(view_36, permute);  view_36 = permute = None
        add_tensor: "f32[1, 1024]" = torch.ops.aten.add.Tensor(arg208_1, mm_default);  arg208_1 = mm_default = None
        add_119: "f32[1, 1024]" = torch.ops.aten.add.Tensor(add_tensor, 3)
        clamp_min_27: "f32[1, 1024]" = torch.ops.aten.clamp_min.default(add_119, 0);  add_119 = None
        clamp_max_27: "f32[1, 1024]" = torch.ops.aten.clamp_max.default(clamp_min_27, 6);  clamp_min_27 = None
        mul_113: "f32[1, 1024]" = torch.ops.aten.mul.Tensor(add_tensor, clamp_max_27);  add_tensor = clamp_max_27 = None
        div_27: "f32[1, 1024]" = torch.ops.aten.div.Tensor(mul_113, 6);  mul_113 = None
        permute_1: "f32[1024, 1000]" = torch.ops.aten.permute.default(arg209_1, [1, 0]);  arg209_1 = None
        addmm_1: "f32[1, 1000]" = torch.ops.aten.addmm.default(arg210_1, div_27, permute_1);  arg210_1 = div_27 = permute_1 = None
        return (addmm_1,)

class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[1, 3, 224, 224]", arg1_1: "f32[64, 3, 7, 7]", arg2_1: "f32[64]", arg3_1: "f32[64]", arg4_1: "f32[64]", arg5_1: "f32[64]", arg6_1: "f32[64, 64, 1, 1]", arg7_1: "f32[64]", arg8_1: "f32[64]", arg9_1: "f32[64]", arg10_1: "f32[64]", arg11_1: "f32[192, 64, 3, 3]", arg12_1: "f32[192]", arg13_1: "f32[192]", arg14_1: "f32[192]", arg15_1: "f32[192]", arg16_1: "f32[64, 192, 1, 1]", arg17_1: "f32[64]", arg18_1: "f32[64]", arg19_1: "f32[64]", arg20_1: "f32[64]", arg21_1: "f32[96, 192, 1, 1]", arg22_1: "f32[96]", arg23_1: "f32[96]", arg24_1: "f32[96]", arg25_1: "f32[96]", arg26_1: "f32[128, 96, 3, 3]", arg27_1: "f32[128]", arg28_1: "f32[128]", arg29_1: "f32[128]", arg30_1: "f32[128]", arg31_1: "f32[16, 192, 1, 1]", arg32_1: "f32[16]", arg33_1: "f32[16]", arg34_1: "f32[16]", arg35_1: "f32[16]", arg36_1: "f32[32, 16, 3, 3]", arg37_1: "f32[32]", arg38_1: "f32[32]", arg39_1: "f32[32]", arg40_1: "f32[32]", arg41_1: "f32[32, 192, 1, 1]", arg42_1: "f32[32]", arg43_1: "f32[32]", arg44_1: "f32[32]", arg45_1: "f32[32]", arg46_1: "f32[128, 256, 1, 1]", arg47_1: "f32[128]", arg48_1: "f32[128]", arg49_1: "f32[128]", arg50_1: "f32[128]", arg51_1: "f32[128, 256, 1, 1]", arg52_1: "f32[128]", arg53_1: "f32[128]", arg54_1: "f32[128]", arg55_1: "f32[128]", arg56_1: "f32[192, 128, 3, 3]", arg57_1: "f32[192]", arg58_1: "f32[192]", arg59_1: "f32[192]", arg60_1: "f32[192]", arg61_1: "f32[32, 256, 1, 1]", arg62_1: "f32[32]", arg63_1: "f32[32]", arg64_1: "f32[32]", arg65_1: "f32[32]", arg66_1: "f32[96, 32, 3, 3]", arg67_1: "f32[96]", arg68_1: "f32[96]", arg69_1: "f32[96]", arg70_1: "f32[96]", arg71_1: "f32[64, 256, 1, 1]", arg72_1: "f32[64]", arg73_1: "f32[64]", arg74_1: "f32[64]", arg75_1: "f32[64]", arg76_1: "f32[192, 480, 1, 1]", arg77_1: "f32[192]", arg78_1: "f32[192]", arg79_1: "f32[192]", arg80_1: "f32[192]", arg81_1: "f32[96, 480, 1, 1]", arg82_1: "f32[96]", arg83_1: "f32[96]", arg84_1: "f32[96]", arg85_1: "f32[96]", arg86_1: "f32[208, 96, 3, 3]", arg87_1: "f32[208]", arg88_1: "f32[208]", arg89_1: "f32[208]", arg90_1: "f32[208]", arg91_1: "f32[16, 480, 1, 1]", arg92_1: "f32[16]", arg93_1: "f32[16]", arg94_1: "f32[16]", arg95_1: "f32[16]", arg96_1: "f32[48, 16, 3, 3]", arg97_1: "f32[48]", arg98_1: "f32[48]", arg99_1: "f32[48]", arg100_1: "f32[48]", arg101_1: "f32[64, 480, 1, 1]", arg102_1: "f32[64]", arg103_1: "f32[64]", arg104_1: "f32[64]", arg105_1: "f32[64]", arg106_1: "f32[160, 512, 1, 1]", arg107_1: "f32[160]", arg108_1: "f32[160]", arg109_1: "f32[160]", arg110_1: "f32[160]", arg111_1: "f32[112, 512, 1, 1]", arg112_1: "f32[112]", arg113_1: "f32[112]", arg114_1: "f32[112]", arg115_1: "f32[112]", arg116_1: "f32[224, 112, 3, 3]", arg117_1: "f32[224]", arg118_1: "f32[224]", arg119_1: "f32[224]", arg120_1: "f32[224]", arg121_1: "f32[24, 512, 1, 1]", arg122_1: "f32[24]", arg123_1: "f32[24]", arg124_1: "f32[24]", arg125_1: "f32[24]", arg126_1: "f32[64, 24, 3, 3]", arg127_1: "f32[64]", arg128_1: "f32[64]", arg129_1: "f32[64]", arg130_1: "f32[64]", arg131_1: "f32[64, 512, 1, 1]", arg132_1: "f32[64]", arg133_1: "f32[64]", arg134_1: "f32[64]", arg135_1: "f32[64]", arg136_1: "f32[128, 512, 1, 1]", arg137_1: "f32[128]", arg138_1: "f32[128]", arg139_1: "f32[128]", arg140_1: "f32[128]", arg141_1: "f32[128, 512, 1, 1]", arg142_1: "f32[128]", arg143_1: "f32[128]", arg144_1: "f32[128]", arg145_1: "f32[128]", arg146_1: "f32[256, 128, 3, 3]", arg147_1: "f32[256]", arg148_1: "f32[256]", arg149_1: "f32[256]", arg150_1: "f32[256]", arg151_1: "f32[24, 512, 1, 1]", arg152_1: "f32[24]", arg153_1: "f32[24]", arg154_1: "f32[24]", arg155_1: "f32[24]", arg156_1: "f32[64, 24, 3, 3]", arg157_1: "f32[64]", arg158_1: "f32[64]", arg159_1: "f32[64]", arg160_1: "f32[64]", arg161_1: "f32[64, 512, 1, 1]", arg162_1: "f32[64]", arg163_1: "f32[64]", arg164_1: "f32[64]", arg165_1: "f32[64]", arg166_1: "f32[112, 512, 1, 1]", arg167_1: "f32[112]", arg168_1: "f32[112]", arg169_1: "f32[112]", arg170_1: "f32[112]", arg171_1: "f32[144, 512, 1, 1]", arg172_1: "f32[144]", arg173_1: "f32[144]", arg174_1: "f32[144]", arg175_1: "f32[144]", arg176_1: "f32[288, 144, 3, 3]", arg177_1: "f32[288]", arg178_1: "f32[288]", arg179_1: "f32[288]", arg180_1: "f32[288]", arg181_1: "f32[32, 512, 1, 1]", arg182_1: "f32[32]", arg183_1: "f32[32]", arg184_1: "f32[32]", arg185_1: "f32[32]", arg186_1: "f32[64, 32, 3, 3]", arg187_1: "f32[64]", arg188_1: "f32[64]", arg189_1: "f32[64]", arg190_1: "f32[64]", arg191_1: "f32[64, 512, 1, 1]", arg192_1: "f32[64]", arg193_1: "f32[64]", arg194_1: "f32[64]", arg195_1: "f32[64]", arg196_1: "f32[256, 528, 1, 1]", arg197_1: "f32[256]", arg198_1: "f32[256]", arg199_1: "f32[256]", arg200_1: "f32[256]", arg201_1: "f32[160, 528, 1, 1]", arg202_1: "f32[160]", arg203_1: "f32[160]", arg204_1: "f32[160]", arg205_1: "f32[160]", arg206_1: "f32[320, 160, 3, 3]", arg207_1: "f32[320]", arg208_1: "f32[320]", arg209_1: "f32[320]", arg210_1: "f32[320]", arg211_1: "f32[32, 528, 1, 1]", arg212_1: "f32[32]", arg213_1: "f32[32]", arg214_1: "f32[32]", arg215_1: "f32[32]", arg216_1: "f32[128, 32, 3, 3]", arg217_1: "f32[128]", arg218_1: "f32[128]", arg219_1: "f32[128]", arg220_1: "f32[128]", arg221_1: "f32[128, 528, 1, 1]", arg222_1: "f32[128]", arg223_1: "f32[128]", arg224_1: "f32[128]", arg225_1: "f32[128]", arg226_1: "f32[256, 832, 1, 1]", arg227_1: "f32[256]", arg228_1: "f32[256]", arg229_1: "f32[256]", arg230_1: "f32[256]", arg231_1: "f32[160, 832, 1, 1]", arg232_1: "f32[160]", arg233_1: "f32[160]", arg234_1: "f32[160]", arg235_1: "f32[160]", arg236_1: "f32[320, 160, 3, 3]", arg237_1: "f32[320]", arg238_1: "f32[320]", arg239_1: "f32[320]", arg240_1: "f32[320]", arg241_1: "f32[32, 832, 1, 1]", arg242_1: "f32[32]", arg243_1: "f32[32]", arg244_1: "f32[32]", arg245_1: "f32[32]", arg246_1: "f32[128, 32, 3, 3]", arg247_1: "f32[128]", arg248_1: "f32[128]", arg249_1: "f32[128]", arg250_1: "f32[128]", arg251_1: "f32[128, 832, 1, 1]", arg252_1: "f32[128]", arg253_1: "f32[128]", arg254_1: "f32[128]", arg255_1: "f32[128]", arg256_1: "f32[384, 832, 1, 1]", arg257_1: "f32[384]", arg258_1: "f32[384]", arg259_1: "f32[384]", arg260_1: "f32[384]", arg261_1: "f32[192, 832, 1, 1]", arg262_1: "f32[192]", arg263_1: "f32[192]", arg264_1: "f32[192]", arg265_1: "f32[192]", arg266_1: "f32[384, 192, 3, 3]", arg267_1: "f32[384]", arg268_1: "f32[384]", arg269_1: "f32[384]", arg270_1: "f32[384]", arg271_1: "f32[48, 832, 1, 1]", arg272_1: "f32[48]", arg273_1: "f32[48]", arg274_1: "f32[48]", arg275_1: "f32[48]", arg276_1: "f32[128, 48, 3, 3]", arg277_1: "f32[128]", arg278_1: "f32[128]", arg279_1: "f32[128]", arg280_1: "f32[128]", arg281_1: "f32[128, 832, 1, 1]", arg282_1: "f32[128]", arg283_1: "f32[128]", arg284_1: "f32[128]", arg285_1: "f32[128]", arg286_1: "f32[1000, 1024]", arg287_1: "f32[1000]"):
        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:104 in _transform_input, code: x_ch0 = torch.unsqueeze(x[:, 0], 1) * (0.229 / 0.5) + (0.485 - 0.5) / 0.5
        select: "f32[1, 224, 224]" = torch.ops.aten.select.int(arg0_1, 1, 0)
        unsqueeze: "f32[1, 1, 224, 224]" = torch.ops.aten.unsqueeze.default(select, 1);  select = None
        mul: "f32[1, 1, 224, 224]" = torch.ops.aten.mul.Tensor(unsqueeze, 0.458);  unsqueeze = None
        add: "f32[1, 1, 224, 224]" = torch.ops.aten.add.Tensor(mul, -0.030000000000000027);  mul = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:105 in _transform_input, code: x_ch1 = torch.unsqueeze(x[:, 1], 1) * (0.224 / 0.5) + (0.456 - 0.5) / 0.5
        select_1: "f32[1, 224, 224]" = torch.ops.aten.select.int(arg0_1, 1, 1)
        unsqueeze_1: "f32[1, 1, 224, 224]" = torch.ops.aten.unsqueeze.default(select_1, 1);  select_1 = None
        mul_1: "f32[1, 1, 224, 224]" = torch.ops.aten.mul.Tensor(unsqueeze_1, 0.448);  unsqueeze_1 = None
        add_1: "f32[1, 1, 224, 224]" = torch.ops.aten.add.Tensor(mul_1, -0.08799999999999997);  mul_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:106 in _transform_input, code: x_ch2 = torch.unsqueeze(x[:, 2], 1) * (0.225 / 0.5) + (0.406 - 0.5) / 0.5
        select_2: "f32[1, 224, 224]" = torch.ops.aten.select.int(arg0_1, 1, 2);  arg0_1 = None
        unsqueeze_2: "f32[1, 1, 224, 224]" = torch.ops.aten.unsqueeze.default(select_2, 1);  select_2 = None
        mul_2: "f32[1, 1, 224, 224]" = torch.ops.aten.mul.Tensor(unsqueeze_2, 0.45);  unsqueeze_2 = None
        add_2: "f32[1, 1, 224, 224]" = torch.ops.aten.add.Tensor(mul_2, -0.18799999999999994);  mul_2 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:107 in _transform_input, code: x = torch.cat((x_ch0, x_ch1, x_ch2), 1)
        cat: "f32[1, 3, 224, 224]" = torch.ops.aten.cat.default([add, add_1, add_2], 1);  add = add_1 = add_2 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution: "f32[1, 64, 112, 112]" = torch.ops.aten.convolution.default(cat, arg1_1, None, [2, 2], [3, 3], [1, 1], False, [0, 0], 1);  cat = arg1_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_3: "f32[64]" = torch.ops.aten.add.Tensor(arg3_1, 0.001);  arg3_1 = None
        rsqrt: "f32[64]" = torch.ops.aten.rsqrt.default(add_3);  add_3 = None
        unsqueeze_3: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg2_1, -1);  arg2_1 = None
        unsqueeze_4: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_3, -1);  unsqueeze_3 = None
        unsqueeze_5: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(rsqrt, -1);  rsqrt = None
        unsqueeze_6: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_5, -1);  unsqueeze_5 = None
        sub: "f32[1, 64, 112, 112]" = torch.ops.aten.sub.Tensor(convolution, unsqueeze_4);  convolution = unsqueeze_4 = None
        mul_3: "f32[1, 64, 112, 112]" = torch.ops.aten.mul.Tensor(sub, unsqueeze_6);  sub = unsqueeze_6 = None
        unsqueeze_7: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg4_1, -1);  arg4_1 = None
        unsqueeze_8: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_7, -1);  unsqueeze_7 = None
        mul_4: "f32[1, 64, 112, 112]" = torch.ops.aten.mul.Tensor(mul_3, unsqueeze_8);  mul_3 = unsqueeze_8 = None
        unsqueeze_9: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg5_1, -1);  arg5_1 = None
        unsqueeze_10: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_9, -1);  unsqueeze_9 = None
        add_4: "f32[1, 64, 112, 112]" = torch.ops.aten.add.Tensor(mul_4, unsqueeze_10);  mul_4 = unsqueeze_10 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu: "f32[1, 64, 112, 112]" = torch.ops.aten.relu.default(add_4);  add_4 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:114 in _forward, code: x = self.maxpool1(x)
        _low_memory_max_pool_with_offsets = torch.ops.prims._low_memory_max_pool_with_offsets.default(relu, [3, 3], [2, 2], [0, 0], [1, 1], True);  relu = None
        getitem: "f32[1, 64, 56, 56]" = _low_memory_max_pool_with_offsets[0];  _low_memory_max_pool_with_offsets = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_1: "f32[1, 64, 56, 56]" = torch.ops.aten.convolution.default(getitem, arg6_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  getitem = arg6_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_5: "f32[64]" = torch.ops.aten.add.Tensor(arg8_1, 0.001);  arg8_1 = None
        rsqrt_1: "f32[64]" = torch.ops.aten.rsqrt.default(add_5);  add_5 = None
        unsqueeze_11: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg7_1, -1);  arg7_1 = None
        unsqueeze_12: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_11, -1);  unsqueeze_11 = None
        unsqueeze_13: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_1, -1);  rsqrt_1 = None
        unsqueeze_14: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_13, -1);  unsqueeze_13 = None
        sub_1: "f32[1, 64, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_1, unsqueeze_12);  convolution_1 = unsqueeze_12 = None
        mul_5: "f32[1, 64, 56, 56]" = torch.ops.aten.mul.Tensor(sub_1, unsqueeze_14);  sub_1 = unsqueeze_14 = None
        unsqueeze_15: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg9_1, -1);  arg9_1 = None
        unsqueeze_16: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_15, -1);  unsqueeze_15 = None
        mul_6: "f32[1, 64, 56, 56]" = torch.ops.aten.mul.Tensor(mul_5, unsqueeze_16);  mul_5 = unsqueeze_16 = None
        unsqueeze_17: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg10_1, -1);  arg10_1 = None
        unsqueeze_18: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_17, -1);  unsqueeze_17 = None
        add_6: "f32[1, 64, 56, 56]" = torch.ops.aten.add.Tensor(mul_6, unsqueeze_18);  mul_6 = unsqueeze_18 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_1: "f32[1, 64, 56, 56]" = torch.ops.aten.relu.default(add_6);  add_6 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_2: "f32[1, 192, 56, 56]" = torch.ops.aten.convolution.default(relu_1, arg11_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_1 = arg11_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_7: "f32[192]" = torch.ops.aten.add.Tensor(arg13_1, 0.001);  arg13_1 = None
        rsqrt_2: "f32[192]" = torch.ops.aten.rsqrt.default(add_7);  add_7 = None
        unsqueeze_19: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg12_1, -1);  arg12_1 = None
        unsqueeze_20: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_19, -1);  unsqueeze_19 = None
        unsqueeze_21: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_2, -1);  rsqrt_2 = None
        unsqueeze_22: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_21, -1);  unsqueeze_21 = None
        sub_2: "f32[1, 192, 56, 56]" = torch.ops.aten.sub.Tensor(convolution_2, unsqueeze_20);  convolution_2 = unsqueeze_20 = None
        mul_7: "f32[1, 192, 56, 56]" = torch.ops.aten.mul.Tensor(sub_2, unsqueeze_22);  sub_2 = unsqueeze_22 = None
        unsqueeze_23: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg14_1, -1);  arg14_1 = None
        unsqueeze_24: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_23, -1);  unsqueeze_23 = None
        mul_8: "f32[1, 192, 56, 56]" = torch.ops.aten.mul.Tensor(mul_7, unsqueeze_24);  mul_7 = unsqueeze_24 = None
        unsqueeze_25: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg15_1, -1);  arg15_1 = None
        unsqueeze_26: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_25, -1);  unsqueeze_25 = None
        add_8: "f32[1, 192, 56, 56]" = torch.ops.aten.add.Tensor(mul_8, unsqueeze_26);  mul_8 = unsqueeze_26 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_2: "f32[1, 192, 56, 56]" = torch.ops.aten.relu.default(add_8);  add_8 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:120 in _forward, code: x = self.maxpool2(x)
        _low_memory_max_pool_with_offsets_1 = torch.ops.prims._low_memory_max_pool_with_offsets.default(relu_2, [3, 3], [2, 2], [0, 0], [1, 1], True);  relu_2 = None
        getitem_2: "f32[1, 192, 28, 28]" = _low_memory_max_pool_with_offsets_1[0];  _low_memory_max_pool_with_offsets_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_3: "f32[1, 64, 28, 28]" = torch.ops.aten.convolution.default(getitem_2, arg16_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg16_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_9: "f32[64]" = torch.ops.aten.add.Tensor(arg18_1, 0.001);  arg18_1 = None
        rsqrt_3: "f32[64]" = torch.ops.aten.rsqrt.default(add_9);  add_9 = None
        unsqueeze_27: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg17_1, -1);  arg17_1 = None
        unsqueeze_28: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_27, -1);  unsqueeze_27 = None
        unsqueeze_29: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_3, -1);  rsqrt_3 = None
        unsqueeze_30: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_29, -1);  unsqueeze_29 = None
        sub_3: "f32[1, 64, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_3, unsqueeze_28);  convolution_3 = unsqueeze_28 = None
        mul_9: "f32[1, 64, 28, 28]" = torch.ops.aten.mul.Tensor(sub_3, unsqueeze_30);  sub_3 = unsqueeze_30 = None
        unsqueeze_31: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg19_1, -1);  arg19_1 = None
        unsqueeze_32: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_31, -1);  unsqueeze_31 = None
        mul_10: "f32[1, 64, 28, 28]" = torch.ops.aten.mul.Tensor(mul_9, unsqueeze_32);  mul_9 = unsqueeze_32 = None
        unsqueeze_33: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg20_1, -1);  arg20_1 = None
        unsqueeze_34: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_33, -1);  unsqueeze_33 = None
        add_10: "f32[1, 64, 28, 28]" = torch.ops.aten.add.Tensor(mul_10, unsqueeze_34);  mul_10 = unsqueeze_34 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_3: "f32[1, 64, 28, 28]" = torch.ops.aten.relu.default(add_10);  add_10 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_4: "f32[1, 96, 28, 28]" = torch.ops.aten.convolution.default(getitem_2, arg21_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg21_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_11: "f32[96]" = torch.ops.aten.add.Tensor(arg23_1, 0.001);  arg23_1 = None
        rsqrt_4: "f32[96]" = torch.ops.aten.rsqrt.default(add_11);  add_11 = None
        unsqueeze_35: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg22_1, -1);  arg22_1 = None
        unsqueeze_36: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_35, -1);  unsqueeze_35 = None
        unsqueeze_37: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_4, -1);  rsqrt_4 = None
        unsqueeze_38: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_37, -1);  unsqueeze_37 = None
        sub_4: "f32[1, 96, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_4, unsqueeze_36);  convolution_4 = unsqueeze_36 = None
        mul_11: "f32[1, 96, 28, 28]" = torch.ops.aten.mul.Tensor(sub_4, unsqueeze_38);  sub_4 = unsqueeze_38 = None
        unsqueeze_39: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg24_1, -1);  arg24_1 = None
        unsqueeze_40: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_39, -1);  unsqueeze_39 = None
        mul_12: "f32[1, 96, 28, 28]" = torch.ops.aten.mul.Tensor(mul_11, unsqueeze_40);  mul_11 = unsqueeze_40 = None
        unsqueeze_41: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg25_1, -1);  arg25_1 = None
        unsqueeze_42: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_41, -1);  unsqueeze_41 = None
        add_12: "f32[1, 96, 28, 28]" = torch.ops.aten.add.Tensor(mul_12, unsqueeze_42);  mul_12 = unsqueeze_42 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_4: "f32[1, 96, 28, 28]" = torch.ops.aten.relu.default(add_12);  add_12 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_5: "f32[1, 128, 28, 28]" = torch.ops.aten.convolution.default(relu_4, arg26_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_4 = arg26_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_13: "f32[128]" = torch.ops.aten.add.Tensor(arg28_1, 0.001);  arg28_1 = None
        rsqrt_5: "f32[128]" = torch.ops.aten.rsqrt.default(add_13);  add_13 = None
        unsqueeze_43: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg27_1, -1);  arg27_1 = None
        unsqueeze_44: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_43, -1);  unsqueeze_43 = None
        unsqueeze_45: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_5, -1);  rsqrt_5 = None
        unsqueeze_46: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_45, -1);  unsqueeze_45 = None
        sub_5: "f32[1, 128, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_5, unsqueeze_44);  convolution_5 = unsqueeze_44 = None
        mul_13: "f32[1, 128, 28, 28]" = torch.ops.aten.mul.Tensor(sub_5, unsqueeze_46);  sub_5 = unsqueeze_46 = None
        unsqueeze_47: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg29_1, -1);  arg29_1 = None
        unsqueeze_48: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_47, -1);  unsqueeze_47 = None
        mul_14: "f32[1, 128, 28, 28]" = torch.ops.aten.mul.Tensor(mul_13, unsqueeze_48);  mul_13 = unsqueeze_48 = None
        unsqueeze_49: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg30_1, -1);  arg30_1 = None
        unsqueeze_50: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_49, -1);  unsqueeze_49 = None
        add_14: "f32[1, 128, 28, 28]" = torch.ops.aten.add.Tensor(mul_14, unsqueeze_50);  mul_14 = unsqueeze_50 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_5: "f32[1, 128, 28, 28]" = torch.ops.aten.relu.default(add_14);  add_14 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_6: "f32[1, 16, 28, 28]" = torch.ops.aten.convolution.default(getitem_2, arg31_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg31_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_15: "f32[16]" = torch.ops.aten.add.Tensor(arg33_1, 0.001);  arg33_1 = None
        rsqrt_6: "f32[16]" = torch.ops.aten.rsqrt.default(add_15);  add_15 = None
        unsqueeze_51: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg32_1, -1);  arg32_1 = None
        unsqueeze_52: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_51, -1);  unsqueeze_51 = None
        unsqueeze_53: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_6, -1);  rsqrt_6 = None
        unsqueeze_54: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_53, -1);  unsqueeze_53 = None
        sub_6: "f32[1, 16, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_6, unsqueeze_52);  convolution_6 = unsqueeze_52 = None
        mul_15: "f32[1, 16, 28, 28]" = torch.ops.aten.mul.Tensor(sub_6, unsqueeze_54);  sub_6 = unsqueeze_54 = None
        unsqueeze_55: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg34_1, -1);  arg34_1 = None
        unsqueeze_56: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_55, -1);  unsqueeze_55 = None
        mul_16: "f32[1, 16, 28, 28]" = torch.ops.aten.mul.Tensor(mul_15, unsqueeze_56);  mul_15 = unsqueeze_56 = None
        unsqueeze_57: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg35_1, -1);  arg35_1 = None
        unsqueeze_58: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_57, -1);  unsqueeze_57 = None
        add_16: "f32[1, 16, 28, 28]" = torch.ops.aten.add.Tensor(mul_16, unsqueeze_58);  mul_16 = unsqueeze_58 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_6: "f32[1, 16, 28, 28]" = torch.ops.aten.relu.default(add_16);  add_16 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_7: "f32[1, 32, 28, 28]" = torch.ops.aten.convolution.default(relu_6, arg36_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_6 = arg36_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_17: "f32[32]" = torch.ops.aten.add.Tensor(arg38_1, 0.001);  arg38_1 = None
        rsqrt_7: "f32[32]" = torch.ops.aten.rsqrt.default(add_17);  add_17 = None
        unsqueeze_59: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg37_1, -1);  arg37_1 = None
        unsqueeze_60: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_59, -1);  unsqueeze_59 = None
        unsqueeze_61: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_7, -1);  rsqrt_7 = None
        unsqueeze_62: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_61, -1);  unsqueeze_61 = None
        sub_7: "f32[1, 32, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_7, unsqueeze_60);  convolution_7 = unsqueeze_60 = None
        mul_17: "f32[1, 32, 28, 28]" = torch.ops.aten.mul.Tensor(sub_7, unsqueeze_62);  sub_7 = unsqueeze_62 = None
        unsqueeze_63: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg39_1, -1);  arg39_1 = None
        unsqueeze_64: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_63, -1);  unsqueeze_63 = None
        mul_18: "f32[1, 32, 28, 28]" = torch.ops.aten.mul.Tensor(mul_17, unsqueeze_64);  mul_17 = unsqueeze_64 = None
        unsqueeze_65: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg40_1, -1);  arg40_1 = None
        unsqueeze_66: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_65, -1);  unsqueeze_65 = None
        add_18: "f32[1, 32, 28, 28]" = torch.ops.aten.add.Tensor(mul_18, unsqueeze_66);  mul_18 = unsqueeze_66 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_7: "f32[1, 32, 28, 28]" = torch.ops.aten.relu.default(add_18);  add_18 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:221 in _forward, code: branch4 = self.branch4(x)
        _low_memory_max_pool_with_offsets_2 = torch.ops.prims._low_memory_max_pool_with_offsets.default(getitem_2, [3, 3], [1, 1], [1, 1], [1, 1], True);  getitem_2 = None
        getitem_4: "f32[1, 192, 28, 28]" = _low_memory_max_pool_with_offsets_2[0];  _low_memory_max_pool_with_offsets_2 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_8: "f32[1, 32, 28, 28]" = torch.ops.aten.convolution.default(getitem_4, arg41_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  getitem_4 = arg41_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_19: "f32[32]" = torch.ops.aten.add.Tensor(arg43_1, 0.001);  arg43_1 = None
        rsqrt_8: "f32[32]" = torch.ops.aten.rsqrt.default(add_19);  add_19 = None
        unsqueeze_67: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg42_1, -1);  arg42_1 = None
        unsqueeze_68: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_67, -1);  unsqueeze_67 = None
        unsqueeze_69: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_8, -1);  rsqrt_8 = None
        unsqueeze_70: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_69, -1);  unsqueeze_69 = None
        sub_8: "f32[1, 32, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_8, unsqueeze_68);  convolution_8 = unsqueeze_68 = None
        mul_19: "f32[1, 32, 28, 28]" = torch.ops.aten.mul.Tensor(sub_8, unsqueeze_70);  sub_8 = unsqueeze_70 = None
        unsqueeze_71: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg44_1, -1);  arg44_1 = None
        unsqueeze_72: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_71, -1);  unsqueeze_71 = None
        mul_20: "f32[1, 32, 28, 28]" = torch.ops.aten.mul.Tensor(mul_19, unsqueeze_72);  mul_19 = unsqueeze_72 = None
        unsqueeze_73: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg45_1, -1);  arg45_1 = None
        unsqueeze_74: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_73, -1);  unsqueeze_73 = None
        add_20: "f32[1, 32, 28, 28]" = torch.ops.aten.add.Tensor(mul_20, unsqueeze_74);  mul_20 = unsqueeze_74 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_8: "f32[1, 32, 28, 28]" = torch.ops.aten.relu.default(add_20);  add_20 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:228 in forward, code: return torch.cat(outputs, 1)
        cat_1: "f32[1, 256, 28, 28]" = torch.ops.aten.cat.default([relu_3, relu_5, relu_7, relu_8], 1);  relu_3 = relu_5 = relu_7 = relu_8 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_9: "f32[1, 128, 28, 28]" = torch.ops.aten.convolution.default(cat_1, arg46_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg46_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_21: "f32[128]" = torch.ops.aten.add.Tensor(arg48_1, 0.001);  arg48_1 = None
        rsqrt_9: "f32[128]" = torch.ops.aten.rsqrt.default(add_21);  add_21 = None
        unsqueeze_75: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg47_1, -1);  arg47_1 = None
        unsqueeze_76: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_75, -1);  unsqueeze_75 = None
        unsqueeze_77: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_9, -1);  rsqrt_9 = None
        unsqueeze_78: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_77, -1);  unsqueeze_77 = None
        sub_9: "f32[1, 128, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_9, unsqueeze_76);  convolution_9 = unsqueeze_76 = None
        mul_21: "f32[1, 128, 28, 28]" = torch.ops.aten.mul.Tensor(sub_9, unsqueeze_78);  sub_9 = unsqueeze_78 = None
        unsqueeze_79: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg49_1, -1);  arg49_1 = None
        unsqueeze_80: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_79, -1);  unsqueeze_79 = None
        mul_22: "f32[1, 128, 28, 28]" = torch.ops.aten.mul.Tensor(mul_21, unsqueeze_80);  mul_21 = unsqueeze_80 = None
        unsqueeze_81: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg50_1, -1);  arg50_1 = None
        unsqueeze_82: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_81, -1);  unsqueeze_81 = None
        add_22: "f32[1, 128, 28, 28]" = torch.ops.aten.add.Tensor(mul_22, unsqueeze_82);  mul_22 = unsqueeze_82 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_9: "f32[1, 128, 28, 28]" = torch.ops.aten.relu.default(add_22);  add_22 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_10: "f32[1, 128, 28, 28]" = torch.ops.aten.convolution.default(cat_1, arg51_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg51_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_23: "f32[128]" = torch.ops.aten.add.Tensor(arg53_1, 0.001);  arg53_1 = None
        rsqrt_10: "f32[128]" = torch.ops.aten.rsqrt.default(add_23);  add_23 = None
        unsqueeze_83: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg52_1, -1);  arg52_1 = None
        unsqueeze_84: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_83, -1);  unsqueeze_83 = None
        unsqueeze_85: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_10, -1);  rsqrt_10 = None
        unsqueeze_86: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_85, -1);  unsqueeze_85 = None
        sub_10: "f32[1, 128, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_10, unsqueeze_84);  convolution_10 = unsqueeze_84 = None
        mul_23: "f32[1, 128, 28, 28]" = torch.ops.aten.mul.Tensor(sub_10, unsqueeze_86);  sub_10 = unsqueeze_86 = None
        unsqueeze_87: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg54_1, -1);  arg54_1 = None
        unsqueeze_88: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_87, -1);  unsqueeze_87 = None
        mul_24: "f32[1, 128, 28, 28]" = torch.ops.aten.mul.Tensor(mul_23, unsqueeze_88);  mul_23 = unsqueeze_88 = None
        unsqueeze_89: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg55_1, -1);  arg55_1 = None
        unsqueeze_90: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_89, -1);  unsqueeze_89 = None
        add_24: "f32[1, 128, 28, 28]" = torch.ops.aten.add.Tensor(mul_24, unsqueeze_90);  mul_24 = unsqueeze_90 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_10: "f32[1, 128, 28, 28]" = torch.ops.aten.relu.default(add_24);  add_24 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_11: "f32[1, 192, 28, 28]" = torch.ops.aten.convolution.default(relu_10, arg56_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_10 = arg56_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_25: "f32[192]" = torch.ops.aten.add.Tensor(arg58_1, 0.001);  arg58_1 = None
        rsqrt_11: "f32[192]" = torch.ops.aten.rsqrt.default(add_25);  add_25 = None
        unsqueeze_91: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg57_1, -1);  arg57_1 = None
        unsqueeze_92: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_91, -1);  unsqueeze_91 = None
        unsqueeze_93: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_11, -1);  rsqrt_11 = None
        unsqueeze_94: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_93, -1);  unsqueeze_93 = None
        sub_11: "f32[1, 192, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_11, unsqueeze_92);  convolution_11 = unsqueeze_92 = None
        mul_25: "f32[1, 192, 28, 28]" = torch.ops.aten.mul.Tensor(sub_11, unsqueeze_94);  sub_11 = unsqueeze_94 = None
        unsqueeze_95: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg59_1, -1);  arg59_1 = None
        unsqueeze_96: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_95, -1);  unsqueeze_95 = None
        mul_26: "f32[1, 192, 28, 28]" = torch.ops.aten.mul.Tensor(mul_25, unsqueeze_96);  mul_25 = unsqueeze_96 = None
        unsqueeze_97: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg60_1, -1);  arg60_1 = None
        unsqueeze_98: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_97, -1);  unsqueeze_97 = None
        add_26: "f32[1, 192, 28, 28]" = torch.ops.aten.add.Tensor(mul_26, unsqueeze_98);  mul_26 = unsqueeze_98 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_11: "f32[1, 192, 28, 28]" = torch.ops.aten.relu.default(add_26);  add_26 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_12: "f32[1, 32, 28, 28]" = torch.ops.aten.convolution.default(cat_1, arg61_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg61_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_27: "f32[32]" = torch.ops.aten.add.Tensor(arg63_1, 0.001);  arg63_1 = None
        rsqrt_12: "f32[32]" = torch.ops.aten.rsqrt.default(add_27);  add_27 = None
        unsqueeze_99: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg62_1, -1);  arg62_1 = None
        unsqueeze_100: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_99, -1);  unsqueeze_99 = None
        unsqueeze_101: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_12, -1);  rsqrt_12 = None
        unsqueeze_102: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_101, -1);  unsqueeze_101 = None
        sub_12: "f32[1, 32, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_12, unsqueeze_100);  convolution_12 = unsqueeze_100 = None
        mul_27: "f32[1, 32, 28, 28]" = torch.ops.aten.mul.Tensor(sub_12, unsqueeze_102);  sub_12 = unsqueeze_102 = None
        unsqueeze_103: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg64_1, -1);  arg64_1 = None
        unsqueeze_104: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_103, -1);  unsqueeze_103 = None
        mul_28: "f32[1, 32, 28, 28]" = torch.ops.aten.mul.Tensor(mul_27, unsqueeze_104);  mul_27 = unsqueeze_104 = None
        unsqueeze_105: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg65_1, -1);  arg65_1 = None
        unsqueeze_106: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_105, -1);  unsqueeze_105 = None
        add_28: "f32[1, 32, 28, 28]" = torch.ops.aten.add.Tensor(mul_28, unsqueeze_106);  mul_28 = unsqueeze_106 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_12: "f32[1, 32, 28, 28]" = torch.ops.aten.relu.default(add_28);  add_28 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_13: "f32[1, 96, 28, 28]" = torch.ops.aten.convolution.default(relu_12, arg66_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_12 = arg66_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_29: "f32[96]" = torch.ops.aten.add.Tensor(arg68_1, 0.001);  arg68_1 = None
        rsqrt_13: "f32[96]" = torch.ops.aten.rsqrt.default(add_29);  add_29 = None
        unsqueeze_107: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg67_1, -1);  arg67_1 = None
        unsqueeze_108: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_107, -1);  unsqueeze_107 = None
        unsqueeze_109: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_13, -1);  rsqrt_13 = None
        unsqueeze_110: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_109, -1);  unsqueeze_109 = None
        sub_13: "f32[1, 96, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_13, unsqueeze_108);  convolution_13 = unsqueeze_108 = None
        mul_29: "f32[1, 96, 28, 28]" = torch.ops.aten.mul.Tensor(sub_13, unsqueeze_110);  sub_13 = unsqueeze_110 = None
        unsqueeze_111: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg69_1, -1);  arg69_1 = None
        unsqueeze_112: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_111, -1);  unsqueeze_111 = None
        mul_30: "f32[1, 96, 28, 28]" = torch.ops.aten.mul.Tensor(mul_29, unsqueeze_112);  mul_29 = unsqueeze_112 = None
        unsqueeze_113: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg70_1, -1);  arg70_1 = None
        unsqueeze_114: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_113, -1);  unsqueeze_113 = None
        add_30: "f32[1, 96, 28, 28]" = torch.ops.aten.add.Tensor(mul_30, unsqueeze_114);  mul_30 = unsqueeze_114 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_13: "f32[1, 96, 28, 28]" = torch.ops.aten.relu.default(add_30);  add_30 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:221 in _forward, code: branch4 = self.branch4(x)
        _low_memory_max_pool_with_offsets_3 = torch.ops.prims._low_memory_max_pool_with_offsets.default(cat_1, [3, 3], [1, 1], [1, 1], [1, 1], True);  cat_1 = None
        getitem_6: "f32[1, 256, 28, 28]" = _low_memory_max_pool_with_offsets_3[0];  _low_memory_max_pool_with_offsets_3 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_14: "f32[1, 64, 28, 28]" = torch.ops.aten.convolution.default(getitem_6, arg71_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  getitem_6 = arg71_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_31: "f32[64]" = torch.ops.aten.add.Tensor(arg73_1, 0.001);  arg73_1 = None
        rsqrt_14: "f32[64]" = torch.ops.aten.rsqrt.default(add_31);  add_31 = None
        unsqueeze_115: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg72_1, -1);  arg72_1 = None
        unsqueeze_116: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_115, -1);  unsqueeze_115 = None
        unsqueeze_117: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_14, -1);  rsqrt_14 = None
        unsqueeze_118: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_117, -1);  unsqueeze_117 = None
        sub_14: "f32[1, 64, 28, 28]" = torch.ops.aten.sub.Tensor(convolution_14, unsqueeze_116);  convolution_14 = unsqueeze_116 = None
        mul_31: "f32[1, 64, 28, 28]" = torch.ops.aten.mul.Tensor(sub_14, unsqueeze_118);  sub_14 = unsqueeze_118 = None
        unsqueeze_119: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg74_1, -1);  arg74_1 = None
        unsqueeze_120: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_119, -1);  unsqueeze_119 = None
        mul_32: "f32[1, 64, 28, 28]" = torch.ops.aten.mul.Tensor(mul_31, unsqueeze_120);  mul_31 = unsqueeze_120 = None
        unsqueeze_121: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg75_1, -1);  arg75_1 = None
        unsqueeze_122: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_121, -1);  unsqueeze_121 = None
        add_32: "f32[1, 64, 28, 28]" = torch.ops.aten.add.Tensor(mul_32, unsqueeze_122);  mul_32 = unsqueeze_122 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_14: "f32[1, 64, 28, 28]" = torch.ops.aten.relu.default(add_32);  add_32 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:228 in forward, code: return torch.cat(outputs, 1)
        cat_2: "f32[1, 480, 28, 28]" = torch.ops.aten.cat.default([relu_9, relu_11, relu_13, relu_14], 1);  relu_9 = relu_11 = relu_13 = relu_14 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:127 in _forward, code: x = self.maxpool3(x)
        _low_memory_max_pool_with_offsets_4 = torch.ops.prims._low_memory_max_pool_with_offsets.default(cat_2, [3, 3], [2, 2], [0, 0], [1, 1], True);  cat_2 = None
        getitem_8: "f32[1, 480, 14, 14]" = _low_memory_max_pool_with_offsets_4[0];  _low_memory_max_pool_with_offsets_4 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_15: "f32[1, 192, 14, 14]" = torch.ops.aten.convolution.default(getitem_8, arg76_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg76_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_33: "f32[192]" = torch.ops.aten.add.Tensor(arg78_1, 0.001);  arg78_1 = None
        rsqrt_15: "f32[192]" = torch.ops.aten.rsqrt.default(add_33);  add_33 = None
        unsqueeze_123: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg77_1, -1);  arg77_1 = None
        unsqueeze_124: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_123, -1);  unsqueeze_123 = None
        unsqueeze_125: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_15, -1);  rsqrt_15 = None
        unsqueeze_126: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_125, -1);  unsqueeze_125 = None
        sub_15: "f32[1, 192, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_15, unsqueeze_124);  convolution_15 = unsqueeze_124 = None
        mul_33: "f32[1, 192, 14, 14]" = torch.ops.aten.mul.Tensor(sub_15, unsqueeze_126);  sub_15 = unsqueeze_126 = None
        unsqueeze_127: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg79_1, -1);  arg79_1 = None
        unsqueeze_128: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_127, -1);  unsqueeze_127 = None
        mul_34: "f32[1, 192, 14, 14]" = torch.ops.aten.mul.Tensor(mul_33, unsqueeze_128);  mul_33 = unsqueeze_128 = None
        unsqueeze_129: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg80_1, -1);  arg80_1 = None
        unsqueeze_130: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_129, -1);  unsqueeze_129 = None
        add_34: "f32[1, 192, 14, 14]" = torch.ops.aten.add.Tensor(mul_34, unsqueeze_130);  mul_34 = unsqueeze_130 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_15: "f32[1, 192, 14, 14]" = torch.ops.aten.relu.default(add_34);  add_34 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_16: "f32[1, 96, 14, 14]" = torch.ops.aten.convolution.default(getitem_8, arg81_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg81_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_35: "f32[96]" = torch.ops.aten.add.Tensor(arg83_1, 0.001);  arg83_1 = None
        rsqrt_16: "f32[96]" = torch.ops.aten.rsqrt.default(add_35);  add_35 = None
        unsqueeze_131: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg82_1, -1);  arg82_1 = None
        unsqueeze_132: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_131, -1);  unsqueeze_131 = None
        unsqueeze_133: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_16, -1);  rsqrt_16 = None
        unsqueeze_134: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_133, -1);  unsqueeze_133 = None
        sub_16: "f32[1, 96, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_16, unsqueeze_132);  convolution_16 = unsqueeze_132 = None
        mul_35: "f32[1, 96, 14, 14]" = torch.ops.aten.mul.Tensor(sub_16, unsqueeze_134);  sub_16 = unsqueeze_134 = None
        unsqueeze_135: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg84_1, -1);  arg84_1 = None
        unsqueeze_136: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_135, -1);  unsqueeze_135 = None
        mul_36: "f32[1, 96, 14, 14]" = torch.ops.aten.mul.Tensor(mul_35, unsqueeze_136);  mul_35 = unsqueeze_136 = None
        unsqueeze_137: "f32[96, 1]" = torch.ops.aten.unsqueeze.default(arg85_1, -1);  arg85_1 = None
        unsqueeze_138: "f32[96, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_137, -1);  unsqueeze_137 = None
        add_36: "f32[1, 96, 14, 14]" = torch.ops.aten.add.Tensor(mul_36, unsqueeze_138);  mul_36 = unsqueeze_138 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_16: "f32[1, 96, 14, 14]" = torch.ops.aten.relu.default(add_36);  add_36 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_17: "f32[1, 208, 14, 14]" = torch.ops.aten.convolution.default(relu_16, arg86_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_16 = arg86_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_37: "f32[208]" = torch.ops.aten.add.Tensor(arg88_1, 0.001);  arg88_1 = None
        rsqrt_17: "f32[208]" = torch.ops.aten.rsqrt.default(add_37);  add_37 = None
        unsqueeze_139: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg87_1, -1);  arg87_1 = None
        unsqueeze_140: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_139, -1);  unsqueeze_139 = None
        unsqueeze_141: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_17, -1);  rsqrt_17 = None
        unsqueeze_142: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_141, -1);  unsqueeze_141 = None
        sub_17: "f32[1, 208, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_17, unsqueeze_140);  convolution_17 = unsqueeze_140 = None
        mul_37: "f32[1, 208, 14, 14]" = torch.ops.aten.mul.Tensor(sub_17, unsqueeze_142);  sub_17 = unsqueeze_142 = None
        unsqueeze_143: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg89_1, -1);  arg89_1 = None
        unsqueeze_144: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_143, -1);  unsqueeze_143 = None
        mul_38: "f32[1, 208, 14, 14]" = torch.ops.aten.mul.Tensor(mul_37, unsqueeze_144);  mul_37 = unsqueeze_144 = None
        unsqueeze_145: "f32[208, 1]" = torch.ops.aten.unsqueeze.default(arg90_1, -1);  arg90_1 = None
        unsqueeze_146: "f32[208, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_145, -1);  unsqueeze_145 = None
        add_38: "f32[1, 208, 14, 14]" = torch.ops.aten.add.Tensor(mul_38, unsqueeze_146);  mul_38 = unsqueeze_146 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_17: "f32[1, 208, 14, 14]" = torch.ops.aten.relu.default(add_38);  add_38 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_18: "f32[1, 16, 14, 14]" = torch.ops.aten.convolution.default(getitem_8, arg91_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg91_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_39: "f32[16]" = torch.ops.aten.add.Tensor(arg93_1, 0.001);  arg93_1 = None
        rsqrt_18: "f32[16]" = torch.ops.aten.rsqrt.default(add_39);  add_39 = None
        unsqueeze_147: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg92_1, -1);  arg92_1 = None
        unsqueeze_148: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_147, -1);  unsqueeze_147 = None
        unsqueeze_149: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_18, -1);  rsqrt_18 = None
        unsqueeze_150: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_149, -1);  unsqueeze_149 = None
        sub_18: "f32[1, 16, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_18, unsqueeze_148);  convolution_18 = unsqueeze_148 = None
        mul_39: "f32[1, 16, 14, 14]" = torch.ops.aten.mul.Tensor(sub_18, unsqueeze_150);  sub_18 = unsqueeze_150 = None
        unsqueeze_151: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg94_1, -1);  arg94_1 = None
        unsqueeze_152: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_151, -1);  unsqueeze_151 = None
        mul_40: "f32[1, 16, 14, 14]" = torch.ops.aten.mul.Tensor(mul_39, unsqueeze_152);  mul_39 = unsqueeze_152 = None
        unsqueeze_153: "f32[16, 1]" = torch.ops.aten.unsqueeze.default(arg95_1, -1);  arg95_1 = None
        unsqueeze_154: "f32[16, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_153, -1);  unsqueeze_153 = None
        add_40: "f32[1, 16, 14, 14]" = torch.ops.aten.add.Tensor(mul_40, unsqueeze_154);  mul_40 = unsqueeze_154 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_18: "f32[1, 16, 14, 14]" = torch.ops.aten.relu.default(add_40);  add_40 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_19: "f32[1, 48, 14, 14]" = torch.ops.aten.convolution.default(relu_18, arg96_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_18 = arg96_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_41: "f32[48]" = torch.ops.aten.add.Tensor(arg98_1, 0.001);  arg98_1 = None
        rsqrt_19: "f32[48]" = torch.ops.aten.rsqrt.default(add_41);  add_41 = None
        unsqueeze_155: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg97_1, -1);  arg97_1 = None
        unsqueeze_156: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_155, -1);  unsqueeze_155 = None
        unsqueeze_157: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_19, -1);  rsqrt_19 = None
        unsqueeze_158: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_157, -1);  unsqueeze_157 = None
        sub_19: "f32[1, 48, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_19, unsqueeze_156);  convolution_19 = unsqueeze_156 = None
        mul_41: "f32[1, 48, 14, 14]" = torch.ops.aten.mul.Tensor(sub_19, unsqueeze_158);  sub_19 = unsqueeze_158 = None
        unsqueeze_159: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg99_1, -1);  arg99_1 = None
        unsqueeze_160: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_159, -1);  unsqueeze_159 = None
        mul_42: "f32[1, 48, 14, 14]" = torch.ops.aten.mul.Tensor(mul_41, unsqueeze_160);  mul_41 = unsqueeze_160 = None
        unsqueeze_161: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg100_1, -1);  arg100_1 = None
        unsqueeze_162: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_161, -1);  unsqueeze_161 = None
        add_42: "f32[1, 48, 14, 14]" = torch.ops.aten.add.Tensor(mul_42, unsqueeze_162);  mul_42 = unsqueeze_162 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_19: "f32[1, 48, 14, 14]" = torch.ops.aten.relu.default(add_42);  add_42 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:221 in _forward, code: branch4 = self.branch4(x)
        _low_memory_max_pool_with_offsets_5 = torch.ops.prims._low_memory_max_pool_with_offsets.default(getitem_8, [3, 3], [1, 1], [1, 1], [1, 1], True);  getitem_8 = None
        getitem_10: "f32[1, 480, 14, 14]" = _low_memory_max_pool_with_offsets_5[0];  _low_memory_max_pool_with_offsets_5 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_20: "f32[1, 64, 14, 14]" = torch.ops.aten.convolution.default(getitem_10, arg101_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  getitem_10 = arg101_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_43: "f32[64]" = torch.ops.aten.add.Tensor(arg103_1, 0.001);  arg103_1 = None
        rsqrt_20: "f32[64]" = torch.ops.aten.rsqrt.default(add_43);  add_43 = None
        unsqueeze_163: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg102_1, -1);  arg102_1 = None
        unsqueeze_164: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_163, -1);  unsqueeze_163 = None
        unsqueeze_165: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_20, -1);  rsqrt_20 = None
        unsqueeze_166: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_165, -1);  unsqueeze_165 = None
        sub_20: "f32[1, 64, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_20, unsqueeze_164);  convolution_20 = unsqueeze_164 = None
        mul_43: "f32[1, 64, 14, 14]" = torch.ops.aten.mul.Tensor(sub_20, unsqueeze_166);  sub_20 = unsqueeze_166 = None
        unsqueeze_167: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg104_1, -1);  arg104_1 = None
        unsqueeze_168: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_167, -1);  unsqueeze_167 = None
        mul_44: "f32[1, 64, 14, 14]" = torch.ops.aten.mul.Tensor(mul_43, unsqueeze_168);  mul_43 = unsqueeze_168 = None
        unsqueeze_169: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg105_1, -1);  arg105_1 = None
        unsqueeze_170: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_169, -1);  unsqueeze_169 = None
        add_44: "f32[1, 64, 14, 14]" = torch.ops.aten.add.Tensor(mul_44, unsqueeze_170);  mul_44 = unsqueeze_170 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_20: "f32[1, 64, 14, 14]" = torch.ops.aten.relu.default(add_44);  add_44 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:228 in forward, code: return torch.cat(outputs, 1)
        cat_3: "f32[1, 512, 14, 14]" = torch.ops.aten.cat.default([relu_15, relu_17, relu_19, relu_20], 1);  relu_15 = relu_17 = relu_19 = relu_20 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_21: "f32[1, 160, 14, 14]" = torch.ops.aten.convolution.default(cat_3, arg106_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg106_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_45: "f32[160]" = torch.ops.aten.add.Tensor(arg108_1, 0.001);  arg108_1 = None
        rsqrt_21: "f32[160]" = torch.ops.aten.rsqrt.default(add_45);  add_45 = None
        unsqueeze_171: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg107_1, -1);  arg107_1 = None
        unsqueeze_172: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_171, -1);  unsqueeze_171 = None
        unsqueeze_173: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_21, -1);  rsqrt_21 = None
        unsqueeze_174: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_173, -1);  unsqueeze_173 = None
        sub_21: "f32[1, 160, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_21, unsqueeze_172);  convolution_21 = unsqueeze_172 = None
        mul_45: "f32[1, 160, 14, 14]" = torch.ops.aten.mul.Tensor(sub_21, unsqueeze_174);  sub_21 = unsqueeze_174 = None
        unsqueeze_175: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg109_1, -1);  arg109_1 = None
        unsqueeze_176: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_175, -1);  unsqueeze_175 = None
        mul_46: "f32[1, 160, 14, 14]" = torch.ops.aten.mul.Tensor(mul_45, unsqueeze_176);  mul_45 = unsqueeze_176 = None
        unsqueeze_177: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg110_1, -1);  arg110_1 = None
        unsqueeze_178: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_177, -1);  unsqueeze_177 = None
        add_46: "f32[1, 160, 14, 14]" = torch.ops.aten.add.Tensor(mul_46, unsqueeze_178);  mul_46 = unsqueeze_178 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_21: "f32[1, 160, 14, 14]" = torch.ops.aten.relu.default(add_46);  add_46 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_22: "f32[1, 112, 14, 14]" = torch.ops.aten.convolution.default(cat_3, arg111_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg111_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_47: "f32[112]" = torch.ops.aten.add.Tensor(arg113_1, 0.001);  arg113_1 = None
        rsqrt_22: "f32[112]" = torch.ops.aten.rsqrt.default(add_47);  add_47 = None
        unsqueeze_179: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(arg112_1, -1);  arg112_1 = None
        unsqueeze_180: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_179, -1);  unsqueeze_179 = None
        unsqueeze_181: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_22, -1);  rsqrt_22 = None
        unsqueeze_182: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_181, -1);  unsqueeze_181 = None
        sub_22: "f32[1, 112, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_22, unsqueeze_180);  convolution_22 = unsqueeze_180 = None
        mul_47: "f32[1, 112, 14, 14]" = torch.ops.aten.mul.Tensor(sub_22, unsqueeze_182);  sub_22 = unsqueeze_182 = None
        unsqueeze_183: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(arg114_1, -1);  arg114_1 = None
        unsqueeze_184: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_183, -1);  unsqueeze_183 = None
        mul_48: "f32[1, 112, 14, 14]" = torch.ops.aten.mul.Tensor(mul_47, unsqueeze_184);  mul_47 = unsqueeze_184 = None
        unsqueeze_185: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(arg115_1, -1);  arg115_1 = None
        unsqueeze_186: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_185, -1);  unsqueeze_185 = None
        add_48: "f32[1, 112, 14, 14]" = torch.ops.aten.add.Tensor(mul_48, unsqueeze_186);  mul_48 = unsqueeze_186 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_22: "f32[1, 112, 14, 14]" = torch.ops.aten.relu.default(add_48);  add_48 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_23: "f32[1, 224, 14, 14]" = torch.ops.aten.convolution.default(relu_22, arg116_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_22 = arg116_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_49: "f32[224]" = torch.ops.aten.add.Tensor(arg118_1, 0.001);  arg118_1 = None
        rsqrt_23: "f32[224]" = torch.ops.aten.rsqrt.default(add_49);  add_49 = None
        unsqueeze_187: "f32[224, 1]" = torch.ops.aten.unsqueeze.default(arg117_1, -1);  arg117_1 = None
        unsqueeze_188: "f32[224, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_187, -1);  unsqueeze_187 = None
        unsqueeze_189: "f32[224, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_23, -1);  rsqrt_23 = None
        unsqueeze_190: "f32[224, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_189, -1);  unsqueeze_189 = None
        sub_23: "f32[1, 224, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_23, unsqueeze_188);  convolution_23 = unsqueeze_188 = None
        mul_49: "f32[1, 224, 14, 14]" = torch.ops.aten.mul.Tensor(sub_23, unsqueeze_190);  sub_23 = unsqueeze_190 = None
        unsqueeze_191: "f32[224, 1]" = torch.ops.aten.unsqueeze.default(arg119_1, -1);  arg119_1 = None
        unsqueeze_192: "f32[224, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_191, -1);  unsqueeze_191 = None
        mul_50: "f32[1, 224, 14, 14]" = torch.ops.aten.mul.Tensor(mul_49, unsqueeze_192);  mul_49 = unsqueeze_192 = None
        unsqueeze_193: "f32[224, 1]" = torch.ops.aten.unsqueeze.default(arg120_1, -1);  arg120_1 = None
        unsqueeze_194: "f32[224, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_193, -1);  unsqueeze_193 = None
        add_50: "f32[1, 224, 14, 14]" = torch.ops.aten.add.Tensor(mul_50, unsqueeze_194);  mul_50 = unsqueeze_194 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_23: "f32[1, 224, 14, 14]" = torch.ops.aten.relu.default(add_50);  add_50 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_24: "f32[1, 24, 14, 14]" = torch.ops.aten.convolution.default(cat_3, arg121_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg121_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_51: "f32[24]" = torch.ops.aten.add.Tensor(arg123_1, 0.001);  arg123_1 = None
        rsqrt_24: "f32[24]" = torch.ops.aten.rsqrt.default(add_51);  add_51 = None
        unsqueeze_195: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg122_1, -1);  arg122_1 = None
        unsqueeze_196: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_195, -1);  unsqueeze_195 = None
        unsqueeze_197: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_24, -1);  rsqrt_24 = None
        unsqueeze_198: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_197, -1);  unsqueeze_197 = None
        sub_24: "f32[1, 24, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_24, unsqueeze_196);  convolution_24 = unsqueeze_196 = None
        mul_51: "f32[1, 24, 14, 14]" = torch.ops.aten.mul.Tensor(sub_24, unsqueeze_198);  sub_24 = unsqueeze_198 = None
        unsqueeze_199: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg124_1, -1);  arg124_1 = None
        unsqueeze_200: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_199, -1);  unsqueeze_199 = None
        mul_52: "f32[1, 24, 14, 14]" = torch.ops.aten.mul.Tensor(mul_51, unsqueeze_200);  mul_51 = unsqueeze_200 = None
        unsqueeze_201: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg125_1, -1);  arg125_1 = None
        unsqueeze_202: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_201, -1);  unsqueeze_201 = None
        add_52: "f32[1, 24, 14, 14]" = torch.ops.aten.add.Tensor(mul_52, unsqueeze_202);  mul_52 = unsqueeze_202 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_24: "f32[1, 24, 14, 14]" = torch.ops.aten.relu.default(add_52);  add_52 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_25: "f32[1, 64, 14, 14]" = torch.ops.aten.convolution.default(relu_24, arg126_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_24 = arg126_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_53: "f32[64]" = torch.ops.aten.add.Tensor(arg128_1, 0.001);  arg128_1 = None
        rsqrt_25: "f32[64]" = torch.ops.aten.rsqrt.default(add_53);  add_53 = None
        unsqueeze_203: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg127_1, -1);  arg127_1 = None
        unsqueeze_204: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_203, -1);  unsqueeze_203 = None
        unsqueeze_205: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_25, -1);  rsqrt_25 = None
        unsqueeze_206: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_205, -1);  unsqueeze_205 = None
        sub_25: "f32[1, 64, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_25, unsqueeze_204);  convolution_25 = unsqueeze_204 = None
        mul_53: "f32[1, 64, 14, 14]" = torch.ops.aten.mul.Tensor(sub_25, unsqueeze_206);  sub_25 = unsqueeze_206 = None
        unsqueeze_207: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg129_1, -1);  arg129_1 = None
        unsqueeze_208: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_207, -1);  unsqueeze_207 = None
        mul_54: "f32[1, 64, 14, 14]" = torch.ops.aten.mul.Tensor(mul_53, unsqueeze_208);  mul_53 = unsqueeze_208 = None
        unsqueeze_209: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg130_1, -1);  arg130_1 = None
        unsqueeze_210: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_209, -1);  unsqueeze_209 = None
        add_54: "f32[1, 64, 14, 14]" = torch.ops.aten.add.Tensor(mul_54, unsqueeze_210);  mul_54 = unsqueeze_210 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_25: "f32[1, 64, 14, 14]" = torch.ops.aten.relu.default(add_54);  add_54 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:221 in _forward, code: branch4 = self.branch4(x)
        _low_memory_max_pool_with_offsets_6 = torch.ops.prims._low_memory_max_pool_with_offsets.default(cat_3, [3, 3], [1, 1], [1, 1], [1, 1], True);  cat_3 = None
        getitem_12: "f32[1, 512, 14, 14]" = _low_memory_max_pool_with_offsets_6[0];  _low_memory_max_pool_with_offsets_6 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_26: "f32[1, 64, 14, 14]" = torch.ops.aten.convolution.default(getitem_12, arg131_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  getitem_12 = arg131_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_55: "f32[64]" = torch.ops.aten.add.Tensor(arg133_1, 0.001);  arg133_1 = None
        rsqrt_26: "f32[64]" = torch.ops.aten.rsqrt.default(add_55);  add_55 = None
        unsqueeze_211: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg132_1, -1);  arg132_1 = None
        unsqueeze_212: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_211, -1);  unsqueeze_211 = None
        unsqueeze_213: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_26, -1);  rsqrt_26 = None
        unsqueeze_214: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_213, -1);  unsqueeze_213 = None
        sub_26: "f32[1, 64, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_26, unsqueeze_212);  convolution_26 = unsqueeze_212 = None
        mul_55: "f32[1, 64, 14, 14]" = torch.ops.aten.mul.Tensor(sub_26, unsqueeze_214);  sub_26 = unsqueeze_214 = None
        unsqueeze_215: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg134_1, -1);  arg134_1 = None
        unsqueeze_216: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_215, -1);  unsqueeze_215 = None
        mul_56: "f32[1, 64, 14, 14]" = torch.ops.aten.mul.Tensor(mul_55, unsqueeze_216);  mul_55 = unsqueeze_216 = None
        unsqueeze_217: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg135_1, -1);  arg135_1 = None
        unsqueeze_218: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_217, -1);  unsqueeze_217 = None
        add_56: "f32[1, 64, 14, 14]" = torch.ops.aten.add.Tensor(mul_56, unsqueeze_218);  mul_56 = unsqueeze_218 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_26: "f32[1, 64, 14, 14]" = torch.ops.aten.relu.default(add_56);  add_56 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:228 in forward, code: return torch.cat(outputs, 1)
        cat_4: "f32[1, 512, 14, 14]" = torch.ops.aten.cat.default([relu_21, relu_23, relu_25, relu_26], 1);  relu_21 = relu_23 = relu_25 = relu_26 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_27: "f32[1, 128, 14, 14]" = torch.ops.aten.convolution.default(cat_4, arg136_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg136_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_57: "f32[128]" = torch.ops.aten.add.Tensor(arg138_1, 0.001);  arg138_1 = None
        rsqrt_27: "f32[128]" = torch.ops.aten.rsqrt.default(add_57);  add_57 = None
        unsqueeze_219: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg137_1, -1);  arg137_1 = None
        unsqueeze_220: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_219, -1);  unsqueeze_219 = None
        unsqueeze_221: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_27, -1);  rsqrt_27 = None
        unsqueeze_222: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_221, -1);  unsqueeze_221 = None
        sub_27: "f32[1, 128, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_27, unsqueeze_220);  convolution_27 = unsqueeze_220 = None
        mul_57: "f32[1, 128, 14, 14]" = torch.ops.aten.mul.Tensor(sub_27, unsqueeze_222);  sub_27 = unsqueeze_222 = None
        unsqueeze_223: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg139_1, -1);  arg139_1 = None
        unsqueeze_224: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_223, -1);  unsqueeze_223 = None
        mul_58: "f32[1, 128, 14, 14]" = torch.ops.aten.mul.Tensor(mul_57, unsqueeze_224);  mul_57 = unsqueeze_224 = None
        unsqueeze_225: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg140_1, -1);  arg140_1 = None
        unsqueeze_226: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_225, -1);  unsqueeze_225 = None
        add_58: "f32[1, 128, 14, 14]" = torch.ops.aten.add.Tensor(mul_58, unsqueeze_226);  mul_58 = unsqueeze_226 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_27: "f32[1, 128, 14, 14]" = torch.ops.aten.relu.default(add_58);  add_58 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_28: "f32[1, 128, 14, 14]" = torch.ops.aten.convolution.default(cat_4, arg141_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg141_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_59: "f32[128]" = torch.ops.aten.add.Tensor(arg143_1, 0.001);  arg143_1 = None
        rsqrt_28: "f32[128]" = torch.ops.aten.rsqrt.default(add_59);  add_59 = None
        unsqueeze_227: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg142_1, -1);  arg142_1 = None
        unsqueeze_228: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_227, -1);  unsqueeze_227 = None
        unsqueeze_229: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_28, -1);  rsqrt_28 = None
        unsqueeze_230: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_229, -1);  unsqueeze_229 = None
        sub_28: "f32[1, 128, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_28, unsqueeze_228);  convolution_28 = unsqueeze_228 = None
        mul_59: "f32[1, 128, 14, 14]" = torch.ops.aten.mul.Tensor(sub_28, unsqueeze_230);  sub_28 = unsqueeze_230 = None
        unsqueeze_231: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg144_1, -1);  arg144_1 = None
        unsqueeze_232: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_231, -1);  unsqueeze_231 = None
        mul_60: "f32[1, 128, 14, 14]" = torch.ops.aten.mul.Tensor(mul_59, unsqueeze_232);  mul_59 = unsqueeze_232 = None
        unsqueeze_233: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg145_1, -1);  arg145_1 = None
        unsqueeze_234: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_233, -1);  unsqueeze_233 = None
        add_60: "f32[1, 128, 14, 14]" = torch.ops.aten.add.Tensor(mul_60, unsqueeze_234);  mul_60 = unsqueeze_234 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_28: "f32[1, 128, 14, 14]" = torch.ops.aten.relu.default(add_60);  add_60 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_29: "f32[1, 256, 14, 14]" = torch.ops.aten.convolution.default(relu_28, arg146_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_28 = arg146_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_61: "f32[256]" = torch.ops.aten.add.Tensor(arg148_1, 0.001);  arg148_1 = None
        rsqrt_29: "f32[256]" = torch.ops.aten.rsqrt.default(add_61);  add_61 = None
        unsqueeze_235: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg147_1, -1);  arg147_1 = None
        unsqueeze_236: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_235, -1);  unsqueeze_235 = None
        unsqueeze_237: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_29, -1);  rsqrt_29 = None
        unsqueeze_238: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_237, -1);  unsqueeze_237 = None
        sub_29: "f32[1, 256, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_29, unsqueeze_236);  convolution_29 = unsqueeze_236 = None
        mul_61: "f32[1, 256, 14, 14]" = torch.ops.aten.mul.Tensor(sub_29, unsqueeze_238);  sub_29 = unsqueeze_238 = None
        unsqueeze_239: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg149_1, -1);  arg149_1 = None
        unsqueeze_240: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_239, -1);  unsqueeze_239 = None
        mul_62: "f32[1, 256, 14, 14]" = torch.ops.aten.mul.Tensor(mul_61, unsqueeze_240);  mul_61 = unsqueeze_240 = None
        unsqueeze_241: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg150_1, -1);  arg150_1 = None
        unsqueeze_242: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_241, -1);  unsqueeze_241 = None
        add_62: "f32[1, 256, 14, 14]" = torch.ops.aten.add.Tensor(mul_62, unsqueeze_242);  mul_62 = unsqueeze_242 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_29: "f32[1, 256, 14, 14]" = torch.ops.aten.relu.default(add_62);  add_62 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_30: "f32[1, 24, 14, 14]" = torch.ops.aten.convolution.default(cat_4, arg151_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg151_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_63: "f32[24]" = torch.ops.aten.add.Tensor(arg153_1, 0.001);  arg153_1 = None
        rsqrt_30: "f32[24]" = torch.ops.aten.rsqrt.default(add_63);  add_63 = None
        unsqueeze_243: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg152_1, -1);  arg152_1 = None
        unsqueeze_244: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_243, -1);  unsqueeze_243 = None
        unsqueeze_245: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_30, -1);  rsqrt_30 = None
        unsqueeze_246: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_245, -1);  unsqueeze_245 = None
        sub_30: "f32[1, 24, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_30, unsqueeze_244);  convolution_30 = unsqueeze_244 = None
        mul_63: "f32[1, 24, 14, 14]" = torch.ops.aten.mul.Tensor(sub_30, unsqueeze_246);  sub_30 = unsqueeze_246 = None
        unsqueeze_247: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg154_1, -1);  arg154_1 = None
        unsqueeze_248: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_247, -1);  unsqueeze_247 = None
        mul_64: "f32[1, 24, 14, 14]" = torch.ops.aten.mul.Tensor(mul_63, unsqueeze_248);  mul_63 = unsqueeze_248 = None
        unsqueeze_249: "f32[24, 1]" = torch.ops.aten.unsqueeze.default(arg155_1, -1);  arg155_1 = None
        unsqueeze_250: "f32[24, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_249, -1);  unsqueeze_249 = None
        add_64: "f32[1, 24, 14, 14]" = torch.ops.aten.add.Tensor(mul_64, unsqueeze_250);  mul_64 = unsqueeze_250 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_30: "f32[1, 24, 14, 14]" = torch.ops.aten.relu.default(add_64);  add_64 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_31: "f32[1, 64, 14, 14]" = torch.ops.aten.convolution.default(relu_30, arg156_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_30 = arg156_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_65: "f32[64]" = torch.ops.aten.add.Tensor(arg158_1, 0.001);  arg158_1 = None
        rsqrt_31: "f32[64]" = torch.ops.aten.rsqrt.default(add_65);  add_65 = None
        unsqueeze_251: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg157_1, -1);  arg157_1 = None
        unsqueeze_252: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_251, -1);  unsqueeze_251 = None
        unsqueeze_253: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_31, -1);  rsqrt_31 = None
        unsqueeze_254: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_253, -1);  unsqueeze_253 = None
        sub_31: "f32[1, 64, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_31, unsqueeze_252);  convolution_31 = unsqueeze_252 = None
        mul_65: "f32[1, 64, 14, 14]" = torch.ops.aten.mul.Tensor(sub_31, unsqueeze_254);  sub_31 = unsqueeze_254 = None
        unsqueeze_255: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg159_1, -1);  arg159_1 = None
        unsqueeze_256: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_255, -1);  unsqueeze_255 = None
        mul_66: "f32[1, 64, 14, 14]" = torch.ops.aten.mul.Tensor(mul_65, unsqueeze_256);  mul_65 = unsqueeze_256 = None
        unsqueeze_257: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg160_1, -1);  arg160_1 = None
        unsqueeze_258: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_257, -1);  unsqueeze_257 = None
        add_66: "f32[1, 64, 14, 14]" = torch.ops.aten.add.Tensor(mul_66, unsqueeze_258);  mul_66 = unsqueeze_258 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_31: "f32[1, 64, 14, 14]" = torch.ops.aten.relu.default(add_66);  add_66 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:221 in _forward, code: branch4 = self.branch4(x)
        _low_memory_max_pool_with_offsets_7 = torch.ops.prims._low_memory_max_pool_with_offsets.default(cat_4, [3, 3], [1, 1], [1, 1], [1, 1], True);  cat_4 = None
        getitem_14: "f32[1, 512, 14, 14]" = _low_memory_max_pool_with_offsets_7[0];  _low_memory_max_pool_with_offsets_7 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_32: "f32[1, 64, 14, 14]" = torch.ops.aten.convolution.default(getitem_14, arg161_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  getitem_14 = arg161_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_67: "f32[64]" = torch.ops.aten.add.Tensor(arg163_1, 0.001);  arg163_1 = None
        rsqrt_32: "f32[64]" = torch.ops.aten.rsqrt.default(add_67);  add_67 = None
        unsqueeze_259: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg162_1, -1);  arg162_1 = None
        unsqueeze_260: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_259, -1);  unsqueeze_259 = None
        unsqueeze_261: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_32, -1);  rsqrt_32 = None
        unsqueeze_262: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_261, -1);  unsqueeze_261 = None
        sub_32: "f32[1, 64, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_32, unsqueeze_260);  convolution_32 = unsqueeze_260 = None
        mul_67: "f32[1, 64, 14, 14]" = torch.ops.aten.mul.Tensor(sub_32, unsqueeze_262);  sub_32 = unsqueeze_262 = None
        unsqueeze_263: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg164_1, -1);  arg164_1 = None
        unsqueeze_264: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_263, -1);  unsqueeze_263 = None
        mul_68: "f32[1, 64, 14, 14]" = torch.ops.aten.mul.Tensor(mul_67, unsqueeze_264);  mul_67 = unsqueeze_264 = None
        unsqueeze_265: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg165_1, -1);  arg165_1 = None
        unsqueeze_266: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_265, -1);  unsqueeze_265 = None
        add_68: "f32[1, 64, 14, 14]" = torch.ops.aten.add.Tensor(mul_68, unsqueeze_266);  mul_68 = unsqueeze_266 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_32: "f32[1, 64, 14, 14]" = torch.ops.aten.relu.default(add_68);  add_68 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:228 in forward, code: return torch.cat(outputs, 1)
        cat_5: "f32[1, 512, 14, 14]" = torch.ops.aten.cat.default([relu_27, relu_29, relu_31, relu_32], 1);  relu_27 = relu_29 = relu_31 = relu_32 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_33: "f32[1, 112, 14, 14]" = torch.ops.aten.convolution.default(cat_5, arg166_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg166_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_69: "f32[112]" = torch.ops.aten.add.Tensor(arg168_1, 0.001);  arg168_1 = None
        rsqrt_33: "f32[112]" = torch.ops.aten.rsqrt.default(add_69);  add_69 = None
        unsqueeze_267: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(arg167_1, -1);  arg167_1 = None
        unsqueeze_268: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_267, -1);  unsqueeze_267 = None
        unsqueeze_269: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_33, -1);  rsqrt_33 = None
        unsqueeze_270: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_269, -1);  unsqueeze_269 = None
        sub_33: "f32[1, 112, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_33, unsqueeze_268);  convolution_33 = unsqueeze_268 = None
        mul_69: "f32[1, 112, 14, 14]" = torch.ops.aten.mul.Tensor(sub_33, unsqueeze_270);  sub_33 = unsqueeze_270 = None
        unsqueeze_271: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(arg169_1, -1);  arg169_1 = None
        unsqueeze_272: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_271, -1);  unsqueeze_271 = None
        mul_70: "f32[1, 112, 14, 14]" = torch.ops.aten.mul.Tensor(mul_69, unsqueeze_272);  mul_69 = unsqueeze_272 = None
        unsqueeze_273: "f32[112, 1]" = torch.ops.aten.unsqueeze.default(arg170_1, -1);  arg170_1 = None
        unsqueeze_274: "f32[112, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_273, -1);  unsqueeze_273 = None
        add_70: "f32[1, 112, 14, 14]" = torch.ops.aten.add.Tensor(mul_70, unsqueeze_274);  mul_70 = unsqueeze_274 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_33: "f32[1, 112, 14, 14]" = torch.ops.aten.relu.default(add_70);  add_70 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_34: "f32[1, 144, 14, 14]" = torch.ops.aten.convolution.default(cat_5, arg171_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg171_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_71: "f32[144]" = torch.ops.aten.add.Tensor(arg173_1, 0.001);  arg173_1 = None
        rsqrt_34: "f32[144]" = torch.ops.aten.rsqrt.default(add_71);  add_71 = None
        unsqueeze_275: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(arg172_1, -1);  arg172_1 = None
        unsqueeze_276: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_275, -1);  unsqueeze_275 = None
        unsqueeze_277: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_34, -1);  rsqrt_34 = None
        unsqueeze_278: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_277, -1);  unsqueeze_277 = None
        sub_34: "f32[1, 144, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_34, unsqueeze_276);  convolution_34 = unsqueeze_276 = None
        mul_71: "f32[1, 144, 14, 14]" = torch.ops.aten.mul.Tensor(sub_34, unsqueeze_278);  sub_34 = unsqueeze_278 = None
        unsqueeze_279: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(arg174_1, -1);  arg174_1 = None
        unsqueeze_280: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_279, -1);  unsqueeze_279 = None
        mul_72: "f32[1, 144, 14, 14]" = torch.ops.aten.mul.Tensor(mul_71, unsqueeze_280);  mul_71 = unsqueeze_280 = None
        unsqueeze_281: "f32[144, 1]" = torch.ops.aten.unsqueeze.default(arg175_1, -1);  arg175_1 = None
        unsqueeze_282: "f32[144, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_281, -1);  unsqueeze_281 = None
        add_72: "f32[1, 144, 14, 14]" = torch.ops.aten.add.Tensor(mul_72, unsqueeze_282);  mul_72 = unsqueeze_282 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_34: "f32[1, 144, 14, 14]" = torch.ops.aten.relu.default(add_72);  add_72 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_35: "f32[1, 288, 14, 14]" = torch.ops.aten.convolution.default(relu_34, arg176_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_34 = arg176_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_73: "f32[288]" = torch.ops.aten.add.Tensor(arg178_1, 0.001);  arg178_1 = None
        rsqrt_35: "f32[288]" = torch.ops.aten.rsqrt.default(add_73);  add_73 = None
        unsqueeze_283: "f32[288, 1]" = torch.ops.aten.unsqueeze.default(arg177_1, -1);  arg177_1 = None
        unsqueeze_284: "f32[288, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_283, -1);  unsqueeze_283 = None
        unsqueeze_285: "f32[288, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_35, -1);  rsqrt_35 = None
        unsqueeze_286: "f32[288, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_285, -1);  unsqueeze_285 = None
        sub_35: "f32[1, 288, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_35, unsqueeze_284);  convolution_35 = unsqueeze_284 = None
        mul_73: "f32[1, 288, 14, 14]" = torch.ops.aten.mul.Tensor(sub_35, unsqueeze_286);  sub_35 = unsqueeze_286 = None
        unsqueeze_287: "f32[288, 1]" = torch.ops.aten.unsqueeze.default(arg179_1, -1);  arg179_1 = None
        unsqueeze_288: "f32[288, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_287, -1);  unsqueeze_287 = None
        mul_74: "f32[1, 288, 14, 14]" = torch.ops.aten.mul.Tensor(mul_73, unsqueeze_288);  mul_73 = unsqueeze_288 = None
        unsqueeze_289: "f32[288, 1]" = torch.ops.aten.unsqueeze.default(arg180_1, -1);  arg180_1 = None
        unsqueeze_290: "f32[288, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_289, -1);  unsqueeze_289 = None
        add_74: "f32[1, 288, 14, 14]" = torch.ops.aten.add.Tensor(mul_74, unsqueeze_290);  mul_74 = unsqueeze_290 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_35: "f32[1, 288, 14, 14]" = torch.ops.aten.relu.default(add_74);  add_74 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_36: "f32[1, 32, 14, 14]" = torch.ops.aten.convolution.default(cat_5, arg181_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg181_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_75: "f32[32]" = torch.ops.aten.add.Tensor(arg183_1, 0.001);  arg183_1 = None
        rsqrt_36: "f32[32]" = torch.ops.aten.rsqrt.default(add_75);  add_75 = None
        unsqueeze_291: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg182_1, -1);  arg182_1 = None
        unsqueeze_292: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_291, -1);  unsqueeze_291 = None
        unsqueeze_293: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_36, -1);  rsqrt_36 = None
        unsqueeze_294: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_293, -1);  unsqueeze_293 = None
        sub_36: "f32[1, 32, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_36, unsqueeze_292);  convolution_36 = unsqueeze_292 = None
        mul_75: "f32[1, 32, 14, 14]" = torch.ops.aten.mul.Tensor(sub_36, unsqueeze_294);  sub_36 = unsqueeze_294 = None
        unsqueeze_295: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg184_1, -1);  arg184_1 = None
        unsqueeze_296: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_295, -1);  unsqueeze_295 = None
        mul_76: "f32[1, 32, 14, 14]" = torch.ops.aten.mul.Tensor(mul_75, unsqueeze_296);  mul_75 = unsqueeze_296 = None
        unsqueeze_297: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg185_1, -1);  arg185_1 = None
        unsqueeze_298: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_297, -1);  unsqueeze_297 = None
        add_76: "f32[1, 32, 14, 14]" = torch.ops.aten.add.Tensor(mul_76, unsqueeze_298);  mul_76 = unsqueeze_298 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_36: "f32[1, 32, 14, 14]" = torch.ops.aten.relu.default(add_76);  add_76 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_37: "f32[1, 64, 14, 14]" = torch.ops.aten.convolution.default(relu_36, arg186_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_36 = arg186_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_77: "f32[64]" = torch.ops.aten.add.Tensor(arg188_1, 0.001);  arg188_1 = None
        rsqrt_37: "f32[64]" = torch.ops.aten.rsqrt.default(add_77);  add_77 = None
        unsqueeze_299: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg187_1, -1);  arg187_1 = None
        unsqueeze_300: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_299, -1);  unsqueeze_299 = None
        unsqueeze_301: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_37, -1);  rsqrt_37 = None
        unsqueeze_302: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_301, -1);  unsqueeze_301 = None
        sub_37: "f32[1, 64, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_37, unsqueeze_300);  convolution_37 = unsqueeze_300 = None
        mul_77: "f32[1, 64, 14, 14]" = torch.ops.aten.mul.Tensor(sub_37, unsqueeze_302);  sub_37 = unsqueeze_302 = None
        unsqueeze_303: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg189_1, -1);  arg189_1 = None
        unsqueeze_304: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_303, -1);  unsqueeze_303 = None
        mul_78: "f32[1, 64, 14, 14]" = torch.ops.aten.mul.Tensor(mul_77, unsqueeze_304);  mul_77 = unsqueeze_304 = None
        unsqueeze_305: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg190_1, -1);  arg190_1 = None
        unsqueeze_306: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_305, -1);  unsqueeze_305 = None
        add_78: "f32[1, 64, 14, 14]" = torch.ops.aten.add.Tensor(mul_78, unsqueeze_306);  mul_78 = unsqueeze_306 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_37: "f32[1, 64, 14, 14]" = torch.ops.aten.relu.default(add_78);  add_78 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:221 in _forward, code: branch4 = self.branch4(x)
        _low_memory_max_pool_with_offsets_8 = torch.ops.prims._low_memory_max_pool_with_offsets.default(cat_5, [3, 3], [1, 1], [1, 1], [1, 1], True);  cat_5 = None
        getitem_16: "f32[1, 512, 14, 14]" = _low_memory_max_pool_with_offsets_8[0];  _low_memory_max_pool_with_offsets_8 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_38: "f32[1, 64, 14, 14]" = torch.ops.aten.convolution.default(getitem_16, arg191_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  getitem_16 = arg191_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_79: "f32[64]" = torch.ops.aten.add.Tensor(arg193_1, 0.001);  arg193_1 = None
        rsqrt_38: "f32[64]" = torch.ops.aten.rsqrt.default(add_79);  add_79 = None
        unsqueeze_307: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg192_1, -1);  arg192_1 = None
        unsqueeze_308: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_307, -1);  unsqueeze_307 = None
        unsqueeze_309: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_38, -1);  rsqrt_38 = None
        unsqueeze_310: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_309, -1);  unsqueeze_309 = None
        sub_38: "f32[1, 64, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_38, unsqueeze_308);  convolution_38 = unsqueeze_308 = None
        mul_79: "f32[1, 64, 14, 14]" = torch.ops.aten.mul.Tensor(sub_38, unsqueeze_310);  sub_38 = unsqueeze_310 = None
        unsqueeze_311: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg194_1, -1);  arg194_1 = None
        unsqueeze_312: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_311, -1);  unsqueeze_311 = None
        mul_80: "f32[1, 64, 14, 14]" = torch.ops.aten.mul.Tensor(mul_79, unsqueeze_312);  mul_79 = unsqueeze_312 = None
        unsqueeze_313: "f32[64, 1]" = torch.ops.aten.unsqueeze.default(arg195_1, -1);  arg195_1 = None
        unsqueeze_314: "f32[64, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_313, -1);  unsqueeze_313 = None
        add_80: "f32[1, 64, 14, 14]" = torch.ops.aten.add.Tensor(mul_80, unsqueeze_314);  mul_80 = unsqueeze_314 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_38: "f32[1, 64, 14, 14]" = torch.ops.aten.relu.default(add_80);  add_80 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:228 in forward, code: return torch.cat(outputs, 1)
        cat_6: "f32[1, 528, 14, 14]" = torch.ops.aten.cat.default([relu_33, relu_35, relu_37, relu_38], 1);  relu_33 = relu_35 = relu_37 = relu_38 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_39: "f32[1, 256, 14, 14]" = torch.ops.aten.convolution.default(cat_6, arg196_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg196_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_81: "f32[256]" = torch.ops.aten.add.Tensor(arg198_1, 0.001);  arg198_1 = None
        rsqrt_39: "f32[256]" = torch.ops.aten.rsqrt.default(add_81);  add_81 = None
        unsqueeze_315: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg197_1, -1);  arg197_1 = None
        unsqueeze_316: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_315, -1);  unsqueeze_315 = None
        unsqueeze_317: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_39, -1);  rsqrt_39 = None
        unsqueeze_318: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_317, -1);  unsqueeze_317 = None
        sub_39: "f32[1, 256, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_39, unsqueeze_316);  convolution_39 = unsqueeze_316 = None
        mul_81: "f32[1, 256, 14, 14]" = torch.ops.aten.mul.Tensor(sub_39, unsqueeze_318);  sub_39 = unsqueeze_318 = None
        unsqueeze_319: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg199_1, -1);  arg199_1 = None
        unsqueeze_320: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_319, -1);  unsqueeze_319 = None
        mul_82: "f32[1, 256, 14, 14]" = torch.ops.aten.mul.Tensor(mul_81, unsqueeze_320);  mul_81 = unsqueeze_320 = None
        unsqueeze_321: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg200_1, -1);  arg200_1 = None
        unsqueeze_322: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_321, -1);  unsqueeze_321 = None
        add_82: "f32[1, 256, 14, 14]" = torch.ops.aten.add.Tensor(mul_82, unsqueeze_322);  mul_82 = unsqueeze_322 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_39: "f32[1, 256, 14, 14]" = torch.ops.aten.relu.default(add_82);  add_82 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_40: "f32[1, 160, 14, 14]" = torch.ops.aten.convolution.default(cat_6, arg201_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg201_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_83: "f32[160]" = torch.ops.aten.add.Tensor(arg203_1, 0.001);  arg203_1 = None
        rsqrt_40: "f32[160]" = torch.ops.aten.rsqrt.default(add_83);  add_83 = None
        unsqueeze_323: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg202_1, -1);  arg202_1 = None
        unsqueeze_324: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_323, -1);  unsqueeze_323 = None
        unsqueeze_325: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_40, -1);  rsqrt_40 = None
        unsqueeze_326: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_325, -1);  unsqueeze_325 = None
        sub_40: "f32[1, 160, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_40, unsqueeze_324);  convolution_40 = unsqueeze_324 = None
        mul_83: "f32[1, 160, 14, 14]" = torch.ops.aten.mul.Tensor(sub_40, unsqueeze_326);  sub_40 = unsqueeze_326 = None
        unsqueeze_327: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg204_1, -1);  arg204_1 = None
        unsqueeze_328: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_327, -1);  unsqueeze_327 = None
        mul_84: "f32[1, 160, 14, 14]" = torch.ops.aten.mul.Tensor(mul_83, unsqueeze_328);  mul_83 = unsqueeze_328 = None
        unsqueeze_329: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg205_1, -1);  arg205_1 = None
        unsqueeze_330: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_329, -1);  unsqueeze_329 = None
        add_84: "f32[1, 160, 14, 14]" = torch.ops.aten.add.Tensor(mul_84, unsqueeze_330);  mul_84 = unsqueeze_330 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_40: "f32[1, 160, 14, 14]" = torch.ops.aten.relu.default(add_84);  add_84 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_41: "f32[1, 320, 14, 14]" = torch.ops.aten.convolution.default(relu_40, arg206_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_40 = arg206_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_85: "f32[320]" = torch.ops.aten.add.Tensor(arg208_1, 0.001);  arg208_1 = None
        rsqrt_41: "f32[320]" = torch.ops.aten.rsqrt.default(add_85);  add_85 = None
        unsqueeze_331: "f32[320, 1]" = torch.ops.aten.unsqueeze.default(arg207_1, -1);  arg207_1 = None
        unsqueeze_332: "f32[320, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_331, -1);  unsqueeze_331 = None
        unsqueeze_333: "f32[320, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_41, -1);  rsqrt_41 = None
        unsqueeze_334: "f32[320, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_333, -1);  unsqueeze_333 = None
        sub_41: "f32[1, 320, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_41, unsqueeze_332);  convolution_41 = unsqueeze_332 = None
        mul_85: "f32[1, 320, 14, 14]" = torch.ops.aten.mul.Tensor(sub_41, unsqueeze_334);  sub_41 = unsqueeze_334 = None
        unsqueeze_335: "f32[320, 1]" = torch.ops.aten.unsqueeze.default(arg209_1, -1);  arg209_1 = None
        unsqueeze_336: "f32[320, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_335, -1);  unsqueeze_335 = None
        mul_86: "f32[1, 320, 14, 14]" = torch.ops.aten.mul.Tensor(mul_85, unsqueeze_336);  mul_85 = unsqueeze_336 = None
        unsqueeze_337: "f32[320, 1]" = torch.ops.aten.unsqueeze.default(arg210_1, -1);  arg210_1 = None
        unsqueeze_338: "f32[320, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_337, -1);  unsqueeze_337 = None
        add_86: "f32[1, 320, 14, 14]" = torch.ops.aten.add.Tensor(mul_86, unsqueeze_338);  mul_86 = unsqueeze_338 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_41: "f32[1, 320, 14, 14]" = torch.ops.aten.relu.default(add_86);  add_86 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_42: "f32[1, 32, 14, 14]" = torch.ops.aten.convolution.default(cat_6, arg211_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg211_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_87: "f32[32]" = torch.ops.aten.add.Tensor(arg213_1, 0.001);  arg213_1 = None
        rsqrt_42: "f32[32]" = torch.ops.aten.rsqrt.default(add_87);  add_87 = None
        unsqueeze_339: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg212_1, -1);  arg212_1 = None
        unsqueeze_340: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_339, -1);  unsqueeze_339 = None
        unsqueeze_341: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_42, -1);  rsqrt_42 = None
        unsqueeze_342: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_341, -1);  unsqueeze_341 = None
        sub_42: "f32[1, 32, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_42, unsqueeze_340);  convolution_42 = unsqueeze_340 = None
        mul_87: "f32[1, 32, 14, 14]" = torch.ops.aten.mul.Tensor(sub_42, unsqueeze_342);  sub_42 = unsqueeze_342 = None
        unsqueeze_343: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg214_1, -1);  arg214_1 = None
        unsqueeze_344: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_343, -1);  unsqueeze_343 = None
        mul_88: "f32[1, 32, 14, 14]" = torch.ops.aten.mul.Tensor(mul_87, unsqueeze_344);  mul_87 = unsqueeze_344 = None
        unsqueeze_345: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg215_1, -1);  arg215_1 = None
        unsqueeze_346: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_345, -1);  unsqueeze_345 = None
        add_88: "f32[1, 32, 14, 14]" = torch.ops.aten.add.Tensor(mul_88, unsqueeze_346);  mul_88 = unsqueeze_346 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_42: "f32[1, 32, 14, 14]" = torch.ops.aten.relu.default(add_88);  add_88 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_43: "f32[1, 128, 14, 14]" = torch.ops.aten.convolution.default(relu_42, arg216_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_42 = arg216_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_89: "f32[128]" = torch.ops.aten.add.Tensor(arg218_1, 0.001);  arg218_1 = None
        rsqrt_43: "f32[128]" = torch.ops.aten.rsqrt.default(add_89);  add_89 = None
        unsqueeze_347: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg217_1, -1);  arg217_1 = None
        unsqueeze_348: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_347, -1);  unsqueeze_347 = None
        unsqueeze_349: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_43, -1);  rsqrt_43 = None
        unsqueeze_350: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_349, -1);  unsqueeze_349 = None
        sub_43: "f32[1, 128, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_43, unsqueeze_348);  convolution_43 = unsqueeze_348 = None
        mul_89: "f32[1, 128, 14, 14]" = torch.ops.aten.mul.Tensor(sub_43, unsqueeze_350);  sub_43 = unsqueeze_350 = None
        unsqueeze_351: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg219_1, -1);  arg219_1 = None
        unsqueeze_352: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_351, -1);  unsqueeze_351 = None
        mul_90: "f32[1, 128, 14, 14]" = torch.ops.aten.mul.Tensor(mul_89, unsqueeze_352);  mul_89 = unsqueeze_352 = None
        unsqueeze_353: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg220_1, -1);  arg220_1 = None
        unsqueeze_354: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_353, -1);  unsqueeze_353 = None
        add_90: "f32[1, 128, 14, 14]" = torch.ops.aten.add.Tensor(mul_90, unsqueeze_354);  mul_90 = unsqueeze_354 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_43: "f32[1, 128, 14, 14]" = torch.ops.aten.relu.default(add_90);  add_90 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:221 in _forward, code: branch4 = self.branch4(x)
        _low_memory_max_pool_with_offsets_9 = torch.ops.prims._low_memory_max_pool_with_offsets.default(cat_6, [3, 3], [1, 1], [1, 1], [1, 1], True);  cat_6 = None
        getitem_18: "f32[1, 528, 14, 14]" = _low_memory_max_pool_with_offsets_9[0];  _low_memory_max_pool_with_offsets_9 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_44: "f32[1, 128, 14, 14]" = torch.ops.aten.convolution.default(getitem_18, arg221_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  getitem_18 = arg221_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_91: "f32[128]" = torch.ops.aten.add.Tensor(arg223_1, 0.001);  arg223_1 = None
        rsqrt_44: "f32[128]" = torch.ops.aten.rsqrt.default(add_91);  add_91 = None
        unsqueeze_355: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg222_1, -1);  arg222_1 = None
        unsqueeze_356: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_355, -1);  unsqueeze_355 = None
        unsqueeze_357: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_44, -1);  rsqrt_44 = None
        unsqueeze_358: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_357, -1);  unsqueeze_357 = None
        sub_44: "f32[1, 128, 14, 14]" = torch.ops.aten.sub.Tensor(convolution_44, unsqueeze_356);  convolution_44 = unsqueeze_356 = None
        mul_91: "f32[1, 128, 14, 14]" = torch.ops.aten.mul.Tensor(sub_44, unsqueeze_358);  sub_44 = unsqueeze_358 = None
        unsqueeze_359: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg224_1, -1);  arg224_1 = None
        unsqueeze_360: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_359, -1);  unsqueeze_359 = None
        mul_92: "f32[1, 128, 14, 14]" = torch.ops.aten.mul.Tensor(mul_91, unsqueeze_360);  mul_91 = unsqueeze_360 = None
        unsqueeze_361: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg225_1, -1);  arg225_1 = None
        unsqueeze_362: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_361, -1);  unsqueeze_361 = None
        add_92: "f32[1, 128, 14, 14]" = torch.ops.aten.add.Tensor(mul_92, unsqueeze_362);  mul_92 = unsqueeze_362 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_44: "f32[1, 128, 14, 14]" = torch.ops.aten.relu.default(add_92);  add_92 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:228 in forward, code: return torch.cat(outputs, 1)
        cat_7: "f32[1, 832, 14, 14]" = torch.ops.aten.cat.default([relu_39, relu_41, relu_43, relu_44], 1);  relu_39 = relu_41 = relu_43 = relu_44 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:149 in _forward, code: x = self.maxpool4(x)
        _low_memory_max_pool_with_offsets_10 = torch.ops.prims._low_memory_max_pool_with_offsets.default(cat_7, [2, 2], [2, 2], [0, 0], [1, 1], True);  cat_7 = None
        getitem_20: "f32[1, 832, 7, 7]" = _low_memory_max_pool_with_offsets_10[0];  _low_memory_max_pool_with_offsets_10 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_45: "f32[1, 256, 7, 7]" = torch.ops.aten.convolution.default(getitem_20, arg226_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg226_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_93: "f32[256]" = torch.ops.aten.add.Tensor(arg228_1, 0.001);  arg228_1 = None
        rsqrt_45: "f32[256]" = torch.ops.aten.rsqrt.default(add_93);  add_93 = None
        unsqueeze_363: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg227_1, -1);  arg227_1 = None
        unsqueeze_364: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_363, -1);  unsqueeze_363 = None
        unsqueeze_365: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_45, -1);  rsqrt_45 = None
        unsqueeze_366: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_365, -1);  unsqueeze_365 = None
        sub_45: "f32[1, 256, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_45, unsqueeze_364);  convolution_45 = unsqueeze_364 = None
        mul_93: "f32[1, 256, 7, 7]" = torch.ops.aten.mul.Tensor(sub_45, unsqueeze_366);  sub_45 = unsqueeze_366 = None
        unsqueeze_367: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg229_1, -1);  arg229_1 = None
        unsqueeze_368: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_367, -1);  unsqueeze_367 = None
        mul_94: "f32[1, 256, 7, 7]" = torch.ops.aten.mul.Tensor(mul_93, unsqueeze_368);  mul_93 = unsqueeze_368 = None
        unsqueeze_369: "f32[256, 1]" = torch.ops.aten.unsqueeze.default(arg230_1, -1);  arg230_1 = None
        unsqueeze_370: "f32[256, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_369, -1);  unsqueeze_369 = None
        add_94: "f32[1, 256, 7, 7]" = torch.ops.aten.add.Tensor(mul_94, unsqueeze_370);  mul_94 = unsqueeze_370 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_45: "f32[1, 256, 7, 7]" = torch.ops.aten.relu.default(add_94);  add_94 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_46: "f32[1, 160, 7, 7]" = torch.ops.aten.convolution.default(getitem_20, arg231_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg231_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_95: "f32[160]" = torch.ops.aten.add.Tensor(arg233_1, 0.001);  arg233_1 = None
        rsqrt_46: "f32[160]" = torch.ops.aten.rsqrt.default(add_95);  add_95 = None
        unsqueeze_371: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg232_1, -1);  arg232_1 = None
        unsqueeze_372: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_371, -1);  unsqueeze_371 = None
        unsqueeze_373: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_46, -1);  rsqrt_46 = None
        unsqueeze_374: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_373, -1);  unsqueeze_373 = None
        sub_46: "f32[1, 160, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_46, unsqueeze_372);  convolution_46 = unsqueeze_372 = None
        mul_95: "f32[1, 160, 7, 7]" = torch.ops.aten.mul.Tensor(sub_46, unsqueeze_374);  sub_46 = unsqueeze_374 = None
        unsqueeze_375: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg234_1, -1);  arg234_1 = None
        unsqueeze_376: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_375, -1);  unsqueeze_375 = None
        mul_96: "f32[1, 160, 7, 7]" = torch.ops.aten.mul.Tensor(mul_95, unsqueeze_376);  mul_95 = unsqueeze_376 = None
        unsqueeze_377: "f32[160, 1]" = torch.ops.aten.unsqueeze.default(arg235_1, -1);  arg235_1 = None
        unsqueeze_378: "f32[160, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_377, -1);  unsqueeze_377 = None
        add_96: "f32[1, 160, 7, 7]" = torch.ops.aten.add.Tensor(mul_96, unsqueeze_378);  mul_96 = unsqueeze_378 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_46: "f32[1, 160, 7, 7]" = torch.ops.aten.relu.default(add_96);  add_96 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_47: "f32[1, 320, 7, 7]" = torch.ops.aten.convolution.default(relu_46, arg236_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_46 = arg236_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_97: "f32[320]" = torch.ops.aten.add.Tensor(arg238_1, 0.001);  arg238_1 = None
        rsqrt_47: "f32[320]" = torch.ops.aten.rsqrt.default(add_97);  add_97 = None
        unsqueeze_379: "f32[320, 1]" = torch.ops.aten.unsqueeze.default(arg237_1, -1);  arg237_1 = None
        unsqueeze_380: "f32[320, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_379, -1);  unsqueeze_379 = None
        unsqueeze_381: "f32[320, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_47, -1);  rsqrt_47 = None
        unsqueeze_382: "f32[320, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_381, -1);  unsqueeze_381 = None
        sub_47: "f32[1, 320, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_47, unsqueeze_380);  convolution_47 = unsqueeze_380 = None
        mul_97: "f32[1, 320, 7, 7]" = torch.ops.aten.mul.Tensor(sub_47, unsqueeze_382);  sub_47 = unsqueeze_382 = None
        unsqueeze_383: "f32[320, 1]" = torch.ops.aten.unsqueeze.default(arg239_1, -1);  arg239_1 = None
        unsqueeze_384: "f32[320, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_383, -1);  unsqueeze_383 = None
        mul_98: "f32[1, 320, 7, 7]" = torch.ops.aten.mul.Tensor(mul_97, unsqueeze_384);  mul_97 = unsqueeze_384 = None
        unsqueeze_385: "f32[320, 1]" = torch.ops.aten.unsqueeze.default(arg240_1, -1);  arg240_1 = None
        unsqueeze_386: "f32[320, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_385, -1);  unsqueeze_385 = None
        add_98: "f32[1, 320, 7, 7]" = torch.ops.aten.add.Tensor(mul_98, unsqueeze_386);  mul_98 = unsqueeze_386 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_47: "f32[1, 320, 7, 7]" = torch.ops.aten.relu.default(add_98);  add_98 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_48: "f32[1, 32, 7, 7]" = torch.ops.aten.convolution.default(getitem_20, arg241_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg241_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_99: "f32[32]" = torch.ops.aten.add.Tensor(arg243_1, 0.001);  arg243_1 = None
        rsqrt_48: "f32[32]" = torch.ops.aten.rsqrt.default(add_99);  add_99 = None
        unsqueeze_387: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg242_1, -1);  arg242_1 = None
        unsqueeze_388: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_387, -1);  unsqueeze_387 = None
        unsqueeze_389: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_48, -1);  rsqrt_48 = None
        unsqueeze_390: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_389, -1);  unsqueeze_389 = None
        sub_48: "f32[1, 32, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_48, unsqueeze_388);  convolution_48 = unsqueeze_388 = None
        mul_99: "f32[1, 32, 7, 7]" = torch.ops.aten.mul.Tensor(sub_48, unsqueeze_390);  sub_48 = unsqueeze_390 = None
        unsqueeze_391: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg244_1, -1);  arg244_1 = None
        unsqueeze_392: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_391, -1);  unsqueeze_391 = None
        mul_100: "f32[1, 32, 7, 7]" = torch.ops.aten.mul.Tensor(mul_99, unsqueeze_392);  mul_99 = unsqueeze_392 = None
        unsqueeze_393: "f32[32, 1]" = torch.ops.aten.unsqueeze.default(arg245_1, -1);  arg245_1 = None
        unsqueeze_394: "f32[32, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_393, -1);  unsqueeze_393 = None
        add_100: "f32[1, 32, 7, 7]" = torch.ops.aten.add.Tensor(mul_100, unsqueeze_394);  mul_100 = unsqueeze_394 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_48: "f32[1, 32, 7, 7]" = torch.ops.aten.relu.default(add_100);  add_100 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_49: "f32[1, 128, 7, 7]" = torch.ops.aten.convolution.default(relu_48, arg246_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_48 = arg246_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_101: "f32[128]" = torch.ops.aten.add.Tensor(arg248_1, 0.001);  arg248_1 = None
        rsqrt_49: "f32[128]" = torch.ops.aten.rsqrt.default(add_101);  add_101 = None
        unsqueeze_395: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg247_1, -1);  arg247_1 = None
        unsqueeze_396: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_395, -1);  unsqueeze_395 = None
        unsqueeze_397: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_49, -1);  rsqrt_49 = None
        unsqueeze_398: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_397, -1);  unsqueeze_397 = None
        sub_49: "f32[1, 128, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_49, unsqueeze_396);  convolution_49 = unsqueeze_396 = None
        mul_101: "f32[1, 128, 7, 7]" = torch.ops.aten.mul.Tensor(sub_49, unsqueeze_398);  sub_49 = unsqueeze_398 = None
        unsqueeze_399: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg249_1, -1);  arg249_1 = None
        unsqueeze_400: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_399, -1);  unsqueeze_399 = None
        mul_102: "f32[1, 128, 7, 7]" = torch.ops.aten.mul.Tensor(mul_101, unsqueeze_400);  mul_101 = unsqueeze_400 = None
        unsqueeze_401: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg250_1, -1);  arg250_1 = None
        unsqueeze_402: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_401, -1);  unsqueeze_401 = None
        add_102: "f32[1, 128, 7, 7]" = torch.ops.aten.add.Tensor(mul_102, unsqueeze_402);  mul_102 = unsqueeze_402 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_49: "f32[1, 128, 7, 7]" = torch.ops.aten.relu.default(add_102);  add_102 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:221 in _forward, code: branch4 = self.branch4(x)
        _low_memory_max_pool_with_offsets_11 = torch.ops.prims._low_memory_max_pool_with_offsets.default(getitem_20, [3, 3], [1, 1], [1, 1], [1, 1], True);  getitem_20 = None
        getitem_22: "f32[1, 832, 7, 7]" = _low_memory_max_pool_with_offsets_11[0];  _low_memory_max_pool_with_offsets_11 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_50: "f32[1, 128, 7, 7]" = torch.ops.aten.convolution.default(getitem_22, arg251_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  getitem_22 = arg251_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_103: "f32[128]" = torch.ops.aten.add.Tensor(arg253_1, 0.001);  arg253_1 = None
        rsqrt_50: "f32[128]" = torch.ops.aten.rsqrt.default(add_103);  add_103 = None
        unsqueeze_403: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg252_1, -1);  arg252_1 = None
        unsqueeze_404: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_403, -1);  unsqueeze_403 = None
        unsqueeze_405: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_50, -1);  rsqrt_50 = None
        unsqueeze_406: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_405, -1);  unsqueeze_405 = None
        sub_50: "f32[1, 128, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_50, unsqueeze_404);  convolution_50 = unsqueeze_404 = None
        mul_103: "f32[1, 128, 7, 7]" = torch.ops.aten.mul.Tensor(sub_50, unsqueeze_406);  sub_50 = unsqueeze_406 = None
        unsqueeze_407: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg254_1, -1);  arg254_1 = None
        unsqueeze_408: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_407, -1);  unsqueeze_407 = None
        mul_104: "f32[1, 128, 7, 7]" = torch.ops.aten.mul.Tensor(mul_103, unsqueeze_408);  mul_103 = unsqueeze_408 = None
        unsqueeze_409: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg255_1, -1);  arg255_1 = None
        unsqueeze_410: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_409, -1);  unsqueeze_409 = None
        add_104: "f32[1, 128, 7, 7]" = torch.ops.aten.add.Tensor(mul_104, unsqueeze_410);  mul_104 = unsqueeze_410 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_50: "f32[1, 128, 7, 7]" = torch.ops.aten.relu.default(add_104);  add_104 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:228 in forward, code: return torch.cat(outputs, 1)
        cat_8: "f32[1, 832, 7, 7]" = torch.ops.aten.cat.default([relu_45, relu_47, relu_49, relu_50], 1);  relu_45 = relu_47 = relu_49 = relu_50 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_51: "f32[1, 384, 7, 7]" = torch.ops.aten.convolution.default(cat_8, arg256_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg256_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_105: "f32[384]" = torch.ops.aten.add.Tensor(arg258_1, 0.001);  arg258_1 = None
        rsqrt_51: "f32[384]" = torch.ops.aten.rsqrt.default(add_105);  add_105 = None
        unsqueeze_411: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg257_1, -1);  arg257_1 = None
        unsqueeze_412: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_411, -1);  unsqueeze_411 = None
        unsqueeze_413: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_51, -1);  rsqrt_51 = None
        unsqueeze_414: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_413, -1);  unsqueeze_413 = None
        sub_51: "f32[1, 384, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_51, unsqueeze_412);  convolution_51 = unsqueeze_412 = None
        mul_105: "f32[1, 384, 7, 7]" = torch.ops.aten.mul.Tensor(sub_51, unsqueeze_414);  sub_51 = unsqueeze_414 = None
        unsqueeze_415: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg259_1, -1);  arg259_1 = None
        unsqueeze_416: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_415, -1);  unsqueeze_415 = None
        mul_106: "f32[1, 384, 7, 7]" = torch.ops.aten.mul.Tensor(mul_105, unsqueeze_416);  mul_105 = unsqueeze_416 = None
        unsqueeze_417: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg260_1, -1);  arg260_1 = None
        unsqueeze_418: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_417, -1);  unsqueeze_417 = None
        add_106: "f32[1, 384, 7, 7]" = torch.ops.aten.add.Tensor(mul_106, unsqueeze_418);  mul_106 = unsqueeze_418 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_51: "f32[1, 384, 7, 7]" = torch.ops.aten.relu.default(add_106);  add_106 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_52: "f32[1, 192, 7, 7]" = torch.ops.aten.convolution.default(cat_8, arg261_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg261_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_107: "f32[192]" = torch.ops.aten.add.Tensor(arg263_1, 0.001);  arg263_1 = None
        rsqrt_52: "f32[192]" = torch.ops.aten.rsqrt.default(add_107);  add_107 = None
        unsqueeze_419: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg262_1, -1);  arg262_1 = None
        unsqueeze_420: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_419, -1);  unsqueeze_419 = None
        unsqueeze_421: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_52, -1);  rsqrt_52 = None
        unsqueeze_422: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_421, -1);  unsqueeze_421 = None
        sub_52: "f32[1, 192, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_52, unsqueeze_420);  convolution_52 = unsqueeze_420 = None
        mul_107: "f32[1, 192, 7, 7]" = torch.ops.aten.mul.Tensor(sub_52, unsqueeze_422);  sub_52 = unsqueeze_422 = None
        unsqueeze_423: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg264_1, -1);  arg264_1 = None
        unsqueeze_424: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_423, -1);  unsqueeze_423 = None
        mul_108: "f32[1, 192, 7, 7]" = torch.ops.aten.mul.Tensor(mul_107, unsqueeze_424);  mul_107 = unsqueeze_424 = None
        unsqueeze_425: "f32[192, 1]" = torch.ops.aten.unsqueeze.default(arg265_1, -1);  arg265_1 = None
        unsqueeze_426: "f32[192, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_425, -1);  unsqueeze_425 = None
        add_108: "f32[1, 192, 7, 7]" = torch.ops.aten.add.Tensor(mul_108, unsqueeze_426);  mul_108 = unsqueeze_426 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_52: "f32[1, 192, 7, 7]" = torch.ops.aten.relu.default(add_108);  add_108 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_53: "f32[1, 384, 7, 7]" = torch.ops.aten.convolution.default(relu_52, arg266_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_52 = arg266_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_109: "f32[384]" = torch.ops.aten.add.Tensor(arg268_1, 0.001);  arg268_1 = None
        rsqrt_53: "f32[384]" = torch.ops.aten.rsqrt.default(add_109);  add_109 = None
        unsqueeze_427: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg267_1, -1);  arg267_1 = None
        unsqueeze_428: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_427, -1);  unsqueeze_427 = None
        unsqueeze_429: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_53, -1);  rsqrt_53 = None
        unsqueeze_430: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_429, -1);  unsqueeze_429 = None
        sub_53: "f32[1, 384, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_53, unsqueeze_428);  convolution_53 = unsqueeze_428 = None
        mul_109: "f32[1, 384, 7, 7]" = torch.ops.aten.mul.Tensor(sub_53, unsqueeze_430);  sub_53 = unsqueeze_430 = None
        unsqueeze_431: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg269_1, -1);  arg269_1 = None
        unsqueeze_432: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_431, -1);  unsqueeze_431 = None
        mul_110: "f32[1, 384, 7, 7]" = torch.ops.aten.mul.Tensor(mul_109, unsqueeze_432);  mul_109 = unsqueeze_432 = None
        unsqueeze_433: "f32[384, 1]" = torch.ops.aten.unsqueeze.default(arg270_1, -1);  arg270_1 = None
        unsqueeze_434: "f32[384, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_433, -1);  unsqueeze_433 = None
        add_110: "f32[1, 384, 7, 7]" = torch.ops.aten.add.Tensor(mul_110, unsqueeze_434);  mul_110 = unsqueeze_434 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_53: "f32[1, 384, 7, 7]" = torch.ops.aten.relu.default(add_110);  add_110 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_54: "f32[1, 48, 7, 7]" = torch.ops.aten.convolution.default(cat_8, arg271_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg271_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_111: "f32[48]" = torch.ops.aten.add.Tensor(arg273_1, 0.001);  arg273_1 = None
        rsqrt_54: "f32[48]" = torch.ops.aten.rsqrt.default(add_111);  add_111 = None
        unsqueeze_435: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg272_1, -1);  arg272_1 = None
        unsqueeze_436: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_435, -1);  unsqueeze_435 = None
        unsqueeze_437: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_54, -1);  rsqrt_54 = None
        unsqueeze_438: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_437, -1);  unsqueeze_437 = None
        sub_54: "f32[1, 48, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_54, unsqueeze_436);  convolution_54 = unsqueeze_436 = None
        mul_111: "f32[1, 48, 7, 7]" = torch.ops.aten.mul.Tensor(sub_54, unsqueeze_438);  sub_54 = unsqueeze_438 = None
        unsqueeze_439: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg274_1, -1);  arg274_1 = None
        unsqueeze_440: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_439, -1);  unsqueeze_439 = None
        mul_112: "f32[1, 48, 7, 7]" = torch.ops.aten.mul.Tensor(mul_111, unsqueeze_440);  mul_111 = unsqueeze_440 = None
        unsqueeze_441: "f32[48, 1]" = torch.ops.aten.unsqueeze.default(arg275_1, -1);  arg275_1 = None
        unsqueeze_442: "f32[48, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_441, -1);  unsqueeze_441 = None
        add_112: "f32[1, 48, 7, 7]" = torch.ops.aten.add.Tensor(mul_112, unsqueeze_442);  mul_112 = unsqueeze_442 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_54: "f32[1, 48, 7, 7]" = torch.ops.aten.relu.default(add_112);  add_112 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_55: "f32[1, 128, 7, 7]" = torch.ops.aten.convolution.default(relu_54, arg276_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_54 = arg276_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_113: "f32[128]" = torch.ops.aten.add.Tensor(arg278_1, 0.001);  arg278_1 = None
        rsqrt_55: "f32[128]" = torch.ops.aten.rsqrt.default(add_113);  add_113 = None
        unsqueeze_443: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg277_1, -1);  arg277_1 = None
        unsqueeze_444: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_443, -1);  unsqueeze_443 = None
        unsqueeze_445: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_55, -1);  rsqrt_55 = None
        unsqueeze_446: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_445, -1);  unsqueeze_445 = None
        sub_55: "f32[1, 128, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_55, unsqueeze_444);  convolution_55 = unsqueeze_444 = None
        mul_113: "f32[1, 128, 7, 7]" = torch.ops.aten.mul.Tensor(sub_55, unsqueeze_446);  sub_55 = unsqueeze_446 = None
        unsqueeze_447: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg279_1, -1);  arg279_1 = None
        unsqueeze_448: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_447, -1);  unsqueeze_447 = None
        mul_114: "f32[1, 128, 7, 7]" = torch.ops.aten.mul.Tensor(mul_113, unsqueeze_448);  mul_113 = unsqueeze_448 = None
        unsqueeze_449: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg280_1, -1);  arg280_1 = None
        unsqueeze_450: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_449, -1);  unsqueeze_449 = None
        add_114: "f32[1, 128, 7, 7]" = torch.ops.aten.add.Tensor(mul_114, unsqueeze_450);  mul_114 = unsqueeze_450 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_55: "f32[1, 128, 7, 7]" = torch.ops.aten.relu.default(add_114);  add_114 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:221 in _forward, code: branch4 = self.branch4(x)
        _low_memory_max_pool_with_offsets_12 = torch.ops.prims._low_memory_max_pool_with_offsets.default(cat_8, [3, 3], [1, 1], [1, 1], [1, 1], True);  cat_8 = None
        getitem_24: "f32[1, 832, 7, 7]" = _low_memory_max_pool_with_offsets_12[0];  _low_memory_max_pool_with_offsets_12 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:273 in forward, code: x = self.conv(x)
        convolution_56: "f32[1, 128, 7, 7]" = torch.ops.aten.convolution.default(getitem_24, arg281_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  getitem_24 = arg281_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:274 in forward, code: x = self.bn(x)
        add_115: "f32[128]" = torch.ops.aten.add.Tensor(arg283_1, 0.001);  arg283_1 = None
        rsqrt_56: "f32[128]" = torch.ops.aten.rsqrt.default(add_115);  add_115 = None
        unsqueeze_451: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg282_1, -1);  arg282_1 = None
        unsqueeze_452: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_451, -1);  unsqueeze_451 = None
        unsqueeze_453: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(rsqrt_56, -1);  rsqrt_56 = None
        unsqueeze_454: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_453, -1);  unsqueeze_453 = None
        sub_56: "f32[1, 128, 7, 7]" = torch.ops.aten.sub.Tensor(convolution_56, unsqueeze_452);  convolution_56 = unsqueeze_452 = None
        mul_115: "f32[1, 128, 7, 7]" = torch.ops.aten.mul.Tensor(sub_56, unsqueeze_454);  sub_56 = unsqueeze_454 = None
        unsqueeze_455: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg284_1, -1);  arg284_1 = None
        unsqueeze_456: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_455, -1);  unsqueeze_455 = None
        mul_116: "f32[1, 128, 7, 7]" = torch.ops.aten.mul.Tensor(mul_115, unsqueeze_456);  mul_115 = unsqueeze_456 = None
        unsqueeze_457: "f32[128, 1]" = torch.ops.aten.unsqueeze.default(arg285_1, -1);  arg285_1 = None
        unsqueeze_458: "f32[128, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_457, -1);  unsqueeze_457 = None
        add_116: "f32[1, 128, 7, 7]" = torch.ops.aten.add.Tensor(mul_116, unsqueeze_458);  mul_116 = unsqueeze_458 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:275 in forward, code: return F.relu(x, inplace=True)
        relu_56: "f32[1, 128, 7, 7]" = torch.ops.aten.relu.default(add_116);  add_116 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:228 in forward, code: return torch.cat(outputs, 1)
        cat_9: "f32[1, 1024, 7, 7]" = torch.ops.aten.cat.default([relu_51, relu_53, relu_55, relu_56], 1);  relu_51 = relu_53 = relu_55 = relu_56 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:156 in _forward, code: x = self.avgpool(x)
        mean: "f32[1, 1024, 1, 1]" = torch.ops.aten.mean.dim(cat_9, [-1, -2], True);  cat_9 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:158 in _forward, code: x = torch.flatten(x, 1)
        view: "f32[1, 1024]" = torch.ops.aten.view.default(mean, [1, 1024]);  mean = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/googlenet.py:161 in _forward, code: x = self.fc(x)
        permute: "f32[1024, 1000]" = torch.ops.aten.permute.default(arg286_1, [1, 0]);  arg286_1 = None
        addmm: "f32[1, 1000]" = torch.ops.aten.addmm.default(arg287_1, view, permute);  arg287_1 = view = permute = None
        return (addmm,)

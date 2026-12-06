class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[64, 3, 3, 3]", arg1_1: "f32[64]", arg2_1: "f32[1, 3, 224, 224]", arg3_1: "f32[16, 64, 1, 1]", arg4_1: "f32[16]", arg5_1: "f32[64, 16, 1, 1]", arg6_1: "f32[64]", arg7_1: "f32[64, 16, 3, 3]", arg8_1: "f32[64]", arg9_1: "f32[16, 128, 1, 1]", arg10_1: "f32[16]", arg11_1: "f32[64, 16, 1, 1]", arg12_1: "f32[64]", arg13_1: "f32[64, 16, 3, 3]", arg14_1: "f32[64]", arg15_1: "f32[32, 128, 1, 1]", arg16_1: "f32[32]", arg17_1: "f32[128, 32, 1, 1]", arg18_1: "f32[128]", arg19_1: "f32[128, 32, 3, 3]", arg20_1: "f32[128]", arg21_1: "f32[32, 256, 1, 1]", arg22_1: "f32[32]", arg23_1: "f32[128, 32, 1, 1]", arg24_1: "f32[128]", arg25_1: "f32[128, 32, 3, 3]", arg26_1: "f32[128]", arg27_1: "f32[48, 256, 1, 1]", arg28_1: "f32[48]", arg29_1: "f32[192, 48, 1, 1]", arg30_1: "f32[192]", arg31_1: "f32[192, 48, 3, 3]", arg32_1: "f32[192]", arg33_1: "f32[48, 384, 1, 1]", arg34_1: "f32[48]", arg35_1: "f32[192, 48, 1, 1]", arg36_1: "f32[192]", arg37_1: "f32[192, 48, 3, 3]", arg38_1: "f32[192]", arg39_1: "f32[64, 384, 1, 1]", arg40_1: "f32[64]", arg41_1: "f32[256, 64, 1, 1]", arg42_1: "f32[256]", arg43_1: "f32[256, 64, 3, 3]", arg44_1: "f32[256]", arg45_1: "f32[64, 512, 1, 1]", arg46_1: "f32[64]", arg47_1: "f32[256, 64, 1, 1]", arg48_1: "f32[256]", arg49_1: "f32[256, 64, 3, 3]", arg50_1: "f32[256]", arg51_1: "f32[1000, 512, 1, 1]", arg52_1: "f32[1000]"):
        # File: /artifact/outputs/followup/fire/source/squeezenet.py:95 in forward, code: x = self.features(x)
        convolution: "f32[1, 64, 111, 111]" = torch.ops.aten.convolution.default(arg2_1, arg0_1, arg1_1, [2, 2], [0, 0], [1, 1], False, [0, 0], 1);  arg2_1 = arg0_1 = arg1_1 = None
        relu: "f32[1, 64, 111, 111]" = torch.ops.aten.relu.default(convolution);  convolution = None
        _low_memory_max_pool_with_offsets = torch.ops.prims._low_memory_max_pool_with_offsets.default(relu, [3, 3], [2, 2], [0, 0], [1, 1], True);  relu = None
        getitem: "f32[1, 64, 55, 55]" = _low_memory_max_pool_with_offsets[0];  _low_memory_max_pool_with_offsets = None

        # File: /artifact/outputs/followup/fire/fire.py:33 in moved, code: x=self.squeeze_activation(self.squeeze(x))
        convolution_1: "f32[1, 16, 55, 55]" = torch.ops.aten.convolution.default(getitem, arg3_1, arg4_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  getitem = arg3_1 = arg4_1 = None
        relu_1: "f32[1, 16, 55, 55]" = torch.ops.aten.relu.default(convolution_1);  convolution_1 = None

        # File: /artifact/outputs/followup/fire/fire.py:34 in moved, code: joined=torch.cat([self.expand1x1(x),self.expand3x3(x)],1)
        convolution_2: "f32[1, 64, 55, 55]" = torch.ops.aten.convolution.default(relu_1, arg5_1, arg6_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg5_1 = arg6_1 = None
        convolution_3: "f32[1, 64, 55, 55]" = torch.ops.aten.convolution.default(relu_1, arg7_1, arg8_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_1 = arg7_1 = arg8_1 = None
        cat: "f32[1, 128, 55, 55]" = torch.ops.aten.cat.default([convolution_2, convolution_3], 1);  convolution_2 = convolution_3 = None

        # File: /artifact/outputs/followup/fire/fire.py:35 in moved, code: return self.expand1x1_activation(joined)
        relu_2: "f32[1, 128, 55, 55]" = torch.ops.aten.relu.default(cat);  cat = None

        # File: /artifact/outputs/followup/fire/fire.py:33 in moved, code: x=self.squeeze_activation(self.squeeze(x))
        convolution_4: "f32[1, 16, 55, 55]" = torch.ops.aten.convolution.default(relu_2, arg9_1, arg10_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_2 = arg9_1 = arg10_1 = None
        relu_3: "f32[1, 16, 55, 55]" = torch.ops.aten.relu.default(convolution_4);  convolution_4 = None

        # File: /artifact/outputs/followup/fire/fire.py:34 in moved, code: joined=torch.cat([self.expand1x1(x),self.expand3x3(x)],1)
        convolution_5: "f32[1, 64, 55, 55]" = torch.ops.aten.convolution.default(relu_3, arg11_1, arg12_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg11_1 = arg12_1 = None
        convolution_6: "f32[1, 64, 55, 55]" = torch.ops.aten.convolution.default(relu_3, arg13_1, arg14_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_3 = arg13_1 = arg14_1 = None
        cat_1: "f32[1, 128, 55, 55]" = torch.ops.aten.cat.default([convolution_5, convolution_6], 1);  convolution_5 = convolution_6 = None

        # File: /artifact/outputs/followup/fire/fire.py:35 in moved, code: return self.expand1x1_activation(joined)
        relu_4: "f32[1, 128, 55, 55]" = torch.ops.aten.relu.default(cat_1);  cat_1 = None

        # File: /artifact/outputs/followup/fire/source/squeezenet.py:95 in forward, code: x = self.features(x)
        _low_memory_max_pool_with_offsets_1 = torch.ops.prims._low_memory_max_pool_with_offsets.default(relu_4, [3, 3], [2, 2], [0, 0], [1, 1], True);  relu_4 = None
        getitem_2: "f32[1, 128, 27, 27]" = _low_memory_max_pool_with_offsets_1[0];  _low_memory_max_pool_with_offsets_1 = None

        # File: /artifact/outputs/followup/fire/fire.py:33 in moved, code: x=self.squeeze_activation(self.squeeze(x))
        convolution_7: "f32[1, 32, 27, 27]" = torch.ops.aten.convolution.default(getitem_2, arg15_1, arg16_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  getitem_2 = arg15_1 = arg16_1 = None
        relu_5: "f32[1, 32, 27, 27]" = torch.ops.aten.relu.default(convolution_7);  convolution_7 = None

        # File: /artifact/outputs/followup/fire/fire.py:34 in moved, code: joined=torch.cat([self.expand1x1(x),self.expand3x3(x)],1)
        convolution_8: "f32[1, 128, 27, 27]" = torch.ops.aten.convolution.default(relu_5, arg17_1, arg18_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg17_1 = arg18_1 = None
        convolution_9: "f32[1, 128, 27, 27]" = torch.ops.aten.convolution.default(relu_5, arg19_1, arg20_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_5 = arg19_1 = arg20_1 = None
        cat_2: "f32[1, 256, 27, 27]" = torch.ops.aten.cat.default([convolution_8, convolution_9], 1);  convolution_8 = convolution_9 = None

        # File: /artifact/outputs/followup/fire/fire.py:35 in moved, code: return self.expand1x1_activation(joined)
        relu_6: "f32[1, 256, 27, 27]" = torch.ops.aten.relu.default(cat_2);  cat_2 = None

        # File: /artifact/outputs/followup/fire/fire.py:33 in moved, code: x=self.squeeze_activation(self.squeeze(x))
        convolution_10: "f32[1, 32, 27, 27]" = torch.ops.aten.convolution.default(relu_6, arg21_1, arg22_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_6 = arg21_1 = arg22_1 = None
        relu_7: "f32[1, 32, 27, 27]" = torch.ops.aten.relu.default(convolution_10);  convolution_10 = None

        # File: /artifact/outputs/followup/fire/fire.py:34 in moved, code: joined=torch.cat([self.expand1x1(x),self.expand3x3(x)],1)
        convolution_11: "f32[1, 128, 27, 27]" = torch.ops.aten.convolution.default(relu_7, arg23_1, arg24_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg23_1 = arg24_1 = None
        convolution_12: "f32[1, 128, 27, 27]" = torch.ops.aten.convolution.default(relu_7, arg25_1, arg26_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_7 = arg25_1 = arg26_1 = None
        cat_3: "f32[1, 256, 27, 27]" = torch.ops.aten.cat.default([convolution_11, convolution_12], 1);  convolution_11 = convolution_12 = None

        # File: /artifact/outputs/followup/fire/fire.py:35 in moved, code: return self.expand1x1_activation(joined)
        relu_8: "f32[1, 256, 27, 27]" = torch.ops.aten.relu.default(cat_3);  cat_3 = None

        # File: /artifact/outputs/followup/fire/source/squeezenet.py:95 in forward, code: x = self.features(x)
        _low_memory_max_pool_with_offsets_2 = torch.ops.prims._low_memory_max_pool_with_offsets.default(relu_8, [3, 3], [2, 2], [0, 0], [1, 1], True);  relu_8 = None
        getitem_4: "f32[1, 256, 13, 13]" = _low_memory_max_pool_with_offsets_2[0];  _low_memory_max_pool_with_offsets_2 = None

        # File: /artifact/outputs/followup/fire/fire.py:33 in moved, code: x=self.squeeze_activation(self.squeeze(x))
        convolution_13: "f32[1, 48, 13, 13]" = torch.ops.aten.convolution.default(getitem_4, arg27_1, arg28_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  getitem_4 = arg27_1 = arg28_1 = None
        relu_9: "f32[1, 48, 13, 13]" = torch.ops.aten.relu.default(convolution_13);  convolution_13 = None

        # File: /artifact/outputs/followup/fire/fire.py:34 in moved, code: joined=torch.cat([self.expand1x1(x),self.expand3x3(x)],1)
        convolution_14: "f32[1, 192, 13, 13]" = torch.ops.aten.convolution.default(relu_9, arg29_1, arg30_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg29_1 = arg30_1 = None
        convolution_15: "f32[1, 192, 13, 13]" = torch.ops.aten.convolution.default(relu_9, arg31_1, arg32_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_9 = arg31_1 = arg32_1 = None
        cat_4: "f32[1, 384, 13, 13]" = torch.ops.aten.cat.default([convolution_14, convolution_15], 1);  convolution_14 = convolution_15 = None

        # File: /artifact/outputs/followup/fire/fire.py:35 in moved, code: return self.expand1x1_activation(joined)
        relu_10: "f32[1, 384, 13, 13]" = torch.ops.aten.relu.default(cat_4);  cat_4 = None

        # File: /artifact/outputs/followup/fire/fire.py:33 in moved, code: x=self.squeeze_activation(self.squeeze(x))
        convolution_16: "f32[1, 48, 13, 13]" = torch.ops.aten.convolution.default(relu_10, arg33_1, arg34_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_10 = arg33_1 = arg34_1 = None
        relu_11: "f32[1, 48, 13, 13]" = torch.ops.aten.relu.default(convolution_16);  convolution_16 = None

        # File: /artifact/outputs/followup/fire/fire.py:34 in moved, code: joined=torch.cat([self.expand1x1(x),self.expand3x3(x)],1)
        convolution_17: "f32[1, 192, 13, 13]" = torch.ops.aten.convolution.default(relu_11, arg35_1, arg36_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg35_1 = arg36_1 = None
        convolution_18: "f32[1, 192, 13, 13]" = torch.ops.aten.convolution.default(relu_11, arg37_1, arg38_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_11 = arg37_1 = arg38_1 = None
        cat_5: "f32[1, 384, 13, 13]" = torch.ops.aten.cat.default([convolution_17, convolution_18], 1);  convolution_17 = convolution_18 = None

        # File: /artifact/outputs/followup/fire/fire.py:35 in moved, code: return self.expand1x1_activation(joined)
        relu_12: "f32[1, 384, 13, 13]" = torch.ops.aten.relu.default(cat_5);  cat_5 = None

        # File: /artifact/outputs/followup/fire/fire.py:33 in moved, code: x=self.squeeze_activation(self.squeeze(x))
        convolution_19: "f32[1, 64, 13, 13]" = torch.ops.aten.convolution.default(relu_12, arg39_1, arg40_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_12 = arg39_1 = arg40_1 = None
        relu_13: "f32[1, 64, 13, 13]" = torch.ops.aten.relu.default(convolution_19);  convolution_19 = None

        # File: /artifact/outputs/followup/fire/fire.py:34 in moved, code: joined=torch.cat([self.expand1x1(x),self.expand3x3(x)],1)
        convolution_20: "f32[1, 256, 13, 13]" = torch.ops.aten.convolution.default(relu_13, arg41_1, arg42_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg41_1 = arg42_1 = None
        convolution_21: "f32[1, 256, 13, 13]" = torch.ops.aten.convolution.default(relu_13, arg43_1, arg44_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_13 = arg43_1 = arg44_1 = None
        cat_6: "f32[1, 512, 13, 13]" = torch.ops.aten.cat.default([convolution_20, convolution_21], 1);  convolution_20 = convolution_21 = None

        # File: /artifact/outputs/followup/fire/fire.py:35 in moved, code: return self.expand1x1_activation(joined)
        relu_14: "f32[1, 512, 13, 13]" = torch.ops.aten.relu.default(cat_6);  cat_6 = None

        # File: /artifact/outputs/followup/fire/fire.py:33 in moved, code: x=self.squeeze_activation(self.squeeze(x))
        convolution_22: "f32[1, 64, 13, 13]" = torch.ops.aten.convolution.default(relu_14, arg45_1, arg46_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_14 = arg45_1 = arg46_1 = None
        relu_15: "f32[1, 64, 13, 13]" = torch.ops.aten.relu.default(convolution_22);  convolution_22 = None

        # File: /artifact/outputs/followup/fire/fire.py:34 in moved, code: joined=torch.cat([self.expand1x1(x),self.expand3x3(x)],1)
        convolution_23: "f32[1, 256, 13, 13]" = torch.ops.aten.convolution.default(relu_15, arg47_1, arg48_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  arg47_1 = arg48_1 = None
        convolution_24: "f32[1, 256, 13, 13]" = torch.ops.aten.convolution.default(relu_15, arg49_1, arg50_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 1);  relu_15 = arg49_1 = arg50_1 = None
        cat_7: "f32[1, 512, 13, 13]" = torch.ops.aten.cat.default([convolution_23, convolution_24], 1);  convolution_23 = convolution_24 = None

        # File: /artifact/outputs/followup/fire/fire.py:35 in moved, code: return self.expand1x1_activation(joined)
        relu_16: "f32[1, 512, 13, 13]" = torch.ops.aten.relu.default(cat_7);  cat_7 = None

        # File: /artifact/outputs/followup/fire/source/squeezenet.py:96 in forward, code: x = self.classifier(x)
        convolution_25: "f32[1, 1000, 13, 13]" = torch.ops.aten.convolution.default(relu_16, arg51_1, arg52_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  relu_16 = arg51_1 = arg52_1 = None
        relu_17: "f32[1, 1000, 13, 13]" = torch.ops.aten.relu.default(convolution_25);  convolution_25 = None
        mean: "f32[1, 1000, 1, 1]" = torch.ops.aten.mean.dim(relu_17, [-1, -2], True);  relu_17 = None

        # File: /artifact/outputs/followup/fire/source/squeezenet.py:97 in forward, code: return torch.flatten(x, 1)
        view: "f32[1, 1000]" = torch.ops.aten.reshape.default(mean, [1, 1000]);  mean = None
        return (view,)

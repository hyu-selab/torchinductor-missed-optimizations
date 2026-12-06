class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[40, 3, 4, 4]", arg1_1: "f32[40]", arg2_1: "f32[1, 3, 224, 224]", arg3_1: "f32[40]", arg4_1: "f32[40]", arg5_1: "f32[40, 1, 7, 7]", arg6_1: "f32[40]", arg7_1: "f32[40]", arg8_1: "f32[40]", arg9_1: "f32[160, 40, 1, 1]", arg10_1: "f32[160]", arg11_1: "f32[40, 160, 1, 1]", arg12_1: "f32[40]", arg13_1: "f32[40]", arg14_1: "f32[40, 1, 7, 7]", arg15_1: "f32[40]", arg16_1: "f32[40]", arg17_1: "f32[40]", arg18_1: "f32[160, 40, 1, 1]", arg19_1: "f32[160]", arg20_1: "f32[40, 160, 1, 1]", arg21_1: "f32[40]", arg22_1: "f32[40]", arg23_1: "f32[40]", arg24_1: "f32[40]", arg25_1: "f32[80, 40, 2, 2]", arg26_1: "f32[80]", arg27_1: "f32[80, 1, 7, 7]", arg28_1: "f32[80]", arg29_1: "f32[80]", arg30_1: "f32[80]", arg31_1: "f32[320, 80, 1, 1]", arg32_1: "f32[320]", arg33_1: "f32[80, 320, 1, 1]", arg34_1: "f32[80]", arg35_1: "f32[80]", arg36_1: "f32[80, 1, 7, 7]", arg37_1: "f32[80]", arg38_1: "f32[80]", arg39_1: "f32[80]", arg40_1: "f32[320, 80, 1, 1]", arg41_1: "f32[320]", arg42_1: "f32[80, 320, 1, 1]", arg43_1: "f32[80]", arg44_1: "f32[80]", arg45_1: "f32[80]", arg46_1: "f32[80]", arg47_1: "f32[160, 80, 2, 2]", arg48_1: "f32[160]", arg49_1: "f32[160, 1, 7, 7]", arg50_1: "f32[160]", arg51_1: "f32[160]", arg52_1: "f32[160]", arg53_1: "f32[640, 160, 1, 1]", arg54_1: "f32[640]", arg55_1: "f32[160, 640, 1, 1]", arg56_1: "f32[160]", arg57_1: "f32[160]", arg58_1: "f32[160, 1, 7, 7]", arg59_1: "f32[160]", arg60_1: "f32[160]", arg61_1: "f32[160]", arg62_1: "f32[640, 160, 1, 1]", arg63_1: "f32[640]", arg64_1: "f32[160, 640, 1, 1]", arg65_1: "f32[160]", arg66_1: "f32[160]", arg67_1: "f32[160, 1, 7, 7]", arg68_1: "f32[160]", arg69_1: "f32[160]", arg70_1: "f32[160]", arg71_1: "f32[640, 160, 1, 1]", arg72_1: "f32[640]", arg73_1: "f32[160, 640, 1, 1]", arg74_1: "f32[160]", arg75_1: "f32[160]", arg76_1: "f32[160, 1, 7, 7]", arg77_1: "f32[160]", arg78_1: "f32[160]", arg79_1: "f32[160]", arg80_1: "f32[640, 160, 1, 1]", arg81_1: "f32[640]", arg82_1: "f32[160, 640, 1, 1]", arg83_1: "f32[160]", arg84_1: "f32[160]", arg85_1: "f32[160, 1, 7, 7]", arg86_1: "f32[160]", arg87_1: "f32[160]", arg88_1: "f32[160]", arg89_1: "f32[640, 160, 1, 1]", arg90_1: "f32[640]", arg91_1: "f32[160, 640, 1, 1]", arg92_1: "f32[160]", arg93_1: "f32[160]", arg94_1: "f32[160, 1, 7, 7]", arg95_1: "f32[160]", arg96_1: "f32[160]", arg97_1: "f32[160]", arg98_1: "f32[640, 160, 1, 1]", arg99_1: "f32[640]", arg100_1: "f32[160, 640, 1, 1]", arg101_1: "f32[160]", arg102_1: "f32[160]", arg103_1: "f32[160]", arg104_1: "f32[160]", arg105_1: "f32[320, 160, 2, 2]", arg106_1: "f32[320]", arg107_1: "f32[320, 1, 7, 7]", arg108_1: "f32[320]", arg109_1: "f32[320]", arg110_1: "f32[320]", arg111_1: "f32[1280, 320, 1, 1]", arg112_1: "f32[1280]", arg113_1: "f32[320, 1280, 1, 1]", arg114_1: "f32[320]", arg115_1: "f32[320]", arg116_1: "f32[320, 1, 7, 7]", arg117_1: "f32[320]", arg118_1: "f32[320]", arg119_1: "f32[320]", arg120_1: "f32[1280, 320, 1, 1]", arg121_1: "f32[1280]", arg122_1: "f32[320, 1280, 1, 1]", arg123_1: "f32[320]", arg124_1: "f32[320]", arg125_1: "f32[320]", arg126_1: "f32[320]", arg127_1: "f32[1000, 320]", arg128_1: "f32[1000]"):
        # File: /workspace/work/survey/deps/timm/models/convnext.py:621 in forward_features, code: x = self.stem(x)
        convolution: "f32[1, 40, 56, 56]" = torch.ops.aten.convolution.default(arg2_1, arg0_1, arg1_1, [4, 4], [0, 0], [1, 1], False, [0, 0], 1);  arg2_1 = arg0_1 = arg1_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:128 in forward, code: x = x.permute(0, 2, 3, 1)
        permute: "f32[1, 56, 56, 40]" = torch.ops.aten.permute.default(convolution, [0, 2, 3, 1]);  convolution = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:132 in forward, code: x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        clone: "f32[1, 56, 56, 40]" = torch.ops.aten.clone.default(permute, memory_format = torch.contiguous_format);  permute = None
        var_mean = torch.ops.aten.var_mean.correction(clone, [3], correction = 0, keepdim = True)
        getitem: "f32[1, 56, 56, 1]" = var_mean[0]
        getitem_1: "f32[1, 56, 56, 1]" = var_mean[1];  var_mean = None
        sub: "f32[1, 56, 56, 40]" = torch.ops.aten.sub.Tensor(clone, getitem_1);  clone = getitem_1 = None
        add: "f32[1, 56, 56, 1]" = torch.ops.aten.add.Tensor(getitem, 1e-06);  getitem = None
        rsqrt: "f32[1, 56, 56, 1]" = torch.ops.aten.rsqrt.default(add);  add = None
        mul: "f32[1, 56, 56, 40]" = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = rsqrt = None
        mul_1: "f32[1, 56, 56, 40]" = torch.ops.aten.mul.Tensor(mul, arg3_1);  mul = arg3_1 = None
        add_1: "f32[1, 56, 56, 40]" = torch.ops.aten.add.Tensor(mul_1, arg4_1);  mul_1 = arg4_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:133 in forward, code: x = x.permute(0, 3, 1, 2)
        permute_1: "f32[1, 40, 56, 56]" = torch.ops.aten.permute.default(add_1, [0, 3, 1, 2]);  add_1 = None

        # File: /workspace/work/survey/deps/timm/models/convnext.py:206 in forward, code: x = self.conv_dw(x)
        convolution_1: "f32[1, 40, 56, 56]" = torch.ops.aten.convolution.default(permute_1, arg5_1, arg6_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 40);  arg5_1 = arg6_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:128 in forward, code: x = x.permute(0, 2, 3, 1)
        permute_2: "f32[1, 56, 56, 40]" = torch.ops.aten.permute.default(convolution_1, [0, 2, 3, 1]);  convolution_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:132 in forward, code: x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        var_mean_1 = torch.ops.aten.var_mean.correction(permute_2, [3], correction = 0, keepdim = True)
        getitem_2: "f32[1, 56, 56, 1]" = var_mean_1[0]
        getitem_3: "f32[1, 56, 56, 1]" = var_mean_1[1];  var_mean_1 = None
        sub_1: "f32[1, 56, 56, 40]" = torch.ops.aten.sub.Tensor(permute_2, getitem_3);  permute_2 = getitem_3 = None
        add_2: "f32[1, 56, 56, 1]" = torch.ops.aten.add.Tensor(getitem_2, 1e-06);  getitem_2 = None
        rsqrt_1: "f32[1, 56, 56, 1]" = torch.ops.aten.rsqrt.default(add_2);  add_2 = None
        mul_2: "f32[1, 56, 56, 40]" = torch.ops.aten.mul.Tensor(sub_1, rsqrt_1);  sub_1 = rsqrt_1 = None
        mul_3: "f32[1, 56, 56, 40]" = torch.ops.aten.mul.Tensor(mul_2, arg7_1);  mul_2 = arg7_1 = None
        add_3: "f32[1, 56, 56, 40]" = torch.ops.aten.add.Tensor(mul_3, arg8_1);  mul_3 = arg8_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:133 in forward, code: x = x.permute(0, 3, 1, 2)
        permute_3: "f32[1, 40, 56, 56]" = torch.ops.aten.permute.default(add_3, [0, 3, 1, 2]);  add_3 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        convolution_2: "f32[1, 160, 56, 56]" = torch.ops.aten.convolution.default(permute_3, arg9_1, arg10_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  permute_3 = arg9_1 = arg10_1 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_4: "f32[1, 160, 56, 56]" = torch.ops.aten.mul.Tensor(convolution_2, 0.5)
        mul_5: "f32[1, 160, 56, 56]" = torch.ops.aten.mul.Tensor(convolution_2, 0.7071067811865476);  convolution_2 = None
        erf: "f32[1, 160, 56, 56]" = torch.ops.aten.erf.default(mul_5);  mul_5 = None
        add_4: "f32[1, 160, 56, 56]" = torch.ops.aten.add.Tensor(erf, 1);  erf = None
        mul_6: "f32[1, 160, 56, 56]" = torch.ops.aten.mul.Tensor(mul_4, add_4);  mul_4 = add_4 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        convolution_3: "f32[1, 40, 56, 56]" = torch.ops.aten.convolution.default(mul_6, arg11_1, arg12_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_6 = arg11_1 = arg12_1 = None

        # File: /workspace/work/survey/deps/timm/models/convnext.py:216 in forward, code: x = x.mul(self.gamma.reshape(1, -1, 1, 1))
        view: "f32[1, 40, 1, 1]" = torch.ops.aten.reshape.default(arg13_1, [1, -1, 1, 1]);  arg13_1 = None
        mul_7: "f32[1, 40, 56, 56]" = torch.ops.aten.mul.Tensor(convolution_3, view);  convolution_3 = view = None

        # File: /workspace/work/survey/deps/timm/models/convnext.py:218 in forward, code: x = self.drop_path(x) + self.shortcut(shortcut)
        add_5: "f32[1, 40, 56, 56]" = torch.ops.aten.add.Tensor(mul_7, permute_1);  mul_7 = permute_1 = None

        # File: /workspace/work/survey/deps/timm/models/convnext.py:206 in forward, code: x = self.conv_dw(x)
        convolution_4: "f32[1, 40, 56, 56]" = torch.ops.aten.convolution.default(add_5, arg14_1, arg15_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 40);  arg14_1 = arg15_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:128 in forward, code: x = x.permute(0, 2, 3, 1)
        permute_4: "f32[1, 56, 56, 40]" = torch.ops.aten.permute.default(convolution_4, [0, 2, 3, 1]);  convolution_4 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:132 in forward, code: x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        var_mean_2 = torch.ops.aten.var_mean.correction(permute_4, [3], correction = 0, keepdim = True)
        getitem_4: "f32[1, 56, 56, 1]" = var_mean_2[0]
        getitem_5: "f32[1, 56, 56, 1]" = var_mean_2[1];  var_mean_2 = None
        sub_2: "f32[1, 56, 56, 40]" = torch.ops.aten.sub.Tensor(permute_4, getitem_5);  permute_4 = getitem_5 = None
        add_6: "f32[1, 56, 56, 1]" = torch.ops.aten.add.Tensor(getitem_4, 1e-06);  getitem_4 = None
        rsqrt_2: "f32[1, 56, 56, 1]" = torch.ops.aten.rsqrt.default(add_6);  add_6 = None
        mul_8: "f32[1, 56, 56, 40]" = torch.ops.aten.mul.Tensor(sub_2, rsqrt_2);  sub_2 = rsqrt_2 = None
        mul_9: "f32[1, 56, 56, 40]" = torch.ops.aten.mul.Tensor(mul_8, arg16_1);  mul_8 = arg16_1 = None
        add_7: "f32[1, 56, 56, 40]" = torch.ops.aten.add.Tensor(mul_9, arg17_1);  mul_9 = arg17_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:133 in forward, code: x = x.permute(0, 3, 1, 2)
        permute_5: "f32[1, 40, 56, 56]" = torch.ops.aten.permute.default(add_7, [0, 3, 1, 2]);  add_7 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        convolution_5: "f32[1, 160, 56, 56]" = torch.ops.aten.convolution.default(permute_5, arg18_1, arg19_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  permute_5 = arg18_1 = arg19_1 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_10: "f32[1, 160, 56, 56]" = torch.ops.aten.mul.Tensor(convolution_5, 0.5)
        mul_11: "f32[1, 160, 56, 56]" = torch.ops.aten.mul.Tensor(convolution_5, 0.7071067811865476);  convolution_5 = None
        erf_1: "f32[1, 160, 56, 56]" = torch.ops.aten.erf.default(mul_11);  mul_11 = None
        add_8: "f32[1, 160, 56, 56]" = torch.ops.aten.add.Tensor(erf_1, 1);  erf_1 = None
        mul_12: "f32[1, 160, 56, 56]" = torch.ops.aten.mul.Tensor(mul_10, add_8);  mul_10 = add_8 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        convolution_6: "f32[1, 40, 56, 56]" = torch.ops.aten.convolution.default(mul_12, arg20_1, arg21_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_12 = arg20_1 = arg21_1 = None

        # File: /workspace/work/survey/deps/timm/models/convnext.py:216 in forward, code: x = x.mul(self.gamma.reshape(1, -1, 1, 1))
        view_1: "f32[1, 40, 1, 1]" = torch.ops.aten.reshape.default(arg22_1, [1, -1, 1, 1]);  arg22_1 = None
        mul_13: "f32[1, 40, 56, 56]" = torch.ops.aten.mul.Tensor(convolution_6, view_1);  convolution_6 = view_1 = None

        # File: /workspace/work/survey/deps/timm/models/convnext.py:218 in forward, code: x = self.drop_path(x) + self.shortcut(shortcut)
        add_9: "f32[1, 40, 56, 56]" = torch.ops.aten.add.Tensor(mul_13, add_5);  mul_13 = add_5 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:128 in forward, code: x = x.permute(0, 2, 3, 1)
        permute_6: "f32[1, 56, 56, 40]" = torch.ops.aten.permute.default(add_9, [0, 2, 3, 1]);  add_9 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:132 in forward, code: x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        var_mean_3 = torch.ops.aten.var_mean.correction(permute_6, [3], correction = 0, keepdim = True)
        getitem_6: "f32[1, 56, 56, 1]" = var_mean_3[0]
        getitem_7: "f32[1, 56, 56, 1]" = var_mean_3[1];  var_mean_3 = None
        sub_3: "f32[1, 56, 56, 40]" = torch.ops.aten.sub.Tensor(permute_6, getitem_7);  permute_6 = getitem_7 = None
        add_10: "f32[1, 56, 56, 1]" = torch.ops.aten.add.Tensor(getitem_6, 1e-06);  getitem_6 = None
        rsqrt_3: "f32[1, 56, 56, 1]" = torch.ops.aten.rsqrt.default(add_10);  add_10 = None
        mul_14: "f32[1, 56, 56, 40]" = torch.ops.aten.mul.Tensor(sub_3, rsqrt_3);  sub_3 = rsqrt_3 = None
        mul_15: "f32[1, 56, 56, 40]" = torch.ops.aten.mul.Tensor(mul_14, arg23_1);  mul_14 = arg23_1 = None
        add_11: "f32[1, 56, 56, 40]" = torch.ops.aten.add.Tensor(mul_15, arg24_1);  mul_15 = arg24_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:133 in forward, code: x = x.permute(0, 3, 1, 2)
        permute_7: "f32[1, 40, 56, 56]" = torch.ops.aten.permute.default(add_11, [0, 3, 1, 2]);  add_11 = None

        # File: /workspace/work/survey/deps/timm/models/convnext.py:308 in forward, code: x = self.downsample(x)
        convolution_7: "f32[1, 80, 28, 28]" = torch.ops.aten.convolution.default(permute_7, arg25_1, arg26_1, [2, 2], [0, 0], [1, 1], False, [0, 0], 1);  permute_7 = arg25_1 = arg26_1 = None

        # File: /workspace/work/survey/deps/timm/models/convnext.py:206 in forward, code: x = self.conv_dw(x)
        convolution_8: "f32[1, 80, 28, 28]" = torch.ops.aten.convolution.default(convolution_7, arg27_1, arg28_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 80);  arg27_1 = arg28_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:128 in forward, code: x = x.permute(0, 2, 3, 1)
        permute_8: "f32[1, 28, 28, 80]" = torch.ops.aten.permute.default(convolution_8, [0, 2, 3, 1]);  convolution_8 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:132 in forward, code: x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        var_mean_4 = torch.ops.aten.var_mean.correction(permute_8, [3], correction = 0, keepdim = True)
        getitem_8: "f32[1, 28, 28, 1]" = var_mean_4[0]
        getitem_9: "f32[1, 28, 28, 1]" = var_mean_4[1];  var_mean_4 = None
        sub_4: "f32[1, 28, 28, 80]" = torch.ops.aten.sub.Tensor(permute_8, getitem_9);  permute_8 = getitem_9 = None
        add_12: "f32[1, 28, 28, 1]" = torch.ops.aten.add.Tensor(getitem_8, 1e-06);  getitem_8 = None
        rsqrt_4: "f32[1, 28, 28, 1]" = torch.ops.aten.rsqrt.default(add_12);  add_12 = None
        mul_16: "f32[1, 28, 28, 80]" = torch.ops.aten.mul.Tensor(sub_4, rsqrt_4);  sub_4 = rsqrt_4 = None
        mul_17: "f32[1, 28, 28, 80]" = torch.ops.aten.mul.Tensor(mul_16, arg29_1);  mul_16 = arg29_1 = None
        add_13: "f32[1, 28, 28, 80]" = torch.ops.aten.add.Tensor(mul_17, arg30_1);  mul_17 = arg30_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:133 in forward, code: x = x.permute(0, 3, 1, 2)
        permute_9: "f32[1, 80, 28, 28]" = torch.ops.aten.permute.default(add_13, [0, 3, 1, 2]);  add_13 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        convolution_9: "f32[1, 320, 28, 28]" = torch.ops.aten.convolution.default(permute_9, arg31_1, arg32_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  permute_9 = arg31_1 = arg32_1 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_18: "f32[1, 320, 28, 28]" = torch.ops.aten.mul.Tensor(convolution_9, 0.5)
        mul_19: "f32[1, 320, 28, 28]" = torch.ops.aten.mul.Tensor(convolution_9, 0.7071067811865476);  convolution_9 = None
        erf_2: "f32[1, 320, 28, 28]" = torch.ops.aten.erf.default(mul_19);  mul_19 = None
        add_14: "f32[1, 320, 28, 28]" = torch.ops.aten.add.Tensor(erf_2, 1);  erf_2 = None
        mul_20: "f32[1, 320, 28, 28]" = torch.ops.aten.mul.Tensor(mul_18, add_14);  mul_18 = add_14 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        convolution_10: "f32[1, 80, 28, 28]" = torch.ops.aten.convolution.default(mul_20, arg33_1, arg34_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_20 = arg33_1 = arg34_1 = None

        # File: /workspace/work/survey/deps/timm/models/convnext.py:216 in forward, code: x = x.mul(self.gamma.reshape(1, -1, 1, 1))
        view_2: "f32[1, 80, 1, 1]" = torch.ops.aten.reshape.default(arg35_1, [1, -1, 1, 1]);  arg35_1 = None
        mul_21: "f32[1, 80, 28, 28]" = torch.ops.aten.mul.Tensor(convolution_10, view_2);  convolution_10 = view_2 = None

        # File: /workspace/work/survey/deps/timm/models/convnext.py:218 in forward, code: x = self.drop_path(x) + self.shortcut(shortcut)
        add_15: "f32[1, 80, 28, 28]" = torch.ops.aten.add.Tensor(mul_21, convolution_7);  mul_21 = convolution_7 = None

        # File: /workspace/work/survey/deps/timm/models/convnext.py:206 in forward, code: x = self.conv_dw(x)
        convolution_11: "f32[1, 80, 28, 28]" = torch.ops.aten.convolution.default(add_15, arg36_1, arg37_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 80);  arg36_1 = arg37_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:128 in forward, code: x = x.permute(0, 2, 3, 1)
        permute_10: "f32[1, 28, 28, 80]" = torch.ops.aten.permute.default(convolution_11, [0, 2, 3, 1]);  convolution_11 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:132 in forward, code: x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        var_mean_5 = torch.ops.aten.var_mean.correction(permute_10, [3], correction = 0, keepdim = True)
        getitem_10: "f32[1, 28, 28, 1]" = var_mean_5[0]
        getitem_11: "f32[1, 28, 28, 1]" = var_mean_5[1];  var_mean_5 = None
        sub_5: "f32[1, 28, 28, 80]" = torch.ops.aten.sub.Tensor(permute_10, getitem_11);  permute_10 = getitem_11 = None
        add_16: "f32[1, 28, 28, 1]" = torch.ops.aten.add.Tensor(getitem_10, 1e-06);  getitem_10 = None
        rsqrt_5: "f32[1, 28, 28, 1]" = torch.ops.aten.rsqrt.default(add_16);  add_16 = None
        mul_22: "f32[1, 28, 28, 80]" = torch.ops.aten.mul.Tensor(sub_5, rsqrt_5);  sub_5 = rsqrt_5 = None
        mul_23: "f32[1, 28, 28, 80]" = torch.ops.aten.mul.Tensor(mul_22, arg38_1);  mul_22 = arg38_1 = None
        add_17: "f32[1, 28, 28, 80]" = torch.ops.aten.add.Tensor(mul_23, arg39_1);  mul_23 = arg39_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:133 in forward, code: x = x.permute(0, 3, 1, 2)
        permute_11: "f32[1, 80, 28, 28]" = torch.ops.aten.permute.default(add_17, [0, 3, 1, 2]);  add_17 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        convolution_12: "f32[1, 320, 28, 28]" = torch.ops.aten.convolution.default(permute_11, arg40_1, arg41_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  permute_11 = arg40_1 = arg41_1 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_24: "f32[1, 320, 28, 28]" = torch.ops.aten.mul.Tensor(convolution_12, 0.5)
        mul_25: "f32[1, 320, 28, 28]" = torch.ops.aten.mul.Tensor(convolution_12, 0.7071067811865476);  convolution_12 = None
        erf_3: "f32[1, 320, 28, 28]" = torch.ops.aten.erf.default(mul_25);  mul_25 = None
        add_18: "f32[1, 320, 28, 28]" = torch.ops.aten.add.Tensor(erf_3, 1);  erf_3 = None
        mul_26: "f32[1, 320, 28, 28]" = torch.ops.aten.mul.Tensor(mul_24, add_18);  mul_24 = add_18 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        convolution_13: "f32[1, 80, 28, 28]" = torch.ops.aten.convolution.default(mul_26, arg42_1, arg43_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_26 = arg42_1 = arg43_1 = None

        # File: /workspace/work/survey/deps/timm/models/convnext.py:216 in forward, code: x = x.mul(self.gamma.reshape(1, -1, 1, 1))
        view_3: "f32[1, 80, 1, 1]" = torch.ops.aten.reshape.default(arg44_1, [1, -1, 1, 1]);  arg44_1 = None
        mul_27: "f32[1, 80, 28, 28]" = torch.ops.aten.mul.Tensor(convolution_13, view_3);  convolution_13 = view_3 = None

        # File: /workspace/work/survey/deps/timm/models/convnext.py:218 in forward, code: x = self.drop_path(x) + self.shortcut(shortcut)
        add_19: "f32[1, 80, 28, 28]" = torch.ops.aten.add.Tensor(mul_27, add_15);  mul_27 = add_15 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:128 in forward, code: x = x.permute(0, 2, 3, 1)
        permute_12: "f32[1, 28, 28, 80]" = torch.ops.aten.permute.default(add_19, [0, 2, 3, 1]);  add_19 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:132 in forward, code: x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        var_mean_6 = torch.ops.aten.var_mean.correction(permute_12, [3], correction = 0, keepdim = True)
        getitem_12: "f32[1, 28, 28, 1]" = var_mean_6[0]
        getitem_13: "f32[1, 28, 28, 1]" = var_mean_6[1];  var_mean_6 = None
        sub_6: "f32[1, 28, 28, 80]" = torch.ops.aten.sub.Tensor(permute_12, getitem_13);  permute_12 = getitem_13 = None
        add_20: "f32[1, 28, 28, 1]" = torch.ops.aten.add.Tensor(getitem_12, 1e-06);  getitem_12 = None
        rsqrt_6: "f32[1, 28, 28, 1]" = torch.ops.aten.rsqrt.default(add_20);  add_20 = None
        mul_28: "f32[1, 28, 28, 80]" = torch.ops.aten.mul.Tensor(sub_6, rsqrt_6);  sub_6 = rsqrt_6 = None
        mul_29: "f32[1, 28, 28, 80]" = torch.ops.aten.mul.Tensor(mul_28, arg45_1);  mul_28 = arg45_1 = None
        add_21: "f32[1, 28, 28, 80]" = torch.ops.aten.add.Tensor(mul_29, arg46_1);  mul_29 = arg46_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:133 in forward, code: x = x.permute(0, 3, 1, 2)
        permute_13: "f32[1, 80, 28, 28]" = torch.ops.aten.permute.default(add_21, [0, 3, 1, 2]);  add_21 = None

        # File: /workspace/work/survey/deps/timm/models/convnext.py:308 in forward, code: x = self.downsample(x)
        convolution_14: "f32[1, 160, 14, 14]" = torch.ops.aten.convolution.default(permute_13, arg47_1, arg48_1, [2, 2], [0, 0], [1, 1], False, [0, 0], 1);  permute_13 = arg47_1 = arg48_1 = None

        # File: /workspace/work/survey/deps/timm/models/convnext.py:206 in forward, code: x = self.conv_dw(x)
        convolution_15: "f32[1, 160, 14, 14]" = torch.ops.aten.convolution.default(convolution_14, arg49_1, arg50_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 160);  arg49_1 = arg50_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:128 in forward, code: x = x.permute(0, 2, 3, 1)
        permute_14: "f32[1, 14, 14, 160]" = torch.ops.aten.permute.default(convolution_15, [0, 2, 3, 1]);  convolution_15 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:132 in forward, code: x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        var_mean_7 = torch.ops.aten.var_mean.correction(permute_14, [3], correction = 0, keepdim = True)
        getitem_14: "f32[1, 14, 14, 1]" = var_mean_7[0]
        getitem_15: "f32[1, 14, 14, 1]" = var_mean_7[1];  var_mean_7 = None
        sub_7: "f32[1, 14, 14, 160]" = torch.ops.aten.sub.Tensor(permute_14, getitem_15);  permute_14 = getitem_15 = None
        add_22: "f32[1, 14, 14, 1]" = torch.ops.aten.add.Tensor(getitem_14, 1e-06);  getitem_14 = None
        rsqrt_7: "f32[1, 14, 14, 1]" = torch.ops.aten.rsqrt.default(add_22);  add_22 = None
        mul_30: "f32[1, 14, 14, 160]" = torch.ops.aten.mul.Tensor(sub_7, rsqrt_7);  sub_7 = rsqrt_7 = None
        mul_31: "f32[1, 14, 14, 160]" = torch.ops.aten.mul.Tensor(mul_30, arg51_1);  mul_30 = arg51_1 = None
        add_23: "f32[1, 14, 14, 160]" = torch.ops.aten.add.Tensor(mul_31, arg52_1);  mul_31 = arg52_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:133 in forward, code: x = x.permute(0, 3, 1, 2)
        permute_15: "f32[1, 160, 14, 14]" = torch.ops.aten.permute.default(add_23, [0, 3, 1, 2]);  add_23 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        convolution_16: "f32[1, 640, 14, 14]" = torch.ops.aten.convolution.default(permute_15, arg53_1, arg54_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  permute_15 = arg53_1 = arg54_1 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_32: "f32[1, 640, 14, 14]" = torch.ops.aten.mul.Tensor(convolution_16, 0.5)
        mul_33: "f32[1, 640, 14, 14]" = torch.ops.aten.mul.Tensor(convolution_16, 0.7071067811865476);  convolution_16 = None
        erf_4: "f32[1, 640, 14, 14]" = torch.ops.aten.erf.default(mul_33);  mul_33 = None
        add_24: "f32[1, 640, 14, 14]" = torch.ops.aten.add.Tensor(erf_4, 1);  erf_4 = None
        mul_34: "f32[1, 640, 14, 14]" = torch.ops.aten.mul.Tensor(mul_32, add_24);  mul_32 = add_24 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        convolution_17: "f32[1, 160, 14, 14]" = torch.ops.aten.convolution.default(mul_34, arg55_1, arg56_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_34 = arg55_1 = arg56_1 = None

        # File: /workspace/work/survey/deps/timm/models/convnext.py:216 in forward, code: x = x.mul(self.gamma.reshape(1, -1, 1, 1))
        view_4: "f32[1, 160, 1, 1]" = torch.ops.aten.reshape.default(arg57_1, [1, -1, 1, 1]);  arg57_1 = None
        mul_35: "f32[1, 160, 14, 14]" = torch.ops.aten.mul.Tensor(convolution_17, view_4);  convolution_17 = view_4 = None

        # File: /workspace/work/survey/deps/timm/models/convnext.py:218 in forward, code: x = self.drop_path(x) + self.shortcut(shortcut)
        add_25: "f32[1, 160, 14, 14]" = torch.ops.aten.add.Tensor(mul_35, convolution_14);  mul_35 = convolution_14 = None

        # File: /workspace/work/survey/deps/timm/models/convnext.py:206 in forward, code: x = self.conv_dw(x)
        convolution_18: "f32[1, 160, 14, 14]" = torch.ops.aten.convolution.default(add_25, arg58_1, arg59_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 160);  arg58_1 = arg59_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:128 in forward, code: x = x.permute(0, 2, 3, 1)
        permute_16: "f32[1, 14, 14, 160]" = torch.ops.aten.permute.default(convolution_18, [0, 2, 3, 1]);  convolution_18 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:132 in forward, code: x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        var_mean_8 = torch.ops.aten.var_mean.correction(permute_16, [3], correction = 0, keepdim = True)
        getitem_16: "f32[1, 14, 14, 1]" = var_mean_8[0]
        getitem_17: "f32[1, 14, 14, 1]" = var_mean_8[1];  var_mean_8 = None
        sub_8: "f32[1, 14, 14, 160]" = torch.ops.aten.sub.Tensor(permute_16, getitem_17);  permute_16 = getitem_17 = None
        add_26: "f32[1, 14, 14, 1]" = torch.ops.aten.add.Tensor(getitem_16, 1e-06);  getitem_16 = None
        rsqrt_8: "f32[1, 14, 14, 1]" = torch.ops.aten.rsqrt.default(add_26);  add_26 = None
        mul_36: "f32[1, 14, 14, 160]" = torch.ops.aten.mul.Tensor(sub_8, rsqrt_8);  sub_8 = rsqrt_8 = None
        mul_37: "f32[1, 14, 14, 160]" = torch.ops.aten.mul.Tensor(mul_36, arg60_1);  mul_36 = arg60_1 = None
        add_27: "f32[1, 14, 14, 160]" = torch.ops.aten.add.Tensor(mul_37, arg61_1);  mul_37 = arg61_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:133 in forward, code: x = x.permute(0, 3, 1, 2)
        permute_17: "f32[1, 160, 14, 14]" = torch.ops.aten.permute.default(add_27, [0, 3, 1, 2]);  add_27 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        convolution_19: "f32[1, 640, 14, 14]" = torch.ops.aten.convolution.default(permute_17, arg62_1, arg63_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  permute_17 = arg62_1 = arg63_1 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_38: "f32[1, 640, 14, 14]" = torch.ops.aten.mul.Tensor(convolution_19, 0.5)
        mul_39: "f32[1, 640, 14, 14]" = torch.ops.aten.mul.Tensor(convolution_19, 0.7071067811865476);  convolution_19 = None
        erf_5: "f32[1, 640, 14, 14]" = torch.ops.aten.erf.default(mul_39);  mul_39 = None
        add_28: "f32[1, 640, 14, 14]" = torch.ops.aten.add.Tensor(erf_5, 1);  erf_5 = None
        mul_40: "f32[1, 640, 14, 14]" = torch.ops.aten.mul.Tensor(mul_38, add_28);  mul_38 = add_28 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        convolution_20: "f32[1, 160, 14, 14]" = torch.ops.aten.convolution.default(mul_40, arg64_1, arg65_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_40 = arg64_1 = arg65_1 = None

        # File: /workspace/work/survey/deps/timm/models/convnext.py:216 in forward, code: x = x.mul(self.gamma.reshape(1, -1, 1, 1))
        view_5: "f32[1, 160, 1, 1]" = torch.ops.aten.reshape.default(arg66_1, [1, -1, 1, 1]);  arg66_1 = None
        mul_41: "f32[1, 160, 14, 14]" = torch.ops.aten.mul.Tensor(convolution_20, view_5);  convolution_20 = view_5 = None

        # File: /workspace/work/survey/deps/timm/models/convnext.py:218 in forward, code: x = self.drop_path(x) + self.shortcut(shortcut)
        add_29: "f32[1, 160, 14, 14]" = torch.ops.aten.add.Tensor(mul_41, add_25);  mul_41 = add_25 = None

        # File: /workspace/work/survey/deps/timm/models/convnext.py:206 in forward, code: x = self.conv_dw(x)
        convolution_21: "f32[1, 160, 14, 14]" = torch.ops.aten.convolution.default(add_29, arg67_1, arg68_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 160);  arg67_1 = arg68_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:128 in forward, code: x = x.permute(0, 2, 3, 1)
        permute_18: "f32[1, 14, 14, 160]" = torch.ops.aten.permute.default(convolution_21, [0, 2, 3, 1]);  convolution_21 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:132 in forward, code: x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        var_mean_9 = torch.ops.aten.var_mean.correction(permute_18, [3], correction = 0, keepdim = True)
        getitem_18: "f32[1, 14, 14, 1]" = var_mean_9[0]
        getitem_19: "f32[1, 14, 14, 1]" = var_mean_9[1];  var_mean_9 = None
        sub_9: "f32[1, 14, 14, 160]" = torch.ops.aten.sub.Tensor(permute_18, getitem_19);  permute_18 = getitem_19 = None
        add_30: "f32[1, 14, 14, 1]" = torch.ops.aten.add.Tensor(getitem_18, 1e-06);  getitem_18 = None
        rsqrt_9: "f32[1, 14, 14, 1]" = torch.ops.aten.rsqrt.default(add_30);  add_30 = None
        mul_42: "f32[1, 14, 14, 160]" = torch.ops.aten.mul.Tensor(sub_9, rsqrt_9);  sub_9 = rsqrt_9 = None
        mul_43: "f32[1, 14, 14, 160]" = torch.ops.aten.mul.Tensor(mul_42, arg69_1);  mul_42 = arg69_1 = None
        add_31: "f32[1, 14, 14, 160]" = torch.ops.aten.add.Tensor(mul_43, arg70_1);  mul_43 = arg70_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:133 in forward, code: x = x.permute(0, 3, 1, 2)
        permute_19: "f32[1, 160, 14, 14]" = torch.ops.aten.permute.default(add_31, [0, 3, 1, 2]);  add_31 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        convolution_22: "f32[1, 640, 14, 14]" = torch.ops.aten.convolution.default(permute_19, arg71_1, arg72_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  permute_19 = arg71_1 = arg72_1 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_44: "f32[1, 640, 14, 14]" = torch.ops.aten.mul.Tensor(convolution_22, 0.5)
        mul_45: "f32[1, 640, 14, 14]" = torch.ops.aten.mul.Tensor(convolution_22, 0.7071067811865476);  convolution_22 = None
        erf_6: "f32[1, 640, 14, 14]" = torch.ops.aten.erf.default(mul_45);  mul_45 = None
        add_32: "f32[1, 640, 14, 14]" = torch.ops.aten.add.Tensor(erf_6, 1);  erf_6 = None
        mul_46: "f32[1, 640, 14, 14]" = torch.ops.aten.mul.Tensor(mul_44, add_32);  mul_44 = add_32 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        convolution_23: "f32[1, 160, 14, 14]" = torch.ops.aten.convolution.default(mul_46, arg73_1, arg74_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_46 = arg73_1 = arg74_1 = None

        # File: /workspace/work/survey/deps/timm/models/convnext.py:216 in forward, code: x = x.mul(self.gamma.reshape(1, -1, 1, 1))
        view_6: "f32[1, 160, 1, 1]" = torch.ops.aten.reshape.default(arg75_1, [1, -1, 1, 1]);  arg75_1 = None
        mul_47: "f32[1, 160, 14, 14]" = torch.ops.aten.mul.Tensor(convolution_23, view_6);  convolution_23 = view_6 = None

        # File: /workspace/work/survey/deps/timm/models/convnext.py:218 in forward, code: x = self.drop_path(x) + self.shortcut(shortcut)
        add_33: "f32[1, 160, 14, 14]" = torch.ops.aten.add.Tensor(mul_47, add_29);  mul_47 = add_29 = None

        # File: /workspace/work/survey/deps/timm/models/convnext.py:206 in forward, code: x = self.conv_dw(x)
        convolution_24: "f32[1, 160, 14, 14]" = torch.ops.aten.convolution.default(add_33, arg76_1, arg77_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 160);  arg76_1 = arg77_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:128 in forward, code: x = x.permute(0, 2, 3, 1)
        permute_20: "f32[1, 14, 14, 160]" = torch.ops.aten.permute.default(convolution_24, [0, 2, 3, 1]);  convolution_24 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:132 in forward, code: x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        var_mean_10 = torch.ops.aten.var_mean.correction(permute_20, [3], correction = 0, keepdim = True)
        getitem_20: "f32[1, 14, 14, 1]" = var_mean_10[0]
        getitem_21: "f32[1, 14, 14, 1]" = var_mean_10[1];  var_mean_10 = None
        sub_10: "f32[1, 14, 14, 160]" = torch.ops.aten.sub.Tensor(permute_20, getitem_21);  permute_20 = getitem_21 = None
        add_34: "f32[1, 14, 14, 1]" = torch.ops.aten.add.Tensor(getitem_20, 1e-06);  getitem_20 = None
        rsqrt_10: "f32[1, 14, 14, 1]" = torch.ops.aten.rsqrt.default(add_34);  add_34 = None
        mul_48: "f32[1, 14, 14, 160]" = torch.ops.aten.mul.Tensor(sub_10, rsqrt_10);  sub_10 = rsqrt_10 = None
        mul_49: "f32[1, 14, 14, 160]" = torch.ops.aten.mul.Tensor(mul_48, arg78_1);  mul_48 = arg78_1 = None
        add_35: "f32[1, 14, 14, 160]" = torch.ops.aten.add.Tensor(mul_49, arg79_1);  mul_49 = arg79_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:133 in forward, code: x = x.permute(0, 3, 1, 2)
        permute_21: "f32[1, 160, 14, 14]" = torch.ops.aten.permute.default(add_35, [0, 3, 1, 2]);  add_35 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        convolution_25: "f32[1, 640, 14, 14]" = torch.ops.aten.convolution.default(permute_21, arg80_1, arg81_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  permute_21 = arg80_1 = arg81_1 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_50: "f32[1, 640, 14, 14]" = torch.ops.aten.mul.Tensor(convolution_25, 0.5)
        mul_51: "f32[1, 640, 14, 14]" = torch.ops.aten.mul.Tensor(convolution_25, 0.7071067811865476);  convolution_25 = None
        erf_7: "f32[1, 640, 14, 14]" = torch.ops.aten.erf.default(mul_51);  mul_51 = None
        add_36: "f32[1, 640, 14, 14]" = torch.ops.aten.add.Tensor(erf_7, 1);  erf_7 = None
        mul_52: "f32[1, 640, 14, 14]" = torch.ops.aten.mul.Tensor(mul_50, add_36);  mul_50 = add_36 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        convolution_26: "f32[1, 160, 14, 14]" = torch.ops.aten.convolution.default(mul_52, arg82_1, arg83_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_52 = arg82_1 = arg83_1 = None

        # File: /workspace/work/survey/deps/timm/models/convnext.py:216 in forward, code: x = x.mul(self.gamma.reshape(1, -1, 1, 1))
        view_7: "f32[1, 160, 1, 1]" = torch.ops.aten.reshape.default(arg84_1, [1, -1, 1, 1]);  arg84_1 = None
        mul_53: "f32[1, 160, 14, 14]" = torch.ops.aten.mul.Tensor(convolution_26, view_7);  convolution_26 = view_7 = None

        # File: /workspace/work/survey/deps/timm/models/convnext.py:218 in forward, code: x = self.drop_path(x) + self.shortcut(shortcut)
        add_37: "f32[1, 160, 14, 14]" = torch.ops.aten.add.Tensor(mul_53, add_33);  mul_53 = add_33 = None

        # File: /workspace/work/survey/deps/timm/models/convnext.py:206 in forward, code: x = self.conv_dw(x)
        convolution_27: "f32[1, 160, 14, 14]" = torch.ops.aten.convolution.default(add_37, arg85_1, arg86_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 160);  arg85_1 = arg86_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:128 in forward, code: x = x.permute(0, 2, 3, 1)
        permute_22: "f32[1, 14, 14, 160]" = torch.ops.aten.permute.default(convolution_27, [0, 2, 3, 1]);  convolution_27 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:132 in forward, code: x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        var_mean_11 = torch.ops.aten.var_mean.correction(permute_22, [3], correction = 0, keepdim = True)
        getitem_22: "f32[1, 14, 14, 1]" = var_mean_11[0]
        getitem_23: "f32[1, 14, 14, 1]" = var_mean_11[1];  var_mean_11 = None
        sub_11: "f32[1, 14, 14, 160]" = torch.ops.aten.sub.Tensor(permute_22, getitem_23);  permute_22 = getitem_23 = None
        add_38: "f32[1, 14, 14, 1]" = torch.ops.aten.add.Tensor(getitem_22, 1e-06);  getitem_22 = None
        rsqrt_11: "f32[1, 14, 14, 1]" = torch.ops.aten.rsqrt.default(add_38);  add_38 = None
        mul_54: "f32[1, 14, 14, 160]" = torch.ops.aten.mul.Tensor(sub_11, rsqrt_11);  sub_11 = rsqrt_11 = None
        mul_55: "f32[1, 14, 14, 160]" = torch.ops.aten.mul.Tensor(mul_54, arg87_1);  mul_54 = arg87_1 = None
        add_39: "f32[1, 14, 14, 160]" = torch.ops.aten.add.Tensor(mul_55, arg88_1);  mul_55 = arg88_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:133 in forward, code: x = x.permute(0, 3, 1, 2)
        permute_23: "f32[1, 160, 14, 14]" = torch.ops.aten.permute.default(add_39, [0, 3, 1, 2]);  add_39 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        convolution_28: "f32[1, 640, 14, 14]" = torch.ops.aten.convolution.default(permute_23, arg89_1, arg90_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  permute_23 = arg89_1 = arg90_1 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_56: "f32[1, 640, 14, 14]" = torch.ops.aten.mul.Tensor(convolution_28, 0.5)
        mul_57: "f32[1, 640, 14, 14]" = torch.ops.aten.mul.Tensor(convolution_28, 0.7071067811865476);  convolution_28 = None
        erf_8: "f32[1, 640, 14, 14]" = torch.ops.aten.erf.default(mul_57);  mul_57 = None
        add_40: "f32[1, 640, 14, 14]" = torch.ops.aten.add.Tensor(erf_8, 1);  erf_8 = None
        mul_58: "f32[1, 640, 14, 14]" = torch.ops.aten.mul.Tensor(mul_56, add_40);  mul_56 = add_40 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        convolution_29: "f32[1, 160, 14, 14]" = torch.ops.aten.convolution.default(mul_58, arg91_1, arg92_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_58 = arg91_1 = arg92_1 = None

        # File: /workspace/work/survey/deps/timm/models/convnext.py:216 in forward, code: x = x.mul(self.gamma.reshape(1, -1, 1, 1))
        view_8: "f32[1, 160, 1, 1]" = torch.ops.aten.reshape.default(arg93_1, [1, -1, 1, 1]);  arg93_1 = None
        mul_59: "f32[1, 160, 14, 14]" = torch.ops.aten.mul.Tensor(convolution_29, view_8);  convolution_29 = view_8 = None

        # File: /workspace/work/survey/deps/timm/models/convnext.py:218 in forward, code: x = self.drop_path(x) + self.shortcut(shortcut)
        add_41: "f32[1, 160, 14, 14]" = torch.ops.aten.add.Tensor(mul_59, add_37);  mul_59 = add_37 = None

        # File: /workspace/work/survey/deps/timm/models/convnext.py:206 in forward, code: x = self.conv_dw(x)
        convolution_30: "f32[1, 160, 14, 14]" = torch.ops.aten.convolution.default(add_41, arg94_1, arg95_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 160);  arg94_1 = arg95_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:128 in forward, code: x = x.permute(0, 2, 3, 1)
        permute_24: "f32[1, 14, 14, 160]" = torch.ops.aten.permute.default(convolution_30, [0, 2, 3, 1]);  convolution_30 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:132 in forward, code: x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        var_mean_12 = torch.ops.aten.var_mean.correction(permute_24, [3], correction = 0, keepdim = True)
        getitem_24: "f32[1, 14, 14, 1]" = var_mean_12[0]
        getitem_25: "f32[1, 14, 14, 1]" = var_mean_12[1];  var_mean_12 = None
        sub_12: "f32[1, 14, 14, 160]" = torch.ops.aten.sub.Tensor(permute_24, getitem_25);  permute_24 = getitem_25 = None
        add_42: "f32[1, 14, 14, 1]" = torch.ops.aten.add.Tensor(getitem_24, 1e-06);  getitem_24 = None
        rsqrt_12: "f32[1, 14, 14, 1]" = torch.ops.aten.rsqrt.default(add_42);  add_42 = None
        mul_60: "f32[1, 14, 14, 160]" = torch.ops.aten.mul.Tensor(sub_12, rsqrt_12);  sub_12 = rsqrt_12 = None
        mul_61: "f32[1, 14, 14, 160]" = torch.ops.aten.mul.Tensor(mul_60, arg96_1);  mul_60 = arg96_1 = None
        add_43: "f32[1, 14, 14, 160]" = torch.ops.aten.add.Tensor(mul_61, arg97_1);  mul_61 = arg97_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:133 in forward, code: x = x.permute(0, 3, 1, 2)
        permute_25: "f32[1, 160, 14, 14]" = torch.ops.aten.permute.default(add_43, [0, 3, 1, 2]);  add_43 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        convolution_31: "f32[1, 640, 14, 14]" = torch.ops.aten.convolution.default(permute_25, arg98_1, arg99_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  permute_25 = arg98_1 = arg99_1 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_62: "f32[1, 640, 14, 14]" = torch.ops.aten.mul.Tensor(convolution_31, 0.5)
        mul_63: "f32[1, 640, 14, 14]" = torch.ops.aten.mul.Tensor(convolution_31, 0.7071067811865476);  convolution_31 = None
        erf_9: "f32[1, 640, 14, 14]" = torch.ops.aten.erf.default(mul_63);  mul_63 = None
        add_44: "f32[1, 640, 14, 14]" = torch.ops.aten.add.Tensor(erf_9, 1);  erf_9 = None
        mul_64: "f32[1, 640, 14, 14]" = torch.ops.aten.mul.Tensor(mul_62, add_44);  mul_62 = add_44 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        convolution_32: "f32[1, 160, 14, 14]" = torch.ops.aten.convolution.default(mul_64, arg100_1, arg101_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_64 = arg100_1 = arg101_1 = None

        # File: /workspace/work/survey/deps/timm/models/convnext.py:216 in forward, code: x = x.mul(self.gamma.reshape(1, -1, 1, 1))
        view_9: "f32[1, 160, 1, 1]" = torch.ops.aten.reshape.default(arg102_1, [1, -1, 1, 1]);  arg102_1 = None
        mul_65: "f32[1, 160, 14, 14]" = torch.ops.aten.mul.Tensor(convolution_32, view_9);  convolution_32 = view_9 = None

        # File: /workspace/work/survey/deps/timm/models/convnext.py:218 in forward, code: x = self.drop_path(x) + self.shortcut(shortcut)
        add_45: "f32[1, 160, 14, 14]" = torch.ops.aten.add.Tensor(mul_65, add_41);  mul_65 = add_41 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:128 in forward, code: x = x.permute(0, 2, 3, 1)
        permute_26: "f32[1, 14, 14, 160]" = torch.ops.aten.permute.default(add_45, [0, 2, 3, 1]);  add_45 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:132 in forward, code: x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        var_mean_13 = torch.ops.aten.var_mean.correction(permute_26, [3], correction = 0, keepdim = True)
        getitem_26: "f32[1, 14, 14, 1]" = var_mean_13[0]
        getitem_27: "f32[1, 14, 14, 1]" = var_mean_13[1];  var_mean_13 = None
        sub_13: "f32[1, 14, 14, 160]" = torch.ops.aten.sub.Tensor(permute_26, getitem_27);  permute_26 = getitem_27 = None
        add_46: "f32[1, 14, 14, 1]" = torch.ops.aten.add.Tensor(getitem_26, 1e-06);  getitem_26 = None
        rsqrt_13: "f32[1, 14, 14, 1]" = torch.ops.aten.rsqrt.default(add_46);  add_46 = None
        mul_66: "f32[1, 14, 14, 160]" = torch.ops.aten.mul.Tensor(sub_13, rsqrt_13);  sub_13 = rsqrt_13 = None
        mul_67: "f32[1, 14, 14, 160]" = torch.ops.aten.mul.Tensor(mul_66, arg103_1);  mul_66 = arg103_1 = None
        add_47: "f32[1, 14, 14, 160]" = torch.ops.aten.add.Tensor(mul_67, arg104_1);  mul_67 = arg104_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:133 in forward, code: x = x.permute(0, 3, 1, 2)
        permute_27: "f32[1, 160, 14, 14]" = torch.ops.aten.permute.default(add_47, [0, 3, 1, 2]);  add_47 = None

        # File: /workspace/work/survey/deps/timm/models/convnext.py:308 in forward, code: x = self.downsample(x)
        convolution_33: "f32[1, 320, 7, 7]" = torch.ops.aten.convolution.default(permute_27, arg105_1, arg106_1, [2, 2], [0, 0], [1, 1], False, [0, 0], 1);  permute_27 = arg105_1 = arg106_1 = None

        # File: /workspace/work/survey/deps/timm/models/convnext.py:206 in forward, code: x = self.conv_dw(x)
        convolution_34: "f32[1, 320, 7, 7]" = torch.ops.aten.convolution.default(convolution_33, arg107_1, arg108_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 320);  arg107_1 = arg108_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:128 in forward, code: x = x.permute(0, 2, 3, 1)
        permute_28: "f32[1, 7, 7, 320]" = torch.ops.aten.permute.default(convolution_34, [0, 2, 3, 1]);  convolution_34 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:132 in forward, code: x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        var_mean_14 = torch.ops.aten.var_mean.correction(permute_28, [3], correction = 0, keepdim = True)
        getitem_28: "f32[1, 7, 7, 1]" = var_mean_14[0]
        getitem_29: "f32[1, 7, 7, 1]" = var_mean_14[1];  var_mean_14 = None
        sub_14: "f32[1, 7, 7, 320]" = torch.ops.aten.sub.Tensor(permute_28, getitem_29);  permute_28 = getitem_29 = None
        add_48: "f32[1, 7, 7, 1]" = torch.ops.aten.add.Tensor(getitem_28, 1e-06);  getitem_28 = None
        rsqrt_14: "f32[1, 7, 7, 1]" = torch.ops.aten.rsqrt.default(add_48);  add_48 = None
        mul_68: "f32[1, 7, 7, 320]" = torch.ops.aten.mul.Tensor(sub_14, rsqrt_14);  sub_14 = rsqrt_14 = None
        mul_69: "f32[1, 7, 7, 320]" = torch.ops.aten.mul.Tensor(mul_68, arg109_1);  mul_68 = arg109_1 = None
        add_49: "f32[1, 7, 7, 320]" = torch.ops.aten.add.Tensor(mul_69, arg110_1);  mul_69 = arg110_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:133 in forward, code: x = x.permute(0, 3, 1, 2)
        permute_29: "f32[1, 320, 7, 7]" = torch.ops.aten.permute.default(add_49, [0, 3, 1, 2]);  add_49 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        convolution_35: "f32[1, 1280, 7, 7]" = torch.ops.aten.convolution.default(permute_29, arg111_1, arg112_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  permute_29 = arg111_1 = arg112_1 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_70: "f32[1, 1280, 7, 7]" = torch.ops.aten.mul.Tensor(convolution_35, 0.5)
        mul_71: "f32[1, 1280, 7, 7]" = torch.ops.aten.mul.Tensor(convolution_35, 0.7071067811865476);  convolution_35 = None
        erf_10: "f32[1, 1280, 7, 7]" = torch.ops.aten.erf.default(mul_71);  mul_71 = None
        add_50: "f32[1, 1280, 7, 7]" = torch.ops.aten.add.Tensor(erf_10, 1);  erf_10 = None
        mul_72: "f32[1, 1280, 7, 7]" = torch.ops.aten.mul.Tensor(mul_70, add_50);  mul_70 = add_50 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        convolution_36: "f32[1, 320, 7, 7]" = torch.ops.aten.convolution.default(mul_72, arg113_1, arg114_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_72 = arg113_1 = arg114_1 = None

        # File: /workspace/work/survey/deps/timm/models/convnext.py:216 in forward, code: x = x.mul(self.gamma.reshape(1, -1, 1, 1))
        view_10: "f32[1, 320, 1, 1]" = torch.ops.aten.reshape.default(arg115_1, [1, -1, 1, 1]);  arg115_1 = None
        mul_73: "f32[1, 320, 7, 7]" = torch.ops.aten.mul.Tensor(convolution_36, view_10);  convolution_36 = view_10 = None

        # File: /workspace/work/survey/deps/timm/models/convnext.py:218 in forward, code: x = self.drop_path(x) + self.shortcut(shortcut)
        add_51: "f32[1, 320, 7, 7]" = torch.ops.aten.add.Tensor(mul_73, convolution_33);  mul_73 = convolution_33 = None

        # File: /workspace/work/survey/deps/timm/models/convnext.py:206 in forward, code: x = self.conv_dw(x)
        convolution_37: "f32[1, 320, 7, 7]" = torch.ops.aten.convolution.default(add_51, arg116_1, arg117_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 320);  arg116_1 = arg117_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:128 in forward, code: x = x.permute(0, 2, 3, 1)
        permute_30: "f32[1, 7, 7, 320]" = torch.ops.aten.permute.default(convolution_37, [0, 2, 3, 1]);  convolution_37 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:132 in forward, code: x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        var_mean_15 = torch.ops.aten.var_mean.correction(permute_30, [3], correction = 0, keepdim = True)
        getitem_30: "f32[1, 7, 7, 1]" = var_mean_15[0]
        getitem_31: "f32[1, 7, 7, 1]" = var_mean_15[1];  var_mean_15 = None
        sub_15: "f32[1, 7, 7, 320]" = torch.ops.aten.sub.Tensor(permute_30, getitem_31);  permute_30 = getitem_31 = None
        add_52: "f32[1, 7, 7, 1]" = torch.ops.aten.add.Tensor(getitem_30, 1e-06);  getitem_30 = None
        rsqrt_15: "f32[1, 7, 7, 1]" = torch.ops.aten.rsqrt.default(add_52);  add_52 = None
        mul_74: "f32[1, 7, 7, 320]" = torch.ops.aten.mul.Tensor(sub_15, rsqrt_15);  sub_15 = rsqrt_15 = None
        mul_75: "f32[1, 7, 7, 320]" = torch.ops.aten.mul.Tensor(mul_74, arg118_1);  mul_74 = arg118_1 = None
        add_53: "f32[1, 7, 7, 320]" = torch.ops.aten.add.Tensor(mul_75, arg119_1);  mul_75 = arg119_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:133 in forward, code: x = x.permute(0, 3, 1, 2)
        permute_31: "f32[1, 320, 7, 7]" = torch.ops.aten.permute.default(add_53, [0, 3, 1, 2]);  add_53 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        convolution_38: "f32[1, 1280, 7, 7]" = torch.ops.aten.convolution.default(permute_31, arg120_1, arg121_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  permute_31 = arg120_1 = arg121_1 = None

        # File: /workspace/work/survey/deps/timm/layers/activations.py:145 in forward, code: return F.gelu(input)
        mul_76: "f32[1, 1280, 7, 7]" = torch.ops.aten.mul.Tensor(convolution_38, 0.5)
        mul_77: "f32[1, 1280, 7, 7]" = torch.ops.aten.mul.Tensor(convolution_38, 0.7071067811865476);  convolution_38 = None
        erf_11: "f32[1, 1280, 7, 7]" = torch.ops.aten.erf.default(mul_77);  mul_77 = None
        add_54: "f32[1, 1280, 7, 7]" = torch.ops.aten.add.Tensor(erf_11, 1);  erf_11 = None
        mul_78: "f32[1, 1280, 7, 7]" = torch.ops.aten.mul.Tensor(mul_76, add_54);  mul_76 = add_54 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        convolution_39: "f32[1, 320, 7, 7]" = torch.ops.aten.convolution.default(mul_78, arg122_1, arg123_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  mul_78 = arg122_1 = arg123_1 = None

        # File: /workspace/work/survey/deps/timm/models/convnext.py:216 in forward, code: x = x.mul(self.gamma.reshape(1, -1, 1, 1))
        view_11: "f32[1, 320, 1, 1]" = torch.ops.aten.reshape.default(arg124_1, [1, -1, 1, 1]);  arg124_1 = None
        mul_79: "f32[1, 320, 7, 7]" = torch.ops.aten.mul.Tensor(convolution_39, view_11);  convolution_39 = view_11 = None

        # File: /workspace/work/survey/deps/timm/models/convnext.py:218 in forward, code: x = self.drop_path(x) + self.shortcut(shortcut)
        add_55: "f32[1, 320, 7, 7]" = torch.ops.aten.add.Tensor(mul_79, add_51);  mul_79 = add_51 = None

        # File: /workspace/work/survey/deps/timm/layers/adaptive_avgmax_pool.py:172 in forward, code: x = self.pool(x)
        mean: "f32[1, 320, 1, 1]" = torch.ops.aten.mean.dim(add_55, [-1, -2], True);  add_55 = None
        as_strided: "f32[1, 320, 1, 1]" = torch.ops.aten.as_strided.default(mean, [1, 320, 1, 1], [320, 1, 320, 320]);  mean = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:128 in forward, code: x = x.permute(0, 2, 3, 1)
        permute_32: "f32[1, 1, 1, 320]" = torch.ops.aten.permute.default(as_strided, [0, 2, 3, 1]);  as_strided = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:132 in forward, code: x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        var_mean_16 = torch.ops.aten.var_mean.correction(permute_32, [3], correction = 0, keepdim = True)
        getitem_32: "f32[1, 1, 1, 1]" = var_mean_16[0]
        getitem_33: "f32[1, 1, 1, 1]" = var_mean_16[1];  var_mean_16 = None
        sub_16: "f32[1, 1, 1, 320]" = torch.ops.aten.sub.Tensor(permute_32, getitem_33);  permute_32 = getitem_33 = None
        add_56: "f32[1, 1, 1, 1]" = torch.ops.aten.add.Tensor(getitem_32, 1e-06);  getitem_32 = None
        rsqrt_16: "f32[1, 1, 1, 1]" = torch.ops.aten.rsqrt.default(add_56);  add_56 = None
        mul_80: "f32[1, 1, 1, 320]" = torch.ops.aten.mul.Tensor(sub_16, rsqrt_16);  sub_16 = rsqrt_16 = None
        mul_81: "f32[1, 1, 1, 320]" = torch.ops.aten.mul.Tensor(mul_80, arg125_1);  mul_80 = arg125_1 = None
        add_57: "f32[1, 1, 1, 320]" = torch.ops.aten.add.Tensor(mul_81, arg126_1);  mul_81 = arg126_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:133 in forward, code: x = x.permute(0, 3, 1, 2)
        permute_33: "f32[1, 320, 1, 1]" = torch.ops.aten.permute.default(add_57, [0, 3, 1, 2]);  add_57 = None

        # File: /workspace/work/survey/deps/timm/layers/classifier.py:269 in forward, code: x = self.flatten(x)
        view_12: "f32[1, 320]" = torch.ops.aten.reshape.default(permute_33, [1, 320]);  permute_33 = None

        # File: /workspace/work/survey/deps/timm/layers/classifier.py:274 in forward, code: x = self.fc(x)
        permute_34: "f32[320, 1000]" = torch.ops.aten.permute.default(arg127_1, [1, 0]);  arg127_1 = None
        addmm: "f32[1, 1000]" = torch.ops.aten.addmm.default(arg128_1, view_12, permute_34);  arg128_1 = view_12 = permute_34 = None
        return (addmm,)

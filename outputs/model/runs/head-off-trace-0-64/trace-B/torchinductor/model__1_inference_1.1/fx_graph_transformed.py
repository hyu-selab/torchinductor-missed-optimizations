class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[512, 512]", arg1_1: "f32[512]", arg2_1: "f32[2, 64, 512]", arg3_1: "f32[512]", arg4_1: "f32[512]", arg5_1: "f32[30522, 128]", arg6_1: "f32[384, 30522]", arg7_1: "f32[30522]"):
        # File: /artifact/work/model/deps/transformers/models/mobilebert/modeling_mobilebert.py:487 in forward, code: hidden_states = self.dense(hidden_states)
        view: "f32[128, 512]" = torch.ops.aten.reshape.default(arg2_1, [128, 512]);  arg2_1 = None
        permute: "f32[512, 512]" = torch.ops.aten.permute.default(arg0_1, [1, 0]);  arg0_1 = None
        mm_default: "f32[128, 512]" = torch.ops.aten.mm.default(view, permute);  view = permute = None
        add_tensor: "f32[128, 512]" = torch.ops.aten.add.Tensor(arg1_1, mm_default);  arg1_1 = mm_default = None
        view_1: "f32[2, 64, 512]" = torch.ops.aten.reshape.default(add_tensor, [2, 64, 512]);  add_tensor = None

        # File: /artifact/work/model/deps/transformers/models/mobilebert/modeling_mobilebert.py:488 in forward, code: hidden_states = self.transform_act_fn(hidden_states)
        relu: "f32[2, 64, 512]" = torch.ops.aten.relu.default(view_1);  view_1 = None

        # File: /artifact/work/model/deps/transformers/models/mobilebert/modeling_mobilebert.py:489 in forward, code: hidden_states = self.LayerNorm(hidden_states)
        var_mean = torch.ops.aten.var_mean.correction(relu, [2], correction = 0, keepdim = True)
        getitem: "f32[2, 64, 1]" = var_mean[0]
        getitem_1: "f32[2, 64, 1]" = var_mean[1];  var_mean = None
        sub: "f32[2, 64, 512]" = torch.ops.aten.sub.Tensor(relu, getitem_1);  relu = getitem_1 = None
        add: "f32[2, 64, 1]" = torch.ops.aten.add.Tensor(getitem, 1e-12);  getitem = None
        rsqrt: "f32[2, 64, 1]" = torch.ops.aten.rsqrt.default(add);  add = None
        mul: "f32[2, 64, 512]" = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = rsqrt = None
        mul_1: "f32[2, 64, 512]" = torch.ops.aten.mul.Tensor(mul, arg3_1);  mul = arg3_1 = None
        add_1: "f32[2, 64, 512]" = torch.ops.aten.add.Tensor(mul_1, arg4_1);  mul_1 = arg4_1 = None

        # File: /artifact/outputs/model/run_model.py:32 in moved_reshape, code: flat = hidden_states.reshape(-1, weight.shape[0])
        view_2: "f32[128, 512]" = torch.ops.aten.reshape.default(add_1, [-1, 512]);  add_1 = None

        # File: /artifact/outputs/model/run_model.py:31 in moved_reshape, code: weight = torch.cat([self.decoder.weight.t(), self.dense.weight], dim=0)
        permute_1: "f32[128, 30522]" = torch.ops.aten.permute.default(arg5_1, [1, 0]);  arg5_1 = None
        cat: "f32[512, 30522]" = torch.ops.aten.cat.default([permute_1, arg6_1]);  permute_1 = arg6_1 = None

        # File: /artifact/outputs/model/run_model.py:33 in moved_reshape, code: flat = flat.matmul(weight) + self.decoder.bias
        mm: "f32[128, 30522]" = torch.ops.aten.mm.default(view_2, cat);  view_2 = cat = None
        add_2: "f32[128, 30522]" = torch.ops.aten.add.Tensor(mm, arg7_1);  mm = arg7_1 = None

        # File: /artifact/outputs/model/run_model.py:34 in moved_reshape, code: return flat.reshape(*hidden_states.shape[:-1], weight.shape[1])
        view_3: "f32[2, 64, 30522]" = torch.ops.aten.reshape.default(add_2, [2, 64, 30522]);  add_2 = None
        return (view_3,)

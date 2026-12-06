class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[6144]", arg1_1: "f32[2, 32, 2048]", arg2_1: "f32[6144, 2048]"):
        # File: /artifact/outputs/falcon/run.py:28 in moved, code: flat = input.reshape(-1, self.weight.shape[1])
        view: "f32[64, 2048]" = torch.ops.aten.reshape.default(arg1_1, [-1, 2048]);  arg1_1 = None

        # File: /artifact/outputs/falcon/run.py:29 in moved, code: return ((flat @ self.weight.T) + self.bias).reshape(*input.shape[:-1], self.weight.shape[0])
        permute: "f32[2048, 6144]" = torch.ops.aten.permute.default(arg2_1, [1, 0]);  arg2_1 = None
        addmm_default: "f32[64, 6144]" = torch.ops.aten.addmm.default(arg0_1, view, permute);  arg0_1 = view = permute = None
        view_1: "f32[2, 32, 6144]" = torch.ops.aten.reshape.default(addmm_default, [2, 32, 6144]);  addmm_default = None
        return (view_1,)

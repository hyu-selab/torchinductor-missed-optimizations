class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[6144]", arg1_1: "f32[2, 32, 2048]", arg2_1: "f32[6144, 2048]"):
        # File: /artifact/outputs/falcon/run.py:28 in moved, code: flat = input.reshape(-1, self.weight.shape[1])
        view: "f32[64, 2048]" = torch.ops.aten.reshape.default(arg1_1, [-1, 2048]);  arg1_1 = None

        # File: /artifact/outputs/falcon/run.py:29 in moved, code: return ((flat @ self.weight.T) + self.bias).reshape(*input.shape[:-1], self.weight.shape[0])
        permute: "f32[2048, 6144]" = torch.ops.aten.permute.default(arg2_1, [1, 0]);  arg2_1 = None
        mm: "f32[64, 6144]" = torch.ops.aten.mm.default(view, permute);  view = permute = None
        add: "f32[64, 6144]" = torch.ops.aten.add.Tensor(mm, arg0_1);  mm = arg0_1 = None
        view_1: "f32[2, 32, 6144]" = torch.ops.aten.reshape.default(add, [2, 32, 6144]);  add = None
        return (view_1,)

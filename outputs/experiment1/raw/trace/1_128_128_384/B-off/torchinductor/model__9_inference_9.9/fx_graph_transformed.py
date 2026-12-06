class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[1, 128, 128]", arg1_1: "f32[384, 128]", arg2_1: "f32[384]"):
        # File: /artifact/outputs/experiment1/trace_case.py:24 in move_reshape, code: flat = x.reshape(-1, w.shape[1])
        view: "f32[128, 128]" = torch.ops.aten.reshape.default(arg0_1, [-1, 128]);  arg0_1 = None

        # File: /artifact/outputs/experiment1/trace_case.py:25 in move_reshape, code: return ((flat @ w.T) + b).reshape(x.shape[0], x.shape[1], -1)
        permute: "f32[128, 384]" = torch.ops.aten.permute.default(arg1_1, [1, 0]);  arg1_1 = None
        mm: "f32[128, 384]" = torch.ops.aten.mm.default(view, permute);  view = permute = None
        add: "f32[128, 384]" = torch.ops.aten.add.Tensor(mm, arg2_1);  mm = arg2_1 = None
        view_1: "f32[1, 128, 384]" = torch.ops.aten.reshape.default(add, [1, 128, -1]);  add = None
        return (view_1,)

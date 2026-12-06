class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[576, 192]", arg1_1: "f32[2, 197, 192]", arg2_1: "f32[576]"):
        # File: /artifact/outputs/experiment1/trace_case.py:20 in original, code: return x @ w.T + b
        view: "f32[394, 192]" = torch.ops.aten.reshape.default(arg1_1, [394, 192]);  arg1_1 = None
        permute: "f32[192, 576]" = torch.ops.aten.permute.default(arg0_1, [1, 0]);  arg0_1 = None
        mm: "f32[394, 576]" = torch.ops.aten.mm.default(view, permute);  view = permute = None
        view_1: "f32[2, 197, 576]" = torch.ops.aten.reshape.default(mm, [2, 197, 576]);  mm = None
        add: "f32[2, 197, 576]" = torch.ops.aten.add.Tensor(view_1, arg2_1);  view_1 = arg2_1 = None
        return (add,)

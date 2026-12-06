class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[2, 197, 192]", arg1_1: "f32[576, 192]", arg2_1: "f32[576]"):
        # File: /artifact/outputs/experiment1/trace_case.py:29 in native_api, code: return F.linear(x, w, b)
        view: "f32[394, 192]" = torch.ops.aten.reshape.default(arg0_1, [394, 192]);  arg0_1 = None
        permute: "f32[192, 576]" = torch.ops.aten.permute.default(arg1_1, [1, 0]);  arg1_1 = None
        addmm: "f32[394, 576]" = torch.ops.aten.addmm.default(arg2_1, view, permute);  arg2_1 = view = permute = None
        view_1: "f32[2, 197, 576]" = torch.ops.aten.reshape.default(addmm, [2, 197, 576]);  addmm = None
        return (view_1,)

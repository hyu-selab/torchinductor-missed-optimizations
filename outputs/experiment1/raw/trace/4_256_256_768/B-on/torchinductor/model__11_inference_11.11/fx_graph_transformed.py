class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[4, 256, 256]", arg1_1: "f32[768, 256]", arg2_1: "f32[768]"):
        # File: /artifact/outputs/experiment1/trace_case.py:24 in move_reshape, code: flat = x.reshape(-1, w.shape[1])
        view: "f32[1024, 256]" = torch.ops.aten.reshape.default(arg0_1, [-1, 256]);  arg0_1 = None

        # File: /artifact/outputs/experiment1/trace_case.py:25 in move_reshape, code: return ((flat @ w.T) + b).reshape(x.shape[0], x.shape[1], -1)
        permute: "f32[256, 768]" = torch.ops.aten.permute.default(arg1_1, [1, 0]);  arg1_1 = None
        addmm_default: "f32[1024, 768]" = torch.ops.aten.addmm.default(arg2_1, view, permute);  arg2_1 = view = permute = None
        view_1: "f32[4, 256, 768]" = torch.ops.aten.reshape.default(addmm_default, [4, 256, -1]);  addmm_default = None
        return (view_1,)

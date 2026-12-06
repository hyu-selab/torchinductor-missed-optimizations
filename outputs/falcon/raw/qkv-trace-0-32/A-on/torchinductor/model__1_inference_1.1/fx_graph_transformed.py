class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[6144, 2048]", arg1_1: "f32[2, 32, 2048]", arg2_1: "f32[6144]"):
        # File: /artifact/work/model/deps/transformers/models/falcon/modeling_falcon.py:60 in forward, code: hidden_states = input @ self.weight.T
        view: "f32[64, 2048]" = torch.ops.aten.reshape.default(arg1_1, [64, 2048]);  arg1_1 = None
        permute: "f32[2048, 6144]" = torch.ops.aten.permute.default(arg0_1, [1, 0]);  arg0_1 = None
        mm: "f32[64, 6144]" = torch.ops.aten.mm.default(view, permute);  view = permute = None
        view_1: "f32[2, 32, 6144]" = torch.ops.aten.reshape.default(mm, [2, 32, 6144]);  mm = None

        # File: /artifact/work/model/deps/transformers/models/falcon/modeling_falcon.py:63 in forward, code: return hidden_states + self.bias
        add: "f32[2, 32, 6144]" = torch.ops.aten.add.Tensor(view_1, arg2_1);  view_1 = arg2_1 = None
        return (add,)

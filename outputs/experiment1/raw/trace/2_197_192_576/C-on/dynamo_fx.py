


def forward(self, L_x_ : torch.Tensor, L_w_ : torch.Tensor, L_b_ : torch.Tensor):
    l_x_ = L_x_
    l_w_ = L_w_
    l_b_ = L_b_
    linear = torch._C._nn.linear(l_x_, l_w_, l_b_);  l_x_ = l_w_ = l_b_ = None
    return (linear,)
    
"""Appendix-aligned supplement. Uses CPU-created inputs shared by all CUDA arms."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
import run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['verify', 'time'])
    parser.add_argument('--process', type=int, default=0)
    parser.add_argument('--output', type=Path, required=True)
    a = parser.parse_args()
    run.setup()
    shape = run.SHAPES[0]
    rng = torch.Generator(device='cpu').manual_seed(20261031)
    bsz, tokens, k, n = shape
    host = (torch.randn((bsz,tokens,k),generator=rng),
            torch.randn((n,k),generator=rng)*0.02,
            torch.randn((n,),generator=rng))
    args = [v.cuda() for v in host]
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with torch.no_grad(), torch.autocast('cuda',enabled=False), a.output.open('x',buffering=1) as out:
        def log(event, **fields):
            print(json.dumps(dict(event=event,process=a.process,**fields),allow_nan=False),file=out)
        log('protocol',seed=20261031, shape=shape,
            cpu_input_sha256=[hashlib.sha256(t.numpy().tobytes()).hexdigest() for t in host],
            grad_enabled=torch.is_grad_enabled(),inference_mode=torch.is_inference_mode_enabled(),
            torch_version=torch.__version__,gpu=torch.cuda.get_device_name(), device_uuid=str(torch.cuda.get_device_properties(0).uuid))
        compiled = run.build(shape,args,a.process,log)
        with torch.compiler.set_stance('fail_on_recompile'):
            if a.mode == 'time':
                run.bench(compiled,shape,args,a.process,log)
            else:
                ys = {key:fn(*args) for key,fn in compiled.items()}
                ys.update(A_eager=run.original(*args), B_eager=run.move_reshape(*args), C_eager=run.native_api(*args))
                for a_name, first in ys.items():
                    for b_name, second in ys.items():
                        if a_name == b_name:
                            continue
                        result = run.delta(first,second)
                        appendix_fail = (~torch.isclose(second,first,atol=1e-5,rtol=1e-4,equal_nan=True)).sum().item()
                        log('accuracy',reference=a_name,candidate=b_name,**result,
                            appendix_atol=1e-5, appendix_rtol=1e-4, appendix_fail=appendix_fail)
        log('complete')

if __name__=='__main__':
    main()

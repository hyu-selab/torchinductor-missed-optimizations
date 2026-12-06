"""Report original eager reference scales for the two model outputs."""
import argparse
import json
from pathlib import Path

from run_model import Full, make_inputs
import torch
from transformers import MobileBertForPreTraining


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(913)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = MobileBertForPreTraining.from_pretrained(args.checkpoint, local_files_only=True).cuda().eval()
    fn = Full(model).eval()
    rows = []
    for seq in (17,64):
        for seed in (1,2,3,4):
            x,mask = make_inputs("full", model, seed, seq, edge=seed==4)
            mlm,nsp = fn(x,mask)
            rows.append(dict(seq=seq,seed=seed,token_ids=x.cpu().tolist(),attention_mask=mask.cpu().tolist(),
                             mlm_min=mlm.min().item(),mlm_max=mlm.max().item(),
                             nsp_min=nsp.min().item(),nsp_max=nsp.max().item(),nsp_values=nsp.cpu().tolist()))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(rows,indent=2))


if __name__ == "__main__":
    main()

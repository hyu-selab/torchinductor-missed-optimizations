from pathlib import Path
import csv
TV="mobilenet_v3_large resnet18 shufflenet_v2_x1_0 efficientnet_b0 regnet_y_400mf squeezenet1_1 mobilenet_v3_small alexnet densenet121 resnext50_32x4d resnet34 mobilenet_v2 efficientnet_b1 regnet_x_400mf mnasnet1_0 googlenet convnext_tiny swin_t shufflenet_v2_x0_5 squeezenet1_0".split()
TIMM="""deit_tiny_patch16_224.fb_in1k mobilevit_xxs.cvnets_in1k lcnet_050.ra2_in1k vit_tiny_patch16_224.augreg_in21k_ft_in1k tiny_vit_5m_224.in1k convnext_atto.d2_in1k efficientformerv2_s0.snap_dist_in1k edgenext_xx_small.in1k ghostnet_100.in1k repghostnet_050.in1k semnasnet_075.rmsp_in1k cait_xxs24_224.fb_dist_in1k pit_ti_224.in1k pvt_v2_b0.in1k mobilevitv2_050.cvnets_in1k""".split()
HF="""google/mobilebert-uncased tiiuae/falcon-rw-1b google-t5/t5-small YituTech/conv-bert-small prajjwal1/bert-tiny google/electra-small-discriminator albert/albert-base-v2 distilbert/distilgpt2 facebook/bart-base Helsinki-NLP/opus-mt-en-de HuggingFaceTB/SmolLM2-135M EleutherAI/pythia-70m google/bert_uncased_L-4_H-256_A-4 microsoft/Multilingual-MiniLM-L12-H384 microsoft/deberta-v3-xsmall""".split()
def kind(lib,i,name):
    if lib=='hf':
        if i in [1,7,10,11]:return 'decoder'
        if i in [2,8,9]:return 'encoder-decoder'
        return 'encoder'
    if (lib=='tv' and i==17) or (lib=='timm' and i in [0,1,3,4,6,11,12,13,14]):return 'ViT/hybrid'
    return 'CNN'
panel={}
for i in range(20):
    for lib,group in [('tv',TV),('timm',TIMM),('hf',HF)]:
        if i<len(group):
            k=lib+str(i).zfill(2)
            panel[k]=dict(id=k,lib=lib,name=group[i],kind=kind(lib,i,group[i]),freeze=lib=='hf')
if __name__=='__main__':
    dest=Path(__file__).resolve().parents[1]/'env/panel.csv'
    with dest.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(panel['tv00']));w.writeheader();w.writerows(panel.values())

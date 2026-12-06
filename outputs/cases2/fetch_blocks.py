"""Recover the exact two public issue examples for a new local GPU run."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

def recover(load):
    source = 'import torch\nfrom torch import nn\n'
    for issue, name, end in [(203230,'Block','acts ='),(203232,'Attention','ref =')]:
        body = load(issue)['body'].replace('\r','')
        block = body[body.index('class '+name):].split('\n\n'+end)[0]
        source += f'\n\n# From https://github.com/pytorch/pytorch/issues/{issue}\n{block}\n'
    if hashlib.sha256(source.encode()).hexdigest() != '8acc255be5274605590315285024590d3821415719972f4236c3f5c7b06a28e9':
        raise ValueError('The issue examples have changed. No Python source was written.')
    return source

def load(issue):
    with urlopen(f'https://api.github.com/repos/pytorch/pytorch/issues/{issue}', timeout=60) as response:
        return json.load(response)

if __name__ == '__main__':
    source = recover(load)
    with Path(__file__).with_name('blocks.py').open('x') as output:
        output.write(source)

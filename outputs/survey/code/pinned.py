"""Restore the three previously downloaded public checkpoints using the original revisions."""
from prepare import meta,curl,sha,Path,json
for key,rev in zip(['hf00','hf01','hf03'],['1f90a6c24c7879273a291d34a849033eba2dbc0f','e4b9872bb803165eb22f0a867d4e6a64d34fce19','9a11330184f20d78feb3fd45edd1e8dad23205e8']):
    r=json.loads((meta/(key+'.json')).read_text())
    dest=Path(r['local']);dest.mkdir(exist_ok=True,parents=True)
    for name,expected in r['files'].items():
        p=dest/name
        if not p.exists():curl('https://huggingface.co/'+r['name']+'/resolve/'+rev+'/'+name,p)
        assert sha(p)==expected,p

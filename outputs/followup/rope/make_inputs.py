import argparse,json
from pathlib import Path
import sentencepiece as spm

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('tokenizer')
    args=parser.parse_args()
    tok=spm.SentencePieceProcessor(model_file=args.tokenizer)
    texts=["Once upon a time, a girl named Lily found a red key beneath an old oak tree. She carried it to her grandfather, who showed her a little wooden box. They opened the box together and discovered a map of the garden. The next morning Lily followed the map with her brother. ",
           "Sam had a small blue boat. On a sunny day he went to the pond with his father and put the boat in the water. When the wind pushed it under a bridge, a friendly dog brought it back. Sam thanked the dog and gave it a biscuit. "]
    root=Path(__file__).resolve().parent/'input'
    arr=[[tok.bos_id()]+tok.encode(t*4,out_type=int)[:127] for t in texts]
    assert all(len(s)==128 for s in arr)
    (root/'prompts.json').write_text(json.dumps(dict(texts=texts,repeat=4,ids=arr),indent=2))
if __name__=='__main__':main()

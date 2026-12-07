"""Load the real M3 weights and transfer a short prefix on CPU, then rescore archived programs."""
import json
import sys
from pathlib import Path

import torch

WORK=Path('/mnt/hd2/lewis')
sys.path.insert(0,str(WORK/'SwaT-MathQA-Code/scripts'))
import evaluate_t2t_prompts_kv as ev
from multiagent.model.cache_renderer import flatten_sender_cache,pred_to_cache
from multiagent.model.unaware_comm import tuple_to_dynamic_cache

@torch.inference_mode()
def main():
    torch.set_num_threads(min(6,torch.get_num_threads()))
    h=ev.h
    probe=ev.isolation_probe()
    tests=ev.records()
    run='m3_strong_code_teacher_v9'
    tasks=h.ROOT/'evaluations'/run/'tasks'
    replay=[]
    for passed in (0,1):
        for i,record in enumerate(tests):
            saved=json.loads((tasks/f'{i}.json').read_text())['student']
            if saved['execution']['pass@1']==passed:
                grade=h.score(record,h.source_prompt(record),saved['prediction'],probe)
                assert grade['pass@1']==passed
                replay.append([i,int(grade['pass@1'])])
                break
    tok=h.load_tokenizer(ev.MODELS/'Qwen3-0.6B')
    s=h.load_model(ev.MODELS/'Qwen3-4B',torch.bfloat16,'cpu')
    r=h.load_model(ev.MODELS/'Qwen3-0.6B',torch.bfloat16,'cpu')
    net,_=h.load_renderer_checkpoint(h.ROOT/'outputs'/run/'selected/renderer.pt','cpu')
    ids=torch.tensor([tok.encode('def f(x):',add_special_tokens=False)])
    pos=torch.arange(ids.shape[1])[None,:]
    cache=s(input_ids=ids,past_key_values=h.full_sender_cache(),use_cache=True,logits_to_keep=1).past_key_values
    memory=flatten_sender_cache(s,cache,pos)
    with torch.autocast('cpu',dtype=torch.bfloat16):
        kv=net(r.get_input_embeddings()(ids),pos,memory,pos.float(),None,pos+1)
    pairs=pred_to_cache(r,kv,pos,r.dtype)
    assert len(pairs)==r.config.num_hidden_layers and all(k.shape[2]==ids.shape[1] for k,_ in pairs)
    output=r(input_ids=torch.tensor([[tok.encode(' return',add_special_tokens=False)[0]]]),
             past_key_values=tuple_to_dynamic_cache(pairs,r.config),use_cache=True,logits_to_keep=1)
    assert torch.isfinite(output.logits).all()
    print(json.dumps(dict(torch=torch.__version__,prefix_tokens=ids.shape[1],receiver_layers=len(pairs),
                          next_token=int(output.logits[0,-1].argmax()),sandbox_scores=replay)))
if __name__=='__main__':main()

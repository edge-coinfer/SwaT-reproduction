"""Verify the second renderer can be deployed, and compare like-for-like HumanEval runs."""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

from report_native_distillation import sha256_file, read

ROOT=Path(__file__).resolve().parents[1]
TRAIN=ROOT/'outputs/m3_docstring_distill_v2'
OUT=ROOT/'evaluations/m3_docstring_distill_v2'
FIRST=ROOT/'outputs/m3_native_kv_distill_v1'
FIRST_EVAL=ROOT/'evaluations/m3_native_kv_distill_v1'


def export():
    import torch
    sys.path.insert(0,str(ROOT.parent/'SwaTReproduction'))
    from multiagent.model.cache_renderer import load_renderer_checkpoint
    spec=read(TRAIN/'protocol.json')
    selected=read(TRAIN/'complete.json')['selection']
    parent=torch.load(spec['parent']['file'],map_location='cpu',weights_only=False,mmap=True)
    package={k:parent[k] for k in ('renderer_config','args','sender_model','receiver_model','position_mode','no_sender_memory','token_alignment')}
    if selected['step']:
        pack=torch.load(TRAIN/f"selected_{selected['step']}.pt",map_location='cpu',mmap=True,weights_only=False)
        assert pack['protocol']==selected['protocol'] and pack['step']==selected['step']
        params=pack['net']
    else:params=parent['renderer_state_dict']
    package.update(renderer_state_dict=params,step=selected['step'],run_signature=selected['protocol'],
                   phase='docstring_attention_distillation',parent_checkpoint_sha256=spec['parent']['sha256'])
    dest=TRAIN/'selected/renderer.pt';dest.parent.mkdir(exist_ok=True)
    if not dest.exists():
        temp=dest.with_suffix('.part')
        torch.save(package,temp);temp.replace(dest)
    m,meta=load_renderer_checkpoint(dest,'cpu')
    assert m.token_alignment=='native' and meta['step']==selected['step'] and meta['run_signature']==selected['protocol']
    restored=m.state_dict()
    assert restored.keys()==params.keys() and all(torch.equal(restored[k],v) for k,v in params.items())
    receipt=dict(file=str(dest),step=selected['step'],sha256=sha256_file(dest),matched_renderer_tensors=len(params))
    (dest.parent/'verification.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(receipt)


def summarize():
    complete=read(TRAIN/'complete.json');sel=complete['selection'];spec=read(TRAIN/'protocol.json')
    assert complete['steps']==spec['steps'][-1] and complete['unchanged_parameter_tensors']>0
    vals=[read(TRAIN/f'validation_{s}.json') for s in spec['steps']]
    assert max(vals,key=lambda v:(v['passed'],-v['mean_kl'],-v['step']))['step']==sel['step']
    paired=[];replays=[]
    for i in range(164):
        j=read(OUT/'tasks'/f'{i}.json')
        prev=read(FIRST_EVAL/'tasks'/f'{i}.json')
        assert (j['protocol'],j['step'],j['task_id'])==(sel['protocol'],sel['step'],f'HumanEval/{i}')
        assert j['v1_pass']==prev['student']['execution']['pass@1'] and j['original_pass']==prev['original_pass'] and j['native_pass']==prev['native_pass']
        assert j['student']['execution']['pass@1'] in (0,1)
        if j['parent_replay'] is not None:
            assert j['parent_replay'];replays.append(i)
        paired.append(dict(task_id=j['task_id'],original=int(j['original_pass']),round1=int(j['v1_pass']),
                           round2=int(j['student']['execution']['pass@1']),native=int(j['native_pass'])))
    assert replays==[0,1,2,3,4,5,79]
    totals={k:sum(r[k] for r in paired) for k in ('original','round1','round2','native')}
    assert (totals['original'],totals['round1'],totals['native'])==(44,54,71)
    with (OUT/'paired.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=paired[0].keys());w.writeheader();w.writerows(paired)
    before=read(FIRST/'backbones_before.json')
    after={k:{'size':Path(k).stat().st_size,'sha256':sha256_file(Path(k))} for k in before}
    assert after==before
    (OUT/'backbones_after.json').write_text(json.dumps(after,indent=2)+'\n')
    changed={}
    for key in ('original','round1','native'):
        gained=[r['task_id'] for r in paired if r['round2'] and not r[key]]
        lost=[r['task_id'] for r in paired if r[key] and not r['round2']]
        diffs=[r['round2']-r[key] for r in paired];rng=random.Random(330)
        sampled=sorted(sum(rng.choices(diffs,k=164))/164*100 for _ in range(20000))
        changed[key]=dict(gained=gained,lost=lost,paired_bootstrap_95pp=[sampled[499],sampled[19499]])
    out=dict(totals=totals,changes=changed,gap_to_native=71-totals['round2'],step=sel['step'],replays=replays,
             matched_weight_files=len(after),frozen_parameter_tensors=complete['unchanged_parameter_tensors'])
    (OUT/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
    data=read(TRAIN/'contracts.json')
    repeated=len(set(read(FIRST/'data.json')['train']) & {k.replace('shape/train/','mbpp/train/') for k in data['train']})
    lines=['# M3/P4 带代码示例与注意力输出对齐的转换器补训','',
           f"两端模型保持冻结。完整 164 题同前缀配对评测中，本轮转换 KV 通过 {totals['round2']} 题，原生 KV 通过 71 题。",'',
           '| 交接方式 | 通过题数 | pass@1 |','|---|---:|---:|']
    for key,name in [('original','原转换器'),('round1','第一轮原生行为蒸馏'),('round2','本轮转换器'),('native','原生 KV')]:
        lines.append(f"| {name} | {totals[key]}/164 | {totals[key]/164:.2%} |")
    lines+=['',f"相对第一轮，本轮有 {len(changed['round1']['gained'])} 题改对、{len(changed['round1']['lost'])} 题改错。相对原生，本轮独自通过 {len(changed['native']['gained'])} 题，原生独自通过 {len(changed['native']['lost'])} 题。",'',
            '## 训练与评分口径','',
            f"从第一轮选中的第 720 步开始，只更新原有转换器。将 {len(data['train'])} 道 MBPP 训练题改写为带公开示例的题面，其中 {repeated} 道原题已经在首轮训练集出现。另用 {len(data['valid'])} 道独立 MBPP 题验证。验证题将示例写入题面，其余至少两条断言用于评分。所有契约的参考答案都经过相同隔离执行器检查。",
            '',
            '每十次更新有八次使用带示例的契约，另两次回放首轮训练任务。对原生生成轨迹、转换器自身的生成轨迹及完整参考函数轨迹分别监督。除了下游输出分布，也对齐七个深度的注意力加权输出，并在参考函数的正文位置引入代码监督。这些改变在本轮同时启用。','',
            '| 步数 | 验证通过数 | 原生验证通过数 | 教师轨迹 KL |','|---:|---:|---:|---:|']
    for v in vals:lines.append(f"| {v['step']} | {v['passed']}/{v['eligible']} | {v['native_pass']}/{v['eligible']} | {v['mean_kl']:.4f} |")
    lines+=['',f"按验证执行通过数优先、同分时按 KL 选择第 {sel['step']} 步。HumanEval 沿用原 164 题的上游生成 token 和 512 token 贪心预算。只用转换器生成的全量 KV 交接，部署时无逐题原生前缀计算。7 题父模型对照逐 token 复现，4 份端点权重文件 SHA-256 与首轮开始前相同。",'',
            '[逐题结果](./paired.csv) · [原始代码](./tasks/) · [完整比较](./summary.json) · [训练协议](../../outputs/m3_docstring_distill_v2/protocol.json) · [可加载的转换器](../../outputs/m3_docstring_distill_v2/selected/renderer.pt)']
    (OUT/'实验结果.md').write_text('\n'.join(lines)+'\n');print(totals)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--export',action='store_true')
    if p.parse_args().export:export()
    else:summarize()

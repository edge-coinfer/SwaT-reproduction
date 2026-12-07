"""Aggregate the fixed HumanEval comparison after independent checkpoint selection."""
import argparse
import csv
import hashlib
import json
import math
import random
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
TRAIN=ROOT/'outputs/m3_native_kv_distill_v1'
OUT=ROOT/'evaluations/m3_native_kv_distill_v1'


def read(path):
    return json.loads(path.read_text())


def sha256_file(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def export_renderer():
    import torch
    sys.path.insert(0,str(ROOT.parent/'SwaTReproduction'))
    from multiagent.model.cache_renderer import load_renderer_checkpoint

    spec=read(TRAIN/'protocol.json')
    selected=read(TRAIN/'complete.json')['selection']
    parent=torch.load(spec['initializer'],map_location='cpu',weights_only=False,mmap=True)
    config_keys=('renderer_config','args','sender_model','receiver_model','position_mode','no_sender_memory','token_alignment')
    package={k:parent[k] for k in config_keys}
    if selected['step']:
        ckpt=torch.load(TRAIN/f"selected_{selected['step']}.pt",map_location='cpu',weights_only=False,mmap=True)
        assert (ckpt['protocol'],ckpt['step'])==(selected['protocol'],selected['step'])
        params=ckpt['net']
    else:
        params=parent['renderer_state_dict']
    package.update(renderer_state_dict=params,step=selected['step'],phase='native_receiver_distillation',
                   parent_checkpoint_sha256=spec['initializer_sha'],run_signature=selected['protocol'])
    dest=TRAIN/'selected'/'renderer.pt'
    dest.parent.mkdir(exist_ok=True)
    if not dest.exists():
        temp=dest.with_suffix('.part')
        torch.save(package,temp)
        temp.replace(dest)
    installed,meta=load_renderer_checkpoint(dest,'cpu')
    assert meta['run_signature']==selected['protocol'] and meta['step']==selected['step'] and installed.token_alignment=='native'
    restored=installed.state_dict()
    assert restored.keys()==params.keys() and all(torch.equal(restored[k],params[k]) for k in params)
    receipt=dict(file=str(dest),step=selected['step'],sha256=sha256_file(dest),
                 matched_renderer_tensors=len(params),tested_loader='multiagent.model.cache_renderer.load_renderer_checkpoint')
    (dest.parent/'verification.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt))


def summarize():
    completed=read(TRAIN/'complete.json')
    spec=read(TRAIN/'protocol.json')
    selection=completed['selection']
    assert completed['steps']==spec['steps'][-1] and completed['unchanged_parameter_tensors']>0
    rows=[]
    anchors=set()
    agreement={'old_first':0,'new_first':0,'new_all':0}
    historical_exclusive={'native_only':{'total':0,'new_pass':0},'old_only':{'total':0,'new_pass':0},'both':{'total':0,'new_pass':0},'neither':{'total':0,'new_pass':0}}
    for i in range(164):
        r=read(OUT/'tasks'/f'{i}.json')
        assert r['protocol']==selection['protocol'] and r['step']==selection['step'] and r['task_id']==f'HumanEval/{i}'
        if r['replay_control'] is not None:
            assert all(r['replay_control'].values());anchors.add(i)
        baseline=read(ROOT/'evaluations/m3_humaneval_mixed_kv_v1/humaneval'/f'{i}.json')['groups']
        n,c,b=baseline['native']['answer_ids'],baseline['converted']['answer_ids'],r['student']['answer_ids']
        agreement['old_first']+=n[:1]==c[:1]
        agreement['new_first']+=n[:1]==b[:1]
        agreement['new_all']+=n==b
        orig=int(r['original_pass']);nat=int(r['native_pass'])
        group={(1,1):'both',(1,0):'native_only',(0,1):'old_only',(0,0):'neither'}[nat,orig]
        historical_exclusive[group]['total']+=1
        historical_exclusive[group]['new_pass']+=int(r['student']['execution']['pass@1'])
        rows.append(dict(task_id=r['task_id'],old=int(r['original_pass']),new=int(r['student']['execution']['pass@1']),native=int(r['native_pass']),
                         finish=r['student']['finish_reason']))
    assert anchors=={0,1,2,3,4,5,79}
    totals={k:sum(r[k] for r in rows) for k in ('old','new','native')}
    if (totals['old'],totals['native'])!=(44,71):raise ValueError(totals)
    paired={}
    for b,a in [('old','new'),('native','new')]:
        gain=[r['task_id'] for r in rows if r[a] and not r[b]]
        loss=[r['task_id'] for r in rows if r[b] and not r[a]]
        d=[r[a]-r[b] for r in rows]
        rng=random.Random(329)
        draws=sorted(sum(rng.choices(d,k=len(d)))/len(d) for _ in range(20000))
        n=len(gain)+len(loss)
        p=min(1.,2*sum(math.comb(n,k) for k in range(min(len(gain),len(loss))+1))/2**n)
        paired[b]=dict(gain=gain,loss=loss,bootstrap_95pp=[100*draws[499],100*draws[19499]],mcnemar_p=p)
    with (OUT/'paired.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    weights=read(TRAIN/'backbones_before.json')
    after={key:dict(size=Path(key).stat().st_size,sha256=sha256_file(Path(key))) for key in weights}
    (OUT/'backbones_after.json').write_text(json.dumps(after,indent=2)+'\n')
    assert after==weights
    vals=[read(TRAIN/f'validation_{s}.json') for s in spec['steps']]
    picked=max(vals,key=lambda v:(v['passed'],-v['mean_kl'],-v['step']))
    assert picked['step']==selection['step']
    summary=dict(totals=totals,paired=paired,historical_groups=historical_exclusive,token_agreement=agreement,replayed=sorted(anchors),selected_step=selection['step'],
                 unchanged_weight_files=len(after),unchanged_parameter_tensors=completed['unchanged_parameter_tensors'],
                 gap=totals['native']-totals['new'],original_gap_closed=(totals['new']-44)/27)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
    lines=['# M3/P4 转换器原生行为蒸馏实验','',
           f"同一批 164 道 HumanEval 题的上游 token、下游本地指令、512 token 贪心预算和隔离评分器均沿用基准。新转换器通过 {totals['new']} 题，原转换器 44 题，原生 KV 71 题。",'',
           '| 交接方式 | 通过数 | pass@1 |','|---|---:|---:|']
    for k,label in [('old','旧转换 KV'),('new','经验证集选择的转换 KV'),('native','原生 KV')]:
        lines.append(f"| {label} | {totals[k]}/164 | {100*totals[k]/164:.2f}% |")
    lines+=['',f"相对旧转换器，{len(paired['old']['gain'])} 题改对、{len(paired['old']['loss'])} 题改错。相对原生 KV，新转换器独自通过 {len(paired['native']['gain'])} 题，原生独自通过 {len(paired['native']['loss'])} 题。",'',
            f"在原先仅原生通过的 {historical_exclusive['native_only']['total']} 题中，新转换器通过 {historical_exclusive['native_only']['new_pass']} 题。原先仅旧转换器通过的 {historical_exclusive['old_only']['total']} 题中保住 {historical_exclusive['old_only']['new_pass']} 题。与原生首个生成 token 一致的题数由 {agreement['old_first']}/164 变为 {agreement['new_first']}/164，其中新转换器与原生的整段输出 token 完全一致 {agreement['new_all']} 题。首 token 一致只反映输出起点。",'',
            '## 训练与选择','', 
            '两端基座冻结，仅训练原有转换器。教师为 0.6B 对同一段前缀的原生运行。损失由实际代码位置的教师输出分布、末层状态与逐层归一化 KV 误差构成。在已有的 900 个训练函数上补训，三分之四的更新使用原生模型的生成轨迹，其余在参考函数体轨迹上对齐教师。','',
            '| 步数 | MBPP 验证通过数 | 原生生成轨迹平均 KL |','|---:|---:|---:|']
    for v in vals:lines.append(f"| {v['step']} | {v['passed']}/{v['eligible']} | {v['mean_kl']:.4f} |")
    lines+=['',f"优先按独立 MBPP 验证集的执行通过数选择，同分时选更小的 KL，最终为第 {picked['step']} 步。HumanEval 测试时只向 Receiver 传递转换 KV，推理阶段不使用目标端原生 KV 或参考代码。",'',
            f"两端模型共 {len(weights)} 份权重文件在实验前后 SHA-256 全部一致。7 道预先指定的回放题上，旧转换与原生两种条件的生成 token 都与归档逐个相同。",'',
            '[逐题配对](./paired.csv) · [逐题代码](./tasks/) · [配对区间与改对改错题号](./summary.json) · [训练协议](../../outputs/m3_native_kv_distill_v1/protocol.json)']
    (OUT/'实验结果.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='paired'},ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--export',action='store_true')
    if parser.parse_args().export:export_renderer()
    else:summarize()

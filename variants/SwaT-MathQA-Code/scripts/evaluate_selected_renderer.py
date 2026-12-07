"""Run a selected portable renderer on the fixed M3/P4 HumanEval prefixes and verify its paired scores."""
import argparse
import csv
import json
import time
from pathlib import Path

import torch

import distill_native_receiver as first
from distill_native_receiver import ev, flow, h, mixed, read, write
from report_native_distillation import sha256_file


def paths(run):
    if run != Path(run).name:
        raise ValueError('Use a local experiment directory name')
    return h.ROOT/'outputs'/run, h.ROOT/'evaluations'/run


@torch.no_grad()
def evaluate(run, shard, shards, deadline, limit=164):
    train, out = paths(run)
    selected = read(train/'complete.json')
    spec = read(train/'protocol.json')
    assert selected['protocol'] == flow.digest(spec)
    selected_file = train/'selected/renderer.pt'
    assert ev.sha(selected_file) == selected['selected_sha']
    m = first.Models()
    m.net, pack = h.load_renderer_checkpoint(selected_file, 'cuda')
    assert pack['run_signature'] == selected['protocol'] and m.net.token_alignment == 'native'
    del pack
    if 'parent_run' in selected:
        parent_train, _ = paths(selected['parent_run'])
    else:
        parent_train = (h.ROOT/'outputs/m3_docstring_distill_v2') if 'feedback' in selected else first.TRAIN
    parent_eval = h.ROOT/'evaluations'/parent_train.name
    parent_path = parent_train/'selected/renderer.pt'
    if 'parent_run' in selected:
        assert ev.sha(parent_path) == spec['parent_sha']
    parent, _metadata = h.load_renderer_checkpoint(parent_path, 'cuda')
    del _metadata
    prompts = read(flow.FIRST/'prompts.json')
    regions = read(mixed.OUT/'regions.json')['aligned']
    refs = ev.records()
    for i in range(shard, min(len(refs),limit), shards):
        path = out/'tasks'/f'{i}.json'
        if path.exists():
            assert read(path)['selected_sha'] == selected['selected_sha']
            continue
        if time.time() > deadline-80:
            raise TimeoutError('Reservation ending')
        p = prompts[i]
        old = read(flow.FIRST/'humaneval'/f'{i}.json')
        e = dict(prefix=p['sender_ids'], extra=old['sender_generated_ids'], virtual=p['virtual'], causal=p['causal'])
        assert flow.digest(e['prefix']) == regions[str(i)]['prefix_digest']
        assert flow.digest(e['extra']) == regions[str(i)]['generation_digest']
        source = m.upstream(e, incremental=True)
        ans = first.answer(m, m.converted(e,source), p['receiver_ids'])
        ans['execution'] = h.score(refs[i], h.source_prompt(refs[i]), ans['prediction'], m.probe)
        ref = read(first.EVAL/'tasks'/f'{i}.json')
        control = None
        if i in (0,1,2,3,4,5,79):
            cache = h.convert(m.sender,m.receiver,parent,source,e['prefix']+e['extra'],e['virtual'],e['causal'])[0]
            baseline = read(parent_eval/'tasks'/f'{i}.json')
            control = first.answer(m, cache, p['receiver_ids'])['answer_ids'] == baseline['student']['answer_ids']
            assert control, i
        write(path, dict(task_id=refs[i]['task_id'], protocol=selected['protocol'], selected_sha=selected['selected_sha'],
                         student=ans, original_pass=ref['original_pass'], native_pass=ref['native_pass'],
                         round1_pass=ref['student']['execution']['pass@1'], parent_replay=control))
    m.verify_frozen()


def report(run):
    train, out = paths(run)
    selected = read(train/'complete.json')
    expected = selected['selected_sha']
    assert sha256_file(train/'selected/renderer.pt') == expected
    rows, anchors = [], []
    for i in range(164):
        r = read(out/'tasks'/f'{i}.json')
        assert (r['selected_sha'], r['protocol'], r['task_id']) == (expected, selected['protocol'], f'HumanEval/{i}')
        assert r['student']['execution']['pass@1'] in (0,1)
        if r['parent_replay'] is not None:
            assert r['parent_replay']
            anchors.append(i)
        second=read(h.ROOT/'evaluations/m3_docstring_distill_v2/tasks'/f'{i}.json')
        rows.append(dict(task_id=r['task_id'], original=int(r['original_pass']), round1=int(r['round1_pass']),
                         round2=int(second['student']['execution']['pass@1']),
                         selected=int(r['student']['execution']['pass@1']), native=int(r['native_pass'])))
    assert anchors==[0,1,2,3,4,5,79]
    totals={k:sum(r[k] for r in rows) for k in ('original','round1','round2','selected','native')}
    assert (totals['original'],totals['round1'],totals['round2'],totals['native'])==(44,54,64,71)
    checksums=read(first.TRAIN/'backbones_before.json')
    after={name:dict(size=Path(name).stat().st_size,sha256=sha256_file(Path(name))) for name in checksums}
    assert after == checksums
    write(out/'backbones_after.json',after)
    with (out/'paired.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    changes={k:dict(gained=[r['task_id'] for r in rows if r['selected'] and not r[k]],
                    lost=[r['task_id'] for r in rows if not r['selected'] and r[k]]) for k in ('original','round1','round2','native')}
    write(out/'summary.json',dict(totals=totals,changes=changes,anchors=anchors,matching_backbone_files=len(after),
                                 selected_sha=expected,gap_to_native=totals['native']-totals['selected'],
                                 target_minimum=68,target_met=totals['selected']>=68))
    from audit_code_body_overlap import main as audit_overlap
    audit_overlap()
    overlap=read(first.EVAL/'body_overlap/summary.json')
    name='按训练程序执行结果补训的转换器' if 'feedback' in selected else '逐层状态转换器'
    if 'rule_pairs' in selected:
        name='按成对代码约束补训的转换器'
    if 'mutations' in selected:
        name='按单处代码改动的执行结果补训的转换器'
    if 'magnitude_fit' in selected:
        name='前缀幅值校准转换器'
    if 'strong_labels' in selected:
        name='按冻结 4B 教师的正确程序补训的转换器'
    if 'residual_parameters' in selected:
        name='双代码语料逐层残差转换器'
    details=[f'# M3/P4 {name}的 HumanEval 全量结果','',
             f"在同一段上游输入和同一条下游指令下，本轮转换 KV 通过 {totals['selected']}/164，原生 KV 通过 {totals['native']}/164。",'',
             '| 前缀 | 通过题数 | pass@1 |','|---|---:|---:|']
    for key,label in (('original','原转换器'),('round1','首轮行为蒸馏'),('round2','带示例代码与注意力输出对齐'),('selected',name),('native','原生 KV')):
        details.append(f"| {label} | {totals[key]}/164 | {totals[key]/164:.2%} |")
    details+=['',f"相对 64 题转换器，有 {len(changes['round2']['gained'])} 题改对、{len(changes['round2']['lost'])} 题改错。两端使用原有 Qwen3-4B 和 Qwen3-0.6B，四份模型权重文件前后 SHA-256 一致。七道预定父模型回放题的结果与归档逐 token 相同。",'']
    if 'blend' in selected:
        fit=read(train/'fit.json')
        repeated=read(first.EVAL/'body_overlap/summary.json')['shared_training_mbpp_ids']
        details+=[f"在 {fit['tasks']} 道带示例的 MBPP 训练题的 {fit['token_positions']:,} 个位置上，按层估计接收端状态，使用冻结的逐点投影生成配对的 K 和 V。其中 {repeated} 道原题已用于首轮训练。第 0 层直接从原转换器已有的 token 嵌入计算。转换阶段没有对题目执行接收端的上下文预填充。验证时在原有输出与新估计间选择同一个插值系数。",'',
                  '| 新估计占比 | 独立 MBPP 通过题数 | 教师轨迹 KL |','|---:|---:|---:|']
        for b,v in selected['summary'].items():
            details.append(f"| {float(b):.0%} | {v['passed']}/48 | {v['kl']:.4f} |")
        details+=['',f"按执行通过数优先、同分时按 KL 的预定规则，选中 {selected['blend']:.0%}。各权重在同一批验证题上比较。零插值的 48 段生成均复现首轮输出。"]
    elif 'residual_parameters' in selected:
        val=selected['domain_scores']
        details += [f"固定 64 题父转换器及两端模型，仅训练 {selected['residual_parameters']:,} 个逐层修正参数。MBPP 和另行整理的 {selected['natural_training']} 道 Glaive 训练题各占一半更新。按两个验证集执行通过率的等权平均，选中第 {selected['selection']['step']} 步，MBPP 通过 {val['mbpp']['passed']}/{val['mbpp']['n']}，Glaive 通过 {val['glaive']['passed']}/{val['glaive']['n']}。Glaive 留出题均含至少一个来自源记录的隐藏示例，其余补充用例的期望值来自隔离执行的参考程序。语料与转换器结构在同一轮改变。"]
    elif 'strong_labels' in selected:
        s=selected['strong_labels']
        details += [f"训练时另让冻结 4B 写完整程序，使用原始 MBPP 单测验证。4B 在 {s['total']} 道训练题中通过 {s['strong']} 题，其中 {s['distinct_teacher_successes']} 题由 4B 单独通过。学习这些教师程序的关键代码概率，同时保留父转换器已能解决的题。70 道独立验证题使用与部署一致的逐 token 回放，选中第 {selected['selection']['step']} 步。HumanEval 推理仍沿用同一份上游分析，4B 教师的额外程序只在训练期间使用。"]
    elif 'magnitude_fit' in selected:
        best=selected['mode'];v=selected['summary'][best]
        details += [f"在 344 道 MBPP 训练题上拟合每层、每个头的 K/V 幅值。输入来自上游 KV、转换器已经使用的 token 嵌入和前缀长度。部署时无需同题原生 KV。按 70 道 MBPP 验证题的执行结果选择 {best}，通过 {v['passed']}/70。"]
    elif 'mutations' in selected:
        step=selected['selection']['step']
        val=read(train/f'validation_{step}.json')
        details += [f"在 {selected['mutations']['with_mutations']} 道 MBPP 训练题上生成 {selected['mutations']['edits']} 个程序变体。每个变体只改一处代码，参考程序通过单测，变体触发断言失败。在相同代码前缀下提高参考 token 相对于出错 token 的概率，同时约束实现位置中较大的读取偏差。按部署时的逐 token 上游回放在 70 道 MBPP 验证题上选中第 {step} 步，通过 {val['passed']}/70，其中增补的 23 题通过 {val['extra_passed']} 题。"]
    elif 'rule_pairs' in selected:
        step = selected['selection']['step']
        probe = read(train/f'validation_{step}.json')
        details += [f"从程序执行反馈转换器继续训练。用 {selected['rule_pairs']} 对互斥规则监督相同代码历史下第一个不同实现 token 的选择，并保留原有 MBPP 任务的代码监督。按独立 MBPP 验证结果选中第 {step} 步，通过 {probe['passed']}/47 题。额外留出的 {selected['heldout_pairs']} 对规则中，在两种输入下均偏好各自正确 token 的有 {probe['both']} 对。这项固定历史偏好测量与整段代码的执行通过数分别统计。"]
    elif 'feedback' in selected:
        details += [f"从通过 64 题的转换器开始，在 {selected['feedback']['total']} 道 MBPP 训练题上执行程序，使用通过原始断言的代码监督转换器，并比较同题通过与失败的生成。采样只用于构建训练资料。按 47 道排除参考函数体结构重合的 MBPP 验证题选中第 {selected['selection']['step']} 步。部署权重已逐 token 复现全部 48 段选定的验证输出。"]
    else:
        details += [f"只更新逐层状态估计的线性映射，冻结原转换器和两端模型。加入原生下一 token 的词表分布、首个分歧位置的候选间隔，以及训练期间的 K/V 和层组替换监督。本轮更新排除了已发现参考函数体结构重合的训练记录；底层初始化继承了先前训练。按排除匹配后的 47 道独立 MBPP 的通过数和 KL 选择第 {selected['selection']['step']} 步。导出的转换器已复现全部 48 段选定的验证输出。"]
    if any(key in selected for key in ('mutations','magnitude_fit','strong_labels','residual_parameters')):
        details+=['','70 道验证题包括原有 47 题和增补 23 题。增补题中 12 道曾用于更早的 32 题验证，另外 11 道在核查的旧训练及验证集合中均未匹配。23 道均未匹配已核查的训练题号或规范化参考函数体。[验证题来源核对](../../outputs/m3_mutation_distill_v7/additional_validation/prior_use_audit.json)']
    details+=['',f"剔除参考函数体在局部标识符改名后与训练或验证记录结构重合的 6 题，本轮为 {overlap['scores'][run]['unflagged']}/158，原生为 {overlap['scores']['native']['unflagged']}/158。"]
    details+=['','HumanEval 使用历史上游生成 token 的逐步回放、512 token 贪心解码和相同隔离评分器。每题只用选中的转换 KV 生成一次。','',
              '[逐题对照](./paired.csv) · [代码和运行异常](./tasks/) · [检查点及验证记录](../../outputs/'+run+'/complete.json) · [转换器权重](../../outputs/'+run+'/selected/renderer.pt)']
    (out/'实验结果.md').write_text('\n'.join(details)+'\n')
    print(json.dumps(totals))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('test','report'))
    p.add_argument('run')
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--shards',type=int,default=1)
    p.add_argument('--deadline',type=float,default=0.)
    p.add_argument('--limit',type=int,default=164)
    a=p.parse_args()
    if a.mode=='report':report(a.run)
    else:evaluate(a.run,a.shard,a.shards,a.deadline,a.limit)

"""Summarize rule-paired observations, preserving which donor carried which rule."""
import csv
import json
import statistics
from pathlib import Path

OUT=Path(__file__).resolve().parents[1]/'evaluations/m3_constraint_pairs_v1'
def read(p):return json.loads(p.read_text())

def collect():
    tasks={}
    protocol=read(OUT/'protocol.json')
    import hashlib
    expected=hashlib.sha256(json.dumps(protocol,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    for cfg in read(OUT/'contracts.json'):
        i=cfg['id'];t=read(OUT/'tasks'/f'{i}.json')
        assert t['id']==i and t['protocol']==expected and len(t['controlled'])==56 and all(len(x['readouts'])==2 for x in t['natural'].values())
        tasks[i]={'controlled':{(r['base'],r['donor'],r['area']):r for r in t['controlled']},
                  'natural':{r['base']:r for s in t['natural'].values() for r in s['readouts']}}
    return tasks


def pure(task,arm,base):
    return task['controlled'][(base,base,'pure')] if arm=='controlled' else task['natural'][base]


def matched(task,base,donor,area):
    if base==donor:
        return pure(task,'controlled',base)
    return task['controlled'][(base,donor,area)]


def metric(r,key,side):
    if key in ('execution','witness'):return bool(r[key][side]['pass@1'])
    field,which=key.split('.')
    return r[field][which+'_B_minus_A']*(1 if side=='B' else -1)>0

def endpoints(tasks):
    detail=[]
    summary=[]
    for arm in ('controlled','natural'):
        for src in 'NC':
            for key in ('code.first','code.sequence','direct.first','direct.sequence','witness','execution'):
                pair_count=single_count=0
                for i,t in tasks.items():
                    rs=[pure(t,arm,src+s) for s in 'AB']
                    hits=[metric(r,key,s) for r,s in zip(rs,'AB')]
                    pair_count+=all(hits);single_count+=sum(hits)
                    detail.append(dict(task=i,arm=arm,source=src,metric=key,A_correct=hits[0],B_correct=hits[1],both=all(hits)))
                summary.append(dict(arm=arm,source=src,metric=key,both=pair_count,variants=single_count))
    return detail,summary

def transfers(tasks):
    rows=[]
    for i,t in tasks.items():
        for base_type in 'NC':
            for s,other in [('A','B'),('B','A')]:
                base=base_type+s
                for donor_type in 'NC':
                    for area,ctrl in [('analysis','analysis_control'),('all_mentions','mentions_control')]:
                        row=dict(task=i,home=base,donor_type=donor_type,area=area)
                        for a,label in ((area,'target'),(ctrl,'control')):
                            before=matched(t,base,donor_type+s,a)
                            after=matched(t,base,donor_type+other,a)
                            for key in ('code','direct'):
                                l0=before[key]['first_B_minus_A'];l1=after[key]['first_B_minus_A']
                                sign=1 if other=='B' else -1
                                row[label+'_'+key+'_shift']=(l1-l0)*sign
                                row[label+'_'+key+'_eligible']=l0*sign<0
                                row[label+'_'+key+'_flip']=l0*sign<0 and l1*sign>0
                            for key in ('witness','execution'):
                                row[label+'_'+key+'_eligible']=bool(before[key][s]['pass@1'])
                                row[label+'_'+key+'_flip']=bool(before[key][s]['pass@1'] and after[key][other]['pass@1'])
                        rows.append(row)
    agg=[]
    for home in 'NC':
        for donor in 'NC':
            for area in ('analysis','all_mentions'):
                rr=[r for r in rows if r['home'][0]==home and r['donor_type']==donor and r['area']==area]
                assert len(rr)==16
                for key in ('code','direct','witness','execution'):
                    item=dict(home=home,donor=donor,area=area,metric=key)
                    for name in ('target','control'):
                        item[name+'_eligible']=sum(r[name+'_'+key+'_eligible'] for r in rr)
                        item[name+'_flips']=sum(r[name+'_'+key+'_flip'] for r in rr)
                    if key in ('code','direct'):
                        field='target_'+key+'_shift';ctrl='control_'+key+'_shift'
                        item['median_shift']=statistics.median(r[field] for r in rr)
                        item['positive_shift']=sum(r[field]>0 for r in rr)
                        item['median_shift_minus_control']=statistics.median(r[field]-r[ctrl] for r in rr)
                    agg.append(item)
    return rows,agg

def native_positive(rows):
    output=[]
    keyed={(r['task'],r['home'],r['donor_type'],r['area']):r for r in rows}
    for area in ('analysis','all_mentions'):
        for key in ('code','direct','witness','execution'):
            for strict in (False,True):
                subset=[r for r in rows if r['home'][0]=='N' and r['donor_type']=='N' and r['area']==area and r['target_'+key+'_flip'] and (not strict or not r['control_'+key+'_flip'])]
                converted=[keyed[r['task'],r['home'],'C',area] for r in subset]
                output.append(dict(area=area,metric=key,exclude_native_control_flips=strict,
                    native_positive=len(subset),converted_same_rule_correct=sum(r['target_'+key+'_eligible'] for r in converted),
                    converted_flip=sum(r['target_'+key+'_flip'] for r in converted),
                    converted_control_flip=sum(r['control_'+key+'_flip'] for r in converted),
                    native_ids=' '.join(str(r['task'])+r['home'][1] for r in subset),
                    converted_flip_ids=' '.join(str(r['task'])+r['home'][1] for r in converted if r['target_'+key+'_flip'])))
    return output


def write_csv(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,keys)
        w.writeheader();w.writerows(rows)

def markdown(tasks,ends,aggs):
    tab={(e['arm'],e['source'],e['metric']):e for e in ends}
    lines=['# M3/P4 约束 A/B 与局部 KV 替换实测','',
           '8 对受控的 HumanEval 衍生题，每对两种互斥规则。下游为 Qwen3-0.6B，上游为 Qwen3-4B，沿用对齐提示组 44/164 的 1,350 步 prefill 分支权重，输入为含分析的完整 KV。','',
           '## 整份 KV 的结果','',
           '分母 8 表示两版均正确的题对数。括号内是分母 16 的单版本正确数。“代码选择”与“直接问答”分别比较两个预设候选首个不同 token 的 logit。“自由单例”执行区分 A/B 的输入，“自由全测”执行每版全部 3 至 4 个自定义用例。','',
           '| 上游分析 | KV 来源 | 代码选择 | 直接问答 | 自由单例 | 自由全测 |','|---|---|---:|---:|---:|---:|']
    arms=[('controlled','固定文本'),('natural','4B 自由生成')]
    for arm,arm_name in arms:
        for src,src_name in [('N','原生'),('C','转换')]:
            row=[arm_name,src_name]
            for m in ('code.first','direct.first','witness','execution'):
                v=tab[arm,src,m];row.append(f"{v['both']}/8（{v['variants']}/16）")
            lines.append('| '+' | '.join(row)+' |')
    labels={30:'零是否保留',15:'逗号或冒号',79:'db 或 xy 标记',96:'素数上界含等号',85:'偶或奇下标',133:'向上或向下取整',24:'最大或最小因子',153:'平局取首或末'}
    def symbols(t,arm,src,k):
        return ''.join(s for s in 'AB' if metric(pure(t,arm,src+s),k,s)) or '—'
    lines+=['','## 逐题结果','','AB 表示两版均正确。A 或 B 表示仅相应一版正确，— 表示两版均未正确。每格按“代码选择 / 自由全测”排列。','','| 规则对 | 固定分析原生 | 固定分析转换 | 自由分析原生 | 自由分析转换 |','|---|---|---|---|---|']
    for i,t in tasks.items():
        cols=[symbols(t,a,src,'code.first')+' / '+symbols(t,a,src,'execution') for a,_ in arms for src in 'NC']
        lines.append('| '+str(i)+' '+labels[i]+' | '+' | '.join(cols)+' |')
    lines+=['','## 跨规则局部替换','','每行含 8 题 × 2 个方向。固定底座，比较同一种来源的供体携带本规则和相反规则时的输出。翻转要求同规则供体时偏好底座规则、换相反规则供体后偏好相反规则。分母仅计同规则供体时偏好正确的方向。正向位移按全部 16 个方向计，两种统计分母不同。','','| 底座 | 供体 | 替换范围 | 关键代码翻转 | 等长对照翻转 | 偏好向供体移动 | 向供体移动的中位数（logit） |','|---|---|---|---:|---:|---:|---:|']
    for r in aggs:
        if r['metric']!='code':continue
        lines.append(f"| {r['home']} | {r['donor']} | "+('分析规则句' if r['area']=='analysis' else '全部显式规则和例句')+f" | {r['target_flips']}/{r['target_eligible']} | {r['control_flips']}/{r['control_eligible']} | {r['positive_shift']}/16 | {r['median_shift']:+.2f} |")
    lines+=['','## 约束传递与程序执行','',
            '4B 自由写分析时，两种 KV 在相同的 7/8 对题上都随规则翻转关键代码选择。自由写完整函数并通过两版所有用例的题数，原生为 4/8，转换为 2/8。额外的自然语言二选一在两种 KV 下都只有 2/8，因此单凭这个问答探针的失败很难定位转换器。','',
            '- 第 30 题把是否保留零写入题面、示例及分析。转换 KV 下，A 版写出严格大于，B 版写出大于等于，两版完整代码在固定和自由分析下均通过。函数名经过中性化，结果对应本轮改写的任务。[第 30 题](./tasks/30.json)',
            '- 第 79 题在固定分析下，转换 KV 生成的 A 版只在结尾拼接 db，B 版只在结尾拼接 xy；两版均未满足首尾同时添加。关键代码探针测的是标记内容，对首尾位置约束的可读性还需另设探针。[第 79 题](./tasks/79.json)',
            '- 第 15 题在固定分析下，转换 KV 能在给定代码前缀时分别选中逗号、冒号，自由写代码时两次却都用空字符串连接数字。原生 KV 的逗号版本也因多加空格未通过。[第 15 题](./tasks/15.json)','',
            '在原生底座上，只换分析规则句，原生供体带来的关键选择翻转为 1/14，转换供体为 2/14。改换全部显式规则与例句后，原生供体能翻转的 11 个方向（跨 6 对题），换成转换供体在同样 11 个方向全部翻转。进一步看自由代码，在原生供体能将整段程序从通过本版变为通过相反版的 9 个方向中，转换供体在相同的 7 个方向也能做到，对应等长对照为 0。其余两个方向使用同规则转换供体时就未通过本版，无法做同样的通过到通过比较。[逐方向阳性对照](./native_positive_controls.csv)','',
            '这些干预表明，至少一部分规则信息确实存在于转换 KV 中，并可被下游用于改写可执行程序。单独补一处分析语句通常不足以让规则翻转。已有结果保留了复合规则可能只传下一部分、或完整生成时使用不稳定这两种解释。',
            '','## 实验口径','',
            '- N 为 0.6B 对相同上游 token 的原生 prefill。C 为冻结转换器输出的 0.6B 形状 KV。两条路径都接相同的下游 P4 局部指令。代码探针沿用原 P4 下游提示。直接问答探针另换为同一条针对性问题，仅比较两个备选答案。',
            '- 固定文本组按原 P4 系统提示渲染上游题面，随后让 4B 逐 token 读入规定的复述和分析。A/B 在原题、复述和分析中同步修改，所有 token 位置对齐。自由分析组由 4B 从同一题面贪心生成复述和分析，不做跨题 KV 拼接。',
            '- 两种替换范围分别为分析中的规则句，以及原题和复述中的规则句、对应例句和分析规则句的并集。等长对照取附近的其他相同 token，同一位置即使文本相同也可能已编码上文信息。替换覆盖全部 28 层的 K 和 V，交接点之后重新计算。',
            '- 每种代码结果在隔离评测器内分别执行 A 版和 B 版答案检查。接收端自由生成最多 512 token，贪心、BF16。候选代码使用等 token 长度的 A/B 写法。另保存完整候选续写对数概率差，预定主指标为首个分歧 token 的 logit 差。',
            '- 每题 56 个受控条件（包含 4 个原样替换）及 4 个真实生成分析的端点。共 480 条条件记录。分母 8 是规则题对数，同题多个替换方向不作为独立题数。',
            '- 本组为构造的机制诊断题对，函数名与例子作了受控修改，结果仅对应本组规则和用例。转换器还读取 Receiver 端的同序列 token 嵌入，本实验不能区分约束是经上游隐藏状态还是该嵌入通路进入转换 KV。','',
            '[输入、用例和候选续写](./contracts.json) · [完整逐条件数据](./all_conditions.csv) · [原生供体阳性对照](./native_positive_controls.csv) · [带生成代码的逐题 JSON](./tasks/)']
    (OUT/'实验结果.md').write_text('\n'.join(lines)+'\n')
    
    
def report():
    tasks=collect()
    detail,ends=endpoints(tasks)
    transfers_raw,aggs=transfers(tasks)
    write_csv(OUT/'paired_readouts.csv',detail)
    write_csv(OUT/'paired_transplants.csv',transfers_raw)
    write_csv(OUT/'transplant_summary.csv',aggs)
    write_csv(OUT/'native_positive_controls.csv',native_positive(transfers_raw))
    write_csv(OUT/'endpoint_summary.csv',ends)
    rows=[]
    for i,t in tasks.items():
        for arm,records in [('controlled',t['controlled'].values()),('natural',t['natural'].values())]:
            for r in records:
                row={k:r[k] for k in ('base','donor','area','finish')}
                row.update(task=i,arm=arm)
                for k in ('code','direct'):
                    row.update({k+'_'+k2:v for k2,v in r[k].items()})
                for k in ('witness','execution'):
                    row.update({k+'_'+s:r[k][s]['pass@1'] for s in 'AB'})
                rows.append(row)
    assert len(rows)==480
    write_csv(OUT/'all_conditions.csv',rows)
    markdown(tasks,ends,aggs)
    return ends,aggs

if __name__=='__main__':
    e,a=report()
    for r in e:
        print(r['arm'],r['source'],r['metric'],r['both'],r['variants'])
    for r in a:
        if r['metric']=='code':print(r)

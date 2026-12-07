"""Run the frozen experiment stack from any host directory."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

REPLAY = Path(__file__).resolve().parent
ROOT = REPLAY.parents[1]
ASSETS = Path(os.getenv('SWAT_REPLAY_ASSETS', ROOT/'reproduction'/'local-assets')).expanduser().resolve()
CATALOG = json.loads((REPLAY / 'catalog.json').read_text())
VIRTUAL = Path('/mnt/hd2/lewis')
PYTHON = VIRTUAL / 'SwaTReproduction/env3.10/bin/python'

def verify(deep):
    manifest = json.loads((ROOT/'weights/manifest.json').read_text())
    entries = {e['path']: e for e in manifest['entries']}
    experiments = json.loads((ROOT/'weights/experiments.json').read_text())
    for key, item in CATALOG.items():
        for name in item['models']:
            rel = experiments[key]['models'][name]
            if rel not in entries or (ROOT/rel).stat().st_size != entries[rel]['file_bytes']:
                raise SystemExit(f'检查点缺失或未下载：{rel}')
    if deep:
        subprocess.run([sys.executable, str(ROOT/'tools/verify_included_weights.py')], check=True)
    print(f"核对了 {len(CATALOG)} 个实验入口。")


def mount_inputs():
    mounts = {}
    def bind(src, target):
        mounts[str(target)] = str(src)
    # Large local environments, base models and task/teacher data are external assets.
    ws = ASSETS/'workspace'
    shared = ['SwaTReproduction/env3.10', 'SwaTReproduction/models', 'SwaTReproduction/datasets',
              'Subproblem4UnifiedReproduction/data', 'Subproblem4UnifiedReproduction/datasets',
              'SwaT-Code/data', 'SwaT-MathQA-Code/data', 'huggingface-cache/datasets',
              'SwaTReproduction/outputs/subproblem4_original_recipe/m*_qwen*/traces',
              'SwaT-MathQA-Code/outputs/m3_strong_code_teacher_v9/teacher',
              'SwaT-MathQA-Code/outputs/m3_mutation_distill_v7/validation_sender']
    for pattern in shared:
        for src in ws.glob(pattern):
            bind(src, VIRTUAL/src.relative_to(ws))
    bind(ASSETS/'runtime/c2c', '/mnt/hd/lewis/conda-envs/c2c')
    for project in ['SwaTReproduction','ReproductionGitRepositories/SwaT-Reproduction']:
        for name in ['multiagent','scripts','assets']:
            bind(ROOT/name, VIRTUAL/project/name)
    for name in ['SwaT-Code','SwaT-MathQA-Code']:
        for directory in ['scripts','configs']:
            bind(ROOT/'variants'/name/directory,VIRTUAL/name/directory)
    bind(REPLAY/'t2t-experiments', VIRTUAL/'diagnostics/multi_method_20261121/sources/t2t-experiments')
    cur = ROOT/'reproduction/current'
    for unified in [Path('/home/lewis/Subproblem4UnifiedReproduction'),VIRTUAL/'Subproblem4UnifiedReproduction']:
        bind(REPLAY/'unified', unified/'scripts')
        for name in ['configs','vendor']:
            bind(cur/name, unified/name)
    bind(ROOT/'reproduction/prompts/提示词模板.zip','/home/lewis/DenseLatentCommunication/提示词模板.zip')
    bind(REPLAY, '/swat-tools')
    bind(REPLAY/'catalog.json','/swat-catalog.json')
    recipes = [(REPLAY/'recipes/original', 'SwaTReproduction/outputs/subproblem4_original_recipe'),
               (ROOT/'variants/SwaT-MathQA-Code/recipes','SwaT-MathQA-Code/outputs')]
    for base, target in recipes:
        for src in base.rglob('*.json'):
            bind(src, VIRTUAL/target/src.relative_to(base))
    exported = json.loads((ROOT/'weights/experiments.json').read_text())
    for method,item in CATALOG.items():
        for name, target in item['models'].items():
            bind(ROOT/exported[method]['models'][name], VIRTUAL/Path(target).relative_to('workspace'))
        for target in item['results']:
            src = ROOT/'results'/item['folder']/Path(target).name
            if src.is_dir():
                bind(src, VIRTUAL/Path(target).relative_to('workspace'))
    args = []
    for target,src in mounts.items():
        args.extend(['--ro-bind',src,target])
    return args


def inside(args, cmd, output=None):
    if not shutil.which('bwrap'):
        raise SystemExit('运行历史环境需要 Linux bubblewrap（bwrap）。')
    ws = ASSETS/'workspace'
    if not (ws/'SwaTReproduction/env3.10/bin/python').is_file():
        raise SystemExit('缺少包内的 Python 环境。')
    # All historical project paths are mounted from this package. Only /output and
    # private temporary files are writable. Grading runs in independent namespaces.
    with tempfile.TemporaryDirectory(prefix='swat-runtime-') as temp:
        binds = ['bwrap','--die-with-parent','--tmpfs','/']
        for system_path in ('/usr','/bin','/sbin','/lib','/lib64','/etc','/sys','/opt/cuda','/run/nvidia-persistenced','/run/nvidia'):
            if Path(system_path).exists():
                binds.extend(['--ro-bind',system_path,system_path])
        binds += ['--dev-bind','/dev','/dev','--proc','/proc','--tmpfs','/tmp',
                 *mount_inputs(),
                 '--bind',temp,'/scratch','--chdir',str(VIRTUAL)]
        if output is not None:
            binds.extend(['--bind',str(output),'/output'])
        env = dict(os.environ, HOME='/scratch',HF_HOME='/scratch/hf',XDG_CACHE_HOME='/scratch/cache',
                   HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1',
                   PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',PYTHONPATH='/swat-tools',
                   SWAT_GRADING_SOCKET='/scratch/grader.sock',
                   MULTIKV_MODELS_ROOT=str(VIRTUAL/'SwaTReproduction/models'),
                   MULTIKV_DATASETS_ROOT=str(VIRTUAL/'SwaTReproduction/datasets'),
                   MULTIKV_SCRATCH_ROOT='/scratch',TMPDIR='/tmp',PYTHONUNBUFFERED='1')
        for key in ('PYTHONHOME','VIRTUAL_ENV','CONDA_PREFIX'):
            env.pop(key,None)
        if args.gpu is not None:
            gpu = args.gpu
            if gpu.isdecimal():
                gpu = subprocess.check_output(
                    ['nvidia-smi','--id='+gpu,'--query-gpu=uuid','--format=csv,noheader'],
                    text=True).strip()
            env['CUDA_VISIBLE_DEVICES'] = gpu
        elif 'CUDA_VISIBLE_DEVICES' not in env:
            env['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
        socket_path = Path(temp)/'grader.sock'
        with subprocess.Popen([sys.executable,'-I',str(REPLAY/'score_server.py'),str(socket_path), str(ASSETS/'runtime/c2c')]) as grader:
            try:
                deadline = time.monotonic() + 30
                while not socket_path.exists():
                    if grader.poll() is not None or time.monotonic() >= deadline:
                        raise RuntimeError('HumanEval 评分服务启动失败。')
                    time.sleep(0.02)
                subprocess.run(binds + ['--',str(PYTHON),*cmd],env=env,check=True)
            finally:
                grader.terminate()

def main():
    p=argparse.ArgumentParser(description='SwaT 离线迁移包')
    sub=p.add_subparsers(dest='action',required=True)
    sub.add_parser('list',help='列出实验代号及检查点')
    v=sub.add_parser('check',help='核对迁移后的文件与结果');v.add_argument('--sha256',action='store_true')
    raw=sub.add_parser('python',help='从包内环境运行 Python，可以从标准输入读取代码')
    raw.add_argument('--gpu',help='可见 CUDA 卡')
    raw.add_argument('arguments',nargs=argparse.REMAINDER)
    tr=sub.add_parser('train',help='用归档配方重新训练，写入独立目录')
    tr.add_argument('method',choices=('original','code','balanced','aime','v9'))
    tr.add_argument('--model',choices=('M1','M2','M3'),default='M3')
    tr.add_argument('--stage',choices=('stage1','stage2'),default='stage2')
    tr.add_argument('--prepare-only',action='store_true')
    tr.add_argument('--gpu')
    tr.add_argument('--out',type=Path,required=True)
    r=sub.add_parser('eval',help='使用包内权重复评，归档保持只读')
    r.add_argument('method',choices=sorted(CATALOG))
    r.add_argument('--model',help='模型名；见 list。AM 与原始方法可选 M1/M2/M3。')
    r.add_argument('--variant',help='协议或测试变体，见对应实验目录的 README')
    r.add_argument('--condition',action='append',help='例如 humaneval:P4、gsm8k:P4、hotpotqa:P3')
    g=r.add_mutually_exclusive_group();g.add_argument('--task',type=int);g.add_argument('--limit',type=int);g.add_argument('--all',action='store_true')
    r.add_argument('--gpu',help='单张 CUDA 卡的序号或 UUID，默认沿用环境')
    r.add_argument('--out',type=Path,required=True,help='新建或空的输出目录')
    t=sub.add_parser('smoke',help='用包内 CPU 执行小规模模型前向并检查隔离评分器')
    t.add_argument('--gpu',default=None,help=argparse.SUPPRESS)
    a=p.parse_args()
    if a.action=='list':
        for key,item in CATALOG.items():
            print(f"{key:12} {item['title']}   {', '.join(item['models'])}")
        return
    if a.action=='check':return verify(a.sha256)
    if a.action=='smoke':return inside(a,['/swat-tools/smoke.py'])
    if a.action=='python':
        argv=a.arguments[1:] if a.arguments[:1]==['--'] else a.arguments
        return inside(a,argv)
    if a.action=='train':
        if a.method in ('aime','v9') and a.model!='M3':p.error('此训练只在 M3 定义。')
        if a.method!='original' and a.stage!='stage2':p.error('只有原始训练有 stage1 入口。')
        out=output_dir(a.out,p)
        spec=dict(method=a.method,model=a.model,stage=a.stage,prepare_only=a.prepare_only)
        (out/'request.json').write_text(json.dumps(spec,indent=2)+'\n')
        return inside(a,['/swat-tools/train.py'],out)
    item=CATALOG[a.method];model=a.model or item['default']
    if model not in item['models']:p.error('模型名无效，可用 '+', '.join(item['models']))
    if item['kind']=='prepared':p.error('V10 只有准备记录，父权重可用 eval v2 加载。')
    if item['kind'] in ('unified','am') and model not in ('M1','M2','M3'):
        p.error('归档的统一测评使用 M1/M2/M3 第二阶段转换器。')
    if a.limit is not None and a.limit<1:p.error('--limit 必须大于零')
    if a.task is not None and a.task<0:p.error('--task 必须非负')
    if item['kind'] in ('am','unified') and a.task is not None:
        p.error('统一评测入口按数据集顺序运行，请用 --limit 或 --all。')
    if a.condition and item['kind'] not in ('unified','am'):
        p.error('此实验的协议由变体固定，请用 --variant 选择。')
    out=output_dir(a.out,p)
    spec=dict(method=a.method,kind=item['kind'],model=model,path=item['models'][model],variant=a.variant,
              condition=a.condition,task=a.task,limit=a.limit,all=a.all,gpu=a.gpu)
    (out/'request.json').write_text(json.dumps(spec,ensure_ascii=False,indent=2)+'\n')
    return inside(a,['/swat-tools/evaluate.py'],out)

def output_dir(path,parser):
    out=path.expanduser().resolve()
    if out==ROOT or (ROOT in out.parents and ROOT/'runs' not in out.parents):
        parser.error('输出请放在包外或 SwaT/runs/ 下。')
    if out.exists() and (not out.is_dir() or any(out.iterdir())):parser.error('请指定空的输出目录。')
    out.mkdir(parents=True,exist_ok=True)
    return out

if __name__=='__main__':
    main()

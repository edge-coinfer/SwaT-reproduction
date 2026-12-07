"""Curate separate Glaive code tasks with literal examples, verified reference programs and source screening."""
import argparse
import ast
import collections
import copy
import hashlib
import json
import random
import re
import subprocess
import textwrap
import warnings
from pathlib import Path

import pyarrow as pa
from audit_code_body_overlap import body
import distill_code_contracts as contracts
import distill_native_receiver as first
import prepare_mutation_sources as cached
from distill_native_receiver import ev, flow, h, read, write

OUT=h.ROOT/'outputs/m3_natural_code_distill_v10'
SEED=202612031
MODULES={'math','statistics','re','string','itertools','functools','collections','operator','heapq','bisect','typing','fractions','decimal','copy','datetime','calendar','unicodedata'}
BLOCKED={'eval','exec','open','__import__','compile','globals','locals','vars','getattr','setattr','delattr','input','print','breakpoint','exit','quit','help','system','popen','hash','id'}
GENERIC={'the','and','for','with','from','into','get','set','has','find','check','test','run','make','my','func','function','example','calculate','compute','convert','show','solve','process','print','value','values','data','list','string','number','result','using','method','code','python'}
SKIP=re.compile(r'\b(?:exploit|attack|malware|weapon|password|shellcode|injection|subprocess|benchmark|humaneval|mbpp|unit tests? for|write a test|database connection)\b',re.I)
FENCE=re.compile(chr(96)*3+r'(?:python(?:3)?|py)?[ \t]*\r?\n(.*?)'+chr(96)*3,re.S|re.I)
COMMENT=re.compile(r'^(?:(?:expected\s+)?(?:output|returns?|result)\s*[:=]?|=>|->)\s*',re.I)


def literal(node,names):
    tree=copy.deepcopy(node)
    class UseConstants(ast.NodeTransformer):
        def visit_Name(self,n):
            return ast.copy_location(ast.parse(repr(names[n.id]),mode='eval').body,n) if n.id in names else n
    value=ast.literal_eval(UseConstants().visit(tree))
    if len(repr(value))>200 or type(value) not in (int,bool,float,str,tuple,list,dict,type(None)):raise ValueError
    return value


def sample_case(call,expected,name,names):
    if not (isinstance(call,ast.Call) and isinstance(call.func,ast.Name) and call.func.id==name and not call.keywords):
        return None
    args=tuple(literal(a,names) for a in call.args)
    return args,literal(expected,names)


def cases(text,name):
    result={};bindings={}
    for line in text.splitlines():
        stripped=line.strip().removeprefix('>>> ').strip()
        if not stripped or len(stripped)>600:continue
        source,sep,comment=stripped.partition('#')
        try:
            stmt=ast.parse(source.strip()).body
            if len(stmt)!=1:continue
            z=stmt[0]
            pair=None
            if isinstance(z,ast.Assign) and len(z.targets)==1 and isinstance(z.targets[0],ast.Name):
                target=z.targets[0].id
                try:bindings[target]=literal(z.value,bindings)
                except (SyntaxError,ValueError,TypeError,KeyError):bindings.pop(target,None)
            elif isinstance(z,ast.Assert) and isinstance(z.test,ast.Compare) and len(z.test.ops)==1 and isinstance(z.test.ops[0],ast.Eq):
                pair=sample_case(z.test.left,z.test.comparators[0],name,bindings)
            elif isinstance(z,ast.Expr) and sep and comment.strip():
                call=z.value
                if isinstance(call,ast.Call) and isinstance(call.func,ast.Name) and call.func.id=='print' and len(call.args)==1:
                    call=call.args[0]
                expected=ast.parse(COMMENT.sub('',comment.strip()),mode='eval').body
                pair=sample_case(call,expected,name,bindings)
            if pair is not None:result[repr(pair[0])]=pair
        except (SyntaxError,ValueError,TypeError,IndexError,KeyError,OverflowError):continue
    return list(result.values())


def alternate(x):
    if type(x) is bool:return [not x]
    if type(x) is int and abs(x)<=100:return [0,1,x+1,x-1,-1]
    if type(x) is float and abs(x)<=100:return [0.,.5,x+.5]
    if type(x) is str:return ['',x[::-1],x+x[:1],x.upper(),x.lower()]
    if type(x) in (list,tuple):return [x[:0],x[:1],x[::-1],x[1:]+x[:1],x+x[:1]]
    if type(x) is dict:return [{},dict(list(x.items())[:1])]
    return []


def variation_inputs(known):
    result={repr(a):a for a,b in known};new={}
    for args,_ in known:
        for i,x in enumerate(args):
            for v in alternate(x):
                b=args[:i]+(v,)+args[i+1:]
                if repr(b) not in result and len(repr(b))<240:new[repr(b)]=b
    return list(result.values())+list(new.values())[:18]


def oracle(source,name,inputs):
    # Execute all reference code inside exactly the filesystem/network namespace used by the benchmark.
    runner="""import ast,contextlib,io,json,resource
resource.setrlimit(resource.RLIMIT_CPU,(2,2))
resource.setrlimit(resource.RLIMIT_AS,(536870912,536870912))
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
env={}
out=[]
with contextlib.redirect_stdout(io.StringIO()):
 for raw in SAMPLES:
  try:
   env={}
   exec(compile(SOURCE,'<reference>','exec'),env)
   ans=env[ENTRY](*ast.literal_eval(raw))
   txt=repr(ans)
   if len(txt)>250 or type(ans) not in (int,bool,float,str,tuple,list,dict,type(None)):raise ValueError
   if ast.literal_eval(txt)!=ans:raise ValueError
   out.append(txt)
  except Exception:out.append(None)
print(json.dumps(out))"""
    pre='SOURCE='+repr(source)+'\nENTRY='+repr(name)+'\nSAMPLES='+repr([repr(x) for x in inputs])+'\n'
    try:
        proc=subprocess.run(h.isolation.command(pre+runner),capture_output=True,text=True,timeout=4)
        return json.loads(proc.stdout) if proc.returncode==0 else None
    except (subprocess.TimeoutExpired,ValueError):return None


def extract_reference(answer):
    matches=[]
    for block in FENCE.findall(answer):
        try:tree=ast.parse(textwrap.dedent(block))
        except SyntaxError:continue
        definitions=[s for s in tree.body if isinstance(s,ast.FunctionDef)]
        if len(definitions)!=1:continue
        fn=definitions[0]
        if fn.decorator_list or fn.args.vararg or fn.args.kwarg or fn.args.kwonlyargs or not fn.args.args or len(fn.args.args)>5:continue
        if any(isinstance(d,(ast.List,ast.Set,ast.Dict,ast.Call)) for d in fn.args.defaults):continue
        parents={id(child):n for n in ast.walk(fn) for child in ast.iter_child_nodes(n)}
        unordered=[n for n in ast.walk(fn) if isinstance(n,(ast.Set,ast.SetComp)) or
                   isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in ('set','frozenset')]
        if any(not (isinstance(parent:=parents[id(n)],ast.Call) and isinstance(parent.func,ast.Name) and parent.func.id in ('len','sorted')) for n in unordered):
            continue
        if any(isinstance(x,(ast.ClassDef,ast.Global,ast.Nonlocal,ast.AsyncFunctionDef,ast.Yield,ast.YieldFrom))
               or isinstance(x,ast.Name) and (x.id in BLOCKED or x.id.startswith('__'))
               or isinstance(x,ast.Attribute) and (x.attr in BLOCKED|{'now','today','utcnow'} or x.attr.startswith('__')) for x in ast.walk(fn)):continue
        imps=[x for x in tree.body if isinstance(x,(ast.Import,ast.ImportFrom))]
        if any((not v.module or v.module.split('.')[0] not in MODULES or v.level or any(i.name=='*' for i in v.names))
               if isinstance(v,ast.ImportFrom) else any(i.name.split('.')[0] not in MODULES for i in v.names) for v in imps):continue
        if any(isinstance(x,(ast.Import,ast.ImportFrom)) for x in ast.walk(fn)):continue
        if ast.get_docstring(fn,clean=False) is not None:fn.body=fn.body[1:]
        if not fn.body or not any(isinstance(x,ast.Return) and x.value is not None for x in ast.walk(fn)):continue
        imports=''.join(ast.unparse(s)+'\n' for s in imps)
        source=imports+ast.unparse(fn)+'\n'
        if len(source)>2200 or len(source)<38:continue
        signature='def '+fn.name+'('+ast.unparse(fn.args)+')'
        if fn.returns:signature+=' -> '+ast.unparse(fn.returns)
        implementation=textwrap.indent(ast.unparse(ast.Module(body=fn.body,type_ignores=[])),'    ')+'\n'
        matches.append((fn.name,imports,signature,implementation,source))
    return matches[0] if len({r[-1] for r in matches})==1 else None


def words(text):
    tokens=re.findall('[a-z0-9]+',text.lower())
    return {tuple(tokens[i:i+5]) for i in range(len(tokens)-4)}


def blocked():
    norm=set();names=set();shingles=[]
    def add(code,name,desc):
        try:norm.add(body(code,name)[0])
        except (SyntaxError,StopIteration):pass
        names.add(name.lower());w=words(desc)
        if w:shingles.append(w)
    for r in ev.records():
        txt=h.source_prompt(r); add(txt+r['canonical_solution'],r['entry_point'],txt)
    data=read(contracts.OUT/'contracts.json')['rows']
    extra=read(cached.EXTRA/'contracts.json')['rows']
    for r in [*data.values(),*extra.values()]:add(r['prefix']+r['answer'],r['name'],r['description'])
    for path in ('train_functions.jsonl','validation_functions.jsonl'):
        for line in (first.PREVIOUS/path).open():
            r=json.loads(line);add(r['prefix']+r['answer'],r['name'],r['description'])
    return norm,names,shingles


def prepare():
    warnings.filterwarnings('ignore',category=SyntaxWarning)
    p,=(h.WORK/'huggingface-cache/datasets/teknium___open_hermes-2.5').rglob('open_hermes-2.5-train.arrow')
    probe=ev.isolation_probe()
    assert probe['passed']
    existing,names,forbidden=blocked()
    candidates=[];seq=0
    with pa.memory_map(str(p)) as f:
        for b in pa.ipc.open_stream(f):
            for src,conv in zip(b.column('source').to_pylist(),b.column('conversations').to_pylist()):
                seq+=1
                if src!='glaive-code-assist' or len(conv)<2:continue
                q=conv[0]['value'].strip();a=conv[1]['value']
                if conv[0]['from']!='human' or conv[1]['from']!='gpt' or not 28<=len(q)<=1100:continue
                if 'def ' not in a or '\n' not in a or not ('#' in a or 'assert ' in a):continue
                if 'def ' in q or chr(96)*3 in q or SKIP.search(q):continue
                ref=extract_reference(a)
                if not ref:continue
                name,imports,signature,impl,code=ref
                if name.lower() in names or name in ('solve','main','solution','wrapper'):continue
                name_words=re.findall(r'[a-z]+',re.sub(r'([a-z])([A-Z])',r'\1_\2',name).lower())
                terms=[s.rstrip('s') for s in name_words if len(s)>=3 and s not in GENERIC]
                if not any(term in q.lower() for term in terms):continue
                inputs=cases(a,name)
                if not inputs:continue
                sig=body(code,name)[0]
                if sig in existing:continue
                w=words(q)
                if w and any(len(w&z)>=4 and len(w&z)/min(len(w),len(z))>=.42 for z in forbidden):continue
                candidates.append((seq,q,name,imports,signature,impl,code,inputs,sig,w))
    random.Random(SEED).shuffle(candidates)
    tok=h.load_tokenizer(ev.MODELS/'Qwen3-4B')
    template=read(flow.FIRST/'prompts.json')[30];text0=h.source_prompt(ev.records()[30])
    rows={};groups=collections.Counter()
    for seq,q,name,imports,signature,impl,source,known,sig,w in candidates:
        if name.lower() in names or sig in existing:continue
        xs=variation_inputs(known);ys=oracle(source,name,xs)
        if ys is None or len(ys)!=len(xs) or ys!=oracle(source,name,xs):continue
        if any(ys[i] is None or ast.literal_eval(ys[i])!=v for i,(_,v) in enumerate(known)):continue
        items=[(x,y) for x,y in zip(xs,ys) if y is not None]
        if len(items)<4 or len({y for x,y in items})<2:continue
        def show(args):
            return name+'('+', '.join(repr(x) for x in args)+')'
        # Use one authored example in the problem. Keep all other authored examples available to the grader.
        doc=q+'\n\n>>> '+show(items[0][0])+'\n'+items[0][1]
        if chr(34)*3 in doc:continue
        prefix=imports+signature+':\n    '+chr(34)*3+doc.replace('\n','\n    ')+chr(34)*3+'\n'
        gold=chr(96)*3+'python\n'+prefix+impl+chr(96)*3
        full=tok.encode(gold,add_special_tokens=False)+[tok.eos_token_id]
        if len(full)>420:continue
        retained=items[1:1+min(9,len(items)-1)]
        suite='def check(candidate):\n'+'\n'.join('    assert candidate('+', '.join(repr(z) for z in x)+') == '+y for x,y in retained)
        if not h.score(dict(entry_point=name,test=suite),prefix,gold,probe)['pass@1']:continue
        messages=copy.deepcopy(template['sender_messages']);assert messages[1]['content'].count(text0)==1
        messages[1]['content']=messages[1]['content'].replace(text0,prefix)
        rendered=ev.runtime.render(tok,messages);text=rendered['rendered_prompt']
        enc=tok(text,add_special_tokens=False,return_offsets_mapping=True);assert enc['input_ids']==rendered['input_token_ids']
        if len(enc['input_ids'])>600:continue
        offsets=enc['offset_mapping'];ends=[0,len(text)]
        key=f'glaive/{seq}'
        rows[key]=dict(id=key,name=name,prefix=prefix,answer=impl,description=q,tests=suite,full=full,
                       source=enc['input_ids'],virtual=h.virtual_positions(offsets,offsets,ends,ends,'interp').tolist(),
                       causal=h.cross_causal_limits(offsets,offsets,ends,ends).tolist(),authored=len(known),
                       tested_authored=min(len(known)-1,len(retained)),tested_reference_derived=max(0,len(retained)-(len(known)-1)))
        names.add(name.lower());existing.add(sig);groups[min(len(known),3)]+=1
    eligible=[k for k,r in rows.items() if r['authored']>=2]
    random.Random(SEED+1).shuffle(eligible)
    validation=eligible[:min(48,len(eligible)//2)]
    train=sorted(set(rows)-set(validation))
    packet=dict(source='Local OpenHermes-2.5 train Arrow, glaive-code-assist subset',arrow_sha=ev.sha(p),
                source_sha=ev.sha(Path(__file__)),seed=SEED,rows=rows,train=train,valid=validation,
                suffix=template['receiver_ids'],authors_example_counts=dict(groups),
                filters='Require reproducible authored I/O, independent sandbox execution and multiple distinct outputs. Reject coincident names and normalized function bodies with HumanEval and prior code datasets, and five-word shingle overlap with their descriptions.')
    path=OUT/'contracts.json'
    if path.exists() and flow.digest(read(path))!=flow.digest(packet):raise ValueError('Natural code corpus changed')
    write(path,packet)
    print('Candidate rows',len(candidates),'verified training',len(train),'withheld',len(validation),'author example counts',groups,flush=True)


if __name__=='__main__':prepare()

"""Fit one receiver-state map per layer on MBPP and select its joint contribution on held-out functions."""
import argparse
import random
from pathlib import Path
from statistics import mean

import torch

import distill_code_contracts as contracts
import distill_native_receiver as first
from distill_native_receiver import ev, flow, h, read, write
from multiagent.model import layer_state_renderer as architecture
from multiagent.model.layer_state_renderer import LayerStateRenderer, unit_rms
from multiagent.model.unaware_comm import _apply_rope

TRAIN = h.ROOT/'outputs/m3_layer_state_v3'
EVAL = h.ROOT/'evaluations/m3_layer_state_v3'
BLENDS = (0., .25, .5, .75, 1.)


def prepare():
    data = read(contracts.OUT/'contracts.json')
    spec = dict(parent=read(first.TRAIN/'selected/verification.json'), contracts=flow.digest(data),
                upstream=flow.digest(read(contracts.OUT/'upstream.json')), teacher=flow.digest(read(contracts.OUT/'teacher.json')),
                train=len(data['train']), valid=len(data['valid']), ridge=.02, seed=202612022,
                blends=list(BLENDS), runner_sha=ev.sha(Path(__file__)), model_sha=ev.sha(Path(architecture.__file__)),
                criterion='Highest held-out MBPP execution count, then lowest native greedy trajectory KL, then smallest blend',
                objective='Fit one normalized receiver residual per layer from its aligned sender K/V, parent K/V, and token embedding. '
                          'Apply frozen pointwise K and V projections to each common state. No receiver attention in this prefix conversion.')
    if (TRAIN/'protocol.json').exists() and read(TRAIN/'protocol.json') != spec:
        raise RuntimeError('Conflicting layer-state protocol')
    write(TRAIN/'protocol.json', spec)


def setup():
    spec = read(TRAIN/'protocol.json')
    assert spec['runner_sha'] == ev.sha(Path(__file__)) and spec['model_sha'] == ev.sha(Path(architecture.__file__))
    m = contracts.initialize()
    entries, teacher, data = contracts.materialize()
    assert spec['contracts'] == flow.digest(data) and spec['parent'] == m.spec['parent']
    assert spec['upstream'] == flow.digest(read(contracts.OUT/'upstream.json'))
    assert spec['teacher'] == flow.digest(read(contracts.OUT/'teacher.json'))
    net = LayerStateRenderer(m.net.config_dict(), rms_eps=m.receiver.config.rms_norm_eps).cuda().eval()
    net.parent = m.net.eval()
    net.token_alignment = 'native'
    for i, layer in enumerate(m.receiver.model.layers):
        att = layer.self_attn
        assert att.k_proj.bias is None and att.v_proj.bias is None
        net.projection[i].copy_(torch.cat((att.k_proj.weight, att.v_proj.weight)))
        net.input_norm[i].copy_(layer.input_layernorm.weight)
        net.key_norm[i].copy_(att.k_norm.weight)
    return spec, m, net, entries, teacher, data


def render_parent(m, e):
    tokens = e['prefix'] + e['extra']
    pos = torch.arange(len(tokens), device='cuda')[None]
    assert e['virtual'] == list(range(len(e['prefix']))) and e['causal'] == list(range(1,len(e['prefix'])+1))
    upstream = m.upstream(e)
    memory = h.flatten_sender_cache(m.sender, upstream, pos)
    embed = m.receiver.get_input_embeddings()(h.input_ids(tokens))
    with torch.autocast('cuda', dtype=torch.bfloat16):
        parent = m.net(embed, pos, memory, pos.float(), None, pos+1)
    return pos, embed, memory, parent


def sample_positions(common, prompt, total, seed):
    rng = random.Random(seed)
    indices = []
    for lo, hi, count in ((0, common, 8), (common, prompt, 56), (prompt, total, 72)):
        indices.extend(sorted(rng.sample(range(lo, hi), min(count, hi-lo))))
    return torch.tensor(indices, device='cuda')


def target_states(m, e, positions):
    seen, hooks = {}, []
    try:
        for i, layer in enumerate(m.receiver.model.layers):
            def capture(module, args, index=i):
                selected = args[0][0].index_select(0, positions)
                seen[index] = unit_rms(selected, m.receiver.config.rms_norm_eps)
            hooks.append(layer.input_layernorm.register_forward_pre_hook(capture))
        native = m.native(e)
    finally:
        for hook in hooks:
            hook.remove()
    assert list(seen) == list(range(len(m.receiver.model.layers)))
    return torch.stack(list(seen.values())[1:]), native


@torch.no_grad()
def fit():
    spec, m, net, entries, _, data = setup()
    sig = flow.digest(spec)
    path = TRAIN/'state_maps.pt'
    if path.exists():
        assert torch.load(path, map_location='cpu', mmap=True, weights_only=False)['protocol'] == sig
        return
    train = data['train']
    seqs = [entries[k]['prefix'] for k in train]
    common = next((i for i,group in enumerate(zip(*seqs)) if len(set(group))>1), min(map(len,seqs)))
    layers, width = net.receiver_layers-1, net.features+1
    gram = torch.zeros(layers, width, width, device='cuda')
    cross = torch.zeros(layers, width, net.hidden_size, device='cuda')
    count, checks = 0, []
    for j, k in enumerate(train):
        e = entries[k]
        pos, embed, source, parent = render_parent(m, e)
        idx = sample_positions(common, len(e['prefix']), pos.shape[1], spec['seed'] + j)
        target, native = target_states(m, e, idx)
        embed, source, parent = (t.index_select(1,idx) for t in (embed,source,parent))
        features = torch.stack([net.layer_features(embed, source, parent[:,:,i], i)[0] for i in range(1,layers+1)]).float()
        features = torch.nn.functional.pad(features, (0,1), value=1.)
        if j < 3:
            projected = net.layer_cache(embed, source, parent[:,:,0], 0)
            key, value = (tensor.transpose(1,2) for tensor in projected.unbind(dim=2))
            actual = _apply_rope(m.receiver.model, key, 0, pos.index_select(1,idx)), value
            errors = []
            for got, full in zip(actual, h.cache_layer(native,0)):
                ref = full.index_select(2,idx).float()
                errors.append(((got.float()-ref).square().mean()/ref.square().mean()).item())
            assert max(errors)<.0001, errors
            checks.append(errors)
        del native
        torch.set_float32_matmul_precision('high')
        gram.baddbmm_(features.transpose(1,2), features)
        cross.baddbmm_(features.transpose(1,2), target.float())
        torch.set_float32_matmul_precision('highest')
        count += len(idx)
        if j % 50 == 0:
            print('Fitting', j+1, len(train), count, flush=True)
    for i in range(layers):
        cov = gram[i].double()/count
        xy = cross[i].double()/count
        cov.diagonal()[:-1].add_(spec['ridge'] * cov.diagonal()[:-1].mean())
        solution = torch.cholesky_solve(xy, torch.linalg.cholesky(cov))
        net.state_weight[i+1].copy_(solution[:-1].T)
        net.state_bias[i+1].copy_(solution[-1])
    m.verify_frozen()
    first.atomic_torch(path, dict(protocol=sig, weight=net.state_weight.detach().cpu(), bias=net.state_bias.detach().cpu()))
    write(TRAIN/'fit.json', dict(protocol=sig, tasks=len(train), token_positions=count, common_prefix=common,
                                first_layer_relative_mse=checks, unchanged_parameter_tensors=len(m.frozen)))


def load_fit(net, sig):
    values = torch.load(TRAIN/'state_maps.pt', map_location='cpu', mmap=True, weights_only=False)
    assert values['protocol'] == sig
    net.state_weight.copy_(values['weight'])
    net.state_bias.copy_(values['bias'])


def make_cache(m, prediction, pos):
    pairs = h.pred_to_cache(m.receiver, prediction, pos, m.receiver.dtype)
    return h.tuple_to_dynamic_cache(pairs, m.receiver.config)


@torch.no_grad()
def validate():
    spec, m, net, entries, teacher, data = setup()
    sig = flow.digest(spec)
    load_fit(net, sig)
    vals = {str(b):[] for b in BLENDS}
    controls = 0
    for k in data['valid']:
        path = TRAIN/'validation'/(k.split('/')[-1]+'.json')
        if not path.exists():
            e = entries[k]
            pos, embed, source, parent = render_parent(m, e)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                calibrated = torch.stack([net.layer_cache(embed,source,parent[:,:,i],i) for i in range(net.receiver_layers)],dim=2)
            states = {}
            record = data['rows'][k]
            suffix = data['suffix']
            traj = teacher[k]
            decision, weights = first.active_positions(len(traj), len(suffix))
            x = h.input_ids(suffix+traj[:-1])
            def log_probs(cache):
                y = m.receiver.model(input_ids=x,past_key_values=cache,use_cache=True).last_hidden_state[0].index_select(0,decision)
                return m.receiver.lm_head(y).float().log_softmax(-1)
            ref = log_probs(m.native(e))
            for b in BLENDS:
                pred = torch.lerp(parent.float(), calibrated.float(), b).to(parent.dtype)
                z = log_probs(make_cache(m, pred, pos))
                kl = ((ref.exp()*(ref-z)).sum(-1)*weights).sum()/weights.sum()
                ans = first.answer(m, make_cache(m, pred, pos), suffix)
                grade = h.score(dict(test=record['tests'],entry_point=record['name']),record['prefix'],ans['prediction'],m.probe)
                states[str(b)] = dict(passed=grade['pass@1'], kl=kl.item(), answer_ids=ans['answer_ids'], execution=grade)
            write(path, dict(protocol=sig, example=k, states=states))
        row=read(path)
        assert row['protocol']==sig and row['example']==k
        calibration = read(contracts.OUT/'validation_0.json')['rows'][k]['student']
        assert row['states']['0.0']['answer_ids']==calibration['answer_ids'], k
        controls += 1
        for b in BLENDS:
            vals[str(b)].append(row['states'][str(b)])
    summary={b:dict(passed=sum(int(v['passed']) for v in values),kl=mean(v['kl'] for v in values)) for b,values in vals.items()}
    best=max(BLENDS, key=lambda b:(summary[str(b)]['passed'],-summary[str(b)]['kl'],-b))
    net.blend.fill_(best)
    parent=torch.load(spec['parent']['file'], map_location='cpu', mmap=True, weights_only=False)
    package={k:parent[k] for k in ('args','sender_model','receiver_model','position_mode','no_sender_memory','token_alignment')}
    package.update(renderer_config=net.config_dict(), renderer_state_dict={k:p.cpu() for k,p in net.state_dict().items()},
                   run_signature=sig, phase='layer_state_calibration', blend=best)
    dest=TRAIN/'selected/renderer.pt'
    dest.parent.mkdir(exist_ok=True)
    if not dest.exists():
        first.atomic_torch(dest,package)
    restored, metadata=h.load_renderer_checkpoint(dest,'cpu')
    assert metadata['blend']==best and metadata['run_signature']==sig
    state=restored.state_dict()
    assert state.keys()==package['renderer_state_dict'].keys() and all(torch.equal(state[k],v) for k,v in package['renderer_state_dict'].items())
    m.verify_frozen()
    write(TRAIN/'complete.json',dict(protocol=sig, blend=best, summary=summary, controls=controls, selected_sha=ev.sha(dest),
                                    matched_tensors=len(state), unchanged_parameter_tensors=len(m.frozen)))
    print(summary, 'selected', best, flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=('prepare','fit','validate'))
    args=parser.parse_args()
    if args.phase=='prepare':prepare()
    elif args.phase=='fit':fit()
    else:validate()

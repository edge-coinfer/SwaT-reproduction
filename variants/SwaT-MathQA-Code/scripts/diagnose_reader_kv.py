"""Separate native-query addressing and value errors on the held-out MBPP contracts."""
import argparse
import json
from pathlib import Path
from statistics import mean

import torch

import distill_code_contracts as contracts
from distill_native_receiver import active_positions, ev, flow, h, read, write
from multiagent.model.unaware_comm import _apply_rope


def prefix_pairs(model, cache):
    return [h.cache_layer(cache, i) for i in range(model.config.num_hidden_layers)]


def cache_from(pairs, model):
    return h.tuple_to_dynamic_cache(pairs, model.config)


def target_positions(suffix, trajectory):
    positions, _ = active_positions(len(trajectory), len(suffix))
    return positions[positions >= len(suffix) - 1]


def relative_error(candidate, target):
    return ((candidate - target).square().sum() / target.square().sum().clamp_min(1e-12)).item()


def query_readout(q, original, prefix, positions, native_heads, scale):
    """Only the prefix varies. Query, causal suffix and its already-generated tokens stay native."""
    orig_key, orig_value = original
    prefix_key, prefix_value = prefix
    size = prefix_key.shape[2]
    groups = q.shape[1] // orig_key.shape[1]
    def heads(x):
        return x.float().repeat_interleave(groups, dim=1)
    q = q.float()
    tail_scores = q @ heads(orig_key[:, :, size:]).transpose(-1, -2) * scale
    future = torch.arange(tail_scores.shape[-1], device=q.device)[None, :] > positions[:, None]
    tail_scores.masked_fill_(future, -torch.inf)
    def distribution(prefix_k):
        pre_scores = q @ heads(prefix_k).transpose(-1, -2) * scale
        return torch.cat([pre_scores, tail_scores], dim=-1).softmax(-1)
    nprob = distribution(orig_key[:, :, :size])
    cprob = distribution(prefix_key)
    nv = heads(orig_value)
    dv = heads(prefix_value) - nv[:, :, :size]
    native = nprob @ nv
    keys_only = cprob @ nv
    values_only = native + nprob[..., :size] @ dv
    both = keys_only + cprob[..., :size] @ dv
    return dict(replay_relative_mse=relative_error(native, native_heads.float()),
                converted_keys=relative_error(keys_only, native),
                converted_values=relative_error(values_only, native),
                both=relative_error(both, native),
                native_prefix_mass=nprob[..., :size].sum(-1).mean().item(),
                attention_total_variation=((nprob-cprob).abs().sum(-1)*.5).mean().item())


def measure(model, entry, suffix, trajectory):
    receiver = model.receiver
    native = prefix_pairs(receiver, model.native(entry))
    converted = prefix_pairs(receiver, model.converted(entry, model.upstream(entry)))
    length = len(entry['prefix']) + len(entry['extra'])
    positions = target_positions(suffix, trajectory)
    inputs = h.input_ids(suffix + trajectory[:-1])
    n_layers = len(native)
    queries, head_outputs, handles = {}, {}, []
    try:
        for i, layer in enumerate(receiver.model.layers):
            def take_q(module, args, output, layer_id=i):
                queries[layer_id] = output.index_select(1, positions).transpose(1, 2)
            def take_y(module, args, layer_id=i):
                chunk = args[0].index_select(1, positions)
                head_outputs[layer_id] = chunk.reshape(1, len(positions), receiver.config.num_attention_heads,
                                                       receiver.config.head_dim).transpose(1, 2)
            handles.append(layer.self_attn.q_norm.register_forward_hook(take_q))
            handles.append(layer.self_attn.o_proj.register_forward_pre_hook(take_y))
        cache = cache_from(native, receiver)
        target_hidden = receiver.model(input_ids=inputs, past_key_values=cache,
                                       use_cache=True).last_hidden_state[0].index_select(0, positions)
        target = receiver.lm_head(target_hidden).float().log_softmax(-1)
    finally:
        for hook in handles:
            hook.remove()
    stats = []
    for i, layer in enumerate(receiver.model.layers):
        q = _apply_rope(receiver.model, queries[i], i, (positions + length)[None])
        stats.append(query_readout(q, h.cache_layer(cache, i), converted[i], positions,
                                   head_outputs[i], layer.self_attn.scaling))

    def compare(pairs):
        hidden = receiver.model(input_ids=inputs, past_key_values=cache_from(pairs, receiver),
                                use_cache=True).last_hidden_state[0].index_select(0, positions)
        logp = receiver.lm_head(hidden).float().log_softmax(-1)
        return (target.exp() * (target-logp)).sum(-1).mean().item()

    end_to_end = dict(converted=compare(converted),
                      converted_keys=compare([(c[0], n[1]) for n,c in zip(native, converted)]),
                      converted_values=compare([(n[0], c[1]) for n,c in zip(native, converted)]))
    assert n_layers == 28 and length == native[0][0].shape[-2]
    for start in range(0, n_layers, 4):
        pairs = converted[:start] + native[start:start+4] + converted[start+4:]
        end_to_end[f'native_layers_{start}_{start+3}'] = compare(pairs)
    return dict(attention=stats, teacher_forced_kl=end_to_end, positions=len(positions))


@torch.inference_mode()
def main(checkpoint):
    m = contracts.initialize()
    if checkpoint == 'round2':
        selection = read(contracts.OUT/'complete.json')['selection']
        if selection['step']:
            pack = torch.load(contracts.OUT/f"selected_{selection['step']}.pt", weights_only=False, map_location='cpu', mmap=True)
            assert pack['protocol'] == m.signature
            m.net.load_state_dict(pack['net'])
    m.net.eval()
    entries, teacher, records = contracts.materialize()
    folder = contracts.EVAL/'reader_diagnostic'/checkpoint
    spec = dict(checkpoint=checkpoint, distillation=m.signature, script_sha=ev.sha(Path(__file__)),
                examples=records['valid'], decision_positions='first ten and uniform across native greedy code trajectory')
    digest = flow.digest(spec)
    write(folder/'protocol.json', spec)
    rows = {}
    for k in records['valid']:
        path = folder/'tasks'/(k.split('/')[-1]+'.json')
        if not path.exists():
            result = measure(m, entries[k], records['suffix'], teacher[k])
            write(path, dict(protocol=digest, task=k, **result))
        r = read(path)
        assert r['protocol'] == digest and r['task'] == k
        rows[k] = r
    m.verify_frozen()
    layers = [{name:mean(r['attention'][i][name] for r in rows.values()) for name in next(iter(rows.values()))['attention'][i]}
              for i in range(28)]
    kl = {name:mean(r['teacher_forced_kl'][name] for r in rows.values()) for name in next(iter(rows.values()))['teacher_forced_kl']}
    # Check that the explicit attention calculation reproduces the real BF16 backend's per-head output.
    replay_max = max(layer['replay_relative_mse'] for r in rows.values() for layer in r['attention'])
    assert replay_max < .005, replay_max
    write(folder/'summary.json', dict(examples=len(rows), teacher_forced_kl=kl, layers=layers,
                                      max_replay_relative_mse=replay_max, protocol=digest))
    print(json.dumps(dict(examples=len(rows), teacher_forced_kl=kl, max_replay_relative_mse=replay_max)), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('checkpoint', choices=('round1','round2'))
    main(p.parse_args().checkpoint)

"""Send a fixed grading operation to the host's independent HumanEval sandbox."""
import json
import os
import socket

MAX_MESSAGE = 4 * 1024 * 1024

def request(op, **payload):
    data = json.dumps(dict(op=op, **payload)).encode() + b'\n'
    if len(data) > MAX_MESSAGE:
        raise ValueError('HumanEval request too large')
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(40)
        sock.connect(os.environ['SWAT_GRADING_SOCKET'])
        sock.sendall(data)
        with sock.makefile('rb') as stream:
            reply = json.loads(stream.readline(MAX_MESSAGE))
    if 'error' in reply:
        raise RuntimeError(reply['error'])
    return reply['result']

def probe():
    return request('probe')

def evaluate(problem, completion, probe_result):
    if not probe_result.get('passed'):
        return dict(status='pending_isolation_acceptance', probe=probe_result, **{'pass@1': None})
    return request('evaluate', problem={k: problem[k] for k in ('prompt','test','entry_point')}, completion=completion)

def execute(program, timeout_seconds):
    return request('execute', program=program, timeout=timeout_seconds)

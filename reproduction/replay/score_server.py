"""Host-side grading service. Only the original isolated graders execute submitted programs."""
import importlib.util
import json
import math
import os
from pathlib import Path
import socketserver
import subprocess
import sys

REPLAY = Path(__file__).resolve().parent
T2T = REPLAY/'t2t-experiments'
RUNTIME = Path(sys.argv[2])
LIMIT = 4 * 1024 * 1024

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

iso = load('bundled_isolation', T2T/'src/isolation.py')
iso.RUNTIME = RUNTIME
os.environ['T2T_HUMANEVAL_HELPER'] = str(T2T/'third_party/humaneval_execution.py')
os.environ['T2T_BWRAP'] = 'bwrap'
legacy = load('bundled_humaneval', REPLAY/'unified/score_humaneval.py')

class LegacySandbox:
    PIPE = subprocess.PIPE
    TimeoutExpired = subprocess.TimeoutExpired

    @staticmethod
    def run(command, **kw):
        # Only the source of the archived runtime mount changes. All arguments
        # originate in the original scorer, never in the socket request.
        old = '/mnt/hd/lewis/conda-envs/c2c'
        pos = command.index(old)
        assert command[0] == 'bwrap' and command[pos-1:pos+2] == ['--ro-bind', old, old]
        command[pos] = str(RUNTIME)
        return subprocess.run(command, env={'PATH': os.defpath, 'LANG':'C.UTF-8'}, **kw)

legacy.subprocess = LegacySandbox
probe_result = None

def dispatch(req):
    global probe_result
    if not probe_result or not probe_result.get('passed'):
        # A cold grader can hit the startup deadline on a busy disk. Retry only
        # the built-in isolation probe, keeping every candidate's time budget fixed.
        for attempt in range(2):
            probe_result = iso.probe()
            if 'TimeoutExpired' not in probe_result.get('error',''):
                break
    if req['op'] == 'probe':
        return probe_result
    if not probe_result.get('passed'):
        raise RuntimeError(f'HumanEval 隔离自检失败 {probe_result}')
    if req['op'] == 'evaluate':
        problem = req['problem']
        if not all(isinstance(problem[k], str) for k in ('prompt','test','entry_point')) or not isinstance(req['completion'],str):
            raise ValueError('Invalid HumanEval input')
        return iso.evaluate(problem, req['completion'], probe_result)
    if req['op'] == 'execute':
        timeout = float(req['timeout'])
        if not math.isfinite(timeout) or not 0 < timeout <= 30 or not isinstance(req['program'],str):
            raise ValueError('Invalid HumanEval input or timeout')
        return legacy.execute(req['program'], timeout)
    raise ValueError('Unknown grading operation')

class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.connection.settimeout(35)
        try:
            line = self.rfile.readline(LIMIT + 1)
            if len(line) > LIMIT:
                raise ValueError('HumanEval request too large')
            answer = {'result':dispatch(json.loads(line))}
        except Exception as error:
            answer = {'error':str(error)}
        self.wfile.write(json.dumps(answer).encode() + b'\n')

if __name__ == '__main__':
    with socketserver.UnixStreamServer(sys.argv[1], Handler) as server:
        server.serve_forever()

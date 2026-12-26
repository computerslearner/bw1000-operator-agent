"""Run Week 4's tool-calling loop against isolated FP16 development tasks."""

import argparse
import ast
import difflib
import hashlib
import json
import os
import re
import secrets
import statistics
import tempfile
import time
from pathlib import Path

from agent.generation import evaluate
from agent.generation_contract import check_source_imports, source_bundle
from agent.source_preflight import validate_sources
from harness.agent_loop import call_model_with_guards, _default_transport
from harness.ledger import RunLedger
from optimization.candidates import CandidateStore, apply_diff, encode_unified_diff, read_tree, task_contract_hash, write_sources
from optimization.device_worker import score
from optimization.jobs import device_slot
from runner.contract import ROOT, report_run_id
from runner.observation import digest
from runner.process import save
from runner.profile import analyze_profile
from runner.task_registry import get_task_adapter
from learning.harness_improvements import (OPTIMIZATION_SYSTEM, optimization_api, timing_contract,
    graph_identity, change_feedback, reject_placeholders, public_state)


TASKS = {'reduce_sum_v1': ('D07,D03,D04', 'reduce-sum'), 'softmax_v1': ('D07,D03,D04', 'softmax')}
LEARNING = ROOT / 'learning' / os.environ.get('HLK_LEARNING_BATCH', 'three-scales')
if LEARNING.parent != ROOT/'learning' or LEARNING.name not in ('three-scales', 'harness-improvement'):
    raise ValueError('Unknown learning batch')
SYSTEM = """You optimize candidate kernels on BW1000 gfx936/wave64. Read the supplied
operator guidance and the actual parent source, launch records and baseline measurements before
proposing changes. Use the tools to drive the experiment. Submit one testable idea per candidate,
with evidence, predicted full-call effect on each shape and a disproof condition. You may rewrite
the entire candidate, add helper files, and jointly change algorithms, grid, number of kernels,
tile geometry, block/threads, intermediates, memory operations and general dispatch. Preserve dtype,
input/output, the callable build ABI and mathematical semantics. Keep threads parameters distinct
from logical lane indices; prove ownership, reduction coverage and tail masks. Use portable shape
rules, no test-specific answers, external code, timeout evasion or PyTorch compute. For a failed
candidate first address the earliest verified error. Use the observed A/A threshold and direct
paired data for selection, then finalize. Each tool's response is real evidence. Print no invented
measurements. The host independently confirms the final selected candidate."""


def schema(name, description, fields, required=()):
    return {'type': 'function', 'function': {'name': name, 'description': description,
            'parameters': {'type': 'object', 'properties': fields, 'required': list(required),
                           'additionalProperties': False}}}


STR = {'type': 'string'}
INT = {'type': 'integer'}
TOOLS = [
    schema('inspect_history_index', 'Read task, current best, launch info and measurements', {}),
    schema('read_evidence_slice', 'Read registered source, log, report, profile or guidance by line or JSON key',
           {'evidence_id': STR, 'start_line': INT, 'max_lines': INT, 'json_key': STR}, ('evidence_id',)),
    schema('read_evidence_batch', 'Read several registered evidence slices in one request',
           {'requests': {'type':'array','minItems':1,'maxItems':8,'items':{'type':'object','properties':
             {'evidence_id':STR,'start_line':INT,'max_lines':INT,'json_key':STR},'required':['evidence_id'],
             'additionalProperties':False}}}, ('requests',)),
    schema('collect_or_read_profile', 'Read or capture one isolated profile',
           {'candidate_id': STR, 'shape_id': STR}, ('candidate_id', 'shape_id')),
    schema('run_aa_calibration', 'Read measured generated and PyTorch self controls', {}),
    schema('validate_and_test_patch', 'Submit unified text diff or complete candidate bundle and run full checks',
           {'parent_id': STR, 'hypothesis': STR, 'evidence': STR, 'expected': STR, 'falsification': STR,
            'unified_diff': STR, 'source': STR, 'block': INT, 'threads': INT,
            'affected_shapes': {'type':'array','items':STR},
            'expected_launches': {'type':'object','additionalProperties':{'type':'object','properties':
                {'grid':{'type':'array','items':INT},'block':{'type':'array','items':INT},'kernel_count':INT}}},
            'files': {'type': 'array', 'items': {'type': 'object', 'properties': {'path': STR, 'content': STR},
                                                'required': ['path', 'content'], 'additionalProperties': False}}},
           ('parent_id', 'hypothesis', 'evidence', 'expected', 'falsification')),
    schema('run_paired_confirmation', 'Compare eligible candidate with current best across every configured target shape',
           {'candidate_id': STR}, ('candidate_id',)),
    schema('finalize_decision', 'Conclude experimental search with reason', {'reason': STR}, ('reason',)),
]


def validate_bundle(files, entry):
    validate_sources(files, entry, shape_arity=2)
    if any(not name.endswith('.py') for name in files):
        raise ValueError('This installed exporter accepts Python/TileLang modules')
    for name, data in files.items():
        # Permit relative imports into the same source bundle and retain existing library rules.
        tree = ast.parse(data.decode(), filename=name)
        for item in ast.walk(tree):
            if isinstance(item, ast.ImportFrom) and item.level:
                if item.level != 1 or item.module is None or item.module.replace('.', '/') + '.py' not in files:
                    raise ValueError('relative helpers must resolve within the candidate bundle')
                item.level, item.module, item.names = 0, 'math', [ast.alias(name='ceil')]
        check_source_imports(tree)
        # Reuse the generation policy's actual Torch/dynamic-call checks for each module.
        for top in tree.body:
            if isinstance(top, (ast.FunctionDef, ast.AsyncFunctionDef)) and top.name == 'build':
                top.name = 'original_build'
        tree.body.extend(ast.parse('def build(m,n,*,block=256,threads=128): return 0').body)
        source_bundle(ast.unparse(tree))


class Pilot:
    def __init__(self, task, run_id, shapes=None, recover=False, work_dir=None, arm='legacy'):
        if arm not in ('legacy','A','B','C'):raise ValueError('Unknown study arm')
        self.arm = arm
        self.submissions = []
        self.read_cache = set()
        defaults, family = TASKS[task]
        self.shapes = tuple((shapes or defaults).split(','))
        self.adapter = get_task_adapter(task)
        self.store = CandidateStore()
        self.work = Path(work_dir) if work_dir else LEARNING / 'optimization' / task
        if not self.work.resolve().is_relative_to(LEARNING):
            raise ValueError('Work directory must stay in the current learning batch')
        if (self.work/'decision.json').exists():
            raise ValueError('This experiment is terminal; inspect the saved decision without dispatching new requests.')
        if not recover and self.work.exists() and any(self.work.iterdir()):
            raise ValueError('This optimization run has saved observations. Preserve them before recovery.')
        self.work.mkdir(parents=True, exist_ok=True)
        state = read(ROOT / 'results/source_generation' / run_id / 'generation.json')
        self.parent = self.best = state['candidate']
        self.task_hash = task_contract_hash(task)
        initial = self.store.load(self.parent, task_key=task, task_hash=self.task_hash)
        self.task, self.plan = task, state['plan']
        self.records = {self.parent: {'plan': state['plan'], 'passed': True}}
        self.shapes_arg = ','.join(self.shapes)
        self.guidance = (ROOT / f'.agents/skills/bw1000-operator-optimization/references/{family}.md').read_text()
        self.api = (ROOT / 'docs/hcu_generation_api.md').read_text()
        frozen_path = LEARNING/'guidance'/f'{task}.json'
        if arm != 'legacy' and frozen_path.exists():
            frozen=read(frozen_path);self.guidance,self.api=frozen['skill'],frozen['platform']
        if arm in ('B','C'):self.api=optimization_api(self.api)
        self.ledger = RunLedger(max_new_candidates=5, max_tool_calls=48, max_retries_per_step=0)
        self.recover = recover
        self.results = []
        self.steps = 0
        self.skill_read = False
        self.evidence = {}
        self.final_seeds = tuple(secrets.randbelow(2**30) for _ in range(3))
        shared_inputs=LEARNING/'protected-final-inputs.json'
        if arm!='legacy' and shared_inputs.exists():self.final_seeds=tuple(read(shared_inputs)[task])
        if recover:
            self.restore()
        else:
            save(self.work / 'frozen-final-inputs.json', {'seeds': self.final_seeds, 'shapes': self.shapes,
                                                       'policy': 'Do not provide final inputs to the model.'})
            self.capture(self.parent, initial, state['plan'])
            if not self.records[self.parent]['passed']:
                raise ValueError('Delivered generation must pass the complete gate again before optimization')
            save(self.work/'candidates.json',self.records)
        for key,body in [('skill',self.guidance),('platform',self.api)]:
            path=self.work/f'{key}-guidance.md'
            if path.exists() and path.read_text()!=body:raise ValueError('Frozen guidance changed')
            if not path.exists():path.write_text(body)
            self.register(key,path,'frozen guidance')
        self.register('task-contract',self.adapter.directory/'contract.md','numerical contract')
        self.register('task-cases',self.adapter.directory/'cases.json','all development cases')

    def register(self, evidence_id, path, kind):
        path=Path(path).resolve()
        if not path.is_file() or not path.is_relative_to(ROOT):
            raise ValueError('Only existing public files in the learning root can be registered')
        self.evidence[evidence_id]={'path':str(path),'kind':kind,'sha256':digest(path)}
        save(self.work/'evidence-index.json',self.evidence)
        return evidence_id

    def read_slice(self,arg):
        eid=arg['evidence_id']
        if eid not in self.evidence:
            raise ValueError('Unknown evidence ID; inspect the history index')
        ev=self.evidence[eid];path=Path(ev['path'])
        if digest(path)!=ev['sha256']:
            raise ValueError('Registered evidence changed')
        text=path.read_text(errors='replace')
        if arg.get('json_key'):
            text=json.dumps(json.loads(text)[arg['json_key']],ensure_ascii=False,indent=2)
        lines=text.splitlines();start=max(1,int(arg.get('start_line',1)))
        count=min(120,max(1,int(arg.get('max_lines',60))))
        if eid=='skill':self.skill_read=True
        cache_key=(eid,ev['sha256'],start,count,arg.get('json_key'))
        previous=cache_key in getattr(self,'read_cache',set())
        if hasattr(self,'read_cache'):self.read_cache.add(cache_key)
        return {'evidence_id':eid,'sha256':ev['sha256'],'previously_read':previous,'total_lines':len(lines),
                'line_range':[start,min(len(lines),start+count-1)],'content':'\n'.join(lines[start-1:start-1+count])[:9000]}

    def launches(self,cid):
        record=self.records[cid]
        if not record.get('package'):return {}
        package=read(record['package'])
        cases={r['shape_id']:r for r in read(self.adapter.directory/'cases.json')['shapes']}
        return {sid:package['cases']['x'.join(str(cases[sid][a]) for a in self.adapter.task.dimensions)]['graph']['calls']
                for sid in self.shapes}

    def restore(self):
        experiment = read(self.work / 'experiment.json')
        if experiment['source'] != self.parent or experiment['task'] != self.task or experiment.get('arm','legacy')!=self.arm:
            raise ValueError('Recovery does not match the original task')
        self.results = read(self.work / 'measurements.json')
        self.steps = max(int(p.name.split('-')[1]) for p in self.work.glob('pair-*'))
        prior_pair = read(self.results[0]['report'])
        path = prior_pair['input_reports'][0]['path']
        report = read(path)
        sha = report['device_packages'][self.parent]
        package = next(p for p in (ROOT/'results/source_optimization/device_packages').glob(f'*/{self.parent}.json')
                       if digest(p) == sha)
        self.records[self.parent].update(report=path, package=str(package), cases=len(report['correctness']['cases']),
            launches=report['compile']['shapes'], graph_sha256={
                k:hashlib.sha256(json.dumps(v['graph'],sort_keys=True).encode()).hexdigest()
                for k,v in read(package)['cases'].items()})
        if (self.work/'candidates.json').exists():
            self.records = read(self.work/'candidates.json')
        self.best = experiment['source']
        for cid, row in self.records.items():
            if row.get('comparison', {}).get('approved'):
                self.best = cid
        ledger = read(self.work/'model-ledger.json')
        for key in ('counts','token_totals','wall_costs_sec','anomalies','model_calls','tool_events'):
            setattr(self.ledger,key,ledger[key])
        self.ledger.started_at = (self.work/'experiment.json').stat().st_mtime
        self.evidence=read(self.work/'evidence-index.json')
        if (self.work/'submissions.json').exists():self.submissions=read(self.work/'submissions.json')
        self.final_seeds=tuple(read(self.work/'frozen-final-inputs.json')['seeds'])
        for message in read(self.work/'messages.json'):
            if message.get('role')=='tool' and message.get('name')=='read_evidence_slice':
                content=json.loads(message['content'])
                if content.get('evidence_id')=='skill' and 'error' not in content:self.skill_read=True
        frozen = read(self.work/'frozen-guidance.json')
        self.guidance, self.api = frozen['skill'], frozen['platform']
        if self.arm in ('B','C'):self.skill_read=True

    def replay_host_failure(self, turn):
        """Re-evaluate an unchanged saved proposal after a host-only failure."""
        messages = read(self.work/'messages.json')
        response = read(self.work/f'model-{turn:02}-response.json')['choices'][0]['message']
        items = response.get('tool_calls', [])
        if len(items) != 1 or items[0]['function']['name'] != 'validate_and_test_patch':
            raise ValueError('Recovery requires one saved candidate proposal')
        old = next(m for m in reversed(messages) if m.get('tool_call_id') == items[0]['id'])
        if 'File exists' not in old['content']:
            raise ValueError('The saved proposal did not fail at the known host directory error')
        receipt = self.work/f'host-replay-{turn:02}.json'
        if receipt.exists():
            raise ValueError('This host replay already has a receipt')
        self.skill_read = True
        started = time.monotonic()
        out = self.preflight(json.loads(items[0]['function']['arguments']))
        save(receipt, {'original_turn':turn, 'unchanged_proposal':True, 'result':out})
        self.ledger.record_anomaly('human_interventions', 'Replayed unchanged returned proposal after fixing host temporary-directory creation', step=turn)
        self.ledger.record_tool_event('host_replay_validate_and_test_patch', {'original_turn':turn},
            True,time.monotonic()-started,json.dumps(out))
        messages.append({'role':'user','content':'The host temporary-directory bug is fixed. Your unchanged proposal from turn '+str(turn)+' was evaluated without another model request. Actual result: '+json.dumps(out)+'. Continue from this result.'})
        save(self.work/'messages.json',messages)
        self.ledger.save(self.work/'model-ledger.json')
        return out

    def capture(self, cid, candidate, plan):
        started=time.monotonic()
        self.register('source:'+cid,candidate.directory/'source'/candidate.manifest['entry'],'candidate source')
        try:
            path, report = evaluate(self.work / ('eval-' + cid[:12]), self.adapter, candidate, plan,
                                    report_run_id(), check_only=True)
        except RuntimeError as error:
            tail = re.search(r'(/[^\n]+/process\.log)$', str(error))
            if tail and Path(tail[1]).is_relative_to(self.work) and Path(tail[1]).exists():
                error = RuntimeError(f'{error}\n' + Path(tail[1]).read_text(errors='replace')[-3000:])
            self.records[cid].update(passed=False, failure=str(error))
            logs=list((self.work/('eval-'+cid[:12])).rglob('process.log'))
            for i,path in enumerate(logs):self.register(f'log:{cid}:{i}',path,'compiler/evaluation log')
            return self.records[cid]
        finally:
            self.ledger.wall_costs_sec['evaluate_wall_sec']+=time.monotonic()-started
        self.register('evaluation:'+cid,path,'complete correctness report')
        passed = report['status'] == 'provisional_pass'
        failures = [r for r in report.get('correctness', {}).get('cases', []) if r['status'] != 'provisional_pass']
        record = self.records[cid]
        record.update(passed=passed, report=str(path), cases=len(report.get('correctness', {}).get('cases', [])),
                      failures=failures[:4], launches=report.get('compile', {}).get('shapes', []))
        if not passed:
            return record
        sha = report['device_packages'][cid]
        cache = ROOT / 'results/source_optimization/device_packages'
        record['package'] = str(next(p for p in cache.glob(f'*/{cid}.json') if digest(p) == sha))
        graph = read(record['package'])['cases']
        record['graph_sha256'] = {
            k: __import__('hashlib').sha256(json.dumps(v['graph'], sort_keys=True).encode()).hexdigest()
            for k, v in graph.items()}
        record['timing_contract']=timing_contract(self.task,report)
        record['execution_identity']=graph_identity(read(record['package']),record['timing_contract'])
        return record

    def measure(self, first, second, label, kind=None, seed=None):
        started=time.monotonic()
        a, b = (self.records[cid] for cid in (first, second))
        if not (a['passed'] and b['passed']):
            raise ValueError('Correctness gate required before timing')
        self.steps += 1
        args = ['--experiment', 'source-bundle', '--baseline-report', a['report'], '--candidate-report', b['report'],
                '--shape-id', self.shapes_arg]
        if kind:
            args += ['--learning-reference', kind]
        if seed is not None:
            args += ['--learning-seed', str(seed)]
        path = self.work / f'pair-{self.steps:03}-{label}'
        try:
            with device_slot(wait_seconds=40) as lock:
                result, data = score(path, 'runner.compare', args, report_run_id(),
                                     [Path(a['package']), Path(b['package'])], read(a['report']), 180, lock)
        finally:
            self.ledger.wall_costs_sec['compare_wall_sec']+=time.monotonic()-started
        if data['status'] != 'diagnostic_measured':
            raise ValueError(f'{data["status"]}: {result}; {data.get("error", data.get("correctness"))}')
        rows = {}
        for row in data['timing']['shapes']:
            ref, cand = (with_spread(row[n]['wall_group_mean_us']) for n in ('reference', 'candidate'))
            rows[row['shape_id']] = {'speedup': row['wall_speedup'], 'reference': ref, 'candidate': cand}
        assert set(rows) == set(self.shapes)
        out = {'ref': first, 'candidate': second, 'kind': kind, 'label': label, 'report': str(result),
               'rows': rows, 'fresh_inputs': data.get('learning_inputs', {})}
        if self.arm in ('B','C'):out['timing_contract']=b['timing_contract']
        self.results.append(out)
        save(self.work / 'measurements.json', self.results)
        if seed is None:self.register('comparison:'+str(self.steps),result,'paired measurement')
        return out

    def profile(self, cid, sid):
        record = self.records[cid]
        if not record['passed'] or sid not in self.shapes:
            raise ValueError('Profile requires a valid candidate and target shape')
        cache = record.setdefault('profiles', {})
        if sid not in cache:
            started=time.monotonic()
            args = ['--baseline-report', record['report'], '--shape-id', sid,
                    '--implementation', 'candidate', '--repeats', '20']
            try:
                with device_slot(wait_seconds=40) as lock:
                    path, data = score(self.work / ('profile-' + cid[:12] + '-' + sid), 'runner.profile', args,
                                       report_run_id(), [Path(record['package'])], read(record['report']), 180, lock)
                if data.get('status')!='captured':raise ValueError('Profile capture failed: '+str(path))
                analysis=analyze_profile(Path(path).parent)
                analysis_path=Path(path).parent/'analysis.json'
                eid=self.register(f'profile:{cid}:{sid}',analysis_path,'analyzed hipprof')
                generated=[]
                for source in (Path(path).parent/'generated').rglob('*'):
                    if source.is_file() and source.suffix in ('.hip','.cpp','.cc','.cu','.py'):
                        generated.append(self.register(f'generated:{cid}:{sid}:{source.name}',source,'emitted source'))
                cache[sid]={'path':str(analysis_path),'evidence_id':eid,'result':analysis,'generated_evidence_ids':generated}
                save(self.work/'candidates.json',self.records)
            finally:
                self.ledger.wall_costs_sec['profile_wall_sec']+=time.monotonic()-started
        return cache[sid]

    def preflight(self, arg):
        if getattr(self,'arm','legacy')!='legacy':
            if len(self.submissions)>=5:raise ValueError('Five submission attempts exhausted, including failures and duplicates')
            self.submissions.append({'index':len(self.submissions)+1,'parent_id':arg.get('parent_id'),
                                     'arguments_sha256':hashlib.sha256(json.dumps(arg,sort_keys=True).encode()).hexdigest()})
            save(self.work/'submissions.json',self.submissions)
        if not self.skill_read:
            raise ValueError('Read the frozen operator skill before submitting a proposal')
        if len(self.records) - 1 >= 5:
            raise ValueError('Candidate budget exhausted')
        for key in ('hypothesis', 'evidence', 'expected', 'falsification'):
            if not str(arg.get(key, '')).strip():
                raise ValueError(f'Missing {key}')
        parent_id = arg['parent_id']
        if parent_id not in self.records:
            raise ValueError('Unknown parent')
        parent = self.store.load(parent_id, task_key=self.task, task_hash=self.task_hash)
        plan = {k: arg.get(k, self.records[parent_id]['plan'][k]) for k in ('block', 'threads')}
        if not 0 < plan['block'] <= 65536 or not 0 < plan['threads'] <= 1024:
            raise ValueError('Invalid launch bounds')
        entry = parent.manifest['entry']
        if sum(k in arg for k in ('source', 'files', 'unified_diff')) != 1:
            raise ValueError('Provide one source, files or unified_diff field')
        with tempfile.TemporaryDirectory(dir=self.work) as path:
            path = Path(path) / 'source'
            if 'unified_diff' in arg:
                write_sources(path, parent.files)
                apply_diff(path, arg['unified_diff'].encode())
                files = read_tree(path)
            elif 'files' in arg:
                files = {item['path']: item['content'].encode() for item in arg['files']}
            else:
                files = {entry: arg['source'].encode()}
            validate_bundle(files, entry)
            if getattr(self,'arm','legacy')=='C':reject_placeholders(files)
            if files == parent.files:
                raise ValueError('Candidate registration requires a source change. Include the changed build defaults with a launch-only proposal.')
            if 'unified_diff' not in arg:
                write_sources(path, files)
            parts = []
            for name in sorted(set(parent.files) | set(files)):
                if parent.files.get(name) == files.get(name):
                    continue
                before = parent.files.get(name, b'').decode().splitlines(keepends=True)
                after = files.get(name, b'').decode().splitlines(keepends=True)
                parts.append(encode_unified_diff(difflib.unified_diff(before, after,
                    fromfile='a/' + name if name in parent.files else '/dev/null',
                    tofile='b/' + name if name in files else '/dev/null')))
            identity = self.store.apply(self.task, parent_id, b''.join(parts))
        if identity.id in self.records:
            raise ValueError('Duplicate candidate in this run')
        self.records[identity.id] = {'plan': plan, 'proposal': arg}
        self.ledger.counts['candidates_registered'] += 1
        record = self.capture(identity.id, identity, plan)
        if not record['passed']:
            self.ledger.counts['compile_or_numeric_fails'] += 1
        if record['passed'] and self.arm=='C':
            shape_map={r['shape_id']:[r[a] for a in self.adapter.task.dimensions]
                       for r in read(self.adapter.directory/'cases.json')['shapes']}
            parent_record=self.records[parent_id]
            if parent_record.get('package'):
                record['change_feedback']=change_feedback(read(parent_record['package']),read(record['package']),
                    shape_map,arg.get('affected_shapes'),arg.get('expected_launches'))
            record['equivalent_to']=next((cid for cid,r in self.records.items() if cid!=identity.id
                and r.get('execution_identity')==record['execution_identity']),None)
        save(self.work / 'candidates.json', self.records)
        return {'candidate_id':identity.id, 'passed': record['passed'], 'cases': record.get('cases'),
                'failure': record.get('failure', record.get('failures')),'launches':self.launches(identity.id),
                **({'change_feedback':record.get('change_feedback'),'equivalent_to':record.get('equivalent_to'),
                    'timing_contract':record.get('timing_contract')} if self.arm=='C' else {}),
                'candidates_remaining':6-len(self.records),'evidence_ids':[k for k in self.evidence if identity.id in k]}

    def confirm(self, first, second):
        trials = [self.measure(first, second, 'screen')]
        gain = self.calibration['generated']['threshold']
        flags = [verdict(r, gain) for r in trials[0]['rows'].values()]
        if 'gain' in flags and set(flags) <= {'gain', 'tie'}:
            trials += [self.measure(first, second, f'confirm-{i}') for i in (1, 2)]
        tags = {s: [verdict(t['rows'][s], gain) for t in trials] for s in self.shapes}
        approved = len(trials) == 3 and all(len(set(v)) == 1 for v in tags.values()) and any(v[0] == 'gain' for v in tags.values()) and all(v[0] in ('gain','tie') for v in tags.values())
        return {'approved': approved, 'verdicts': tags, 'windows': trials}

    def tool(self, name, arg):
        if name == 'inspect_history_index':
            return {'task': self.task, 'shapes': self.shapes, 'baseline_id': self.parent, 'best_id': self.best,
                    'plan': self.records[self.best]['plan'],'launches':self.launches(self.best),
                    'baseline':self.base,'evidence_index':self.evidence,'remaining_candidates':6-len(self.records),
                    'tested_candidates':{cid:{k:v for k,v in row.items() if k in ('passed','cases','failure','failures','comparison')}
                                         for cid,row in self.records.items()}}
        if name == 'read_evidence_slice':
            return self.read_slice(arg)
        if name == 'read_evidence_batch':
            if not 1<=len(arg['requests'])<=8:raise ValueError('Read 1 to 8 registered slices per batch')
            result=[]
            for request in arg['requests']:
                try:result.append(self.read_slice(request))
                except (ValueError,KeyError) as error:result.append({'evidence_id':request.get('evidence_id'),'error':str(error)})
            return {'results':result}
        if name == 'run_aa_calibration':
            return self.calibration
        if name == 'collect_or_read_profile':
            profile = self.profile(arg['candidate_id'], arg['shape_id'])
            return {'evidence_id':profile['evidence_id'],'kernel_timing':profile['result'].get('kernel_timing'),
                    'observed_launch_sequence':profile['result'].get('observed_launch_sequence'),
                    'launches':self.launches(arg['candidate_id']),'generated_evidence_ids':profile['generated_evidence_ids']}
        if name == 'validate_and_test_patch':
            return self.preflight(arg)
        if name == 'run_paired_confirmation':
            cid = arg['candidate_id']
            current = self.best
            if self.arm=='C' and self.records[cid].get('equivalent_to'):
                return {'candidate_id':cid,'equivalent_to':self.records[cid]['equivalent_to'],'comparison_skipped':True,
                        'reason':'Identical exported execution and timing contract; wrapper changes are outside this timer.',
                        'existing_comparison':self.records[self.records[cid]['equivalent_to']].get('comparison',{})}
            if cid == current:
                raise ValueError('Choose a new candidate')
            if self.records[cid].get('graph_sha256') == self.records[current].get('graph_sha256'):
                raise ValueError('Equivalent device graph; duplicate comparison skipped')
            outcome = self.confirm(current, cid)
            self.records[cid]['comparison'] = outcome
            if outcome['approved']:
                self.best = cid
            save(self.work / 'candidates.json', self.records)
            return {'candidate_id':cid, 'best':self.best, **outcome}
        if name == 'finalize_decision':
            self.reason = arg['reason']
            return {'best': self.best, 'reason': self.reason}
        raise ValueError('Unknown tool')

    def run(self):
        if self.recover:
            self.calibration = read(self.work/'calibration.json')
            self.base = next(row for row in self.results if row['label'] == 'parent-pytorch')
        else:
            control1 = self.measure(self.parent, self.parent, 'aa-source')
            control2 = self.measure(self.parent, self.parent, 'aa-pytorch', 'pytorch-self')
            self.calibration = {'generated':calibrate(control1),'pytorch':calibrate(control2)}
            self.base = self.measure(self.parent, self.parent, 'parent-pytorch', 'pytorch')
            save(self.work / 'calibration.json', self.calibration)
        for sid in self.shapes:self.profile(self.parent,sid)
        config = read(ROOT / 'configs/source_generation_contract.json')['model']
        config.update(timeout_seconds=900, max_tokens=12000, thinking_token_budget=1700)
        initial = {'task':self.task, 'shapes':self.shapes, 'context':self.tool('inspect_history_index', {}),
                   'instruction':'Read the skill and parent source through evidence slices; use collect_or_read_profile for analyzed kernel timing and launch summaries before proposing changes. Five candidates, 25 model requests, 48 tools and 60 minutes are available. All three shapes share one candidate; all eight shapes remain correctness gates.'}
        system=SYSTEM
        if self.arm in ('B','C'):
            system=OPTIMIZATION_SYSTEM
            initial=self.initial_context()
            self.skill_read=True
        messages = [{'role':'system','content':system},{'role':'user','content':json.dumps(initial,ensure_ascii=False)}]
        if self.recover:
            messages = read(self.work/'messages.json')
        else:
            save(self.work / 'messages.json', messages)
            save(self.work / 'experiment.json', {'system':system, 'task':self.task, 'shapes':self.shapes,'arm':self.arm,
                                           'model': config['name'], 'budgets': [5,25,48,3600], 'source': self.parent,
                                           'submission_budget_semantics':'all proposal attempts' if self.arm!='legacy' else 'registered candidates',
                                           'model_settings':{k:config.get(k) for k in ('name','max_tokens','temperature','thinking_token_budget','timeout_seconds')},
                                           'skill_sha256': hashlib.sha256(self.guidance.encode()).hexdigest(),
                                           'platform_sha256': hashlib.sha256(self.api.encode()).hexdigest()})
            save(self.work / 'frozen-guidance.json', {'skill': self.guidance, 'platform': self.api})
        started = (self.work/'experiment.json').stat().st_mtime
        search_marker=self.work/'search-completed.json'
        self.reason = read(search_marker)['reason'] if search_marker.exists() else ''
        calls = self.ledger.counts['tool_calls_total']
        completed_turns = sum(m['role']=='assistant' for m in messages)
        for turn in range(completed_turns + 1, 26):
            if calls >= 48 or self.reason or time.time() - started >= 3600 or len(self.records)>=6 or len(self.submissions)>=5:
                break
            try:
                response_file = self.work / f'model-{turn:02}-response.json'
                if self.recover and response_file.exists():
                    raw = read(response_file)
                    request = read(self.work/f'model-{turn:02}-request.json')
                    choice = raw['choices'][0]
                    self.ledger.record_model_call(step=turn,attempt=1,max_tokens=request['max_tokens'],
                        finish_reason=choice.get('finish_reason','unknown'),usage=raw.get('usage',{}),
                        elapsed_sec=max(0,response_file.stat().st_mtime-(self.work/f'model-{turn:02}-request.json').stat().st_mtime),
                        response_id=raw.get('id'),note='recovered saved response; no new dispatch')
                    msg = choice['message']
                else:
                    msg = admitted_reply(config, messages, self.ledger, turn, self.work)
            except (OSError, ValueError, RuntimeError) as error:
                self.reason = str(error)
                break
            tool_calls = msg.get('tool_calls') or []
            messages.append({'role':'assistant','content':msg.get('content'), **({'tool_calls':tool_calls} if tool_calls else {})})
            if not tool_calls:
                messages.append({'role':'user','content':'Call the next tool or finalize_decision.'})
            for item in tool_calls:
                fn = item['function']
                called_at = time.monotonic()
                args = {}
                try:
                    if calls >= 48 or self.reason:
                        raise ValueError('Search finished or tool budget exhausted')
                    args = json.loads(fn['arguments'])
                    out = self.tool(fn['name'], args)
                except (ValueError, RuntimeError, KeyError, SyntaxError, OSError) as error:
                    out = {'error': str(error)[:4200]}
                if self.arm=='C':out['search_state']=public_state(self.records,self.parent,self.best,len(self.submissions))
                messages.append({'role':'tool','tool_call_id':item['id'],'name':fn['name'],'content':json.dumps(compact(out), ensure_ascii=False)[:46000]})
                calls += 1
                self.ledger.record_tool_event(fn['name'], args, 'error' not in out,
                                              time.monotonic() - called_at, json.dumps(out)[:2000])
                print(f'{self.task} turn {turn} {fn["name"]}: ' + json.dumps(out,ensure_ascii=False)[:290], flush=True)
            save(self.work / 'messages.json', messages)
            self.ledger.save(self.work / 'model-ledger.json')
        if not search_marker.exists():
            save(search_marker,{'reason':self.reason or 'bounded search ended','best':self.best,
                                'model_requests':self.ledger.counts['model_requests_total']})
            self.ledger.save(self.work/'model-ledger.json')
        # Complete measurements for every correct candidate even if the model stopped before requesting them.
        for cid,record in list(self.records.items()):
            if cid!=self.parent and record['passed'] and 'comparison' not in record:
                if record.get('graph_sha256')==self.records[self.best].get('graph_sha256'):
                    record['equivalent_device_graph']=True
                    continue
                record['comparison']=self.confirm(self.best,cid)
                if record['comparison']['approved']:self.best=cid
        save(self.work/'candidates.json',self.records)
        tested = self.best
        if tested == self.parent:
            measured = [(cid, r['comparison']['windows'][0]) for cid,r in self.records.items() if 'comparison' in r]
            if measured:
                tested = max(measured, key=lambda pair: min(v['speedup'] for v in pair[1]['rows'].values()))[0]
        # Even when screening rejects everything, retain both direct comparisons for the best measured trial.
        windows = {'generated': [], 'pytorch': []}
        final_gates = []
        for index, seed in enumerate(self.final_seeds, 1):
            aa_source = self.measure(self.parent, self.parent, f'final-aa-source-{index}', seed=seed)
            aa_torch = self.measure(self.parent, self.parent, f'final-aa-torch-{index}', 'pytorch-self', seed=seed)
            final_gates.append({'generated':calibrate(aa_source), 'pytorch':calibrate(aa_torch)})
            windows['generated'].append(self.measure(self.parent,tested,f'final-source-{index}', seed=seed))
            windows['pytorch'].append(self.measure(self.parent,tested,f'final-pytorch-{index}', 'pytorch', seed=seed))
        g = self.calibration['generated']['threshold']
        flags = {s: [verdict(r['rows'][s],max(g,gate['generated']['threshold']))
                     for r,gate in zip(windows['generated'],final_gates)] for s in self.shapes}
        passes = any(v == ['gain']*3 for v in flags.values()) and all(v in (['gain']*3,['tie']*3) for v in flags.values())
        for cid in {self.parent,tested}:
            for sid in self.shapes:self.profile(cid,sid)
        result = {'original':self.parent, 'screening_best':self.best, 'tested':tested, 'adopted':tested if passes else self.parent,
                  'classification':flags, 'reason':self.reason or 'bounded search ended', 'windows':windows, 'model': self.ledger.counts}
        result['final_calibrations'] = final_gates
        result['costs']=self.ledger.wall_costs_sec
        result['arm']=self.arm
        result['submission_attempts']=len(self.submissions)
        if self.arm!='legacy':
            result['holdout']=self.final_holdout(result['adopted'])
            if not result['holdout']['passed']:
                result['rejected_after_holdout']=result['adopted']
                result['adopted']=self.parent
                result['holdout_fallback']=self.final_holdout(self.parent)
        self.ledger.save(self.work/'model-ledger.json')
        save(self.work / 'decision.json', result)
        return result

    def final_holdout(self,cid):
        """Evaluation-side shapes and inputs are never entered into model messages."""
        from optimization.device_worker import compile_package
        from agent.generation_validation import run as validate_inputs
        spec=read(LEARNING/'protected-holdout.json')
        folder=self.work/('holdout-'+cid[:12]);folder.mkdir(exist_ok=True)
        if (folder/'summary.json').exists():return read(folder/'summary.json')
        cases={}
        for m,n in spec['shapes']:
            key=f'{m}x{n}'
            cases[key]={'key':key,'shape':[m,n],
                'io':[[[m,n],'float16'],[[m,1] if self.task=='reduce_sum_v1' else [m,n],self.adapter.task.output_dtype]]}
        candidate=self.store.load(cid,task_key=self.task,task_hash=self.task_hash)
        started=time.monotonic()
        try:
            with device_slot(wait_seconds=120) as slot:
                package=compile_package(folder/'compile',candidate,{'task_key':self.task,'plan':self.records[cid]['plan']},
                                        240,slot,cases=cases,trace_shapes=True)
                report=validate_inputs(folder/'validation',package,self.task,list(self.final_seeds),slot)
            out={'candidate_id':cid,'passed':report['passed'],'shapes':len(cases),'uniform_cases':len(report['rows']),
                 'lifecycle_cases':len(report['rows']),'report':str(folder/'validation/report.json'),
                 'package':str(package),'note':'Held-out shape checks, not timed performance; inputs and seeds stay evaluation-side.'}
        except (RuntimeError,ValueError,OSError) as error:
            out={'candidate_id':cid,'passed':False,'stage':'holdout_compile_or_validation','error':str(error)[:1000]}
        finally:self.ledger.wall_costs_sec['evaluate_wall_sec']+=time.monotonic()-started
        save(folder/'summary.json',out)
        return out

    def initial_context(self):
        """Supply the evidence needed for a first hypothesis without separate reads."""
        candidate=self.store.load(self.parent,task_key=self.task,task_hash=self.task_hash)
        record=self.records[self.parent]
        profiles={sid:{'evidence_id':row['evidence_id'],'kernel_timing':{k:v for k,v in row['result']['kernel_timing'].items() if k!='samples_us'},
            'launch_configurations':row['result'].get('launch_configurations'),
            'hardware_counters':row['result'].get('hardware_counters'),
            'limits':row['result'].get('limits')} for sid,row in record['profiles'].items()}
        return {'task':self.task,'shapes':self.shapes,'parent_id':self.parent,
            'timing_contract':record['timing_contract'],
            'source':{name:data.decode() for name,data in candidate.files.items()},
            'source_evidence':{key:value for key,value in self.evidence.items() if key=='source:'+self.parent},
            'task_contract':(self.adapter.directory/'contract.md').read_text(),
            'development_cases':read(self.adapter.directory/'cases.json'),
            'operator_skill':{'evidence_id':'skill','sha256':hashlib.sha256(self.guidance.encode()).hexdigest(),'content':self.guidance},
            'platform':{'evidence_id':'platform','sha256':hashlib.sha256(self.api.encode()).hexdigest(),'content':self.api},
            'paired_baseline':compact(self.base),'calibration':compact(self.calibration),'profiles':profiles,
            'evidence_index':self.evidence,'budget':{'submissions':5,'model_requests':25,'tools':48,'search_seconds':3600},
            'instruction':'Use this evidence to choose a first hypothesis, normally within 3 requests; read missing details if needed. '
                'Provide affected_shapes and expected_launches (shape ID -> grid/block/kernel_count) in each proposal. '
                'All submission attempts, including preflight rejections and duplicates, consume budget. '
                'The same I/O, precision and all-shape correctness gates apply to every branch. Final unseen tests follow the search.'}


def read(path):
    return json.loads(Path(path).read_bytes())


def compact(value):
    if isinstance(value,dict):return {k:compact(v) for k,v in value.items() if k not in ('samples_us','fresh_inputs')}
    if isinstance(value,list):return [compact(v) for v in value]
    return value


def with_spread(summary):
    low, _, high = statistics.quantiles(summary['samples_us'], n=4, method='inclusive')
    return {**summary, 'relative_iqr': (high - low) / summary['median_us']}


def verdict(row, g):
    if max(row[key]['relative_iqr'] for key in ('reference','candidate')) > .10:
        return 'unstable'
    ratio = row['speedup']
    return 'gain' if ratio >= 1+g else 'regress' if ratio <= 1/(1+g) else 'tie'


def calibrate(pair):
    rows = pair['rows'].values()
    d = max(max(r['speedup'], 1/r['speedup'])-1 for r in rows)
    if d > .10 or any(verdict(r,.03)=='unstable' for r in rows):
        raise ValueError('Unstable A/A; retain recorded window before retry')
    return {'d':d, 'threshold':max(.03,3*d), 'pair':pair}


def admitted_reply(config, messages, ledger, step, work):
    from agent.generation_verified import occupancy
    from hashlib import sha256
    from urllib.parse import urlsplit, urlunsplit
    base = urlsplit(config['base_url']); endpoint = urlunsplit((base.scheme, base.netloc,'','',''))
    lock = ROOT/'results/source_generation/.admission'/(sha256(endpoint.encode()).hexdigest()+'.lock')
    until = time.monotonic()+1800
    transport = _default_transport(config['base_url'], config['timeout_seconds'])
    request_file = work / f'model-{step:02}-request.json'
    response_file = work / f'model-{step:02}-response.json'
    if request_file.exists():
        raise RuntimeError('This model request was already dispatched. Inspect its receipt before recovery.')

    def wrapped(request):
        if request_file.exists():
            raise RuntimeError('This model request was already dispatched. Inspect its receipt before recovery.')
        save(request_file, request)
        response = transport(request)
        save(response_file, response)
        return response
    while time.monotonic() < until:
        try:
            with device_slot(lock, wait_seconds=120):
                current = occupancy(endpoint)
                if current['waiting'] == 0:
                    return call_model_with_guards(model_cfg=config, messages=messages, tools=TOOLS, ledger=ledger,
                                                  step=step, transport_fn=wrapped, admission_fn=lambda: current)
        except RuntimeError as error:
            if str(error) != 'HCU reviewed-job slot is busy':
                raise
        time.sleep(5)
    raise RuntimeError('Model admission deadline reached; prior observations retained')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=TASKS)
    parser.add_argument('generation_id')
    parser.add_argument('--recover', action='store_true')
    parser.add_argument('--arm',choices=('legacy','A','B','C'),default='legacy')
    parser.add_argument('--work-name')
    parser.add_argument('--replay-host-tool', type=int)
    script = parser.parse_args()
    if ROOT.name != 'week4-generation-harness-20261212':
        raise SystemExit('Use the isolated learning root')
    pilot = Pilot(script.task, script.generation_id, recover=script.recover,arm=script.arm,
                  work_dir=LEARNING/'optimization'/script.work_name if script.work_name else None)
    if script.replay_host_tool is not None:
        if not script.recover:
            raise SystemExit('Host replay requires recovery of the same experiment')
        print(json.dumps(pilot.replay_host_failure(script.replay_host_tool)), flush=True)
    decision=pilot.run()
    print(json.dumps({k:decision[k] for k in ('original','adopted','classification','arm','submission_attempts')},ensure_ascii=False),flush=True)

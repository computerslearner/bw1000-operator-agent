"""ReduceSum adapter reusing the existing isolated CLI evaluator and hipprof."""
from hashlib import sha256 as hash_bytes
import json
import math
import statistics
import sys
import time
from pathlib import Path

from agent.feedback import normal_summary, profile_facts
from agent.registry import Registry, sha256
from agent.search import save
from runner.contract import ROOT
from runner.environment import child_environment
from runner.process import run_command


def comparison_summary(report):
    if report.get('status')!='diagnostic_measured': raise ValueError('normal comparison failed')
    rows=report['timing']['shapes']
    expected = set(report.get('full_shape_ids', [f'R{i:02}' for i in range(1, 9)]))
    if not expected or {r['shape_id'] for r in rows} != expected or len(rows) != len(expected):
        raise ValueError('confirmation must cover every development shape')
    shapes={}
    for row in rows:
        values={}
        for name in ('reference','candidate'):
            samples=row[name]['wall_group_mean_us']['samples_us']
            if len(samples)!=15 or any(type(v) not in (int,float) or not math.isfinite(v) or v<=0 for v in samples):
                raise ValueError('invalid normal-call samples')
            median=statistics.median(samples)
            q=statistics.quantiles(samples,n=4,method='inclusive')
            values[name]={'median_us':median,'relative_iqr':(q[2]-q[0])/median}
        shapes[row['shape_id']]={**values,'speedup':values['reference']['median_us']/values['candidate']['median_us']}
    return {'geomean_speedup':math.exp(sum(math.log(s['speedup']) for s in shapes.values())/len(shapes)),
        'worst_time_regression':max(1/s['speedup']-1 for s in shapes.values()),
        'max_relative_iqr':max(s[n]['relative_iqr'] for s in shapes.values() for n in ('reference','candidate')),
        'shapes':shapes}


class ReduceSumBackend:
    def __init__(self, config, config_path, directory):
        if config['task_key']!='op02_f32_weekly_v2': raise ValueError('only the registered OP02 adapter is available')
        self.config,self.config_path,self.directory=config,Path(config_path).resolve(),Path(directory)
        self.config_hash=sha256(self.config_path)
        self.registry=Registry(config,ROOT)
        self.calibration=None
        task=ROOT/'tasks/op02_f32_weekly_v2'
        self.description={'task_id':'OP02','dtype':'float32','operation':'sum over last dimension; output [M,1]',
            'correctness_scope':'all 8 shapes x 2 seeds + 3 specials + lifecycle; 20 cases',
            'numeric_contract':json.loads((task/'tolerance_record.json').read_text()),
            'shapes':json.loads((task/'cases.json').read_text())['shapes'],
            'timing_scope':'normal call including output allocation; compile/input/profile outside timing',
            'baseline':'single stage, one block per row; logical block256 and threads128'}

    def command(self, arguments, label, seconds, result_key):
        if seconds<=0: raise TimeoutError('operation wall budget exhausted')
        if sha256(self.config_path)!=self.config_hash: raise ValueError('config changed during search')
        operations=self.directory/'operations';operations.mkdir(exist_ok=True)
        folder=operations/f'{len(list(operations.iterdir())):03}_{label}';folder.mkdir()
        process=run_command([sys.executable,'-m',*arguments],folder/'process.log',
            timeout_seconds=seconds,output_limit_bytes=8*1024*1024,env=child_environment())
        save(folder/'process.json',process)
        if process['status'] in ('timed_out','output_limit','log_error'):
            raise RuntimeError(f'{label}: {process["status"]}; log={folder / "process.log"}')
        for line in reversed((folder/'process.log').read_text(errors='replace').splitlines()):
            try: message=json.loads(line)
            except json.JSONDecodeError: continue
            if isinstance(message,dict) and result_key in message:
                path=Path(message[result_key]).resolve()
                if not path.is_relative_to(ROOT/'reports') or not path.exists():
                    raise ValueError('CLI returned an unexpected report path')
                return path,process
        raise RuntimeError(f'CLI did not return a report; log={folder / "process.log"}')

    def evaluate(self,candidate,seconds):
        self.registry.verify_source(candidate['id'])
        path,process=self.command(['runner.evaluate','--task',self.config['task_key'],'--scope','all',
            '--candidate',candidate['source'],'--block',str(candidate['plan']['block']),
            '--threads',str(candidate['plan']['threads'])],'evaluate_'+candidate['id'],seconds,'report')
        report=json.loads(path.read_text())
        correct=False
        try:
            from runner.compare import validate_pair
            validate_pair(report,report,experiment='agent-registry',registry=self.registry)
            correct=True
        except ValueError: pass
        if report.get('source_hash')!=candidate['source_sha256'] or report.get('plan')!=candidate['plan']:
            raise ValueError('evaluation source/plan differs from registered candidate')
        return {'candidate_id':candidate['id'],'status':report['status'],'correct':correct,
            'failure':None if correct else {'stage':report.get('stage'),'message':str(report.get('error',report['status']))[:2000]},
            'compile_status':report.get('compile',{}).get('status'),'report':str(path),'report_sha256':sha256(path),
            'source_hash':report['source_hash'],'plan':report['plan'],'profiles':[],
            'timing':normal_summary(report) if correct and report.get('timing',{}).get('status')=='diagnostic_measured' else {},
            'cost':{'compile_seconds':report.get('compile',{}).get('seconds',0.),
                    'correctness_seconds':report.get('correctness',{}).get('seconds',0.),
                    'normal_timing_seconds':report.get('timing',{}).get('seconds',0.)},'process':process}

    def profile(self,row,shape,seconds):
        tick=time.monotonic()
        report_path=Path(row['report'])
        if sha256(report_path)!=row['report_sha256']: raise ValueError('evaluation report changed')
        path,process=self.command(['runner.profile','--baseline-report',str(report_path),'--shape-id',shape,
            '--implementation','candidate','--repeats','20'],'profile_'+row['candidate_id'],seconds,'profile')
        metadata=json.loads((path/'metadata.json').read_text())
        if metadata.get('status')!='captured': return {'status':'failed','directory':str(path)}
        self.command(['runner.profile','--analyze',str(path)],'analyze',seconds-(time.monotonic()-tick),'analysis')
        analysis_path=path/'analysis.json';analysis=json.loads(analysis_path.read_text())
        report=json.loads(report_path.read_text())
        if (metadata['baseline_sha256']!=row['report_sha256'] or
                metadata['worker']['device']['pci_bus_id']!=report['device']['pci_bus_id']):
            raise ValueError('profile provenance differs from the evaluation')
        structured = profile_facts(analysis, report, str(analysis_path), sha256(analysis_path))
        trace_path = path / 'trace.json'
        trace_bytes = trace_path.read_bytes()
        if hash_bytes(trace_bytes).hexdigest() != analysis['trace_sha256']:
            raise ValueError('raw profile trace changed after normalization')
        structured['capture_context']={'run_id':metadata['run_id'],'created_at':metadata['created_at'],
            'command':metadata['command'],'cache_policy':'disabled','runtime':report.get('runtime'),
            'trace_sha256':analysis['trace_sha256']}
        return {'status':'analyzed','directory':str(path),'analysis_sha256':sha256(analysis_path),
            'raw':{'analysis':analysis,'original_activity_trace':json.loads(trace_bytes)},
            'structured':structured,'process':process}

    def pair(self,base,row,seconds,label):
        for item in (base,row):
            if sha256(item['report'])!=item['report_sha256']: raise ValueError('input report changed')
        path,process=self.command(['runner.compare','--baseline-report',base['report'],'--candidate-report',row['report'],
            '--experiment','agent-registry','--registry',str(self.config_path)],label,seconds,'report')
        report=json.loads(path.read_text())
        return {'report':str(path),'report_sha256':sha256(path),'process':process,**comparison_summary(report)}

    def calibrate(self,baseline,seconds):
        result=self.pair(baseline,baseline,seconds,'baseline_self_control')
        noise=max(abs(1/s['speedup'])-1 if s['speedup']<1 else s['speedup']-1 for s in result['shapes'].values())
        protocol=self.config['protocol']
        self.calibration={'status':'calibrated' if noise<=protocol['max_relative_iqr'] and
            result['max_relative_iqr']<=protocol['max_relative_iqr'] else 'unstable',
            'self_control':result,'observed_max_relative_side_difference':noise,
            'min_gain':max(protocol['min_gain_floor'],3*noise),
            'max_relative_iqr':protocol['max_relative_iqr'],
            'baseline_timing':{key:{'median_us':value['reference']['median_us'],
                'relative_iqr':value['reference']['relative_iqr'],'scope':'fresh_process_normal_self_control',
                'source_report':result['report'],'samples':15} for key,value in result['shapes'].items()},
            'meaning':'development noise guard from this run; not a frozen platform threshold'}
        return self.calibration

    def confirm(self,base,row,seconds):
        if not self.calibration or self.calibration['status']!='calibrated':
            return {'status':'not_confirmed','confirmed':False,'reason':'baseline self-control unstable or missing'}
        protocol=self.config['protocol'];tick=time.monotonic();runs=[]
        for i in range(protocol['confirmation_runs']):
            runs.append(self.pair(base,row,seconds-(time.monotonic()-tick),f'confirmation_{i}'))
        confirmed=all(r['geomean_speedup']>=1+self.calibration['min_gain'] and
            r['worst_time_regression']<=protocol['max_shape_regression'] and
            r['max_relative_iqr']<=protocol['max_relative_iqr'] for r in runs)
        return {'status':'confirmed' if confirmed else 'not_confirmed','confirmed':confirmed,'runs':runs,
                'thresholds':self.calibration,'max_shape_regression':protocol['max_shape_regression']}

"""V6 bounded search: observations -> plans -> execution -> confirmation or rollback."""
import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from agent.feedback import feedback_view, diagnose
from agent.registry import Registry, validate_decision, sha256


def save(path, value):
    temporary = Path(path).with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n',encoding='utf-8')
    temporary.replace(path)


def validate_settings(config):
    if config.get('purpose','optimization') not in ('integration','optimization'):
        raise ValueError('purpose must be integration or optimization')
    if type(config.get('decision_repair_limit',0)) is not int or not 0<=config.get('decision_repair_limit',0)<=2:
        raise ValueError('decision repair limit must be 0, 1 or 2')
    fields = ('new_candidates', 'model_calls', 'profile_calls', 'wall_seconds',
              'evaluation_seconds', 'profile_seconds', 'confirmation_seconds')
    budgets = config['budgets']
    if set(budgets) != set(fields) or any(type(budgets[k]) is not int or budgets[k] < 0 for k in fields):
        raise ValueError('all budgets must be explicit nonnegative integers')
    if any(budgets[k] <= 0 for k in fields if k.endswith('seconds')):
        raise ValueError('operation and wall time limits must be positive')
    p = config['protocol']
    if (p['profile_shape'] not in ('R05','R06','R07') or type(p['stagnation_limit']) is not int
            or p['stagnation_limit'] < 1 or type(p['confirmation_runs']) is not int or p['confirmation_runs'] < 2):
        raise ValueError('invalid profile, stagnation or independent confirmation policy')
    for key in ('max_relative_iqr','min_gain_floor','max_shape_regression'):
        if type(p[key]) not in (int,float) or not math.isfinite(p[key]) or not 0 < p[key] < 1:
            raise ValueError('finite fractional development thresholds required')


def metric(row, max_spread):
    if not row.get('correct') or not row.get('timing'):
        return None
    values = []
    for data in row['timing'].values():
        value, spread = data['median_us'], data['relative_iqr']
        if (type(value) not in (int,float) or not math.isfinite(value) or value <= 0
                or not math.isfinite(spread) or spread > max_spread):
            return None
        values.append(value)
    return math.exp(sum(math.log(v) for v in values)/len(values))


def run_search(config, registry, backend, *, output_dir, policy='fixed', mode='F3', choose=None,
               clock=time.monotonic):
    validate_settings(config)
    if policy not in ('fixed','live') or mode not in ('F0','F1','F2','F3'):
        raise ValueError('invalid policy or feedback mode')
    if policy == 'live' and choose is None:
        raise ValueError('live policy requires a model client')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    path = output_dir/'trajectory.json'
    started = clock()
    budget, protocol = config['budgets'], config['protocol']
    integration = config.get('purpose','optimization')=='integration'
    state = {'schema_version':'agent-search-v1','created_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        'configuration':copy.deepcopy(config),'registry':copy.deepcopy(registry.candidates),
        'execution_context':{'cpu_affinity':sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,
                             'python':sys.version},
        'framework_sources':{p.name:sha256(p) for p in Path(__file__).parent.glob('*.py')},
        'config_sha256':hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest(),
        'policy':policy,'feedback_mode':mode,'status':'running','outcome':None,'stop_reason':None,
        'purpose':'integration' if integration else 'optimization','performance_eligible':False,
        'history':[],'decisions':[],'strategy_switches':[], 'profile_events':[],
        'best_valid':None,'best_observed':None,'best_improved':None,
        'default_modified':False,'formal_performance_eligible':False,
        'calibration':None,'confirmation':None,
        'cost':{'evaluation_attempts':0,'new_candidate_attempts':0,'model_calls':0,
                'model_tokens':0,'model_usage_unknown_calls':0,'profile_attempts':0,
                'compile_seconds':0.,'correctness_seconds':0.,'normal_timing_seconds':0.,
                'evaluation_wall_seconds':0.,'model_wall_seconds':0.,'profile_wall_seconds':0.,
                'calibration_wall_seconds':0.,'confirmation_wall_seconds':0.,'total_wall_seconds':0.}}
    attempts = {s:0 for s in registry.strategies}
    stagnation = {s:0 for s in registry.strategies}
    strategy = registry.candidates[registry.baseline]['strategy']
    best_metric = None
    decision_repairs=0
    last_rejection=None

    def remaining(): return max(0., budget['wall_seconds']-(clock()-started))
    def persist():
        state['cost']['total_wall_seconds'] = clock()-started
        save(path,state)

    def add_profile(row, shape):
        if remaining() <= 0 or state['cost']['profile_attempts'] >= budget['profile_calls']:
            return
        if any(p.get('candidate_id')==row['candidate_id'] and p.get('shape_id')==shape for p in state['profile_events']):
            return
        state['cost']['profile_attempts'] += 1
        persist()
        tick=clock()
        try:
            data=backend.profile(row,shape,min(remaining(),budget['profile_seconds']))
        except Exception as exc:
            data={'status':'failed','error':repr(exc)}
        state['cost']['profile_wall_seconds'] += clock()-tick
        state['profile_events'].append({'candidate_id':row['candidate_id'],'shape_id':shape,**data})
        if data.get('status')=='analyzed':
            data['rule_diagnosis']=diagnose(data['structured'])
            row['profiles'].append(data)
        persist()

    def evaluate(candidate_id):
        nonlocal best_metric
        candidate = registry.candidates[candidate_id]
        registry.verify_source(candidate_id)
        state['cost']['evaluation_attempts'] += 1
        if candidate_id != registry.baseline:
            state['cost']['new_candidate_attempts'] += 1
            attempts[candidate['strategy']] += 1
        persist()
        tick=clock()
        try:
            row=backend.evaluate(candidate,min(remaining(),budget['evaluation_seconds']))
        except Exception as exc:
            row={'candidate_id':candidate_id,'status':'platform_error','correct':False,
                 'compile_status':'unknown','timing':{},'profiles':[],'error':repr(exc)}
        state['cost']['evaluation_wall_seconds'] += clock()-tick
        for key in ('compile_seconds','correctness_seconds','normal_timing_seconds'):
            state['cost'][key] += row.get('cost',{}).get(key,0.)
        row.setdefault('profiles',[])
        if integration:
            row['timing_eligible']=False
            row['timing_warning']='Integration-only observations; ranking and promotion are disabled.'
        state['history'].append(row)
        value=None if integration else metric(row,protocol['max_relative_iqr'])
        if value is not None and (best_metric is None or value < best_metric):
            best_metric=value; state['best_observed']=candidate_id
            stagnation[candidate['strategy']]=0
        elif candidate_id != registry.baseline and not integration:
            stagnation[candidate['strategy']] += 1
        persist()
        return row

    persist()
    try:
        baseline=evaluate(registry.baseline)
        if not baseline.get('correct') or not baseline.get('timing'):
            state['stop_reason']='baseline_failed_or_unstable'
            return state
        tick=clock()
        try:
            state['calibration']=backend.calibrate(baseline,min(remaining(),budget['confirmation_seconds']))
        except Exception as exc:
            state['calibration']={'status':'failed','error':repr(exc)}
        state['cost']['calibration_wall_seconds'] += clock()-tick
        if state['calibration'].get('status')!='calibrated' and not integration:
            state['stop_reason']='baseline_failed_or_unstable'
            return state
        if state['calibration'].get('baseline_timing'):
            baseline['initial_timing']=baseline['timing']
            baseline['timing']=state['calibration']['baseline_timing']
            baseline['timing_refresh_source']=state['calibration'].get('self_control',{}).get('report')
        best_metric=metric(baseline,protocol['max_relative_iqr'])
        if best_metric is None and not integration:
            state['stop_reason']='baseline_failed_or_unstable'
            return state
        state['best_valid']=registry.baseline
        state['best_observed']=None if integration else registry.baseline
        state['performance_eligible']=not integration
        persist()
        if mode in ('F2','F3'):
            add_profile(baseline,protocol['profile_shape'])
        while remaining()>0:
            available=[key for key in registry.available(state['history'])
                if attempts[registry.candidates[key]['strategy']] < registry.strategies[registry.candidates[key]['strategy']]['max_attempts']]
            permitted={strategy,*registry.strategies[strategy]['fallback']}
            available=[key for key in available if registry.candidates[key]['strategy'] in permitted]
            terminal = ('candidate_budget_exhausted' if state['cost']['new_candidate_attempts'] >= budget['new_candidates']
                        else 'candidate_space_exhausted' if not available else None)
            if not integration and mode != 'F0' and stagnation[strategy] >= protocol['stagnation_limit']:
                alternatives=[k for k in available if registry.candidates[k]['strategy'] != strategy]
                if alternatives: available=alternatives
            if policy=='fixed':
                if terminal: state['stop_reason']=terminal; break
                preferred=[k for k in available if registry.candidates[k]['strategy']==strategy]
                key=(preferred or available)[0]
                decision={'action':'evaluate','candidate_id':key,'reason':'preregistered fixed order'}
            else:
                if state['cost']['model_calls'] >= budget['model_calls']:
                    state['stop_reason']='model_budget_exhausted'; break
                history=feedback_view(state['history'],mode)
                allowed=[] if terminal else available
                evidence_ids={'task:contract'} | {'source:'+key for key in registry.candidates}
                for row in history:
                    evidence_ids |= {row['candidate_id']+':'+shape+':normal' for shape in row.get('timing',{})}
                    for profile in row.get('profiles',[]):
                        evidence_ids |= {f['id'] for f in profile.get('observations',[])}
                        evidence_ids.add('profile:'+row['candidate_id']+':raw')
                profile_allowed=(not terminal and mode in ('F2','F3') and state['cost']['profile_attempts'] < budget['profile_calls'])
                payload={'task':config['task_key'],'phase':'final_review' if terminal else 'search',
                    'purpose':state['purpose'],'performance_ranking_enabled':state['performance_eligible'],
                    'contract':getattr(backend,'description',{}),'history':history,
                    'allowed_candidates':[registry.candidates[k] for k in allowed],
                    'strategy_registry':registry.strategies,
                    'source_snippets':{key:(registry.root/item['source']).read_text(encoding='utf-8')[:6000] for key,item in registry.candidates.items()},
                    'evidence_ids':sorted(evidence_ids),'profile_allowed':profile_allowed,
                    'remaining_candidate_budget':max(0,budget['new_candidates']-state['cost']['new_candidate_attempts']),
                    'remaining_profile_budget':budget['profile_calls']-state['cost']['profile_attempts'] if mode in ('F2','F3') else 0,
                    'feedback_mode':mode,'common_priors':config.get('common_priors',[])}
                payload['allowed_profile_requests']=[{'candidate_id':r['candidate_id'],'shape_id':shape}
                    for r in state['history'] if r['correct'] for shape in ('R05','R06','R07')
                    if profile_allowed and not any(p['candidate_id']==r['candidate_id'] and p['shape_id']==shape
                                                 for p in state['profile_events'])]
                if last_rejection is not None: payload['last_rejection']=last_rejection
                if config.get('expert_rules_in_model_feedback') and mode in ('F2','F3'):
                    payload['expert_rule_increment']=[p['rule_diagnosis'] for r in state['history'] for p in r.get('profiles',[])]
                    payload['feedback_condition']=mode+'+expert_rules'
                decision_dir=output_dir/f"model_{state['cost']['model_calls']:02}"
                decision_dir.mkdir()
                save(decision_dir/'input.json',payload)
                state['cost']['model_calls'] += 1
                state['cost']['model_usage_unknown_calls'] += 1
                persist(); tick=clock(); usage_accounted=False
                try:
                    decision,meta=choose(payload,decision_dir,min(remaining(),config.get('model',{}).get('timeout_seconds',60)))
                    state['cost']['model_tokens'] += meta.get('total_tokens',0)
                    if meta.get('usage_reported'): state['cost']['model_usage_unknown_calls'] -= 1
                    usage_accounted=True
                    save(decision_dir/'parsed.json',{'decision':decision,'metadata':meta})
                    validate_decision(decision,allowed,{r['candidate_id'] for r in state['history'] if r['correct']},evidence_ids,profile_allowed)
                    if decision['action']=='profile' and any(
                            p['candidate_id']==decision['candidate_id'] and p['shape_id']==decision['shape_id']
                            for p in state['profile_events']):
                        raise ValueError('duplicate profile request')
                except Exception as exc:
                    if not usage_accounted and (decision_dir/'response.json').exists():
                        try:
                            usage=json.loads((decision_dir/'response.json').read_text(encoding='utf-8')).get('usage') or {}
                            tokens=usage.get('total_tokens')
                            if type(tokens) is int and tokens>=0:
                                state['cost']['model_tokens'] += tokens
                                state['cost']['model_usage_unknown_calls'] -= 1
                        except (ValueError,AttributeError): pass
                    state['decisions'].append({'status':'rejected','error':repr(exc),'directory':str(decision_dir)})
                    if decision_repairs<config.get('decision_repair_limit',0):
                        decision_repairs+=1
                        last_rejection={'reason':repr(exc),'instruction':'Choose only from the explicit allowed action lists; this repair consumes a model call.'}
                        continue
                    state['stop_reason']='invalid_model_decision'; break
                finally:
                    state['cost']['model_wall_seconds'] += clock()-tick
                    persist()
            state['decisions'].append({'status':'accepted','decision':decision})
            if decision['action']=='stop':
                state['stop_reason']=terminal or 'model_stopped'; break
            if decision['action']=='profile':
                row=next(r for r in state['history'] if r['candidate_id']==decision['candidate_id'])
                add_profile(row,decision['shape_id']); continue
            key=decision['candidate_id']
            next_strategy=registry.candidates[key]['strategy']
            new_strategy=next_strategy != strategy
            if new_strategy:
                state['strategy_switches'].append({'from':strategy,'to':next_strategy,'candidate_id':key,'reason':decision['reason']})
            strategy=next_strategy
            row=evaluate(key)
            if row['correct'] and mode in ('F2','F3') and new_strategy:
                add_profile(row,protocol['profile_shape'])
        if state['stop_reason'] is None: state['stop_reason']='wall_budget_exhausted'
        if state['performance_eligible'] and state['best_observed'] not in (None,registry.baseline) and remaining()>0:
            row=next(r for r in state['history'] if r['candidate_id']==state['best_observed'])
            tick=clock(); persist()
            try:
                state['confirmation']=backend.confirm(baseline,row,min(remaining(),budget['confirmation_seconds']))
            except Exception as exc:
                state['confirmation']={'status':'failed','confirmed':False,'error':repr(exc)}
            state['cost']['confirmation_wall_seconds'] += clock()-tick
            if state['confirmation'].get('confirmed'):
                state['best_improved']=row['candidate_id']; state['best_valid']=row['candidate_id']
        return state
    except Exception as exc:
        state['error']=repr(exc); state['stop_reason']='framework_error'
        return state
    finally:
        if state['stop_reason'] is None: state['stop_reason']='interrupted'
        state['status']='completed' if state['stop_reason'] not in ('framework_error','baseline_failed_or_unstable','invalid_model_decision','interrupted') else 'failed'
        state['outcome']=('integration_validated_no_performance_claim' if integration and state['status']=='completed'
                          else 'development_gain_confirmed' if state['best_improved'] else 'target_not_met')
        persist()


def launch_search(config_path, *, policy='fixed', mode='F3'):
    from runner.contract import ROOT
    from agent.backend import ReduceSumBackend
    from agent.advisor import Advisor
    import fcntl
    config_path=(ROOT/config_path).resolve()
    if not config_path.is_relative_to(ROOT/'configs'): raise ValueError('config must be inside configs/')
    config=json.loads(config_path.read_text())
    registry=Registry(config,ROOT)
    run_id=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S_')+uuid.uuid4().hex[:8]
    directory=ROOT/'results/agent'/run_id
    directory.parent.mkdir(parents=True,exist_ok=True)
    with (ROOT/'temp/profile-agent.lock').open('w') as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise ValueError('another project profile-agent run holds the lock')
        original_affinity=os.sched_getaffinity(0)
        try:
            requested=config.get('runtime',{}).get('cpu_affinity')
            if requested is not None:
                if not requested or any(type(c) is not int or c not in original_affinity for c in requested):
                    raise ValueError('requested CPU affinity is outside the allowed process set')
                os.sched_setaffinity(0,set(requested))
            backend=ReduceSumBackend(config,config_path,directory)
            choose=Advisor(config['model']).propose if policy=='live' else None
            state=run_search(config,registry,backend,output_dir=directory,policy=policy,mode=mode,choose=choose)
        finally:
            os.sched_setaffinity(0,original_affinity)
    return state,directory


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/agent_reduce_sum_thinking.json')
    parser.add_argument('--policy',choices=('fixed','live'),default='fixed')
    parser.add_argument('--feedback',choices=('F0','F1','F2','F3'),default='F3')
    args=parser.parse_args()
    state,directory=launch_search(args.config,policy=args.policy,mode=args.feedback)
    print(json.dumps({'status':state['status'],'outcome':state['outcome'],'best_valid':state['best_valid'],
                      'trajectory':str(directory/'trajectory.json')},ensure_ascii=False))
    return 0 if state['status']=='completed' else 2


if __name__=='__main__': raise SystemExit(main())

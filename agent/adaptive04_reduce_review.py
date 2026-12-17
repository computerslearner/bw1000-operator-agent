"""Offline ReduceSum mechanism review; never calls a model or device."""
import argparse
import json
import os
from pathlib import Path


def run(source_root,out):
    try:
        from agent import adaptive_decisions as decisions
    except ImportError:
        import adaptive_decisions as decisions
    source_root=Path(source_root).resolve();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    plan=json.loads((source_root/'plan.json').read_text(encoding='utf-8'));os.environ['HLK_ADAPTIVE_TARGETS']=plan['target_registry_json']
    result=json.loads((source_root/'reduce-l01-result.json').read_text(encoding='utf-8'));history=result['history']
    facts=dict(wave=64,cu=80,lds_limit=65536)
    tried=[decisions.decision_key(h['decision']) for h in history]
    options=decisions.options('reduce_sum_v1','L01',[512,4096],facts,tried=[])
    tried_strategies={h['decision']['strategy'] for h in history}
    available_strategies={v['strategy'] for v in options.values()}
    rows_parallel_seen='rows_parallel' in tried_strategies
    new_mechanism=bool(available_strategies-tried_strategies)
    review=dict(task='reduce_sum_v1',shape='L01',dims=[512,4096],model_requests=0,
        g0=result['g0'],tried_decisions=tried,available_choice_count=len(options),
        available_strategies=sorted(available_strategies),tried_strategies=sorted(tried_strategies),
        mechanism_coverage=dict(row_grouping=rows_parallel_seen,column_parallel=True,partial_sum_dim1=True,
                                second_stage_merge=False,atomics=False,synchronization_cost='not separately measured'),
        candidate_speedups=[h['metrics']['wall_vs_parent'] for h in history],
        candidate_iqrs=[h['iqr'] for h in history],
        new_mechanism_available=new_mechanism,
        decision='no_new_request' if rows_parallel_seen and not new_mechanism else 'request_may_be_justified',
        reason='Both timed candidates already use the only registered rows_parallel mechanism; remaining legal choices are parameter variants and no second-stage atomic/merge route is admitted.' if rows_parallel_seen and not new_mechanism else 'An untried registered strategy remains.',
        evidence='reduce-l01-result.json')
    (out/'reduce-l01-review.json').write_text(json.dumps(review,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(review,ensure_ascii=False,indent=2))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('source_root',type=Path);cli.add_argument('out',type=Path);a=cli.parse_args();run(a.source_root,a.out)

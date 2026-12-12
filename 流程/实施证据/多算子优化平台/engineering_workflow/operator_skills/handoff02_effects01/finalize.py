"""Archive-only audit; no candidate/model/GPU calls. Run after completion."""
import base64
import csv
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path('/srv/shaowenjie-storage/hlk')
OUT = ROOT / 'results/engineering/operator_skills/handoff02_effects01'
ACTIVE = OUT / 'recovery03'


def read(p): return json.loads(Path(p).read_bytes())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p, v): Path(p).write_text(json.dumps(v, indent=2, sort_keys=True) + '\n')


def main():
    assert (ACTIVE / 'completion.json').is_file()
    spec = read(ACTIVE / 'protocol.json')
    packages = read(ACTIVE / 'packages.json')
    graphs = {}
    for task, definition in spec['tasks'].items():
        graphs[task] = {'roles': {}, 'parent_final_changed_shapes': []}
        for role, identity in definition['roles'].items():
            receipt = packages[task][role]
            assert sha(receipt['path']) == receipt['sha256']
            package = read(receipt['path'])
            assert package['manifest'] == identity['manifest'] and package['plan'] == identity['plan']
            assert package['image'] == spec['runtime_image']
            assert len(package['cases']) == 8
            cases = {}
            for shape, row in package['cases'].items():
                graph = row['graph']
                cases[shape] = dict(io=row['io'], calls=graph['calls'], workspace=graph['workspace'],
                    binaries_sha256=[hashlib.sha256(base64.b64decode(x)).hexdigest() for x in graph['binaries']])
            assert cases == receipt['graphs']
            graphs[task]['roles'][role] = dict(candidate=identity['candidate'], manifest=identity['manifest'],
                source_files=identity['files'], requested_plan=identity['plan'], package_sha256=receipt['sha256'], cases=cases)
        for shape in definition['shapes']:
            key = 'x'.join(str(shape[a]) for a in definition['contract']['shape_axes'])
            if graphs[task]['roles']['parent']['cases'][key] != graphs[task]['roles']['final']['cases'][key]:
                graphs[task]['parent_final_changed_shapes'].append(shape['shape_id'])
    save(OUT / 'compiled-identity.json', graphs)
    pairs = []
    for result in sorted(ACTIVE.glob('runs/*/*/*/published/result.json')):
        data = read(result)
        definition = spec['tasks'][data['task']]
        for sid, row in data['rows'].items():
            for name, comparison in row['comparisons'].items():
                left, right = spec['comparisons'][name]
                pairs.append(dict(task=data['task'], shape_id=sid, shape='x'.join(map(str, row['shape'])),
                    window=data['request']['window'], repeat=data['request']['repeat'], comparison=name,
                    status=comparison['status'], left_us=comparison.get('reference_us'), right_us=comparison.get('candidate_us'),
                    ratio=comparison.get('ratio'), source_identity=comparison.get('identity', False),
                    stable=comparison.get('stable', False), gain=comparison.get('gain'),
                    max_relative_iqr=comparison.get('max_relative_iqr'),
                    pid=data['pid'], started=data['started'], finished=data['finished'], pci=data['device']['pci_bus_id'],
                    protocol_sha256=data['request']['protocol_sha256'],
                    left_candidate='PyTorch' if left=='torch' else definition['roles'][left]['candidate'],
                    right_candidate=definition['roles'][right]['candidate'],
                    left_input_sha256=row['checks'][left].get('input_sha256'),
                    right_input_sha256=row['checks'][right].get('input_sha256'),
                    receipt=str(result.relative_to(OUT)), receipt_sha256=sha(result)))
    with (OUT / 'process-pairs.csv').open('w', newline='') as stream:
        writer=csv.DictWriter(stream, fieldnames=list(pairs[0]));writer.writeheader();writer.writerows(pairs)
    gen=read(OUT / 'historical-generation-cost.json')
    selected = [v['historical_trajectory_cost'] for v in spec['tasks'].values()]
    costs={'selected_generation': dict(physical_requests=sum(v['model_calls'] for v in gen.values()),
                tokens=sum(v['reported_tokens'] for v in gen.values()), model_seconds=sum(v['model_service_seconds'] for v in gen.values()),
                includes_failed_attempts=True, missing_usage=sum(v['missing_usage'] for v in gen.values())),
        'selected_optimization_chain': dict(physical_requests=sum(v.get('physical_requests',v.get('physical_model_requests',0)) for v in selected),
                tokens=sum(v.get('tokens',v.get('reported_tokens',0)) for v in selected),
                model_seconds=sum(v.get('model_seconds',v.get('model_service_seconds',0)) for v in selected),
                scope='seven frozen F3 seed71203 trajectories plus reused Residual handoff01; includes failures/duplicates/retained parents'),
        'full_feedback_study':spec['historical_all_feedback_cost'],
        'generation_release_stage_summary':spec['generation_stage_cost'],
        'new_evaluation':{}, 'new_model_requests':0,
        'accounting':'Selected 14 handoff02 requests overlap full 128 feedback requests; do not add. Generation stage cohort and selected parent production are different scopes. Build seconds include compiler process/admission; worker wall includes check/timing/IO; do not add nested categories.',
        'money':None, 'billing':'No registered price; no monetary inference'}
    for label, folder in [('original_missing_image',OUT),('binding_failure',OUT/'recovery01'),
                          ('admission_failure',OUT/'recovery02'),('completed_observation',ACTIVE)]:
        receipts=list(folder.glob('build/*/*/receipt.json'))
        runs=list(folder.glob('runs/*/*/*/attempt-*/process.json'))
        compiler=list(folder.glob('build/*/*/compile/process.json'))
        costs['new_evaluation'][label]=dict(unique_build_receipts=len(receipts),
            successful_builds=sum(read(p)['status']=='compiled' for p in receipts),
            failed_or_unavailable_builds=sum(read(p)['status']!='compiled' for p in receipts),
            build_wall_seconds=sum(read(p)['seconds'] for p in receipts),
            compiler_processes=len(compiler), compiler_process_seconds=sum(read(p)['seconds'] for p in compiler),
            worker_processes=len(runs), worker_process_seconds=sum(read(p)['seconds'] for p in runs),
            worker_exit_states=[read(p)['status'] for p in runs])
    probes=list((OUT/'runtime-recovery').rglob('process.json'))
    costs['environment_probes']=dict(processes=len(probes),seconds=sum(read(p)['seconds'] for p in probes),
        exit_states=[read(p)['status'] for p in probes])
    costs['completed_observation_components']=read(ACTIVE/'summary.json')['new_cost']
    save(OUT/'costs.json',costs)
    # Preserve the exact scorer and supporting runtime code, without importing it.
    code=OUT/'code';code.mkdir(exist_ok=True)
    manifest=[]
    for record in spec['source_files']:
        path=Path(record['path']);assert sha(path)==record['sha256']
        dest=code/path.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,dest);manifest.append(dict(source=str(path),snapshot=str(dest.relative_to(OUT)),sha256=sha(dest)))
    for name in ['analysis/linkage_recompute.py','tests/test_linkage_evaluation.py','tests/test_linkage_recompute.py']:
        dest=code/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,dest)
        manifest.append(dict(source=str(ROOT/name),snapshot=str(dest.relative_to(OUT)),sha256=sha(dest)))
    save(code/'manifest.json',manifest)
    print(json.dumps(dict(packages=sum(len(v['roles']) for v in graphs.values()), csv_rows=len(pairs), costs=costs)))


if __name__=='__main__':main()

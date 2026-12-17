"""Run adaptive registry diagnostics through the formal container runner, without scoring."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path

from agent.generation import read
from agent.source_scoring import bound
from runner.process import save

if __package__:
    from . import adaptive_scope as scope
else:
    import adaptive_scope as scope


def run(root):
    plan=read(root/'plan.json');registry=plan['target_registry_json']
    if scope.registry_sha256()!=plan['target_registry_sha256']:
        # Host process uses the same canonical JSON as the plan.
        os.environ['HLK_ADAPTIVE_TARGETS']=registry
    os.environ['HLK_ADAPTIVE_TARGETS']=registry
    os.environ['HLK_ADAPTIVE_DIAG_TASK']='layernorm_compat_v1';os.environ['HLK_ADAPTIVE_DIAG_SHAPE']='L02'
    work=root/'registry-runner-diagnostic-final2'
    if work.exists():raise RuntimeError('final diagnostic directory already exists; refusing overwrite')
    work.mkdir(parents=True,exist_ok=False)
    import optimization.device_worker as worker
    old_boot=worker.BOOT
    fd=os.open(os.devnull,os.O_RDONLY)
    try:
        lines=old_boot.splitlines();index=None
        for i in range(len(lines)-1,-1,-1):
            if re.search(r'\bexec\s+python(?:\s+[-m\w.]*)*\s+runner\.evaluate\b',lines[i]):
                index=i;break
        source='device_worker.BOOT'
        if index is None:
            entry=getattr(worker,'ENTRYPOINT','')
            entry_lines=entry.splitlines()
            for i in range(len(entry_lines)-1,-1,-1):
                if re.search(r'\bexec\s+python(?:\s+[-m\w.]*)*\s+runner\.evaluate\b',entry_lines[i]):
                    index=i;lines=entry_lines;source='device_worker.ENTRYPOINT';break
        if index is None:raise RuntimeError('formal BOOT/ENTRYPOINT evaluate exec line not found')
        original_boot='\n'.join(lines)+'\n'
        lines[index]='exec python /adaptive.py --diagnostic'
        diagnostic_boot='\n'.join(lines)+'\n'
        (work/'boot-repr.json').write_text(json.dumps(dict(source=source,original_repr=repr(original_boot),diagnostic_repr=repr(diagnostic_boot),
             original_sha256=hashlib.sha256(original_boot.encode()).hexdigest(),diagnostic_sha256=hashlib.sha256(diagnostic_boot.encode()).hexdigest()),ensure_ascii=False,indent=2)+'\n')
        worker.BOOT=diagnostic_boot
        with scope.ScopedContainers('layernorm_compat_v1','L02'):
            command,_=worker.container(work,memory='2g')
            log=worker.run_container(work,command,['--adaptive-diagnostic'],120,fd)
    except Exception as error:
        result=dict(status='runner_diagnostic_failed',error=type(error).__name__+': '+str(error),
                    command=json.loads((work/'adaptive-scope-command.json').read_text()) if (work/'adaptive-scope-command.json').exists() else None,
                    process=json.loads((work/'process.json').read_text()) if (work/'process.json').exists() else None)
        save(root/'registry-runner-diagnostic-final2.json',result);raise
    finally:
        os.close(fd);worker.BOOT=old_boot
    output=log.read_text().strip().splitlines()
    result=json.loads(output[-1]);result.update(status='passed',image_digest=os.environ.get('HLK_SCORING_IMAGE'),
        boot=json.loads((work/'boot-repr.json').read_text()),command_sha256=hashlib.sha256(json.dumps(read(work/'adaptive-scope-command.json'),sort_keys=True).encode()).hexdigest() if (work/'adaptive-scope-command.json').exists() else None,
        process=json.loads((work/'process.json').read_text()),command=read(work/'adaptive-scope-command.json') if (work/'adaptive-scope-command.json').exists() else None)
    save(root/'registry-runner-diagnostic-final2.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('root',type=Path);run(cli.parse_args().root.resolve())

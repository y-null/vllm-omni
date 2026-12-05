import datetime
import json
from pathlib import Path
import sys
from vllm.entrypoints.cli.main import main

command_path=Path(sys.argv[1])
commands=json.loads(command_path.read_text())
if command_path.parent.name in ['refill-off-c16','refill-on-c16']:
    probe=list(commands[-1])
    for flag,value in [('--max-concurrency','32'),('--num-prompts','128'),('--num-warmups','0'),('--result-filename','refill-queue-probe.json')]:
        probe[probe.index(flag)+1]=value
    commands.append(probe)
    (command_path.parent/'supplemental-commands.json').write_text(json.dumps([probe],indent=2))

for command in commands:
    sys.argv=command
    print('PHASE_START',datetime.datetime.now().isoformat(),json.dumps(command),flush=True)
    try:
        main()
    except SystemExit as e:
        if e.code not in (None,0):raise
    out=Path(command[command.index('--result-dir')+1])/command[command.index('--result-filename')+1]
    d=json.loads(out.read_text())
    n=int(command[command.index('--num-prompts')+1])
    assert d['completed']==n and d['failed']==0,(out.name,d.get('completed'),d.get('failed'))
    assert not d.get('seed_tts_content_evaluated'), 'unexpected quality evaluation'
    if '--seed-tts-locale' in command:
        assert d.get('num_audio_rtf_samples')==n,(out.name,'missing audio',d.get('num_audio_rtf_samples'))
    if command_path.parent.name in ['final-budget','h200-recovered'] and '--duplex-eval-split' in command:
        for key in ['num_duplex_client_ttfp_ms_samples','num_duplex_busy_rtf_samples','num_duplex_stall_ratio_samples']:
            assert d.get(key)==n,(out.name,'native coverage failure',key,d.get(key),n)
        artifacts=d['omni_duplex_eval']
        assert artifacts['published']==n and not artifacts.get('published_with_unfinished_responses') and not artifacts.get('failed_diagnostics') and not artifacts.get('artifact_errors'),artifacts
    print('PHASE_END',out.name,{k:d.get(k) for k in ['completed','failed','mean_audio_ttfp_ms','mean_audio_rtf','num_duplex_busy_rtf_samples','mean_duplex_busy_rtf','mean_duplex_stall_ratio']},flush=True)

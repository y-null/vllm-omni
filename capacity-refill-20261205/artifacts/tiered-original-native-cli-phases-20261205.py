import datetime
import json
from pathlib import Path
import sys
from vllm.entrypoints.cli.main import main

commands=json.loads(Path(sys.argv[1]).read_text())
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
    print('PHASE_END',out.name,{k:d.get(k) for k in ['completed','failed','mean_audio_ttfp_ms','mean_audio_rtf','num_duplex_busy_rtf_samples','mean_duplex_busy_rtf','mean_duplex_stall_ratio']},flush=True)

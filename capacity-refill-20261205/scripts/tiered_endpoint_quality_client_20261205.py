import datetime,json,sys
from pathlib import Path
from vllm.entrypoints.cli.main import main as cli_main
def main():
    commands=json.loads(Path(sys.argv[1]).read_text())
    for cmd in commands:
        sys.argv=cmd
        print('QUALITY_START',datetime.datetime.now().isoformat(),json.dumps(cmd),flush=True)
        try:cli_main()
        except SystemExit as e:
            if e.code not in (None,0):raise
        expected=int(cmd[cmd.index('--num-prompts')+1])
        d=json.loads((Path(cmd[cmd.index('--result-dir')+1])/cmd[cmd.index('--result-filename')+1]).read_text())
        assert d['completed']==expected and d['failed']==0
        assert d.get('seed_tts_content_evaluated')==expected
        assert d.get('seed_tts_sim_evaluated')==expected
        assert d.get('seed_tts_utmos_evaluated')==expected
        assert all(not d.get(k) for k in ['seed_tts_request_failed','seed_tts_no_pcm','seed_tts_asr_failed','seed_tts_empty_audio','seed_tts_sim_failed','seed_tts_utmos_failed'])
        assert d['seed_tts_content_error_mean']<=0.05 and d['seed_tts_sim_mean']>=0.8
        print('QUALITY_END',{k:d.get(k) for k in ['seed_tts_content_evaluated','seed_tts_content_error_mean','seed_tts_sim_evaluated','seed_tts_sim_mean','seed_tts_utmos_evaluated','seed_tts_utmos_mean']},flush=True)
if __name__=='__main__':main()

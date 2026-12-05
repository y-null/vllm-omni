from vllm.entrypoints.cli.main import main

if __name__ == '__main__':
    from multiprocessing.process import BaseProcess
    import os
    from pathlib import Path
    import sys
    import traceback
    original_terminate = BaseProcess.terminate
    def trace_startup_termination(self):
        if not (Path(os.environ['POLICY_RUN_DIR'])/'ready.json').exists():
            print('STARTUP_PROCESS_TERMINATION',self.name,self.pid,flush=True)
            traceback.print_stack(limit=18)
        return original_terminate(self)
    BaseProcess.terminate = trace_startup_termination
    sys.argv[0] = 'vllm'
    main()

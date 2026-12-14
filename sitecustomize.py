import sys,importlib.machinery as machinery
class Hook:
    def find_spec(self,name,path,target=None):
        if name!='vllm_omni.clients.duplex': return
        spec=machinery.PathFinder.find_spec(name,path)
        orig=spec.loader.exec_module
        def install(mod):
            orig(mod)
            get=mod.EventCollector.audio_bytes
            def capture(self,*args,**kwargs):
                data=get(self,*args,**kwargs)
                frame=sys._getframe(1)
                if data and frame.f_code.co_filename.endswith('omni_duplex_eval_runner.py') and 'output' in frame.f_locals:
                    from pathlib import Path
                    dest=Path(frame.f_locals['output']).with_suffix('.wav')
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    mod.write_pcm16_wav(dest,data,sample_rate_hz=self.output_sample_rate_hz or 24000)
                return data
            mod.EventCollector.audio_bytes=capture
        spec.loader.exec_module=install
        return spec
sys.meta_path.insert(0,Hook())

"""Keep client collectors for an untimed post-benchmark audio/continuity probe."""
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import sys
import wave

from vllm_omni.benchmarks.audio_continuity import compute_continuity_stats
from vllm_omni.clients.duplex import EventCollector

collectors = []
original_init = EventCollector.__init__
def remember_collector(self, *args, **kwargs):
    original_init(self, *args, **kwargs)
    collectors.append(self)
EventCollector.__init__ = remember_collector

def write_wav(path, pcm, rate):
    with wave.open(str(path), 'wb') as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(pcm)

def flush_captures():
    root = Path(os.environ['C64_DUPLEX_CAPTURE_DIR'])
    root.mkdir(parents=True, exist_ok=False)
    sessions = []
    for session_index, collector in enumerate(collectors):
        origin = collector.event_received_at_s[0] if collector.event_received_at_s else 0.0
        records = []
        for response_index, response_id in enumerate(collector.response_ids):
            chunks = collector.response_audio.get(response_id, [])
            if not chunks:
                continue
            arrivals = [stamp for event, stamp in zip(collector.events, collector.event_received_at_s)
                        if event.get('type') in {'response.audio.delta', 'response.output_audio.delta'}
                        and collector.response_id(event) == response_id and event.get('delta')]
            assert len(arrivals) == len(chunks), (len(arrivals), len(chunks))
            rate = collector.output_sample_rate_hz
            folder = root / f'session-{session_index:02d}' / f'response-{response_index:02d}'
            folder.mkdir(parents=True)
            pcm = b''.join(chunks)
            write_wav(folder/'full.wav', pcm, rate)
            pieces = []
            for index, (chunk, stamp) in enumerate(zip(chunks, arrivals)):
                name = f'chunk-{index:03d}.wav'
                write_wav(folder/name, chunk, rate)
                pieces.append(dict(file=name, received_at_s=stamp-origin, pcm_bytes=len(chunk),
                    pcm_sha256=hashlib.sha256(chunk).hexdigest(), duration_s=len(chunk)/(rate*2)))
            done = next((event.get('response', {}) for event in reversed(collector.events)
                         if event.get('type') == 'response.done'
                         and collector.response_id(event) == response_id), None)
            record = dict(response_id=response_id, folder=str(folder.relative_to(root)),
                sample_rate_hz=rate, duration_s=len(pcm)/(rate*2), pcm_sha256=hashlib.sha256(pcm).hexdigest(),
                text=collector.response_text(response_id), response_done=done,
                continuity=dataclasses.asdict(compute_continuity_stats(arrivals, [len(c) for c in chunks], rate)),
                chunks=pieces)
            (folder/'packets.json').write_text(json.dumps(record, ensure_ascii=False, indent=2))
            records.append(record)
        sessions.append(dict(ordinal=session_index, response_ids=collector.response_ids, audio_responses=records))
    record = dict(scope='post-timed C8 n8 warm-service probe, excluded from primary benchmark',
                  constructor_observer_only=True, sessions=sessions,
                  audio_responses=sum(len(s['audio_responses']) for s in sessions))
    (root/'index.json').write_text(json.dumps(record, ensure_ascii=False, indent=2))
    assert record['audio_responses'] > 0, record
    print('Captured native duplex audio responses:', record['audio_responses'], flush=True)

from vllm.entrypoints.cli.main import main
try:
    result = main()
finally:
    flush_captures()
sys.exit(result)

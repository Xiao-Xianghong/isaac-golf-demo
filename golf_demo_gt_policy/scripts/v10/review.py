"""Record the actual v10 camera feeds and the decisions made from them."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
from PIL import Image


def write_frames(frames):
    for path, image in frames:
        picture = Image.fromarray(image).convert('RGB')
        picture.thumbnail((960, 540), Image.Resampling.LANCZOS)
        picture.save(path, quality=85)


class Review:
    def __init__(self, output, product, rgb, version=10):
        import omni.replicator.core as rep

        self.version = version
        self.output = output/'replay'
        (self.output/'frames').mkdir(parents=True)
        self.product = product
        self.rgb = rgb
        self.reference = rep.AnnotatorRegistry.get_annotator('ReferenceTime')
        self.reference.attach([self.product])
        self.overview_tag = None
        sources = ('gate',) if version==10 else ('ball',)
        self.streams = {name:[] for name in ('wide',*sources)}
        self.samples = {name:[] for name in sources}
        self.states = []
        self.last_state = None
        self.end = 0.
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='v10-review')
        self.pending = []
        self.closed = False

    def overview(self, now):
        from isaacsim.core.simulation_manager import SimulationManager

        reference = self.reference.get_data()
        if not isinstance(reference, dict) or not reference.get('referenceTimeDenominator'):
            return None
        tag = (int(reference['referenceTimeNumerator']),int(reference['referenceTimeDenominator']))
        if tag == self.overview_tag:
            return None
        manager = SimulationManager._simulation_manager_interface
        frame_time = manager.get_simulation_time_at_time(tag)
        stamp = now - max(0., SimulationManager.get_simulation_time() - frame_time)
        color = np.asarray(self.rgb.get_data())
        if color.ndim!=3 or color.shape[-1] not in (3,4) or not color.size:
            return None
        self.overview_tag = tag
        return stamp, color, None

    def append(self, tracking, decision, now, phase):
        self.end = max(now,self.end)
        state = {**decision,'phase':phase}
        changed = state != self.last_state
        if changed:
            self.states.append({'time':now,**state})
            self.last_state = state

        # Preserve every processed visual measurement, even when JPEG writing
        # is backlogged. Explicit nulls distinguish missing data from zero.
        for name,(stamp,_,measured) in tracking.last_images.items():
            samples = self.samples[name]
            if not samples or stamp > samples[-1]['time']:
                position = None
                if measured is not None:
                    position = measured.world[1] if name == 'ball' else measured.value
                samples.append({'time':stamp,
                    'mm':None if position is None else 1000*position,
                    'direction':getattr(tracking,name).direction if measured else None})

        self.pending = [job for job in self.pending if not job.done()]
        if len(self.pending)>=2:
            return
        batch = []
        feeds = dict(tracking.last_images)
        wide = self.streams['wide']
        if not wide or now >= wide[-1]['time']+.099:
            frame = self.overview(now)
            if frame is not None:
                feeds['wide'] = frame
        for name,(stamp,image,measured) in feeds.items():
            frames = self.streams[name]
            if frames and (stamp <= frames[-1]['time'] or
                           (not changed and stamp < frames[-1]['time']+.095)):
                continue
            filename = f'frames/{name}-{len(frames):05}.jpg'
            box = None
            if measured and measured.box is not None:
                h,w = image.shape[:2]
                x,y,bw,bh = measured.box
                box = [x/w,y/h,bw/w,bh/h]
            frames.append({'time':stamp,'file':filename,'box':box})
            batch.append((self.output/filename,image.copy() if name=='wide' else image))
        if batch:
            self.pending.append(self.executor.submit(write_frames,batch))

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.reference.detach([self.product])
        finally:
            self.executor.submit(self.publish)
            self.executor.shutdown(wait=False)

    def publish(self):
        log = self.output.parent/'online_timing.jsonl'
        events = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        streams = {name:[f for f in frames if (self.output/f['file']).is_file()]
                   for name,frames in self.streams.items()}
        data = {'version':self.version,'streams':streams,'samples':self.samples,
                'states':self.states,'events':events,'end':self.end}
        payload = json.dumps(data,allow_nan=False).replace('<','\\u003c')
        template = Path(__file__).with_name('review.html').read_text(encoding='utf-8')
        path = self.output/'replay.html'
        path.write_text(template.replace('/* RUN */',payload),encoding='utf-8')
        print('[GolfV10Replay] '+str(path),flush=True)

"""Nonblocking local pipe client. Stop cancels a job; close releases the worker."""
from pathlib import Path
from datetime import datetime
import json,os,select,subprocess


class VisionWorkerClient:
    def __init__(self,root,runtime):
        self.root=Path(root);self.ready=False;self.identity=None;self.current_id=None
        self.next_id=0;self.message=None;self.buffer=b'';self.closed=False;self.error=None
        folder=self.root/'logs/v9/model_workers';folder.mkdir(parents=True,exist_ok=True)
        self.log_path=folder/(datetime.now().strftime('%Y%m%d-%H%M%S')+f'-gui{os.getpid()}.log')
        self.log=self.log_path.open('w')
        env=os.environ.copy()
        for name in ('PYTHONPATH','PYTHONHOME','LD_LIBRARY_PATH'):env.pop(name,None)
        env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=os.environ.get('GOLF_VISION_GPU', str(runtime['vision_gpu'])),OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
        python = self.root.parent / runtime['python']
        self.process=subprocess.Popen([str(python),str(self.root/'scripts/v9/vision_model_worker.py')],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,env=env)

    def send(self,message):
        self.process.stdin.write((json.dumps(message)+'\n').encode());self.process.stdin.flush()

    def poll(self):
        if self.closed:return
        while select.select([self.process.stdout],[],[],0)[0]:
            data=os.read(self.process.stdout.fileno(),65536)
            if not data:break
            self.buffer+=data
            while b'\n' in self.buffer:
                line,self.buffer=self.buffer.split(b'\n',1);message=json.loads(line)
                if message['type']=='ready':self.ready=True;self.identity=message
                elif message['type']=='startup_failed':self.error=message['error']
                elif message.get('id')==self.current_id:self.message=message
        if self.error:raise RuntimeError('Vision model loading failed: '+self.error)
        if self.process.poll() is not None:raise RuntimeError('Vision model worker exited; see '+str(self.log_path))

    def submit(self,folder, *, observed_geometry=False):
        self.cancel();self.next_id+=1;self.current_id=self.next_id;self.message=None
        self.send({'op':'observe','id':self.current_id,'folder':str(folder),
                   'observed_geometry':observed_geometry})
        return self.current_id

    def cancel(self):
        if not self.closed and self.current_id is not None and self.process.poll() is None:
            self.send({'op':'cancel','id':self.current_id})
        self.current_id=None;self.message=None

    def close(self):
        if self.closed:return
        self.closed=True;self.current_id=None
        if self.process.poll() is None:
            try:self.send({'op':'shutdown'});self.process.wait(timeout=2)
            except (BrokenPipeError,subprocess.TimeoutExpired):
                self.process.terminate()
                try:self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:self.process.kill();self.process.wait()
        self.process.stdin.close();self.process.stdout.close();self.log.close()

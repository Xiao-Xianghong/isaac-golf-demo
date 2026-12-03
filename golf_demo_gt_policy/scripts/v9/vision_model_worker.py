"""Scene-owned local worker: one DINO/SAM instance, serial fresh RGB-D jobs."""
from pathlib import Path
import contextlib,json,os,sys,threading,time,traceback
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))


class ObservationCancelled(Exception):
    pass


def serve():
    control=sys.stdout;lock=threading.Lock();condition=threading.Condition()
    state={'pending':None,'active_id':None,'cancel':None,'stop':False}

    def send(message):
        with lock:
            control.write(json.dumps(message)+'\n');control.flush()

    def read_requests():
        try:
            for line in sys.stdin:
                request=json.loads(line)
                with condition:
                    if request['op']=='observe':
                        if state['cancel'] is not None:state['cancel'].set()
                        state['pending']=request;condition.notify()
                    elif request['op']=='cancel':
                        if state['active_id']==request['id'] and state['cancel'] is not None:state['cancel'].set()
                        if state['pending'] is not None and state['pending']['id']==request['id']:state['pending']=None
                    elif request['op']=='shutdown':break
        finally:
            with condition:
                state['stop']=True;state['pending']=None
                if state['cancel'] is not None:state['cancel'].set()
                condition.notify()

    threading.Thread(target=read_requests,daemon=True,name='v9 vision requests').start()
    started=time.perf_counter()
    try:
        with contextlib.redirect_stdout(sys.stderr):
            from golf_demo_gt_policy.scripts.v9.observe_course_rgbd import observe
            from golf_demo_gt_policy.scripts.v10.observe_course_rgbd import observe as measure_geometry
            from golf_demo_gt_policy.scripts.perception import GolfObserver
            observer=GolfObserver('cuda');observer.torch.cuda.synchronize()
        identity={'pid':os.getpid(),'model_load_count':1,'load_seconds':time.perf_counter()-started,
                  'dino_object_id':id(observer.detector.model),'sam_object_id':id(observer.predictor.model)}
        send(dict(type='ready',**identity))
    except Exception:
        send({'type':'startup_failed','error':traceback.format_exc()});return
    while True:
        with condition:
            condition.wait_for(lambda:state['stop'] or state['pending'] is not None)
            if state['stop']:break
            request=state['pending'];state['pending']=None
            cancel=threading.Event();state['cancel']=cancel;state['active_id']=request['id']
        folder=Path(request['folder']);started=time.perf_counter()
        def checkpoint():
            if cancel.is_set():raise ObservationCancelled()
        send({'type':'started','id':request['id']})
        try:
            with (folder/'perception.log').open('w') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                print('V9_PERSISTENT_MODELS '+json.dumps(identity),flush=True)
                algorithm = measure_geometry if request.get('observed_geometry') else observe
                result = algorithm(folder,'cuda',observer=observer,check_cancel=checkpoint)
                checkpoint()
                result['model_worker']=dict(identity,request_id=request['id'])
                (folder/'perception.json').write_text(json.dumps(result,indent=2)+'\n')
            send({'type':'completed','id':request['id'],'status':result['status'],'seconds':time.perf_counter()-started})
        except ObservationCancelled:
            (folder/'observation_cancelled.json').write_text(json.dumps({'id':request['id'],'pid':os.getpid()}))
            send({'type':'cancelled','id':request['id']})
        except Exception:
            error=traceback.format_exc()
            (folder/'perception_failure.json').write_text(json.dumps({'status':'FAILED','error':error},indent=2))
            send({'type':'failed','id':request['id'],'error':error})
        finally:
            with condition:
                state['active_id']=None;state['cancel']=None


if __name__=='__main__':serve()

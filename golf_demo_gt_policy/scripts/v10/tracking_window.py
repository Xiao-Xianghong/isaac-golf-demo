"""Native Kit window for the exact frames and decisions used by v10."""
import time

def hide_legacy_v10_window():
    from omni.ui import Workspace

    for title in ('Golf v10 Live Tracking', 'Golf v10 Gate Tracking'):
        window = Workspace.get_window(title)
        if window:
            window.visible = False

def display_decision(controller, tracking, decision, now, version=10):
    """Evaluate the same readiness predicates at the current observation time."""
    windows = {'ball':None,'gate':None}
    command = None
    if controller is not None and controller.planned and decision['stage'] != 'Stopped':
        prepared, struck = controller.prepare_started, controller.strike_command
        if struck is not None:
            command = ('Forward swing', struck, controller.passage is not None)
            if now == struck:
                windows = {'ball':True if version==11 else None,
                           'gate':True if controller.passage is not None else None}
        elif version==11:
            windows['ball'] = decision['allowed'] if decision['stage'] in ('Prepare','Forward swing') else None
        elif controller.phase == 'back_hold':
            if controller.passage is not None:
                windows['gate'] = decision['stage']=='Forward swing' and decision['allowed']
            if decision['stage'] == 'Preparing':
                decision = {**decision,'stage':'Forward swing','reason':'Holding at the end of the backswing'}
        if command is None and prepared is not None:
            command = ('Prepare', prepared, False)
    del windows['gate' if version==11 else 'ball']
    return {**decision,'windows':windows,'command':command}


def overlay(image, box, allowed):
    color = {True:(48,235,103,255),False:(255,66,69,255),None:(161,176,187,255)}[allowed]
    frame = image.copy()
    if box is not None:
        x,y,w,h = box
        x1,y1 = min(x+w,frame.shape[1]-1),min(y+h,frame.shape[0]-1)
        stroke = 4
        frame[y:y+stroke,x:x1] = color
        frame[y1-stroke:y1,x:x1] = color
        frame[y:y1,x:x+stroke] = color
        frame[y:y1,x1-stroke:x1] = color
    return frame


class TrackingWindow:
    def __init__(self, version=10):
        import omni.ui as ui

        self.version = version
        title = 'Golf v10 Gate Tracking' if version==10 else 'Golf v11 Live Tracking'
        self.window = ui.Window(title,width=470,height=340,visible=True)
        self.providers = {}
        self.labels = {}
        self.gate_view = None
        self.last_gate_image = None
        self.rendered = {}
        self.last_command = None
        self.confirm_until = 0.
        with self.window.frame:
            with ui.VStack(spacing=7):
                self.status = ui.Label('Press Play to start tracking',height=25)
                self.confirmation = ui.Label('',height=22)
                with ui.HStack(spacing=8):
                    for name in ('gate',) if version==10 else ('ball',):
                        with ui.VStack(spacing=4):
                            title = 'Moving Door Panel' if name=='gate' else 'Moving Ball'
                            ui.Label(title,height=20)
                            provider = ui.ByteImageProvider()
                            self.providers[name] = provider
                            view = ui.ImageWithProvider(provider)
                            if name=='gate':
                                self.gate_view = view
                                view.visible = False
                            self.labels[name] = ui.Label('Awaiting camera',height=22)

    def _set_image(self, name, image):
        import cv2

        size = (image.shape[1]//2,image.shape[0]//2)
        preview = cv2.resize(image,size,interpolation=cv2.INTER_AREA)
        self.providers[name].set_bytes_data(list(preview.tobytes()),list(size))

    def update(self, tracking, decision):
        wall = time.monotonic()
        command = decision['command']
        if command != self.last_command:
            self.last_command = command
            self.confirm_until = wall + .6 if command else 0.
        if not self.window.visible:
            return
        confirmed = command is not None and wall < self.confirm_until
        self.confirmation.text = f'{command[0]} sent at {command[1]:.3f} s' if confirmed else ''
        if confirmed and (self.version==11 or command[2]):
            self.confirmation.text += ' | Timing window confirmed'
        self.confirmation.style = {'color':0xff66dc8f}
        self.status.text = decision['stage']+' | '+decision['reason']
        self.status.style = {'color':0xff66dc8f if decision['allowed'] else 0xffbbc0c3}
        if self.gate_view is not None and 'gate' not in tracking.last_images:
            self.labels['gate'].text = (
                'Previous frame | awaiting new door view' if self.last_gate_image is not None
                else 'Awaiting door view')
        for name,(stamp,image,measured) in tracking.last_images.items():
            allowed = decision['windows'][name]
            # Keep the command confirmation visible through the brief transition
            # to active motion. Independent windows take precedence once waiting.
            show_confirmation = confirmed and allowed is None and (
                command[2] if name=='gate' else self.version==11)
            key = (stamp,allowed,show_confirmation)
            if self.rendered.get(name)==key:
                continue
            self.rendered[name] = key
            tracker = getattr(tracking,name)
            frame = overlay(image,measured.box if measured else None,True if show_confirmation else allowed)
            self._set_image(name,frame)
            if name=='gate':
                self.last_gate_image = image
                self.gate_view.visible = True
            if measured is None:
                self.labels[name].text = 'Target out of view'
                continue
            direction = ({-1:'-Y',0:'stationary',1:'+Y'} if name=='ball' else
                         {-1:'descending',0:'stationary',1:'rising'})[tracker.direction]
            window = ('Confirmed at command' if show_confirmation else
                      {True:'Window open',False:'Window closed',None:'Inactive'}[allowed])
            self.labels[name].text = f'{measured.value*1000:+.1f} mm  |  {direction}  |  {stamp:.3f} s  |  {window}'

    def reset(self):
        self.rendered.clear()
        self.last_command = None
        self.confirm_until = 0.
        self.status.text = 'Press Play to start tracking'
        self.confirmation.text = ''
        for name,provider in self.providers.items():
            if name=='gate' and self.last_gate_image is not None:
                self._set_image(name,self.last_gate_image)
                self.labels[name].text = 'Last frame | simulation stopped'
                continue
            provider.set_bytes_data([0,0,0,255],[1,1])
            self.labels[name].text = 'Awaiting camera'

    def close(self):
        self.window.destroy()

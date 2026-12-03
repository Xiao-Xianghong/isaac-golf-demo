"""Physical door drive, independent of the golf policy and its inference pauses."""
from pathlib import Path
import sys
from omni.behavior.scripting.core import BehaviorScript

workspace = str(Path(__file__).resolve().parents[2])
if workspace not in sys.path:
    sys.path.insert(0, workspace)
from golf_demo_court.scripts.lift_gate import DEFAULT, motion, validate


class LiftGateBehavior(BehaviorScript):
    def on_init(self):
        self.last_time = self.timeline.get_current_time()
        self.elapsed = 0.
        self._read_parameters()

    def _read_parameters(self):
        prim = self.stage.GetPrimAtPath(self.prim_path)
        self.parameters = {key: prim.GetAttribute('gate:'+key).Get() for key in DEFAULT['parameters']}
        validate(self.parameters)

    def _target(self):
        # Scene preparation replaces CourtComponents at the same paths.
        # Never retain a USD attribute handle across that replacement.
        return self.stage.GetAttributeAtPath(str(self.prim_path)+'/LiftJoint.drive:linear:physics:targetPosition')

    def on_play(self):
        self._read_parameters()
        self.last_time = self.timeline.get_current_time()

    def on_stop(self):
        self.elapsed = 0.
        target = self._target()
        if target:
            target.Set(motion(0., self.parameters)[0])

    def on_update(self, current_time, delta_time):
        now = self.timeline.get_current_time()
        dt = max(0., now-self.last_time)
        self.last_time = now
        if dt <= 0:
            return
        self.elapsed += dt
        lift, _ = motion(self.elapsed, self.parameters)
        self._target().Set(lift)

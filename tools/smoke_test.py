"""Run one complete V10 or V11 attempt in an installed Isaac Sim runtime."""
import argparse
import os
from pathlib import Path
import sys
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('version', type=int, choices=(10, 11))
    parser.add_argument('--timeout', type=float, default=480, help='wall seconds')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    runtime = Path(os.environ['ISAAC_PATH'])
    project = root / 'golf_demo_gt_policy'
    sys.path.insert(0, str(root))
    from isaacsim import SimulationApp

    extension_paths = []
    for name in ('extscache', 'extsUser', 'extsDeprecated'):
        folder = runtime / name
        if folder.is_dir():
            extension_paths.extend(('--ext-folder', str(folder)))
    app = SimulationApp({'headless': True, 'renderer': 'RaytracedLighting', 'multi_gpu': False,
                         'disable_viewport_updates': True, 'fast_shutdown': True,
                         'width': 480, 'height': 350, 'extra_args': extension_paths},
                        experience=str(project / 'config/golf_capture.kit'))
    try:
        import carb
        import numpy as np
        import omni.timeline
        import omni.usd
        from omni.behavior.scripting.core import ScriptManager

        carb.settings.get_settings().set('/app/scripting/ignoreWarningDialog', True)
        context = omni.usd.get_context()
        timeline = omni.timeline.get_timeline_interface()
        scene = project / 'scenes' / f'golf_demo_gt_policy_v{args.version}.usd'
        if not context.open_stage(str(scene)):
            raise RuntimeError(f'Could not open {scene}')
        for _ in range(20):
            app.update()
        scripts = ScriptManager.get_instance()._prim_to_scripts['/World/GolfPolicy']
        behavior = next(script for script in scripts.values() if script)
        behavior.stage.GetPrimAtPath('/World/GolfPolicy').GetAttribute('golf:randomSeed').Set(20261115)
        timeline.play()
        deadline = time.monotonic() + args.timeout
        previous_phase = None
        while time.monotonic() < deadline:
            app.update()
            if behavior.error:
                raise RuntimeError(behavior.error)
            observer, control, evaluator = behavior.observer, behavior.controller, behavior.evaluator
            phase = control.phase if control else observer.phase
            if phase != previous_phase:
                print(f'V{args.version} time={timeline.get_current_time():.3f} phase={phase}', flush=True)
                previous_phase = phase
            if not control or control.strike_command is None or not evaluator:
                continue
            outcome = None
            if args.version == 10 and evaluator.success:
                outcome = 'ball in cup'
            if args.version == 11 and control.ball_release_s is not None:
                velocity = evaluator.ball.get_velocities()[0].numpy()[0]
                if np.dot(velocity[:2], control.direction[:2]) > .2:
                    outcome = 'incoming ball struck forward'
            if outcome:
                assert control.observation['operation_counts']['component_template_fits'] == 0
                print(f'V{args.version} PASS: {outcome}; {observer.output}', flush=True)
                timeline.stop()
                for _ in range(16):
                    app.update()
                return
            if control.result is not None:
                raise RuntimeError(f'V{args.version} finished without the expected physical outcome')
        raise TimeoutError(f'Timed out in phase {previous_phase}')
    finally:
        app.close()


if __name__ == '__main__':
    main()

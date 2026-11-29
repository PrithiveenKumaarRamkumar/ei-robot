# SO-101 "buddy arm" simulation

An SO-101 robot arm that reacts to a person, simulated in **Isaac Lab 3.0 with Newton physics and
the Newton Warp renderer** (no Isaac Sim needed). Its gripper is the robot's "head" and its
wrist camera is the robot's eye.

## What the simulation does

The system has three layers that exchange JSON messages over UDP. This is the "swarm bus", also
used by IRO, the companion robot.

```
PERCEPTION ──PerceptionMsg──► DECISION ──behaviour──► ACTION (motion ─► simulated SO-101)
 wrist camera / IRO / voice    state machine           ▲ task result (success / failure)
 ──CommandMsg / EventMsg────►  config/rules.yaml ◄─────┘
```

- **Perception** (`buddy/perception/`):
  - The robot sees the person only through its own wrist camera. It fits the head outline to get
    the person's direction and distance.
  - Object permanence: the robot remembers a person while it looks elsewhere.
  - A rule-based intent-to-interact score.
  - Emotions from the scripted person.
  - Voice cues: a scripted voice in the sim; a Vosk interface is ready for a real microphone.
- **Decision** (`buddy/decision/`, `config/rules.yaml`):
  - a state machine whose rules you can edit in the YAML file;
  - the robot sleeps when nobody is around;
  - it wakes either when IRO reports someone approaching, or on its own (a voice cue, or a slow
    peek every 20–30 s), set by `wake_mode`;
  - it listens and tracks the person's head with its gaze;
  - it reacts to emotions (happy, sad, comforted) and to commands from IRO.
- **Action** (`buddy/motion/`):
  - expressive behaviours from ELEGNT (Hu et al. 2025): sleep (a curled pose that breathes),
    wake, listen, happy, sad, dance, startle, remind;
  - animation principles from Takayama et al. 2011 ("Expressing Thought"): **forethought** (look
    at the target before acting) and **reaction** (to success or failure);
  - a real physics grasp to offer a mug, or hand over a note, with failure detection and one retry.
- **IRO** (`buddy/iro/`, `buddy/scenarios/`): a simulated IRO with a procedural model. It watches
  the room, reports approaching people and sends commands, all over the same bus.
- **Scene** (`buddy/sim/`, `assets/`):
  - a cozy room with a wood desk;
  - a mug with a handle, and a notepad;
  - the SO-101 in its real colours;
  - a minimal overlay: "Person present" / "No one", the current state, the wrist-camera inset,
    and the subtitles and bus messages.
  - All assets are procedural (`tools/build_*_assets.py`); nothing third-party was downloaded.

### The two final scenarios

1. **"The forgotten note"** (`--scenario note`):
   - A seated person asks for their note.
   - IRO thinks, turns to the desk and sends `hand_note` to the arm.
   - The arm wakes, looks at the note and tries to grasp it. The first grasp misses on purpose
     (it misjudges the height), so the arm reports the failure to IRO.
   - It retries and succeeds, holds the note out until the person takes it, then reports success.
2. **M1 v2 in the room** (`config/demo_m1_v2.yaml`): the full behaviour sequence.
   - IRO reports a person approaching; the arm notices and wakes.
   - Listen, happy, sad, comforted, happy, remind.
   - Bring the cup (a real grasp, handed over toward the person), dance, startle.
   - The person leaves; the arm reacts to being left alone, then goes back to sleep.

## Setup

1. **Isaac Lab 3.0 with Newton.** Follow the Isaac Lab install guide for the Newton backend, using
   a `uv` virtual environment. This project was developed with Isaac Lab commit `b03345bbf` (main,
   3.0.0):
   - Python 3.12, torch 2.11 + CUDA 13.0, Newton 1.8.0.dev0, warp 1.17;
   - an RTX GPU with 8 GB.

   The SO-101 robot comes from `isaaclab_assets` (`SO101_CFG`); its USD downloads on first use.
2. **Python packages:** the project also needs PyYAML and Pillow (both are already in the Isaac Lab
   environment) and numpy.
3. **ffmpeg** (only for recording MP4s):
   - Put `ffmpeg` on PATH, or set `BUDDY_FFMPEG` to its full path.
   - The default encoder is `h264_mf` (Windows). On other systems set `BUDDY_VCODEC=libx264`.
4. Set `PY` to the Isaac Lab environment's Python:
   - Windows: `set PY=<IsaacLab>\.venv\Scripts\python.exe`
   - Linux: `PY=<IsaacLab>/.venv/bin/python`

## Running

From this `simulation/` folder:

```bat
rem tests that need no simulator
%PY% tests\test_kinematics.py
%PY% tests\test_decision.py
%PY% tests\test_wrist_perception.py
%PY% tests\test_sleep_offer.py
%PY% tests\test_forgotten_note.py

rem optional: rebuild the procedural assets (deterministic; the built files are already included)
%PY% tools\build_room_assets.py
%PY% tools\build_iro_assets.py

rem 1) "The forgotten note" (first grasp fails, retry succeeds)
%PY% scripts\run_sim.py --scenario note --record outputs\forgotten_note.mp4

rem 2) M1 v2 in the room
%PY% scripts\run_sim.py --perception script --script config\demo_m1_v2.yaml --wake-mode iro --record outputs\m1_demo_v2_room.mp4

rem interactive: a live window, keys typed into it (o = offer cup, h = "hey", j = IRO sees a person)
%PY% scripts\run_sim.py --perception keyboard --live
```

It runs headless unless `--visualizer` is given.
- Start-up takes about 3 minutes.
- When recording, the sim runs at about 0.4–0.5× real time.
- The forgotten note is about 60 s of sim time; M1 v2 is about 130 s.

**Settings (environment variables):**

| Variable | Default | Options |
| --- | --- | --- |
| `BUDDY_ENV` | `room` | `plain` |
| `BUDDY_IRO` | `v2` (realistic IRO) | `stand_in` |
| `BUDDY_SSAA` | `2` (supersampling) | |
| `BUDDY_FFMPEG` | | path to ffmpeg |
| `BUDDY_VCODEC` | | H.264 encoder |
| `BUDDY_FONT_DIR` | the Windows fonts folder | overlay fonts |

## Folder layout

| Folder | Contents |
| --- | --- |
| `buddy/` | `messages.py` and `bus.py` (message format, UDP), `perception/`, `decision/`, `motion/` (pure numpy: kinematics, poses, behaviours, grasp), `robots/` (sim adapter, LeRobot stub), `iro/`, `scenarios/`, `sim/` (scene, looks, overlay) |
| `config/` | `rules.yaml` (decision rules), demo timelines (`demo_*.yaml`) |
| `scripts/` | `run_sim.py` (sim + decision + motion, live or recorded), `fake_perception.py` (send messages by hand), `voice_listener.py` |
| `tools/` | asset builders, plus probe, preview and dry-run tools used during development |
| `tests/` | tests that need no simulator |
| `assets/` | room, mug, note and IRO USD files and procedural textures |

## Known limitations

- **Simulation-only physics settings** (never for the real arm):
  - the mug and note weigh 300 g;
  - the contacts use an elliptic friction cone, a high `impratio`, multi-point contacts and
    torsional friction.

  These work around MuJoCo's soft contacts. On a real SO-101, test the grasp first with a light
  plastic cup, a gentle squeeze and reduced speeds, and re-tune the grasp constants in
  `buddy/motion/grasp.py`.
- **Real arm:** the LeRobot adapter (`buddy/robots/lerobot_so101.py`) is only a stub. Units and
  zero offsets must be checked against the real arm's calibration.
- **Perception is simulated:**
  - the head is found by semantic segmentation of a sphere;
  - emotions come from the script;
  - webcam perception (YOLOv8-pose + DeepFace) and a learned intent model are not built yet.
- **The person is simple:** a head sphere, a torso capsule and capsule arms; there is no animated
  human. The Newton renderer has no skinning.
- **Renderer limits (Newton Warp):** no reflections, emissive surfaces or soft shadows.
  ovrtx (RTX) could give higher-quality stills later.
- **IRO's size** (35 cm tall, 30 cm wide) is a guess until the real robot is measured.
- **The wrist camera has to be moved by hand** every step (`scene.follow_wrist_cam`), because the
  Newton renderer doesn't carry a camera attached to a robot link.
- **The note scenario's first miss** is scripted (the plan is 6 cm too high), to show the
  failure → retry path.

## References

- Hu et al. 2025, *ELEGNT*: expressive vs. functional movement for a non-anthropomorphic robot.
- Takayama, Dooley & Ju, HRI 2011, *Expressing Thought: Improving Robot Readability with
  Animation Principles*.

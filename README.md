# webcam-teleoperation-to-vla-policy

**Simulation only. No physical robot was used.** A simulated SO-101 arm (MuJoCo) learns to lift a cube, place it on a marker, or sort it into a named tray, from demonstrations recorded with a webcam.

![Live teleoperation: the operator's hand, seen by the webcam on the right, steers the simulated arm](docs/media/live_hand_teleoperation.gif)

*Live teleoperation, screen recording: the operator's hand (webcam, right) steers the simulated SO-101 arm toward the right tray with the green cube. The clip is a 19-second cut and ends while the arm is still carrying the cube, so it shows the control, not a finished sort. Full clip: [live_hand_teleoperation.mp4](docs/media/live_hand_teleoperation.mp4). A finished sort, replayed from a recorded demonstration: [human_teleop_replay_seed4216.mp4](docs/media/human_teleop_replay_seed4216.mp4).*

## The trained policy acting alone (45-second video)

![The trained ACT policy puts the green cube in the right tray with no human input: front and wrist camera](docs/media/policy_sorts_right.gif)

1. **A human demonstrates.** Webcam hand tracking steers the simulated arm (first clip above), and each demonstration records the camera images and the joint positions at every step.
2. **The demonstrations become training data.** An ACT policy is trained on them.
3. **The robot acts alone.** The trained policy reads the two camera images and the joint positions and moves the arm by itself, with no human input. The video shows four development seeds (60001, 60003, 60004, 60000), each one a success as reported by the simulator, not by the policy. These four were picked as successes; the same policy scores 61/100 on the 100 development seeds, so about 4 in 10 episodes fail.

The picture is a GIF of the full video, four episodes one after the other (full quality: [policy_sorts_right.mp4](docs/media/policy_sorts_right.mp4), no sound). Simulation only. Recorded with `env -u PYTHONPATH MUJOCO_GL=egl uv run python -m rll.sort_harness score --policy lerobot-cuda:runs/20261212T185842Z-sort-act-right-noisy/sort-right_act-train/checkpoints/040000/pretrained_model --tray right --seeds dev --video 60001,60003,60004,60000` (exit 0, 61/100, do-nothing 0/100, random 0/100; folder `runs/20261214T094858Z-sort-harness`).

**The question.** A new robot task needs demonstrations and a trained policy. How far can a webcam and free GPUs get in simulation, and where does it fail? Motivation only, nothing here reproduces these papers: camera-based teleoperation as a low-cost way to collect demonstrations ([AnyTeleop](https://arxiv.org/abs/2307.04577)) and cheaper vision-language-action training ([SmolVLA](https://arxiv.org/abs/2506.01844)).

## Approach

![Architecture: collect demonstrations, train a policy, score it in a closed loop against an independent checker](docs/media/architecture.svg)

1. **Demonstrate.** Lift and some sorting demos come from webcam hand tracking (MediaPipe), with a grasp assist that finishes the grasp. Place demos and most sorting demos come from a scripted expert.
2. **Data.** LeRobot dataset: a 96x128 camera image, six joint positions and a task sentence per step. Lift: 100 human demos, 16,075 frames.
3. **Train.** ACT and SmolVLA (LeRobot 0.7.0) on free Colab and Kaggle GPUs.
4. **Score.** Closed loop in MuJoCo. Success is read from the simulator's state, never from the policy. Every score also runs a do-nothing and a random policy, which must stay at 0 of 100.

More detail: [Architecture](docs/ARCHITECTURE.md), [Data card](docs/DATASET.md).

## Tools

| Part | Tool |
|---|---|
| Simulation | MuJoCo, SO-101 arm model |
| Teleoperation | MediaPipe hand tracking, webcam |
| Policies | LeRobot 0.7.0: ACT, SmolVLA (LoRA, or action expert only); PyTorch |
| Deployment | ONNX export, ONNX Runtime in C++17, a ROS 2 policy node and simulator bridge |
| Engineering | Python 3.12, uv, pytest |

## Results

Unless a line says otherwise, scores are the number of successes out of 100 development seeds, one training seed per point, policy running alone. Nothing here is a held-out score.

**Sorting a cube into a named tray** (three trays, ACT from two cameras, 100 noisy scripted demos per tray). The best result is one model trained on all three trays together:

| Tray | One model for all trays | Same model, scored again | One model per tray |
|---|---|---|---|
| left | **63** | 70 | 36 |
| middle | **72** | 77 | 49 |
| right | **66** | 66 | 55 (61 with webcam demos added) |

The target of 80 is not reached on any tray. Do-nothing and random policies score 0/100. By the rule written before the run (15 points or more counts as a difference), the shared model is better on left and middle, not on right. It saw 300 demos against 100, so the gain may come from more data rather than from sharing one model.

Three attempts to beat it did not. They were compared on 300 tuning seeds (100 per tray, a different set from the table), as the mean of two scorings of each run's chosen checkpoint:

| Run | Tuning seeds, out of 300 |
|---|---|
| ACT, one model for all trays (the table above) | 201 |
| VQ-BeT, front camera only | 168.5 |
| ACT, less noise and only demos that grasped at the first try | 86 |
| ACT, only the demos that grasped at the first try (194 of 300) | 52.5 |

Each run changed several things at once, so no cause is claimed. Letting the policy look again more often than every 100 actions did not help either (73 to 162 of 300, against 197 and 205 at the default).

For the one-model-per-tray runs: in every failed episode the hand reached the cube; most failures stop at "cube grasped but never lifted" (20 of 35 on the right tray, 37 of 69 on the left). The webcam demos are not shown to help: 6 points apart is within what a repeat scoring run changes.

**Lift and place, ACT from the camera** (one model per task, 20,000 training steps), by number of training demos:

| Demos | Lift | Place |
|---|---|---|
| 100 | 58/100 | 52/100 |
| 50 | 39/100 | 17/100 |
| 25 | 36/100 | 12/100 |
| 10 | 15/100 | 1/100 |

Lift demos are human webcam demos with the grasp assist; place demos are scripted. The target of 80 was not reached.

**SmolVLA (a vision-language-action model) does not work yet.** LoRA fine-tuning, 100 demos per task, 2,000 steps: lift 1/100, place 0/100. Training only the action expert does better in a trial score, lift 28/100 and place 4/100, still low. On its own training frames its action error is 0.97 (lift) and 0.90 (place) of the error from holding still, against 0.34 and 0.13 for ACT. Too little training is the leading explanation, not a proven one.

On sorting, SmolVLA also fails a simpler test: trained on six demos and started from those same six positions, it sorts 0 of 6. Training its action expert in full precision (fp32) instead of bf16 let all of its weights move (44% had stayed frozen by rounding) but still gave 0 of 6; that run used batch 6 instead of 8 to fit the GPU. Re-planning every 25, 10 or 5 actions instead of 50 also gave 0 of 6. Its predictions on those training frames are accurate (error 0.14 to 0.16 of holding still), so the failure appears when it runs in the loop. The cause is not known.

**Reference points.** The scripted expert, which reads simulator state, scores 100/100 on lift and place. An earlier state-policy version of this work scores 100/100 on held-out cube positions in three of three seeds and runs in C++ with ONNX Runtime with the same outcome as Python: [webcam-teleop-imitation](https://github.com/ptchpmk0100/webcam-teleop-imitation).

## In development

The work is still moving. Where each part stands today:

| Direction | Status |
|---|---|
| **SmolVLA** | Lift 1/100 and place 0/100 with LoRA; lift 28/100 and place 4/100 training only the action expert. Sorting: 0 of 6 even on its own training demos, also with an fp32 action expert. Next: find why accurate single predictions fail in the closed loop. |
| **Other policy types** | ACT is the main policy. VQ-BeT on sorting scores 168.5 of 300 on the tuning seeds against 201 for ACT. Diffusion Policy has only been smoke-tested for cost on a free T4 (5.24 GB, 1.2 s per step, no score yet). Scoring it on the same seeds is the next comparison. |
| **ACT on sorting** | One model for all three trays: 63, 72 and 66 out of 100 (left, middle, right) against a target of 80. Work goes into the failure "cube grasped but never lifted". |
| **Held-out scores** | Everything above is on development, tuning or training seeds. A held-out score comes once a configuration is final. |
| **Real robot** | Not started. Simulation only. |

## Demo videos

**1. The human teaches** (data collection, not a learned policy)

| Video | What it shows |
|---|---|
| [live_hand_teleoperation.mp4](docs/media/live_hand_teleoperation.mp4) | Live teleoperation, screen recording (19 s, no sound): hand pose from the webcam steers the arm; "clutch" and pinch (thumb and index) control the gripper. The clip ends mid-task. |
| [human_teleop_replay_seed4216.mp4](docs/media/human_teleop_replay_seed4216.mp4) | A recorded human demonstration, replayed: the arm puts the green cube in the right tray (312 steps; top, front and wrist views). |

**2. The robot tries by itself** (a trained ACT policy runs alone, no human input, development seeds, one success and one failure per task)

| Task | Success | Failure |
|---|---|---|
| Lift | [seed 40000](docs/media/lift_seed40000_success.mp4) | [seed 40001](docs/media/lift_seed40001_failure.mp4) |
| Place | [seed 40002](docs/media/place_seed40002_success.mp4) | [seed 40000](docs/media/place_seed40000_failure.mp4) |

Policy: ACT trained on 100 demos for 20,000 steps. These clips come from an earlier scoring run than the 58/100 and 52/100 in the table above, so they are examples of what the policy does, not the score. Failures are shown on purpose.

**3. The scripted expert** (an illustration, not learned): [sort_expert_illustration.mp4](docs/media/sort_expert_illustration.mp4) puts the green cube in each of the three trays.

## Run it

```
git clone --recurse-submodules https://github.com/ptchpmk0100/webcam-teleoperation-to-vla-policy.git
cd webcam-teleoperation-to-vla-policy
env -u PYTHONPATH uv sync
(cd vendor/teleop-il && ./scripts/fetch_assets.sh)      # robot model, hand model, ONNX Runtime (pinned)
env -u PYTHONPATH uv run pytest -m 'not slow'
```

Layout: `src/rll/` policy harness, sorting scene and expert, demo-curve tables; `tools/` LeRobot policy server, Colab and Kaggle training; `ros2/` policy node and bridge; `scripts/` video, scoring and training scripts; `tests/`.
The numbers above come from run folders written by `src/rll/policy_harness.py` on the author's machine. Those `runs/` folders are not in the repository.

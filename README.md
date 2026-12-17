# ICV-Nav

**Spatial-Ordinal Disambiguation, Instruction-Consistent Verification, and Visibility-Aware Approach for Training-Free Aerial Navigation**

[Installation](#installation) · [Quick start](#quick-start) · [Simulation setup](#configuration) · [Evaluation](#evaluation) · [ROS bridge](ros/README.md)

## Introduction

A drone faces a row of similar streetlights. Which one should it approach when the instruction says “the second light ahead”? Once the first light leaves the camera view, counting again can send the drone past its target.

ICV-Nav uses the takeoff pose, RGB-D observations and a vision-language model to identify the requested object and track it across views. It runs in AirSim with EGO-Planner for local motion planning. No task-specific training is required.

## Framework

```mermaid
flowchart LR
    I[Instruction and takeoff pose] --> S
    V[RGB-D and current pose] --> S
    S["M1 · Rank candidates"] --> G["M2 · Verify identity"]
    M[(Target memory)] <--> G
    G --> A["M3 · Choose approach point"]
    A --> E[EGO-Planner]
    E --> F[AirSim]
    F --> V
```

The [navigation loop](icv_nav/loop.py) coordinates three decisions. The [planner client](icv_nav/ego_planner_client.py) tracks the trajectory between visual decisions.

| Component | What it does | Code |
| --- | --- | --- |
| M1 · Spatial-ordinal selection | Projects candidate objects into world coordinates, then ranks them by direction and distance from takeoff. | [Candidate ranking](icv_nav/instance_selection.py) |
| M2 · Instruction-consistent verification | Compares the new candidates with the instruction and uses the last target position to resolve close choices. | [Verification](icv_nav/instance_selection.py) |
| M3 · Visibility-aware approach | Estimates foreground depth and selects an approach point inside the requested radius. | [Depth estimation](icv_nav/bev.py) · [Approach selection](icv_nav/instance_selection.py) |

## Demonstration

Try the first two [DowntownWest tasks](data/DowntownWest_20条导航任务_V4.md). Both start at the same intersection with the same camera heading. Only the requested streetlight changes.

> **01** — Fly near the first streetlight straight ahead, counting from the takeoff point.
>
> **02** — Fly near the second streetlight in the same direction.

Reset the start pose before each flight. Watch which light the drone approaches as the nearer one leaves the frame. For a local demonstration without a simulator, run this Python example after installation. It uses two synthetic candidates. The farther light is closer to the center of the image.

```python
from icv_nav.instance_selection import rank_projected_candidates

lights = [
    dict(name="near", distance_m=18, bearing_error_deg=9),
    dict(name="far", distance_m=32, bearing_error_deg=2),
]
for phrase in ("第一盏路灯", "第二盏路灯"):
    target = rank_projected_candidates(lights, phrase)[0]
    print(phrase, target["name"])
```

Changing “first” to “second” switches the selected light from `near` to `far`. The public task prompts use Chinese. The examples above translate the two prompts.

## Requirements

- **Local example and unit tests** — Python 3.10 or 3.11. These run without a simulator, ROS or a model key.
- **Simulator flights** — Windows, one supported scene and its matching AirSim Python client, a vision-capable model endpoint, and ROS Noetic with a compatible EGO-Planner build in Ubuntu 20.04 under WSL.
- **Planner integration** — The flight scripts use a rolling cloud map and goal acknowledgements. See the [required planner interfaces](ros/README.md) before building. The simulator assets and external planner modifications are separate dependencies.

## Installation

Run these commands in PowerShell. The launchers expect a virtual environment named `.venv-win` in the repository root.

```powershell
git clone https://github.com/kui-cyberpunk/ICV-Nav.git
Set-Location ICV-Nav
py -3.11 -m venv .venv-win
.\.venv-win\Scripts\Activate.ps1
python -m pip install -e . -r requirements.txt pytest
```

## Configuration

Skip this section for the local example and unit tests. For a flight, copy [the environment template](.env.example) to `.env` and set `VLN_MODEL`, `OPENAI_BASE_URL` and either `DASHSCOPE_API_KEY` or `OPENAI_API_KEY`. Keep the key local. Confirming a flight can incur API charges.

| Scene | Client | Flight profile | Setup |
| --- | --- | --- | --- |
| DowntownWest V4 | Cosys-AirSim | [ue_ego.yaml](configs/ue_ego.yaml) | Open the Unreal project and load `Downtown_West/Maps/Demo_Environment`. |
| CityEnviron | Microsoft AirSim | [cityenviron_ego.yaml](configs/cityenviron_ego.yaml) | Launch the packaged scene with [cityenviron_camera.json](configs/cityenviron_camera.json). |

The profiles resolve `simulator.client_source` from the repository root. The default layout places `UAV/` beside `ICV-Nav/`, with each client under `UAV/AirSim/<distribution>/PythonClient`. If your layout differs, adjust the profiles and the [DowntownWest](scripts/open_downtownwest.ps1) or [CityEnviron](scripts/open_cityenviron.bat) launcher paths.

Build the [ROS bridge](ros/README.md) in the planner workspace. The client starts the bridge on port 8765. Only one simulator should listen on port 41451.

## Quick Start

### Test locally

```powershell
python -m pytest -q --ignore=tests/test_direct_backend.py
python -m icv_nav --help
```

For the full suite, point [ue.yaml](configs/ue.yaml) and [cityenviron.yaml](configs/cityenviron.yaml) at both client source directories and run `python -m pytest -q`. The backend tests use a local RPC test server.

### Fly in DowntownWest

1. For the streetlight example, set Unreal's Player Start to `(-22500, -4000, 138)` cm, yaw `120°`, roll and pitch `0°`. Press **Play**.
2. Run the camera check below. It saves `rgb.png`, `depth_m.npy` and `check.json` without flying or calling the model.
3. Start the launcher, select `D`, enter `01` and confirm with `y`. Reset the scene and repeat with `02` to change the target.

```powershell
python -m icv_nav check --config configs/ue_ego.yaml
.\scripts\run_downtownwest.bat
```

### Fly in CityEnviron

Stop the other simulator, launch CityEnviron and wait for the scene to load before running the camera check. Select `A` or `D` and a [task number](configs/cityenviron_tasks.json). The runner sets the start pose and heading after confirmation.

```powershell
.\scripts\open_cityenviron.bat
python -m icv_nav check --config configs/cityenviron_ego.yaml
.\scripts\run_cityenviron.bat
```

## Evaluation

DowntownWest supports `A` (single candidate), `B` (candidate ranking), `C` (memory-based review), `D-0` (instruction-consistent review with M3 disabled) and `D` (full pipeline). `D+` is an experimental review variant. CityEnviron supports `A` and `D`. Both launchers retain EGO-Planner.

For each numbered task, the runner writes a JSON flight log under `runs/ue/` or `runs/cityenviron/`. The companion `.evidence/` directory contains `selection.json` and `evaluation.json`. The evaluator uses the annotated target after the flight. The navigation model receives the instruction without the target's actor ID or ground-truth coordinates.

To print the evaluation for one of your own flights, replace the example path below with its JSON log. The evaluator reuses `selection.json` if present.

```powershell
python -X utf8 scripts/experiment_row.py "runs/ue/your_flight.json"
```

Count a joint pass when the final target is verified as correct (`last` is `对`), horizontal endpoint error satisfies `error_m <= radius`, and `collisions` is zero. Keep unverified identities (`未核实`) separate from confirmed matches. The `reported` field records whether the controller declared completion.

## Acknowledgements

We thank the developers of AirSim, Cosys-AirSim, ROS and EGO-Planner for the simulation, communication and planning tools used in this project.

## Citation

Until a paper citation is available, please cite the [ICV-Nav repository](https://github.com/kui-cyberpunk/ICV-Nav) and include the commit hash you used. Run `git rev-parse HEAD` to retrieve it.

# Simulation tasks

Each task keeps its simulation, legacy task-specific entry points, and one shared
YAML configuration in this directory. New runs can use the common `demo.py` and
`MP_collect.py` entry points by changing only the config argument.

| Task | Simulation | Legacy demo | Legacy MP collector | Shared config |
| --- | --- | --- | --- | --- |
| Gear | `Sim_Gear.py` | `GearDemo.py` | `MP_collectGear.py` | `Config_Gear.yaml` |
| Wrench | `Sim_Wrench.py` | `WrenchDemo.py` | `MP_collectWrench.py` | `Config_Wrench.yaml` |
| Assembly | `Sim_Assembly.py` | `AssemblyDemo.py` | `MP_collectAssembly.py` | `Config_Assembly.yaml` |
| Gear Horizon | `Sim_GearHorizon.py` | `GearHorizonDemo.py` | — | `Config_GearHorizon.yaml` |
| Pick Up | `PickUpSim.py` | `PickUpDemo.py` | `MP_collectPickUp.py` | `Config_PickUp.yaml` |

The `simulation` field selects the Sim class. `sim_init`, `demo`, `mp_collect`,
`make_scene`, and `collect_observation` provide everything needed by both common
entry points. Run them from the repository root, for example:

```bash
python sim_tasks/demo.py Config_Gear.yaml
python sim_tasks/MP_collect.py Config_Gear.yaml --num-episodes 3000
```

The task-specific demo and collector files are retained for compatibility.

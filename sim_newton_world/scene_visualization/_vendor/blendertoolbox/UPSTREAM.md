# BlenderToolbox demo helpers

Source: https://github.com/HTDerekLiu/BlenderToolbox
Revision: `7eb69db71844481908aabd554b8394ac4c25f80f`
License: Apache-2.0, included in `LICENSE`.

Seven helper modules are copied unchanged from upstream `blendertoolbox/`.
`invisibleGround.py` changes only `scene.cycles.film_transparent` to
`scene.render.film_transparent` for Blender 5.3, with a notice in that file.
The local `__init__.py` exports only helpers used by `demo_edgeNormals.py`;
no installation, network access or full toolbox checkout is needed at runtime.

`blender_render.py` calls these helpers with the demo's material and light
parameters. It adapts Smooth by Angle asset loading and the shadow-threshold
compositor to Blender 5.3's background-mode API. Camera distance is fitted to
the saved dataset, while retaining the demo's 45mm perspective lens.
Render initialization keeps our GPU device selection and parallel workers.

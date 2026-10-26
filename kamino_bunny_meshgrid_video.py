#!/usr/bin/env python3
"""MuJoCo Bunny dense XYZ meshgrid: all axis-aligned bunnies exist at t=0.

Run: python kamino_bunny_meshgrid_video.py

Requires Newton with SolverMuJoCo support and compatible Warp. Video output also
requires imageio and imageio-ffmpeg.
"""
from __future__ import annotations

import math
import statistics
import time
from pathlib import Path

import numpy as np
import warp as wp
from pxr import Usd, UsdGeom
import newton
import newton.examples
import newton.usd


# Newton 1.7's public builder API exposes MuJoCo attributes by name, while the
# solref mode constants currently live in a private module. Keep the one value
# used here local so this standalone example does not depend on a private import.
MUJOCO_SOLREF_MODE_RAW = 1


# =============================================================================
# Fixed configuration (edit values here; this script intentionally has no CLI)
# =============================================================================

# Scene
NX, NY, NZ = 4, 4, 4
XY_STEP = 1.15
Z_STEP = 1.05
MIN_HEIGHT = 3.5
BUNNY_SIZE = 0.75
GRID_MARGIN = 0.12

# Simulation and output timing
SUBSTEPS = 8
FPS = 30
DURATION = 12.0

# Newton ShapeConfig values consumed by SolverMuJoCo
SHAPE_DENSITY = 1000.0
CONTACT_KE = 2500.0
CONTACT_KD = 100.0
CONTACT_KF = 1000.0
FRICTION = 0.8
TORSIONAL_FRICTION = 0.01
ROLLING_FRICTION = 0.003
SHAPE_MARGIN = 0.0
SHAPE_GAP = 0.0

# MuJoCo per-geom values registered as Newton custom attributes
MUJOCO_CONDIM = 3
MUJOCO_PRIORITY = 0
MUJOCO_SOLIMP = (0.9, 0.95, 0.001, 0.5, 2.0)
MUJOCO_SOLMIX = 1.0
MUJOCO_SOLREF = None  # e.g. (0.02, 1.0); None converts CONTACT_KE/CONTACT_KD

# MuJoCo solver values
MUJOCO_SOLVER = 'newton'
MUJOCO_INTEGRATOR = 'implicitfast'
MUJOCO_ITERATIONS = 100
MUJOCO_LS_ITERATIONS = 100
MUJOCO_NCONMAX = 4096
MUJOCO_NJMAX = 16384
MUJOCO_CONE = 'elliptic'
MUJOCO_IMPRATIO = 1000.0
MUJOCO_TOLERANCE = None
MUJOCO_LS_TOLERANCE = None

# Physics-only timing mode. Set True to skip viewer/video.
RUN_BENCHMARK = False
BENCHMARK_WARMUP_FRAMES = 10

# Rendering
CAMERA_DISTANCE = 8.0
CAMERA_HEIGHT = 6.0
FOCUS_HEIGHT = 1.0
STATS_EVERY = 60
OUTPUT = 'bunny_grid_rain.mp4'
HEADLESS = False
WIDTH, HEIGHT = 1280, 720
DEVICE = None  # e.g. 'cuda:0'


def grid_positions(nx, ny, nz, xy_step, min_height, z_step, radius, margin):
    """Fully populated Cartesian product of np.linspace X, Y and Z coordinates.

    Shape: (nx, ny, nz, 3). All positions are created before simulation starts.
    """
    if min(nx, ny, nz) < 1:
        raise ValueError('nx, ny, nz must all be positive')
    if xy_step < 2 * radius + margin or (nz > 1 and z_step < 2 * radius + margin):
        raise ValueError(
            f'Grid step too small for bunny diameter={2 * radius:.3f} m. '
            f'Set XY_STEP and Z_STEP >= {2 * radius + margin:.3f} m'
        )
    if min_height < radius + margin:
        raise ValueError('min-height must be above bunny radius plus margin')
    xs = np.linspace(-(nx - 1) * xy_step / 2, (nx - 1) * xy_step / 2, nx)
    ys = np.linspace(-(ny - 1) * xy_step / 2, (ny - 1) * xy_step / 2, ny)
    zs = np.linspace(min_height, min_height + (nz - 1) * z_step, nz)
    xx, yy, zz = np.meshgrid(xs, ys, zs, indexing='ij')
    slots = np.stack((xx, yy, zz), axis=-1).reshape(-1, 3)
    return slots


class BunnyGridExample:
    def __init__(self, viewer):
        self.viewer = viewer
        self.frame_dt = 1.0 / FPS
        self.sim_dt = self.frame_dt / SUBSTEPS
        self.sim_time = 0.0
        self.frame_index = 0
        self.timing_ms = []

        stage = Usd.Stage.Open(newton.examples.get_asset('bunny.usd'))
        if stage is None:
            raise RuntimeError('Missing bunny.usd. Install newton[examples].')
        prim = stage.GetPrimAtPath('/root/bunny')
        if not prim.IsValid():
            raise RuntimeError('Missing /root/bunny prim in bunny.usd')
        points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
            raise RuntimeError('Invalid bunny mesh points')
        mid = 0.5 * (points.min(axis=0) + points.max(axis=0))
        raw_radius = np.linalg.norm(points - mid, axis=1).max()
        if raw_radius <= 0:
            raise RuntimeError('Degenerate bunny mesh')
        scale = BUNNY_SIZE / (2.0 * raw_radius)
        radius = BUNNY_SIZE / 2.0
        shape_offset = tuple((-mid * scale).tolist())

        slots = grid_positions(
            NX, NY, NZ, XY_STEP, MIN_HEIGHT, Z_STEP, radius, GRID_MARGIN
        )
        builder = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)

        shape_cfg_kwargs = dict(
            ke=CONTACT_KE,
            kd=CONTACT_KD,
            kf=CONTACT_KF,
            mu=FRICTION,
            mu_torsional=TORSIONAL_FRICTION,
            mu_rolling=ROLLING_FRICTION,
            margin=SHAPE_MARGIN,
            gap=SHAPE_GAP,
        )
        ground_cfg = newton.ModelBuilder.ShapeConfig(density=0.0, **shape_cfg_kwargs)
        bunny_cfg = newton.ModelBuilder.ShapeConfig(density=SHAPE_DENSITY, **shape_cfg_kwargs)

        # These MuJoCo geom properties are not part of ShapeConfig, but are
        # registered custom per-shape attributes in Newton.
        mujoco_shape_attrs = {
            'mujoco:condim': MUJOCO_CONDIM,
            'mujoco:geom_priority': MUJOCO_PRIORITY,
            'mujoco:geom_solimp': MUJOCO_SOLIMP,
            'mujoco:geom_solmix': MUJOCO_SOLMIX,
        }
        if MUJOCO_SOLREF is not None:
            mujoco_shape_attrs['mujoco:solref'] = MUJOCO_SOLREF
            mujoco_shape_attrs['mujoco:solref_mode'] = MUJOCO_SOLREF_MODE_RAW

        ground_shape = builder.add_ground_plane(cfg=ground_cfg)
        for name, value in mujoco_shape_attrs.items():
            builder.custom_attributes[name].values[ground_shape] = value
        bunny_mesh = newton.usd.get_mesh(prim)
        for i, (x, y, z) in enumerate(slots):
            # Identity rotation ensures sphere bounds stay conservative and grid visibly regular.
            body = builder.add_body(
                xform=wp.transform(p=wp.vec3(x, y, z), q=wp.quat_identity()),
                label=f'bunny_{i:04d}',
            )
            builder.add_shape_mesh(
                body, mesh=bunny_mesh, scale=(scale, scale, scale),
                xform=wp.transform(p=wp.vec3(*shape_offset), q=wp.quat_identity()),
                cfg=bunny_cfg,
                custom_attributes=mujoco_shape_attrs,
            )
        self.model = builder.finalize()
        self.solver = newton.solvers.SolverMuJoCo(
            self.model,
            solver=MUJOCO_SOLVER,
            integrator=MUJOCO_INTEGRATOR,
            iterations=MUJOCO_ITERATIONS,
            ls_iterations=MUJOCO_LS_ITERATIONS,
            nconmax=MUJOCO_NCONMAX,
            njmax=MUJOCO_NJMAX,
            cone=MUJOCO_CONE,
            impratio=MUJOCO_IMPRATIO,
            tolerance=MUJOCO_TOLERANCE,
            ls_tolerance=MUJOCO_LS_TOLERANCE,
            # True means the original MuJoCo CPU mj_step(), not MuJoCo Warp.
            use_mujoco_cpu=False,
            # True means MuJoCo also generates contacts.
            use_mujoco_contacts=False,
        )
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        # The common solver API still requires a Contacts object, although the
        # CPU MuJoCo path ignores it when use_mujoco_contacts=True.
        self.pipeline = newton.CollisionPipeline(self.model)
        self.contacts = self.pipeline.contacts()

        if viewer is not None:
            viewer.set_model(self.model)
            # Camera targets approx (0,0,1), not the midpoint of airborne bodies.
            # From (d,-d,z), yaw=135 aims toward (-X,+Y), and negative pitch aims down.
            d = max(CAMERA_DISTANCE, max(NX, NY) * XY_STEP * 1.45)
            z = CAMERA_HEIGHT
            target_z = FOCUS_HEIGHT
            horizontal = math.sqrt(2.0) * d
            pitch = -math.degrees(math.atan2(z - target_z, horizontal))
            viewer.set_camera(pos=wp.vec3(d, -d, z), pitch=pitch, yaw=135.0)
        self.zmax = float(np.max(slots[:, 2]))
        print(f'[Scene] {len(slots)} bunnies, X={NX}, Y={NY}, Z={NZ}, '
              f'XY step={XY_STEP:.2f}m, Z step={Z_STEP:.2f}m, '
              f'Z={MIN_HEIGHT:.2f}..{self.zmax:.2f}m, '
              f'MuJoCo=cpu/{MUJOCO_SOLVER}/{MUJOCO_INTEGRATOR}, contacts=mujoco', flush=True)
        print(f'[ShapeConfig] density={SHAPE_DENSITY:g}, ke={CONTACT_KE:g}, '
              f'kd={CONTACT_KD:g}, kf={CONTACT_KF:g}, mu={FRICTION:g}, '
              f'torsional={TORSIONAL_FRICTION:g}, rolling={ROLLING_FRICTION:g}, '
              f'margin={SHAPE_MARGIN:g}, gap={SHAPE_GAP:g}', flush=True)
        print(f'[MuJoCo geom] condim={MUJOCO_CONDIM}, priority={MUJOCO_PRIORITY}, '
              f'solimp={MUJOCO_SOLIMP}, solmix={MUJOCO_SOLMIX:g}, '
              f'solref={MUJOCO_SOLREF or "from ShapeConfig ke/kd"}', flush=True)
        if viewer is not None:
            print('[Camera] fixed on landing region around (0,0,1); upper layers may be outside view.', flush=True)

    def step(self):
        sample = (
            not RUN_BENCHMARK
            and STATS_EVERY > 0
            and (self.frame_index + 1) % STATS_EVERY == 0
        )
        if sample:
            wp.synchronize()
            tic = time.perf_counter()
        for _ in range(SUBSTEPS):
            self.pipeline.collide(self.state_0, self.contacts)

            self.state_0.clear_forces()
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)
            self.state_0, self.state_1 = self.state_1, self.state_0
            # self.solver.render_mujoco_viewer()
        self.sim_time += self.frame_dt
        self.frame_index += 1
        if sample:
            wp.synchronize()
            dt_ms = (time.perf_counter() - tic) * 1e3
            self.timing_ms.append(dt_ms)
            contact_count = self.contact_count()
            print(f'[Frame {self.frame_index:5d}] t={self.sim_time:.2f}s '
                  f'physics={dt_ms:.2f}ms contacts={contact_count}', flush=True)

    def contact_count(self):
        return int(self.solver.mj_data.ncon)

    def stability_summary(self):
        wp.synchronize()
        body_q = np.asarray(self.state_0.body_q.numpy())
        body_qd = np.asarray(self.state_0.body_qd.numpy())
        finite = bool(np.isfinite(body_q).all() and np.isfinite(body_qd).all())
        z = body_q[:, 2]
        speed = np.linalg.norm(body_qd[:, :3], axis=1)
        return finite, float(z.min()), float(z.max()), float(speed.max())

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.end_frame()


def main():
    if DEVICE:
        wp.set_device(DEVICE)

    frames = int(math.ceil(DURATION * FPS))
    if RUN_BENCHMARK:
        example = BunnyGridExample(None)
        for _ in range(BENCHMARK_WARMUP_FRAMES):
            example.step()
        wp.synchronize()
        tic = time.perf_counter()
        for _ in range(frames):
            example.step()
        wp.synchronize()
        elapsed = time.perf_counter() - tic
        finite, min_z, max_z, max_speed = example.stability_summary()
        physics_ms = elapsed * 1e3 / frames
        measured_sim_seconds = frames * example.frame_dt
        print(f'[Benchmark] {frames} frames x {SUBSTEPS} substeps in {elapsed:.3f}s; '
              f'{physics_ms:.3f}ms/frame, {frames / elapsed:.1f} FPS, '
              f'{measured_sim_seconds / elapsed:.2f}x realtime', flush=True)
        print(f'[Stability] finite={finite}, body_z={min_z:.4f}..{max_z:.4f}m, '
              f'max_linear_speed={max_speed:.4f}m/s, contacts={example.contact_count()}', flush=True)
        if not finite:
            raise RuntimeError('MuJoCo simulation produced non-finite body state')
        return

    if HEADLESS:
        # pyglet option must be set before ViewerGL initializes its window backend.
        import pyglet
        pyglet.options['headless'] = True
    import imageio.v2 as imageio
    from imageio_ffmpeg import get_ffmpeg_exe  # noqa: F401 - fail early with install hint
    viewer = newton.viewer.ViewerGL(width=WIDTH, height=HEIGHT, headless=HEADLESS, num_frames=None)
    example = None
    writer = None
    output = Path(OUTPUT).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        example = BunnyGridExample(viewer)
        # macro_block_size=None avoids silent frame resizes; dimensions must be even for yuv420p.
        if WIDTH % 2 or HEIGHT % 2:
            raise ValueError('WIDTH and HEIGHT must be even for H.264/yuv420p')
        writer = imageio.get_writer(str(output), format='FFMPEG', fps=FPS,
                                    codec='libx264', pixelformat='yuv420p',
                                    macro_block_size=None, quality=8)
        for i in range(frames):
            if not HEADLESS and not viewer.is_running():
                print('[Info] Viewer closed; finalizing partial video.', flush=True)
                break
            example.step()
            example.render()
            # On Newton <=1.6 get_frame has a different signature, but no argument works on both.
            rgb = np.asarray(viewer.get_frame().numpy())
            if rgb.ndim != 3 or rgb.shape[2] != 3:
                raise RuntimeError(f'ViewerGL did not return RGB image: {rgb.shape}')
            writer.append_data(np.ascontiguousarray(rgb))
            if (i + 1) % FPS == 0:
                print(f'[Video] {(i + 1) // FPS}s / {DURATION:.1f}s', flush=True)
    finally:
        if writer is not None:
            writer.close()
        viewer.close()
    if example is not None and example.timing_ms:
        print(f'[Stats] sampled physics mean {statistics.mean(example.timing_ms):.2f}ms/frame')
    print(f'[Saved] {output}')


if __name__ == '__main__':
    main()

import os
import numpy as np
import pybullet as p
import pybullet_data
import yaml
import zarr
import os, io, json, time, argparse, tempfile, shutil
from numcodecs import Blosc
import trimesh
import coacd
from icecream import ic
import cv2
from pathlib import Path
import open3d as o3d
import torch
# ----------------------------- utils -----------------------------

def _uniform_shrink_about_point(mesh: trimesh.Trimesh, scale: float, center: np.ndarray) -> trimesh.Trimesh:
    # v' = c + s*(v - c)
    V = mesh.vertices
    V2 = center + scale * (V - center)
    m2 = trimesh.Trimesh(V2, mesh.faces, process=False)
    return m2

def shrink_mesh_uniform(obj_path: str, scale: float = 0.99, about: str = "centroid") -> str:
    """
    将 mesh 做一次等比缩放（<1.0），返回输出 OBJ 路径（带缓存，旁存）。
    about: "centroid" | "center_mass" | "bbox"
    """
    assert 0.0 < scale < 1.0, "scale 必须在 (0,1)"
    mesh = trimesh.load(obj_path, force="mesh")
    if about == "center_mass":
        c = mesh.center_mass
    elif about == "bbox":
        c = mesh.bounding_box.centroid
    else:
        c = mesh.centroid

    out_path = os.path.splitext(obj_path)[0] + f"_shrink{int(scale*1000):03d}.obj"
    if os.path.exists(out_path):
        return out_path

    m2 = _uniform_shrink_about_point(mesh, scale, c)
    m2.export(out_path)
    return out_path

def shrink_mesh_by_margin(obj_path: str, margin_m: float = 0.003, about: str = "centroid") -> str:
    """
    目标是在“半径”意义上整体向内缩 margin_m 米。
    等效为选择一个 scale = 1 - margin / R_max，其中 R_max = max(||v - c||)。
    """
    mesh = trimesh.load(obj_path, force="mesh")
    if about == "center_mass":
        c = mesh.center_mass
    elif about == "bbox":
        c = mesh.bounding_box.centroid
    else:
        c = mesh.centroid

    R = np.linalg.norm(mesh.vertices - c, axis=1).max()
    if R <= 1e-9:
        # 退化情况：几乎是点
        return obj_path
    scale = max(0.01, 1.0 - float(margin_m) / float(R))  # 防止缩成0
    out_path = os.path.splitext(obj_path)[0] + f"_shrink{int(scale*1000):03d}.obj"
    if os.path.exists(out_path):
        return out_path

    m2 = _uniform_shrink_about_point(mesh, scale, c)
    m2.export(out_path)
    return out_path

def shrink_mesh(collision_asset_path: str,
                shrink_mode: str = "by_margin",  # "by_margin" | "by_scale" | "none"
                margin_m: float = 0.003,
                scale: float = 0.99,
                shrink_center: str = "centroid",
                ) -> str:
    """
    1) 保证是 .obj (旁存)
    2) 可选 shrink（优先 by_margin，再 by_scale）
    3) COACD 分解（旁存 *_coacd.obj）
    返回: COACD 输出 obj 路径
    """
    # 1) 保证是 OBJ
    obj_path = mesh_to_obj_with_cache(collision_asset_path, preserve_materials=False)

    # 2) 缩
    if shrink_mode == "by_margin":
        obj_shrunk = shrink_mesh_by_margin(obj_path, margin_m=margin_m, about=shrink_center)
    elif shrink_mode == "by_scale":
        obj_shrunk = shrink_mesh_uniform(obj_path, scale=scale, about=shrink_center)
    else:
        obj_shrunk = obj_path

    # 3) COACD

    return obj_shrunk


def transform_rot_pose(extrinsic_rotation,extrinsic_pose):
    """
    Given rotation matrix 3*3 and pose 3*1, return 4*4 transformation matrix
    """
    T = np.eye(4)
    T[:3, :3] = extrinsic_rotation
    T[:3,3]  = extrinsic_pose
    # ic(T)
    return T


def transform_pcd(data, extrinsic_rotation, extrinsic_pose, if_visualize=False):
    """
    Transform a point cloud by rotation matrix 3x3 and pose 3x1 using NumPy
    Args:
        data: Input point cloud (Nx3 or Nx6)
        extrinsic_rotation: 3x3 rotation matrix
        extrinsic_pose: 3x1 translation vector
        if_visualize: Flag to visualize the result
    Returns:
        Transformed points (and colors if input was Nx6)
    """
    if data.shape[1] not in [3, 6]:
        raise ValueError("The input pcd must have shape (N, 3) or (N, 6).")
    
    # Get points (first 3 columns)
    points = data[:, :3]
    
    # Create homogeneous coordinates (Nx4)
    homogeneous_points = np.ones((points.shape[0], 4))
    homogeneous_points[:, :3] = points
    
    # Get transformation matrix
    T = transform_rot_pose(extrinsic_rotation, extrinsic_pose)
    
    # Transform points
    transformed_points = (homogeneous_points @ T.T)[:, :3]
    
    # Handle colors if they exist
    colors = None
    if data.shape[1] == 6:
        colors = data[:, 3:]
    
    if colors is not None:
        return transformed_points, colors
    return transformed_points, None


def quat_to_R(quat_xyzw):
    # PyBullet returns [x,y,z,w]
    R_flat = p.getMatrixFromQuaternion(quat_xyzw)
    return np.array(R_flat, dtype=np.float32).reshape(3, 3)


def visualize_point_cloud(data):
    """
    Visualizes a point cloud using Open3D. Supports N*3 and N*6 point clouds,
    and accepts both NumPy arrays and PyTorch tensors.

    :param data: A NumPy array or PyTorch tensor of shape (N, 3) or (N, 6).
                 For (N, 3), it represents the (x, y, z) coordinates of the points.
                 For (N, 6), it represents the (x, y, z, r, g, b) coordinates and colors of the points.
    """
    if isinstance(data, torch.Tensor):
        data = data.cpu().numpy()

    if data.shape[1] not in [3, 6]:
        raise ValueError("The input data must have shape (N, 3) or (N, 6).")

    point_cloud = o3d.geometry.PointCloud()
    point_cloud.points = o3d.utility.Vector3dVector(data[:, :3])

    if data.shape[1] == 6:
        point_cloud.colors = o3d.utility.Vector3dVector(data[:, 3:])
    
    world_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1, origin=[0, 0, 0])

    o3d.visualization.draw_geometries([point_cloud,world_frame])


def intrinsics_from_fov(width, height, fov_y_deg):
    fov_y = np.deg2rad(fov_y_deg)
    fy = (height / 2.0) / np.tan(fov_y / 2.0)
    fx = fy
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0
    return fx, fy, cx, cy


def rgbd_to_point_cloud(rgb_image, depth_image, camera_intrinsics):
    # Assuming depth_image and rgb_image are numpy arrays of the same size
    # camera_intrinsics is a 3x3 matrix [fx, 0, cx; 0, fy, cy; 0, 0, 1]

    points = []
    colors = []

    height, width = depth_image.shape
    fx, fy = camera_intrinsics[0, 0], camera_intrinsics[1, 1]
    cx, cy = camera_intrinsics[0, 2], camera_intrinsics[1, 2]

    for v in range(height):
        for u in range(width):
            color = rgb_image[v, u]
            z = depth_image[v, u]

            if z == 0:  # Ignore invalid depth; Add your condition here
                continue

            x = (u - cx) * z / fx
            y = (v - cy) * z / fy

            points.append([x, y, z])
            colors.append(color)

    return np.array(points), np.array(colors)

def ensure_parent(path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

def mesh_to_obj_with_cache(mesh_path: str, *, preserve_materials: bool = True) -> str:
    """
    Convert a GLB/GLTF to OBJ(+MTL+textures) right next to the original file.
    For OBJ/STL just return as-is.
    If preserve_materials=False, we load as mesh (geometry only).
    """
    ext = os.path.splitext(mesh_path)[1].lower()
    if ext in [".obj", ".stl"]:
        return mesh_path

    out_obj = os.path.splitext(mesh_path)[0] + ".obj"

    # 已有就复用（旁边应已存在 .mtl 和纹理图）
    if os.path.exists(out_obj):
        return out_obj

    # 关键：渲染网格需要保贴图 → force="scene"
    # 碰撞网格不需要贴图 → force="mesh"
    force_mode = "scene" if preserve_materials else "mesh"
    scene_or_mesh = trimesh.load(mesh_path, force=force_mode, maintain_order=True)

    try:
        scene_or_mesh.export(out_obj)  # 会在同目录写出 .obj .mtl 以及解包出的纹理
    except Exception:
        # 兜底：即使被读成单一 mesh 也尽量导出
        trimesh.load(mesh_path, force="mesh").export(out_obj)

    return out_obj




def glb_to_obj(glb_input: str, overwrite: bool = False) -> Path:
    """
    Convert a .glb or .glb.orig file to .obj (with .mtl and textures if available).

    Args:
        glb_input (str): Path to the .glb or .glb.orig file.
        overwrite (bool): If True, overwrite existing .obj. Default: False.

    Returns:
        Path: Path to the generated .obj file.
    """
    glb_input = Path(glb_input).resolve()
    if not glb_input.exists():
        raise FileNotFoundError(f"File not found: {glb_input}")

    # 如果是 .glb.orig，把它改成 .glb 扩展
    if glb_input.suffix == ".orig":
        tmp_glb = glb_input.with_suffix("")  # 去掉 .orig
        tmp_glb = tmp_glb.with_suffix(".glb")
        tmp_glb.write_bytes(glb_input.read_bytes())
        glb_path = tmp_glb
    else:
        glb_path = glb_input

    out_obj = glb_path.with_suffix(".obj")

    # 如果已存在且不覆盖，直接返回
    if out_obj.exists() and not overwrite:
        print(f"[Skip] {out_obj} already exists")
        return out_obj

    # 用 trimesh 加载并导出
    scene = trimesh.load(glb_path.as_posix(), force="scene")
    scene.export(out_obj.as_posix())

    print(f"[OK] Converted {glb_input.name} -> {out_obj.name}")
    return str(out_obj)

def coacd_convex_decomposition(obj_filename,threshold = 0.03, preprocess_resolution = 100):
    """
    perform convex decomposition using coacd.
    If the output file already exists, it will be skipped.
    Returns the path to the output .obj file.
    """
    output_file = os.path.splitext(obj_filename)[0] + "_coacd.obj"

    if os.path.exists(output_file):
        return output_file
    mesh = trimesh.load(obj_filename, force="mesh")
    mesh = coacd.Mesh(mesh.vertices, mesh.faces)
    #result = coacd.run_coacd(mesh, threshold= 0.02, mcts_max_depth= 5, mcts_nodes= 30, preprocess_mode= "False") # a list of convex hulls.
    result = coacd.run_coacd(mesh, threshold = threshold, preprocess_resolution =preprocess_resolution) # a list of convex hulls.

    mesh_parts = []
    for vs, fs in result:
        mesh_parts.append(trimesh.Trimesh(vs, fs))
    scene = trimesh.Scene()
    np.random.seed(0)
    for p in mesh_parts:
        p.visual.vertex_colors[:, :3] = (np.random.rand(3) * 255).astype(np.uint8)
        scene.add_geometry(p)
    scene.export(output_file)

    return output_file

def load_ycb_cfg(json_path):
    with open(json_path, "r") as f:
        cfg = json.load(f)
    required = ["friction_coefficient", "collision_asset", "render_asset", "up", "front"]
    for k in required:
        if k not in cfg:
            raise ValueError(f"Missing '{k}' in {json_path}")
    base = os.path.dirname(json_path)
    def _resolve(pth):  # 允许相对路径
        return pth if os.path.isabs(pth) else os.path.normpath(os.path.join(base, pth))
    cfg["collision_asset"] = _resolve(cfg["collision_asset"])
    cfg["render_asset"]    = _resolve(cfg["render_asset"])
    return cfg



def wait_static(body_ids, lin_th, ang_th, frames, step_sleep, max_steps=20000):
    stable = 0
    steps = 0
    while steps < max_steps:
        ok = True
        for b in body_ids:
            lin, ang = p.getBaseVelocity(b)
            if np.linalg.norm(lin) > lin_th or np.linalg.norm(ang) > ang_th:
                ok = False
                break
        stable = stable + 1 if ok else 0
        if stable >= frames:
            return True
        
        print("[simulation] waiting to be static...", end="\r")
        p.stepSimulation()
        steps += 1
        if step_sleep > 0:
            time.sleep(step_sleep)
    return False


def sample_completed_pc(mesh_path, n=50000):
    m = trimesh.load(mesh_path, force="mesh")
    pts, _ = trimesh.sample.sample_surface_even(m, n)
    return pts.astype(np.float32)

def zarr_compressor_from_cfg(zcfg):
    if zcfg.get("compressor", "blosc").lower() != "blosc":
        return None
    clevel = int(zcfg.get("clevel", 5))
    shuffle = zcfg.get("shuffle", "byte")
    return Blosc(cname="zstd", clevel=clevel, shuffle=Blosc.SHUFFLE if shuffle=="byte" else Blosc.NOSHUFFLE)



def load_models(visual_mesh_file, 
                vhacd_mesh_file, 
                desired_mass = 1.0,
                position = [0.0,0.0,0.0],
                baseOrientation = [0,0,0,1],
                center_of_mass = [0.0,0.0,0.0],
                lateral_friction = 0.5,
                spinning_friction = 0.00001,
                ):
    """
    Load a body into the simulation, given the visual mesh file and the vhacd mesh file.
    Position should be zero if the mesh's origin is at world origin.
    Center of mass very important, should be calculated before loading.
    Returns the body id of the loaded body.
    """
    collision_shape_id = p.createCollisionShape(shapeType=p.GEOM_MESH,
                                                fileName=vhacd_mesh_file,
                                                meshScale=[1, 1, 1])
    visual_shape_id = p.createVisualShape(shapeType=p.GEOM_MESH,
                                          fileName=visual_mesh_file,
                                          meshScale=[1, 1, 1])
    
    body_id = p.createMultiBody(baseMass= desired_mass,  # 你可以根据需要指定质量
                                baseCollisionShapeIndex=collision_shape_id,
                                baseVisualShapeIndex=visual_shape_id,
                                basePosition=position,
                                # 这里的 baseInertialFramePosition 是 center of mass 相对于 baseposition. very importatnt property. 的pose。-0.01743, -0.08127,  0.02427
                                baseInertialFramePosition=center_of_mass, 
                                #baseInertialFrameOrientation=[0, 0, 0, 1],
                                baseOrientation=baseOrientation)

    p.changeDynamics(body_id, -1, lateralFriction = lateral_friction, 
                     spinningFriction = spinning_friction, rollingFriction = 0.005)

    return body_id


def mesh_physics_properties(mesh_file):
    """
    Compute the physics properties of a mesh given a desired mass.
    """
    # is the current mesh watertight?
    if not os.path.exists(mesh_file):
        raise FileNotFoundError(f"Input file '{mesh_file}' does not exist.")
    mesh = trimesh.load(mesh_file)

    center_of_mass = mesh.center_mass
    centroid = mesh.centroid

    return centroid, center_of_mass


def quat_to_mat(q):
    """Convert quaternion [x,y,z,w] to 3x3 rotation matrix."""
    return np.array(p.getMatrixFromQuaternion(q), dtype=np.float32).reshape(3, 3)

def mat_to_quat(M):
    """Convert 3x3 rotation matrix to quaternion [x, y, z, w]."""
    M = np.array(M, dtype=np.float32).reshape(3, 3)
    trace = np.trace(M)
    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (M[2, 1] - M[1, 2]) * s
        y = (M[0, 2] - M[2, 0]) * s
        z = (M[1, 0] - M[0, 1]) * s
    else:
        if M[0, 0] > M[1, 1] and M[0, 0] > M[2, 2]:
            s = 2.0 * np.sqrt(1.0 + M[0, 0] - M[1, 1] - M[2, 2])
            w = (M[2, 1] - M[1, 2]) / s
            x = 0.25 * s
            y = (M[0, 1] + M[1, 0]) / s
            z = (M[0, 2] + M[2, 0]) / s
        elif M[1, 1] > M[2, 2]:
            s = 2.0 * np.sqrt(1.0 + M[1, 1] - M[0, 0] - M[2, 2])
            w = (M[0, 2] - M[2, 0]) / s
            x = (M[0, 1] + M[1, 0]) / s
            y = 0.25 * s
            z = (M[1, 2] + M[2, 1]) / s
        else:
            s = 2.0 * np.sqrt(1.0 + M[2, 2] - M[0, 0] - M[1, 1])
            w = (M[1, 0] - M[0, 1]) / s
            x = (M[0, 2] + M[2, 0]) / s
            y = (M[1, 2] + M[2, 1]) / s
            z = 0.25 * s
    return np.array([x, y, z, w], dtype=np.float32)

def get_mesh_origin_world(body_id):
    """
    返回 mesh 原点在世界坐标系下的位姿 (pos, quat)。
    这里的 mesh 原点就是 OBJ 文件的局部原点。
    """
    # (1) Base (COM) 世界位姿
    pos_b, quat_b = p.getBasePositionAndOrientation(body_id)
    R_b = quat_to_mat(quat_b)
    t_b = np.array(pos_b, dtype=np.float32)

    # (2) Inertial frame 偏移 (mesh 原点 -> base)
    dyn = p.getDynamicsInfo(body_id, -1)
    local_pos = np.array(dyn[3], dtype=np.float32)      # baseInertialFramePosition
    local_quat = dyn[4]                                 # baseInertialFrameOrientation
    R_ib = quat_to_mat(local_quat)
    t_ib = local_pos

    # (3) 世界 <- mesh 原点
    # base = R_b * (R_ib * p + t_ib) + t_b
    # => mesh原点 = R_b*R_ib^T * p + (t_b - R_b @ t_ib)
    R_w = R_b @ R_ib.T
    t_w = t_b - R_b @ t_ib

    return t_w, R_w

def get_intrinsics(fov, aspect, width, height):
    fx = width / (2 * aspect * np.tan(np.radians(fov / 2)))
    fy = height / (2 * np.tan(np.radians(fov / 2)))
    cx = width / 2
    cy = height / 2
    return fx, fy, cx, cy

def get_extrinsics(view_matrix):
    Tc = np.array([[1,  0,  0,  0],
                   [0,  -1,  0,  0],
                   [0,  0,  -1,  0],
                   [0,  0,  0,  1]]).reshape(4,4)
    T = np.linalg.inv(view_matrix) @ Tc

    return T

# ----------------------------- main -----------------------------
if __name__ == "__main__":

    cfg_path = os.path.join(os.path.dirname(__file__), "./ycb_configs/ycb_config22.yaml")
    with open(cfg_path, "r") as f:
        CFG = yaml.safe_load(f)

    # Short-hands
    S = CFG["scene"]; P = CFG["physics"]; C = CFG["camera"]
    O = CFG["objects"]; Smpl = CFG["sampling"]; ZC = CFG.get("zarr", {})
    compressor = zarr_compressor_from_cfg(ZC)

    np.random.seed(S.get("seed", 42))
    if not os.path.exists(S["scene_dir"]):
        os.makedirs(S["scene_dir"], exist_ok=True)
    # zarr store
    out_zarr = S["out_zarr"]
    ensure_parent(out_zarr)
    root = zarr.open(out_zarr, mode="w")
    root.attrs.update({
        "config_yaml": open(cfg_path, "r").read(),
        "version": "ycb-pybullet-ground-1.0"
    })

    # physics init
    physicsClient = p.connect(p.DIRECT) #or p.DIRECT for non-graphical version

    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.resetSimulation()
    p.setGravity(0,0,-10)
    p.setTimeStep(float(P.get("time_step", 1/240.0)))

    # -------- ground only --------
    planeId = p.loadURDF("./plane/plane.urdf")


    # objects initial pose (relative to ground)
    drop_h = float(O["drop"]["height_offset"])
    rand_xy = float(O["drop"]["random_xy"])
    yawA = np.random.uniform(0, 2*np.pi); yawB = np.random.uniform(0, 2*np.pi)

    x_start = np.random.uniform(-rand_xy, rand_xy)
    y_start = np.random.uniform(-rand_xy, rand_xy)
    posA = [x_start, y_start, drop_h]
    posB = [x_start - 0.1, y_start +0.2, drop_h + 0.2]
    quatA = p.getQuaternionFromEuler([0,np.pi/2,yawA]); quatB = p.getQuaternionFromEuler([0,np.pi/4,yawB])

    # load YCB objects
    objs_info = []
    temp_dirs = []
    body_ids = []
    for idx, item in enumerate(O["list"]):  # We only support 2 objects now

        print(item)
        ycb = load_ycb_cfg(item["config_json"])
        mass                    = item.get("mass")
        friction_coefficient    = item["friction_coefficient"]

        render_asset            = ycb.get("render_asset")
        render_asset            = f"{render_asset}.orig"
        render_asset            = glb_to_obj(render_asset, overwrite=False) 
        collision_asset         = render_asset
        ic([x_start + item["pose_offset"][0], y_start + item["pose_offset"][1], drop_h +item["pose_offset"][2]])

        ## a little bit shrink the mesh before COACD, to offset the collision margin
        collision_asset         = shrink_mesh(collision_asset, shrink_mode= "by_margin", margin_m=0.003, shrink_center="centroid",)
        print("[shrinked mesh for COACD decomposition]", collision_asset)
        collision_asset         = coacd_convex_decomposition(collision_asset, threshold=0.03, preprocess_resolution=100)
        print("[COACD decomposition mesh]", collision_asset)

        raw_com  = np.array(mesh_physics_properties(render_asset)[1], dtype=np.float32)

        print(collision_asset, render_asset)
        ic(mesh_physics_properties(render_asset)[1])
        object_id = load_models(
            visual_mesh_file = str(render_asset),
            vhacd_mesh_file  = str(collision_asset),
            desired_mass     = item.get("mass"),
            position         = [x_start + item["pose_offset"][0], y_start + item["pose_offset"][1], drop_h +item["pose_offset"][2]],
            baseOrientation  = p.getQuaternionFromEuler(item["euler"]),
            center_of_mass   = mesh_physics_properties(render_asset)[1],
            lateral_friction = friction_coefficient,
        )


        body_ids.append(object_id)
        objs_info.append({
            "bid": object_id,
            "mass": mass,
            "friction": ycb.get("friction_coefficient"),
            "render_mesh": render_asset,
            "collision_mesh": collision_asset
        })

    time.sleep(5.0)
    # settle：预热 + 静止检测
    for _ in range(200):
        p.stepSimulation()
    wait_static(body_ids,
                float(O["static_check"]["lin_th"]),
                float(O["static_check"]["ang_th"]),
                int(O["static_check"]["frames"]),
                step_sleep=P.get("time_step", 1/240.0) if S.get("gui", False) else 0.0)

    # camera
    W, H = int(C["width"]), int(C["height"])
    fov_y = float(C["fov_y_deg"])
    near, far = float(C["near"]), float(C["far"])
    target = C["look_at"]["target"]; dist = float(C["look_at"]["distance"])
    elev  = np.deg2rad(float(C["look_at"]["elev_deg"]))
    azim  = np.deg2rad(float(C["look_at"]["azim_deg"]))
    cam_pos = [
        target[0] + dist*np.cos(elev)*np.cos(azim),
        target[1] + dist*np.cos(elev)*np.sin(azim),
        target[2] + dist*np.sin(elev)
    ]
    cam_up = [0,0,1]

    ic(cam_pos)
    ic(target)
    ic(cam_up)
    view = p.computeViewMatrix(cam_pos, target, cam_up)
    proj = p.computeProjectionMatrixFOV(fov_y, aspect=float(W)/H, nearVal=near, farVal=far)



    width, height, RGB, depth, mask = p.getCameraImage(
        width=W,
        height=H,
        viewMatrix=view, 
        projectionMatrix=proj,
        renderer=p.ER_BULLET_HARDWARE_OPENGL,   # ★ 重点：硬件OpenGL
        lightDirection=[0, -1, 0.8],               # 主光方向（会影响阴影方向）
        lightColor=[1, 1, 1],                   # 光色
        lightDistance=3.0,                      # 光源距离：越大越“远光”，阴影更硬朗
        shadow=1,                               # 开阴影（某些版本用这个参数）
    )

    ic(depth)
    ic(depth.shape)
    
    ic(np.unique(depth))

    simulated_depth = far * near / (far - (far - near) * depth)
    # ic(simulated_depth)
    cv2.imwrite(os.path.join(S["scene_dir"], f"BGR.png"), RGB[:, :, [2, 1, 0]])
    cv2.imwrite(os.path.join(S["scene_dir"], f"depth.png"), (simulated_depth * 100).astype(np.uint8))
    

    """Camera Intrinsic"""
    # intrinsics
    fx, fy, cx, cy = intrinsics_from_fov(W, H, fov_y)

    # scene partial cloud（cam/world）

    ## construct camera intrinsic matrix
    camera_intrinsic = np.array([[fx, 0, cx],
                                 [0, fy, cy],
                                 [0,  0,  1]], dtype=np.float32)
    
    testing_intrinsic = get_intrinsics(fov=fov_y, aspect= float(W)/H, width=W, height=H)

    ic(camera_intrinsic)
    ic(testing_intrinsic)

    
    points_cam, colors_cam = rgbd_to_point_cloud(RGB,simulated_depth,camera_intrinsic)
    print(colors_cam.shape)
    visualize_point_cloud(np.concatenate((points_cam,colors_cam[:,:3]/255),axis=1))
    #exit()


    """Camera Extrinsic"""

    # visualize matrix (camera extrinsic from world to camera)
    vm = np.array(view, dtype=np.float32).reshape(4,4, order='F')
    Extrinsic_world_to_cam = get_extrinsics(view_matrix= vm)

    ic(view)
    ic(Extrinsic_world_to_cam)

    ic(vm)

    ## Transform PCD to world coordinate

    Rwc = Extrinsic_world_to_cam[:3,:3].copy()
    twc = Extrinsic_world_to_cam[:3, 3].copy()
    points_world, _ = transform_pcd(points_cam, Rwc, twc, if_visualize = True)

    # visualize_point_cloud(points_world)

    # Do inverse matrix, it is from camera to world
    Extrinsic_cam_to_world = np.linalg.inv(Extrinsic_world_to_cam)

    # visualize_point_cloud(np.concatenate((points_world,colors_cam[:,:3]/255),axis=1))
    # visualize_point_cloud(points_world[mask.flatten()>0])

    ## TODO: generate complete GT objects point clouds and instance masks 

    complete_clouds_world = []  # list of (Ni, 3) float32
    complete_counts = []
    # time.sleep(3.0)

    for it, info in enumerate(objs_info):
        bid = info["bid"]
        render_mesh_path = info["render_mesh"]  # already converted to .obj earlier
        pts_local = sample_completed_pc(render_mesh_path, n=Smpl.get("completed_pts_per_obj", 50000))
        ic(pts_local.shape)

        t_w_v, R_w_v = get_mesh_origin_world(bid)

        # 3) 应用到点云
        pts_w = (pts_local @ R_w_v.T) + t_w_v
        complete_clouds_world.append(pts_w.astype(np.float32))
        complete_counts.append(pts_w.shape[0])


    visualize_point_cloud(np.concatenate(complete_clouds_world, axis=0))

    # 1) 拼接所有点
    scene_points = np.concatenate(complete_clouds_world, axis=0).astype(np.float32)  # (N,3)

    # 2) 生成实例掩码：与 objs_info 顺序一致（0..K-1）
    instance_mask = np.concatenate(
        [np.full(cnt, idx, dtype=np.int32) for idx, cnt in enumerate(complete_counts)],
        axis=0
    )  # (N,)

    # Done with physics

    ## TODO： Save all data to zarr
    ## it should contain:
    # - camera RGB (H,W,3) uint8
    # - camera depth (H,W) float32, in meters
    # - camera seg mask (H,W) int32, 0 for background, 1..K for objects
    # - partial scene point clouds points (N,3) float32
    # - partial scene point clouds colors (N,3) uint8
    # - partial instance_mask (N,) int32
    # - complete scene_points (M,3) float32
    # - instance_mask (M,) int32
    # - camera intrinsics (3,3) float32
    # - camera extrinsics (4,4) float32
    # - objects count: K (int)
    # - objects info: list of dict, each dict contains:
    #   - bid (int)
    #   - mass (float)
    #   - friction (float)
    #   - center of mass (3,) float
    #   - position (3,) float
    #   - orientation (4,) float, quaternion (x,y,z,w)
    #   - render_mesh (str)
    #   - collision_mesh (str)



        # ---------- Collect per-object pose/metadata (no recompute of seg/partial/extrinsics) ----------
    for i, info in enumerate(objs_info):
        bid = info["bid"]
        pos, quat_xyzw = p.getBasePositionAndOrientation(bid)
        com = mesh_physics_properties(info["render_mesh"])[1]  # same COM you used at load time

        position_mesh_origin, orientation_mesh_origin = get_mesh_origin_world(bid)
        orientation_xyzw_mesh_origin = mat_to_quat(orientation_mesh_origin)

        objs_info[i].update({
            "center_of_mass": np.array(com, dtype=np.float32).tolist(),
            "position": np.array(pos, dtype=np.float32).tolist(),
            "orientation_xyzw": np.array(quat_xyzw, dtype=np.float32).tolist(),
            "position_mesh_origin":  np.array(position_mesh_origin, dtype=np.float32).tolist(),
            "orientation_xyzw_mesh_origin":  np.array(orientation_xyzw_mesh_origin, dtype=np.float32).tolist(),

        })
    
    p.disconnect()

    # ---------- Prepare data for writing ----------
    # Camera setting
    cam_position = np.asarray(cam_pos,  dtype=np.float32) 
    target_look_at = np.asarray(target,  dtype=np.float32)
    cam_up_direction = np.asarray(cam_up, dtype= np.float32)
    
    # Images
    RGB_u8 = np.asarray(RGB, dtype=np.uint8)[:, :, :3]
    depth_m = simulated_depth.astype(np.float32)

    # If you already built a remapped seg (0..K), we’ll save it as 'seg_mask'.
    # Otherwise, we store PyBullet's raw objectUniqueId image as 'seg_object_uid'.
    seg_mask = np.asarray(mask, dtype=np.int32)  # mask already 0..K


    # Partial cloud: ensure colors are uint8 RGB
    partial_points_world = points_world.astype(np.float32)

    partial_colors_rgb = colors_cam.astype(np.uint8)

    # partial point cloud mask
    partial_instance_mask = mask.flatten()
    # Complete cloud already computed
    complete_points_world = scene_points.astype(np.float32)
    complete_instance_mask = instance_mask.astype(np.int32)

    # ---------- Zarr writing ----------
    H, W = depth_m.shape
    img_chunks = (min(256, H), min(256, W))
    pc_chunks_partial = (min(200_000, partial_points_world.shape[0]), 3)
    pc_chunks_complete = (min(200_000, complete_points_world.shape[0]), 3)

    root.attrs.update({
        "width": int(W),
        "height": int(H),
        "cam_position": cam_position.tolist(),
        "target_look_at": target_look_at.tolist(),
        "cam_up_direction": cam_up_direction.tolist(),
        "near": float(near),
        "far": float(far),
        "fov_y_deg": float(fov_y),
        "objects_count": int(len(objs_info)),
    })

    g_cam  = root.create_group("camera", overwrite=True)
    g_part = root.create_group("partial", overwrite=True)
    g_comp = root.create_group("complete", overwrite=True)
    g_objs = root.create_group("objects", overwrite=True)

    # Camera stuff
    g_cam.create_dataset("rgb", data=RGB_u8, dtype="u1",
                         chunks=img_chunks + (3,), compressor=compressor)
    g_cam.create_dataset("depth_m", data=depth_m, dtype="f4",
                         chunks=img_chunks, compressor=compressor)
    g_cam.create_dataset("seg_mask", data=seg_mask, dtype="i4",
                             chunks=img_chunks, compressor=compressor)
    g_cam.create_dataset("intrinsic", data=camera_intrinsic.astype(np.float32), dtype="f4",
                         compressor=compressor)
    g_cam.create_dataset("Extrinsic_cam_to_world", data=Extrinsic_cam_to_world, dtype="f4", compressor=compressor)
    g_cam.create_dataset("Extrinsic_world_to_cam", data=Extrinsic_world_to_cam, dtype="f4", compressor=compressor)
    g_cam.attrs.update({"convention": "row-major"})

    # Partial cloud
    g_part.create_dataset("points_world", data=partial_points_world, dtype="f4",
                          chunks=pc_chunks_partial, compressor=compressor)
    g_part.create_dataset("colors_rgb", data=partial_colors_rgb, dtype="u1",
                          chunks=(pc_chunks_partial[0], 3), compressor=compressor)

    g_part.create_dataset("instance_mask", data=np.asarray(partial_instance_mask, dtype=np.int32),
                            dtype="i4", chunks=(pc_chunks_partial[0],), compressor=compressor)


    # Complete cloud
    g_comp.create_dataset("points_world", data=complete_points_world, dtype="f4",
                          chunks=pc_chunks_complete, compressor=compressor)
    g_comp.create_dataset("instance_mask", data=complete_instance_mask, dtype="i4",
                          chunks=(pc_chunks_complete[0],), compressor=compressor)

    # Objects metadata
    for i, info in enumerate(objs_info):
        g_i = g_objs.create_group(f"{i:02d}")
        g_i.attrs.update({
            "bid": int(info["bid"]),
            "mass": float(info.get("mass")) if info.get("mass") is not None else np.nan,
            "friction": float(info.get("friction")),
            "render_mesh": str(info["render_mesh"]),
            "collision_mesh": str(info["collision_mesh"]),
        })
        g_i.create_dataset("center_of_mass", data=np.array(info["center_of_mass"], dtype=np.float32),
                           dtype="f4", compressor=compressor)
        g_i.create_dataset("position", data=np.array(info["position"], dtype=np.float32),
                           dtype="f4", compressor=compressor)
        g_i.create_dataset("orientation_xyzw", data=np.array(info["orientation_xyzw"], dtype=np.float32),
                           dtype="f4", compressor=compressor)
        g_i.create_dataset("position_mesh_origin", data=np.array(info["position_mesh_origin"], dtype=np.float32),
                           dtype="f4", compressor=compressor)
        g_i.create_dataset("orientation_xyzw_mesh_origin", data=np.array(info["orientation_xyzw_mesh_origin"], dtype=np.float32),
                           dtype="f4", compressor=compressor)

    g_objs.create_dataset("body_ids", data=np.array(body_ids, dtype=np.int32),
                          dtype="i4", compressor=compressor)


    print(f"[Zarr] Saved scene to: {out_zarr}")

    exit()

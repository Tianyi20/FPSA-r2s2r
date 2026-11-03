import os, io, json, time, argparse, tempfile, shutil
import numpy as np
import pybullet as p
import pybullet_data
import yaml
import zarr
from numcodecs import Blosc
import trimesh
from PIL import Image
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
                spinning_friction = 0.0,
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

    p.changeDynamics(body_id, -1, lateralFriction = lateral_friction, spinningFriction = spinning_friction)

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
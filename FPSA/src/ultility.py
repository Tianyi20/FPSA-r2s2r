from pathlib import Path
import shutil
import numpy as np
import json
import yaml
import os
from scipy.spatial.transform import Rotation
import open3d as o3d
import trimesh
import coacd


def load_obj_geometry(obj_filename):
    """Load OBJ geometry without expanding vertices at UV/normal seams.

    OBJ faces have independent position, texture, and normal indices. Trimesh
    expands them into a single index stream, which is correct for rendering but
    makes a closed geometry appear disconnected at UV seams. FPSA and COACD
    only need the position topology, so read the index before the first ``/``.
    """
    obj_path = Path(obj_filename)
    vertices = []
    faces = []

    with obj_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, start=1):
            fields = line.strip().split()
            if not fields or fields[0].startswith("#"):
                continue
            if fields[0] == "v":
                if len(fields) < 4:
                    raise ValueError(f"Invalid OBJ vertex at {obj_path}:{line_number}")
                vertices.append([float(value) for value in fields[1:4]])
            elif fields[0] == "f":
                if len(fields) < 4:
                    raise ValueError(f"Invalid OBJ face at {obj_path}:{line_number}")
                polygon = []
                for field in fields[1:]:
                    position_index = field.split("/", 1)[0]
                    if not position_index:
                        raise ValueError(
                            f"Missing position index at {obj_path}:{line_number}"
                        )
                    index = int(position_index)
                    index = len(vertices) + index if index < 0 else index - 1
                    if index < 0 or index >= len(vertices):
                        raise ValueError(
                            f"Position index out of range at {obj_path}:{line_number}"
                        )
                    polygon.append(index)

                # OBJ permits polygons; FPSA requires triangles, so triangulate
                # deterministically using a fan while retaining the same geometry.
                for corner in range(1, len(polygon) - 1):
                    faces.append([polygon[0], polygon[corner], polygon[corner + 1]])

    if not vertices or not faces:
        raise ValueError(f"OBJ has no usable geometry: {obj_path}")

    return trimesh.Trimesh(
        vertices=np.asarray(vertices, dtype=np.float64),
        faces=np.asarray(faces, dtype=np.int64),
        process=False,
    )


_MTL_TEXTURE_DIRECTIVES = {
    "map_ka",
    "map_kd",
    "map_ks",
    "map_ke",
    "map_ns",
    "map_d",
    "map_bump",
    "bump",
    "disp",
    "decal",
    "norm",
}


def _copy_mtl_with_textures(source_mtl, output_mtl, output_stem):
    """Copy an MTL and give each referenced texture an output-local name."""
    source_mtl = Path(source_mtl)
    output_mtl = Path(output_mtl)
    lines = source_mtl.read_text(encoding="utf-8", errors="replace").splitlines(
        keepends=True
    )
    rewritten = []
    texture_number = 0

    for line in lines:
        newline = "\n" if line.endswith("\n") else ""
        fields = line.strip().split()
        if fields and fields[0].lower() in _MTL_TEXTURE_DIRECTIVES and len(fields) >= 2:
            # Texture map options precede the filename; MV-SAM3D emits a plain
            # map_Kd path, and taking the final token also covers common options.
            texture_ref = fields[-1]
            source_texture = source_mtl.parent / texture_ref
            if not source_texture.is_file():
                raise FileNotFoundError(
                    f"Texture referenced by {source_mtl} does not exist: {source_texture}"
                )
            texture_number += 1
            suffix = source_texture.suffix or ".png"
            number_suffix = "" if texture_number == 1 else f"_{texture_number}"
            output_texture_name = f"{output_stem}_texture{number_suffix}{suffix}"
            output_texture = output_mtl.parent / output_texture_name
            shutil.copy2(source_texture, output_texture)
            fields[-1] = output_texture_name
            line = " ".join(fields) + newline
        rewritten.append(line)

    output_mtl.write_text("".join(rewritten), encoding="utf-8")


def write_deformed_obj(source_obj, output_obj, vertices):
    """Write deformed positions while preserving OBJ UVs, normals, and faces."""
    source_obj = Path(source_obj)
    output_obj = Path(output_obj)
    output_obj.parent.mkdir(parents=True, exist_ok=True)
    vertices = np.asarray(vertices, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError(f"Expected finite vertices with shape (N, 3), got {vertices.shape}")

    lines = source_obj.read_text(encoding="utf-8", errors="replace").splitlines(
        keepends=True
    )
    material_refs = []
    for line in lines:
        fields = line.strip().split()
        if fields and fields[0] == "mtllib":
            material_refs.extend(fields[1:])

    unique_material_refs = list(dict.fromkeys(material_refs))
    material_names = {}
    for material_number, material_ref in enumerate(unique_material_refs, start=1):
        source_mtl = source_obj.parent / material_ref
        if not source_mtl.is_file():
            raise FileNotFoundError(
                f"Material referenced by {source_obj} does not exist: {source_mtl}"
            )
        number_suffix = "" if len(unique_material_refs) == 1 else f"_{material_number}"
        output_mtl_name = f"{output_obj.stem}{number_suffix}.mtl"
        material_names[material_ref] = output_mtl_name
        _copy_mtl_with_textures(
            source_mtl,
            output_obj.parent / output_mtl_name,
            f"{output_obj.stem}{number_suffix}",
        )

    rewritten = []
    vertex_number = 0
    for line in lines:
        newline = "\n" if line.endswith("\n") else ""
        fields = line.strip().split()
        if fields and fields[0] == "v":
            if vertex_number >= len(vertices):
                raise ValueError(
                    f"Source OBJ has more position vertices than the deformation: {source_obj}"
                )
            x, y, z = vertices[vertex_number]
            vertex_number += 1
            # Keep optional per-vertex color/weight fields after xyz.
            tail = " " + " ".join(fields[4:]) if len(fields) > 4 else ""
            line = f"v {x:.17g} {y:.17g} {z:.17g}{tail}{newline}"
        elif fields and fields[0] == "mtllib":
            line = "mtllib " + " ".join(material_names[ref] for ref in fields[1:]) + newline
        rewritten.append(line)

    if vertex_number != len(vertices):
        raise ValueError(
            f"Vertex count mismatch: source OBJ has {vertex_number}, deformation has {len(vertices)}"
        )

    output_obj.write_text("".join(rewritten), encoding="utf-8")
    return str(output_obj)

def load_initial_grasp_pose(path: str):
    """
    Read grasp_pose.yaml or grasp_pose.json.

    Return a dictionary containing:
        mesh_path: str
        reference_frame: str
        hand_frame: str
        t: np.ndarray (3,)
        R: np.ndarray (3,3)
        opening: float
        pregrasp_opening: float
        finger_joint: float
        T_mesh_hand: np.ndarray (4,4)
        T_mesh_hand_tcp: np.ndarray (4,4)

    Precedence:
      1. If T_mesh_hand is present, use it directly to recover t and R.
      2. Otherwise, use position_m and quaternion_xyzw.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"抓取文件不存在: {path}")

    suffix = Path(path).suffix.lower()
    if suffix in [".yaml", ".yml"]:
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
    elif suffix == ".json":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        raise ValueError(f"不支持的文件格式: {Path(path).suffix}，只支持 .yaml/.yml/.json")

    mesh_path = str(data.get("mesh_path", ""))
    reference_frame = str(data.get("reference_frame", "mesh_local_frame"))
    hand_frame = str(data.get("hand_frame", "panda_hand"))
    opening = float(data.get("opening_width_m", 0.06))
    pregrasp_opening = float(data.get("pregrasp_opening_width_m", opening))
    finger_joint = float(data.get("finger_joint_m", opening / 2.0))

    if "T_mesh_hand" in data and data["T_mesh_hand"] is not None:
        T_mesh_hand = np.asarray(data["T_mesh_hand"], dtype=float)
        if T_mesh_hand.shape != (4, 4):
            raise ValueError("T_mesh_hand 维度错误，应为 4x4")

    if "T_mesh_hand_tcp" in data and data["T_mesh_hand_tcp"] is not None:
        T_mesh_hand_tcp = np.asarray(data["T_mesh_hand_tcp"], dtype=float)
        if T_mesh_hand_tcp.shape != (4, 4):
            raise ValueError("T_mesh_hand_tcp 维度错误，应为 4x4")
        R = T_mesh_hand_tcp[:3, :3]
        t = T_mesh_hand_tcp[:3, 3]
        quat = Rotation.from_matrix(R).as_quat()

    return {
        "mesh_path": mesh_path,
        "reference_frame": reference_frame,
        "hand_frame": hand_frame,
        "t": t,
        "R": R,
        "quat": quat,
        "opening": opening,
        "pregrasp_opening": pregrasp_opening,
        "finger_joint": finger_joint,
        "T_mesh_hand": T_mesh_hand,
        "T_mesh_hand_tcp": T_mesh_hand_tcp,
    }

def coacd_convex_decomposition(
    obj_filename, threshold=0.03, preprocess_resolution=100
):
    """Create and cache a COACD convex decomposition next to an OBJ mesh."""
    output_file = os.path.splitext(obj_filename)[0] + "_coacd.obj"
    if os.path.exists(output_file):
        print(f"[COACD]: Convex decomposition mesh {output_file} exists")
        return output_file

    source = (
        load_obj_geometry(obj_filename)
        if Path(obj_filename).suffix.lower() == ".obj"
        else trimesh.load(obj_filename, force="mesh", process=False)
    )
    result = coacd.run_coacd(
        coacd.Mesh(source.vertices, source.faces),
        threshold=threshold,
        preprocess_resolution=preprocess_resolution,
    )

    scene = trimesh.Scene()
    np.random.seed(0)
    for vertices, faces in result:
        part = trimesh.Trimesh(vertices, faces)
        part.visual.vertex_colors[:, :3] = (
            np.random.rand(3) * 255
        ).astype(np.uint8)
        scene.add_geometry(part)
    scene.export(output_file)
    return output_file


def visualize_point_cloud(data):
    """
    Visualizes a point cloud using Open3D. Supports N*3 and N*6 point clouds,
    and accepts both NumPy arrays and PyTorch tensors.

    :param data: A NumPy array or PyTorch tensor of shape (N, 3) or (N, 6).
                 For (N, 3), it represents the (x, y, z) coordinates of the points.
                 For (N, 6), it represents the (x, y, z, r, g, b) coordinates and colors of the points.
    """
    if data.shape[1] not in [3, 6]:
        raise ValueError("The input data must have shape (N, 3) or (N, 6).")

    point_cloud = o3d.geometry.PointCloud()
    point_cloud.points = o3d.utility.Vector3dVector(data[:, :3])

    if data.shape[1] == 6:
        point_cloud.colors = o3d.utility.Vector3dVector(data[:, 3:])
    
    world_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1, origin=[0, 0, 0])

    o3d.visualization.draw_geometries([point_cloud,world_frame])

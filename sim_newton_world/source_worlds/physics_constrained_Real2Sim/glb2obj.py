import trimesh
from pathlib import Path

# 原始 .glb.orig 文件
glb_orig = Path("/home/iadc/phy_recon/data_collection/ycb/meshes/002_master_chef_can/google_16k/textured.glb.orig")

# 改成 .glb 扩展再读
glb_path = glb_orig.with_suffix(".glb")
glb_path.write_bytes(glb_orig.read_bytes())

# 导出 obj
scene = trimesh.load(glb_path.as_posix(), force="scene")
scene.export("output.obj")

print("Converted with textures (if available)")

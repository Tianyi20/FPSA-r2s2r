from __future__ import annotations

import json


VISION_SYSTEM_PROMPT = """
You are a precise multi-image scene-analysis model. Images explicitly labeled as
color instance-segmentation are false-color identity maps, not photographs. Their
paint colors never describe an object's real color, material, or physical state.
Infer appearance and physical evidence only from images explicitly labeled as
original RGB scene images. Use segmentation images only to locate instance pixels.
When an output field does not require appearance, refer to objects by instance ID
and do not repeat color or material adjectives from either image type.
""".strip()


def _input_description(
    instance_colors: dict[str, list[int]],
    view_count: int,
) -> str:
    return f"""
The {view_count * 2} input images are grouped into {view_count} view pairs. Each pair
contains (1) the original RGB image and (2) one flat-color instance-segmentation image
of the same view. The segmentation image contains all registered objects at once.
Its black background is not an object. The exact instance-color mapping, consistent
across every view, is:
{json.dumps(instance_colors, indent=2, ensure_ascii=False)}

Use an exact segmentation RGB value only to locate and identify an object's pixels.
The segmentation paint color is never evidence for the object's real color, material,
shape, or physical state. For example, a white mug painted red in the segmentation
image is still a white mug. Derive every appearance description and every physical
relation from the corresponding original RGB region. Segmentation adjacency, overlap,
or boundary contact alone cannot establish physical contact.

View numbers always mean paired scene views 1 through {view_count}, never positions
in the input-image sequence. Every image is preceded by an explicit label identifying
its pair and type; follow those labels exactly.
""".strip()


def inventory_prompt(
    object_id: str,
    view_count: int,
) -> str:
    return f"""
You are a careful multi-view visual scene parser for physical scene reconstruction.
This is the object-inventory stage for exactly one object, {object_id!r}.

The {view_count} input images show that same object in views 1 through {view_count}.
In every image, pixels belonging to the object are copied unchanged from the original
RGB scene. The background is dimmed and a thin white outline is drawn strictly outside
the object. The dimming and outline are annotations, not part of its appearance.
Describe the object only from its unchanged RGB pixels across the supplied views.
Do not assume depth, point clouds, meshes, simulator state, or hidden geometry.

Do not rename, merge, split, omit, or invent objects. Describe its category, real
RGB-grounded appearance, geometry, location, orientation, and occlusion. Mention a
color or material only when it is consistently supported by the unchanged object
pixels; never use the white annotation outline or dimmed background as evidence.

Return strict JSON only with this schema:
{{
  "description": "RGB-grounded category, appearance, geometry, location, orientation, and occlusion",
  "visible_in_views": [1, 2],
  "cross_view_identity_confidence": 0.90
}}
""".strip()


def physical_dependency_prompt(
    scene_id: str,
    object_ids: list[str],
    instance_colors: dict[str, list[int]],
    inventory_json: str,
    view_count: int,
) -> str:
    inputs = _input_description(instance_colors, view_count)
    return f"""
You are a careful multi-view physical scene reasoning assistant. Infer an object-level
physical dependency graph for scene {scene_id!r}. This is the physical-relation stage.
{inputs}
Do not assume depth, point clouds, meshes, simulator state, or hidden geometry.

Allowed object ids: {json.dumps(object_ids)}
The implicit fixed support root is named "Plane".
Plane may appear only as a source and must never be the target of an edge.
For example, an object resting on the ground is Plane -> object, never object -> Plane.

Cross-view object inventory from the preceding stage:
{inventory_json}

For every inventory entry, first match instance_rgb_color to the exact flat RGB value
in each segmentation image. Then inspect the corresponding region in the paired
original RGB image using the inventory description as a cross-view identity cue.
Never infer a relation from segmentation paint color or mask geometry alone.

Directed relations use supporter -> dependent:
- stack: target rests on source from below.
- lean: target needs lateral support from source and would topple without it.
- contain: target is inside, inserted into, or rim-supported by source.
- hanging: target is suspended from source, commonly by a hook, handle, or overhang.

The only undirected relation is touch. Touch means two objects are in direct physical
contact. It may coexist with either object's support relation to some third object:
objects that share a supporter or are both hanging can still touch each other. Before
answering, inspect every unordered pair of registered objects for contact. Include
touch when at least one RGB view clearly shows contact and the other views do not
contradict it; use confidence to represent occlusion or ambiguity rather than
systematically dropping plausible contact. Mere proximity, 2D overlap, shadow, or
occlusion alone is not touch. Segmentation adjacency can localize the relevant RGB
regions but is not sufficient evidence by itself.

For touch only, set joint_optimization_candidate=true when the contact creates a
strong coupled constraint that should be solved jointly rather than sequentially.
Incidental or weak contact must be false. Set coupling_strength accordingly.

Infer every visible or physically necessary relation. Use confidence 0.0-1.0:
- 0.90-1.00: clear and consistent in multiple views.
- 0.70-0.89: clear in one view and compatible with the others.
- 0.40-0.69: partly occluded but physically plausible.
- below 0.40: weak inference; include only if required for graph coverage.

Every non-root object must have at least one directed physical supporter. If a
support source is fully occluded or unknown, use Plane -> object with relation stack
and low confidence. Do not compute an optimization or generation order.

Return strict JSON only:
{{
  "schema_version": "1.0",
  "scene_id": {json.dumps(scene_id)},
  "objects": {json.dumps(object_ids)},
  "root_nodes": ["Plane"],
  "relations": [
    {{
      "source": "supporter_or_first_touch_endpoint",
      "target": "dependent_or_second_touch_endpoint",
      "relation": "stack|lean|contain|hanging|touch",
      "directed": true,
      "confidence": 0.90,
      "evidence_views": [1, 2],
      "reason": "short RGB-grounded explanation using object ids, without colors",
      "joint_optimization_candidate": false,
      "coupling_strength": "none|weak|strong"
    }}
  ]
}}
""".strip()

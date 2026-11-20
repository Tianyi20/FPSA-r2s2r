from scene_graph_generation.physics_ordering import (
    compute_physics_optimization_order,
    construct_joint_nodes,
    contract_graph,
)
from scene_graph_generation.schemas import (
    PhysicalSceneGraph,
    normalize_root_directions,
)


def graph(relations, objects=("table", "A", "B", "C")):
    return PhysicalSceneGraph.model_validate(
        {
            "scene_id": "test",
            "objects": list(objects),
            "root_nodes": ["Plane"],
            "relations": relations,
        }
    )


def edge(source, target, relation, confidence=0.9, joint=False):
    return {
        "source": source,
        "target": target,
        "relation": relation,
        "directed": relation != "touch",
        "confidence": confidence,
        "evidence_views": [1],
        "reason": "test",
        "joint_optimization_candidate": joint,
        "coupling_strength": "strong" if joint else "none",
    }


def test_relevant_touch_contracts_example():
    scene = graph(
        [
            edge("Plane", "table", "stack"),
            edge("table", "A", "stack"),
            edge("table", "B", "stack"),
            edge("A", "B", "touch", joint=True),
            edge("A", "C", "stack"),
        ]
    )
    joints = construct_joint_nodes(scene)
    assert [joint.members for joint in joints] == [["A", "B"]]
    contracted = contract_graph(scene, joints)
    plan = compute_physics_optimization_order(contracted)
    assert plan.optimization_order == [["table"], ["A", "B"], ["C"]]
    assert plan.total_violation_cost == 0.0


def test_multi_support_groups_supporters_and_dependent():
    scene = graph(
        [
            edge("Plane", "table", "stack"),
            edge("table", "A", "stack"),
            edge("table", "B", "stack"),
            edge("A", "C", "stack"),
            edge("B", "C", "lean"),
        ]
    )
    joints = construct_joint_nodes(scene)
    assert [joint.members for joint in joints] == [["A", "B", "C"]]
    plan = compute_physics_optimization_order(contract_graph(scene, joints))
    assert plan.optimization_order == [["table"], ["A", "B", "C"]]


def test_confidence_weighted_cycle_preserves_high_confidence_direction():
    scene = graph(
        [
            edge("Plane", "table", "stack"),
            edge("table", "A", "stack"),
            edge("A", "B", "stack", confidence=0.95),
            edge("B", "A", "lean", confidence=0.20),
            edge("A", "C", "stack"),
        ]
    )
    plan = compute_physics_optimization_order(contract_graph(scene, []))
    assert plan.optimization_order == [["table"], ["A"], ["B"], ["C"]]
    assert plan.total_violation_cost == 0.20
    assert [(edge.source, edge.target) for edge in plan.ordering_conflicts] == [
        ("B", "A")
    ]


def test_touch_chain_does_not_percolate_with_density_rule():
    scene = graph(
        [
            edge("Plane", "table", "stack"),
            edge("table", "A", "stack"),
            edge("table", "B", "stack"),
            edge("table", "C", "stack"),
            edge("A", "B", "touch", joint=True),
            edge("B", "C", "touch", joint=True),
        ]
    )
    joints = construct_joint_nodes(scene)
    assert [joint.members for joint in joints] == [["A", "B"]]


def test_root_can_be_second_endpoint_only_for_undirected_touch():
    scene = graph(
        [
            edge("Plane", "table", "stack"),
            edge("table", "Plane", "touch"),
        ],
        objects=("table",),
    )
    assert scene.relations[1].directed is False


def test_edge_into_fixed_root_is_canonicalized_and_recorded():
    payload = {
        "root_nodes": ["Plane"],
        "relations": [edge("table", "Plane", "stack")],
    }
    normalized, corrections = normalize_root_directions(payload)
    assert normalized["relations"][0]["source"] == "Plane"
    assert normalized["relations"][0]["target"] == "table"
    assert corrections == [
        {
            "type": "reverse_edge_into_fixed_root",
            "before": "table -> Plane",
            "after": "Plane -> table",
        }
    ]

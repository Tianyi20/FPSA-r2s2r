from scene_graph_generation.physics_ordering import (
    compute_physics_optimization_order,
    construct_joint_nodes,
    contract_graph,
)
from scene_graph_generation.schemas import (
    PhysicalSceneGraph,
    normalize_root_directions,
)
from scene_graph_generation.visualization import _optimization_dependencies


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
            {**edge("A", "B", "touch", confidence=0.65), "coupling_strength": "weak"},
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


def test_shared_parent_is_optimized_before_joint_books():
    scene = graph(
        [
            edge("Plane", "bookshelf", "stack"),
            edge("bookshelf", "shelf_upright", "stack"),
            edge("bookshelf", "shelf_leaning", "stack"),
            edge("shelf_upright", "shelf_leaning", "lean"),
            edge("shelf_upright", "shelf_leaning", "touch", joint=True),
        ],
        objects=("bookshelf", "shelf_upright", "shelf_leaning"),
    )
    joints = construct_joint_nodes(scene)
    assert [joint.members for joint in joints] == [["shelf_leaning", "shelf_upright"]]
    plan = compute_physics_optimization_order(contract_graph(scene, joints))
    assert plan.optimization_order == [["bookshelf"], ["shelf_leaning", "shelf_upright"]]
    assert plan.steps[1].conditioned_on == ["bookshelf"]
    assert plan.total_violation_cost == 0.0


def test_transitive_upstream_support_is_optimized_before_joint():
    scene = graph(
        [
            edge("Plane", "table", "stack"),
            edge("table", "A", "stack"),
            edge("A", "B", "stack"),
            edge("table", "C", "stack"),
            edge("B", "C", "lean"),
        ]
    )
    joints = construct_joint_nodes(scene)
    assert [joint.members for joint in joints] == [["B", "C"]]
    plan = compute_physics_optimization_order(contract_graph(scene, joints))
    assert plan.optimization_order == [["table"], ["A"], ["B", "C"]]
    assert plan.total_violation_cost == 0.0


def test_laptop_support_independent_parents_stay_in_one_joint():
    scene = graph(
        [
            edge("Plane", "book", "stack"),
            edge("Plane", "wooden_organizer", "stack"),
            edge("book", "laptop", "stack"),
            edge("wooden_organizer", "laptop", "stack"),
            edge("Plane", "mouse", "stack"),
        ],
        objects=("laptop", "book", "wooden_organizer", "mouse"),
    )
    joints = construct_joint_nodes(scene)
    assert [joint.members for joint in joints] == [["book", "laptop", "wooden_organizer"]]
    plan = compute_physics_optimization_order(contract_graph(scene, joints))
    assert plan.optimization_order == [["book", "laptop", "wooden_organizer"], ["mouse"]]
    assert plan.total_violation_cost == 0.0


def test_contained_object_touching_independent_support_forms_joint():
    scene = graph(
        [
            edge("Plane", "plate", "stack"),
            edge("plate", "bottom_bowl", "stack"),
            edge("bottom_bowl", "middle_bowl", "contain"),
            edge("middle_bowl", "top_bowl", "contain"),
            edge("top_bowl", "spoon", "contain"),
            edge("Plane", "tall_mug", "stack"),
            edge("spoon", "tall_mug", "touch", confidence=0.62),
        ],
        objects=("plate", "bottom_bowl", "middle_bowl", "top_bowl", "spoon", "tall_mug"),
    )
    joints = construct_joint_nodes(scene)
    assert [joint.members for joint in joints] == [["spoon", "tall_mug", "top_bowl"]]
    plan = compute_physics_optimization_order(contract_graph(scene, joints))
    assert plan.optimization_order == [
        ["plate"], ["bottom_bowl"], ["middle_bowl"], ["spoon", "tall_mug", "top_bowl"]
    ]
    assert plan.total_violation_cost == 0.0


def test_weak_touches_with_grounded_ancestor_or_sibling_do_not_create_joint():
    scene = graph(
        [
            edge("Plane", "table", "stack"),
            edge("table", "A", "stack"),
            edge("A", "B", "stack"),
            edge("A", "C", "stack"),
            edge("B", "C", "touch", confidence=0.62, joint=True),
            edge("table", "B", "touch", confidence=0.62),
        ],
    )
    assert construct_joint_nodes(scene) == []


def test_visualization_uses_dependencies_between_independent_branches():
    scene = graph(
        [
            edge("Plane", "bookshelf", "stack"),
            edge("bookshelf", "shelf_upright", "stack"),
            edge("bookshelf", "shelf_leaning", "stack"),
            edge("shelf_upright", "shelf_leaning", "lean"),
            edge("Plane", "floor_stack_bottom", "stack"),
            edge("floor_stack_bottom", "floor_stack_top", "stack"),
            edge("Plane", "floor_leaning", "stack"),
            edge("floor_stack_top", "floor_leaning", "lean"),
        ],
        objects=("bookshelf", "shelf_upright", "shelf_leaning",
                 "floor_stack_bottom", "floor_stack_top", "floor_leaning"),
    )
    plan = compute_physics_optimization_order(
        contract_graph(scene, construct_joint_nodes(scene))
    )
    edges = {
        (tuple(plan.optimization_order[source]), tuple(plan.optimization_order[target]))
        for source, target in _optimization_dependencies(plan)
    }
    assert edges == {
        (("bookshelf",), ("shelf_leaning", "shelf_upright")),
        (("floor_stack_bottom",), ("floor_leaning", "floor_stack_top")),
    }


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

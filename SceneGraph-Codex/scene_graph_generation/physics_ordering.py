from __future__ import annotations

import math
from collections import defaultdict

from .schemas import (
    ContractedGraph,
    ContractedNode,
    ContractedRelation,
    JointNode,
    OptimizationPlan,
    OptimizationStep,
    OrderingConflict,
    PhysicalSceneGraph,
)


SUPPORT_RELATIONS = {"stack", "lean", "contain", "hanging"}


class _DisjointSet:
    def __init__(self, items: list[str]) -> None:
        self.parent = {item: item for item in items}

    def find(self, item: str) -> str:
        parent = self.parent[item]
        if parent != item:
            self.parent[item] = self.find(parent)
        return self.parent[item]

    def union(self, left: str, right: str) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            keep, merge = sorted((left_root, right_root))
            self.parent[merge] = keep

    def members(self, item: str) -> set[str]:
        root = self.find(item)
        return {node for node in self.parent if self.find(node) == root}


def construct_joint_nodes(
    scene_graph: PhysicalSceneGraph,
    *,
    touch_confidence_threshold: float = 0.65,
    supporting_touch_confidence_threshold: float = 0.40,
    max_joint_size: int = 6,
    min_cross_touch_density: float = 1.0,
) -> list[JointNode]:
    """Build disjoint joint nodes from multi-support and relevant touch constraints."""
    objects = list(scene_graph.objects)
    roots = set(scene_graph.root_nodes)
    disjoint = _DisjointSet(objects)
    reasons_by_member: dict[str, list[str]] = defaultdict(list)

    parents_by_target: dict[str, set[str]] = defaultdict(set)
    dependents_by_source: dict[str, set[str]] = defaultdict(set)
    for edge in scene_graph.relations:
        if edge.relation in SUPPORT_RELATIONS:
            parents_by_target[edge.target].add(edge.source)
            dependents_by_source[edge.source].add(edge.target)

    def downstream(source: str, excluded: str) -> set[str]:
        """Find descendants without traversing the jointly supported object."""
        visited = {source, excluded}
        pending = list(dependents_by_source[source])
        while pending:
            node = pending.pop()
            if node in visited:
                continue
            visited.add(node)
            pending.extend(dependents_by_source[node])
        return visited - {source, excluded}

    # A contact across independent support branches can be a second positional
    # constraint even when the VLM cannot assign a directed support relation.
    # Use this when an elevated object contacts an independently grounded object.
    # Ordinary contacts between siblings or a dependent and its own supporter
    # still follow the explicit joint-touch rules below.
    support_constraints = {
        target: set(parents) for target, parents in parents_by_target.items()
    }
    for edge in scene_graph.relations:
        if edge.relation != "touch" or edge.confidence < supporting_touch_confidence_threshold:
            continue
        for target, contact in ((edge.source, edge.target), (edge.target, edge.source)):
            if target in roots or contact in roots:
                continue
            parents = parents_by_target[target] - roots
            contact_parents = parents_by_target[contact]
            if not parents or not contact_parents or not contact_parents <= roots:
                continue
            if contact in parents or any(
                parent in downstream(contact, target) or contact in downstream(parent, target)
                for parent in parents
            ):
                continue
            support_constraints.setdefault(target, set()).add(contact)

    for target, parents in sorted(support_constraints.items()):
        if len(parents) < 2 or target in roots:
            continue
        # A supporter upstream of another supporter can be optimized first.
        # Independent supporters still need to be optimized with their dependent.
        dynamic_parents = parents - roots
        descendants = {
            parent: downstream(parent, target) for parent in dynamic_parents
        }
        upstream_parents = {
            parent
            for parent in dynamic_parents
            if any(
                other in descendants[parent] and parent not in descendants[other]
                for other in dynamic_parents - {parent}
            )
        }
        dynamic_members = {target} | (dynamic_parents - upstream_parents)
        if len(dynamic_members) < 2:
            continue
        members = sorted(dynamic_members)
        for member in members[1:]:
            disjoint.union(members[0], member)
        reason = f"multi-support: {target} depends on {sorted(parents)}"
        contacts = parents - parents_by_target[target]
        if contacts:
            reason += f" (including cross-branch contact with {sorted(contacts)})"
        for member in members:
            reasons_by_member[member].append(reason)

    relevant_touches = [
        edge
        for edge in scene_graph.relations
        if edge.relation == "touch"
        and edge.joint_optimization_candidate
        and edge.confidence >= touch_confidence_threshold
        and edge.source not in roots
        and edge.target not in roots
    ]
    relevant_touches.sort(key=lambda edge: (-edge.confidence, edge.source, edge.target))
    touch_pairs = {
        frozenset((edge.source, edge.target)): edge.confidence
        for edge in relevant_touches
    }

    for edge in relevant_touches:
        left_group = disjoint.members(edge.source)
        right_group = disjoint.members(edge.target)
        if left_group == right_group:
            continue
        merged = left_group | right_group
        if len(merged) > max_joint_size:
            continue
        cross_total = len(left_group) * len(right_group)
        cross_touch_count = sum(
            frozenset((left, right)) in touch_pairs
            for left in left_group
            for right in right_group
        )
        if cross_touch_count / cross_total < min_cross_touch_density:
            continue
        disjoint.union(edge.source, edge.target)
        reason = (
            f"relevant touch: {edge.source} -- {edge.target} "
            f"(confidence={edge.confidence:.3f})"
        )
        for member in merged:
            reasons_by_member[member].append(reason)

    groups: dict[str, set[str]] = defaultdict(set)
    for obj in objects:
        groups[disjoint.find(obj)].add(obj)

    joint_nodes: list[JointNode] = []
    for members in sorted(groups.values(), key=lambda group: sorted(group)):
        if len(members) < 2:
            continue
        ordered_members = sorted(members)
        reasons = sorted(
            {reason for member in members for reason in reasons_by_member[member]}
        )
        joint_nodes.append(
            JointNode(
                id="joint:" + "+".join(ordered_members),
                members=ordered_members,
                reasons=reasons,
            )
        )
    return joint_nodes


def contract_graph(
    scene_graph: PhysicalSceneGraph,
    joint_nodes: list[JointNode],
) -> ContractedGraph:
    """Contract joint groups while preserving internal and external constraints."""
    node_to_unit: dict[str, str] = {}
    joint_by_id = {joint.id: joint for joint in joint_nodes}
    for joint in joint_nodes:
        for member in joint.members:
            if member in node_to_unit:
                raise ValueError(f"Overlapping joint nodes contain {member!r}")
            node_to_unit[member] = joint.id

    all_nodes = list(scene_graph.root_nodes) + list(scene_graph.objects)
    for node in all_nodes:
        node_to_unit.setdefault(node, node)

    contracted_nodes: dict[str, ContractedNode] = {}
    for unit_id in sorted(set(node_to_unit.values())):
        if unit_id in joint_by_id:
            members = joint_by_id[unit_id].members
            is_joint = True
        else:
            members = [unit_id]
            is_joint = False
        contracted_nodes[unit_id] = ContractedNode(
            id=unit_id,
            members=members,
            is_joint=is_joint,
            is_root=all(member in scene_graph.root_nodes for member in members),
        )

    contracted_relations: list[ContractedRelation] = []
    for edge in scene_graph.relations:
        source_unit = node_to_unit[edge.source]
        target_unit = node_to_unit[edge.target]
        if source_unit == target_unit:
            contracted_nodes[source_unit].internal_relations.append(edge)
            continue
        contracted_relations.append(
            ContractedRelation(
                source=source_unit,
                target=target_unit,
                relation=edge.relation,
                directed=edge.directed,
                confidence=edge.confidence,
                original_source=edge.source,
                original_target=edge.target,
                joint_optimization_candidate=edge.joint_optimization_candidate,
            )
        )

    return ContractedGraph(
        nodes=list(contracted_nodes.values()),
        root_nodes=sorted({node_to_unit[root] for root in scene_graph.root_nodes}),
        relations=contracted_relations,
    )


def compute_physics_optimization_order(
    contracted_graph: ContractedGraph,
) -> OptimizationPlan:
    """Find the minimum-confidence-violation ordering over contracted units."""
    nodes_by_id = {node.id: node for node in contracted_graph.nodes}
    root_nodes = set(contracted_graph.root_nodes)
    ordered_units = sorted(set(nodes_by_id) - root_nodes)
    if len(ordered_units) > 20:
        raise ValueError("Exact confidence-weighted ordering is limited to 20 units")

    predecessors: dict[str, set[str]] = defaultdict(set)
    for edge in contracted_graph.relations:
        if edge.directed:
            predecessors[edge.target].add(edge.source)
        else:
            predecessors[edge.source].add(edge.target)
            predecessors[edge.target].add(edge.source)

    index = {unit: idx for idx, unit in enumerate(ordered_units)}
    full_mask = (1 << len(ordered_units)) - 1
    best_cost = [math.inf] * (full_mask + 1)
    best_sequence: list[tuple[str, ...] | None] = [None] * (full_mask + 1)
    best_cost[0] = 0.0
    best_sequence[0] = ()

    def available_nodes(mask: int) -> set[str]:
        return root_nodes | {
            unit for unit, bit in index.items() if mask & (1 << bit)
        }

    for mask in range(full_mask + 1):
        sequence = best_sequence[mask]
        if sequence is None:
            continue
        available = available_nodes(mask)
        for unit in ordered_units:
            bit = 1 << index[unit]
            if mask & bit:
                continue
            if not (predecessors[unit] & available):
                continue
            transition_cost = sum(
                edge.confidence
                for edge in contracted_graph.relations
                if edge.directed
                and edge.source == unit
                and edge.target in available
            )
            next_mask = mask | bit
            next_cost = best_cost[mask] + transition_cost
            next_sequence = sequence + (unit,)
            current_sequence = best_sequence[next_mask]
            if next_cost < best_cost[next_mask] - 1e-12 or (
                abs(next_cost - best_cost[next_mask]) <= 1e-12
                and (current_sequence is None or next_sequence < current_sequence)
            ):
                best_cost[next_mask] = next_cost
                best_sequence[next_mask] = next_sequence

    final_sequence = best_sequence[full_mask]
    if final_sequence is None:
        unreachable = [
            unit
            for unit in ordered_units
            if not predecessors[unit]
        ]
        raise ValueError(
            "No root-connected optimization ordering exists. "
            f"Units without predecessors: {unreachable}"
        )

    position = {unit: idx for idx, unit in enumerate(final_sequence)}
    position.update({root: -1 for root in root_nodes})
    conflicts: list[OrderingConflict] = []
    for edge in contracted_graph.relations:
        if edge.directed and position[edge.source] > position[edge.target]:
            conflicts.append(
                OrderingConflict(
                    source=edge.source,
                    target=edge.target,
                    relation=edge.relation,
                    confidence=edge.confidence,
                    original_source=edge.original_source,
                    original_target=edge.original_target,
                )
            )

    steps: list[OptimizationStep] = []
    for unit in final_sequence:
        earlier = {
            candidate
            for candidate, candidate_position in position.items()
            if candidate_position < position[unit]
        }
        conditioned_on: set[str] = set()
        for edge in contracted_graph.relations:
            if edge.directed and edge.target == unit and edge.source in earlier:
                conditioned_on.add(edge.source)
            elif not edge.directed:
                if edge.source == unit and edge.target in earlier:
                    conditioned_on.add(edge.target)
                elif edge.target == unit and edge.source in earlier:
                    conditioned_on.add(edge.source)
        node = nodes_by_id[unit]
        steps.append(
            OptimizationStep(
                unit=node.members,
                conditioned_on=sorted(conditioned_on),
                internal_constraints=node.internal_relations,
            )
        )

    return OptimizationPlan(
        optimization_order=[nodes_by_id[unit].members for unit in final_sequence],
        steps=steps,
        ordering_conflicts=conflicts,
        total_violation_cost=best_cost[full_mask],
    )

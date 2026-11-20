from __future__ import annotations

from copy import deepcopy
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, model_validator


DirectedRelation = Literal["stack", "lean", "contain", "hanging"]
RelationType = Literal["stack", "lean", "contain", "hanging", "touch"]
CouplingStrength = Literal["none", "weak", "strong"]


def normalize_root_directions(
    payload: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Canonicalize fixed-root edges without changing inferred relations."""
    normalized = deepcopy(payload)
    root_nodes = set(normalized.get("root_nodes", []))
    corrections: list[dict[str, str]] = []
    for edge in normalized.get("relations", []):
        if (
            edge.get("directed") is True
            and edge.get("target") in root_nodes
            and edge.get("source") not in root_nodes
        ):
            old_source, old_target = edge["source"], edge["target"]
            edge["source"], edge["target"] = old_target, old_source
            corrections.append(
                {
                    "type": "reverse_edge_into_fixed_root",
                    "before": f"{old_source} -> {old_target}",
                    "after": f"{old_target} -> {old_source}",
                }
            )
    return normalized, corrections


class InventoryObject(BaseModel):
    id: str
    description: str
    instance_rgb_color: list[
        Annotated[int, Field(ge=0, le=255)]
    ] = Field(min_length=3, max_length=3)
    visible_in_views: list[int] = Field(default_factory=list)
    cross_view_identity_confidence: float = Field(ge=0.0, le=1.0)


class ObjectInventory(BaseModel):
    objects: list[InventoryObject]


class PhysicalRelation(BaseModel):
    source: str
    target: str
    relation: RelationType
    directed: bool
    confidence: float = Field(ge=0.0, le=1.0)
    evidence_views: list[int] = Field(default_factory=list)
    reason: str
    joint_optimization_candidate: bool = False
    coupling_strength: CouplingStrength = "none"

    @model_validator(mode="after")
    def validate_direction(self) -> "PhysicalRelation":
        if self.source == self.target:
            raise ValueError("A physical relation cannot be a self-edge")
        expected_directed = self.relation != "touch"
        if self.directed != expected_directed:
            raise ValueError(
                f"{self.relation!r} requires directed={expected_directed}"
            )
        if self.relation != "touch" and self.joint_optimization_candidate:
            raise ValueError(
                "Only touch edges may be marked as joint optimization candidates"
            )
        return self


class PhysicalSceneGraph(BaseModel):
    schema_version: str = "1.0"
    scene_id: str
    objects: list[str]
    root_nodes: list[str] = Field(default_factory=lambda: ["Plane"])
    relations: list[PhysicalRelation]

    @model_validator(mode="after")
    def validate_graph(self) -> "PhysicalSceneGraph":
        if len(self.objects) != len(set(self.objects)):
            raise ValueError("Object ids must be unique")
        valid_nodes = set(self.objects) | set(self.root_nodes)
        seen: set[tuple[str, str, str]] = set()
        for edge in self.relations:
            if edge.source not in valid_nodes or edge.target not in valid_nodes:
                raise ValueError(
                    f"Unknown edge endpoint: {edge.source!r} -> {edge.target!r}"
                )
            if edge.directed and edge.target in self.root_nodes:
                raise ValueError("Root nodes cannot be physical dependents")
            if edge.relation == "touch":
                pair = tuple(sorted((edge.source, edge.target)))
                key = (pair[0], pair[1], edge.relation)
            else:
                key = (edge.source, edge.target, edge.relation)
            if key in seen:
                raise ValueError(f"Duplicate physical relation: {key}")
            seen.add(key)
        return self


class JointNode(BaseModel):
    id: str
    members: list[str]
    reasons: list[str]


class ContractedNode(BaseModel):
    id: str
    members: list[str]
    is_joint: bool
    is_root: bool = False
    internal_relations: list[PhysicalRelation] = Field(default_factory=list)


class ContractedRelation(BaseModel):
    source: str
    target: str
    relation: RelationType
    directed: bool
    confidence: float = Field(ge=0.0, le=1.0)
    original_source: str
    original_target: str
    joint_optimization_candidate: bool = False


class ContractedGraph(BaseModel):
    nodes: list[ContractedNode]
    root_nodes: list[str]
    relations: list[ContractedRelation]


class OptimizationStep(BaseModel):
    unit: list[str]
    conditioned_on: list[str]
    internal_constraints: list[PhysicalRelation]


class OrderingConflict(BaseModel):
    source: str
    target: str
    relation: RelationType
    confidence: float
    original_source: str
    original_target: str


class OptimizationPlan(BaseModel):
    optimization_order: list[list[str]]
    steps: list[OptimizationStep]
    ordering_conflicts: list[OrderingConflict]
    total_violation_cost: float

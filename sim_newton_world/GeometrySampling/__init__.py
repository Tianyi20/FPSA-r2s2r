"""Scene-graph-guided geometry randomization and physics filtering."""

from .catalog import (
    FPSAGeometryCatalog,
    GeometryCatalog,
    GeometrySampleRef,
    LoadedGeometrySample,
)
from .feedback import (
    EmptyPositiveSeedPool,
    PositiveSeedPool,
    SeededPhysicsFeedbackEmitter,
)
from .contact_cache import SourceContactCache, SourceContactEntry
from .config import DatasetVisualizationConfig
from .models import BranchLineage, StageGeometryCandidate
from .scheduler import (
    AdaptiveCoverageScheduler,
    GeometryAwareDeduplicator,
    farthest_point_order,
    pack_geometry_epochs,
)
from .visualization import GeometryVisualizationManager

__all__ = [
    "FPSAGeometryCatalog",
    "GeometryCatalog",
    "GeometrySampleRef",
    "LoadedGeometrySample",
    "BranchLineage",
    "StageGeometryCandidate",
    "EmptyPositiveSeedPool",
    "PositiveSeedPool",
    "SeededPhysicsFeedbackEmitter",
    "SourceContactCache",
    "SourceContactEntry",
    "DatasetVisualizationConfig",
    "AdaptiveCoverageScheduler",
    "GeometryAwareDeduplicator",
    "farthest_point_order",
    "pack_geometry_epochs",
    "GeometryVisualizationManager",
]

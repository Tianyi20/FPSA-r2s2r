"""Viewer helpers for very large batched Newton models."""

from __future__ import annotations

import newton


class LimitedWorldViewerGL(newton.viewer.ViewerGL):
    """Upload only a subset of worlds while simulating the complete model.

    Newton's public ``set_visible_worlds`` API runs after ``set_model``. For a
    1k-world model that is too late: ViewerGL has already uploaded every visual
    mesh and can exhaust GPU memory. ``ViewerBase.set_model`` dispatches to
    ``_populate_shapes``, so applying the mask here keeps ViewerGL's remaining
    initialization path unchanged.
    """

    def __init__(self, *args, visible_world_limit=16, **kwargs):
        self.visible_world_limit = (
            None if visible_world_limit is None else max(1, int(visible_world_limit))
        )
        super().__init__(*args, **kwargs)

    def _populate_shapes(self):
        if (
            self.model is not None
            and self.visible_world_limit is not None
            and self.model.world_count > self.visible_world_limit
            and self._visible_worlds is None
        ):
            self._visible_worlds = set(range(self.visible_world_limit))
            self._build_visible_worlds_mask()
        return super()._populate_shapes()

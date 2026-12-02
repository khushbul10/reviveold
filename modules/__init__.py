"""ReviveOld image-processing modules (classical DIP only - no ML)."""

from .restoration_pipeline import RestorationConfig, restore_image

__all__ = ["RestorationConfig", "restore_image"]

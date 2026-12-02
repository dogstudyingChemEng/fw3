"""Level-0 independent-scene LoRA prototype.

The package deliberately keeps scene routing and output schemas outside the
model prompt.  A raw input is routed with frozen encoder representations, and
the selected scene's LoRA adapter is applied before an external schema parser
formats the result.
"""

from .schema import SceneSchema, SchemaRegistry
from .data import Example, Entity, load_examples
from .model import IndependentSceneModel
from .router import PromptFreeRouter

__all__ = [
    "SceneSchema",
    "SchemaRegistry",
    "Example",
    "Entity",
    "load_examples",
    "IndependentSceneModel",
    "PromptFreeRouter",
]

"""Camera showing the module's own MuJoCo scene, so judges can watch on the CONTROL tab.
Attributes: {"camera": "overview_cam", "width": 1280, "height": 720}  (falls back to the free camera)."""

import io
import os
import sys
from typing import Any, ClassVar, Dict, List, Mapping, Optional, Sequence, Tuple

from PIL import Image
from typing_extensions import Self
from viam.components.camera import Camera
from viam.media.video import CameraMimeType, NamedImage
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import ResourceName, ResponseMetadata
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.utils import struct_to_dict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from rover.sim.env import SIM  # noqa: E402


class SceneCam(Camera, EasyResource):
    MODEL: ClassVar[Model] = Model(ModelFamily("hackathons", "gravity-swap"), "scene-cam")

    @classmethod
    def new(cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> Self:
        r = super().new(config, dependencies)
        r.reconfigure(config, dependencies)
        return r

    @classmethod
    def validate_config(cls, config: ComponentConfig) -> Tuple[Sequence[str], Sequence[str]]:
        return [], []

    def reconfigure(self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> None:
        a = struct_to_dict(config.attributes)
        self.cam = a.get("camera", "overview_cam")
        self.w, self.h = int(a.get("width", 1280)), int(a.get("height", 720))

    def _jpeg(self) -> bytes:
        if SIM.model is None:
            SIM.reset(physics="space")
        buf = io.BytesIO()
        Image.fromarray(SIM.render(self.cam, self.w, self.h)).save(buf, format="JPEG", quality=80)
        return buf.getvalue()

    async def get_images(self, *, filter_source_names: Optional[Sequence[str]] = None,
                         extra: Optional[Dict[str, Any]] = None, timeout: Optional[float] = None, **kwargs):
        return [NamedImage("scene", self._jpeg(), CameraMimeType.JPEG)], ResponseMetadata()

    async def get_point_cloud(self, *, extra: Optional[Dict[str, Any]] = None, timeout: Optional[float] = None, **kwargs):
        raise NotImplementedError("scene-cam has no point cloud")

    async def get_properties(self, *, timeout: Optional[float] = None, **kwargs) -> Camera.Properties:
        return Camera.Properties(supports_pcd=False, mime_types=[CameraMimeType.JPEG])

    async def get_geometries(self, *, extra=None, timeout=None) -> List:
        return []

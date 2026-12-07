"""ModernGL 3D real-time preview widget embedded in PySide6."""

from __future__ import annotations

import math

import moderngl
import numpy as np
from PIL import Image
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QWheelEvent
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from slskin_core.creator import BrushToolType, SurfacePoint3D
from slskin_core.mask_engine import select_3d_triangles_in_radius
from slskin_core.raycast import ray_mesh_intersect, unproject_screen_ray
from slskin_core.test_assets import generate_test_avatar_mesh, generate_test_uv_texture


def _validate_domain_face_ranges(
    ranges: dict[str, tuple[int, int]] | None, face_count: int
) -> dict[str, tuple[int, int]]:
    """Validate per-domain triangle ranges before converting them to GL index offsets."""
    validated: dict[str, tuple[int, int]] = {}
    for domain, bounds in (ranges or {}).items():
        if len(bounds) != 2:
            raise ValueError(f"Invalid face range for {domain}: expected (start, end)")
        start, end = (int(bounds[0]), int(bounds[1]))
        if start < 0 or end <= start or end > face_count:
            raise ValueError(
                f"Invalid face range for {domain}: ({start}, {end}) outside {face_count} faces"
            )
        validated[str(domain)] = (start, end)
    ordered = sorted(validated.items(), key=lambda item: item[1][0])
    for (previous_domain, (_, previous_end)), (domain, (start, _)) in zip(
        ordered, ordered[1:]
    ):
        if start < previous_end:
            raise ValueError(
                f"Overlapping SL domain face ranges: {previous_domain} and {domain}"
            )
    return validated

_VERTEX_SHADER = """
#version 330
in vec3 in_position;
in vec3 in_normal;
in vec2 in_uv;
uniform mat4 u_mvp;
uniform float u_jaw_scale;
uniform float u_nose_proj;
out vec3 v_normal;
out vec2 v_uv;
void main() {
    vec3 pos = in_position;
    if (pos.y < -0.15) {
        pos.x *= u_jaw_scale;
    }
    if (pos.z > 0.55 && abs(pos.x) < 0.25 && abs(pos.y) < 0.25) {
        pos.z += u_nose_proj;
    }
    gl_Position = u_mvp * vec4(pos, 1.0);
    v_normal = in_normal;
    v_uv = in_uv;
}
"""

_FRAGMENT_SHADER = """
#version 330
in vec3 v_normal;
in vec2 v_uv;
uniform sampler2D u_tex;
uniform float u_region_highlight;
out vec4 f_color;
void main() {
    vec3 light_dir = normalize(vec3(0.4, 0.7, 1.0));
    float diff = max(dot(normalize(v_normal), light_dir), 0.24);
    vec3 tex_color = texture(u_tex, v_uv).rgb;
    vec3 shaded = tex_color * (0.35 + 0.65 * diff);
    shaded += vec3(0.06, 0.08, 0.12) * u_region_highlight;
    f_color = vec4(shaded, 1.0);
}
"""


def _perspective(fov_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fov_deg) / 2.0)
    m = np.zeros((4, 4), dtype="f4")
    m[0, 0] = f / max(aspect, 1e-4)
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def _view_matrix(
    yaw_deg: float, pitch_deg: float, distance: float, pan_x: float, pan_y: float
) -> np.ndarray:
    cy, sy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    cp, sp = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))

    ry = np.array(
        [[cy, 0.0, sy, 0.0], [0.0, 1.0, 0.0, 0.0], [-sy, 0.0, cy, 0.0], [0.0, 0.0, 0.0, 1.0]],
        dtype="f4",
    )
    rx = np.array(
        [[1.0, 0.0, 0.0, 0.0], [0.0, cp, -sp, 0.0], [0.0, sp, cp, 0.0], [0.0, 0.0, 0.0, 1.0]],
        dtype="f4",
    )
    trans = np.eye(4, dtype="f4")
    trans[0, 3] = pan_x
    trans[1, 3] = pan_y
    trans[2, 3] = -distance
    return trans @ rx @ ry


class Viewport3D(QOpenGLWidget):
    """Real-time ModernGL 3D preview widget with rotate/zoom/pan and 3D raycast painting."""

    surface_picked = Signal(object)
    stroke_started_3d = Signal(object)
    stroke_moved_3d = Signal(object)
    stroke_ended_3d = Signal()
    surface_selected_3d = Signal(list)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._ctx: moderngl.Context | None = None
        self._prog: moderngl.Program | None = None
        self._vao: moderngl.VertexArray | None = None
        self._vbo: moderngl.Buffer | None = None
        self._ibo: moderngl.Buffer | None = None
        self._tex: moderngl.Texture | None = None
        self._domain_textures: dict[str, moderngl.Texture] = {}
        self._pending_domain_images: dict[str, Image.Image] = {}
        self._domain_face_ranges: dict[str, tuple[int, int]] = {}
        self._pending_image: Image.Image = generate_test_uv_texture(size=256)
        self._mesh_vertices, self._mesh_indices = generate_test_avatar_mesh()

        self._yaw = 0.0
        self._pitch = 6.0
        self._distance = 3.3
        self._pan_x = 0.0
        self._pan_y = 0.0
        self._last_pos = None
        self._drag_mode: str | None = None

        self._jaw_scale = 1.0
        self._nose_proj = 0.0
        self._selected_region = "head"
        self._active_paint_tool: BrushToolType | None = None
        self._selection_mode_3d = False
        self._selected_faces_3d: set[int] = set()
        self.mesh_loaded = False
        self._gl_error: str | None = None

    @property
    def selected_region(self) -> str:
        return self._selected_region

    def set_selected_region(self, region: str) -> None:
        self._selected_region = region
        self.update()

    def set_paint_tool(self, tool: BrushToolType | None) -> None:
        """Reserved hook for M2+ 3D surface painting."""
        self._active_paint_tool = tool

    def set_selection_mode_3d(self, enabled: bool) -> None:
        self._selection_mode_3d = enabled
        if not enabled:
            self._selected_faces_3d.clear()

    def set_texture_image(self, image: Image.Image) -> None:
        self._pending_image = image.convert("RGBA")
        if self._ctx is not None:
            self.makeCurrent()
            self._upload_texture(self._pending_image)
            self.doneCurrent()
        self.update()

    def set_domain_textures(self, textures: dict[str, Image.Image]) -> None:
        """Upload independent 3D textures per SL domain ('head', 'upper_body', 'lower_body')."""
        self._pending_domain_images = {k: v.convert("RGBA") for k, v in textures.items()}
        if self._ctx is not None:
            self.makeCurrent()
            for dom, img in self._pending_domain_images.items():
                old = self._domain_textures.get(dom)
                if old is not None:
                    old.release()
                rgba = img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                tex = self._ctx.texture(rgba.size, 4, rgba.tobytes())
                tex.build_mipmaps()
                self._domain_textures[dom] = tex
            self.doneCurrent()
        self.update()

    def set_appearance_preview(
        self,
        *,
        jaw_width: float = 0.0,
        nose_bridge_height: float = 0.0,
        skin_color: tuple[float, float, float] | None = None,
    ) -> None:
        self._jaw_scale = 1.0 + jaw_width * 0.2
        self._nose_proj = nose_bridge_height * 0.12
        self.update()

    def _upload_texture(self, image: Image.Image) -> None:
        if self._ctx is None:
            return
        if self._tex is not None:
            self._tex.release()
        rgba = image.convert("RGBA").transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        self._tex = self._ctx.texture(rgba.size, 4, rgba.tobytes())
        self._tex.build_mipmaps()

    def initializeGL(self) -> None:
        try:
            self._ctx = moderngl.create_context()
            self._prog = self._ctx.program(
                vertex_shader=_VERTEX_SHADER,
                fragment_shader=_FRAGMENT_SHADER,
            )
            self._upload_mesh_buffers()
            self._upload_texture(self._pending_image)
            if self._pending_domain_images:
                for dom, img in self._pending_domain_images.items():
                    rgba = img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                    tex = self._ctx.texture(rgba.size, 4, rgba.tobytes())
                    tex.build_mipmaps()
                    self._domain_textures[dom] = tex
            self.mesh_loaded = True
            self._gl_error = None
        except Exception as exc:
            # Keep the desktop workspaces usable in remote/headless sessions.
            # CPU mesh/UV tools and texture editing remain available without GL.
            self._ctx = None
            self._prog = None
            self._vao = None
            self._gl_error = str(exc)
            self.mesh_loaded = bool(len(self._mesh_indices))
            self.update()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if self._ctx is None and self._gl_error:
            painter = QPainter(self)
            painter.fillRect(self.rect(), QColor("#1c2028"))
            painter.setPen(QColor("#c8cdd5"))
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                "3D 预览暂不可用（当前环境没有可用的 OpenGL 上下文）\n"
                "UV 编辑、照片转换和贴图导出仍可正常使用。",
            )
            painter.end()

    def _upload_mesh_buffers(self) -> None:
        if self._ctx is None or self._prog is None:
            return
        if self._vao is not None:
            self._vao.release()
            self._vao = None
        if self._vbo is not None:
            self._vbo.release()
            self._vbo = None
        if self._ibo is not None:
            self._ibo.release()
            self._ibo = None
        self._vbo = self._ctx.buffer(self._mesh_vertices.tobytes())
        self._ibo = self._ctx.buffer(self._mesh_indices.tobytes())
        self._vao = self._ctx.vertex_array(
            self._prog,
            [(self._vbo, "3f 3f 2f", "in_position", "in_normal", "in_uv")],
            index_buffer=self._ibo,
        )

    def set_mesh_geometry(
        self,
        positions: np.ndarray,
        normals: np.ndarray,
        uvs: np.ndarray,
        faces: np.ndarray,
        domain_face_ranges: dict[str, tuple[int, int]] | None = None,
    ) -> None:
        """Update real 3D mesh vertices/normals/UVs (from SL Mesh import or MorphEngine)."""
        positions = np.asarray(positions, dtype=np.float32)
        normals = np.asarray(normals, dtype=np.float32)
        uvs = np.asarray(uvs, dtype=np.float32)
        faces = np.asarray(faces, dtype=np.int32)
        if positions.ndim != 2 or positions.shape[1] != 3:
            raise ValueError("Mesh positions must have shape (N, 3)")
        if normals.shape != positions.shape:
            raise ValueError("Mesh normals must match the positions shape")
        if uvs.ndim != 2 or uvs.shape != (len(positions), 2):
            raise ValueError("Mesh UVs must have shape (N, 2)")
        if faces.ndim != 2 or faces.shape[1] != 3:
            raise ValueError("Mesh faces must have shape (F, 3)")
        if faces.size and (int(faces.min()) < 0 or int(faces.max()) >= len(positions)):
            raise ValueError("Mesh faces contain an out-of-range vertex index")
        self._mesh_vertices = np.hstack([positions, normals, uvs]).astype(np.float32)
        self._mesh_indices = faces.reshape(-1).astype(np.int32)
        self._domain_face_ranges = _validate_domain_face_ranges(
            domain_face_ranges, len(faces)
        )
        if self._ctx is not None:
            self.makeCurrent()
            self._upload_mesh_buffers()
            self.doneCurrent()
        self.update()

    def paintGL(self) -> None:
        if self._ctx is None or self._prog is None or self._vao is None:
            return
        fbo = self._ctx.detect_framebuffer()
        fbo.use()
        dpr = self.devicePixelRatioF()
        w_px = max(int(self.width() * dpr), 1)
        h_px = max(int(self.height() * dpr), 1)
        self._ctx.viewport = (0, 0, w_px, h_px)
        self._ctx.enable(moderngl.DEPTH_TEST)
        fbo.clear(0.11, 0.12, 0.15, 1.0)

        w = max(self.width(), 1)
        h = max(self.height(), 1)
        proj = _perspective(45.0, w / h, 0.1, 50.0)
        view = _view_matrix(self._yaw, self._pitch, self._distance, self._pan_x, self._pan_y)
        mvp = (proj @ view).T.astype("f4")

        self._prog["u_mvp"].write(mvp.tobytes())
        self._prog["u_jaw_scale"].value = self._jaw_scale
        self._prog["u_nose_proj"].value = self._nose_proj
        self._prog["u_region_highlight"].value = 1.0 if self._selected_region == "body" else 0.0
        if self._domain_face_ranges and self._domain_textures:
            for dom, (f_start, f_end) in self._domain_face_ranges.items():
                tex = self._domain_textures.get(dom) or self._tex
                if tex is not None:
                    tex.use(location=0)
                    self._prog["u_tex"].value = 0
                self._vao.render(
                    moderngl.TRIANGLES,
                    vertices=(f_end - f_start) * 3,
                    first=f_start * 3,
                )
        else:
            if self._tex is not None:
                self._tex.use(location=0)
                self._prog["u_tex"].value = 0
            self._vao.render(moderngl.TRIANGLES)

    def current_mvp(self) -> np.ndarray:
        w = max(self.width(), 1)
        h = max(self.height(), 1)
        proj = _perspective(45.0, w / h, 0.1, 50.0)
        view = _view_matrix(self._yaw, self._pitch, self._distance, self._pan_x, self._pan_y)
        return (proj @ view).astype("f4")

    def surface_pick_uv(self, x: float, y: float) -> SurfacePoint3D | None:
        """Raycast screen (x, y) against mesh triangles and interpolate UV."""
        ray_origin, ray_dir = unproject_screen_ray(
            x, y, max(self.width(), 1), max(self.height(), 1), self.current_mvp()
        )
        return ray_mesh_intersect(ray_origin, ray_dir, self._mesh_vertices, self._mesh_indices)

    def select_3d_at(self, x: float, y: float, radius: float = 0.22) -> list[int]:
        """Select 3D mesh triangles around screen (x, y) and emit face indices."""
        hit = self.surface_pick_uv(x, y)
        if hit is None:
            return []
        faces = select_3d_triangles_in_radius(
            (hit.x, hit.y, hit.z), radius, self._mesh_vertices, self._mesh_indices
        )
        self._selected_faces_3d.update(faces)
        return sorted(self._selected_faces_3d)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self._last_pos = event.position()
        if event.button() == Qt.MouseButton.LeftButton:
            if self._selection_mode_3d and not (
                event.modifiers() & Qt.KeyboardModifier.AltModifier
            ):
                self._selected_faces_3d.clear()
                faces = self.select_3d_at(event.position().x(), event.position().y())
                if faces:
                    self._drag_mode = "select3d"
                    self.surface_selected_3d.emit(faces)
                    return
            if self._active_paint_tool is not None and not (
                event.modifiers() & Qt.KeyboardModifier.AltModifier
            ):
                hit = self.surface_pick_uv(event.position().x(), event.position().y())
                if hit is not None:
                    self._drag_mode = "paint3d"
                    self.surface_picked.emit(hit)
                    self.stroke_started_3d.emit(hit)
                    return
            self._drag_mode = "rotate"
        elif event.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            self._drag_mode = "pan"

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_mode == "select3d" and (event.buttons() & Qt.MouseButton.LeftButton):
            faces = self.select_3d_at(event.position().x(), event.position().y())
            if faces:
                self.surface_selected_3d.emit(faces)
            return
        if self._drag_mode == "paint3d" and (event.buttons() & Qt.MouseButton.LeftButton):
            hit = self.surface_pick_uv(event.position().x(), event.position().y())
            if hit is not None:
                self.stroke_moved_3d.emit(hit)
            return
        if self._last_pos is None:
            return
        delta = event.position() - self._last_pos
        if self._drag_mode == "rotate" and (event.buttons() & Qt.MouseButton.LeftButton):
            self._yaw += delta.x() * 0.5
            self._pitch = max(-80.0, min(80.0, self._pitch + delta.y() * 0.5))
        elif self._drag_mode == "pan":
            self._pan_x += delta.x() * 0.005
            self._pan_y -= delta.y() * 0.005
        self._last_pos = event.position()
        self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._drag_mode == "paint3d":
            self.stroke_ended_3d.emit()
        self._drag_mode = None

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y() / 120.0
        self._distance = max(1.4, min(6.0, self._distance - delta * 0.2))
        self.update()

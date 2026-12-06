"""Read-only parser for Linden Lab avatar appearance parameters.

This module extracts parameter metadata and typed effects from avatar_lad.xml.
It deliberately does not apply bone transforms or mutate mesh geometry.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class BoneParameterEffect:
    bone_name: str
    scale: tuple[float, float, float] | None = None
    offset: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class VolumeMorphEffect:
    name: str
    scale: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class AvatarParameter:
    parameter_id: int
    name: str
    label: str | None
    wearable: str | None
    edit_group: str | None
    minimum: float | None
    maximum: float | None
    default: float | None
    bone_effects: tuple[BoneParameterEffect, ...] = ()
    volume_morphs: tuple[VolumeMorphEffect, ...] = ()

    @property
    def is_face_parameter(self) -> bool:
        """Whether this parameter is suitable for a face-shape control catalogue."""
        return self.wearable == "shape" or any(
            effect.bone_name.startswith("mFace") for effect in self.bone_effects
        )


@dataclass(frozen=True)
class AvatarDefinition:
    parameters: tuple[AvatarParameter, ...]

    @property
    def face_shape_parameters(self) -> tuple[AvatarParameter, ...]:
        return tuple(parameter for parameter in self.parameters if parameter.is_face_parameter)

    def by_name(self) -> dict[str, AvatarParameter]:
        return {parameter.name: parameter for parameter in self.parameters}


def _parse_vector(
    value: str | None, *, field: str, parameter_name: str
) -> tuple[float, float, float] | None:
    if value is None:
        return None
    try:
        parts = tuple(float(part) for part in value.split())
    except ValueError as exc:
        raise ValueError(
            f"Invalid {field} vector for avatar parameter {parameter_name!r}."
        ) from exc
    if len(parts) != 3:
        raise ValueError(
            f"{field} for avatar parameter {parameter_name!r} must have 3 values."
        )
    return parts  # type: ignore[return-value]


def _optional_float(element: ET.Element, attribute: str, name: str) -> float | None:
    raw = element.attrib.get(attribute)
    if raw is None:
        return None
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid {attribute} for avatar parameter {name!r}: {raw!r}") from exc


def parse_avatar_definition(path: str | Path) -> AvatarDefinition:
    """Parse avatar_lad.xml without applying any appearance changes."""
    source = Path(path)
    try:
        root = ET.parse(source).getroot()
    except ET.ParseError as exc:
        raise ValueError(f"Invalid avatar definition XML: {exc}") from exc

    if root.tag != "linden_avatar":
        raise ValueError(f"Unsupported avatar definition root element: {root.tag!r}")

    parameters: list[AvatarParameter] = []
    seen_ids: set[int] = set()
    seen_names: set[str] = set()

    for element in root.findall(".//param"):
        raw_id = element.attrib.get("id")
        name = element.attrib.get("name")
        if raw_id is None or not name:
            continue
        try:
            parameter_id = int(raw_id)
        except ValueError as exc:
            raise ValueError(f"Invalid parameter id for {name!r}: {raw_id!r}") from exc
        if parameter_id in seen_ids:
            raise ValueError(f"Duplicate avatar parameter id: {parameter_id}")
        if name in seen_names:
            raise ValueError(f"Duplicate avatar parameter name: {name}")
        seen_ids.add(parameter_id)
        seen_names.add(name)

        minimum = _optional_float(element, "value_min", name)
        maximum = _optional_float(element, "value_max", name)
        default = _optional_float(element, "value_default", name)
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(f"Invalid value range for avatar parameter {name!r}.")
        if default is not None and (
            (minimum is not None and default < minimum)
            or (maximum is not None and default > maximum)
        ):
            raise ValueError(f"Default value is outside the range for avatar parameter {name!r}.")

        bone_effects = tuple(
            BoneParameterEffect(
                bone_name=bone.attrib["name"],
                scale=_parse_vector(
                    bone.attrib.get("scale"), field="scale", parameter_name=name
                ),
                offset=_parse_vector(
                    bone.attrib.get("offset"), field="offset", parameter_name=name
                ),
            )
            for bone in element.findall("./param_skeleton/bone")
            if bone.attrib.get("name")
        )
        volume_morphs = tuple(
            VolumeMorphEffect(
                name=morph.attrib["name"],
                scale=_parse_vector(
                    morph.attrib.get("scale"), field="volume morph scale", parameter_name=name
                ),
            )
            for morph in element.findall(".//volume_morph")
            if morph.attrib.get("name")
        )
        parameters.append(
            AvatarParameter(
                parameter_id=parameter_id,
                name=name,
                label=element.attrib.get("label"),
                wearable=element.attrib.get("wearable"),
                edit_group=element.attrib.get("edit_group"),
                minimum=minimum,
                maximum=maximum,
                default=default,
                bone_effects=bone_effects,
                volume_morphs=volume_morphs,
            )
        )

    return AvatarDefinition(parameters=tuple(parameters))

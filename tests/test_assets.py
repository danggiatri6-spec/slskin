"""Unit tests for unified asset data structures and history DAG."""

from slskin_core.assets import (
    EditDomain,
    EditOperation,
    EditOperationType,
    MaterialAsset,
    MeshAsset,
    SkinUVDomain,
    TextureResolution,
    create_default_appearance_state,
)
from slskin_core.history import HistoryDAG


def test_default_appearance_state_structure() -> None:
    state = create_default_appearance_state("Test Avatar")
    assert state.project_name == "Test Avatar"
    assert state.skin.resolution == TextureResolution.RES_1024
    assert len(state.skin.layers_for_domain(SkinUVDomain.HEAD)) == 1
    assert len(state.skin.layers_for_domain(SkinUVDomain.UPPER_BODY)) == 1
    assert len(state.skin.layers_for_domain(SkinUVDomain.LOWER_BODY)) == 1
    assert "nose_bridge_height" in state.morphs.targets
    assert isinstance(state.mesh, MeshAsset)
    assert isinstance(state.material, MaterialAsset)
    assert state.mesh.max_influences_per_vertex <= 4


def test_history_dag_undo_redo_and_comparison() -> None:
    initial = create_default_appearance_state()
    dag = HistoryDAG(initial)
    assert not dag.can_undo
    assert not dag.can_redo

    s1 = dag.current_state.model_copy(deep=True)
    s1.morphs.set_value("lip_thickness", 0.35)
    op = EditOperation(
        domain=EditDomain.MORPH_TARGET,
        op_type=EditOperationType.UPDATE_MORPH,
        target_regions=["lips"],
        parameters={"morph_name": "lip_thickness", "delta": 0.35},
    )
    rev1 = dag.commit(
        s1, summary="Thicker lips", operations=[op], source="cloud_ai", prompt="修改嘴唇厚度"
    )
    assert dag.can_undo
    assert dag.current_state.morphs.targets["lip_thickness"].value == 0.35

    before, after = dag.get_comparison_pair()
    assert before.revision_id == initial.revision_id
    assert after.revision_id == rev1.revision_id

    dag.undo()
    assert dag.current_state.morphs.targets["lip_thickness"].value == 0.0
    assert dag.can_redo

    dag.redo()
    assert dag.current_state.morphs.targets["lip_thickness"].value == 0.35

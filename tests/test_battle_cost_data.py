from kronos_train.battle_cost_data import _declared_output_size


def test_declared_output_size_prefers_schema_v2_output_size() -> None:
    assert _declared_output_size({"output_size": [192, 160], "scene_size": [1, 1]}) == [192, 160]


def test_declared_output_size_supports_legacy_scene_size() -> None:
    assert _declared_output_size({"scene_size": [192, 160]}) == [192, 160]

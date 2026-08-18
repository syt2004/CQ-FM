import numpy as np

from lerobot.envs.metaworld import LEROBOT_CORNER2_POSITION, MetaworldEnv


def test_official_camera_contract() -> None:
    np.testing.assert_allclose(LEROBOT_CORNER2_POSITION, [0.75, 0.075, 0.7])
    env = MetaworldEnv(task="metaworld-button-press-v3", camera_profile="lerobot")
    assert env.camera_profile == "lerobot"
    assert env.action_space.shape == (4,)


def test_unknown_camera_profile_is_rejected() -> None:
    try:
        MetaworldEnv(task="metaworld-button-press-v3", camera_profile="unknown")
    except ValueError as exc:
        assert "camera profile" in str(exc)
    else:
        raise AssertionError("invalid camera profile was accepted")

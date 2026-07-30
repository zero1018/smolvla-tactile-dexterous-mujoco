from dexvla_mujoco.training import format_command, smolvla_train_command


def test_train_command_uses_official_cli_shape():
    command = smolvla_train_command("user/dataset", steps=123, batch_size=4)
    rendered = format_command(command)
    assert rendered.startswith("lerobot-train ")
    assert "--dataset.repo_id=user/dataset" in rendered
    assert "--policy.path=lerobot/smolvla_base" in rendered
    assert "--steps=123" in rendered

import pytest

import src.trainers.ppo as ppo_mod


@pytest.mark.integration
def test_train_ppo_smoke(
    monkeypatch, tiny_cfg, discrete_env, dummy_logger, fixed_eval_payload, tmp_workdir, protocol_sampler
):
    monkeypatch.setattr(ppo_mod, "build_train_protocol_sampler", lambda _cfg: protocol_sampler)
    monkeypatch.setattr(ppo_mod, "evaluate_ppo", lambda *args, **kwargs: fixed_eval_payload)

    score = ppo_mod.train_ppo(tiny_cfg, discrete_env, dummy_logger, device="cpu", trial=None)

    assert score is None
    assert tiny_cfg.ppo.batch_size == 8
    assert tiny_cfg.ppo.minibatch_size == 8
    assert tiny_cfg.ppo.num_iterations == 1
    assert dummy_logger.episode_logs
    assert len(dummy_logger.evaluation_logs) == 2
    assert discrete_env.reset_calls[:2] == [
        ([100, 101], [True, True]),
        ([200, 201], [True, True]),
    ]
    assert (tmp_workdir / "runs" / tiny_cfg.study_id / f"exp_{tiny_cfg.exp_id}" / "trial_manual" / f"seed_{tiny_cfg.seed}" / "checkpoints").exists()

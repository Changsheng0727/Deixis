from __future__ import annotations

import inspect

import pytest

modal = pytest.importorskip("modal", reason="the Modal client is only needed for the Modal job wrapper")

from data import modal_job


def test_function_resources():
    spec = modal_job.run_data_job._spec_
    assert spec.cpu == 8.0
    assert spec.memory == 32 * 1024
    assert spec.ephemeral_disk == 512 * 1024
    assert modal_job.TIMEOUT_S == 24 * 60 * 60


def test_function_secret_and_entrypoint_arguments():
    spec = modal_job.run_data_job._spec_
    assert any("deixis-hf" in repr(secret) for secret in spec.secrets)
    parameters = inspect.signature(modal_job.main.info.raw_f).parameters
    assert set(parameters) == {"repo_id", "only", "limit", "candidate_limit", "max_records_per_image"}
    assert parameters["candidate_limit"].default == 50_000
    assert parameters["max_records_per_image"].default == 8

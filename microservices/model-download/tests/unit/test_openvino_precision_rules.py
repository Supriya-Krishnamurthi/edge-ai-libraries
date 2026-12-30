# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for the OpenVINO device and precision rules."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.api.models import ModelPrecision
from src.plugins.openvino_plugin import OpenVINOConverter
from src.utils.helper import (
    PrecisionDeviceError,
    has_npu_repo_markers,
    repo_precision,
    resolve_precision,
    scrub,
)


class TestRepoNameHelpers:
    @pytest.mark.parametrize("repo,expected", [
        ("OpenVINO/Qwen3-8B-int4-cw-ov", True),
        ("OpenVINO/Qwen3-8B-int4-gq-ov", True),
        ("OpenVINO/Qwen3-8B-nf4-ov", True),
        ("OpenVINO/Qwen3-8B-int4-ov", False),
        ("OpenVINO/Qwen3-8B-int8-ov", False),
        # markers must be whole tokens, not substrings of longer words
        ("OpenVINO/cwhatever-int4-ov", False),
        ("OpenVINO/Phi-3-gqa-int4-ov", False),
        ("OpenVINO/Model_int4_CW_ov", True),
    ])
    def test_has_npu_repo_markers(self, repo, expected):
        assert has_npu_repo_markers(repo) is expected

    @pytest.mark.parametrize("repo,expected", [
        ("OpenVINO/Qwen3-8B-int4-cw-ov", "int4"),
        ("OpenVINO/Qwen3-8B-nf4-ov", "nf4"),
        ("OpenVINO/Qwen3-8B-fp16-ov", "fp16"),
        ("OpenVINO/Qwen3-8B-ov", None),
        ("OpenVINO/Qwen3-8B-int4-int8-ov", None),
        ("OpenVINO/Qwen3-8B-int4-int4-ov", "int4"),
    ])
    def test_repo_precision(self, repo, expected):
        assert repo_precision(repo) == expected

    def test_scrub(self):
        assert scrub("bad token hf_abc123 here", "hf_abc123") == "bad token *** here"
        assert scrub("nothing", None) == "nothing"


class TestResolvePrecision:
    @pytest.mark.parametrize("name,device,requested,expected", [
        # CPU/GPU, regular name
        ("Qwen/Qwen3-8B", "CPU", "int4", ("int4", "requested")),
        ("Qwen/Qwen3-8B", "GPU", "fp16", ("fp16", "requested")),
        ("Qwen/Qwen3-8B", "CPU", None, ("int8", "default")),
        # CPU/GPU, OpenVINO repo
        ("OpenVINO/Qwen3-8B-int4-ov", "CPU", "int4", ("int4", "requested")),
        ("OpenVINO/Qwen3-8B-int4-ov", "GPU", None, ("int4", "repo_name")),
        ("OpenVINO/Qwen3-8B-ov", "CPU", None, ("int8", "default")),
        # NPU, regular name
        ("Qwen/Qwen3-8B", "NPU", "int4", ("int4", "requested")),
        ("Qwen/Qwen3-8B", "NPU", "nf4", ("nf4", "requested")),
        # NPU, OpenVINO repo
        ("OpenVINO/Qwen3-8B-int4-cw-ov", "NPU", None, ("int4", "repo_name")),
        ("OpenVINO/Qwen3-8B-int4-gq-ov", "NPU", "int4", ("int4", "requested")),
        ("OpenVINO/Qwen3-8B-nf4-ov", "NPU", None, ("nf4", "repo_name")),
        # HETERO counts as non-NPU
        ("Qwen/Qwen3-8B", "HETERO:NPU,CPU", None, ("int8", "default")),
    ])
    def test_valid_combinations(self, name, device, requested, expected):
        assert resolve_precision(name, device, requested) == expected

    def test_enum_is_accepted(self):
        assert resolve_precision("Qwen/Qwen3-8B", "NPU", ModelPrecision.NF4) == (
            "nf4", "requested"
        )

    def test_npu_rejects_unsupported_precision(self):
        with pytest.raises(PrecisionDeviceError) as exc:
            resolve_precision("Qwen/Qwen3-8B", "NPU", "int8")
        assert str(exc.value) == (
            "Requested precision 'int8' is not supported on NPU. "
            "NPU supports: 'int4', 'nf4'."
        )

    def test_npu_requires_precision_for_regular_name(self):
        with pytest.raises(PrecisionDeviceError) as exc:
            resolve_precision("Qwen/Qwen3-8B", "NPU", None)
        assert str(exc.value) == (
            "Precision is required for NPU: it was not passed and cannot be "
            "inferred from 'Qwen/Qwen3-8B'. NPU supports: 'int4', 'nf4'. "
            "Pass config.precision."
        )

    def test_npu_requires_precision_for_repo_without_token(self):
        with pytest.raises(PrecisionDeviceError, match="Precision is required for NPU"):
            resolve_precision("OpenVINO/Qwen3-8B-cw-ov", "NPU", None)

    def test_npu_needs_marker_on_repo(self):
        with pytest.raises(PrecisionDeviceError) as exc:
            resolve_precision("OpenVINO/Qwen3-8B-int4-ov", "NPU", "int4")
        assert "Requested device 'NPU' is not suitable for 'OpenVINO/Qwen3-8B-int4-ov'" in str(exc.value)
        assert "no NPU marker (cw, gq, nf4)" in str(exc.value)

    @pytest.mark.parametrize("device", ["CPU", "GPU"])
    def test_cpu_gpu_forbid_marker_on_repo(self, device):
        with pytest.raises(PrecisionDeviceError) as exc:
            resolve_precision("OpenVINO/Qwen3-8B-int4-cw-ov", device, "int4")
        assert f"Requested device '{device}' is not suitable" in str(exc.value)
        assert "intended for NPU" in str(exc.value)

    def test_repo_precision_mismatch(self):
        with pytest.raises(PrecisionDeviceError) as exc:
            resolve_precision("OpenVINO/Qwen3-8B-int4-ov", "CPU", "int8")
        assert str(exc.value) == (
            "Requested precision 'int8' does not match the repo precision 'int4' "
            "of 'OpenVINO/Qwen3-8B-int4-ov'. Pre-converted repos cannot be "
            "re-quantized. Request precision 'int4' or choose a repo published "
            "as 'int8'."
        )

    def test_names_with_several_tokens_skip_precision_check(self):
        assert resolve_precision("OpenVINO/Model-int4-int8-ov", "CPU", "fp16") == (
            "fp16", "requested"
        )

    def test_regular_names_are_not_device_checked(self):
        # A regular name that happens to contain a marker token is not an
        # OpenVINO repo, so the device rule does not apply.
        assert resolve_precision("someone/model-cw-int4", "CPU", "int4") == (
            "int4", "requested"
        )

    def test_nf4_is_an_api_precision(self):
        assert ModelPrecision("nf4") is ModelPrecision.NF4


class TestSearchWithMarkers:
    @pytest.fixture
    def plugin(self):
        return OpenVINOConverter()

    def _search(self, plugin, repos, **kwargs):
        models = []
        for repo in repos:
            model = MagicMock()
            model.id = repo
            models.append(model)
        with patch("huggingface_hub.HfApi") as api_cls:
            api_cls.return_value.list_models.return_value = models
            return plugin._search_preconverted_model(**kwargs)

    @pytest.mark.parametrize("marker_repo", [
        "OpenVINO/Llama-3.1-8B-int4-gq-ov",
        "OpenVINO/Llama-3.1-8B-int4-cw-ov",
    ])
    def test_npu_accepts_cw_and_gq(self, plugin, marker_repo):
        result = self._search(
            plugin,
            ["OpenVINO/Llama-3.1-8B-int4-ov", marker_repo],
            model_name="meta-llama/Llama-3.1-8B",
            weight_format="int4",
            target_device="NPU",
        )
        assert result == marker_repo

    def test_npu_accepts_nf4(self, plugin):
        result = self._search(
            plugin,
            ["OpenVINO/Llama-3.1-8B-nf4-ov", "OpenVINO/Llama-3.1-8B-int4-ov"],
            model_name="meta-llama/Llama-3.1-8B",
            weight_format="nf4",
            target_device="NPU",
        )
        assert result == "OpenVINO/Llama-3.1-8B-nf4-ov"

    def test_npu_prefers_cw_over_gq(self, plugin):
        result = self._search(
            plugin,
            ["OpenVINO/Llama-3.1-8B-int4-gq-ov", "OpenVINO/Llama-3.1-8B-int4-cw-ov"],
            model_name="meta-llama/Llama-3.1-8B",
            weight_format="int4",
            target_device="NPU",
        )
        assert result == "OpenVINO/Llama-3.1-8B-int4-cw-ov"

    def test_exact_id_is_preferred(self, plugin):
        result = self._search(
            plugin,
            ["OpenVINO/Llama-3.1-8B-int4-cw-ov", "OpenVINO/Llama-3.1-8B-int4-gq-ov"],
            model_name="OpenVINO/Llama-3.1-8B-int4-gq-ov",
            weight_format="int4",
            target_device="NPU",
        )
        assert result == "OpenVINO/Llama-3.1-8B-int4-gq-ov"

    @pytest.mark.parametrize("marker_repo", [
        "OpenVINO/Llama-3.1-8B-int4-gq-ov",
        "OpenVINO/Llama-3.1-8B-nf4-ov",
    ])
    def test_cpu_skips_marked_repos(self, plugin, marker_repo):
        result = self._search(
            plugin,
            [marker_repo],
            model_name="meta-llama/Llama-3.1-8B",
            weight_format="int4" if "nf4" not in marker_repo else "nf4",
            target_device="CPU",
        )
        assert result is None

    def test_marker_inside_longer_word_is_not_a_marker(self, plugin):
        result = self._search(
            plugin,
            ["OpenVINO/cwidget-int4-ov"],
            model_name="someone/cwidget",
            weight_format="int4",
            target_device="CPU",
        )
        assert result == "OpenVINO/cwidget-int4-ov"

    def test_no_match_reason(self, plugin):
        reasons = []
        result = self._search(
            plugin,
            [],
            model_name="meta-llama/Llama-3.1-8B",
            weight_format="int4",
            target_device="NPU",
            skip_reasons=reasons,
        )
        assert result is None
        assert len(reasons) == 1
        assert "no pre-converted repo found" in reasons[0]

    def test_search_error_reason_is_scrubbed(self, plugin):
        reasons = []
        with patch("huggingface_hub.HfApi") as api_cls:
            api_cls.return_value.list_models.side_effect = Exception("denied for hf_secret")
            result = plugin._search_preconverted_model(
                model_name="meta-llama/Llama-3.1-8B",
                weight_format="int4",
                hf_token="hf_secret",
                skip_reasons=reasons,
            )
        assert result is None
        assert "hf_secret" not in reasons[0]
        assert "denied for ***" in reasons[0]

    def test_download_error_reason_is_scrubbed(self, plugin, tmp_path):
        reasons = []
        with patch.object(
            OpenVINOConverter, "_search_preconverted_model",
            return_value="OpenVINO/Llama-3.1-8B-int4-ov",
        ), patch("huggingface_hub.snapshot_download", side_effect=Exception("401 hf_secret")):
            result = plugin._try_pull_preconverted(
                model_name="meta-llama/Llama-3.1-8B",
                weight_format="int4",
                output_dir=str(tmp_path),
                hf_token="hf_secret",
                skip_reasons=reasons,
            )
        assert result is None
        assert reasons == ["download of 'OpenVINO/Llama-3.1-8B-int4-ov' failed: 401 ***"]


class TestConvertReporting:
    @pytest.fixture
    def plugin(self):
        return OpenVINOConverter()

    def test_pull_result_reports_precision_source(self, plugin, tmp_path):
        with patch.object(
            OpenVINOConverter, "_try_pull_preconverted",
            return_value={"repo_id": "OpenVINO/Qwen3-8B-int4-ov", "success": True},
        ), patch.object(OpenVINOConverter, "_generate_serving_configs"):
            result = plugin.convert(
                model_name="OpenVINO/Qwen3-8B-int4-ov",
                output_dir=str(tmp_path),
                hf_token="t",
                precision="int4",
                _precision_source="repo_name",
                device="CPU",
                type="llm",
            )
        assert result["mode"] == "pull"
        assert result["precision_source"] == "repo_name"
        assert result["config"]["precision"] == "int4"
        assert result["message"].endswith(
            "Precision 'int4' (taken from the repo name; none was requested)."
        )

    def test_fallback_success_reports_skip_reason(self, plugin, tmp_path):
        def fake_pull(**kwargs):
            kwargs["skip_reasons"].append("no pre-converted repo found")
            return None

        with patch.object(OpenVINOConverter, "_try_pull_preconverted", side_effect=fake_pull), \
                patch.object(
                    OpenVINOConverter, "convert_to_ovms_format",
                    return_value={"returncode": 0, "stdout": "", "stderr": ""},
                ):
            result = plugin.convert(
                model_name="Qwen/Qwen3-8B",
                output_dir=str(tmp_path),
                hf_token="t",
                device="CPU",
                type="llm",
            )
        assert result["mode"] == "convert"
        assert result["pull_skipped_reason"] == "no pre-converted repo found"
        assert result["precision_source"] == "default"
        assert "Precision 'int8' (service default; none was requested)." in result["message"]

    def test_combined_error_with_empty_stderr(self, plugin, tmp_path):
        def fake_pull(**kwargs):
            kwargs["skip_reasons"].append("no pre-converted repo found")
            return None

        with patch.object(OpenVINOConverter, "_try_pull_preconverted", side_effect=fake_pull), \
                patch.object(
                    OpenVINOConverter, "convert_to_ovms_format",
                    return_value={"returncode": 1, "stdout": "", "stderr": ""},
                ):
            with pytest.raises(RuntimeError) as exc:
                plugin.convert(
                    model_name="Qwen/Qwen3-8B",
                    output_dir=str(tmp_path),
                    hf_token="t",
                    device="CPU",
                    type="llm",
                )
        message = str(exc.value)
        assert message.startswith("Pre-converted pull not used: no pre-converted repo found.")
        assert "no error output captured, see service logs" in message
        assert message.endswith("Precision used: 'int8' (service default; none was requested).")

    def test_direct_caller_gets_validation(self, plugin, tmp_path):
        with pytest.raises(RuntimeError, match="not supported on NPU"):
            plugin.convert(
                model_name="Qwen/Qwen3-8B",
                output_dir=str(tmp_path),
                hf_token="t",
                precision="int8",
                device="NPU",
                type="llm",
            )

    def test_npu_conversion_keeps_requested_precision_and_folder(self, plugin, tmp_path):
        out = str(tmp_path / "int4")
        with patch.object(OpenVINOConverter, "_try_pull_preconverted", return_value=None), \
                patch.object(
                    OpenVINOConverter, "convert_to_ovms_format",
                    return_value={"returncode": 0, "stdout": "", "stderr": ""},
                ) as convert:
            plugin.convert(
                model_name="Qwen/Qwen3-8B",
                output_dir=out,
                hf_token="t",
                precision="nf4",
                device="NPU",
                type="llm",
            )
        assert convert.call_args.kwargs["weight_format"] == "nf4"
        assert convert.call_args.kwargs["model_directory"] == out

    def test_npu_rejects_non_llm_type(self, plugin, tmp_path):
        with patch.object(OpenVINOConverter, "_try_pull_preconverted", return_value=None):
            with pytest.raises(RuntimeError, match="only supported for 'llm' and 'vlm'"):
                plugin.convert(
                    model_name="BAAI/bge-small",
                    output_dir=str(tmp_path),
                    hf_token="t",
                    precision="int4",
                    device="NPU",
                    type="embeddings",
                )


class TestSubmissionPrecision:
    @pytest.fixture
    def client(self):
        return TestClient(app)

    def _post(self, client, name, config):
        body = {
            "models": [{
                "name": name,
                "hub": "huggingface",
                "type": "llm",
                "is_ovms": True,
                "config": config,
            }]
        }
        with patch("src.api.main.model_manager") as manager, \
                patch("src.api.main.plugin_registry") as registry, \
                patch.dict("os.environ", {"MODELS_DIR": "/opt/models"}):
            registry.plugins = {
                "downloader": {"huggingface": MagicMock()},
                "converter": {"openvino": MagicMock()},
            }
            registry.hub_is_available.return_value = (True, None)
            manager.register_job.return_value = "job-1"
            manager.process_conversion = AsyncMock()
            response = client.post("/models/download?download_path=test", json=body)
            return response, manager

    def test_omitted_precision_on_npu_is_a_400(self, client):
        response, _ = self._post(client, "Qwen/Qwen3-8B", {"device": "NPU"})
        assert response.status_code == 400
        assert "Precision is required for NPU" in response.json()["detail"]

    def test_unsupported_precision_on_npu_is_a_400(self, client):
        response, _ = self._post(client, "Qwen/Qwen3-8B", {"device": "NPU", "precision": "int8"})
        assert response.status_code == 400
        assert "not supported on NPU" in response.json()["detail"]

    def test_repo_precision_mismatch_is_a_400(self, client):
        response, _ = self._post(
            client, "OpenVINO/Qwen3-8B-int4-ov", {"device": "CPU", "precision": "int8"}
        )
        assert response.status_code == 400
        assert "does not match the repo precision 'int4'" in response.json()["detail"]

    def test_repo_precision_inferred_and_used_in_folder(self, client):
        response, manager = self._post(client, "OpenVINO/Qwen3-8B-int4-ov", {"device": "CPU"})
        assert response.status_code == 200
        convert_call = [
            c for c in manager.register_job.call_args_list
            if c.kwargs.get("operation_type") == "convert"
        ][0]
        assert convert_call.kwargs["output_dir"].endswith("/openvino_models/cpu/int4")
        kwargs = manager.process_conversion.call_args.kwargs
        assert kwargs["precision"] == "int4"
        assert kwargs["_precision_source"] == "repo_name"

    def test_npu_nf4_is_accepted_and_not_overridden(self, client):
        response, manager = self._post(
            client, "Qwen/Qwen3-8B", {"device": "NPU", "precision": "nf4"}
        )
        assert response.status_code == 200
        kwargs = manager.process_conversion.call_args.kwargs
        assert kwargs["precision"] == "nf4"
        assert kwargs["_precision_source"] == "requested"

# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import io
import os
import re
import zipfile
import shutil
from fastapi import HTTPException
from .logging import logger
from .zip_safety import validate_zip_contents_within_target  # noqa: F401  (re-exported)


def sanitize_path_part(value: str, field_name: str, strict: bool = False) -> str:
    """Validate and sanitize a user-supplied value that will be used as a
    directory name.

    strict=False (default): For model name field. Allows letters, numbers, periods,
    underscores, hyphens, and spaces. Spaces are normalized to underscores.

    strict=True: For technical identifiers (provider, framework, precision).
    Allows only letters, numbers, underscores, and hyphens, and must start
    with a letter or digit.
    """
    stripped = value.strip()

    if not stripped:
        raise HTTPException(
            status_code=400,
            detail=f"{field_name} must not be empty.",
        )

    if strict:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", stripped):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"{field_name} may contain only letters, numbers, "
                    "underscores, and hyphens, and must start with a letter or digit."
                ),
            )
        return stripped

    if not re.fullmatch(r"[A-Za-z0-9._ -]+", stripped):
        raise HTTPException(
            status_code=400,
            detail=(
                f"{field_name} may contain only letters, numbers, periods, "
                "underscores, hyphens, and spaces."
            ),
        )

    if (stripped.startswith(".") or stripped.endswith(".") or ".." in stripped):
        raise HTTPException(
            status_code=400,
            detail=(
                f"{field_name} must not start or end with a period "
                "or contain consecutive periods."
            ),
        )

    # Normalize spaces for filesystem-friendly directory names.
    return stripped.replace(" ", "_")


def validate_zip_file(content: bytes) -> None:
    if not zipfile.is_zipfile(io.BytesIO(content)):
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is not a valid ZIP archive.",
        )


def cleanup_model_directory(model_dir_path: str):
    subdirs = [
        os.path.join(model_dir_path, d)
        for d in os.listdir(model_dir_path)
        if os.path.isdir(os.path.join(model_dir_path, d))
    ]
    if not os.listdir(model_dir_path) or all(not os.listdir(d) for d in subdirs):
        try:
            logger.warning(
                f"No files found in the directory {model_dir_path}. Removing empty directory."
            )
            shutil.rmtree(model_dir_path)

        except OSError as e:
            logger.error(f"Failed to remove empty directory {model_dir_path}: {str(e)}")


def get_hub_config_keys(plugin, hub: str) -> list[dict]:
        """
        Extract and serialize configuration keys for a given hub/plugin directly via hub_config_keys(hub).
        """
        hub_config_fn = getattr(plugin, "hub_config_keys", None)
        if not callable(hub_config_fn):
            return []
        try:
            # Connection/configuration keys the plugin understands. These can be
            # overridden per request via the 'override_credentials' field of
            # POST /models/download; environment variables remain the fallback default.
            raw_keys = hub_config_fn(hub)
            return [
                {
                    "name": key.name,
                    "description": getattr(key, "description", ""),
                    "sensitive": getattr(key, "is_sensitive", getattr(key, "sensitive", False)),
                    "required": getattr(key, "required", False),
                    "group": getattr(key, "group", None),
                }
                for key in raw_keys
            ]
        except Exception:
            # Handles mocks or unconfigured test plugins gracefully
            return []


# --- OpenVINO device / precision rules --------------------------------------

# Name tokens that mark a pre-converted OpenVINO repo as published for NPU.
# A new NPU naming scheme needs a one-line update to this tuple.
NPU_REPO_MARKERS = ("cw", "gq", "nf4")

# Precision tokens that can appear in OpenVINO repo names.
REPO_PRECISION_TOKENS = ("int4", "int8", "fp16", "fp32", "nf4", "bf16", "int3", "w8a16")

# Precisions accepted for NPU. There is intentionally no NPU default precision.
NPU_SUPPORTED_PRECISIONS = ("int4", "nf4")

# Precision used for CPU/GPU conversions when none is requested and none can be
# inferred from the repo name.
DEFAULT_PRECISION = "int8"

PRECISION_SOURCE_REQUESTED = "requested"
PRECISION_SOURCE_DEFAULT = "default"
PRECISION_SOURCE_REPO_NAME = "repo_name"


class PrecisionDeviceError(ValueError):
    """Raised when a device or precision request is invalid for a model."""


def _quoted(values) -> str:
    return ", ".join(f"'{value}'" for value in values)


def _short_name_tokens(repo: str) -> list[str]:
    short_name = repo.rsplit("/", 1)[-1].lower()
    return [token for token in re.split(r"[-_]", short_name) if token]


def is_openvino_repo(model_name: str) -> bool:
    """True for names in the OpenVINO Hugging Face organization."""
    return model_name.lower().startswith("openvino/")


def is_npu_device(device) -> bool:
    """True only for the exact NPU device; HETERO combinations count as non-NPU."""
    return str(device or "").strip().upper() == "NPU"


def has_npu_repo_markers(repo: str) -> bool:
    """True if the repo short name contains a delimited NPU marker token."""
    tokens = _short_name_tokens(repo)
    return any(marker in tokens for marker in NPU_REPO_MARKERS)


def repo_precision(repo: str) -> str | None:
    """Return the single precision token in the repo name, or None when the
    name has no precision token or several distinct ones."""
    found = {token for token in _short_name_tokens(repo) if token in REPO_PRECISION_TOKENS}
    return next(iter(found)) if len(found) == 1 else None


def check_repo_device(repo: str, device) -> str | None:
    """Return the reason a pre-converted repo does not fit the device, or None."""
    marked = has_npu_repo_markers(repo)
    markers = ", ".join(NPU_REPO_MARKERS)
    if is_npu_device(device) and not marked:
        return (
            f"Requested device 'NPU' is not suitable for '{repo}': the repo name "
            f"has no NPU marker ({markers}). Choose a repo published for NPU."
        )
    if not is_npu_device(device) and marked:
        return (
            f"Requested device '{device}' is not suitable for '{repo}': the repo "
            f"name has an NPU marker ({markers}), so it is intended for NPU. "
            f"Choose a repo published for {device}."
        )
    return None


def resolve_precision(model_name: str, device, requested) -> tuple[str, str]:
    """Resolve the precision to use for an OpenVINO request.

    Returns (precision, source) where source is 'requested', 'repo_name' or
    'default'. Raises PrecisionDeviceError for invalid combinations.
    """
    npu = is_npu_device(device)
    is_repo = is_openvino_repo(model_name)
    requested = str(getattr(requested, "value", requested) or "").strip().lower() or None
    token = None

    if is_repo:
        reason = check_repo_device(model_name, device)
        if reason:
            raise PrecisionDeviceError(reason)
        token = repo_precision(model_name)

    supported = _quoted(NPU_SUPPORTED_PRECISIONS)

    if requested:
        if token and requested != token:
            raise PrecisionDeviceError(
                f"Requested precision '{requested}' does not match the repo "
                f"precision '{token}' of '{model_name}'. Pre-converted repos "
                f"cannot be re-quantized. Request precision '{token}' or choose "
                f"a repo published as '{requested}'."
            )
        if npu and requested not in NPU_SUPPORTED_PRECISIONS:
            raise PrecisionDeviceError(
                f"Requested precision '{requested}' is not supported on NPU. "
                f"NPU supports: {supported}."
            )
        return requested, PRECISION_SOURCE_REQUESTED

    if token:
        if npu and token not in NPU_SUPPORTED_PRECISIONS:
            raise PrecisionDeviceError(
                f"Repo '{model_name}' is published as '{token}', which is not "
                f"supported on NPU. NPU supports: {supported}."
            )
        return token, PRECISION_SOURCE_REPO_NAME

    if npu:
        raise PrecisionDeviceError(
            f"Precision is required for NPU: it was not passed and cannot be "
            f"inferred from '{model_name}'. NPU supports: {supported}. "
            f"Pass config.precision."
        )
    return DEFAULT_PRECISION, PRECISION_SOURCE_DEFAULT


def describe_precision_source(precision: str, source: str) -> str:
    """Human-readable note on where the used precision came from."""
    if source == PRECISION_SOURCE_REPO_NAME:
        origin = "taken from the repo name; none was requested"
    elif source == PRECISION_SOURCE_DEFAULT:
        origin = "service default; none was requested"
    else:
        origin = "requested"
    return f"Precision '{precision}' ({origin})."


def scrub(text: str, secret: str | None) -> str:
    """Remove a secret (for example an access token) from text before it is
    logged or returned to the caller."""
    if not secret:
        return text
    return text.replace(secret, "***")
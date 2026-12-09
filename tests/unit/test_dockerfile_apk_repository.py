"""
Static checks on the root Dockerfile's apk repository configuration.

The base image (chainguard/wolfi-base) only configures the Chainguard apk
repo (https://apk.cgr.dev/chainguard) in /etc/apk/repositories, which refuses
anonymous package downloads. Anyone running `apk add` inside the image then
cannot install anything. See https://github.com/BerriAI/litellm/issues/33518
"""

import os
import re

import pytest

DOCKERFILE_PATH = os.path.join(
    os.path.dirname(__file__),
    "..",
    "..",
    "litellm/deploy/docker/Dockerfile",
)


def _runtime_stage(dockerfile_text: str) -> str:
    """Return the contents of the standard image's `FROM ... AS runtime-os-standard` build stage."""
    match = re.search(
        r"^FROM [^\n]*\bAS runtime-os-standard\n(.*?)(?=^FROM |\Z)", dockerfile_text, re.MULTILINE | re.DOTALL
    )
    assert match, "Dockerfile has no `FROM ... AS runtime-os-standard` stage"
    return match.group(1)


@pytest.mark.skipif(
    not os.path.exists(DOCKERFILE_PATH),
    reason="Dockerfile not present in this checkout",
)
def test_runtime_stage_uses_only_public_wolfi_repo():
    """The runtime stage must replace the Chainguard apk repo with the public
    Wolfi one so `apk add` works without Chainguard credentials."""
    with open(DOCKERFILE_PATH, "r", encoding="utf-8") as f:
        contents = f.read()

    runtime_stage = _runtime_stage(contents)

    assert re.search(
        r"echo\s+[\"']?https://packages\.wolfi\.dev/os[\"']?\s*>\s*/etc/apk/repositories",
        runtime_stage,
    ), (
        "Runtime stage must overwrite the apk repositories with the public Wolfi repo "
        '(RUN echo "https://packages.wolfi.dev/os" > /etc/apk/repositories) '
        "so `apk add` works without Chainguard credentials. "
        "See https://github.com/BerriAI/litellm/issues/33518"
    )

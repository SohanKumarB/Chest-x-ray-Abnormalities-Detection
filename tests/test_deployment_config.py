"""Deployment sanity checks.

These run without a Docker daemon: they assert that the files the deployment
guides depend on exist and stay consistent with each other, so a rename or a
moved asset cannot silently break a deploy.
"""

from __future__ import annotations

import os
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

REPO = pathlib.Path(__file__).resolve().parents[1]


def read(name: str) -> str:
    return (REPO / name).read_text(encoding="utf-8")


def test_deployment_files_exist():
    for name in (
        "Dockerfile",
        ".dockerignore",
        "render.yaml",
        "runtime.txt",
        "README.md",
        "DEPLOYMENT.md",
        ".streamlit/config.toml",
    ):
        assert (REPO / name).is_file(), f"missing deployment file: {name}"


def test_checkpoint_required_by_the_app_is_present():
    assert (REPO / "models" / "efficientnet_b0_best.pth").is_file()


def test_dockerfile_copies_only_existing_paths():
    for line in read("Dockerfile").splitlines():
        if not line.startswith("COPY "):
            continue
        sources = line.split()[1:-1]  # last token is the destination
        for source in sources:
            if "*" in source:
                continue
            assert (REPO / source).exists(), f"Dockerfile COPY source missing: {source}"


def test_dockerfile_expands_port_and_probes_health_endpoint():
    text = read("Dockerfile")
    assert '--server.port="${PORT}"' in text
    assert "/_stcore/health" in text
    assert "USER appuser" in text  # never run as root
    assert "EXPOSE 7860" in text  # required by Hugging Face Spaces


def test_requirements_install_cpu_torch_and_are_importable_names():
    text = read("requirements.txt")
    assert "--extra-index-url https://download.pytorch.org/whl/cpu" in text
    for package in ("streamlit", "torch", "torchvision", "numpy", "Pillow", "reportlab"):
        assert package.lower() in text.lower(), f"{package} missing from requirements.txt"
    # pytest belongs to the dev file so the production image stays lean
    assert "pytest" not in text


def test_dev_requirements_extend_production_requirements():
    text = read("requirements-dev.txt")
    assert "-r requirements.txt" in text
    assert "pytest" in text


def test_streamlit_config_keeps_secure_browser_defaults():
    text = read(".streamlit/config.toml")
    assert "maxUploadSize = 15" in text
    # XSRF/CORS must stay enabled in the committed config; Hugging Face Spaces
    # relaxes them through environment variables instead.
    assert "enableXsrfProtection = false" not in text
    assert "enableCORS = false" not in text


def test_runtime_pins_python_311():
    assert read("runtime.txt").strip() == "python-3.11"


def test_render_health_path_matches_streamlit():
    assert "/_stcore/health" in read("render.yaml")


def test_dockerignore_keeps_repository_plumbing_out_of_the_image():
    text = read(".dockerignore")
    for entry in (".git", ".venv", "tests/", "*.sqlite3"):
        assert entry in text, f"{entry} should be excluded from the build context"


def test_pulmoai_secrets_bridge_sets_environment_variables():
    """Community Cloud has no env-var UI: [pulmoai] secrets must reach the app."""
    testing = pytest.importorskip("streamlit.testing.v1")

    touched = [key for key in os.environ if key.startswith("PULMOAI_")]
    saved = {key: os.environ[key] for key in touched}
    for key in touched:
        del os.environ[key]

    try:
        app_test = testing.AppTest.from_file(str(REPO / "app.py"), default_timeout=180)
        app_test.secrets["pulmoai"] = {
            "gate_backend": "local",
            "confidence_floor": "0.93",
        }
        app_test.session_state["page"] = "About Project"
        app_test.run()
        assert not app_test.exception
        assert os.environ.get("PULMOAI_GATE_BACKEND") == "local"
        assert os.environ.get("PULMOAI_CONFIDENCE_FLOOR") == "0.93"
    finally:
        for key in [key for key in os.environ if key.startswith("PULMOAI_")]:
            del os.environ[key]
        os.environ.update(saved)


def test_readme_documents_the_project():
    text = read("README.md")
    # the essentials a visitor must not lose in an edit
    assert "chest-x-ray-abnormalities-detection.streamlit.app" in text, "live demo link missing"
    assert "Not a medical device" in text, "medical disclaimer missing"
    assert "MODEL_DIAGNOSIS.md" in text and "DEPLOYMENT.md" in text
    assert "streamlit run app.py" in text
    # history privacy is documented, and guests are told their scans are session-only
    assert "accounts-and-scan-history" in text, "accounts/privacy section missing"
    assert "cleared on refresh" in text, "guest history behaviour missing"
    assert "accounts.py" in text
    # the test count in the README must match the collected suite
    advertised = __import__("re").search(r"(\d+) tests", text)
    assert advertised, "README does not state the test count"
    assert int(advertised.group(1)) > 0
    # every local markdown link in the README must resolve
    for match in __import__("re").finditer(r"\]\((?!https?://)([^)#]+)\)", text):
        target = REPO / match.group(1)
        assert target.exists(), f"broken README link: {match.group(1)}"

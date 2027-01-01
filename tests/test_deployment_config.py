"""Deployment sanity checks.

These run without a Docker daemon: they assert that the files the deployment
guides depend on exist and stay consistent with each other, so a rename or a
moved asset cannot silently break a deploy.
"""

from __future__ import annotations

import pathlib
import sys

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

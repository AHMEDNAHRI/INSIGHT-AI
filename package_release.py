"""Build a source distribution without local databases, secrets or model caches."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent
FILES = (
    ".github/workflows/ci-cd.yml", ".env.example", ".gitignore", ".streamlit/config.toml",
    "README.md", "TEST-NOTES.md", "docs/EVALUATION.md", "docs/sample-retrieval.json",
    "requirements.txt", "requirements-ci.txt", "pytest.ini", "app.py", "start.py",
    "package_release.py", "data/evaluation/ai_knowledge_base.txt",
    "data/evaluation/questions.json", "data/evaluation/observatory.txt",
    "data/evaluation/inventory.txt", "assets/docmind_github_banner.png",
    "assets/docmind_icon.png", "assets/docmind_logo_transparent.png",
    "assets/rag_architecture.png",
)


def build():
    paths = {ROOT / name for name in FILES}
    for pattern in ("*.py", "src/**/*.py", "tests/**/*.py"):
        paths.update(ROOT.glob(pattern))
    dest = ROOT / "dist" / "INSIGHT-AI.zip"
    dest.parent.mkdir(exist_ok=True)
    with ZipFile(dest, "w", ZIP_DEFLATED) as archive:
        for path in sorted(paths):
            if path.resolve() != path or not path.is_file():
                raise ValueError(f"Missing file or symlink: {path}")
            archive.write(path, "INSIGHT-AI/" + path.relative_to(ROOT).as_posix())
        # Include only the bundled demo report, never local evaluation results.
        archive.write(ROOT / "docs/sample-retrieval.json", "INSIGHT-AI/data/evaluation/results.json")
    with ZipFile(dest) as archive:
        if archive.testzip() is not None:
            raise ValueError("ZIP failed validation")
    checksum = sha256(dest.read_bytes()).hexdigest()
    dest.with_suffix(".zip.sha256").write_text(f"{checksum}  {dest.name}\n", encoding="ascii")
    print(dest)


if __name__ == "__main__":
    build()

"""Single source of project paths, independent of the shell working directory."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = ROOT / "src"
DATA_DIR = ROOT / "data"
DOCS_DIR = ROOT / "docs"
CONFIGS_DIR = ROOT / "configs"
RESULTS_DIR = ROOT / "results"
VERIFICATION_DIR = RESULTS_DIR / "verification"
CONTROLLED_DIR = DATA_DIR / "controlled" / "v1"
EXAMPLES_DIR = DATA_DIR / "examples"
CRIMINAL_CODE_DIR = DATA_DIR / "criminal_code"
BM25_DATABASE = DATA_DIR / "indexes" / "uk_bm25.sqlite3"
CANONICAL_SCHEMA = SOURCE_DIR / "canonical_memory" / "dataset.schema.json"


def resolve_project_path(value: str | Path) -> Path:
    path = Path(str(value).replace("\\", "/"))
    return path if path.is_absolute() else ROOT / path


def display_path(value: str | Path) -> str:
    path = Path(value).resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def resolve_recorded_path(value: str | Path) -> Path:
    """Read old run manifests without changing their recorded contents."""
    path = resolve_project_path(value)
    if path.exists():
        return path
    normalized = str(value).replace("\\", "/")
    for marker in ("Data/controlled/", "data/controlled/"):
        if marker in normalized:
            return DATA_DIR / "controlled" / normalized.split(marker, 1)[1]
    return path

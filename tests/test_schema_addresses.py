"""Schema files may only name hosts the project can vouch for."""

import re
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
ALLOWED_HOSTS = {"saagarpatel.dev", "json-schema.org"}


def test_schema_files_name_only_known_hosts() -> None:
    files = [*(ROOT / "schema").glob("*.json"), *(ROOT / "src/plumbline/schema").glob("*.json")]
    assert files
    for path in files:
        for url in re.findall(r"https?://[^\"\s]+", path.read_text(encoding="utf-8")):
            assert urlsplit(url).hostname in ALLOWED_HOSTS, f"{path.name}: {url}"

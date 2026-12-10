"""Local JSON cache of upstream snapshots, published with an atomic rename."""

import hashlib
import json
import logging
from contextlib import suppress
from pathlib import Path
from tempfile import NamedTemporaryFile

from pydantic import BaseModel, JsonValue

from .providers.base import ProviderResponse
from .schemas import Scenario, ToolName

logger = logging.getLogger(__name__)


class CacheKey(BaseModel):
    tool_name: ToolName
    source: str
    parameters: dict[str, JsonValue]
    as_of: str
    scenario: Scenario
    data_version: str


class JsonCache:
    def __init__(self, directory: Path):
        self.directory = directory

    def _path(self, key: CacheKey) -> Path:
        canonical = json.dumps(key.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return self.directory / f"{digest}.json"

    def get(self, key: CacheKey) -> ProviderResponse | None:
        try:
            entry = json.loads(self._path(key).read_text(encoding="utf-8"))
            if isinstance(entry, dict) and entry.get("key") == key.model_dump(mode="json"):
                return ProviderResponse.model_validate(entry.get("response"))
            logger.warning("Ignoring invalid cache entry for %s", key.tool_name)
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as error:
            logger.warning("Ignoring unreadable cache entry for %s (%s)", key.tool_name, type(error).__name__)
        return None

    def put(self, key: CacheKey, response: ProviderResponse) -> None:
        path = self._path(key)
        temporary_path = None
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.directory, delete=False
            ) as temporary:
                temporary_path = Path(temporary.name)
                json.dump(
                    {"key": key.model_dump(mode="json"), "response": response.model_dump(mode="json")},
                    temporary,
                    ensure_ascii=False,
                    allow_nan=False,
                )
            temporary_path.replace(path)
        except (OSError, ValueError) as error:
            logger.warning("Unable to write cache for %s (%s)", key.tool_name, type(error).__name__)
        finally:
            if temporary_path is not None:
                with suppress(OSError):
                    temporary_path.unlink(missing_ok=True)

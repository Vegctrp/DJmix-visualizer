"""Reusable Discogs-EffNet embedding extraction."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

from tqdm import tqdm


MODEL_NAME = "discogs-effnet-bs64-1.pb"
MODEL_URL = (
    "https://essentia.upf.edu/models/feature-extractors/"
    f"discogs-effnet/{MODEL_NAME}"
)


class DiscogsEffNetExtractor:
    """Extract and cache mean-pooled embeddings using Discogs-EffNet."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.model_path = (
            Path(model_path).expanduser()
            if model_path is not None
            else Path(__file__).resolve().parent / "models" / MODEL_NAME
        )
        self.cache_dir = (
            Path(cache_dir).expanduser()
            if cache_dir is not None
            else Path.home()
            / ".cache"
            / "sound_analysis_playground"
            / "discogs-effnet"
        )
        self._model: Any | None = None
        self._model_fingerprint: str | None = None

    def _get_model(self) -> Any:
        if self._model is None:
            if not self.model_path.is_file():
                raise FileNotFoundError(
                    f"Discogs-EffNet model not found: {self.model_path}. "
                    f"Download it from {MODEL_URL}"
                )
            try:
                from essentia.standard import (
                    TensorflowPredictEffnetDiscogs,  # pyright: ignore[reportAttributeAccessIssue]
                )
            except ImportError as error:
                raise RuntimeError(
                    'Install the optional dependencies with: '
                    'pip install -e ".[discogs-effnet]"'
                ) from error

            self._model = TensorflowPredictEffnetDiscogs(
                graphFilename=str(self.model_path),
                output="PartitionedCall:1",
            )
        return self._model

    def _get_model_fingerprint(self) -> str:
        if self._model_fingerprint is None:
            if not self.model_path.is_file():
                raise FileNotFoundError(
                    f"Discogs-EffNet model not found: {self.model_path}. "
                    f"Download it from {MODEL_URL}"
                )
            digest = hashlib.sha256()
            with self.model_path.open("rb") as model_file:
                for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
                    digest.update(chunk)
            self._model_fingerprint = digest.hexdigest()
        return self._model_fingerprint

    def _cache_path(
        self, track_id: int | str | None, audio_path: str | Path
    ) -> tuple[Path, str, str]:
        if track_id is None:
            identity = f"path:{Path(audio_path).expanduser().resolve()}"
        elif isinstance(track_id, bool) or not isinstance(track_id, (int, str)):
            raise TypeError("track_id must be an int, a non-empty str, or None")
        else:
            identity = f"{type(track_id).__name__}:{track_id}"
            if not str(track_id):
                raise ValueError("track_id must not be empty")

        model_fingerprint = self._get_model_fingerprint()
        identity_digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
        return (
            self.cache_dir / model_fingerprint / f"{identity_digest}.json",
            model_fingerprint,
            identity,
        )

    @staticmethod
    def _read_cached_embedding(
        cache_path: Path, model_fingerprint: str, identity: str
    ) -> list[float] | None:
        if not cache_path.exists():
            return None

        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if (
            not isinstance(cached, dict)
            or cached.get("schema_version") != 1
            or cached.get("model_sha256") != model_fingerprint
            or cached.get("identity") != identity
            or not isinstance(cached.get("embedding"), list)
        ):
            raise ValueError(f"Invalid embedding cache entry: {cache_path}")

        embedding = cached["embedding"]
        if not embedding or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in embedding
        ):
            raise ValueError(f"Invalid embedding values in cache entry: {cache_path}")
        return [float(value) for value in embedding]

    @staticmethod
    def _write_cached_embedding(
        cache_path: Path,
        model_fingerprint: str,
        identity: str,
        embedding: list[float],
    ) -> None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "model_sha256": model_fingerprint,
            "identity": identity,
            "embedding": embedding,
        }
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=cache_path.parent,
                prefix=f".{cache_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as cache_file:
                temporary_path = Path(cache_file.name)
                json.dump(payload, cache_file, allow_nan=False)
                cache_file.write("\n")
            os.replace(temporary_path, cache_path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    def extract_segments(self, audio_path: str | Path) -> list[list[float]]:
        """Return one embedding for each audio segment in the file."""
        path = Path(audio_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Audio file not found: {path}")

        try:
            import numpy as np
            from essentia.standard import (
                MonoLoader,  # pyright: ignore[reportAttributeAccessIssue]
            )
        except ImportError as error:
            raise RuntimeError(
                'Install the optional dependencies with: '
                'pip install -e ".[discogs-effnet]"'
            ) from error

        model = self._get_model()
        audio = MonoLoader(
            filename=str(path),
            sampleRate=16000,
            resampleQuality=4,
        )()
        embeddings = np.asarray(model(audio), dtype=np.float32)
        if embeddings.ndim != 2 or embeddings.shape[0] == 0:
            raise ValueError(
                "Expected non-empty segment embeddings with shape "
                f"(segments, dimensions), got {embeddings.shape}"
            )
        return embeddings.tolist()

    def extract_window_embeddings(
        self,
        audio_path: str | Path,
        *,
        step_seconds: float = 1.0,
    ) -> tuple[list[float], list[list[float]]]:
        """Return cached embeddings sampled at regular intervals from an audio file."""
        if not math.isfinite(step_seconds) or step_seconds <= 0:
            raise ValueError("Embedding interval must be finite and positive")

        path = Path(audio_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Audio file not found: {path}")

        try:
            import essentia
            import numpy as np
            from essentia.standard import (
                MonoLoader,  # pyright: ignore[reportAttributeAccessIssue]
            )
        except ImportError as error:
            raise RuntimeError(
                'Install the optional dependencies with: '
                'pip install -e ".[discogs-effnet]"'
            ) from error

        sample_rate = 16000
        audio = MonoLoader(
            filename=str(path),
            sampleRate=sample_rate,
            resampleQuality=4,
        )()
        if audio.size == 0:
            raise ValueError(f"Audio file is empty: {path}")

        file_stat = path.stat()
        duration = audio.size / sample_rate
        identity = (
            f"audio-sequence:{path.resolve()}:{file_stat.st_size}:"
            f"{file_stat.st_mtime_ns}:{step_seconds:.6f}"
        )
        cache_path, model_fingerprint, cache_identity = self._cache_path(identity, path)
        sequence_cache_path = cache_path.with_suffix(".npz")

        if sequence_cache_path.is_file():
            with np.load(sequence_cache_path, allow_pickle=False) as cached:
                if (
                    int(cached["schema_version"][0]) != 1
                    or str(cached["model_sha256"][0]) != model_fingerprint
                    or str(cached["identity"][0]) != cache_identity
                ):
                    raise ValueError(
                        f"Invalid DJmix embedding cache entry: {sequence_cache_path}"
                    )
                cached_times = np.asarray(cached["start_times"], dtype=np.float64)
                cached_embeddings = np.asarray(cached["embeddings"], dtype=np.float32)
            if (
                cached_times.ndim != 1
                or cached_embeddings.ndim != 2
                or cached_embeddings.shape[0] != cached_times.size
                or cached_embeddings.shape[0] == 0
                or not np.isfinite(cached_times).all()
                or not np.isfinite(cached_embeddings).all()
            ):
                raise ValueError(
                    f"Invalid DJmix embedding cache data: {sequence_cache_path}"
                )
            return cached_times.tolist(), cached_embeddings.tolist()

        model = self._get_model()
        with tqdm(total=1, desc="Extracting DJmix embeddings") as progress:
            warning_logging = essentia.log.warningActive
            # The EffNet backend repeats this teardown warning per frame.
            essentia.log.warningActive = False
            try:
                segment_embeddings = np.asarray(model(audio), dtype=np.float32)
            finally:
                essentia.log.warningActive = warning_logging
            progress.update(1)

        if (
            segment_embeddings.ndim != 2
            or segment_embeddings.shape[0] == 0
            or segment_embeddings.shape[1] == 0
        ):
            raise ValueError(
                "Expected non-empty DJmix embeddings with shape "
                f"(segments, dimensions), got {segment_embeddings.shape}"
            )
        if not np.isfinite(segment_embeddings).all():
            raise ValueError("DJmix embeddings contain non-finite values")

        start_times = np.arange(0.0, duration, step_seconds, dtype=np.float64)
        source_positions = (
            start_times * segment_embeddings.shape[0] / duration
        )
        left_indices = np.floor(source_positions).astype(np.int64)
        right_indices = np.minimum(left_indices + 1, segment_embeddings.shape[0] - 1)
        weights = (source_positions - left_indices)[:, np.newaxis].astype(np.float32)
        sampled_embeddings = (
            segment_embeddings[left_indices] * (1.0 - weights)
            + segment_embeddings[right_indices] * weights
        )

        sequence_cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=sequence_cache_path.parent,
                prefix=f".{sequence_cache_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as cache_file:
                temporary_path = Path(cache_file.name)
                np.savez_compressed(
                    cache_file,
                    schema_version=np.asarray([1], dtype=np.int8),
                    model_sha256=np.asarray([model_fingerprint]),
                    identity=np.asarray([cache_identity]),
                    start_times=start_times,
                    embeddings=sampled_embeddings,
                )
            os.replace(temporary_path, sequence_cache_path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

        return start_times.tolist(), sampled_embeddings.tolist()

    def extract_embedding(
        self,
        audio_path: str | Path,
        *,
        track_id: int | str | None = None,
    ) -> list[float]:
        """Return a cached or newly computed mean-pooled embedding.

        Cache entries are keyed by the model file contents and ``track_id``.
        When no ID is supplied, the resolved audio path is used as the key.
        """
        cache_path, model_fingerprint, identity = self._cache_path(
            track_id, audio_path
        )
        cached_embedding = self._read_cached_embedding(
            cache_path, model_fingerprint, identity
        )
        if cached_embedding is not None:
            return cached_embedding

        segments = self.extract_segments(audio_path)
        embedding = [
            sum(segment[index] for segment in segments) / len(segments)
            for index in range(len(segments[0]))
        ]
        self._write_cached_embedding(
            cache_path, model_fingerprint, identity, embedding
        )
        return embedding

"""Load and manage tracks exported from rekordbox's ``data/musics.xml``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator
from urllib.parse import unquote, urlsplit
import re
import xml.etree.ElementTree as ET


@dataclass(frozen=True, slots=True)
class TempoMark:
    start_seconds: float
    bpm: float
    meter: str
    beat: int


@dataclass(frozen=True, slots=True)
class PositionMark:
    name: str
    mark_type: int
    start_seconds: float
    number: int
    color: tuple[int, int, int] | None = None


@dataclass(frozen=True, slots=True)
class Playlist:
    name: str
    track_ids: tuple[int, ...]
    folder_path: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Track:
    track_id: int
    name: str
    artist: str
    composer: str
    album: str
    grouping: str
    genre: str
    kind: str
    size_bytes: int
    duration_seconds: int
    disc_number: int
    track_number: int
    year: int
    average_bpm: float
    date_added: str
    bitrate_kbps: int
    sample_rate_hz: int
    comments: str
    play_count: int
    rating: int
    location_uri: str
    file_path: str
    remixer: str
    tonality: str
    label: str
    mix: str
    tempos: tuple[TempoMark, ...]
    position_marks: tuple[PositionMark, ...]


def _file_path_from_location(location: str) -> str:
    parsed = urlsplit(location)
    if parsed.scheme.lower() != "file":
        return unquote(location)

    # rekordbox can leave path characters such as '#' unescaped in file URIs.
    path = unquote(
        parsed.path
        + (f"?{parsed.query}" if parsed.query else "")
        + (f"#{parsed.fragment}" if parsed.fragment else "")
    )
    if parsed.netloc and parsed.netloc.lower() != "localhost":
        return f"//{parsed.netloc}{path}"
    if re.match(r"^/[A-Za-z]:/", path):
        path = path[1:]
    return path


def _to_wsl_path(file_path: str) -> str:
    match = re.match(r"^([A-Za-z]):[\\/](.*)$", file_path)
    if match is None:
        return file_path
    drive, path = match.groups()
    normalized_path = path.replace("\\", "/")
    wsl_path =  f"/mnt/{drive.lower()}/{normalized_path}"
    #print(f"Converting {file_path} to WSL path {wsl_path}")
    return wsl_path

def _required_attribute(element: ET.Element, name: str, track_number: int) -> str:
    value = element.get(name)
    if value is None or value == "":
        raise ValueError(f"TRACK #{track_number} is missing required attribute {name!r}")
    return value


def _parse_track(element: ET.Element, track_number: int, wsl_paths: bool) -> Track:
    def text(name: str) -> str:
        return element.get(name, "")

    def integer(name: str) -> int:
        return int(text(name) or "0")

    def decimal(name: str) -> float:
        return float(text(name) or "0")

    track_id = int(_required_attribute(element, "TrackID", track_number))
    location = _required_attribute(element, "Location", track_number)
    file_path = _file_path_from_location(location)
    if wsl_paths:
        file_path = _to_wsl_path(file_path)
    tempos = tuple(
        TempoMark(
            start_seconds=float(mark.get("Inizio", "0")),
            bpm=float(mark.get("Bpm", "0")),
            meter=mark.get("Metro", ""),
            beat=int(mark.get("Battito", "0")),
        )
        for mark in element.findall("TEMPO")
    )

    def parse_position_mark(mark: ET.Element) -> PositionMark:
        channels = ("Red", "Green", "Blue")
        color = (
            tuple(int(mark.get(channel, "0")) for channel in channels)
            if all(mark.get(channel) is not None for channel in channels)
            else None
        )
        return PositionMark(
            name=mark.get("Name", ""),
            mark_type=int(mark.get("Type", "0")),
            start_seconds=float(mark.get("Start", "0")),
            number=int(mark.get("Num", "0")),
            color=color,
        )

    position_marks = tuple(
        parse_position_mark(mark) for mark in element.findall("POSITION_MARK")
    )

    return Track(
        track_id=track_id,
        name=text("Name"),
        artist=text("Artist"),
        composer=text("Composer"),
        album=text("Album"),
        grouping=text("Grouping"),
        genre=text("Genre"),
        kind=text("Kind"),
        size_bytes=integer("Size"),
        duration_seconds=integer("TotalTime"),
        disc_number=integer("DiscNumber"),
        track_number=integer("TrackNumber"),
        year=integer("Year"),
        average_bpm=decimal("AverageBpm"),
        date_added=text("DateAdded"),
        bitrate_kbps=integer("BitRate"),
        sample_rate_hz=integer("SampleRate"),
        comments=text("Comments"),
        play_count=integer("PlayCount"),
        rating=integer("Rating"),
        location_uri=location,
        file_path=file_path,
        remixer=text("Remixer"),
        tonality=text("Tonality"),
        label=text("Label"),
        mix=text("Mix"),
        tempos=tempos,
        position_marks=position_marks,
    )


def _parse_playlists(element: ET.Element) -> tuple[Playlist, ...]:
    playlists: list[Playlist] = []

    def parse_node(node: ET.Element, folder_path: tuple[str, ...]) -> None:
        node_type = node.get("Type")
        name = node.get("Name")
        if node_type not in {"0", "1"}:
            raise ValueError(f"Unsupported playlist NODE type {node_type!r}")
        if not name:
            raise ValueError("Playlist NODE is missing required attribute 'Name'")

        if node_type == "0":
            child_folder_path = (
                folder_path if name == "ROOT" else (*folder_path, name)
            )
            for child in node.findall("NODE"):
                parse_node(child, child_folder_path)
            return

        track_ids: list[int] = []
        for track in node.findall("TRACK"):
            key = track.get("Key")
            if not key:
                raise ValueError(f"Playlist {name!r} contains a TRACK without a Key")
            try:
                track_ids.append(int(key))
            except ValueError as error:
                raise ValueError(
                    f"Playlist {name!r} contains an invalid track ID {key!r}"
                ) from error
        playlists.append(
            Playlist(
                name=name,
                track_ids=tuple(track_ids),
                folder_path=folder_path,
            )
        )

    for node in element.findall("NODE"):
        parse_node(node, ())
    return tuple(playlists)


class MusicLibrary:
    """A collection of tracks loaded from a rekordbox XML export."""

    def __init__(
        self, tracks: tuple[Track, ...], playlists: tuple[Playlist, ...] = ()
    ) -> None:
        self.tracks = tracks
        self.playlists = playlists
        self._tracks_by_id = {track.track_id: track for track in tracks}
        if len(self._tracks_by_id) != len(tracks):
            raise ValueError("TrackID values must be unique")

    @classmethod
    def from_xml(
        cls,
        xml_path: str | Path,
        *,
        wsl_paths: bool = False,
        exclude_duration_seconds_or_less: int = 5,
    ) -> MusicLibrary:
        """Load tracks from XML, excluding short tracks and optionally translating paths.

        Tracks whose duration is at or below ``exclude_duration_seconds_or_less``
        are omitted. Set it to ``-1`` to include tracks of every duration.
        """
        root = ET.parse(xml_path).getroot()
        if root.tag != "DJ_PLAYLISTS":
            raise ValueError(f"Expected DJ_PLAYLISTS root element, got {root.tag!r}")

        collection = root.find("COLLECTION")
        if collection is None:
            raise ValueError("XML does not contain a COLLECTION element")

        tracks: list[Track] = []
        for index, element in enumerate(collection.findall("TRACK"), start=1):
            try:
                track = _parse_track(element, index, wsl_paths)
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid track at COLLECTION/TRACK[{index}]: {error}") from error
            if track.duration_seconds > exclude_duration_seconds_or_less:
                tracks.append(track)
        playlists_element = root.find("PLAYLISTS")
        playlists = (
            _parse_playlists(playlists_element)
            if playlists_element is not None
            else ()
        )
        return cls(tuple(tracks), playlists)

    def __len__(self) -> int:
        return len(self.tracks)

    def __iter__(self) -> Iterator[Track]:
        return iter(self.tracks)

    def get_by_id(self, track_id: int) -> Track | None:
        """Return a track by rekordbox TrackID, or None if it is not in the library."""
        return self._tracks_by_id.get(track_id)

    def get_by_name(self, name: str) -> Track | None:
        """Return the first track with an exact, case-sensitive name match."""
        return next((track for track in self.tracks if track.name == name), None)

    def search(self, query: str) -> list[Track]:
        """Find tracks whose name, artist, album, or file path contains query."""
        needle = query.casefold()
        return [
            track
            for track in self.tracks
            if needle in " ".join((track.name, track.artist, track.album, track.file_path)).casefold()
        ]

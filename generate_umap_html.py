"""Generate an interactive HTML UMAP visualization of a rekordbox library."""

from __future__ import annotations

import argparse
import functools
import html
import json
import sys
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TypedDict
from urllib.parse import parse_qs, urlparse

import numpy as np

from discogs_effnet import MODEL_NAME, DiscogsEffNetExtractor
from music_library import MusicLibrary, Track
from music_library_umap import collect_embeddings


class DJMixSetlistEntry(TypedDict):
    title: str
    start_seconds: float


def reduce_embeddings(
    embeddings: np.ndarray,
    *,
    random_state: int = 42,
    transform_embeddings: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Fit a two-dimensional UMAP and project additional vectors into it."""
    try:
        import umap
    except ImportError as error:
        raise RuntimeError(
            'Install visualization dependencies with: '
            'pip install -e ".[visualization]"'
        ) from error

    reducer = umap.UMAP(  # pyright: ignore[reportPrivateImportUsage]
        n_components=2,
        n_neighbors=min(15, len(embeddings) - 1),
        init="random",
        n_jobs=1,
        random_state=random_state,
        compatibility_layout=True,
    )
    coordinates = np.asarray(reducer.fit_transform(embeddings), dtype=np.float32)
    transformed = None
    if transform_embeddings is not None:
        if transform_embeddings.shape[1] != embeddings.shape[1]:
            raise ValueError(
                "Track and DJmix embedding dimensions do not match: "
                f"{embeddings.shape[1]} != {transform_embeddings.shape[1]}"
            )
        transformed = np.asarray(
            reducer.transform(transform_embeddings),
            dtype=np.float32,
        )
    return coordinates, transformed


def _format_bpm(track: Track) -> str:
    if track.average_bpm <= 0:
        return "N/A"
    bpm = f"{track.average_bpm:.2f}".rstrip("0").rstrip(".")
    return bpm


def extract_youtube_video_id(link: str) -> str:
    """Extract a YouTube video ID from a watch or youtu.be URL."""
    value = link.strip()
    if not value:
        raise ValueError("YouTube link is empty")

    parsed = urlparse(value)
    if parsed.netloc.lower() in ("youtu.be", "www.youtu.be"):
        video_id = parsed.path.strip("/").split("/")[0]
    elif "youtube.com" in parsed.netloc.lower():
        video_id = parse_qs(parsed.query).get("v", [""])[0]
        if not video_id:
            video_id = parsed.path.rstrip("/").split("/")[-1]
    else:
        video_id = value

    if not video_id:
        raise ValueError(f"Could not extract a YouTube video ID from: {link}")
    return video_id


def _timestamp_to_seconds(timestamp: str, index: int) -> float:
    parts = timestamp.split(":")
    if len(parts) not in (2, 3) or not all(part.isdecimal() for part in parts):
        raise ValueError(f"Setlist entry {index} has an invalid timestamp: {timestamp!r}")

    values = [int(part) for part in parts]
    if len(values) == 2:
        minutes, seconds = values
        if seconds > 59:
            raise ValueError(f"Setlist entry {index} has an invalid timestamp: {timestamp!r}")
        return float(minutes * 60 + seconds)

    hours, minutes, seconds = values
    if minutes > 59 or seconds > 59:
        raise ValueError(f"Setlist entry {index} has an invalid timestamp: {timestamp!r}")
    return float(hours * 3600 + minutes * 60 + seconds)


def load_djmix_setlist(path: Path | None) -> list[DJMixSetlistEntry]:
    """Load song titles and start times from a DJmix timestamp list."""
    if path is None:
        return []

    destination = path.expanduser()
    if not destination.is_file():
        raise ValueError(f"Setlist file not found: {destination}")
    with destination.open("r", encoding="utf-8") as source:
        entries = json.load(source)
    if not isinstance(entries, list):
        raise ValueError("DJmix setlist must be a JSON list")

    setlist: list[DJMixSetlistEntry] = []
    for index, entry in enumerate(entries, start=1):
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("title"), str)
            or not isinstance(entry.get("timestamp"), str)
        ):
            raise ValueError(
                f"Setlist entry {index} must have string 'title' and 'timestamp' fields"
            )
        if not entry["title"]:
            raise ValueError(f"Setlist entry {index} has an empty 'title'")
        setlist.append(
            {
                "title": entry["title"],
                "start_seconds": _timestamp_to_seconds(entry["timestamp"], index),
            }
        )
    setlist.sort(key=lambda entry: entry["start_seconds"])
    return setlist


def match_djmix_tracks(
    tracks: list[Track],
    setlist: list[DJMixSetlistEntry],
) -> tuple[dict[int, int], list[str]]:
    """Match DJmix song titles to library track names by exact equality."""
    order_by_title: dict[str, int] = {}
    for order, entry in enumerate(setlist, start=1):
        order_by_title.setdefault(entry["title"], order)

    track_order = {
        track.track_id: order_by_title[track.name]
        for track in tracks
        if track.name in order_by_title
    }
    available_titles = {track.name for track in tracks}
    unmatched_titles = [
        entry["title"] for entry in setlist if entry["title"] not in available_titles
    ]
    return track_order, unmatched_titles


def create_visualization(
    tracks: list[Track],
    embeddings: np.ndarray,
    output_path: str | Path,
    *,
    random_state: int = 42,
    youtube_video_id: str | None = None,
    setlist: list[DJMixSetlistEntry] | None = None,
    djmix_track_order: dict[int, int] | None = None,
    djmix_start_times: list[float] | None = None,
    djmix_embeddings: np.ndarray | None = None,
) -> None:
    """Reduce embeddings and save an interactive HTML scatter plot."""
    if len(tracks) != len(embeddings):
        raise ValueError("Track and embedding counts do not match")
    if len(tracks) < 3:
        raise ValueError("UMAP visualization requires at least three tracks")

    setlist = setlist or []
    djmix_track_order = djmix_track_order or {}
    djmix_start_times = djmix_start_times or []
    if djmix_embeddings is None and djmix_start_times:
        raise ValueError("DJmix timestamps and embeddings must be supplied together")
    if djmix_embeddings is not None and not djmix_start_times:
        raise ValueError("DJmix timestamps and embeddings must be supplied together")
    if djmix_embeddings is not None and len(djmix_start_times) != len(djmix_embeddings):
        raise ValueError("DJmix timestamp and embedding counts do not match")

    coordinates, djmix_coordinates = reduce_embeddings(
        embeddings,
        random_state=random_state,
        transform_embeddings=djmix_embeddings,
    )
    points = [
        {
            "name": track.name,
            "artist": track.artist,
            "bpm": _format_bpm(track),
            "track_id": track.track_id,
            "djmix_order": djmix_track_order.get(track.track_id),
            "x": float(coordinates[index, 0]),
            "y": float(coordinates[index, 1]),
        }
        for index, track in enumerate(tracks)
    ]
    track_ids_by_order: dict[int, list[int]] = {}
    for track_id, order in djmix_track_order.items():
        track_ids_by_order.setdefault(order, []).append(track_id)
    djmix_timeline = [
        {
            "start_seconds": entry["start_seconds"],
            "title": entry["title"],
            "track_ids": track_ids_by_order.get(order, []),
        }
        for order, entry in enumerate(setlist, start=1)
    ]
    djmix_points = [
        {
            "time_seconds": djmix_start_times[index],
            "x": float(djmix_coordinates[index, 0]),
            "y": float(djmix_coordinates[index, 1]),
        }
        for index in range(len(djmix_start_times))
    ] if djmix_coordinates is not None else []

    data_json = json.dumps(points, ensure_ascii=False)
    data_json = (
        data_json.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )
    timeline_json = json.dumps(djmix_timeline, ensure_ascii=False)
    timeline_json = (
        timeline_json.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )
    djmix_points_json = json.dumps(djmix_points, ensure_ascii=False)
    djmix_points_json = (
        djmix_points_json.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )
    page_title = "Music Library UMAP"
    title_html = html.escape(f"{page_title} ({len(tracks)} tracks)")
    document = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title_html}</title>
  <style>
    * {{ box-sizing: border-box; }}
    html, body {{ width: 100%; height: 100%; margin: 0; }}
    body {{ overflow: hidden; background: #10131a; color: #edf2f7; font-family: system-ui, sans-serif; }}
    header {{ height: 58px; display: flex; align-items: center; padding: 0 20px;
              border-bottom: 1px solid #293140; background: #171b24; }}
    h1 {{ margin: 0; font-size: 18px; font-weight: 600; }}
    #workspace {{ width: 100%; height: calc(100% - 58px); display: grid; grid-template-columns: minmax(0, 1fr) 360px; }}
    #plot {{ width: 100%; height: 100%; position: relative; min-width: 0; }}
    #player-panel {{ border-left: 1px solid #293140; background: #171b24; padding: 12px; }}
    #player {{ width: 100%; aspect-ratio: 16 / 9; }}
    #player iframe {{ width: 100%; height: 100%; border: 0; }}
    #sync-status {{ margin-top: 10px; min-height: 42px; font-size: 13px; color: #bdc7d4; line-height: 1.5; }}
    #setlist-status {{ margin-top: 8px; font-size: 13px; color: #bdc7d4; }}
    #legend {{ margin-top: 12px; color: #bdc7d4; font-size: 13px; }}
    .legend-dot {{ display: inline-block; width: 10px; height: 10px; margin-right: 7px;
                   border-radius: 50%; background: #ffb44a; }}
    .legend-mix {{ background: #35d0c1; }}
    #legend-mix {{ margin-top: 5px; color: #bdc7d4; font-size: 13px; }}
    .legend-current {{ background: #ff5d73; border: 2px solid #fff1f3; }}
    #legend-current {{ margin-top: 5px; color: #bdc7d4; font-size: 13px; }}
    canvas {{ width: 100%; height: 100%; display: block; }}
    #tooltip {{
      position: fixed; z-index: 10; display: none; pointer-events: none;
      max-width: 340px; padding: 8px 10px; border-radius: 6px;
      background: rgba(20, 24, 33, 0.96); border: 1px solid #59657a;
      box-shadow: 0 4px 16px rgba(0, 0, 0, 0.35); font-size: 13px; line-height: 1.4;
    }}
    #tooltip strong {{ display: block; font-size: 14px; margin-bottom: 2px; }}
    @media (max-width: 900px) {{
      #workspace {{ grid-template-columns: 1fr; grid-template-rows: minmax(360px, 1fr) 220px; }}
      #player-panel {{ border-left: 0; border-top: 1px solid #293140; }}
      #player {{ width: 100%; height: 196px; }}
    }}
  </style>
</head>
<body>
  <header><h1>{title_html}</h1></header>
  <main id="workspace">
    <section id="plot">
      <canvas id="canvas" aria-label="Interactive two-dimensional UMAP plot of music library tracks"></canvas>
    </section>
    <aside id="player-panel">
      {f'<div id="player"></div>' if youtube_video_id else ''}
      <div id="sync-status">{html.escape("Loading YouTube player..." if youtube_video_id else "No YouTube video configured.")}</div>
      <div id="setlist-status">DJmix tracks highlighted: {len(djmix_track_order)} / {len(setlist)}</div>
      <div id="legend"><span class="legend-dot"></span>DJmix setlist track</div>
      <div id="legend-mix"><span class="legend-dot legend-mix"></span>DJmix audio embedding ({len(djmix_points)} windows)</div>
      <div id="legend-current"><span class="legend-dot legend-current"></span>Currently playing</div>
    </aside>
  </main>
  <div id="tooltip" role="tooltip"></div>
  <script>
    const points = {data_json};
    const djmixTimeline = {timeline_json};
    const djmixPoints = {djmix_points_json};
    const youtubeVideoId = {json.dumps(youtube_video_id or "")};
    const syncStatus = document.getElementById("sync-status");
    const canvas = document.getElementById("canvas");
    const plot = document.getElementById("plot");
    const tooltip = document.getElementById("tooltip");
    const context = canvas.getContext("2d");

    let width = 0;
    let height = 0;
    let pixelRatio = 1;
    let projected = [];
    let projectedMix = [];
    let activeTrackIds = new Set();
    let activeSetlistIndex = -1;
    let activeMixIndex = -1;
    let youtubePlayer = null;

    function escapedText(value) {{
      const element = document.createElement("div");
      element.textContent = value == null ? "" : String(value);
      return element.innerHTML;
    }}

    function formatTime(seconds) {{
      const wholeSeconds = Math.floor(seconds);
      const minutes = Math.floor(wholeSeconds / 60);
      const remainingSeconds = wholeSeconds % 60;
      return `${{minutes}}:${{String(remainingSeconds).padStart(2, "0")}}`;
    }}

    function resize() {{
      const rect = plot.getBoundingClientRect();
      width = rect.width;
      height = rect.height;
      pixelRatio = window.devicePixelRatio || 1;
      canvas.width = Math.round(width * pixelRatio);
      canvas.height = Math.round(height * pixelRatio);
      context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
      draw();
    }}

    function draw() {{
      context.clearRect(0, 0, width, height);
      context.fillStyle = "#10131a";
      context.fillRect(0, 0, width, height);

      const margin = {{ left: 64, right: 28, top: 28, bottom: 52 }};
      const innerWidth = Math.max(1, width - margin.left - margin.right);
      const innerHeight = Math.max(1, height - margin.top - margin.bottom);

      const xs = points.map(point => point.x).concat(djmixPoints.map(point => point.x));
      const ys = points.map(point => point.y).concat(djmixPoints.map(point => point.y));
      const minX = Math.min(...xs);
      const maxX = Math.max(...xs);
      const minY = Math.min(...ys);
      const maxY = Math.max(...ys);
      const spanX = maxX - minX || 1;
      const spanY = maxY - minY || 1;

      context.strokeStyle = "#293140";
      context.lineWidth = 1;
      context.fillStyle = "#9aa8ba";
      context.font = "12px system-ui, sans-serif";
      for (let index = 0; index <= 5; index++) {{
        const fraction = index / 5;
        const x = margin.left + innerWidth * fraction;
        const y = margin.top + innerHeight * fraction;
        context.beginPath();
        context.moveTo(x, margin.top);
        context.lineTo(x, margin.top + innerHeight);
        context.stroke();
        context.beginPath();
        context.moveTo(margin.left, y);
        context.lineTo(margin.left + innerWidth, y);
        context.stroke();
        context.fillText((minX + spanX * fraction).toFixed(1), x - 12, height - 24);
        context.save();
        context.translate(18, y + 12);
        context.rotate(-Math.PI / 2);
        context.fillText((minY + spanY * fraction).toFixed(1), 0, 0);
        context.restore();
      }}

      context.fillStyle = "#9aa8ba";
      context.textAlign = "center";
      context.fillText("UMAP 1", margin.left + innerWidth / 2, height - 8);
      context.save();
      context.translate(10, margin.top + innerHeight / 2);
      context.rotate(-Math.PI / 2);
      context.fillText("UMAP 2", 0, 0);
      context.restore();
      context.textAlign = "start";

      projectedMix = djmixPoints.map(point => {{
        const x = margin.left + ((point.x - minX) / spanX) * innerWidth;
        const y = margin.top + ((maxY - point.y) / spanY) * innerHeight;
        return {{ x, y, point }};
      }});
      if (projectedMix.length > 1) {{
        context.beginPath();
        context.moveTo(projectedMix[0].x, projectedMix[0].y);
        for (const item of projectedMix.slice(1)) {{
          context.lineTo(item.x, item.y);
        }}
        context.strokeStyle = "rgba(190, 198, 210, 0.12)";
        context.lineWidth = 1;
        context.stroke();
      }}
      projectedMix.forEach((item, index) => {{
        const isActive = index === activeMixIndex;
        if (isActive) {{
          context.beginPath();
          context.arc(item.x, item.y, 7, 0, Math.PI * 2);
          context.strokeStyle = "#fff1f3";
          context.lineWidth = 2;
          context.stroke();
        }}
        context.beginPath();
        context.arc(item.x, item.y, isActive ? 4 : 1.5, 0, Math.PI * 2);
        context.fillStyle = isActive ? "#ff5d73" : "rgba(190, 198, 210, 0.28)";
        context.fill();
      }});

      projected = points.map(point => {{
        const x = margin.left + ((point.x - minX) / spanX) * innerWidth;
        const y = margin.top + ((maxY - point.y) / spanY) * innerHeight;
        const isInDjmix = point.djmix_order !== null;
        const isActive = activeTrackIds.has(point.track_id);
        if (isActive) {{
          context.beginPath();
          context.arc(x, y, 11, 0, Math.PI * 2);
          context.strokeStyle = "#fff1f3";
          context.lineWidth = 2;
          context.stroke();
        }}
        context.beginPath();
        context.arc(x, y, isInDjmix ? 7 : 4.5, 0, Math.PI * 2);
        context.fillStyle = isActive ? "#ff5d73" : isInDjmix ? "#ffb44a" : "#69a5ff";
        context.fill();
        context.strokeStyle = isActive || isInDjmix ? "#fff1d6" : "rgba(220, 236, 255, 0.35)";
        context.lineWidth = isActive || isInDjmix ? 2 : 1;
        context.stroke();
        if (isInDjmix) {{
          context.save();
          context.font = "bold 11px system-ui, sans-serif";
          context.textAlign = "center";
          context.lineJoin = "round";
          context.lineWidth = 3;
          context.strokeStyle = "#10131a";
          context.strokeText(String(point.djmix_order), x, y - 11);
          context.fillStyle = isActive ? "#ff5d73" : "#ffcf83";
          context.fillText(String(point.djmix_order), x, y - 11);
          context.restore();
        }}
        return {{ x, y, point }};
      }});
    }}

    canvas.addEventListener("mousemove", event => {{
      const rect = canvas.getBoundingClientRect();
      const mouseX = event.clientX - rect.left;
      const mouseY = event.clientY - rect.top;
      let nearest = null;
      let nearestDistance = Infinity;

      for (const item of projected) {{
        const dx = item.x - mouseX;
        const dy = item.y - mouseY;
        const distance = dx * dx + dy * dy;
        if (distance < nearestDistance) {{
          nearestDistance = distance;
          nearest = item;
        }}
      }}

      if (nearest && nearestDistance <= 12 * 12) {{
        const point = nearest.point;
        const artist = point.artist ? `<br><span>${{escapedText(point.artist)}}</span>` : "";
        tooltip.innerHTML =
          `<strong>${{escapedText(point.name || "Untitled")}}</strong>` +
          `BPM: ${{escapedText(point.bpm)}}${{artist}}`;
        tooltip.style.display = "block";

        const tooltipWidth = tooltip.offsetWidth;
        const tooltipHeight = tooltip.offsetHeight;
        let left = event.clientX + 14;
        let top = event.clientY + 14;
        if (left + tooltipWidth > window.innerWidth - 8) left = event.clientX - tooltipWidth - 14;
        if (top + tooltipHeight > window.innerHeight - 8) top = event.clientY - tooltipHeight - 14;
        tooltip.style.left = `${{left}}px`;
        tooltip.style.top = `${{top}}px`;
        canvas.style.cursor = "pointer";
      }} else {{
        tooltip.style.display = "none";
        canvas.style.cursor = "default";
      }}
    }});

    canvas.addEventListener("mouseleave", () => {{
      tooltip.style.display = "none";
      canvas.style.cursor = "default";
    }});

    function updatePlaybackPosition() {{
      if (!youtubePlayer || !djmixTimeline.length) return;
      const currentTime = youtubePlayer.getCurrentTime();
      if (!Number.isFinite(currentTime)) return;

      let currentIndex = -1;
      for (let index = 0; index < djmixTimeline.length; index++) {{
        if (djmixTimeline[index].start_seconds > currentTime) break;
        currentIndex = index;
      }}
      let mixIndex = -1;
      for (let index = 0; index < djmixPoints.length; index++) {{
        if (djmixPoints[index].time_seconds > currentTime) break;
        mixIndex = index;
      }}

      if (currentIndex !== activeSetlistIndex || mixIndex !== activeMixIndex) {{
        activeSetlistIndex = currentIndex;
        activeMixIndex = mixIndex;
        activeTrackIds = new Set(
          currentIndex >= 0 ? djmixTimeline[currentIndex].track_ids : []
        );
        draw();
      }}

      const statusParts = [];
      if (currentIndex >= 0) {{
        const entry = djmixTimeline[currentIndex];
        statusParts.push(
          `Now playing ${{currentIndex + 1}}/${{djmixTimeline.length}}: ${{entry.title}}`
        );
      }}
      if (mixIndex >= 0) {{
        statusParts.push(`DJmix embedding at ${{formatTime(djmixPoints[mixIndex].time_seconds)}}`);
      }}
      syncStatus.textContent = statusParts.join(" · ") || "Waiting for DJmix playback.";
    }}

    if (youtubeVideoId) {{
      window.onYouTubeIframeAPIReady = function () {{
        youtubePlayer = new YT.Player("player", {{
          videoId: youtubeVideoId,
          playerVars: {{
            enablejsapi: 1,
            origin: window.location.origin,
            rel: 0
          }},
          events: {{
            onReady: function () {{
              syncStatus.textContent = "YouTube player ready.";
              updatePlaybackPosition();
              window.setInterval(updatePlaybackPosition, 250);
            }},
            onError: function (event) {{
              syncStatus.textContent = `YouTube player error: ${{event.data}}`;
            }}
          }}
        }});
      }};

      const youtubeApi = document.createElement("script");
      youtubeApi.src = "https://www.youtube.com/iframe_api";
      youtubeApi.onerror = function () {{
        syncStatus.textContent = "Could not load the YouTube IFrame API.";
      }};
      document.head.appendChild(youtubeApi);
    }}

    window.addEventListener("resize", resize);
    resize();
  </script>
</body>
</html>
"""

    destination = Path(output_path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(document, encoding="utf-8")
    print(f"Saved interactive visualization for {len(tracks)} tracks to {destination}")


create_html_visualization = create_visualization


def serve_html(output_path: Path, port: int) -> None:
    """Serve a generated HTML file over localhost and open it in a browser."""
    destination = output_path.expanduser().resolve()
    if not destination.is_file():
        raise FileNotFoundError(destination)

    handler = functools.partial(
        SimpleHTTPRequestHandler,
        directory=str(destination.parent),
    )
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    address = f"http://127.0.0.1:{server.server_port}/{destination.name}"
    print(f"Serving visualization at {address}")
    print("Press Ctrl+C to stop the server")
    webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping local server")
    finally:
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create an interactive HTML UMAP visualization of a rekordbox library."
    )
    parser.add_argument("--xml", type=Path, default=Path("data/musics.xml"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("music_library_umap.html"),
        help="output HTML path",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(__file__).resolve().parent / "models" / MODEL_NAME,
        help="path to the Discogs-EffNet model file",
    )
    parser.add_argument("--cache-dir", type=Path, help="embedding cache directory")
    parser.add_argument(
        "--wsl-paths",
        action="store_true",
        help="convert Windows paths in the XML to WSL mount paths",
    )
    parser.add_argument(
        "--random-state", type=int, default=42, help="UMAP random seed"
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="serve the generated HTML locally and open it in the default browser",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="localhost port used with --open",
    )
    parser.add_argument(
        "--youtube-link",
        type=str,
        help="YouTube URL or text file containing the URL",
    )
    parser.add_argument(
        "--setlist",
        type=Path,
        help="DJmix timestamp JSON used for track numbering and playback sync",
    )
    parser.add_argument(
        "--mix-audio",
        type=Path,
        default=Path("data/DJmix/20261216/20261216_wav.wav"),
        help="DJmix audio file to embed in fixed-duration windows",
    )
    parser.add_argument(
        "--embedding-interval",
        type=float,
        default=1.0,
        help="DJmix embedding update interval in seconds",
    )
    args = parser.parse_args()

    if not args.model.expanduser().is_file():
        parser.error(f"Discogs-EffNet model file not found: {args.model}")
    if not args.mix_audio.expanduser().is_file():
        parser.error(f"DJmix audio file not found: {args.mix_audio}")
    if not np.isfinite(args.embedding_interval) or args.embedding_interval <= 0:
        parser.error("--embedding-interval must be a finite positive number")

    library = MusicLibrary.from_xml(
        args.xml,
        wsl_paths=args.wsl_paths,
        exclude_duration_seconds_or_less=-1,
    )
    extractor = DiscogsEffNetExtractor(args.model, cache_dir=args.cache_dir)
    tracks, embeddings = collect_embeddings(library, extractor)
    skipped_count = len(library) - len(tracks)
    if skipped_count:
        print(
            f"Skipped {skipped_count} of {len(library)} tracks; "
            f"plotting the remaining {len(tracks)}.",
            file=sys.stderr,
        )
    djmix_start_times, djmix_embedding_values = extractor.extract_window_embeddings(
        args.mix_audio,
        step_seconds=args.embedding_interval,
    )
    djmix_embeddings = np.asarray(djmix_embedding_values, dtype=np.float32)
    if djmix_embeddings.ndim != 2 or djmix_embeddings.shape[0] == 0:
        raise ValueError("DJmix window extraction produced no embeddings")
    if djmix_embeddings.shape[1] != embeddings.shape[1]:
        raise ValueError(
            "Track and DJmix embedding dimensions do not match: "
            f"{embeddings.shape[1]} != {djmix_embeddings.shape[1]}"
        )
    print(
        f"Extracted {len(djmix_embeddings)} DJmix audio embeddings at "
        f"{args.embedding_interval:g}-second intervals."
    )

    youtube_link_source = args.youtube_link
    if youtube_link_source is None:
        default_link_file = Path("data/DJmix/20261216/youtube_link.txt")
        youtube_link_source = default_link_file if default_link_file.is_file() else None

    youtube_video_id = None
    if youtube_link_source is not None:
        source_path = Path(youtube_link_source).expanduser()
        if source_path.is_file():
            link_text = source_path.read_text(encoding="utf-8").strip()
        else:
            link_text = youtube_link_source
        youtube_video_id = extract_youtube_video_id(link_text)

    setlist_path = args.setlist
    if setlist_path is None:
        default_setlist = Path("data/DJmix/20261216/timestamps.json")
        setlist_path = default_setlist if default_setlist.is_file() else None
    setlist = load_djmix_setlist(setlist_path)
    djmix_track_order, unmatched_titles = match_djmix_tracks(tracks, setlist)
    if unmatched_titles:
        print(
            f"{len(unmatched_titles)} of {len(setlist)} DJmix setlist tracks "
            "were not found in the music library: "
            + ", ".join(unmatched_titles),
            file=sys.stderr,
        )

    create_visualization(
        tracks,
        embeddings,
        args.output,
        random_state=args.random_state,
        youtube_video_id=youtube_video_id,
        setlist=setlist,
        djmix_track_order=djmix_track_order,
        djmix_start_times=djmix_start_times,
        djmix_embeddings=djmix_embeddings,
    )
    if args.open:
        serve_html(args.output, args.port)


if __name__ == "__main__":
    main()

"""Read sampled frames from a video, each with its true timestamp."""
from pathlib import Path

import av

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}


def list_videos(folder):
    """All videos in a folder. The file name without extension is the video ID."""
    folder = Path(folder)
    if not folder.is_dir():
        raise SystemExit(f"Video folder not found: {folder}")
    videos = sorted(p for p in folder.iterdir()
                    if p.suffix.lower() in VIDEO_EXTENSIONS and not p.name.startswith("."))
    if not videos:
        raise SystemExit(f"No videos found in {folder}")
    return videos


def sample_frames(path, fps):
    """Yield (time_s, PIL image) about `fps` times per second.

    The time comes from the frame's own presentation timestamp (PTS), not from
    frame_number / fps, so it stays right when the frame rate varies. We subtract
    the first frame's PTS so that 0.0 is always the start of the clip.
    """
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"  # decode on several CPU cores
        first_pts = None
        next_sample = 0  # number of the next sampling slot
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            if first_pts is None:
                first_pts = frame.pts
            time_s = float((frame.pts - first_pts) * stream.time_base)
            if time_s + 1e-6 >= next_sample / fps:
                yield time_s, frame.to_image()
                next_sample = int((time_s + 1e-6) * fps) + 1


def frame_at(path, wanted_s):
    """Return the last frame whose timestamp is <= wanted_s (used for checking)."""
    best = None
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        first_pts = None
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            if first_pts is None:
                first_pts = frame.pts
            if float((frame.pts - first_pts) * stream.time_base) > wanted_s + 1e-3:
                break
            best = frame
    return best.to_image()

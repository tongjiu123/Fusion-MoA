"""Decode bounded media using the existing system Python's Pillow/OpenCV packages."""

import io
import json
import math
import sys
import tempfile
import warnings


def sample_indices(count, fps):
    """Mirror the configured qwen3_vl fps/min/max and inclusive-linspace rule."""
    sampled = min(max(int(count / fps * 2), 4), 8, count)
    step = (count - 1) / max(1, sampled - 1)
    indices = [round(i * step) for i in range(sampled)]
    indices[-1] = count - 1
    return indices


def inspect_media(data, mime, limits):
    if mime in ("image/png", "image/jpeg"):
        from PIL import Image
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as image:
                width, height = image.size
                expected = {"image/png": "PNG", "image/jpeg": "JPEG"}[mime]
                if image.format != expected or width * height > limits["image_max_pixels"]:
                    raise ValueError("image format or dimensions")
                if getattr(image, "n_frames", 1) != 1:
                    raise ValueError("animated images are unsupported")
                image.verify()
            with Image.open(io.BytesIO(data)) as image:
                image.load()
        return {"ok": True, "width": width, "height": height, "mime": mime}
    if mime != "video/mp4" or len(data) < 12 or data[4:8] != b"ftyp":
        raise ValueError("unsupported container")
    import cv2
    with tempfile.NamedTemporaryFile(suffix=".mp4", prefix="fusion-media-") as source:
        source.write(data)
        source.flush()
        video = cv2.VideoCapture(source.name)
        try:
            if not video.isOpened():
                raise ValueError("video open failed")
            width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
            count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = float(video.get(cv2.CAP_PROP_FPS))
            if not math.isfinite(fps) or fps <= 0 or count <= 0:
                raise ValueError("invalid video timing")
            duration = count / fps
            if not (0 < width <= limits["video_max_width"]
                    and 0 < height <= limits["video_max_height"]
                    and 0 < duration <= limits["video_max_seconds"]):
                raise ValueError("video dimensions or duration")
            # These are probe samples, not evidence of the model's actual inputs.
            indices = sample_indices(count, fps)
            for index in indices:
                video.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = video.read()
                if not ok or frame.shape[:2] != (height, width):
                    raise ValueError("video frame cannot be decoded")
            return {"ok": True, "width": width, "height": height, "duration": duration,
                    "source_frames": count, "fps": fps, "sampled_frames": len(indices),
                    "sampling_source": "probe", "sampled_indices": indices,
                    "sampled_times": [round(index / fps, 6) for index in indices], "mime": mime}
        finally:
            video.release()


def convert_media(data, limits, *, allow_animation=True):
    """Turn a format the Executor cannot take into one it can.

    An animated GIF or WebP becomes an MP4 so it rides the video path that already exists
    (D12 runs with video:1 and num_frames:16, so vLLM does the frame sampling itself); a
    still GIF/WebP/BMP becomes a PNG and stays an image. Everything happens in this
    subprocess, which is where the risky decoding already lives.
    """
    import base64
    import os
    import subprocess
    from PIL import Image
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(io.BytesIO(data)) as image:
            source = image.format
            width, height = image.size
            animated = getattr(image, "n_frames", 1) > 1
            if animated and not allow_animation:
                return {"ok": True, "skip_animation": True}
            if width * height > limits["image_max_pixels"]:
                raise ValueError("image dimensions")
            if not animated:
                still = io.BytesIO()
                image.convert("RGB").save(still, format="PNG")
                payload = still.getvalue()
                if len(payload) > limits["image_max_bytes"]:
                    raise ValueError("converted image exceeds the byte limit")
                return {"ok": True, "mime": "image/png", "source_format": source,
                        "animated": False, "width": width, "height": height,
                        "data": base64.b64encode(payload).decode()}
    # Animated: Pillow extracts the frames and ffmpeg only assembles them. Handing the
    # original container to ffmpeg fails on animated WebP ("image data not found"), and
    # going through PNG frames works for anything Pillow can open.
    from PIL import ImageSequence
    with tempfile.TemporaryDirectory(prefix="fusion-media-convert-") as directory:
        dst = os.path.join(directory, "out.mp4")
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as animation:
                per_frame_ms = animation.info.get("duration") or 100
                fps = max(1.0, min(30.0, 1000.0 / max(per_frame_ms, 1)))
                budget = int(fps * limits["video_max_seconds"])
                count = 0
                for frame in ImageSequence.Iterator(animation):
                    if count >= budget:
                        break
                    frame.convert("RGB").save(
                        os.path.join(directory, "f%05d.png" % count), format="PNG")
                    count += 1
        if count < 2:
            raise ValueError("animation has fewer than two readable frames")
        scale = ("scale='min(%d,iw)':'min(%d,ih)':force_original_aspect_ratio=decrease"
                 % (limits["video_max_width"], limits["video_max_height"]))
        done = subprocess.run(
            ["ffmpeg", "-nostdin", "-loglevel", "error",
             "-framerate", "%.3f" % fps, "-i", os.path.join(directory, "f%05d.png"),
             "-frames:v", str(count), "-an",
             "-vf", scale + ",pad=ceil(iw/2)*2:ceil(ih/2)*2",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-y", dst],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30, check=False)
        if done.returncode != 0 or not os.path.exists(dst):
            raise ValueError("ffmpeg could not assemble the animation: %s"
                             % done.stderr.decode("utf-8", "replace")[:80])
        payload = open(dst, "rb").read()
    if not payload or len(payload) > limits["video_max_bytes"]:
        raise ValueError("converted video exceeds the byte limit")
    return {"ok": True, "mime": "video/mp4", "source_format": source, "animated": True,
            "width": width, "height": height,
            "data": base64.b64encode(payload).decode()}


def main():
    try:
        mime = sys.argv[1]
        limits = json.loads(sys.argv[2])
        limit = limits["image_max_bytes"] if mime.startswith("image/") else limits["video_max_bytes"]
        data = sys.stdin.buffer.read(limit + 1)
        if not data or len(data) > limit:
            raise ValueError("media size")
        mode = sys.argv[3] if len(sys.argv) > 3 else None
        if mode in ("convert", "convert_still_only"):
            result = convert_media(data, limits, allow_animation=mode == "convert")
        else:
            result = inspect_media(data, mime, limits)
    except ImportError:
        print(json.dumps({"ok": False, "error": "decoder_unavailable"}))
        return 3
    except Exception as exc:
        # Pass the reason up. Swallowing it produced one generic "media cannot be decoded"
        # for every cause, and a caller hitting a mislabelled JPEG spent two days believing
        # the service did not support animated images.
        print(json.dumps({"ok": False, "error": "invalid_media", "reason": str(exc)[:120]}))
        return 2
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())

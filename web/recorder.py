
import cv2
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

from web.storage import init_db, save_recording


ROOT = Path(__file__).resolve().parent
RECORDINGS_DIR = ROOT / "recordings"

RECORD_FPS = 10
SEGMENT_SECONDS = 60
MAX_FRAMES = RECORD_FPS * SEGMENT_SECONDS


class SegmentRecorder:

    def __init__(self, camera_id):
        self.camera_id = camera_id

        self.writer = None
        self.file_path = None
        self.temp_path = None

        self.started_at = None
        self.started_mono = None
        self.last_seen = None

        self.frame_count = 0
        self.last_frame = None
        self.frame_size = None

        init_db()

    def _start_segment(self, frame, now):
        self.started_at = datetime.now(timezone.utc)
        self.started_mono = now
        self.last_seen = now

        local_time = self.started_at.astimezone()

        date_folder = local_time.strftime("%Y-%m-%d")

        filename = (
            local_time.strftime("%H-%M-%S-%f")
            + "_" + uuid4().hex[:6] + ".mp4"
        )

        folder = (
            RECORDINGS_DIR
            / f"camera_{self.camera_id:02d}"
            / date_folder
        )

        folder.mkdir(parents=True, exist_ok=True)

        self.file_path = folder / filename
        self.temp_path = folder / (
            self.file_path.stem + ".partial.mp4"
        )

        height, width = frame.shape[:2]
        self.frame_size = (width, height)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        self.writer = cv2.VideoWriter(
            str(self.temp_path),
            fourcc,
            RECORD_FPS,
            self.frame_size
        )

        if not self.writer.isOpened():
            self.writer.release()
            self.writer = None

            raise RuntimeError(
                "Unable to create recording file"
            )

        self.frame_count = 0
        self.last_frame = frame.copy()

        print(
            f"[CAM {self.camera_id:02d}] "
            f"Recording started: {filename}"
        )

        self._write_frame(frame)

    def _write_frame(self, frame):
        self.writer.write(frame)
        self.frame_count += 1

    def write(self, frame):
        now = time.monotonic()

        if self.writer is None:
            self._start_segment(frame, now)
            return

        height, width = frame.shape[:2]

        # Mulai segmen baru jika stream terputus
        # cukup lama atau resolusi kamera berubah.
        if (
            now - self.last_seen > 2
            or self.frame_size != (width, height)
        ):
            print(
                f"[CAM {self.camera_id:02d}] "
                f"Segment interrupted | "
                f"Gap: {now - self.last_seen:.2f}s | "
                f"Old resolution: {self.frame_size} | "
                f"New resolution: {(width, height)} | "
                f"Frames: {self.frame_count}"
            )

            self.close()
            self._start_segment(frame, now)
            return

        self.last_seen = now

        elapsed = now - self.started_mono
        target_frame = int(elapsed * RECORD_FPS)

        # Rotasi setiap 60 detik.
        if target_frame >= MAX_FRAMES:

            while self.frame_count < MAX_FRAMES:
                self._write_frame(self.last_frame)

            self.close()
            self._start_segment(frame, now)
            return

        # Pertahankan timing video jika FPS kamera
        # berubah selama proses inferensi.
        if target_frame >= self.frame_count:

            while self.frame_count < target_frame:
                self._write_frame(self.last_frame)

            self._write_frame(frame)

        self.last_frame = frame.copy()

    def close(self):
        if self.writer is None:
            return

        writer = self.writer
        self.writer = None
        writer.release()

        if self.frame_count == 0:
            self.temp_path.unlink(missing_ok=True)
            return

        duration = self.frame_count / RECORD_FPS

        ended_at = self.started_at + timedelta(
            seconds=duration
        )

        if (
            not self.temp_path.exists()
            or self.temp_path.stat().st_size == 0
        ):
            raise RuntimeError(
                "Recording file is empty"
            )

        self.temp_path.replace(self.file_path)

        file_size = self.file_path.stat().st_size

        save_recording(
            camera_id=self.camera_id,
            file_path=self.file_path.relative_to(
                ROOT
            ).as_posix(),
            start_time=self.started_at.isoformat(),
            end_time=ended_at.isoformat(),
            duration=duration,
            fps=RECORD_FPS,
            frame_count=self.frame_count,
            file_size=file_size
        )

        print(
            f"[CAM {self.camera_id:02d}] "
            f"Recording saved | "
            f"Duration: {duration:.1f}s | "
            f"Size: {file_size / 1024**2:.2f} MB"
        )

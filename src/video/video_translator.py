"""
Video sign translation with subtitle and summary generation.

Reuses existing HandDetector, SignPredictor, and WordBuilder.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import cv2

from src.detection.hand_detector import HandDetector
from src.inference.predict import SignPredictor, MODEL_PATH
from src.translation.word_builder import WordBuilder


@dataclass
class SubtitleEntry:
    """One subtitle cue aligned to a video frame."""

    frame_index: int
    timestamp_sec: float
    prediction: str
    confidence: float
    sentence: str


@dataclass
class VideoTranslationResult:
    """Output of a completed video translation run."""

    final_sentence: str
    subtitles: list[SubtitleEntry] = field(default_factory=list)
    frames_processed: int = 0
    subtitle_path: str | None = None
    summary_path: str | None = None


class VideoTranslator:
    """
    Process a video file frame-by-frame and build a translated sentence.

    Also records per-frame subtitles and can export SRT + summary files.
    """

    def __init__(self, model_path: str = MODEL_PATH) -> None:
        self.predictor = SignPredictor(model_path)
        self.detector = HandDetector()
        self.builder = WordBuilder()
        self.subtitles: list[SubtitleEntry] = []

    def reset(self) -> None:
        """Clear builder state and subtitle list for a new run."""
        self.builder.clear()
        self.subtitles.clear()

    def process_frame(self, frame, frame_index: int, fps: float) -> tuple:
        """Detect hand, predict sign, update sentence; return annotated frame."""
        frame, landmarks = self.detector.detect_hand(frame)
        prediction = "no hand"
        confidence = 0.0

        if len(landmarks) == 21:
            prediction, confidence = self.predictor.predict_landmarks(landmarks)
            self.builder.update(prediction)

        timestamp = frame_index / fps if fps > 0 else 0.0
        self.subtitles.append(
            SubtitleEntry(
                frame_index=frame_index,
                timestamp_sec=timestamp,
                prediction=prediction,
                confidence=confidence,
                sentence=self.builder.current_text,
            )
        )
        return frame, prediction, confidence

    def generate_srt(self, output_path: str | Path) -> str:
        """Write subtitles in SRT format."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        lines: list[str] = []
        cue_index = 1
        last_sentence = ""

        for entry in self.subtitles:
            if entry.sentence == last_sentence:
                continue
            last_sentence = entry.sentence
            if not entry.sentence.strip():
                continue

            start = _format_srt_time(entry.timestamp_sec)
            end = _format_srt_time(entry.timestamp_sec + 1.0)
            lines.append(str(cue_index))
            lines.append(f"{start} --> {end}")
            lines.append(entry.sentence)
            lines.append("")
            cue_index += 1

        path.write_text("\n".join(lines), encoding="utf-8")
        return str(path)

    def generate_summary(self, output_path: str | Path) -> str:
        """Write a plain-text translation summary."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        summary = (
            "AI HAND SIGN TRANSLATOR — VIDEO SUMMARY\n"
            "=" * 40 + "\n\n"
            f"Final Translation:\n{self.builder.current_text.strip() or '(empty)'}\n\n"
            f"Frames Processed: {len(self.subtitles)}\n"
            f"Subtitle Cues   : {len({e.sentence for e in self.subtitles if e.sentence.strip()})}\n"
        )
        path.write_text(summary, encoding="utf-8")
        return str(path)

    def translate_video(
        self,
        video_path: str,
        output_dir: str = "history/video_output",
        show_preview: bool = True,
    ) -> VideoTranslationResult:
        """
        Full video translation pipeline.

        Opens the video, processes every frame, optionally shows a preview
        window (press Q to stop early), and exports subtitle + summary files.
        """
        if not os.path.isfile(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")

        self.reset()
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frame_index = 0
        window = "Video Translation"

        try:
            while True:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break

                frame, prediction, confidence = self.process_frame(frame, frame_index, fps)
                frame_index += 1

                if show_preview:
                    cv2.putText(
                        frame,
                        f"{prediction} ({confidence:.1f}%)",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2,
                    )
                    cv2.putText(
                        frame,
                        f"Text: {self.builder.current_text}",
                        (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 0, 0),
                        2,
                    )
                    cv2.imshow(window, frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        finally:
            cap.release()
            if show_preview:
                cv2.destroyAllWindows()

        stem = Path(video_path).stem
        out = Path(output_dir)
        srt_path = self.generate_srt(out / f"{stem}.srt")
        summary_path = self.generate_summary(out / f"{stem}_summary.txt")

        return VideoTranslationResult(
            final_sentence=self.builder.current_text.strip(),
            subtitles=self.subtitles,
            frames_processed=frame_index,
            subtitle_path=srt_path,
            summary_path=summary_path,
        )


def _format_srt_time(seconds: float) -> str:
    """Convert seconds to SRT timestamp HH:MM:SS,mmm."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"

import os
import ffmpeg
import numpy as np

from django.conf import settings
from pydub import AudioSegment, silence
from moviepy import VideoFileClip
import cv2

def remove_audio(input_video, PROCESSED_FOLDER):
    input_stream = ffmpeg.input(input_video)
    base_name = os.path.splitext(os.path.basename(input_video))[0]
    output_video = os.path.join(
        PROCESSED_FOLDER, f"{base_name}_no_audio.mp4"
    )
    output_stream = ffmpeg.output(
        input_stream, output_video, c="copy", an=None
    )
    ffmpeg.run(output_stream, overwrite_output=True)
    return output_video


def merge_audio_with_silent_video(silent_video, input_audio, output_video):
    input_video = ffmpeg.input(silent_video)
    input_audio = ffmpeg.input(input_audio)
    output_stream = ffmpeg.output(
        input_video,
        input_audio,
        output_video,
        vcodec="copy",
        acodec="aac",
        strict="experimental",
    )
    ffmpeg.run(output_stream, overwrite_output=True)

def detect_non_silent_regions(audio, silence_thresh=-60, min_silence_len=1000):
    silent_ranges = silence.detect_silence(
        audio,
        min_silence_len=min_silence_len,
        silence_thresh=silence_thresh,
    )

    silent_ranges = [
        (start / 1000, stop / 1000) for start, stop in silent_ranges
    ]

    non_silent_ranges = []
    start = 0

    for start_time, end_time in silent_ranges:
        if start_time > start:
            non_silent_ranges.append((start, start_time))
        start = end_time

    if start < len(audio) / 1000:
        non_silent_ranges.append((start, len(audio) / 1000))

    return non_silent_ranges

def detect_face_intervals(video_path):
    clip = VideoFileClip(video_path)
    face_intervals = []

    duration = clip.duration
    face_detected = None
    start_time = 0

    buffer_size = 7
    buffer = []

    # OpenCV face detector
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    def process_frame(frame, t):
        nonlocal face_detected, start_time, buffer

        # frame is already RGB from moviepy
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60)
        )

        buffer.append(len(faces) > 0)
        if len(buffer) > buffer_size:
            buffer.pop(0)

        detected = np.mean(buffer) > 0.25

        if detected:
            if face_detected is False or face_detected is None:
                if face_detected is False:
                    face_intervals.append(
                        (start_time, t - start_time, 0)
                    )
                start_time = t
                face_detected = True
        else:
            if face_detected is True or face_detected is None:
                if face_detected is True:
                    face_intervals.append(
                        (start_time, t - start_time, 1)
                    )
                start_time = t
                face_detected = False

    for t, frame in clip.iter_frames(
        fps=1, with_times=True, dtype="uint8"
    ):
        process_frame(frame, t)

    if face_detected is not None:
        face_intervals.append(
            (start_time, duration - start_time, 1 if face_detected else 0)
        )

    return face_intervals

def merge_intervals(intervals, gap=1):
    if not intervals:
        return []

    intervals.sort(key=lambda x: x[0])
    merged = []

    current_start, current_duration, current_val = intervals[0]
    current_end = current_start + current_duration

    for start, duration, val in intervals[1:]:
        if val == current_val and start <= current_end + gap:
            current_end = max(current_end, start + duration)
        else:
            merged.append(
                (current_start, current_end - current_start, current_val)
            )
            current_start = start
            current_end = start + duration
            current_val = val

    merged.append(
        (current_start, current_end - current_start, current_val)
    )

    return merged

def split_video(video_path, face_intervals, output_prefix):
    split_files = []
    for i, (start, duration, value) in enumerate(face_intervals):
        output_path = f"{output_prefix}_fiv-{value}_{i}.mp4"
        ffmpeg.input(video_path, ss=start, t=duration).output(
            output_path
        ).run(overwrite_output=True)
        split_files.append(output_path)
    return split_files


def split_audio(audio_path, face_intervals, output_prefix):
    audio = AudioSegment.from_wav(audio_path)
    split_files = []

    for i, (start, duration, value) in enumerate(face_intervals):
        output_path = f"{output_prefix}_fiv-{value}_{i}.wav"
        end = start + duration
        audio[start * 1000 : end * 1000].export(
            output_path, format="wav"
        )
        split_files.append(output_path)

    return split_files

def process_videos(final, utc_str, PROCESSED_FOLDER):
    input_files = []

    for video in final:
        try:
            probe = ffmpeg.probe(video)
            if probe["streams"][0]["duration"] != "N/A":
                input_files.append(video)
        except ffmpeg.Error:
            continue

    if not input_files:
        return None

    concat_file_path = os.path.join(
        PROCESSED_FOLDER, f"merged_final_video_{utc_str}.mp4"
    )

    with open("input_files.txt", "w") as f:
        for file in input_files:
            f.write(f"file '{file}'\n")

    ffmpeg.input(
        "input_files.txt", format="concat", safe=0
    ).output(concat_file_path, c="copy").run()

    return concat_file_path

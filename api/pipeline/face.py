import numpy as np
from moviepy import VideoFileClip
import mediapipe as mp
import numpy as np
import os
from django.conf import settings
import cv2

def detect_face_intervals(video_path):
    clip = VideoFileClip(video_path)
    face_intervals = []

    duration = clip.duration
    face_detected = None
    start_time = 0

    buffer_size = 7
    buffer = []

    mp_face_detection = mp.solutions.face_detection

    with mp_face_detection.FaceDetection(
        model_selection=0,
        min_detection_confidence=0.6,
    ) as detector:

        def process_frame(frame, t):
            nonlocal face_detected, start_time, buffer

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = detector.process(rgb)

            detected_faces = (
                result.detections is not None
                and len(result.detections) > 0
            )

            buffer.append(detected_faces)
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
            (
                start_time,
                duration - start_time,
                1 if face_detected else 0,
            )
        )

    clip.close()
    return face_intervals


def merge_intervals(intervals, gap=1.0, min_duration=0.3):
    
    if not intervals:
        return []

    intervals = sorted(intervals, key=lambda x: x[0])

    merged = []

    cur_start, cur_dur, cur_val = intervals[0]
    cur_end = cur_start + cur_dur

    for start, duration, val in intervals[1:]:
        end = start + duration

        if val == cur_val and start <= cur_end + gap:
            cur_end = max(cur_end, end)
        else:
            if (cur_end - cur_start) >= min_duration:
                merged.append((cur_start, cur_end - cur_start, cur_val))

            cur_start, cur_end, cur_val = start, end, val

    if (cur_end - cur_start) >= min_duration:
        merged.append((cur_start, cur_end - cur_start, cur_val))

    return merged



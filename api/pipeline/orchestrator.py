import os
import time
import subprocess
from django.conf import settings
from pydub import AudioSegment
import logging
import sys
import shutil

DEBUG_PIPELINE = getattr(settings, "DEBUG_PIPELINE", False)

logger = logging.getLogger("edu_sync.pipeline")

WAV2LIP_PYTHON = os.path.join(settings.BASE_DIR, "wav2lip_env", "Scripts", "python.exe")

if DEBUG_PIPELINE:
    logger.setLevel(logging.DEBUG)
else:
    logger.setLevel(logging.INFO)

if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] %(message)s"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)


WAV2LIP_DIR = os.path.join(
    settings.BASE_DIR,
    "api",
    "pipeline",
    "wav2lip",
)

INFERENCE_SCRIPT = os.path.join(WAV2LIP_DIR, "inference.py")
CHECKPOINT_PATH = os.path.join(
    WAV2LIP_DIR,
    "checkpoints",
    "wav2lip_gan.pth",
)


from .audio import (
    convert_mp4_to_wav,
    detect_non_silent_regions,
    transcribe_audio,
    text_to_speech_from_text,
    translate_text_file,
)
from .video import (
    remove_audio,
    merge_audio_with_silent_video,
    split_video,
    split_audio,
    process_videos,
)
from .face import detect_face_intervals, merge_intervals
from .utils import find_file

UPLOAD_FOLDER = os.path.join(settings.MEDIA_ROOT, "uploads")
PROCESSED_FOLDER = os.path.join(settings.MEDIA_ROOT, "processed")
TRANSCRIPTIONS_FOLDER = os.path.join(settings.MEDIA_ROOT, "transcriptions")
PROCESSING_FOLDER = os.path.join(settings.MEDIA_ROOT, "processing")

os.makedirs(PROCESSED_FOLDER, exist_ok=True)
os.makedirs(TRANSCRIPTIONS_FOLDER, exist_ok=True)


def process_video_main(
    file_path: str,
    sr_lang: str,
    dest_lang: str,
    utc_str: str,
):
    JOB_TMP_DIR = None
    try:
        JOB_TMP_DIR = os.path.join(PROCESSING_FOLDER, utc_str)
        os.makedirs(JOB_TMP_DIR, exist_ok=True)
        logger.info(f"Created temp job directory: {JOB_TMP_DIR}")
        logger.info("[+] Starting video pipeline")
        logger.info(f"Input file: {file_path}")
        logger.info(f"Languages: {sr_lang} → {dest_lang}")


        t0 = time.time()
        transcription_text = []

        logger.info("Detecting faces")
        face_intervals = detect_face_intervals(file_path)
        merged_intervals = merge_intervals(face_intervals)
        num_seg = len(merged_intervals)

        logger.debug(f"Face intervals: {merged_intervals}")
        logger.info(f"Detected {num_seg} segments")

        logger.info("Extracting audio")
        audio_file_path = convert_mp4_to_wav(file_path, JOB_TMP_DIR)

        if audio_file_path is None:
            logger.error("Audio extraction failed")
            raise RuntimeError("Failed to convert video to audio")

        audio = AudioSegment.from_wav(audio_file_path)

        logger.info("Detecting non-silent regions")
        non_silent_regions = detect_non_silent_regions(audio)
        logger.debug(f"Non-silent regions: {non_silent_regions}")

        translated_audio_segments = []

        for idx, (start, end) in enumerate(non_silent_regions):
            logger.debug(f"Processing chunk {idx}: {start}s → {end}s")

            chunk = audio[start * 1000 : end * 1000]
            chunk_path = os.path.join(JOB_TMP_DIR, f"chunk_{idx}.wav")
            chunk.export(chunk_path, format="wav")

            transcription = transcribe_audio(chunk_path, sr_lang)
            transcription_text.append(transcription)

            if not transcription:
                logger.debug("Empty transcription, skipping")
                continue

            translated_text, _ = translate_text_file(
                transcription, dest_lang, sr_lang
            )

            if not translated_text:
                logger.debug("Empty translation, skipping")
                continue

            translated_audio_path = text_to_speech_from_text(
                translated_text, lang=dest_lang, pitch_change=0
            )

            translated_audio_segment = AudioSegment.from_file(
                translated_audio_path
            )

            translated_audio_segments.append((start, translated_audio_segment))

        # ===============================
        # 4. OVERLAY AUDIO
        # ===============================
        logger.info("Overlaying translated audio")
        final_audio = AudioSegment.silent(duration=len(audio))

        for start, segment in translated_audio_segments:
            final_audio = final_audio.overlay(
                segment, position=start * 1000
            )

        final_audio_path = os.path.join(
            JOB_TMP_DIR, f"trans_{utc_str}.wav"
        )
        final_audio.export(final_audio_path, format="wav")

        # ===============================
        # 5. REMOVE ORIGINAL AUDIO
        # ===============================
        logger.info("Removing original audio")
        silent_video_path = remove_audio(file_path, JOB_TMP_DIR)

        if not silent_video_path:
            logger.error("Failed to remove original audio")
            raise RuntimeError("Failed to remove audio from video")

        # ===============================
        # 6. SPLIT VIDEO & AUDIO
        # ===============================
        logger.info("Splitting video/audio by face intervals")

        vid_chunks = split_video(
            silent_video_path, merged_intervals,
            os.path.join(JOB_TMP_DIR, f"vidChunk_{utc_str}")
        )

        aud_chunks = split_audio(
            final_audio_path, merged_intervals,
            os.path.join(JOB_TMP_DIR, f"audChunk_{utc_str}")
        )

        # ===============================
        # 7. WAV2LIP / MERGE
        # ===============================
        logger.info("Running Wav2Lip per segment")
        final_segments = []

        for i in range(num_seg):
            chunk_out = os.path.join(
                JOB_TMP_DIR, f"chunk_{i}_{utc_str}.mp4"
            )

            if merged_intervals[i][2] == 1:
                logger.debug(f"Segment {i}: Face detected → Wav2Lip")
                
                cmd = [
                    WAV2LIP_PYTHON,
                    INFERENCE_SCRIPT,
                    "--checkpoint_path", CHECKPOINT_PATH,
                    "--face", vid_chunks[i],
                    "--audio", aud_chunks[i],
                    "--face_det_batch_size", "16",
                    "--outfile", chunk_out,
                ]
                
                process = subprocess.Popen(
                    cmd,
                    cwd=WAV2LIP_DIR,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )

                for line in process.stdout:
                    logger.info("[Wav2Lip] " + line.strip())

                return_code = process.wait()

                if return_code != 0:
                    raise RuntimeError("Wav2Lip inference failed")


                if process.returncode != 0:
                    logger.error("Wav2Lip failed")
                    logger.error("Command: " + " ".join(cmd))
                    logger.error("STDOUT:\n" + process.stdout)
                    logger.error("STDERR:\n" + process.stderr)
                    raise RuntimeError("Wav2Lip inference failed")


            else:
                logger.debug(f"Segment {i}: No face → Simple merge")
                merge_audio_with_silent_video(
                    vid_chunks[i], aud_chunks[i], chunk_out
                )

            final_segments.append(chunk_out)

        # ===============================
        # 8. CONCAT FINAL VIDEO
        # ===============================
        logger.info("Concatenating final video")
        final_video_tmp_path = process_videos(
            final_segments, utc_str, JOB_TMP_DIR
        )
        
        final_video_path = os.path.join(
            PROCESSED_FOLDER,
            f"merged_final_video_{utc_str}.mp4"
        )

        os.replace(final_video_tmp_path, final_video_path)

        logger.info(f"Final Video Path: {final_video_path}")
        

        logger.info("Saving transcription")
        transcription_file_path = os.path.join(
            TRANSCRIPTIONS_FOLDER, f"{utc_str}_transcription.txt"
        )
        
        

        with open(transcription_file_path, "w") as f:
            for line in transcription_text:
                f.write(line + "\n")
                
        

        logger.info(
            f"Pipeline finished in {time.time() - t0:.2f}s"
        )
        

        return {
            "vid_status": "done",
            "video_path": final_video_path,
            "transcription_path": transcription_file_path,
            "transcription": transcription_text,
        }
    except Exception as e:
        logging.error(f"[Pipeline] {e}")
        return {
            "vid_status": "error",
            "video_path": None,
            "transcription_path": None,
            "transcription": None,
        }
    finally:
        if JOB_TMP_DIR and os.path.exists(JOB_TMP_DIR):
            try:
                shutil.rmtree(JOB_TMP_DIR)
                logger.info(f"Deleted temp job directory: {JOB_TMP_DIR}")
            except Exception as e:
                logger.warning(f"Cleanup failed for {JOB_TMP_DIR}: {e}")

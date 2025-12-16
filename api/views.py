import logging
import threading
from django.conf import settings
from rest_framework.views import APIView
from rest_framework.response import Response

from .models import VideoJob
from .pipeline.orchestrator import process_video_main
from django.http import FileResponse, Http404
from django.core.files import File
import os

VIDEO_API_DEBUG = getattr(settings, "VIDEO_API_DEBUG", False)

logger = logging.getLogger("edu_sync.api.video")

logger.setLevel(logging.DEBUG if VIDEO_API_DEBUG else logging.INFO)

if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)


class UploadVideoView(APIView):
    def post(self, request):
        logger.info("Received video upload request")

        video = request.FILES.get("video")
        sr_lang = request.data.get("sr_lang")
        dest_lang = request.data.get("dest_lang", "bn")

        if not video:
            logger.warning("No video file provided")
            return Response({"error": "Video file required"}, status=400)

        job = VideoJob.objects.create(input_video=video)
        logger.info(f"Job created with ID={job.id}")

        def background():
            logger.info(f"Job {job.id}: processing started")
            job.status = "processing"
            job.save(update_fields=["status"])

            try:
                result = process_video_main(
                    job.input_video.path,
                    sr_lang,
                    dest_lang,
                    str(job.id)
                )

                if result.get("vid_status") != "done":
                    raise RuntimeError("Pipeline failed")

                output_path = result["video_path"]
                txt = result["transcription"]

                if not output_path or not os.path.exists(output_path):
                    raise FileNotFoundError("Final video not found")

                with open(output_path, "rb") as f:
                    job.output_video.save(
                        os.path.basename(output_path),
                        File(f),
                        save=False
                    )

                job.transcription = txt
                job.status = "done"
                logger.info(f"Job {job.id}: processing completed successfully")

            except Exception as e:
                logger.exception(f"Job {job.id}: pipeline failed")

                job.status = "failed"
                job.error = str(e)
                job.save(update_fields=["status", "error"])
                return


            finally:
                job.save()

        
        threading.Thread(
            target=background,
            name=f"video-job-{job.id}",
            daemon=True,
        ).start()

        logger.info(f"Job {job.id}: queued")

        return Response({
            "job_id": job.id,
            "status": "queued",
            "error": job.error,
        })


class JobStatusView(APIView):
    def get(self, request, job_id):
        logger.debug(f"Status requested for job {job_id}")

        try:
            job = VideoJob.objects.get(id=job_id)
        except VideoJob.DoesNotExist:
            return Response(
                {"error": "Job not found"},
                status=404
            )

        return Response({
            "status": job.status,  # queued | processing | done | failed
            "output_video_url": job.output_video.url if job.output_video else None,
            "transcription": job.transcription
        })
        
class JobVideoView(APIView):
    def get(self, request, job_id):
        try:
            job = VideoJob.objects.get(id=job_id)
        except VideoJob.DoesNotExist:
            raise Http404("Job not found")

        if job.status != "done" or not job.output_video:
            return Response(
                {"error": "Video not ready"},
                status=400
            )

        video_path = job.output_video.path

        if not os.path.exists(video_path):
            raise Http404("Video file missing")

        return FileResponse(
            open(video_path, "rb"),
            content_type="video/mp4"
        )



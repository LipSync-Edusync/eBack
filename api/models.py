import uuid
from django.db import models

class VideoJob(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)

    input_video = models.FileField(upload_to="uploads/")
    output_video = models.FileField(upload_to="processed/", null=True, blank=True)
    

    transcription = models.TextField(blank=True)

    status = models.CharField(
        max_length=20,
        choices=[
            ("queued", "queued"),
            ("processing", "processing"),
            ("done", "done"),
            ("failed", "failed"),
        ],
        default="queued"
    )
    error = models.TextField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return str(self.id)

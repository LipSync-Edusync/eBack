from django.urls import path
from .views import UploadVideoView, JobStatusView, JobVideoView

urlpatterns = [
    path("upload/", UploadVideoView.as_view()),
    path("status/<uuid:job_id>/", JobStatusView.as_view()),
    path("video/<uuid:job_id>/", JobVideoView.as_view()),

]

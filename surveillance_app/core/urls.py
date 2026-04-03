"""
urls.py — add these to your app's urlpatterns
"""
from django.urls import path
from . import views

urlpatterns = [
    path('',             views.home,          name='home'),
    path('predict/',     views.predict,       name='predict'),
    path('results/<int:job_id>/', views.results, name='results'),
    path('status/<int:job_id>/', views.job_status, name='job_status'),

    # ── NEW: Server-Sent Events live frame stream ──────────────────
    path('frames/<int:job_id>/', views.live_frames, name='live_frames'),

    # ── NEW: Download individual plate image ───────────────────────
    path('plate/<int:job_id>/<int:plate_idx>/', views.download_plate, name='download_plate'),

    path('download/<int:job_id>/<int:video_num>/', views.download_video, name='download_video'),
    path('history/', views.history, name='history'),
]
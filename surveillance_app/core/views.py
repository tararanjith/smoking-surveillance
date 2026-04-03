import os
import json
import queue
import threading
from pathlib import Path

from django.shortcuts import render, redirect, get_object_or_404
from django.http import JsonResponse, FileResponse, Http404, StreamingHttpResponse
from django.conf import settings

from .models import ProcessingJob

_frame_queues: dict[int, queue.Queue] = {}
_frame_queues_lock = threading.Lock()


def home(request):
    recent_jobs = ProcessingJob.objects.filter(status='completed').order_by('-created_at')[:5]
    stats = {
        "total_jobs": ProcessingJob.objects.count(),
        "completed":  ProcessingJob.objects.filter(status='completed').count(),
        "processing": ProcessingJob.objects.filter(status='processing').count(),
    }
    return render(request, 'core/home.html', {'recent_jobs': recent_jobs, 'stats': stats})


def predict(request):
    if request.method == 'POST':
        video1      = request.FILES.get('video1')
        video2      = request.FILES.get('video2')
        video3      = request.FILES.get('video3')
        smoke_model = request.FILES.get('smoke_model')
        plate_model = request.FILES.get('plate_model')

        if not video1 or not video2:
            return render(request, 'core/predict.html', {
                'error': 'Please upload at least 2 videos.'
            })

        job = ProcessingJob()
        job.video1 = video1
        job.video2 = video2
        if video3:
            job.video3 = video3
        job.status = 'pending'
        job.save()

        models_dir = Path(settings.MEDIA_ROOT) / 'models'
        models_dir.mkdir(parents=True, exist_ok=True)
        smoke_path = plate_path = None

        if smoke_model:
            smoke_path = str(models_dir / f'smoke_{job.id}.h5')
            with open(smoke_path, 'wb') as f:
                for chunk in smoke_model.chunks():
                    f.write(chunk)
        if plate_model:
            plate_path = str(models_dir / f'plate_{job.id}.pt')
            with open(plate_path, 'wb') as f:
                for chunk in plate_model.chunks():
                    f.write(chunk)

        fq = queue.Queue(maxsize=200)
        with _frame_queues_lock:
            _frame_queues[job.id] = fq

        thread = threading.Thread(
            target=_run_pipeline,
            args=(job.id, smoke_path, plate_path, fq),
            daemon=True
        )
        thread.start()
        return redirect('results', job_id=job.id)

    return render(request, 'core/predict.html')


def _run_pipeline(job_id, smoke_model_path, plate_model_path,
                  frame_queue: queue.Queue):
    from .pipeline import SurveillancePipeline

    try:
        job = ProcessingJob.objects.get(id=job_id)
        job.status   = 'processing'
        job.progress = 0
        job.save()

        def cb(pct=None, msg=""):
            try:
                j = ProcessingJob.objects.get(id=job_id)
                if pct is not None:
                    j.progress = int(pct)
                if msg:
                    j.progress_message = msg[:500]
                j.save()
            except Exception:
                pass

        video_paths = []
        for field in ['video1', 'video2', 'video3']:
            vf = getattr(job, field)
            if vf:
                video_paths.append(
                    str(Path(settings.MEDIA_ROOT) / vf.name))

        output_dir = str(Path(settings.MEDIA_ROOT) / 'results' / str(job_id))
        os.makedirs(output_dir, exist_ok=True)

        pipeline = SurveillancePipeline(
            smoke_model_path=smoke_model_path,
            plate_model_path=plate_model_path,
            progress_callback=cb,
            frame_queue=frame_queue,
        )
        results = pipeline.process_videos(video_paths, output_dir)

        job = ProcessingJob.objects.get(id=job_id)
        job.set_results(results)
        job.status   = 'completed'
        job.progress = 100
        job.progress_message = "All steps completed!"
        out_videos = results.get("output_videos", [])
        for i, field in enumerate(['output_video1', 'output_video2', 'output_video3']):
            if i < len(out_videos):
                setattr(job, field,
                        os.path.relpath(out_videos[i], settings.MEDIA_ROOT))
        job.save()

    except Exception as e:
        import traceback
        print(f"[ERROR] Pipeline: {traceback.format_exc()}")
        try:
            j = ProcessingJob.objects.get(id=job_id)
            j.status        = 'failed'
            j.error_message = str(e)[:1000]
            j.save()
        except Exception:
            pass
    finally:
        try:
            frame_queue.put(None)
        except Exception:
            pass


def results(request, job_id):
    job          = get_object_or_404(ProcessingJob, id=job_id)
    results_data = job.get_results()
    return render(request, 'core/results.html', {
        'job':     job,
        'results': results_data,
    })


def job_status(request, job_id):
    """
    Returns full step flags so the frontend can update
    the step tracker in real time without any text-parsing.
    """
    try:
        job = ProcessingJob.objects.get(id=job_id)
        r   = job.get_results() or {}
        return JsonResponse({
            'status':    job.status,
            'progress':  job.progress,
            'message':   job.progress_message or '',
            'error':     job.error_message or '',
            # ── Step completion flags ────────────────────────────
            'step1_done': bool(r.get('step1_completed')),
            'step2_done': bool(r.get('step2_completed')),
            'step3_done': bool(r.get('step3_completed')),
            'step4_done': bool(r.get('step4_completed')),
            # ── IDs discovered so far ────────────────────────────
            'person_id':  r.get('smoking_person_id') or '',
            'car_id':     r.get('target_car_id') or '',
            'plates':     len(r.get('license_plates', [])),
            # ── Extra context ────────────────────────────────────
            'step1_video':  r.get('step1_video'),
            'step1_frame':  r.get('step1_frame'),
            'car_locked_video': r.get('car_locked_video'),
            'car_locked_frame': r.get('car_locked_frame'),
        })
    except ProcessingJob.DoesNotExist:
        return JsonResponse({'error': 'Job not found'}, status=404)


def live_frames(request, job_id):
    def event_stream():
        with _frame_queues_lock:
            fq = _frame_queues.get(job_id)
        if fq is None:
            yield "data: {\"done\": true}\n\n"
            return
        while True:
            try:
                item = fq.get(timeout=30)
            except queue.Empty:
                yield ": keepalive\n\n"
                continue
            if item is None:
                yield "data: {\"done\": true}\n\n"
                with _frame_queues_lock:
                    _frame_queues.pop(job_id, None)
                break
            payload = json.dumps({"frame": item["frame"], "label": item.get("label", "")})
            yield f"data: {payload}\n\n"

    response = StreamingHttpResponse(event_stream(), content_type='text/event-stream')
    response['Cache-Control']     = 'no-cache'
    response['X-Accel-Buffering'] = 'no'
    return response


def history(request):
    jobs = ProcessingJob.objects.all().order_by('-created_at')[:30]
    return render(request, 'core/history.html', {'jobs': jobs})


def download_video(request, job_id, video_num):
    job = get_object_or_404(ProcessingJob, id=job_id)
    fields = {1: job.output_video1, 2: job.output_video2, 3: job.output_video3}
    rel_path = fields.get(video_num, '')
    if not rel_path:
        raise Http404
    abs_path = Path(settings.MEDIA_ROOT) / rel_path
    if not abs_path.exists():
        raise Http404
    response = FileResponse(open(abs_path, 'rb'), content_type='video/mp4')
    response['Content-Disposition'] = (
        f'attachment; filename="analyzed_video{video_num}.mp4"')
    return response


def download_plate(request, job_id, plate_idx):
    job    = get_object_or_404(ProcessingJob, id=job_id)
    data   = job.get_results()
    plates = data.get("license_plates", [])
    if plate_idx >= len(plates):
        raise Http404
    img_path = plates[plate_idx].get("img_path")
    if not img_path or not os.path.exists(img_path):
        raise Http404
    return FileResponse(open(img_path, 'rb'), content_type='image/jpeg',
                        as_attachment=True,
                        filename=f"plate_{plate_idx:04d}.jpg")
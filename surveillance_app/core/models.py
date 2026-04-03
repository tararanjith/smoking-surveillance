from django.db import models
import json


class ProcessingJob(models.Model):
    STATUS_CHOICES = [
        ('pending', 'Pending'),
        ('processing', 'Processing'),
        ('completed', 'Completed'),
        ('failed', 'Failed'),
    ]

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='pending')
    progress = models.IntegerField(default=0)
    progress_message = models.CharField(max_length=500, default='')

    # Input videos
    video1 = models.FileField(upload_to='uploads/', null=True, blank=True)
    video2 = models.FileField(upload_to='uploads/', null=True, blank=True)
    video3 = models.FileField(upload_to='uploads/', null=True, blank=True)

    # Results stored as JSON
    results_json = models.TextField(default='{}')

    # Output video paths
    output_video1 = models.CharField(max_length=500, blank=True)
    output_video2 = models.CharField(max_length=500, blank=True)
    output_video3 = models.CharField(max_length=500, blank=True)

    error_message = models.TextField(blank=True)

    def get_results(self):
        try:
            return json.loads(self.results_json)
        except Exception:
            return {}

    def set_results(self, data):
        self.results_json = json.dumps(data)

    def __str__(self):
        return f"Job #{self.id} - {self.status}"

    class Meta:
        ordering = ['-created_at']
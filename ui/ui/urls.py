"""
URL configuration for ui project.

The `urlpatterns` list routes URLs to views. For more information please see:
    https://docs.djangoproject.com/en/5.1/topics/http/urls/
Examples:
Function views
    1. Add an import:  from my_app import views
    2. Add a URL to urlpatterns:  path('', views.home, name='home')
Class-based views
    1. Add an import:  from other_app.views import Home
    2. Add a URL to urlpatterns:  path('', Home.as_view(), name='home')
Including another URLconf
    1. Import the include() function: from django.urls import include, path
    2. Add a URL to urlpatterns:  path('blog/', include('blog.urls'))
"""
from django.contrib import admin
from django.urls import path
from core.views import pipeline_mermaid_view, pipeline_overview, review, accept_result, edit_result, get_pdf, download_papers, generate_csv, get_paper_results
from api.views import get_pipeline, poll_trace
from django.urls import re_path

urlpatterns = [
    path('admin/', admin.site.urls, name='admin'),
    path('pipeline/<int:pipeline_id>/diagram/', pipeline_mermaid_view, name='pipeline-diagram'),
    path('pipeline/<int:pipeline_id>', pipeline_overview, name='pipeline-overview'),
    path('pipeline/<int:pipeline_id>/review/<int:node_id>', review, name='pipeline-review'),
    path('pipeline/<int:pipeline_id>/accept_result/<int:result_id>', accept_result, name='pipeline-accept-result'),
    path('pipeline/<int:pipeline_id>/edit_result/<int:result_id>', edit_result, name='pipeline-edit-result'),
    path('pipeline/<int:pipeline_id>/get_pdf/<int:node_result_id>', get_pdf, name='pipeline-get-pdf'),
    path('pipeline/<int:pipeline_id>/download_papers/<int:node_id>', download_papers, name='pipeline-download-papers'),
    path('pipeline/<int:pipeline_id>/results/csv', generate_csv, name='pipeline-generate-csv'),
    path('pipeline/<int:pipeline_id>/paper/<int:paper_id>', get_paper_results, name='pipeline-paper-results'),
    re_path(r'api/pipeline/(?P<pipeline_id>\d+)/?$', get_pipeline, name='api-get-pipeline'),
    path('api/pipeline/<int:pipeline_id>/poll_trace/<int:trace_id>', poll_trace, name='api-poll-trace'),
]

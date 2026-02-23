from django.contrib import admin
from django.utils.html import format_html
from django.urls import reverse
from .models import Pipeline, Node, NodeConnection, Paper, PaperNodeResult, Tracing, OptimisationRun
from django.contrib.auth.models import User

class NodeConnectionInline(admin.TabularInline):
    model = NodeConnection
    fk_name = 'from_node'
    extra = 0
    raw_id_fields = ['to_node']

class NodeInline(admin.TabularInline):
    model = Node
    extra = 0
    fields = ['name', 'node_type', 'criteria_inclusion',
              'extract_schema', 'extract_short_schema', 'extract_short_description',
              'extract_long_description', 'current_strategy', 'strategy_state', 'filter_expression']

class PipelineAdmin(admin.ModelAdmin):
    list_display = ['name', 'is_active', 'created_at', 'node_count']
    search_fields = ['name', 'description']
    list_filter = ['is_active']
    inlines = [NodeInline]

    def node_count(self, obj):
        return obj.node_set.count()
    node_count.short_description = 'Nodes'

class NodeAdmin(admin.ModelAdmin):
    list_display = ['name', 'pipeline', 'node_type', 'created_at']
    search_fields = ['name', 'pipeline__name', 'criteria_inclusion']
    list_filter = ['node_type', 'pipeline']
    raw_id_fields = ['pipeline']
    inlines = [NodeConnectionInline]
    fields = [
        'name', 'pipeline', 'node_type', 'criteria_inclusion',
        'extract_schema', 'extract_short_schema', 'extract_short_description',
        'extract_long_description', 'current_strategy',
        'strategy_state', 'filter_expression', 'criteria_ranking_data', 'number_of_answers'
    ]

class PaperNodeResultInline(admin.TabularInline):
    model = PaperNodeResult
    extra = 0
    fields = ['node', 'run_id', 'data', 'reviewed', 'reviewer', 'debug', 'result_node_order']
    raw_id_fields = ['node', 'reviewer']

class PaperAdmin(admin.ModelAdmin):
    list_display = ['title', 'pipeline', 'external_id', 'created_at']
    search_fields = ['title', 'external_id', 'abstract']
    list_filter = ['pipeline']
    raw_id_fields = ['pipeline']
    inlines = [PaperNodeResultInline]
    fields = ['pipeline', 'external_id', 'title', 'abstract', 'xml_content', 'pdf_location', 'full_text_available', 'user_download_failed']

class PaperNodeResultAdmin(admin.ModelAdmin):
    list_display = ['node', 'paper', 'get_included', 'reviewed', 'reviewer', 'votes']
    search_fields = ['paper__title', 'node__name', 'data']
    list_filter = ['reviewed', 'node']
    raw_id_fields = ['paper', 'node', 'reviewer']
    fields = ['paper', 'node', 'run_id', 'data', 'reviewed', 'reviewer', 'debug', 'score', 'votes', 'state']
    ordering = ['node', 'result_node_order']

    @admin.display(description='Included')
    def get_included(self, obj):
        if obj.data and 'data' in obj.data and 'include' in obj.data['data']:
            return obj.data['data']['include']
        else:
            return None

class NodeConnectionAdmin(admin.ModelAdmin):
    list_display = ['from_node', 'to_node']
    search_fields = ['from_node__name', 'to_node__name']
    raw_id_fields = ['from_node', 'to_node']

class TracingAdmin(admin.ModelAdmin):
    list_display = ['pipeline', 'msg_type', 'node', 'paper_title', 'run_id', 'created_at']
    search_fields = ['paper_title', 'msg_type']
    list_filter = ['pipeline', 'node']
    raw_id_fields = ['pipeline', 'node', 'connection']

class OptimisationRunAdmin(admin.ModelAdmin):
    list_display = ['pipeline', 'run_id', 'strategy', 'state', 'accuracy', 'created_at']
    search_fields = ['strategy', 'state']
    list_filter = ['pipeline', 'strategy', 'state']
    raw_id_fields = ['pipeline']

admin.site.register(Pipeline, PipelineAdmin)
admin.site.register(Node, NodeAdmin)
admin.site.register(NodeConnection, NodeConnectionAdmin)
admin.site.register(Paper, PaperAdmin)
admin.site.register(PaperNodeResult, PaperNodeResultAdmin)
admin.site.register(Tracing, TracingAdmin)
admin.site.register(OptimisationRun, OptimisationRunAdmin)

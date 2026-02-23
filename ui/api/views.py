from django.shortcuts import render
from core import models
from django.http import JsonResponse

# endpoint that returns all the nodes from a given pipeline, as well as their connections
def get_pipeline(request, pipeline_id):
    pipeline = models.Pipeline.objects.get(id=pipeline_id)
    nodes = models.Node.objects.filter(pipeline=pipeline)
    connections = models.NodeConnection.objects.filter(pipeline=pipeline)

    obj = {}

    obj['pipeline'] = {}
    obj['pipeline']['id'] = pipeline.id
    obj['pipeline']['name'] = pipeline.name

    obj['nodes'] = []

    for node in nodes:
        node_obj = {
            'id': str(node.id),
            'type': 'default', # reactflow node type
            'sourcePosition': 'right',
            'targetPosition': 'left',
            'data': {"label": node.name, "type": node.node_type, "strategy": node.current_strategy},
        }

        # annotate node_obj with the number of results, reviewed results and input results
        node_obj['data']['results'] = node.get_results().count()
        node_obj['data']['reviewed_results'] = node.get_reviewed_results().count()
        node_obj['data']['input_results'] = node.get_input_results().count()

        obj['nodes'].append(node_obj)

    obj['edges'] = []

    for connection in connections:
        connection_obj = {
            'source': str(connection.from_node.id),
            'target': str(connection.to_node.id),
            'connectionId': f"{connection.from_node.id}-{connection.to_node.id}",
            'id': f"{connection.from_node.id}-{connection.to_node.id}",
            'animated': True,
        }

        obj['edges'].append(connection_obj)

    return JsonResponse(obj)

# takes a trace_id from which to get all the traces from
# and to
def poll_trace(request, pipeline_id, trace_id):
    # get all the traces with an id equal to or greater than the trace_id
    traces = models.Tracing.objects.filter(id__gte=trace_id)

    obj = {}
    obj['traces'] = []

    for trace in traces:
        trace_obj = {
            'id': trace.id,
            'msg_type': trace.msg_type,
            'paper_title': trace.paper_title,
            'run_id': trace.run_id,
            'created_at': trace.created_at,
            'node_id': None,
            'connection_id': None
        }

        if trace.msg_type == 'node':
            trace_obj['node_id'] = trace.node.id

        if trace.msg_type == 'connection':
            trace_obj['connection_id'] = trace.connection

        obj['traces'].append(trace_obj)

    return JsonResponse(obj)
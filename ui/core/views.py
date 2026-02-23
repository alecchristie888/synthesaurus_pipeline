import os
from django.shortcuts import render, get_object_or_404
from django.http import HttpResponse, JsonResponse
from django.shortcuts import redirect
from .models import Pipeline, PaperNodeResult, Node, Paper
from more_itertools import sliding_window
import random
import logging
import pandas as pd
import json

def sort_nodes_topologically(nodes):
    """
    Sort the nodes topologically using the node connections.
    Returns a list of nodes ordered such that parents come before children.
    """
    nodes = list(nodes)
    start_node = None
    sorted_nodes = []

    # Find a start node (node with no parents)
    for node in nodes:
        if len(node.get_parents()) == 0:
            start_node = node
            break

    node_stack = [start_node]

    # Process nodes in order, adding children after their parents
    while len(node_stack) > 0:
        node = node_stack.pop(0)
        sorted_nodes.append(node)
        for child in node.get_children():
            if child not in sorted_nodes and child not in node_stack:
                node_stack.append(child)

    return sorted_nodes

# view that lists all nodes in a pipeline and their stats
def pipeline_overview(request, pipeline_id):
    pipeline = get_object_or_404(Pipeline, pk=pipeline_id)

    nodes = pipeline.node_set.all()

    # sort the nodes topologically
    nodes = sort_nodes_topologically(nodes)
    
    # criteria node is the first criteria node in the list
    criteria_node = [node for node in nodes if node.node_type == 'criteria'][0]

    return render(request, 'core/pipeline_overview.html', {
        'pipeline': pipeline,
        'nodes': nodes,
        'criteria_node': criteria_node
    })

def review(request, pipeline_id, node_id):
    node = get_object_or_404(Node, pk=node_id)

    if node.node_type == "criteria":
        include_results = PaperNodeResult.only_with_include(node, True).filter(reviewed=False).order_by('-score')
        exclude_results = PaperNodeResult.only_with_include(node, False).filter(reviewed=False).order_by('-score')

        if include_results.count() == 0:
            results = exclude_results
        elif exclude_results.count() == 0:
            results = include_results
        else:
            if random.random() < 0.5:
                results = include_results
            else:
                results = exclude_results

        if results.count() == 0:
            # return a 404
            return HttpResponse("No results to review", status=404)

        result = results.first()

        return render(request, 'core/criteria_review.html', {
            'node_result': result,
        })
    elif node.node_type == "extract":
        results = PaperNodeResult.objects.filter(node=node, reviewed=False)
        result = results.order_by('?').first()

        supporting_sentences = result.data.get('supporting_sentences', [])
        reasoning = result.data.get('reasoning', [])
        # each entry in reasoning is an object with a "statement" key and a "supporting_sentences" key
        # statement is a string, supporting_sentences is a list of integers which are indices into the supporting_sentences list
        # we need to convert these indices into actual sentences
        statement_map = {}
        for statement in reasoning:
            # note, we start counting at 1 so we need to subtract 1
            statement_map[statement['statement']] = [{"text": supporting_sentences[i-1], "index": i} for i in statement['supporting_sentences']]

        return render(request, 'core/extract_review.html', {
            'node_result': result,
            'statement_map': statement_map
        })

def accept_result(request, pipeline_id, result_id):
    result = get_object_or_404(PaperNodeResult, pk=result_id)
    result.reviewed = True
    result.save()
    # redirect to review page (for a new result)
    return redirect('pipeline-review', pipeline_id=pipeline_id, node_id=result.node.id)

def edit_result(request, pipeline_id, result_id):
    result = get_object_or_404(PaperNodeResult, pk=result_id)
    if request.method == 'POST':
        if result.node.node_type == 'extract':
            result.data['data'] = json.loads(request.POST.get('data'))
            result.data['reasoning'] = json.loads(request.POST.get('reasoning_data'))
            result.reviewed = True
            result.save()
            return redirect('pipeline-review', pipeline_id=pipeline_id, node_id=result.node.id)
        elif result.node.node_type == 'criteria':
            # two fields. Reasoning and include (the latter is a boolean)
            result.data['reasoning'] = request.POST.get('reasoning')
            result.data['data'] = {"include": request.POST.get('include') == 'on'}
            result.reviewed = True
            result.save()
            return redirect('pipeline-review', pipeline_id=pipeline_id, node_id=result.node.id)

def pipeline_mermaid_view(request, pipeline_id):
    pipeline = get_object_or_404(Pipeline, pk=pipeline_id)
    nodes = pipeline.node_set.all()

    def get_mermaid_data(nodes):
        mermaid_lines = ['graph TD']

        for node in nodes:
            node_style = {
                'criteria': ['{', '}'],
                'extract': ['[(', ')]'],
                'filter': ['[', ']'],
                'output': ['[', ']']
            }.get(node.node_type, ['[', ']'])
            node_text = node.name
            mermaid_lines.append(f"    n{node.id}{node_style[0]}\"{node_text}\"{node_style[1]}")

        for node in nodes:
            for parent in node.get_parents():
                mermaid_lines.append(f"    n{parent.id} --> n{node.id}")

        return "\n".join(mermaid_lines)

    mermaid_diagram = get_mermaid_data(nodes)
    if request.headers.get('HX-Request'):
        return JsonResponse({'diagram': mermaid_diagram})
    return render(request, 'core/pipeline_diagram.html', {
        'pipeline': pipeline,
        'mermaid_diagram': mermaid_diagram
    })

def add_results(node, df):
    results = PaperNodeResult.objects.filter(node=node).values_list('paper_id', 'state', 'data', 'votes')

    results = list(results)

    transformed_results = []

    if node.node_type == 'criteria':
        for i, result in enumerate(results):
            paper_id, state, data, votes = result
            if state == 'F':
                transformed_results.append((paper_id, 'error', votes))
            elif state == 'S':
                if data is None:
                    transformed_results.append((paper_id, 'error', votes))
                else:
                    transformed_results.append((paper_id, data['data']['include'], votes))
    elif node.node_type == 'extract':
        for i, result in enumerate(results):
            paper_id, state, data, votes = result
            if state == 'F':
                transformed_results.append((paper_id, 'error', votes))
            elif state == 'S':
                if data is None:
                    transformed_results.append((paper_id, 'error', votes))
                else:
                    if "include" in data['data']:
                        transformed_results.append((paper_id, data['data']['include'], votes))
                    else:
                        transformed_results.append((paper_id, data['data'], votes))



    df = df.merge(pd.DataFrame(transformed_results, columns=['paper_id', f'{node.name}', f'{node.name} votes']), on='paper_id', how='left')

    if node.number_of_answers == 1:
        df = df.drop(columns=[f'{node.name} votes'])
        
    return df

def generate_csv(request, pipeline_id):
    pipeline = get_object_or_404(Pipeline, pk=pipeline_id)
    nodes = sort_nodes_topologically(pipeline.node_set.all())

    start_node = nodes[0]

    # get the set of papers in the results of the start_node
    papers = Paper.objects.filter(results__node=start_node)

    papers = list(papers)

    papers = [[paper.id, f"/pipeline/1/paper/{paper.id}", paper.external_id, paper.title] for paper in papers]

    # if paper.external_id is a doi it will start with doi: (e.g doi:10.1234/5678)
    # we must transform them in to a url
    for i, paper in enumerate(papers):
        if paper[2].startswith('doi:'):
            paper[2] = f'https://doi.org/{paper[2][4:]}'

    # create a pandas dataframe with the papers
    df = pd.DataFrame(papers, columns=['paper_id', 'paper_link', 'paper_doi', 'paper_title'])

    for node in nodes:
        df = add_results(node, df)

    # write the dataframe to a CSV file
    csv_data = df.to_csv(index=False)

    response = HttpResponse(csv_data, content_type='text/csv')
    response['Content-Disposition'] = f'attachment; filename="{pipeline.name}.csv"'
    return response


def get_pdf(request, pipeline_id, node_result_id):
    pipeline = get_object_or_404(Pipeline, pk=pipeline_id)
    node_result = get_object_or_404(PaperNodeResult, pk=node_result_id)

    # make sure the node result is part of the pipeline
    if node_result.node.pipeline != pipeline:
        return HttpResponse("Invalid pipeline", status=404)

    paper = node_result.paper

    if paper.pdf_location is None:
        return HttpResponse("No PDF available", status=404)

    # get the PDF
    pdf_data = None
    pdf_location = paper.pdf_location

    with open(pdf_location, 'rb') as f:
        pdf_data = f.read()

    # set the X-Frame-Options: SAMEORIGIN

    response = HttpResponse(pdf_data, content_type='application/pdf')
    response['Content-Disposition'] = f'inline; filename="{paper.title}.pdf"'
    response['X-Frame-Options'] = 'SAMEORIGIN'
    return response

# makes dois safe for use in filenames
def make_safe_path(path):
    return path.replace('/', '_').replace(':', '_').replace('.', '_')

# given a pipeline id and a paper id, return all results in pipeline node order
def get_paper_results(request, pipeline_id, paper_id):
    pipeline = get_object_or_404(Pipeline, pk=pipeline_id)
    node_results = PaperNodeResult.objects.filter(paper_id=paper_id)

    # create a dictionary of node results
    node_results_dict = {}
    for node_result in node_results:
        node_results_dict[node_result.node.id] = node_result

    # create a list of nodes in the pipeline
    nodes = sort_nodes_topologically(pipeline.node_set.all())

    # create a list of results in the order of the nodes
    results = []
    for node in nodes:
        if node.id in node_results_dict:
            results.append(node_results_dict[node.id])
        else:
            results.append(None)

    # also return the paper to the template
    paper = node_results.first().paper

    # get the doi url
    doi_url = "https://doi.org/" + (paper.external_id.replace('doi:', ''))

    return render(request, 'core/paper_results.html', {
        'pipeline': pipeline,
        'paper': paper,
        'results': results,
        'doi_url': doi_url
    })

def download_papers(request, pipeline_id, node_id):
    """View for managing paper downloads.
    
    Shows one paper at a time that needs its full text downloaded.
    Handles both successful uploads (stores PDF) and failed download attempts.
    
    The view ensures papers are only shown to download if:
    - They don't have full text available
    - Previous download hasn't failed
    - They belong to a criteria node
    """
    node = get_object_or_404(Node, pk=node_id)
    if node.node_type != "criteria":
        return HttpResponse("Only criteria nodes need paper downloads", status=400)

    if request.method == 'POST':
        result_id = request.POST.get('result_id')
        result = get_object_or_404(PaperNodeResult, pk=result_id)
        
        if 'reject' in request.POST:
            # Mark paper as failed download and explicitly excluded
            result.paper.user_download_failed = True
            result.data['data'] = {"include": False}
            result.reviewed = True
            result.paper.save()
            result.save()
        elif 'unable_upload' in request.POST:
            # Mark this paper as failed download to avoid showing it again
            result.paper.user_download_failed = True
            result.paper.save()
        elif 'pdf_file' in request.FILES:
            # Create downloads directory if it doesn't exist
            os.makedirs('data/download_pdfs', exist_ok=True)
            
            # Get the DOI and create a safe filename
            doi = result.paper.external_id.replace('doi:', '')
            filename = make_safe_path(doi) + '.pdf'
            filepath = os.path.join('data/download_pdfs', filename)
            
            # Save the uploaded file
            with open(filepath, 'wb+') as destination:
                for chunk in request.FILES['pdf_file'].chunks():
                    destination.write(chunk)
            
            # Update the paper record to reflect we have the PDF
            result.paper.pdf_location = filepath
            result.paper.full_text_available = True
            result.paper.save()

        return redirect('pipeline-download-papers', pipeline_id=pipeline_id, node_id=node_id)

    # Get next paper that needs downloading
    papers_needing_download = PaperNodeResult.only_with_include(node, True).filter(
        paper__full_text_available=False,
        paper__user_download_failed=False
    ).select_related('paper').order_by('-score')

    total_remaining = papers_needing_download.count()
    if total_remaining == 0:
        return HttpResponse("No papers need downloading", status=404)

    result = papers_needing_download.first()
    paper = result.paper
    doi_url = "https://doi.org/" + (paper.external_id.replace('doi:', ''))

    return render(request, 'core/download_papers.html', {
        'node_result': result,
        'doi_url': doi_url,
        'total_remaining': total_remaining
    })



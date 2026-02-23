import json
import papers
import random

def get_example_papers(pipeline_model, pipeline_id, node_id, max_examples):
    reviewed_examples = pipeline_model.get_node_results(node_id, only_reviewed=True)

    # now prepare the examples for the criteria node
    example_included_papers = []
    example_excluded_papers = []

    for node_result in reviewed_examples:
        # only include papers that were accepted
        node_result_data = json.loads(node_result['data'])
        included = node_result_data['data']['include']
        paper_row = pipeline_model.get_paper(pipeline_id, node_result['paper_id'])
        paper = papers.get_paper_details_xml(paper_row['xml_content'])
        if included:
            example_included_papers.append((paper, node_result))
        else:
            example_excluded_papers.append((paper, node_result))

    # take up to MAX_EXAMPLES/2 from each
    if len(example_included_papers) > max_examples//2:
        example_included_papers = random.sample(example_included_papers, max_examples//2)

    if len(example_excluded_papers) > max_examples//2:
        example_excluded_papers = random.sample(example_excluded_papers, max_examples//2)

    example_node_papers = example_included_papers + example_excluded_papers

    return example_node_papers
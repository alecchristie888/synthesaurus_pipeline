import logging
import sys
import json

def process_filter_node(run_id, pipeline_model, pipeline_id, node_id, sample_size):
    work_done = False

    node = pipeline_model.get_node(node_id)

    if node is None:
        logging.error(f"Node {node_id} not found")
        sys.exit(1)

    if node['pipeline_id'] != pipeline_id:
        logging.error(f"Node {node_id} is not in pipeline {pipeline_id}")
        sys.exit(1)

    # get all input_papers from parent node
    parent_nodes = pipeline_model.get_node_parents(node_id)
    # filter nodes can only have one parent
    parent_node = parent_nodes[0]

    if parent_node is None:
        logging.error(f"Parent node not found")
        sys.exit(1)

    # get all node results from the parent node (reviewed or not)
    parent_node_results = pipeline_model.get_node_results(parent_node['id'])

    logging.info(f"Found {len(parent_node_results)} input papers")

    # remove any results that we've already produced
    parent_node_results = [result for result in parent_node_results if pipeline_model.get_node_result(node_id, result['paper_id']) is None]

    logging.info(f"Found {len(parent_node_results)} papers to process")

    # for each of the parent_node_results we need to filter them by their data (which is in json)
    # and then we need to evaluate the filter expression

    # get the filter expression
    filter_expression = node['filter_expression']

    logging.info(f"Using filter expression: {filter_expression}")

    for parent_node_result in parent_node_results:
        data = json.loads(parent_node_result['data'])

        # evaluate the filter expression (giving it the data)
        filter_result = False

        # if the data is empty then we can't evaluate the filter
        if data:
            filter_result = eval(filter_expression, {}, {"data": data})

        if filter_result:
            work_done = True

            logging.info(f"Paper {parent_node_result['paper_id']} passed the filter")
            # filter is special, if we have reviewed the parent node result then we have reviewed this node result
            reviewed = parent_node_result['reviewed']
            # if it passes the filter then we need to create a new PaperNodeResult
            # with the data from the parent node result
            state = 'S' # we only propogate successes
            pipeline_model.create_node_result(parent_node_result['paper_id'], node_id, parent_node_result['data'], run_id, parent_node_result['score'], parent_node_result['votes'], state, reviewed=reviewed)

    return work_done

import prompts
import logging
import llms
import papers
import json
import random
from concurrent.futures import ThreadPoolExecutor
import sys
from concurrent.futures import as_completed
from . import strategies
from utils import Stats
from tqdm import tqdm

# functions for processing extract nodes
# extract nodes take their input from their parent node (this is both rough and reviewed)
# for each paper in their parent:
# 1. we chunk the paper and then apply a small language model to determine whether the chunk is useful
# for answering the prompt in "data"
# 2. we sort the chunks by the probability given by the model that they are related
# 3. we take the top N chunks and then resort by their original order in the paper
# 4. finally we feed those top chunks to the large language model to extract the data

MAX_CONCURRENCY = 10

def process_extract_node(run_id, pipeline_model, pipeline_id, node_id, sample_size):
    work_done = False

    # get the node
    node = pipeline_model.get_node(node_id)
    logging.info(f"Processing extract node {node['name']}")

    # clean node results from previous runs
    # pipeline_model.clean_node_results(run_id, node_id)

    # do we have a parent node?
    parents = pipeline_model.get_node_parents(node_id)
    # extract nodes can only have one parent
    parent_node = parents[0]

    if parent_node is not None:
        input_papers = pipeline_model.get_parent_node_results_to_process(parent_node['id'], node_id, num_results=sample_size)
    else:
        # if there's no parent, we can't do anything
        logging.error(f"No parent node for extract node {node_id}")
        return

    logging.info(f"Found {len(input_papers)} input papers")

    logging.info(f"Using strategy {node['current_strategy']}")

    current_strategy = node['current_strategy']

    current_strategy = f"{current_strategy}_test"

    # get the strategy
    strategy_func = getattr(strategies, current_strategy)

    # look up strategy in strategies
    if strategy_func is None:
        logging.error(f"Could not find strategy {node['current_strategy']}")
        return

    stats = Stats()
    papers_processed = 0

    def process_paper(paper_row):
        # usage=CompletionUsage(completion_tokens=24, prompt_tokens=1224)
        debug_obj = {}

        with pipeline_model.thread_pipeline_model() as thread_pipeline_model:
            # check if we've already processed this paper and have a reviewed result
            existing_result = thread_pipeline_model.get_node_result(node_id, paper_row['id'])

            if existing_result is not None:
                logging.info(f"Skipping paper {paper_row['title']}, already processed")
                return None

            thread_pipeline_model.create_trace(pipeline_id, node_id, paper_row['title'], run_id)

            run_stats = Stats()

            success = False

            try:
                response_obj = strategy_func(paper_row, node, run_stats, debug_obj)

                stats.combine(run_stats)

                debug_obj["tokens_processed"] = run_stats.tokens_processed
                debug_obj["tokens_generated"] = run_stats.tokens_generated

                success = True
                response_obj_str = json.dumps(response_obj)
            except Exception as e:
                logging.exception(e)
                logging.error(f"Error processing paper {paper_row['title']}: {e}")
                debug_obj["error"] = str(e) + "\n" + str(sys.exc_info())
                response_obj = None
                response_obj_str = "{}"

            state = "S" if success else "F"
            vote_total = response_obj.get("votes", 1) if response_obj else 0
            thread_pipeline_model.create_node_result(paper_row["id"], node_id, response_obj_str, run_id, 0.0, vote_total, state, debug=json.dumps(debug_obj))

    with ThreadPoolExecutor(max_workers=MAX_CONCURRENCY) as executor:
        tasks = []
        for input_paper in input_papers:
            node_result_data = json.loads(input_paper['data'])
            if not node_result_data['data'].get('include', False):
                continue

            paper_row = pipeline_model.get_paper(pipeline_id, input_paper['paper_id'])
            tasks.append(executor.submit(process_paper, paper_row))

        for future in tqdm(as_completed(tasks), total=len(tasks)):
            _ = future.result()

        papers_processed += len(input_papers)
        if papers_processed > 0:
            work_done = True

        pipeline_model.update_pipeline(pipeline_id, papers=papers_processed, processed_tokens=stats.tokens_processed, generated_tokens=stats.tokens_generated)
    
    return work_done
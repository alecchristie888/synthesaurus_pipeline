from concurrent.futures import ThreadPoolExecutor, as_completed
import prompts
import logging
import llms
import papers
import json
import random
from . import strategies, ranking
from utils import Stats
import sys

"""Criteria node processing logic.

This module implements two types of criteria nodes:
1. Root nodes - Start with all unlabeled papers in the universe
2. Derived nodes - Process papers from their parent nodes' outputs

Key features:
- Handles both full-text XML and abstract-only papers
- Uses reviewed papers to train ranking models
- Processes papers in batches with configurable strategies
"""

MAX_EXAMPLES = 20
CRITERIA_STRATEGIES = ["few_shot"]

def process_criteria_node(run_id, pipeline_model, pipeline_id, node_id, sample_size):
    """Process papers through a criteria node.
    
    For each paper:
    1. Creates database records if needed
    2. Applies the node's strategy to determine inclusion/exclusion
    3. Records the results and maintains full_text_available flag
    
    Args:
        run_id: Unique identifier for this processing run
        pipeline_model: Database interface
        pipeline_id: ID of the pipeline being run
        node_id: The criteria node to run
        sample_size: Number of papers to process
        only_reviewed: Whether to only process reviewed papers
    """
    # get the node
    node = pipeline_model.get_node(node_id)

    # clean node results from previous runs
    # pipeline_model.clean_node_results(run_id, node_id)

    input_papers = []

    # assemble examples for few shot strategies
    reviewed_examples = pipeline_model.get_node_results(node_id, only_reviewed=True)

    reviewed_papers = []
    seeded_papers = []

    for node_result in reviewed_examples:
        reviewed_paper = pipeline_model.get_paper(pipeline_id, node_result['paper_id'])
        paper_obj = papers.get_paper_details_xml(reviewed_paper['xml_content'])
        node_result_data = json.loads(node_result['data'])
        reviewed_papers.append((paper_obj, node_result_data))

    # retrieve any seed papers
    seed_papers = pipeline_model.get_seed_papers(pipeline_id)

    for seed_paper in seed_papers:
        seed_paper_obj = papers.get_paper_details_xml(seed_paper['xml_content'])
        seeded_papers.append(seed_paper_obj)

    top_papers, relevant_estimate = ranking.do_ranking(pipeline_id, pipeline_model, node_id, seeded_papers, num_top=sample_size)

    logging.info(f"Relavant estimate: {relevant_estimate}")

    papers_to_process = top_papers

    # for each paper we need to get the doi (this is the unique identifier for the paper)
    # and then create a paper in the database
    for (paper_details, score) in papers_to_process:
        if paper_details.path:
            paper_xml = papers.get_paper_xml(paper_details.path)
        else:
            paper_xml = None

        # external id can be:
        # doi:...
        # file:...

        if paper_details.doi is not None:
            external_id = f"doi:{paper_details.doi}"
        else:
            external_id = f"file:{paper_details.path}"

        # check if the paper already exists
        existing_paper = pipeline_model.get_paper_by_external_id(pipeline_id, external_id)

        if existing_paper is None:
            pdf_location = None
            # If this is a file-based paper (has xml_content), set up the PDF location
            if paper_xml:
                pdf_location = paper_details.path.replace("/xml/", "/pdfs/").replace(".xml", ".pdf")
                pdf_location = pdf_location.replace("grobid.tei.", "")
            
            pipeline_model.create_paper(
                pipeline_id, 
                external_id, 
                paper_details.title, 
                paper_details.abstract, 
                paper_xml, 
                pdf_location,
                full_text_available=paper_details.full_text_available
            )

        paper = pipeline_model.get_paper_by_external_id(pipeline_id, external_id)

        input_papers.append((paper, score))

    papers_processed = 0
    stats = Stats()

    examples_papers = reviewed_papers

    shuffler = random.Random(42)
    shuffler.shuffle(examples_papers)

    def process_paper(paper_row, paper_score):
        """Process a single paper through the criteria node.
        
        Handles both full-text papers (with XML) and abstract-only papers.
        Creates appropriate Paper objects and maintains full_text_available flag.
        
        Args:
            paper_row: Database row containing paper data
            paper_score: Ranking score for this paper
        """
        with pipeline_model.thread_pipeline_model() as thread_pipeline_model:
            debug_obj = {}

            # Create Paper object from either XML content or abstract/title directly
            if paper_row['xml_content']:
                paper = papers.get_paper_details_xml(paper_row['xml_content'])
            else:
                paper = papers.Paper(
                    title=paper_row['title'],
                    abstract=paper_row['abstract'],
                    doi=paper_row['external_id'].replace('doi:', ''),
                    full_text_available=False
                )

            thread_pipeline_model.create_trace(pipeline_id, node_id, paper.title, run_id)

            # skip empty titles
            if paper.title is None or len(paper.title) == 0:
                logging.error(f"Paper {paper.doi} has no title, skipping")
                return

            # first we check, does this paper already have a result for this node?
            existing_result = thread_pipeline_model.get_node_result(node_id, paper_row['id'])

            if existing_result is not None:
                logging.info(f"Result for paper '{paper.title}' {paper.doi} already exists, skipping")
                return

            # look up the current strategy for the node
            current_strategy = node['current_strategy']

            # look up the strategy state
            strategy_state = json.loads(node['strategy_state'])

            # config is the base configuration of the current strategy
            config = strategy_state.get('config', {})

            # params are the strategy parameters (found during training of a specific configuration)
            # e.g config might be a resnet archiecture and the params might be the weights for the resnet model
            params = strategy_state.get('params', {})

            # we are running the _test part of the strategy (there is a _train part we use for training)
            current_strategy = f"{current_strategy}_test"

            # call the method called current_strategy in the strategies module
            strategy_func = getattr(strategies, current_strategy)

            run_stats = Stats()

            try:
                # call the strategy function
                result = strategy_func(config, params, paper, node, run_stats, debug_obj, examples_papers)

                debug_obj['tokens_processed'] = run_stats.tokens_processed
                debug_obj['tokens_generated'] = run_stats.tokens_generated

                stats.combine(run_stats)

                logging.info(f"Include: {result['data']['include']}: {paper.title} ({paper_score})")

                return (True, paper_row['id'], json.dumps(result), result.get('votes', 1), debug_obj, paper_score)
            except Exception as e:
                logging.error(f"Error processing paper {paper.title} {paper.doi}: {e}", e, exc_info=True)
                return (False, paper_row['id'], None, 1, debug_obj, paper_score)

    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = [executor.submit(process_paper, paper_row, score) for (paper_row, score) in input_papers]

        for future in as_completed(futures):
            result = future.result()
            if result is not None:
                success, paper_id, response_data, votes, debug_obj, score = result
                # list all results
                if paper_id is not None and response_data is not None:
                    state = "S" if success else "F"
                    pipeline_model.create_node_result(paper_id, node_id, response_data, run_id, score, votes, state, debug=json.dumps(debug_obj))

            papers_processed += 1

    pipeline_model.update_pipeline(pipeline_id, papers=papers_processed, processed_tokens=stats.tokens_processed, generated_tokens=stats.tokens_generated)

def optimise_criteria_node(run_id, pipeline_model, pipeline_id, node_id):
    # get the node
    node = pipeline_model.get_node(node_id)

    node_results = pipeline_model.get_node_results(node_id, only_reviewed=True)

    reviewed_papers = [node_result_to_paper(pipeline_model, pipeline_id, node_result) for node_result in node_results]

    results = {}

    # first we find all the strategies that are available
    for strategy in CRITERIA_STRATEGIES:
        # call the strategy's optimise function
        # returns a list of {'config': config, 'params': params, 'score': score}

        strategy_configurations_func = f"{strategy}_configurations"
        configurations_func = getattr(strategies, strategy_configurations_func)

        configurations = configurations_func(len(node_results))

        strategy_train_func = f"{strategy}_train"
        train_func = getattr(strategies, strategy_train_func)

        strategy_results = []

        # few_shot_train(config : dict, examples : List[Tuple[Paper,dict]], node, token_stats : Stats, debug_obj : dict)
        for config in configurations:
            run_stats = Stats()
            result = train_func(config, reviewed_papers, node, run_stats, {})
            logging.info(f"Strategy {strategy} config {config} result: {result} stats: {run_stats}")
            strategy_results.append({'config': config, 'params': result['params'], 'score': result['score'], 'stats': run_stats})

        results[strategy] = strategy_results

    logging.info(f"Results:")
    for strategy in results:
        for result in results[strategy]:
            logging.info(f"Strategy: {strategy} config: {result['config']} score: {result['score']} stats: {result['stats']}")

    # now we need to pick the strategy and config with the highest score
    # and update the node with this information
    best_strategy = None
    best_strategy_config = None

    for strategy in results:
        for result in results[strategy]:
            if best_strategy is None or result['score'] > best_strategy['score']:
                best_strategy_config = result
                best_strategy = strategy

    if best_strategy is not None:
        logging.info(f"Best strategy: {best_strategy}")
        pipeline_model.update_node(node_id, current_strategy=best_strategy, strategy_state=json.dumps({"config": best_strategy_config['config'], "params": best_strategy_config['params']}))

def node_result_to_paper(pipeline_model, pipeline_id, node_result):
    paper_row = pipeline_model.get_paper(pipeline_id, node_result['paper_id'])
    paper = papers.get_paper_details_xml(paper_row['xml_content'])
    return paper, json.loads(node_result['data'])
import sys
from pipeline_models import PipelineModel
import logging
import json
import llms
import papers
import prompts
import filter
import criteria
import extract
import os
import argparse

# configure logging to output to both console and file
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s',
                    handlers=[
                        logging.FileHandler('pipeline.log'),
                        logging.StreamHandler()
                    ])

# first argument is the pipeline name
# database is in ../db/db.sqlite3

def parse_arguments():
    parser = argparse.ArgumentParser(description='Pipeline runner with node configuration')
    subparsers = parser.add_subparsers(dest='command', required=True)

    # Node command
    node_parser = subparsers.add_parser('train')
    node_parser.add_argument('pipeline_id', help='Pipeline ID')
    node_parser.add_argument('examples', help='Number of examples to generate')

    # Optimise command
    optimise_parser = subparsers.add_parser('optimise')
    optimise_parser.add_argument('pipeline_id', help='Pipeline ID')

    # Full command
    full_parser = subparsers.add_parser('run')
    full_parser.add_argument('pipeline_id', help='Pipeline ID')
    full_parser.add_argument('batch_size', help='Batch size')
    
    # Rank command (only runs first criteria node)
    rank_parser = subparsers.add_parser('rank')
    rank_parser.add_argument('pipeline_id', help='Pipeline ID')
    rank_parser.add_argument('examples', help='Number of examples to generate')

    return parser.parse_args()

args = parse_arguments()

logging.info(f"Running pipeline with command {args.command}")

# load run_id from data/run_id.txt
# increment it from the last value
# then save it back to the file
if os.path.exists("run_id.txt"):
    with open("run_id.txt", "r") as f:
        run_id = int(f.read())
else:
    run_id = 0

run_id += 1

with open("run_id.txt", "w") as f:
    f.write(str(run_id))

logging.info(f"Starting run {run_id}")

pipeline_model = PipelineModel("../db/db.sqlite3")

all_pipelines = pipeline_model.get_pipelines()

logging.info(f"Found {len(all_pipelines)} pipelines")

pipeline_name = args.pipeline_id

pipeline = None

for p in all_pipelines:
    if p['name'] == pipeline_name:
        pipeline = p
        break

if pipeline is None:
    pipeline_names = [f"\"{p['name']}\"" for p in all_pipelines]
    pipeline_names = ", ".join(pipeline_names)
    logging.error(f"Pipeline {pipeline_name} not found. Pipelines: {pipeline_names}")
    sys.exit(1)

def run_node(node, num_generate):
    if node['node_type'] == "criteria":
        return criteria.process_criteria_node(run_id, pipeline_model, pipeline['id'], node['id'], num_generate)
    elif node['node_type'] == "extract":
        return extract.process_extract_node(run_id, pipeline_model, pipeline['id'], node['id'], num_generate)
    elif node['node_type'] == "filter":
        return filter.process_filter_node(run_id, pipeline_model, pipeline['id'], node['id'], num_generate)
    elif node['node_type'] == "output":
        logging.info(f"Output node {node['id']} in pipeline {pipeline_name}")
        # this is a noop
        return 0
    else:
        logging.error(f"Unknown node type: {node['node_type']}")
        sys.exit(1)

def optimise_node(node):
    if node['node_type'] == "criteria":
        criteria.optimise_criteria_node(run_id, pipeline_model, pipeline['id'], node['id'])
    elif node['node_type'] == "extract":
        logging.info(f"Skipping extract node {node['id']} in pipeline {pipeline_name}")
    elif node['node_type'] == "filter":
        logging.info(f"Skipping filter node {node['id']} in pipeline {pipeline_name}")
    elif node['node_type'] == "output":
        logging.info(f"Skipping output node {node['id']} in pipeline {pipeline_name}")
    else:
        logging.error(f"Unknown node type: {node['node_type']}")
        sys.exit(1)

#######################
# create the pipeline #
#######################

# get all nodes for pipeline
all_nodes = pipeline_model.get_nodes(pipeline['id'])

# find the output node
output_node = None

for node in all_nodes:
    if node['node_type'] == "output":
        output_node = node
        break

if output_node is None:
    logging.error(f"No output node found in pipeline {pipeline_name}")
    sys.exit(1)

node_path = []
seen_nodes = set()

def f(node):
    if node['id'] in seen_nodes:
        return

    seen_nodes.add(node['id'])
    node_path.append(node)

    for parent in pipeline_model.get_node_parents(node['id']):
        f(parent)

f(output_node)

logging.info(f"Node path: {[node['name'] for node in node_path]}")

##############################
# done creating the pipeline #
##############################

# now depends on the mode we're in. If we're in "node" then we need to find the node
if args.command == "train":
    num_examples = int(args.examples)

    logging.info(f"Initiating training run in pipeline {pipeline_name} for {num_examples} examples")

    criteria_node = None

    while True:
        work_done = False
        # now we run the nodes but only for reviewed examples
        for node in node_path:
            if node['node_type'] == "criteria":
                criteria_node = node
                # we don't run criteria nodes now, we run it at the end
                continue
            logging.info(f"Running node {node['name']} with {num_examples} examples")
            node_work = run_node(node, num_examples)
            if node_work:
                logging.info(f"Node {node['name']} did work")
            else:
                logging.info(f"Node {node['name']} did not do work")
            work_done = work_done or node_work
        if not work_done:
            break

    if criteria_node is not None:
        # now we need to generate examples for the criteria node
        logging.info(f"Generating examples for criteria node {criteria_node['name']} with {num_examples} examples")
        run_node(criteria_node, num_examples)

elif args.command == "rank":
    num_examples = int(args.examples)
    
    logging.info(f"Initiating rank run in pipeline {pipeline_name} for {num_examples} examples")
    
    # Find the first criteria node in the pipeline
    first_criteria_node = None
    for node in node_path:
        if node['node_type'] == "criteria":
            first_criteria_node = node
            break
    
    if first_criteria_node is not None:
        logging.info(f"Running first criteria node {first_criteria_node['name']} with {num_examples} examples")
        run_node(first_criteria_node, num_examples)
    else:
        logging.error(f"No criteria node found in pipeline {pipeline_name}")
        sys.exit(1)

elif args.command == "optimise":
    logging.info(f"Initiating optimisation run in pipeline {pipeline_name}")

    for node in node_path:
        logging.info(f"Running optimise on node {node['name']}")
        optimise_node(node)
elif args.command == "run":
    batch_size = int(args.batch_size)

    logging.info(f"Initiating run in pipeline {pipeline_name}")

    while True:
        # now we run the nodes for everything but only do batch_size at a time
        for node in node_path:
            logging.info(f"Running node {node['name']} with {batch_size} examples")
            run_node(node, batch_size)
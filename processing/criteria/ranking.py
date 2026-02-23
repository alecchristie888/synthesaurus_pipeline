import os
import pickle
import papers
import logging
import prompts
import llms
from tqdm.contrib.concurrent import process_map
from datasets import Dataset
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm
from tqdm.contrib.concurrent import process_map
from sentence_transformers import SentenceTransformer
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import coverage_error, balanced_accuracy_score
import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
import json
import time
import sys
import random
from criteria.utils import fit_inhomogeneous_poisson_process
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from scipy import sparse

TASK_PREFIX = "classification: "
BOOTSTRAPS = 8

def add_task_prefix(text):
    return f"{TASK_PREFIX}{text}"

def load_paper(paper_path, doi=None):   
    paper_obj = papers.get_paper_details(paper_path)
    if paper_obj:
        paper_obj.full_text_available = True  # These are XML files, so they have full text
        if doi:
            paper_obj.doi = doi
        return paper_obj
    else:
        return None

"""Returns a generator that iterates over all papers"""
def all_papers_generator(pipeline_id, pipeline_model):
    with logging_redirect_tqdm():
        # get all doi filters, aggregate by include and exclude and form sets
        filters = pipeline_model.get_doi_filters(pipeline_id)
        include_dois = []
        exclude_dois = []
        for filter_raw in filters:
            filter = json.loads(filter_raw["filter_contents"])
            if "include" in filter:
                include_dois.extend(filter["include"])

            if "exclude" in filter:
                exclude_dois.extend(filter["exclude"])

        include_dois = set(include_dois)
        exclude_dois = set(exclude_dois)

        logging.info(f"include dois: {len(include_dois)}, exclude dois: {len(exclude_dois)}")

        # check if there's already a cache of these in .cache/{pipeline_id}_papers.pkl
        raw_cache_path = f".cache/{pipeline_id}_raw_papers.pkl"
        if os.path.exists(raw_cache_path):
            logging.info("Loading papers from cache")
            with open(raw_cache_path, "rb") as f:
                paper_details = pickle.load(f)
        else:
            logging.info("Caching papers")
            paper_files = []

            # Load full-text papers from TEI XML files
            for root, dirs, files in os.walk(f"../data/papers-tei"):
                for file in files:
                    if file.endswith(".xml"):
                        paper_path = os.path.join(root, file)
                        paper_files.append(paper_path)

            paper_details = []

            # here we have an allowlist of papers
            if len(include_dois) > 0:
                dois_to_fetch = include_dois.difference(exclude_dois)
                logging.info(f"Fetching {len(dois_to_fetch)} papers from the database")

                logging.info(f"Checking TEI XML")
                paper_paths_to_load = []
                dois_to_load = []
                for doi in tqdm(dois_to_fetch):
                    paper_path = f"../data/papers-tei/{doi}.pdf.tei.xml"
                    if not os.path.exists(paper_path):
                        continue
                    # check if the file is non-zero size
                    if os.path.getsize(paper_path) == 0:
                        continue
                    paper_paths_to_load.append(paper_path)
                    dois_to_load.append(doi)
                
                # write out the paper paths and dois as json to .cache/{pipeline_id}_papers_tei.json
                with open(f".cache/{pipeline_id}_papers_tei.json", "w") as f:
                    json.dump({"paper_paths": paper_paths_to_load, "dois": dois_to_load}, f)

                logging.info(f"Loading {len(paper_paths_to_load)} tei papers")

                paper_details.extend(list(process_map(load_paper, paper_paths_to_load, dois_to_load, max_workers=10, chunksize=4096)))

                paper_paths_to_load = []
                dois_to_load = []

                logging.info(f"Checking Elsevier XML")
                for doi in tqdm(dois_to_fetch):
                    paper_path = f"../data/xml-els-tei/{doi}.pub2tei.tei.xml"
                    if not os.path.exists(paper_path):
                        continue
                    # check if the file is non-zero size
                    if os.path.getsize(paper_path) == 0:
                        continue
                    paper_paths_to_load.append(paper_path)
                    dois_to_load.append(doi)

                # first thing we do is copy the relevent elsevier xmls to ../data/xml-els-filtered/
                # create the path first if it doesn't exist
                logging.info(f"Loading {len(paper_paths_to_load)} Elsevier papers")

                paper_details.extend(list(process_map(load_paper, paper_paths_to_load, dois_to_load, max_workers=10, chunksize=4096)))
            else:
                paper_details = list(process_map(load_paper, paper_files, max_workers=10, chunksize=4096))

            # Load additional papers from abstracts.parquet
            # TODO: Uncomment after evaluation
            #logging.info("Loading papers from abstracts.parquet")
            #abstract_papers = list(papers.load_parquet_papers(include_dois, exclude_dois))
            #paper_details.extend(abstract_papers)

            logging.info(f"paper_details pre-filter: {len(paper_details)}")

            # remove Nones and invalid papers
            paper_details = [paper for paper in paper_details if paper is not None and paper.title and paper.abstract and paper.doi and len(paper.abstract) >= 100]
            logging.info(f"paper_details post-filter: {len(paper_details)}")

            # test that we can get the chunks for each of these papers
            papers_with_fulltext = []

            for paper in tqdm(paper_details):
                try:
                    with open(paper.path, "r") as f:
                        xml_content = f.read()
                    if papers.check_paper_has_full_text(xml_content):
                        papers_with_fulltext.append(paper)
                    else:
                        logging.info(f"Paper {paper.doi} does not have full text")
                except Exception as e:
                    logging.error(f"Error extracting chunks: {e}")

            logging.info(f"papers_with_fulltext: {len(papers_with_fulltext)}")

            paper_details = papers_with_fulltext

            # Remove duplicates by DOI, preferring full-text versions
            unique_paper_details = []
            seen_dois = set()

            # First add all full-text papers
            for paper in paper_details:
                if paper.doi and paper.full_text_available and paper.doi not in seen_dois:
                    unique_paper_details.append(paper)
                    seen_dois.add(paper.doi)

            # Then add abstract-only papers that don't already exist
            # for paper in paper_details:
            #    if paper.doi and not paper.full_text_available and paper.doi not in seen_dois:
            #        unique_paper_details.append(paper)
            #        seen_dois.add(paper.doi)

            paper_details = unique_paper_details

            with open(raw_cache_path, "wb") as f:
                pickle.dump(paper_details, f)

        logging.info(f"Found {len(paper_details)} papers")
        return paper_details

def generate_synthetic_papers(criteria, schema):
    """Helper function to generate synthetic papers when needed"""
    generated_papers = []
    for i in range(0, 3):
        logging.info(f"Generating synthetic papers {i}")
        prompt = prompts.synthetic_bootstrap_examples_prompt(criteria, schema, [a["title"] for a in generated_papers])
        response_obj, stats, log_obj = llms.call_with_prompt(None, prompt, schema=schema, temperature=2.0, max_tokens=8192)
        generated_papers.extend(response_obj["generated"])

    for generated_paper in generated_papers:
        logging.info(f"Generated paper: {generated_paper['title']}\n{generated_paper['abstract']}\n------")
    return generated_papers

def get_paper_texts(papers_list, synthetic_papers):
    """Helper function to combine real and synthetic paper texts"""

    texts = []
    for paper in papers_list:
        truncated_title = paper.title[:151] if paper.title else ""
        truncated_abstract = paper.abstract[:2135] if paper.abstract else ""
        texts.append(f"{truncated_title}\n{truncated_abstract}")
    for paper in synthetic_papers:
        texts.append(f"{paper['title']}\n{paper['abstract']}")
    return texts

def get_model():
    model = SentenceTransformer("nomic-ai/modernbert-embed-base", trust_remote_code=True, truncate_dim=256, model_kwargs={"torch_dtype": "bfloat16"})
    return model

def do_ranking(pipeline_id, pipeline_model, node_id, seeded_papers, num_top = 64):
    all_papers = list(all_papers_generator(pipeline_id, pipeline_model))

    model_external_ids = [(r["external_id"], json.loads(r["data"])["data"]["include"]) for r in pipeline_model.get_results_external_ids(node_id)]

    # we only want dois, so filter external_ids to those prefixed with doi:
    model_dois = [(external_id.replace("doi:", ""), included) for (external_id, included) in model_external_ids if external_id.startswith("doi:")]

    model_included_dois = [doi for (doi, included) in model_dois if included]
    model_excluded_dois = [doi for (doi, included) in model_dois if not included]

    all_papers_dois = {paper.doi:i for i, paper in enumerate(all_papers)}

    seeded_idxs = [all_papers_dois.get(paper.doi, -1) for paper in seeded_papers]
    seeded_idxs = [idx for idx in seeded_idxs if idx != -1]

    model_included_idxs = [all_papers_dois.get(doi, -1) for doi in model_included_dois]
    model_included_idxs = [idx for idx in model_included_idxs if idx != -1]

    model_excluded_idxs = [all_papers_dois.get(doi, -1) for doi in model_excluded_dois]
    model_excluded_idxs = [idx for idx in model_excluded_idxs if idx != -1]

    # first thing we do is get the embeddings for included/excluded papers
    node = pipeline_model.get_node(node_id)
    criteria = node["criteria_inclusion"]
    schema = {
        "type": "object",
        "properties": {
            "generated": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "abstract": {"type": "string"}
                    },
                    "required": ["title", "abstract"],
                    "additionalProperties": False
                }
            },
        },
        "additionalProperties": False,
        "required": ["generated"]
    }

    synthetic_included = []

    # try to load cached synthetic papers first
    synthetic_cache_path = f".cache/{pipeline_id}_synthetic.pkl"
    if os.path.exists(synthetic_cache_path):
        with open(synthetic_cache_path, "rb") as f:
            synthetic_included = pickle.load(f)
    else:
        synthetic_included = generate_synthetic_papers(criteria, schema)

        with open(synthetic_cache_path, "wb") as f:
            pickle.dump(synthetic_included, f)
        # also write out the synthetic papers in a csv
        with open(f".cache/{pipeline_id}_synthetic_included.csv", "w") as f:
            for paper in synthetic_included:
                f.write(f"{paper['title']}\t{paper['abstract']}\n")

    model_included_papers = [all_papers[i] for i in model_included_idxs]

    model_included_text = get_paper_texts(model_included_papers, synthetic_included)
    model_included_text = [add_task_prefix(text) for text in model_included_text]

    model_excluded_papers = [all_papers[i] for i in model_excluded_idxs]
    model_excluded_text = get_paper_texts(model_excluded_papers, [])
    model_excluded_text = [add_task_prefix(text) for text in model_excluded_text]

    all_papers_texts = None

    # start vectorizing the papers
    if os.path.exists(f".cache/{pipeline_id}/hashing_vectorizer.pkl"):
        logging.info("Loading HashingVectorizer from cache")
        vectorizer = pickle.load(open(f".cache/{pipeline_id}/hashing_vectorizer.pkl", "rb"))
        logging.info("Loading sparse embeddings from cache")
        sparse_embeddings = sparse.load_npz(f".cache/{pipeline_id}/sparse_embeddings.npz")
    else:
        logging.info("Building HashingVectorizer")
        all_papers_texts = get_paper_texts(all_papers, [])
        vectorizer = HashingVectorizer(
            n_features=2**18,
            ngram_range=(1, 2),
            stop_words="english",
            norm='l2',
            lowercase=True,
        )
        logging.info("Fitting HashingVectorizer")
        sparse_embeddings = vectorizer.fit_transform(all_papers_texts)
        os.makedirs(f".cache/{pipeline_id}", exist_ok=True)
        pickle.dump(vectorizer, open(f".cache/{pipeline_id}/hashing_vectorizer.pkl", "wb"))
        sparse.save_npz(f".cache/{pipeline_id}/sparse_embeddings.npz", sparse_embeddings)
    # end vectorizing the papers

    # start embeddingding the papers
    model = get_model()

    logging.info("Encoding included papers")
    included_embeddings = model.encode(
        model_included_text,
        batch_size=128,
        convert_to_tensor=True,
    )

    # included_embeddings is a torch tensor
    included_embeddings = sparse.csr_matrix(included_embeddings.float().cpu().numpy())
    # we also need the included_sparse_embeddings
    included_sparse_embeddings = vectorizer.transform(model_included_text)

    logging.info(f"Included papers shape: {included_embeddings.shape}")
    logging.info(f"Included sparse papers shape: {included_sparse_embeddings.shape}") 

    included_labels = np.ones(included_embeddings.shape[0], dtype=np.int32)

    included_all_embeddings = sparse.hstack([included_embeddings, included_sparse_embeddings], format="csr")
    logging.info(f"Included all papers shape: {included_all_embeddings.shape}")

    logging.info("Encoding excluded papers")
    # Check if model_excluded_text is empty
    if len(model_excluded_text) == 0:
        logging.warning("No excluded papers found. Using an empty matrix for excluded papers.")
        excluded_embeddings = sparse.csr_matrix((0, included_embeddings.shape[1]))
        excluded_sparse_embeddings = sparse.csr_matrix((0, included_sparse_embeddings.shape[1]))
        excluded_labels = np.zeros(0, dtype=np.int32)
    else:
        excluded_embeddings = model.encode(
            model_excluded_text,
            batch_size=128,
            convert_to_tensor=True,
        )
        excluded_embeddings = sparse.csr_matrix(excluded_embeddings.float().cpu().numpy())
        excluded_sparse_embeddings = vectorizer.transform(model_excluded_text)
        excluded_labels = np.zeros(excluded_embeddings.shape[0], dtype=np.int32)

    logging.info(f"Excluded papers shape: {excluded_embeddings.shape}")
    logging.info(f"Excluded sparse papers shape: {excluded_sparse_embeddings.shape}")

    excluded_all_embeddings = sparse.hstack([excluded_embeddings, excluded_sparse_embeddings], format="csr")

    logging.info(f"Excluded all papers shape: {excluded_all_embeddings.shape}")

    training_data = sparse.vstack([included_all_embeddings, excluded_all_embeddings], format="csr")
    training_labels = np.concatenate([included_labels, excluded_labels], axis=0)

    # now remove the model and clear the cache (since we'll need this space)
    del model
    torch.cuda.empty_cache()

    tensor_cache = f".cache/{pipeline_id}_embeddings"

    if os.path.exists(f"{tensor_cache}.npy"):
        logging.info("Loading embeddings from cache")
        embeddings = np.load(f"{tensor_cache}.npy")

        logging.info("Loaded embeddings from cache")
    else:
        logging.info("Loading SentenceTransformer model")
        model = get_model()
        model.compile()

        logging.info("Encoding all papers")

        if not all_papers_texts:
            all_papers_texts = get_paper_texts(all_papers, [])

        embeddings = model.encode(
            all_papers_texts,
            batch_size=128,
            convert_to_tensor=True,
        )

        embeddings = F.normalize(embeddings, p=2, dim=1).float().cpu().numpy()

        np.save(tensor_cache, embeddings)

        del model
        torch.cuda.empty_cache()
        all_papers_texts = None

        logging.info("Embeddings saved to cache")
    # done embeddingding the papers

    # concatenate the embeddings with the sparse embeddings (row-wise)
    embeddings = sparse.csr_matrix(embeddings)
    sparse_embeddings = sparse_embeddings.tocsr()

    logging.info(f"Sparse embeddings shape: {sparse_embeddings.shape}")
    logging.info(f"Embeddings shape: {embeddings.shape}")

    all_embeddings = sparse.hstack([embeddings, sparse_embeddings], format="csr")
    logging.info(f"All embeddings shape: {all_embeddings.shape}")

    if len(model_excluded_text) == 0:
        return zip(random.sample(all_papers, num_top), range(num_top)), 0       
    else:
        # we have some included, some excluded
        # now we do logistic regression
        logmodel = LogisticRegression(
                C=1.0,
                class_weight='balanced',
                max_iter=1000,
                solver='liblinear'
        )

        logging.info("Fitting logistic regression model")
        logmodel.fit(training_data, training_labels)
        logging.info("Logistic regression model fitted")

        logging.info("Scoring all papers")
        all_scores = logmodel.predict_proba(all_embeddings)[:, 1]
        logging.info("All scores calculated")
        # make a copy of the scores for later ranking
        ranking_scores = all_scores.copy()
        # we need to set the scores to 0 of anything we've seen before
        all_scores[model_included_idxs] = 0
        all_scores[model_excluded_idxs] = 0
        # sort the papers by their score
        top_idxs = np.argsort(all_scores)[::-1][:num_top]
        top_scores = all_scores[top_idxs]
        top_papers = [all_papers[i] for i in top_idxs]
        top_papers_weights = [(paper, score) for paper, score in zip(top_papers, top_scores)]

        # now we need to figure out ranking
        ranked_idxs = np.argsort(ranking_scores)[::-1]
        rankings = np.zeros(len(ranking_scores), dtype=np.int32)
        rankings[ranked_idxs] = np.arange(len(ranked_idxs))
        # now we need to get the ranks of the included papers
        included_ranks = rankings[model_included_idxs]
        # get the ranks of the excluded papers
        excluded_ranks = rankings[model_excluded_idxs]

        rank_data = []
        rank_data.extend(zip(included_ranks, [1] * len(included_ranks)))
        rank_data.extend(zip(excluded_ranks, [0] * len(excluded_ranks)))
        rank_data = np.array(rank_data)

        logging.info(f"Rank data shape: {rank_data.shape}")

        fit_result = fit_inhomogeneous_poisson_process(rank_data, 0, len(all_papers))
        
        if fit_result:
            relevant_estimate = fit_result["total_relevant"]

            # Extract percentile values directly - these already represent absolute numbers, not incremental values
            low_percentiles = [a[0] for (k,a) in fit_result["percentiles"].items()]

            cumulative_low = low_percentiles 
            
            high_percentiles = [a[1] for (k, a) in fit_result["percentiles"].items()]

            cumulative_high = high_percentiles
            
            remaining_relevant = [int(a[2]) for (k, a) in fit_result["percentiles"].items()]

            cumulative_relevant = remaining_relevant

            ranking_data = {
                "low_percentiles": low_percentiles,
                "cumulative_low": cumulative_low,
                "high_percentiles": high_percentiles,
                "cumulative_high": cumulative_high,
                "remaining_relevant": remaining_relevant,
                "cumulative_relevant": cumulative_relevant,
                "total_relevant": fit_result["total_relevant"],
                "total_found": len(model_included_idxs),
                "papers_per_bucket": len(all_papers) / 100,
                "percentage_found": len(model_included_idxs) / fit_result["total_relevant"],
                "total_percentiles": fit_result["total_percentiles"],
            }

            pipeline_model.update_node_ranking_data(node_id, ranking_data)

            return top_papers_weights, relevant_estimate

    return top_papers_weights, 0
    # return top_papers_weights, random_papers_weights, relevant_estimate


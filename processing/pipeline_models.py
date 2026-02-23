"""Database operations for the pipeline processing system.
This module provides a thread-safe SQLite interface for:
- Managing papers and their full-text availability status
- Tracking paper processing results
- Managing pipeline state and configuration
"""
import sqlite3
from contextlib import contextmanager
import threading
from functools import wraps
import json
import logging

def check_thread(f):
    """Decorator to ensure SQLite operations happen on the same thread that created the connection"""
    @wraps(f)
    def wrapper(self, *args, **kwargs):
        if threading.get_ident() != self.thread_id:
            raise RuntimeError("SQLite connection accessed from different thread")
        return f(self, *args, **kwargs)
    return wrapper

class PipelineModel:
    """Thread-safe interface to the pipeline SQLite database.
    
    Handles all database operations including:
    - Paper creation and updates
    - Node result tracking
    - Pipeline status management
    
    Each instance maintains its own SQLite connection bound to a specific thread.
    Use thread_pipeline_model() for operations that need to happen on different threads.
    """
    def __init__(self, db_path):
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self.cursor = self.conn.cursor()
        self.thread_id = threading.get_ident()

    @contextmanager
    def thread_pipeline_model(self):
        model = PipelineModel(self.db_path)
        yield model
        model.close()

    @check_thread
    def get_pipelines(self):
        self.cursor.execute("""
            SELECT id, name, description, is_active, created_at, 
                   total_papers, total_processed_tokens, total_generated_tokens
            FROM core_pipeline
        """)
        return self.cursor.fetchall()

    @check_thread
    def get_pipeline(self, pipeline_id):
        self.cursor.execute("""
            SELECT id, name, description, is_active, created_at,
                   total_papers, total_processed_tokens, total_generated_tokens
            FROM core_pipeline
            WHERE id = ?
        """, (pipeline_id,))
        return self.cursor.fetchone()

    @check_thread
    def update_pipeline(self, pipeline_id, papers=0, processed_tokens=0, generated_tokens=0):
        self.cursor.execute("""
            UPDATE core_pipeline
            SET total_papers = total_papers + ?,
                total_processed_tokens = total_processed_tokens + ?,
                total_generated_tokens = total_generated_tokens + ?
            WHERE id = ?
        """, (papers, processed_tokens, generated_tokens, pipeline_id))
        self.conn.commit()

    @check_thread
    def get_nodes(self, pipeline_id):
        self.cursor.execute("""
            SELECT *
            FROM core_node
            WHERE pipeline_id = ?
        """, (pipeline_id,))
        return self.cursor.fetchall()

    @check_thread
    def get_node(self, node_id):
        self.cursor.execute("""
            SELECT *
            FROM core_node
            WHERE id = ?
        """, (node_id,))
        return self.cursor.fetchone()

    # updates currenty_strategy and strategy_state of a node
    @check_thread
    def update_node(self, node_id, current_strategy, strategy_state):
        self.cursor.execute("""
            UPDATE core_node
            SET current_strategy = ?,
                strategy_state = ?
            WHERE id = ?
        """, (current_strategy, strategy_state, node_id))
        self.conn.commit()

    @check_thread
    def update_node_ranking_data(self, node_id, ranking_data):
        ranking_data = json.dumps(ranking_data)
        self.cursor.execute("""
            UPDATE core_node
            SET criteria_ranking_data = ?
            WHERE id = ?
        """, (ranking_data, node_id))
        self.conn.commit()

    # returns all parent nodes of a given node
    @check_thread
    def get_node_parents(self, node_id):
        self.cursor.execute("""
            SELECT *
            FROM core_node
            WHERE id IN (
                SELECT from_node_id
                FROM core_nodeconnection
                WHERE to_node_id = ?
            )
        """, (node_id,))
        return self.cursor.fetchall()

    # returns all child nodes of a given node
    @check_thread
    def get_node_children(self, node_id):
        self.cursor.execute("""
            SELECT *
            FROM core_node
            WHERE id IN (
                SELECT to_node_id
                FROM core_nodeconnection
                WHERE from_node_id = ?
            )
        """, (node_id,))
        return self.cursor.fetchall()

    @check_thread
    def get_seed_papers(self, pipeline_id):
        self.cursor.execute("""
            SELECT p.id, p.pipeline_id, p.external_id, p.title, p.abstract,
                   p.xml_content, p.pdf_location, p.created_at, 
                   p.full_text_available, p.user_download_failed
            FROM core_paper p
            JOIN core_seedpaper sp ON p.id = sp.paper_id
            WHERE sp.pipeline_id = ?
        """, (pipeline_id,))
        return self.cursor.fetchall()

    @check_thread
    def get_number_of_papers(self, pipeline_id):
        self.cursor.execute("""
            SELECT COUNT(*) as count
            FROM core_paper
            WHERE pipeline_id = ?
        """, (pipeline_id,))
        return self.cursor.fetchone()['count']

    @check_thread
    def get_paper(self, pipeline_id, paper_id):
        self.cursor.execute("""
            SELECT id, pipeline_id, external_id, title, abstract, xml_content,
                   pdf_location, created_at, full_text_available, user_download_failed
            FROM core_paper
            WHERE pipeline_id = ? AND id = ?
        """, (pipeline_id, paper_id))
        return self.cursor.fetchone()

    @check_thread
    def get_paper_by_external_id(self, pipeline_id, external_id):
        self.cursor.execute("""
            SELECT id, pipeline_id, external_id, title, abstract, xml_content,
                   pdf_location, created_at, full_text_available, user_download_failed
            FROM core_paper
            WHERE pipeline_id = ? AND external_id = ?
        """, (pipeline_id, external_id))
        return self.cursor.fetchone()

    @check_thread
    def create_paper(self, pipeline_id, external_id, title, abstract, xml_content=None, pdf_location=None, full_text_available=True):
        """Create a new paper record in the database.
        
        Args:
            pipeline_id: ID of the pipeline this paper belongs to
            external_id: Unique identifier (DOI or file path)
            title: Paper title
            abstract: Paper abstract
            xml_content: TEI XML content if available
            pdf_location: Path to PDF file if available
            full_text_available: Whether we have access to the full text
        """
        self.cursor.execute("""
            INSERT INTO core_paper (pipeline_id, external_id, title, abstract,
                                  xml_content, created_at, pdf_location, full_text_available,
                                  user_download_failed)
            VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP, ?, ?, ?)
        """, (pipeline_id, external_id, title, abstract, xml_content, pdf_location, full_text_available, False))
        self.conn.commit()
        return self.cursor.lastrowid

    @check_thread
    def clean_unreviewed_node_results(self, pipeline_id):
        self.cursor.execute("""
            DELETE FROM core_papernoderesult
            WHERE paper_id IN (
                SELECT id
                FROM core_paper
                WHERE pipeline_id = ?
            ) AND reviewed = 0
        """, (pipeline_id,))
        self.conn.commit()

    @check_thread
    def get_node_result(self, node_id, paper_id):
        self.cursor.execute("""
            SELECT id, paper_id, node_id, data, reviewed, reviewer_id, run_id, 
                   score, state, result_node_order, votes, debug
            FROM core_papernoderesult
            WHERE node_id = ? AND paper_id = ?
        """, (node_id, paper_id))
        return self.cursor.fetchone()

    @check_thread
    def get_node_results(self, node_id, only_reviewed=False, full_text_available=True, run_id=None, include_only=None):
        conditions = ["node_id = ?", "state = 'S'"]
        params = [node_id]
        if only_reviewed:
            conditions.append("reviewed = 1")
        if run_id is not None:
            conditions.append("run_id = ?")
            params.append(run_id)
        if include_only is not None:
            val = "1" if include_only else "0"
            conditions.append("json_extract(data, '$.data.include') = " + val)
        if full_text_available:
            conditions.append("core_paper.full_text_available = 1")
        where_clause = " AND ".join(conditions)
        query = f"""
            SELECT core_papernoderesult.id AS id, core_paper.id AS paper_id, node_id, 
                   data, reviewed, reviewer_id, run_id, score, votes, result_node_order, debug
            FROM core_papernoderesult
            INNER JOIN core_paper ON core_paper.id = core_papernoderesult.paper_id
            WHERE {where_clause}
            ORDER BY RANDOM()
        """
        self.cursor.execute(query, params)
        return self.cursor.fetchall()

    # for a given parent_node_id and child_node_id, gets all the results from the parent node that aren't 
    # already in the child node's results. Optionally restricts to only those that have been reviewed or
    # have full text available
    @check_thread
    def get_parent_node_results_to_process(self, parent_node_id, child_node_id, only_reviewed=False, full_text_available=True, num_results=None):
        reviewed_sql = ""
        if num_results is None:
            limit = ""
        else:
            limit = f"LIMIT {num_results}"
        if only_reviewed:
            reviewed_sql = "AND pnr.reviewed = 1"
        self.cursor.execute(f"""
            SELECT pnr.id, pnr.paper_id, pnr.node_id, pnr.data, pnr.reviewed, 
                   pnr.reviewer_id, pnr.run_id, pnr.score, pnr.votes, 
                   pnr.result_node_order, pnr.debug
            FROM core_papernoderesult pnr
            JOIN core_paper p ON p.id = pnr.paper_id
            WHERE pnr.node_id = ? AND p.id NOT IN (
                SELECT paper_id
                FROM core_papernoderesult
                WHERE node_id = ? AND state = 'S'
            ) {reviewed_sql} AND p.full_text_available = ?
            ORDER BY pnr.result_node_order ASC {limit}
        """, (parent_node_id, child_node_id, full_text_available))
        return self.cursor.fetchall()

    # returns the external_ids and their corresponding results for a given node
    @check_thread
    def get_results_external_ids(self, node_id):
        self.cursor.execute("""
            SELECT p.external_id, r.data, r.result_node_order
            FROM core_paper p
            JOIN core_papernoderesult r ON p.id = r.paper_id
            WHERE r.node_id = ? AND r.state = 'S'
            ORDER BY r.result_node_order ASC
        """, (node_id,))
        return self.cursor.fetchall()

    @check_thread
    def get_next_result_node_order(self, node_id):
        """Get the next result_node_order value for a node"""
        self.cursor.execute("""
            SELECT COALESCE(MAX(result_node_order), 0) + 1 as next_order
            FROM core_papernoderesult
            WHERE node_id = ?
        """, (node_id,))
        return self.cursor.fetchone()['next_order']

    @check_thread
    def create_node_result(self, paper_id, node_id, data, run_id, score, votes, state, debug="{}", reviewed=False, reviewer_id=None):
        # Get the next result_node_order value for this node
        next_order = self.get_next_result_node_order(node_id)
        
        self.cursor.execute("""
            INSERT INTO core_papernoderesult (paper_id, node_id, data, run_id, reviewed, reviewer_id, state, debug, score, votes, result_node_order, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
        """, (paper_id, node_id, data, run_id, reviewed, reviewer_id, state, debug, score, votes, next_order))
        self.conn.commit()
        return self.cursor.lastrowid

    @check_thread
    def get_doi_filters(self, pipeline_id):
        """Return all DoiFilter records for a given pipeline."""
        self.cursor.execute(
            "SELECT id, pipeline_id, filter_contents FROM core_doifilter WHERE pipeline_id = ?",
            (pipeline_id,)
        )
        return self.cursor.fetchall()

    def close(self):
        if threading.get_ident() == self.thread_id:
            self.conn.close()
        else:
            raise RuntimeError("SQLite connection accessed from different thread")

    @check_thread
    def create_trace(self, pipeline_id, msg_type, paper_title, run_id, node_id=None, connection_id=None):
        self.cursor.execute("""
            INSERT INTO core_tracing (pipeline_id, msg_type, node_id, connection_id, paper_title, run_id, created_at)
            VALUES (?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
        """, (pipeline_id, msg_type, node_id, connection_id, paper_title, run_id))
        self.conn.commit()
        return self.cursor.lastrowid
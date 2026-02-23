"""Functions and classes for handling papers and their content.
This module provides functionality for:
- Loading papers from both TEI XML and parquet sources
- Converting DOIs to URLs and filesystem-safe paths
- Processing PDFs (to be implemented)
"""
import json
from xml.etree import ElementTree as ET
import logging
import os
from typing import List, Optional, Iterator
import spacy
import re
from tqdm import tqdm
import pandas as pd

class Paper:
    """Represents a scientific paper with its metadata and content availability status.
    Can be created either from TEI XML (full-text) or from abstract-only data."""
    def __init__(
        self,
        title: Optional[str] = None,
        keywords: Optional[str] = None,
        abstract: Optional[str] = None,
        doi: Optional[str] = None,
        path: Optional[str] = None,
        full_text_available: bool = False
    ):
        self.title = title
        self.keywords = keywords
        self.abstract = abstract
        self.doi = doi
        self.path = path
        self.full_text_available = full_text_available

    def __getattr__(self, name):
        """Handle missing attributes for backward compatibility"""
        if name == 'full_text_available':
            # Default to True if we have a path (XML file), False otherwise
            self.full_text_available = self.path is not None
            return self.full_text_available
        raise AttributeError(f"'Paper' object has no attribute '{name}'")

    @classmethod
    def from_parquet_row(cls, row) -> 'Paper':
        """Create a Paper object from a row in the abstracts parquet file"""
        return cls(
            title=row['title'],
            abstract=row['abstract'],
            doi=row['doi'],
            path=None,
            full_text_available=False,  # These papers only have abstracts
        )

    def __repr__(self) -> str:
        return f"Paper(title='{self.title}', doi='{self.doi}', path='{self.path}', full_text_available={self.full_text_available})"

    def __str__(self) -> str:
        return f"Paper(title='{self.title}', doi='{self.doi}', path='{self.path}', full_text_available={self.full_text_available})"

def get_paper_xml(xml_file: str) -> Optional[str]:
    """
    Extracts the XML content from a TEI XML file

    Args:
    xml_file (str): path to the XML file

    Returns:
    Optional[str]: the XML content
    """
    try:
        with open(xml_file, "r") as f:
            return f.read()

    except Exception as e:
        logging.error(f"Error extracting XML content from {xml_file}: {e}")
        return None

def get_paper_details(xml_file: str) -> Optional[Paper]:
    with open(xml_file, "r") as f:
        return get_paper_details_xml(f.read(), xml_file)

nlp = spacy.load("en_core_web_sm")

def check_paper_has_full_text(xml_data: str) -> bool:
    """
    Check if a paper has meaningful full text content.
    
    Returns True only if:
    1. The paper has div elements in the body
    2. At least one div contains actual text content (not just empty elements)
    
    Args:
        xml_data (str): The XML content of the paper
        
    Returns:
        bool: True if the paper has meaningful full text, False otherwise
    """
    try:
        root = ET.fromstring(xml_data)
        divs = root.findall(".//{http://www.tei-c.org/ns/1.0}div")
        
        # Check if we have divs and at least one contains non-empty text
        for div in divs:
            # Get all text content from this div
            text_content = " ".join(div.itertext()).strip()
            if text_content:  # If there's any non-whitespace text
                return True
                
        return False  # No divs with meaningful content found
    except Exception as e:
        logging.error(f"Error checking for full text: {e}")
        return False

def get_paper_chunks(xml_data: str):
    try:           
        # Process TEI XML format
        root = ET.fromstring(xml_data)

        # get all divs
        divs = root.findall(".//{http://www.tei-c.org/ns/1.0}div")

        # for each div, extract and concatenate the text for all elements
        chunks = []

        for div in divs:
            # divs to ignore:
            # <div type="acknowledgement">
            # <div type="availability">
		    # <div type="annex">
		    # <div type="references">
            if div.attrib.get("type") in ["acknowledgement", "availability", "annex", "references"]:
                continue
            texts = [t for t in div.itertext() if len(t.strip()) > 0]
            div_text = " ".join([t.strip() for t in texts])
            doc = nlp(div_text)
            sentences = [sent.text.strip() for sent in doc.sents if len(sent.text.strip()) > 0]
            chunks.append({"sentences": sentences})

        return chunks
    except Exception as e:
        logging.error(f"Error extracting chunks: {e}")
        return []

def get_paper_details_xml(xml_data: str, xml_path: str = None) -> Optional[Paper]:
    """
    Extracts paper details from TEI XML data. If no XML is provided, returns None.

    Args:
    xml_data (str): TEI XML content, or None for abstract-only papers
    xml_path (str, optional): Path to the XML file

    Returns:
    Optional[Paper]: a Paper object containing the details
    """
    if not xml_data:
        return None

    try:
        root = ET.fromstring(xml_data)

        keywords = root.find(".//{http://www.tei-c.org/ns/1.0}keywords")
        keywords_text: Optional[str] = None
        if keywords is not None:
            keywords_text = ",".join(
                [a.strip() for a in keywords.itertext() if len(a.strip()) > 0]
            )

        abstract = root.find(".//{http://www.tei-c.org/ns/1.0}abstract")
        abstract_text: Optional[str] = None
        if abstract is not None:
            abstract_text = " ".join(abstract.itertext())

        title = root.find(".//{http://www.tei-c.org/ns/1.0}title")
        title_text: Optional[str] = None
        if title is not None:
            title_text = " ".join(title.itertext())

        doi = root.find('.//{http://www.tei-c.org/ns/1.0}idno[@type="DOI"]')
        doi_text: Optional[str] = None
        if doi is not None:
            doi_text = doi.text

        return Paper(
            title=title_text,
            keywords=keywords_text,
            abstract=abstract_text,
            doi=doi_text,
            path=xml_path,
            full_text_available=True  # These papers have full text XML
        )
    except Exception as e:
        logging.error(f"Error extracting details from XML: {e}")
        return None

def load_parquet_papers(include_dois, exclude_dois) -> Iterator[Paper]:
    """Load papers from the abstracts.parquet file"""
    try:
        df = pd.read_parquet("../data/all_abstracts.parquet")
        for _, row in df.iterrows():
            paper = Paper.from_parquet_row(row)
            if len(include_dois) > 0 and paper.doi not in include_dois:
                continue
            if paper.doi in exclude_dois:
                continue
            yield paper
    except Exception as e:
        logging.error(f"Error loading abstracts.parquet: {e}")

def get_doi_url(doi: str) -> str:
    """Convert a DOI to its standard URL form at doi.org"""
    if doi.startswith('doi:'):
        doi = doi[4:]
    return f"https://doi.org/{doi}"

def process_pdf(pdf_path: str) -> None:
    """Process a PDF file to extract full text and convert to TEI XML.
    TODO: This is a stub - implement this to:
    1. Extract text from PDF
    2. Convert to TEI XML format
    3. Store the XML in the appropriate location
    """
    # TODO: Implement PDF processing to extract text and convert to TEI XML
    pass

def make_safe_path(doi: str) -> str:
    """Convert a DOI to a filesystem-safe path by replacing '/' with '_'"""
    return doi.replace('/', '_')
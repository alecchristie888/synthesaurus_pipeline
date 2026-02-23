from django.db import models

class Pipeline(models.Model):
    """Defines a pipeline"""
    name = models.CharField(max_length=255)
    description = models.TextField(blank=True)
    is_active = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)
    total_papers = models.IntegerField(default=0)
    total_processed_tokens = models.IntegerField(default=0)
    total_generated_tokens = models.IntegerField(default=0)

    def __str__(self):
        return self.name

    def get_random_paper_for_review(self):
        # get the set of papers for this pipeline with at least one non-reviewed node result and return a random one
        return self.paper_set.filter(results__reviewed=False).order_by('?').first()

    def get_all_papers_with_results(self):
        # gets all papers for this pipeline
        return self.paper_set.filter(results__isnull=False).distinct()

class DoiFilter(models.Model):
    """Contains paths to files that contain DOIs to include or exclude"""
    pipeline = models.ForeignKey(Pipeline, on_delete=models.CASCADE)
    filter_contents = models.JSONField()

    def __str__(self):
        return self.pipeline.name

# Papers already included in the pipeline
class SeedPaper(models.Model):
    """Seed paper for a pipeline (that is a paper that is already included in the pipeline)"""
    pipeline = models.ForeignKey(Pipeline, on_delete=models.CASCADE)
    paper = models.ForeignKey('Paper', on_delete=models.CASCADE)

    def __str__(self):
        return self.title

class NodeConnection(models.Model):
    """A connection between two nodes in a pipeline"""
    pipeline = models.ForeignKey(Pipeline, on_delete=models.CASCADE)
    from_node = models.ForeignKey('Node', on_delete=models.CASCADE, related_name='outgoing_connections')
    to_node = models.ForeignKey('Node', on_delete=models.CASCADE, related_name='incoming_connections')

    def __str__(self):
        return f"{self.from_node.name} -> {self.to_node.name}"

class Node(models.Model):
    """A node in the pipeline processing tree.
    
    Nodes represent different stages of paper processing:
    - Criteria nodes: Filter papers based on inclusion/exclusion criteria
    - Extract nodes: Extract specific data from included papers
    - Filter nodes: Apply additional filtering rules
    - Output nodes: Generate final output
    """
    name = models.CharField(max_length=255)
    pipeline = models.ForeignKey(Pipeline, on_delete=models.CASCADE)
    created_at = models.DateTimeField(auto_now_add=True)
    node_type = models.CharField(max_length=20, choices=[('criteria', 'Criteria'), ('extract', 'Extract'), ('filter', 'Filter'), ('output', 'Output')])
    criteria_inclusion = models.TextField(blank=True)
    criteria_ranking_data = models.JSONField(default=dict)
    extract_schema = models.JSONField(null=True, blank=True)
    extract_short_schema = models.JSONField(null=True, blank=True)
    extract_short_description = models.TextField(blank=True)
    extract_long_description = models.TextField(blank=True)
    current_strategy = models.TextField(blank=True)
    strategy_state = models.JSONField(default=dict)
    filter_expression = models.TextField(blank=True)
    number_of_answers = models.IntegerField(default=1)

    def __str__(self):
        return self.name

    def get_max_possible_to_review(self):
        """Get count of papers that could potentially be reviewed from parent nodes"""
        return PaperNodeResult.successes().filter(node=self.parent, reviewed=True).exclude(paper__results__node=self).count()

    def get_parents(self):
        """Get all parent nodes that feed into this node"""
        return Node.objects.filter(outgoing_connections__to_node=self)

    def get_children(self):
        """Get all child nodes that this node feeds into"""
        return Node.objects.filter(incoming_connections__from_node=self)

    def get_results(self):
        """Get all paper results for this node"""
        return PaperNodeResult.successes().filter(node=self)

    def get_reviewed_results(self):
        """Get only the paper results that have been reviewed"""
        return PaperNodeResult.successes().filter(node=self, reviewed=True)

    def get_unreviewed_results(self):
        """Get only the paper results that need review"""
        return PaperNodeResult.successes().filter(node=self, reviewed=False)

    def get_input_results(self):
        """Get results from the first parent node if one exists"""
        parents = self.get_parents()
        if parents:
            return PaperNodeResult.successes().filter(node=parents[0])
        else:
            return PaperNodeResult.successes().none()

    def get_papers_needing_download(self):
        """Get count of papers that need full text downloads.
        
        Only applies to criteria nodes. Returns count of papers where:
        - Full text is not available
        - Previous download attempts haven't failed
        """
        if self.node_type != 'criteria':
            return 0
        return self.papernoderesult_set.filter(
            data__data__include=True,
            paper__full_text_available=False,
            paper__user_download_failed=False
        ).count()
    
    # these are papers that have been processed by the parent node
    # but not by this node (and which have full text available)
    def get_papers_to_process(self):
        """Get papers that need processing by this node"""
        parents = self.get_parents()
        if not parents:
            return Paper.objects.none()
        return Paper.objects.filter(results__node=parents[0], results__paper__full_text_available=True).exclude(results__node=self)


class Paper(models.Model):
    """Papers in the system"""
    pipeline = models.ForeignKey(Pipeline, on_delete=models.CASCADE)
    external_id = models.CharField(max_length=255, unique=True)
    title = models.CharField(max_length=500)
    abstract = models.TextField()
    xml_content = models.TextField(null=True, blank=True)
    pdf_location = models.TextField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    full_text_available = models.BooleanField(default=True)
    user_download_failed = models.BooleanField(default=False)

    class Meta:
        unique_together = ['pipeline', 'external_id']

    def __str__(self):
        return f"{self.external_id} - {self.title}"

    def doi_url(self):
        """Get DOI URL for the paper"""
        # strip doi: from the start of the DOI
        doi = self.external_id.replace('doi:', '')
        return f"https://doi.org/{doi}"

class PaperNodeResultState(models.TextChoices):
    SUCCESS = 'S', 'Success'
    FAILURE = 'F', 'Failure'

class PaperNodeResult(models.Model):
    """The result of running a node on a paper"""
    paper = models.ForeignKey(Paper, on_delete=models.CASCADE, related_name='results')
    created_at = models.DateTimeField(auto_now_add=True)
    # state is an enum of SUCCESS or FAILURE (if FAILURE then only the debug field is populated with error)
    state = models.CharField(max_length=1, choices=PaperNodeResultState.choices, default=PaperNodeResultState.SUCCESS)
    node = models.ForeignKey(Node, on_delete=models.CASCADE)
    result_node_order = models.IntegerField() # the order of this result in the node's results
    run_id = models.IntegerField()
    data = models.JSONField(default=dict)
    reviewed = models.BooleanField(default=False)
    reviewer = models.ForeignKey('auth.User', on_delete=models.SET_NULL, null=True, blank=True)
    # only applies to criteria nodes (and is their ranking score)
    score = models.FloatField(null=True, blank=True)
    # applies to both criteria and extract nodes (and is the number of votes from node.numer_of_answers)
    votes = models.IntegerField(default=0)
    debug = models.JSONField(default=dict)

    @classmethod
    def successes(cls):
        return cls.objects.filter(state=PaperNodeResultState.SUCCESS)

    @classmethod
    def failures(cls):
        return cls.objects.filter(state=PaperNodeResultState.FAILURE)

    def __str__(self):
        return f"{self.node.name} - {self.paper.external_id[:100]}"

    @classmethod
    def only_with_include(cls, node, include):
        return cls.objects.filter(node=node, data__data__include=include)

class Tracing(models.Model):
    """Gives the node currently being run by the pipeline"""
    pipeline = models.ForeignKey(Pipeline, on_delete=models.CASCADE)
    msg_type = models.CharField(max_length=20)
    node = models.ForeignKey(Node, on_delete=models.CASCADE, null=True, blank=True)
    connection = models.ForeignKey(NodeConnection, on_delete=models.CASCADE, null=True, blank=True)
    paper_title = models.CharField(max_length=255)
    run_id = models.IntegerField()
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.node.name} - {self.paper.external_id[:100]}"

class OptimisationRun(models.Model):
    """Stores the results of optimisation runs"""
    pipeline = models.ForeignKey(Pipeline, on_delete=models.CASCADE)
    run_id = models.IntegerField()
    strategy = models.TextField()
    state = models.CharField(max_length=20)
    config = models.JSONField()
    accuracy = models.FloatField()
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.pipeline.name} - {self.run_id}"
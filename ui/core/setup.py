from core.models import Pipeline, Node, NodeConnection, DoiFilter
import json
from django.contrib.auth.models import User
import logging
import sys
import csv

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def create_initial_pipeline():
    # open core/country_states.json
    with open('core/country_states.json') as f:
        country_states = json.load(f)

    # In production, DOIs are loaded from a CSV file of known-include papers.
    # Removed for anonymous review.
    dois = []

    # country states is a list of objects with keys "name" with the country name and then "state" which is a list of objects with "name" keys with the state's name in them
    # we need to convert this to a list of strings in the form "Country, State" and also "Country" for each country
    country_values = [f"{country['name']}, {state['name']}" for country in country_states for state in country['states']] + [country['name'] for country in country_states]
    country_values = sorted(country_values)

    # synthesis a schema for the geographic region. This should be a "location" key with one or more unique values from country_values
    geographic_region_schema = json.loads(f"""{{
      "type": "object",
      "properties": {{
        "location": {{
          "type": "array",
          "maxItems": 10,
          "uniqueItems": true,
          "items": {{
            "type": "string",
            "enum": {json.dumps(country_values)}
          }}
        }}
      }},
      "required": ["location"]
    }}""")

    # since the above schema is massive, we need a shorter one for the prompt that explains the schema
    geographic_short_schema = json.loads(
      """{
        "$schema": "http://json-schema.org/draft-07/schema#",
        "type": "object",
        "properties": {
          "location": {
            "type": "array",
            "maxItems": 10,
            "uniqueItems": true,
            "items": {
              "type": "string",
              "description": "Locations in the form: 'Country, State' or 'Country'",
              "examples": [
                "United Kingdom, Cambridgeshire",
                "South Africa"
              ]
            }
          }
        },
        "required": ["location"]
      }"""
    )

    # Create pipeline
    pipeline = Pipeline.objects.create(
        name="Pipeline",
        description="Initial paper review and data extraction pipeline",
        is_active=True
    )

    # Create the main criteria node
    inclusion_criteria = Node.objects.create(
        name="Inclusion criteria",
        pipeline=pipeline,
        node_type="criteria",
        current_strategy="few_shot",
        number_of_answers=5,
        criteria_inclusion="""Evaluate whether the paper should be included in a [DOMAIN] evidence synthesis by checking these criteria:
Include if ALL of these are true:
- Study measures outcomes from human actions/interventions on the target taxon
- Intervention could feasibly be implemented by practitioners
- Has any form of quantified outcomes, such as:
 - Population measures (abundance, density, occurrence)
 - Community measures (species richness, diversity)
 - Individual measures (survival, reproduction, behavior)
 - Movement/dispersal (habitat use, migration patterns)
 - Outcomes can be positive, negative, or neutral
- For captive studies: must have direct application to wild populations

Exclude if ANY of these are true:
- Only measures changes in human psychology/attitudes without behavioral changes
- Only documents natural processes without human intervention
- Only theoretical modeling without real-world data
- Is a review (e.g systematic) or meta-analysis
- Only about laboratory husbandry without clear conservation applications

If there's uncertainty about whether criteria are met based on the abstract, include for further review.
"""
    )

    # Create extraction nodes
    extraction_nodes = [
        {
            "name": "Study design",
            "extract_short_description": "The study designs for any studies carried out in the paper. This can be one or more of the following: Replicated, Randomized, Paired sites, Controlled, Before-and-after, Site comparison or just Study.",
            "extract_long_description": """Analyze the study design(s) used in this academic paper. For each distinct experiment or intervention test described, identify which of these study design elements were explicitly reported:
- Replicated (intervention repeated across multiple individuals or sites, including nested designs)
- Randomized (intervention allocated randomly at any spatial scale)
- Paired sites (sites matched for environmental conditions across any number of treatment levels)
- Controlled (comparison with groups where the investigators assigned the presence/absence or level of intervention)
- Before-and-after monitoring
- Site comparison (comparison between sites with pre-existing differences in interventions)

If multiple experiments are present, list the study design elements separately for each experiment. If an experiment doesn't clearly report any of these elements, classify it as a "study". Note that "controlled" and "site comparison" are mutually exclusive - a comparison cannot be both, though an experiment may contain separate comparisons of each type. When in doubt between controlled and site comparison, classify as site comparison unless there is clear evidence that investigators assigned the intervention.
""",
            "extract_schema": json.loads("""{"$schema": "http://json-schema.org/draft-07/schema#", "title": "Study Type Classification Schema", "description": "Schema for classifying academic study types in conservation research", "type": "object", "properties": {"studyTypes": {"type": "array", "maxItems": 10, "items": {"type": "string", "enum": ["replicated", "randomized", "paired_sites", "controlled", "before_and_after", "site_comparison", "study"]}, "description": "Array of present study characteristics", "uniqueItems": true, "minItems": 1}}, "required": ["studyTypes"]}""")
        },
        {
            "name": "Habitat type",
            "extract_short_description": "The habitat type in which the intervention took place.",
            "extract_long_description": """The habitat type in which the intervention took place. The IUCN Habitats Classification Scheme provides a standardized hierarchical framework for describing the habitats in which taxa occur. When identifying habitats:

General Guidelines:

1. Always use the most specific category possible when sufficient information is available
2. Use parent categories (e.g., "forest", "wetlands", "marine_coastal") when:
   - There isn't enough information to determine a more specific subcategory
   - The taxon uses multiple subcategories within the parent category
   - You want to indicate presence in the general habitat type without specifying particular subtypes
3. Include all habitats that are important for the taxon's survival
4. Record both current and historical habitats if relevant
5. Document any uncertainty in habitat classification

Hierarchical Structure:

The classification uses a colon-based notation to indicate hierarchy:
- Parent categories have no colon (e.g., "forest", "marine_coastal")
- Subcategories use colons to show their position in the hierarchy (e.g., "forest:boreal", "marine_coastal:sea_cliffs")
- More specific categories may use multiple colons

Major Categories:

1. Forest & Woodland ("forest")
Continuous stands of trees, including both closed and open canopy areas. Parent category used when forest type cannot be specified or multiple types are relevant. Subcategories include boreal, temperate, tropical, etc.

2. Savanna ("savanna")
Transitional zones between grasslands and forests, with grass ground cover and scattered trees. Can be specified as dry or moist if known.

3. Shrubland ("shrubland")
Areas dominated by woody plants smaller than trees. Use parent category for general shrubland habitats. Includes various types from subarctic to tropical.

4. Native Grassland ("grassland")
Areas dominated by grasses and other herbaceous plants. Subdivided by climate and altitude when known.

5. Wetlands ("wetlands")
Areas where water is the primary factor controlling the environment. Numerous subtypes based on water permanence, salinity, and form.

6. Rocky Areas ("rocky_areas")
Inland rocky outcrops and primarily rocky environments.

7. Caves ("caves")
Underground habitats including caves and karst systems.

8. Desert ("desert")
Arid landscapes with sparse vegetation. Can be specified as hot, temperate, or cold if known.

9-13. Marine Systems
Several major marine categories:
- Marine Neritic ("marine_neritic")
- Marine Oceanic ("marine_oceanic")
- Marine Deep Ocean ("marine_deep_ocean")
- Marine Intertidal ("marine_intertidal")
- Marine Coastal ("marine_coastal")
Each has specific subcategories based on depth, substrate, or features.

14-15. Artificial Systems
Human-modified environments divided into:
- Artificial Terrestrial ("artificial_terrestrial")
- Artificial Aquatic ("artificial_aquatic")
Use parent categories for general human-modified environments.

16-18. Special Categories
- Introduced Vegetation ("introduced_vegetation")
- Other ("other")
- Unknown ("unknown")

Required Documentation:

For each habitat recorded, document:
1. Suitability (good, marginal, or unknown)
2. Season of use (resident, breeding, non-breeding, passage)
3. Major importance (yes/no)
4. Any relevant notes or uncertainties
5. Justification for using parent category if a more specific category is not selected

Parent Category Usage Examples:

1. Use "forest" when:
   - The specific forest type is unknown
   - The taxon occurs across multiple forest types
   - You want to indicate general forest dependency

2. Use "marine_coastal" when:
   - Detailed coastal habitat information is unavailable
   - The species uses multiple coastal habitat types
   - The exact coastal habitat type varies seasonally or geographically

3. Use "wetlands" when:
   - The specific wetland type cannot be determined
   - The taxon uses multiple wetland types
   - Wetland use patterns are variable or complex

Additional Considerations:

- Multiple habitats may be recorded for a single taxon
- Consider both breeding and non-breeding habitats for mobile species
- Document any significant changes in habitat use over time
- Note dependencies on specific habitat features or microhabitats
- Consider seasonal variations in habitat use
- Record any specialized habitat requirements
- Explain choice of parent category when used instead of more specific subcategories

This classification system integrates with other IUCN assessment tools and should be used in conjunction with threat classification and other evaluation criteria.""",
            "extract_schema": json.loads("""{
  "type": "object",
  "properties": {
    "habitats": {
      "type": "array",
      "maxItems": 10,
      "items": {
        "type": "string",
        "enum": [
          "forest",
          "forest:boreal",
          "forest:subarctic",
          "forest:subantarctic",
          "forest:temperate",
          "forest:subtropical_tropical_dry",
          "forest:subtropical_tropical_moist_lowland",
          "forest:mangrove_above_high_tide",
          "forest:subtropical_tropical_swamp",
          "forest:subtropical_tropical_moist_montane",
          "savanna",
          "savanna:dry",
          "savanna:moist",
          "shrubland",
          "shrubland:subarctic",
          "shrubland:subantarctic",
          "shrubland:boreal",
          "shrubland:temperate",
          "shrubland:subtropical_tropical_dry",
          "shrubland:subtropical_tropical_moist",
          "shrubland:subtropical_tropical_high_altitude",
          "shrubland:mediterranean",
          "grassland",
          "grassland:tundra",
          "grassland:subarctic",
          "grassland:subantarctic",
          "grassland:temperate",
          "grassland:subtropical_tropical_dry_lowland",
          "grassland:subtropical_tropical_seasonally_wet",
          "grassland:subtropical_tropical_high_altitude",
          "wetlands",
          "wetlands:permanent_rivers_streams",
          "wetlands:seasonal_rivers_streams",
          "wetlands:shrub_dominated",
          "wetlands:bogs_marshes_swamps",
          "wetlands:permanent_freshwater_lakes",
          "wetlands:seasonal_freshwater_lakes",
          "wetlands:permanent_freshwater_marshes",
          "wetlands:seasonal_freshwater_marshes",
          "wetlands:freshwater_springs",
          "wetlands:tundra_wetlands",
          "wetlands:alpine_wetlands",
          "wetlands:geothermal_wetlands",
          "wetlands:permanent_inland_deltas",
          "wetlands:permanent_saline_lakes",
          "wetlands:seasonal_saline_lakes",
          "wetlands:permanent_saline_marshes",
          "wetlands:seasonal_saline_marshes",
          "wetlands:karst_systems",
          "rocky_areas",
          "rocky_areas:inland",
          "caves",
          "caves:dry",
          "caves:other_subterranean",
          "desert",
          "desert:hot",
          "desert:temperate",
          "desert:cold",
          "marine_neritic",
          "marine_neritic:pelagic",
          "marine_neritic:subtidal_rock",
          "marine_neritic:subtidal_loose_rock",
          "marine_neritic:subtidal_sandy",
          "marine_neritic:subtidal_sandy_mud",
          "marine_neritic:subtidal_muddy",
          "marine_neritic:macroalgal",
          "marine_neritic:coral_reef",
          "marine_neritic:seagrass",
          "marine_neritic:estuaries",
          "marine_oceanic",
          "marine_oceanic:epipelagic",
          "marine_oceanic:mesopelagic",
          "marine_oceanic:bathypelagic",
          "marine_oceanic:abyssopelagic",
          "marine_deep_ocean",
          "marine_deep_ocean:continental_slope",
          "marine_deep_ocean:abyssal_plain",
          "marine_deep_ocean:abyssal_mountain",
          "marine_deep_ocean:hadal_trench",
          "marine_deep_ocean:seamount",
          "marine_deep_ocean:deep_sea_vents",
          "marine_intertidal",
          "marine_intertidal:rocky_shoreline",
          "marine_intertidal:sandy_shoreline",
          "marine_intertidal:shingle_shoreline",
          "marine_intertidal:mud_flats",
          "marine_intertidal:salt_marshes",
          "marine_intertidal:tidepools",
          "marine_intertidal:mangrove_submerged_roots",
          "marine_coastal",
          "marine_coastal:sea_cliffs",
          "marine_coastal:coastal_caves",
          "marine_coastal:coastal_sand_dunes",
          "marine_coastal:coastal_brackish_lagoons",
          "marine_coastal:coastal_freshwater_lakes",
          "artificial_terrestrial",
          "artificial_terrestrial:arable_land",
          "artificial_terrestrial:pastureland",
          "artificial_terrestrial:plantations",
          "artificial_terrestrial:rural_gardens",
          "artificial_terrestrial:urban_areas",
          "artificial_terrestrial:subtropical_tropical_heavily_degraded_former_forest",
          "artificial_aquatic",
          "artificial_aquatic:water_storage",
          "artificial_aquatic:ponds",
          "artificial_aquatic:aquaculture_ponds",
          "artificial_aquatic:salt_exploitation",
          "artificial_aquatic:excavations",
          "artificial_aquatic:wastewater_treatment",
          "artificial_aquatic:irrigated_land",
          "artificial_aquatic:seasonal_flooding",
          "artificial_aquatic:canals",
          "artificial_aquatic:karst_systems",
          "artificial_aquatic:marine_structures",
          "artificial_aquatic:mariculture_cages",
          "artificial_aquatic:mari_brackish_culture_ponds",
          "introduced_vegetation",
          "other",
          "unknown"
        ]
      }
    }
  },
  "required": ["habitats"]
}""")
        },
        {
            "name": "Geographic region",
            "extract_schema": geographic_region_schema,
            "extract_short_schema": geographic_short_schema,
            "extract_short_description": "The geographic countries and regions within them in which the intervention took place.",
            "extract_long_description": """The geographic countries and regions within them in which the intervention took place. This is a list of country and states within them that the interventions took place in. If multiple states are mentioned, list all that apply. Give your results in the form "Country:State", for example "United Kingdom:Cambridgeshire". If no specific area in the country is specified then simply use the country name, for example "United Kingdom". Only give locations you are confident in.""",
        }
    ]

    # Create a single Output node
    output_node = Node.objects.create(
        name="Output",
        pipeline=pipeline,
        node_type="output"
    )

    # Create a single Filter node for the criteria (and include)
    inclusion_filter = Node.objects.create(
        name="Inclusion Filter",
        pipeline=pipeline,
        node_type="filter",
        filter_expression="""data['data']['include']"""
    )

    # create a connection from the criteria node to the filter node
    NodeConnection.objects.create(
        pipeline=pipeline,
        from_node=inclusion_criteria,
        to_node=inclusion_filter
    )

    # Create full text verification node
    full_text_criteria = Node.objects.create(
        name="Full text re-examine",
        pipeline=pipeline,
        node_type="extract",
        current_strategy="zero_shot",
        extract_schema=json.loads("""{
            "type": "object",
            "properties": {
                "include": {
                    "type": "boolean"
                }
            },
            "required": ["include"]
        }"""),
        number_of_answers=5,
        extract_short_description="""Include or exclude. Include if study measures quantified outcomes (population, community, individual condition, behavior, or physiological) from human actions/interventions on the target taxon. Interventions must be feasible for practitioners to implement. Captive studies must have direct application to wild populations. Exclude if only about human attitudes without behavior changes, only natural processes, only non-target-taxon outcomes, theoretical modeling without data, reviews/meta-analyses, or lab husbandry without conservation applications.""",
        extract_long_description="""Evaluate whether the paper should be included in a [DOMAIN] evidence synthesis by checking these criteria:
Include if ALL of these are true:
- Study measures outcomes from human actions/interventions on the target taxon
- Intervention could feasibly be implemented by practitioners
- Has any form of quantified outcomes, such as:
 - Population measures (abundance, density, occurrence)
 - Community measures (species richness, diversity)
 - Individual measures (survival, reproduction, behavior)
 - Movement/dispersal (habitat use, migration patterns)
 - Outcomes can be positive, negative, or neutral
- For captive studies: must have direct application to wild populations

Exclude if ANY of these are true:
- Does not explicitly measure any outcomes for the target taxon
- Only measures changes in human psychology/attitudes without behavioral changes
- Only documents natural processes without human intervention
- Only theoretical modeling without real-world data
- Is a review (e.g systematic) or meta-analysis
- Only about laboratory husbandry without clear conservation applications
"""
    )

    # Create filter for full text verification
    full_text_filter = Node.objects.create(
        name="Full Text Filter",
        pipeline=pipeline,
        node_type="filter", 
        filter_expression="""data['data']['include']"""
    )

    # Connect nodes
    NodeConnection.objects.create(
        pipeline=pipeline,
        from_node=inclusion_filter,
        to_node=full_text_criteria
    )

    NodeConnection.objects.create(
        pipeline=pipeline,
        from_node=full_text_criteria,
        to_node=full_text_filter
    )

    # Create all extraction nodes
    nodes = []
    for node_info in extraction_nodes:
        kwargs = {}

        kwargs["extract_schema"] = node_info["extract_schema"]

        if "extract_short_schema" in node_info:
          kwargs["extract_short_schema"] = node_info["extract_short_schema"]

        kwargs["extract_short_description"] = node_info["extract_short_description"]
        kwargs["extract_long_description"] = node_info["extract_long_description"]

        node = Node.objects.create(
            name=node_info["name"],
            node_type="extract",
            current_strategy="zero_shot",
            pipeline=pipeline,
            **kwargs
        )
        node.save()
        nodes.append(node)

        NodeConnection.objects.create(
          pipeline=pipeline,
          from_node=full_text_filter,
          to_node=node
        )

        # create connection from each extract node to output node
        NodeConnection.objects.create(
          pipeline=pipeline,
          from_node=node,
          to_node=output_node
        )

    DoiFilter.objects.create(
        pipeline=pipeline,
        filter_contents={"include": dois}
    )

    User.objects.create_superuser('admin', '', 'changeme')

    return pipeline

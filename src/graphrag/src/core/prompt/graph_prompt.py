"""
Graph Prompt Definitions
"""

class GraphPrompt:
    ONTOLOGY_DISCOVERY = """
    You are an expert in knowledge graph ontology discovery.
    Analyze the following text and identify the key entity types and relationship types that would be most useful for constructing a knowledge graph.
    
    Text:
    {text}
    
    Return the result in JSON format:
    {{
        "entity_types": ["type1", "type2", ...],
        "relation_types": ["relation1", "relation2", ...]
    }}
    """
    
    ENTITY_EXTRACTION_V3_JSON = """-Goal-
    Given a text document and a list of entity types, identify all entities of those types from the text and all relationships among the identified entities.

    -Steps-
    1. Identify all entities. For each identified entity, extract:
    - name: Name of the entity, capitalized
    - type: One of the following types: [{entity_types}]
    - description: Comprehensive description of the entity's attributes and activities
    - evidence: The exact quote from the text supporting this extraction
    - confidence: An integer between 1-10

    2. From the entities identified in step 1, identify all pairs of (source_entity, target_entity) that are *clearly related*.
    For each pair, extract:
    - source: name of the source entity
    - target: name of the target entity
    - type: The type of relationship from [{relation_types}]
    - description: Explanation of why they are related
    - evidence: The exact quote from the text
    - confidence: An integer between 1-10

    3. Output the result strictly in JSON according to the provided schema.

    -Examples-
    ######################
    Example 1:
    Entity_types: [person, organization]
    Relation_types: [works_at]
    Text: Alex is an engineer at Google.
    Output:
    {{
      "entities": [
        {{"name": "Alex", "type": "person", "description": "An engineer mentioned in the context.", "evidence": "Alex is an engineer", "confidence": 10}},
        {{"name": "Google", "type": "organization", "description": "A technology company where Alex works.", "evidence": "engineer at Google", "confidence": 10}}
      ],
      "relations": [
        {{"source": "Alex", "target": "Google", "type": "works_at", "description": "Alex is employed as an engineer at Google.", "evidence": "Alex is an engineer at Google", "confidence": 10}}
      ]
    }}
    #############################

    -Real Data-
    ######################
    Entity_types: {entity_types}
    Relation_types: {relation_types}
    Text: {input_text}
    ######################
    """

    CONTINUE_PROMPT = """
    Many entities or relationships may have been missed in the previous pass. 
    Review the original text again and extract any REMAINING entities and relationships that were not included in your previous response.
    Focus on secondary connections or nuanced entities that might have been overlooked.
    Return ONLY the NEW additions in the same JSON format. If nothing else is found, return empty lists.
    """

    REPAIR_RELATION_V1 = """
    -Goal-
    You are a knowledge graph critic. We have identified two entities that are semantically similar but currently disconnected in our graph.
    Your task is to review the provided context and determine if a valid relationship exists between them.

    -Entities-
    Entity A: {node_a_name} ({node_a_type}) - {node_a_desc}
    Entity B: {node_b_name} ({node_b_type}) - {node_b_desc}

    -Context-
    {context}

    -Instructions-
    1. Scan the context for any direct or indirect evidence of a relationship between Entity A and Entity B.
    2. If a relationship exists, provide:
       - relation_type: A concise type (e.g., "associated_with", "part_of", "influences")
       - description: A brief explanation of the relationship based on the text.
       - confidence: Score 1-10.
    3. If no relationship is supported by the text, set "exists" to false.

    -Constraint-
    Return strictly JSON.

    Example Output (Exists):
    {{
      "exists": true,
      "relation": {{
        "type": "influences",
        "description": "Entity A is described as a key factor in the development of Entity B.",
        "confidence": 9
      }}
    }}

    Example Output (Not Found):
    {{
      "exists": false
    }}
    """

from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List

@dataclass
class TextChunk:
    tokens: int
    chunk_id: str
    content: str
    doc_id: str
    index: int
    title: Optional[str] = field(default=None)

    def to_dict(self) -> dict:
        return {
            'tokens': self.tokens,
            'chunk_id': self.chunk_id,
            'content': self.content,
            'doc_id': self.doc_id,
            'index': self.index,
            'title': self.title
        }

@dataclass
class Entity:
    entity_name: str
    source_id: str
    entity_type: str = field(default="")
    description: str = field(default="")

    def to_dict(self) -> Dict[str, Any]:
        return {
            'entity_name': self.entity_name,
            'source_id': self.source_id,
            'entity_type': self.entity_type,
            'description': self.description
        }

@dataclass
class Relationship:
    src_id: str
    tgt_id: str
    source_id: str
    relation_name: str = field(default="")
    weight: float = field(default=0.0)
    description: str = field(default="")
    keywords: str = field(default="")
    rank: int = field(default=0)

    def to_dict(self) -> Dict[str, Any]:
        return {
            'src_id': self.src_id,
            'tgt_id': self.tgt_id,
            'source_id': self.source_id,
            'relation_name': self.relation_name,
            'weight': self.weight,
            'description': self.description,
            'keywords': self.keywords,
            'rank': self.rank
        }

@dataclass
class LeidenInfo:
    level: int
    cluster: int
    nodes: list[str] = field(default_factory=list)
    edges: list[tuple[str, str]] = field(default_factory=list)
    sub_communities: list[str] = field(default_factory=list)
    title: str = field(default="")
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'level': self.level,
            'cluster': self.cluster,
            'nodes': self.nodes,
            'edges': self.edges,
            'sub_communities': self.sub_communities,
            'title': self.title
        }

@dataclass
class CommunityReport:
    id: str
    title: str
    summary: str
    rating: float
    rating_explanation: str
    findings: list[dict]
    nodes: list[str]
    edges: list[tuple]
    

@dataclass
class StructuralHole:
    node_a: Dict[str, Any]
    node_b: Dict[str, Any]
    diagnosis: Dict[str, Any]
    type: str = "structural_hole"
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_a": self.node_a,
            "node_b": self.node_b,
            "diagnosis": self.diagnosis,
            "type": self.type
        }

@dataclass
class DiagnosisReport:
    job_id: str
    timestamp: str
    global_metrics: Dict[str, Any]
    tasks: List[Dict[str, Any]] # List of StructuralHole dicts
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "timestamp": self.timestamp,
            "global_metrics": self.global_metrics,
            "tasks": self.tasks
        }

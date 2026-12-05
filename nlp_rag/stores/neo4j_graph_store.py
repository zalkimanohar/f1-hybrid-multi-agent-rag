"""Multi-hop Neo4j subgraph retrieval across Driver, Constructor, Race, Circuit, and Season,
with safe local GraphML fallback if Neo4j is offline or returns no matching rows.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional
import networkx as nx
from neo4j import GraphDatabase
from neo4j.exceptions import Neo4jError


class Neo4jMultiGraphStore:
    def __init__(
        self,
        uri: str,
        user: str,
        password: str,
        fallback_graphml: Optional[Path] = None,
        connection_timeout_sec: float = 2.0,
    ) -> None:
        self.uri = uri
        self.user = user
        self.password = password
        self.fallback_graphml = Path(fallback_graphml) if fallback_graphml else None
        self.connection_timeout_sec = float(connection_timeout_sec)
        self._driver = None
        self._cached_graph: Optional[nx.Graph] = None

    def _get_driver(self):
        if self._driver is None:
            self._driver = GraphDatabase.driver(
                self.uri,
                auth=(self.user, self.password),
                connection_acquisition_timeout=self.connection_timeout_sec,
                max_transaction_retry_time=self.connection_timeout_sec,
            )
        return self._driver

    def close(self) -> None:
        if self._driver is not None:
            self._driver.close()
            self._driver = None

    def is_available(self) -> bool:
        try:
            drv = self._get_driver()
            with drv.session() as session:
                session.run("RETURN 1 AS ok").single()
            return True
        except Exception:
            return False

    def run_cypher(self, cypher: str, params: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        try:
            drv = self._get_driver()
            with drv.session() as session:
                res = session.run(cypher, parameters=params or {})
                return [record.data() for record in res]
        except Neo4jError as exc:
            return [{"error": f"Neo4j query failed: {exc}", "cypher": cypher}]
        except Exception as exc:
            return [{"error": f"Neo4j connection unavailable: {exc}", "cypher": cypher}]

    def _load_fallback_graph(self) -> Optional[nx.Graph]:
        if not self.fallback_graphml or not self.fallback_graphml.exists():
            return None
        if self._cached_graph is None:
            self._cached_graph = nx.read_graphml(self.fallback_graphml)
        return self._cached_graph

    def get_multi_hop_subgraph(
        self,
        entity_query: str,
        hops: int = 2,
        limit: int = 15,
    ) -> List[Dict[str, Any]]:
        """Retrieve bounded 1-3 hop subgraph paths around matching entities."""
        bounded_hops = max(1, min(3, int(hops)))
        term = (entity_query or "").strip()
        cypher = f"""
            MATCH p = (n)-[r*1..{bounded_hops}]-(m)
            WHERE toLower(coalesce(n.name, n.driver_name, n.constructor_name, n.circuit_name, toString(id(n))))
                  CONTAINS toLower($term)
            RETURN
                labels(n) AS src_labels,
                coalesce(n.name, n.driver_name, n.constructor_name, n.circuit_name, toString(id(n))) AS src_name,
                [rel IN relationships(p) | type(rel)] AS rel_types,
                labels(m) AS dst_labels,
                coalesce(m.name, m.driver_name, m.constructor_name, m.circuit_name, toString(id(m))) AS dst_name,
                length(p) AS hop_count
            LIMIT $limit
        """
        rows = self.run_cypher(cypher, {"term": term, "limit": int(limit)})
        valid_rows = [r for r in rows if "error" not in r]
        if valid_rows:
            return valid_rows

        return self._fallback_graphml_paths(term, hops=bounded_hops, limit=limit)

    def _fallback_graphml_paths(self, term: str, hops: int = 2, limit: int = 15) -> List[Dict[str, Any]]:
        graph = self._load_fallback_graph()
        if graph is None or graph.number_of_nodes() == 0:
            return []

        q_low = term.lower().strip()
        matches = [
            node
            for node, attrs in graph.nodes(data=True)
            if not q_low or q_low in str(node).lower() or q_low in str(attrs).lower()
        ][:5]
        if not matches:
            matches = list(graph.nodes())[:3]

        paths_out: List[Dict[str, Any]] = []
        for src in matches:
            visited = {src}
            frontier = [(src, [])]
            for depth in range(1, hops + 1):
                next_frontier = []
                for curr, chain in frontier:
                    neighbors = (
                        list(graph.neighbors(curr))
                        if not graph.is_directed()
                        else list(graph.successors(curr)) + list(graph.predecessors(curr))
                    )
                    for nbr in neighbors:
                        if nbr not in visited:
                            visited.add(nbr)
                            edge_data = graph.get_edge_data(curr, nbr) or graph.get_edge_data(nbr, curr) or {}
                            if isinstance(edge_data, dict) and not edge_data:
                                edge_data = {}
                            rel_label = str(edge_data.get("label") or edge_data.get("relation") or "RELATED_TO")
                            new_chain = chain + [rel_label]
                            paths_out.append({
                                "src_name": str(curr),
                                "rel_types": new_chain,
                                "dst_name": str(nbr),
                                "hop_count": depth,
                                "source": "graphml_fallback",
                            })
                            next_frontier.append((nbr, new_chain))
                            if len(paths_out) >= limit:
                                return paths_out
                frontier = next_frontier
        return paths_out[:limit]

    def to_evidence_candidates(self, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        candidates: List[Dict[str, Any]] = []
        for idx, row in enumerate(rows[:15]):
            if "error" in row:
                continue
            rels = " -> ".join(row.get("rel_types", []))
            text = (
                f"[Graph Subgraph | {row.get('hop_count', 1)}-hop] "
                f"{row.get('src_name', 'Entity')} --[{rels}]--> {row.get('dst_name', 'Entity')}"
            )
            candidates.append({
                "id": f"graph_{idx}",
                "source": row.get("source", "neo4j_graph"),
                "text": text,
                "metadata": row,
            })
        return candidates
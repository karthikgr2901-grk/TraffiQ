"""Local AI graph search algorithms: BFS, Dijkstra's Algorithm, and A* Search."""
from __future__ import annotations

import heapq
import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class GraphEdge:
    target: str
    cost: float
    line: str = ""
    line_colour: str = "#176B87"
    is_transfer: bool = False


@dataclass
class TransportGraph:
    nodes: dict[str, dict[str, Any]] = field(default_factory=dict)
    adjacency: dict[str, list[GraphEdge]] = field(default_factory=dict)

    def add_node(self, node_id: str, **attrs: Any) -> None:
        self.nodes[node_id] = dict(attrs)
        self.adjacency.setdefault(node_id, [])

    def add_edge(
        self,
        src: str,
        dst: str,
        cost: float,
        line: str = "",
        line_colour: str = "#176B87",
        is_transfer: bool = False,
        bidirectional: bool = True,
    ) -> None:
        if cost < 0:
            raise ValueError("Dijkstra/A* edge costs must be non-negative.")
        self.adjacency.setdefault(src, []).append(
            GraphEdge(target=dst, cost=cost, line=line, line_colour=line_colour, is_transfer=is_transfer)
        )
        if bidirectional:
            self.adjacency.setdefault(dst, []).append(
                GraphEdge(target=src, cost=cost, line=line, line_colour=line_colour, is_transfer=is_transfer)
            )


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _reconstruct(
    parent: dict[str, tuple[str | None, GraphEdge | None]],
    start: str,
    goal: str,
) -> tuple[list[str], list[dict[str, Any]], float]:
    path: list[str] = []
    edges: list[dict[str, Any]] = []
    total_cost = 0.0
    cur: str | None = goal
    while cur is not None:
        path.append(cur)
        prev, edge = parent[cur]
        if edge is not None:
            total_cost += edge.cost
            edges.append({
                "from": prev,
                "to": cur,
                "cost": round(edge.cost, 4),
                "line": edge.line,
                "line_colour": edge.line_colour,
                "is_transfer": edge.is_transfer,
            })
        cur = prev
    path.reverse()
    edges.reverse()
    return path, edges, round(total_cost, 4)


def bfs_search(graph: TransportGraph, start: str, goal: str) -> dict[str, Any]:
    """Unweighted Breadth-First Search returning minimum-hop path."""
    t0 = time.perf_counter()
    if start not in graph.nodes or goal not in graph.nodes:
        return {"found": False, "algorithm": "BFS", "error": "Unknown source or destination node."}
    if start == goal:
        return {
            "found": True,
            "algorithm": "BFS (Minimum Hops)",
            "path": [start],
            "edges": [],
            "hops": 0,
            "total_cost": 0.0,
            "expanded_nodes": 1,
            "execution_ms": round((time.perf_counter() - t0) * 1000, 3),
        }

    queue = deque([start])
    parent: dict[str, tuple[str | None, GraphEdge | None]] = {start: (None, None)}
    expanded = 0

    while queue:
        u = queue.popleft()
        expanded += 1
        if u == goal:
            path, edges, total_cost = _reconstruct(parent, start, goal)
            return {
                "found": True,
                "algorithm": "BFS (Minimum Hops)",
                "path": path,
                "edges": edges,
                "hops": max(0, len(path) - 1),
                "total_cost": total_cost,
                "cost_unit": "hops / km",
                "expanded_nodes": expanded,
                "execution_ms": round((time.perf_counter() - t0) * 1000, 3),
            }
        for edge in graph.adjacency.get(u, []):
            if edge.target not in parent:
                parent[edge.target] = (u, edge)
                queue.append(edge.target)

    return {
        "found": False,
        "algorithm": "BFS (Minimum Hops)",
        "expanded_nodes": expanded,
        "execution_ms": round((time.perf_counter() - t0) * 1000, 3),
        "error": "No path exists between source and destination.",
    }


def _reconstruct_state(
    parent: dict[tuple[str, str], tuple[tuple[str, str] | None, GraphEdge | None]],
    goal_state: tuple[str, str],
) -> tuple[list[str], list[dict[str, Any]], float]:
    path: list[str] = []
    edges: list[dict[str, Any]] = []
    cur: tuple[str, str] | None = goal_state
    total_cost = 0.0
    while cur is not None:
        node_id, _ = cur
        path.append(node_id)
        prev_state, edge = parent[cur]
        if edge is not None and prev_state is not None:
            total_cost += edge.cost
            edges.append({
                "from": prev_state[0],
                "to": node_id,
                "cost": round(edge.cost, 4),
                "line": edge.line,
                "line_colour": edge.line_colour,
                "is_transfer": edge.is_transfer,
            })
        cur = prev_state
    path.reverse()
    edges.reverse()
    return path, edges, round(total_cost, 4)


def dijkstra_search(
    graph: TransportGraph,
    start: str,
    goal: str,
    transfer_penalty: float = 0.0,
) -> dict[str, Any]:
    """Dijkstra's shortest-path algorithm for non-negative weighted transport graphs (with optional line-transfer penalty)."""
    t0 = time.perf_counter()
    if start not in graph.nodes or goal not in graph.nodes:
        return {"found": False, "algorithm": "Dijkstra", "error": "Unknown source or destination node."}
    if start == goal:
        return {
            "found": True,
            "algorithm": "Dijkstra (Minimum Cost)",
            "path": [start],
            "edges": [],
            "hops": 0,
            "transfers": 0,
            "total_cost": 0.0,
            "expanded_nodes": 1,
            "execution_ms": round((time.perf_counter() - t0) * 1000, 3),
        }

    start_state = (start, "")
    dist: dict[tuple[str, str], float] = {start_state: 0.0}
    parent: dict[tuple[str, str], tuple[tuple[str, str] | None, GraphEdge | None]] = {start_state: (None, None)}
    pq: list[tuple[float, tuple[str, str]]] = [(0.0, start_state)]
    expanded = 0

    while pq:
        d, state = heapq.heappop(pq)
        u, prev_line = state
        if d > dist.get(state, float("inf")) + 1e-9:
            continue
        expanded += 1
        if u == goal:
            path, edges, raw_edge_cost = _reconstruct_state(parent, state)
            transfers = sum(
                1 for i in range(1, len(edges))
                if edges[i]["line"] and edges[i - 1]["line"] and edges[i]["line"] != edges[i - 1]["line"]
            )
            return {
                "found": True,
                "algorithm": "Dijkstra (Minimum Cost)",
                "path": path,
                "edges": edges,
                "hops": max(0, len(path) - 1),
                "transfers": transfers,
                "edge_cost_sum": raw_edge_cost,
                "total_cost": round(d, 4),
                "expanded_nodes": expanded,
                "execution_ms": round((time.perf_counter() - t0) * 1000, 3),
            }
        for edge in graph.adjacency.get(u, []):
            next_line = edge.line or prev_line
            xfer_cost = transfer_penalty if (transfer_penalty > 0.0 and prev_line and edge.line and edge.line != prev_line) else 0.0
            nd = d + edge.cost + xfer_cost
            nxt_state = (edge.target, next_line if transfer_penalty > 0.0 else "")
            if nd < dist.get(nxt_state, float("inf")) - 1e-9:
                dist[nxt_state] = nd
                parent[nxt_state] = (state, edge)
                heapq.heappush(pq, (nd, nxt_state))

    return {
        "found": False,
        "algorithm": "Dijkstra (Minimum Cost)",
        "expanded_nodes": expanded,
        "execution_ms": round((time.perf_counter() - t0) * 1000, 3),
        "error": "No path exists between source and destination.",
    }


def astar_search(
    graph: TransportGraph,
    start: str,
    goal: str,
    heuristic_fn: Callable[[TransportGraph, str, str], float] | None = None,
    transfer_penalty: float = 0.0,
) -> dict[str, Any]:
    """A* search using an admissible geometric Haversine heuristic so optimal cost equals Dijkstra."""
    t0 = time.perf_counter()
    if start not in graph.nodes or goal not in graph.nodes:
        return {"found": False, "algorithm": "A*", "error": "Unknown source or destination node."}
    if start == goal:
        return {
            "found": True,
            "algorithm": "A* Search (Admissible Heuristic)",
            "path": [start],
            "edges": [],
            "hops": 0,
            "transfers": 0,
            "total_cost": 0.0,
            "expanded_nodes": 1,
            "execution_ms": round((time.perf_counter() - t0) * 1000, 3),
        }

    def default_h(g: TransportGraph, a: str, b: str) -> float:
        na, nb = g.nodes.get(a, {}), g.nodes.get(b, {})
        if {"lat", "lon"}.issubset(na) and {"lat", "lon"}.issubset(nb):
            return haversine_km(float(na["lat"]), float(na["lon"]), float(nb["lat"]), float(nb["lon"]))
        return 0.0

    h = heuristic_fn or default_h
    start_state = (start, "")
    g_score: dict[tuple[str, str], float] = {start_state: 0.0}
    parent: dict[tuple[str, str], tuple[tuple[str, str] | None, GraphEdge | None]] = {start_state: (None, None)}
    pq: list[tuple[float, float, tuple[str, str]]] = [(h(graph, start, goal), 0.0, start_state)]
    expanded = 0

    while pq:
        _f, g_u, state = heapq.heappop(pq)
        u, prev_line = state
        if g_u > g_score.get(state, float("inf")) + 1e-9:
            continue
        expanded += 1
        if u == goal:
            path, edges, raw_edge_cost = _reconstruct_state(parent, state)
            transfers = sum(
                1 for i in range(1, len(edges))
                if edges[i]["line"] and edges[i - 1]["line"] and edges[i]["line"] != edges[i - 1]["line"]
            )
            return {
                "found": True,
                "algorithm": "A* Search (Admissible Heuristic)",
                "path": path,
                "edges": edges,
                "hops": max(0, len(path) - 1),
                "transfers": transfers,
                "edge_cost_sum": raw_edge_cost,
                "total_cost": round(g_u, 4),
                "expanded_nodes": expanded,
                "execution_ms": round((time.perf_counter() - t0) * 1000, 3),
            }
        for edge in graph.adjacency.get(u, []):
            next_line = edge.line or prev_line
            xfer_cost = transfer_penalty if (transfer_penalty > 0.0 and prev_line and edge.line and edge.line != prev_line) else 0.0
            ng = g_u + edge.cost + xfer_cost
            nxt_state = (edge.target, next_line if transfer_penalty > 0.0 else "")
            if ng < g_score.get(nxt_state, float("inf")) - 1e-9:
                g_score[nxt_state] = ng
                parent[nxt_state] = (state, edge)
                f_v = ng + h(graph, edge.target, goal)
                heapq.heappush(pq, (f_v, ng, nxt_state))

    return {
        "found": False,
        "algorithm": "A* Search (Admissible Heuristic)",
        "expanded_nodes": expanded,
        "execution_ms": round((time.perf_counter() - t0) * 1000, 3),
        "error": "No path exists between source and destination.",
    }

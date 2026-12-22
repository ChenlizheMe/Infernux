"""Reusable particle graph node groups and deterministic subgraph module expansion."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping

from infernux.graph.document import GraphDocument, GraphLinkRecord, GraphNodeRecord
from infernux.graph.registry import PortKind


@dataclass(frozen=True)
class ParticleNodeGroup:
    """Visual comment/selection frame grouping related nodes inside a stage graph."""

    stable_id: str
    title: str
    node_uids: tuple[str, ...]
    color_rgba: tuple[float, float, float, float] = (0.22, 0.26, 0.32, 0.35)
    padding: float = 24.0

    def compute_bounds(
        self,
        document: GraphDocument,
        *,
        default_node_size: tuple[float, float] = (180.0, 96.0),
    ) -> tuple[float, float, float, float] | None:
        members = set(self.node_uids)
        coords = [n.position for n in document.nodes if n.uid in members]
        if not coords:
            return None
        nw, nh = default_node_size
        pad = float(self.padding)
        min_x = min(p[0] for p in coords) - pad
        min_y = min(p[1] for p in coords) - pad - 28.0
        max_x = max(p[0] + nw for p in coords) + pad
        max_y = max(p[1] + nh for p in coords) + pad
        return (min_x, min_y, max_x, max_y)


@dataclass(frozen=True)
class SubgraphPortBinding:
    """Maps an exposed subgraph port name to an internal ``(node_uid, port_id)`` endpoint."""

    exposed_port: str
    internal_node_uid: str
    internal_port_id: str
    kind: PortKind = PortKind.VALUE


@dataclass(frozen=True)
class ParticleSubgraphModule:
    """Reusable subgraph macro that expands deterministically into a ``GraphDocument``."""

    module_id: str
    display_name: str
    body: GraphDocument
    input_bindings: tuple[SubgraphPortBinding, ...] = ()
    output_bindings: tuple[SubgraphPortBinding, ...] = ()

    def instantiate_into(
        self,
        host_document: GraphDocument,
        instance_uid: str,
        *,
        origin: tuple[float, float] = (0.0, 0.0),
        incoming_links: tuple[tuple[str, str, str, PortKind], ...] = (),
        outgoing_links: tuple[tuple[str, str, str, PortKind], ...] = (),
        property_overrides: Mapping[tuple[str, str], object] | None = None,
    ) -> GraphDocument:
        """Inline this subgraph into ``host_document`` under ``{instance_uid}::`` prefixed UIDs."""
        prefix = f"{instance_uid}::"
        ox, oy = float(origin[0]), float(origin[1])
        overrides = dict(property_overrides or {})

        new_nodes = list(host_document.nodes)
        new_links = list(host_document.links)

        for node in self.body.nodes:
            props = dict(node.properties)
            for (target_uid, prop_key), val in overrides.items():
                if target_uid == node.uid:
                    props[prop_key] = val
            px, py = node.position
            new_nodes.append(
                replace(
                    node,
                    uid=prefix + node.uid,
                    position=(ox + px, oy + py),
                    properties=props,
                )
            )

        for link in self.body.links:
            new_links.append(
                GraphLinkRecord(
                    prefix + link.uid,
                    prefix + link.source_node,
                    link.source_port,
                    prefix + link.target_node,
                    link.target_port,
                    link.kind,
                )
            )

        in_map = {b.exposed_port: b for b in self.input_bindings}
        out_map = {b.exposed_port: b for b in self.output_bindings}

        for idx, (src_node, src_port, exposed_in, kind) in enumerate(incoming_links):
            binding = in_map.get(exposed_in)
            if binding is None:
                raise KeyError(f"Unknown subgraph input port '{exposed_in}' on '{self.module_id}'")
            new_links.append(
                GraphLinkRecord(
                    f"{prefix}in.{idx}",
                    src_node,
                    src_port,
                    prefix + binding.internal_node_uid,
                    binding.internal_port_id,
                    kind,
                )
            )

        for idx, (exposed_out, dst_node, dst_port, kind) in enumerate(outgoing_links):
            binding = out_map.get(exposed_out)
            if binding is None:
                raise KeyError(f"Unknown subgraph output port '{exposed_out}' on '{self.module_id}'")
            new_links.append(
                GraphLinkRecord(
                    f"{prefix}out.{idx}",
                    prefix + binding.internal_node_uid,
                    binding.internal_port_id,
                    dst_node,
                    dst_port,
                    kind,
                )
            )

        return replace(host_document, nodes=tuple(new_nodes), links=tuple(new_links))


__all__ = [
    "ParticleNodeGroup",
    "ParticleSubgraphModule",
    "SubgraphPortBinding",
]

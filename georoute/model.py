from contextlib import contextmanager
from dataclasses import dataclass
import math


import torch
from torch import nn
from torch.nn import functional as F
from transformers import Qwen3VLForConditionalGeneration
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionRotaryEmbedding


class FP32VisionRotaryEmbedding(Qwen3VLVisionRotaryEmbedding):
    """Restore canonical native frequencies after ZeRO/HF submodule casting.

    Protecting the root model's _apply alone misses buffer initialization/casts
    during ZeRO-aware from_pretrained. This buffer is nonpersistent: both live
    training and reload must reconstruct the same original float32 frequencies.
    """

    def forward(self, seqlen):
        if self.inv_freq.dtype != torch.float32:
            value = 1.0 / (
                self.theta
                ** (
                    torch.arange(0, self.dim, 2, device="cpu", dtype=torch.float32)
                    / self.dim
                )
            )
            self.inv_freq = value.to(self.inv_freq.device)
        return super().forward(seqlen)


@dataclass(frozen=True)
class RouteGraph:
    num_nodes: int
    src: torch.Tensor
    dst: torch.Tensor
    weight: torch.Tensor
    frame_ids: torch.Tensor
    sample_ids: torch.Tensor

    def validate(self):
        if (
            self.num_nodes < 1
            or self.frame_ids.shape != (self.num_nodes,)
            or self.sample_ids.shape != (self.num_nodes,)
        ):
            raise ValueError("Graph node/layout mismatch")
        if (
            self.src.ndim != 1
            or self.dst.shape != self.src.shape
            or self.weight.shape != self.src.shape
        ):
            raise ValueError("Graph edges must be matching vectors")
        if self.src.dtype != torch.long or self.dst.dtype != torch.long:
            raise ValueError("Graph indices must be int64")
        if self.weight.requires_grad:
            raise ValueError("Discrete geometry teacher weights must be detached")
        if not torch.isfinite(self.weight).all() or (self.weight <= 0).any():
            raise ValueError("Edges must have finite positive weights")
        if self.src.numel():
            if (
                (self.src < 0).any()
                or (self.dst < 0).any()
                or (self.src >= self.num_nodes).any()
                or (self.dst >= self.num_nodes).any()
            ):
                raise ValueError("Graph endpoint out of bounds")
            if (self.frame_ids[self.src] == self.frame_ids[self.dst]).any():
                raise ValueError("Same-view/self-loop edges are not permitted")
            if (self.sample_ids[self.src] != self.sample_ids[self.dst]).any():
                raise ValueError("Cross-sample edge leakage")
            pairs = self.dst * self.num_nodes + self.src
            if pairs.unique().numel() != pairs.numel():
                raise ValueError("Duplicate edges must be merged")
            sums = torch.zeros(self.num_nodes, device=self.weight.device).index_add_(
                0, self.dst, self.weight.float()
            )
            if not torch.allclose(
                sums[sums > 0], torch.ones_like(sums[sums > 0]), atol=1e-5
            ):
                raise ValueError("Incoming edge weights must sum to one")
        return self

    def to(self, device):
        return RouteGraph(
            self.num_nodes,
            *(
                x.to(device)
                for x in (
                    self.src,
                    self.dst,
                    self.weight,
                    self.frame_ids,
                    self.sample_ids,
                )
            ),
        )


def build_graph(frame_ids, src, dst, confidence, *, sample_ids=None, topk=8):
    """CPU graph build: deduplicate by max confidence, top-k, incoming normalize.

    Same-view candidates are omitted. Empty support is valid (exact identity).
    Max rather than summed duplicate confidence is an explicit design choice.
    """
    frames = torch.as_tensor(frame_ids, dtype=torch.long).cpu()
    samples = (
        torch.zeros_like(frames)
        if sample_ids is None
        else torch.as_tensor(sample_ids, dtype=torch.long).cpu()
    )
    if frames.ndim != 1 or samples.shape != frames.shape or topk < 1:
        raise ValueError("Invalid graph layout/topk")
    src = torch.as_tensor(src, dtype=torch.long).cpu()
    dst = torch.as_tensor(dst, dtype=torch.long).cpu()
    confidence = torch.as_tensor(confidence).detach().float().cpu()
    if src.ndim != 1 or dst.shape != src.shape or confidence.shape != src.shape:
        raise ValueError("Candidate shape mismatch")
    merged = {}
    for s, d, w in zip(src.tolist(), dst.tolist(), confidence.tolist()):
        if not 0 <= s < len(frames) or not 0 <= d < len(frames):
            raise ValueError("Candidate endpoint out of bounds")
        if samples[s] != samples[d]:
            raise ValueError("Cross-sample candidate")
        if not math.isfinite(w) or w < 0:
            raise ValueError("Invalid confidence")
        if frames[s] == frames[d] or w == 0:
            continue
        merged[(d, s)] = max(merged.get((d, s), 0.0), w)
    by_dst = {}
    for (d, s), w in merged.items():
        by_dst.setdefault(d, []).append((s, w))
    edges = []
    for d, neighbors in sorted(by_dst.items()):
        neighbors = sorted(neighbors, key=lambda x: (-x[1], x[0]))[:topk]
        denom = sum(w for _, w in neighbors)
        edges.extend((s, d, w / denom) for s, w in neighbors)
    return RouteGraph(
        len(frames),
        torch.tensor([e[0] for e in edges], dtype=torch.long),
        torch.tensor([e[1] for e in edges], dtype=torch.long),
        torch.tensor([e[2] for e in edges], dtype=torch.float32),
        frames,
        samples,
    ).validate()


def batch_graphs(graphs):
    if not graphs:
        raise ValueError("Empty graph batch")
    src = []
    dst = []
    weights = []
    frames = []
    samples = []
    offset = 0
    frame_offset = 0
    sample_offset = 0
    for i, g in enumerate(graphs):
        g.validate()
        src.append(g.src.cpu() + offset)
        dst.append(g.dst.cpu() + offset)
        weights.append(g.weight.cpu())
        frames.append(g.frame_ids.cpu() + frame_offset)
        samples.append(g.sample_ids.cpu() + sample_offset)
        offset += g.num_nodes
        frame_offset += int(g.frame_ids.max()) + 1
        sample_offset += int(g.sample_ids.max()) + 1
    return RouteGraph(
        offset,
        torch.cat(src),
        torch.cat(dst),
        torch.cat(weights),
        torch.cat(frames),
        torch.cat(samples),
    ).validate()


def patch_layout(grid_hw, patch_size=16, spatial_merge_size=2):
    """Qwen processor MERGE-GROUP order, not a naive row-major patch list."""
    centers = []
    frames = []
    maps = []
    offset = 0
    m = spatial_merge_size
    for frame, (h, w) in enumerate(grid_hw):
        if h % m or w % m or min(h, w) < 1:
            raise ValueError("Grid not divisible by native spatial merge")
        raster = (
            torch.arange(h * w)
            .reshape(h // m, m, w // m, m)
            .permute(0, 2, 1, 3)
            .reshape(-1)
        )
        inverse = torch.empty_like(raster)
        inverse[raster] = torch.arange(h * w) + offset
        centers.append(
            torch.stack(
                ((raster % w + 0.5) * patch_size, (raster // w + 0.5) * patch_size), -1
            )
        )
        frames.append(torch.full((h * w,), frame, dtype=torch.long))
        maps.append(inverse.reshape(h, w))
        offset += h * w
    return dict(
        centers=torch.cat(centers), frame_ids=torch.cat(frames), raster_to_node=maps
    )


def tracks_to_graph(
    source_nodes,
    target_frames,
    target_xy_qwen,
    visibility,
    confidence,
    grid_hw,
    *,
    patch_size=16,
    spatial_merge_size=2,
    visibility_min=0.5,
    confidence_min=0.5,
    topk=8,
):
    """Quantize already affine-mapped VGGT tracks into pre-merger Qwen nodes.

    All candidate arrays have one row per directed track observation. Coordinates
    MUST be in each target Qwen processed image's pixel coordinates, not raw or
    VGGT pixels. The caller owns and records crop/resize transforms and queries
    VGGT at ``patch_layout()['centers']`` after applying the inverse transforms.
    """
    layout = patch_layout(grid_hw, patch_size, spatial_merge_size)
    source_nodes = torch.as_tensor(source_nodes, dtype=torch.long).cpu()
    target_frames = torch.as_tensor(target_frames, dtype=torch.long).cpu()
    xy = torch.as_tensor(target_xy_qwen).detach().cpu()
    vis = torch.as_tensor(visibility).detach().cpu()
    conf = torch.as_tensor(confidence).detach().cpu()
    n = source_nodes.numel()
    if (
        source_nodes.shape != (n,)
        or target_frames.shape != (n,)
        or xy.shape != (n, 2)
        or vis.shape != (n,)
        or conf.shape != (n,)
    ):
        raise ValueError("Track shape mismatch")
    sources = []
    destinations = []
    weights = []
    for s, f, p, v, c in zip(
        source_nodes.tolist(), target_frames.tolist(), xy, vis.tolist(), conf.tolist()
    ):
        if not 0 <= s < len(layout["frame_ids"]) or not 0 <= f < len(grid_hw):
            raise ValueError("Track source/frame out of bounds")
        if (
            not torch.isfinite(p).all()
            or not torch.isfinite(torch.tensor([v, c])).all()
            or v < visibility_min
            or c < confidence_min
        ):
            continue
        h, w = grid_hw[f]
        x, y = p.tolist()
        if not (0 <= x < w * patch_size and 0 <= y < h * patch_size):
            continue
        sources.append(s)
        destinations.append(
            int(layout["raster_to_node"][f][int(y // patch_size), int(x // patch_size)])
        )
        weights.append(c)
    return build_graph(layout["frame_ids"], sources, destinations, weights, topk=topk)


def aggregate_transport(z, graph):
    """Versioned equivalent weighted sum; new runs avoid BF16 atomic rounding."""
    messages = z[graph.src] * graph.weight.to(z.dtype)[:, None]
    output = torch.zeros_like(z)
    if graph.dst.numel() == 0:
        return output + z * 0
    order = torch.argsort(graph.dst, stable=True)
    destinations, lengths = torch.unique_consecutive(
        graph.dst[order], return_counts=True
    )
    values = messages[order]
    if values.dtype in (torch.bfloat16, torch.float16):
        values = values.float()
    summed = torch.segment_reduce(values, "sum", lengths=lengths).to(z.dtype)
    # Unique destinations: no concurrent updates to an output element.
    return output.index_copy(0, destinations, summed)


class SparseTransportBlock(nn.Module):
    def __init__(self, width, bottleneck):
        super().__init__()
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.down = nn.Linear(width, bottleneck, bias=False)
        self.up = nn.Linear(bottleneck, width, bias=False)
        nn.init.zeros_(self.up.weight)
        self.up._is_hf_initialized = True

    def forward(self, hidden, graph):
        if hidden.shape[0] != graph.num_nodes:
            raise ValueError("Graph and vision token layout differ")
        messages = aggregate_transport(self.down(self.norm(hidden)), graph)
        connected = torch.zeros(graph.num_nodes, device=hidden.device, dtype=torch.bool)
        connected[graph.dst] = True
        return torch.where(
            connected[:, None], hidden + self.up(F.silu(messages)), hidden
        )


class GeoRoute(nn.Module):
    def __init__(self, width, bottleneck):
        super().__init__()
        self.routes = nn.ModuleList(
            [
                nn.ModuleList(
                    [SparseTransportBlock(width, bottleneck) for _ in range(2)]
                )
                for _ in range(4)
            ]
        )
        self.graph = None

    @contextmanager
    def graph_context(self, graph):
        previous, self.graph = self.graph, graph.validate()
        try:
            yield
        finally:
            self.graph = previous


def install_georoute(model, config):
    visual = model.model.visual
    required = dict(
        update_path="branch",
        placement="pre",
        residual_mode="ungated_zero_up",
        transport_reduction="segment_fp32_v1",
        blocks_per_exit=2,
        active_exits=[0, 1, 2, 3],
    )
    if any(config.get(k, val) != val for k, val in required.items()):
        raise ValueError(
            "Checkpoint architecture differs from the released branch model"
        )
    exits = list(visual.config.deepstack_visual_indexes) + [len(visual.blocks) - 1]
    if len(exits) != 4 or list(config["exits"]) != exits:
        raise ValueError("Expected the four native Qwen readouts")
    rotary = visual.rotary_pos_emb
    visual.rotary_pos_emb = FP32VisionRotaryEmbedding(rotary.dim, rotary.theta).to(
        rotary.inv_freq.device
    )
    model.config.georoute = dict(config)
    route = GeoRoute(visual.config.hidden_size, config["bottleneck"]).to(
        next(visual.parameters())
    )
    model.add_module("georoute", route)
    for index, merger in enumerate([*visual.deepstack_merger_list, visual.merger]):

        def route_input(module, args, index=index):
            if route.graph is None:
                raise ValueError("Set graph_context before the visual forward")
            hidden = args[0]
            for block in route.routes[index]:
                hidden = block(hidden, route.graph)
            return (hidden, *args[1:])

        merger.register_forward_pre_hook(route_input)
    return route


class GeoRouteQwen3VLForConditionalGeneration(Qwen3VLForConditionalGeneration):
    """Saved config reconstructs all routing weights before HF state loading."""

    def __init__(self, config):
        super().__init__(config)
        if hasattr(config, "georoute"):
            install_georoute(self, config.georoute)

    def _apply(self, fn, recurse=True):
        # Keep nonpersistent native RoPE constants equal before/after BF16 save
        # and reconstruction, as in the independently validated geometry model.
        rotary = []
        for module in self.modules():
            value = getattr(module, "inv_freq", None)
            if (
                isinstance(value, torch.Tensor)
                and value.dtype == torch.float32
                and value.device.type != "meta"
            ):
                original = getattr(module, "original_inv_freq", None)
                rotary.append(
                    (
                        module,
                        value.clone(),
                        original.clone()
                        if isinstance(original, torch.Tensor)
                        and original.device.type != "meta"
                        else None,
                    )
                )
        result = super()._apply(fn, recurse=recurse)
        for module, value, original in rotary:
            module.inv_freq = value.to(
                device=module.inv_freq.device, dtype=torch.float32
            )
            if original is not None:
                module.original_inv_freq = original.to(
                    device=module.inv_freq.device, dtype=torch.float32
                )
        return result


def load_georoute_model(checkpoint, route_config=None, **kwargs):
    model = GeoRouteQwen3VLForConditionalGeneration.from_pretrained(
        checkpoint, **kwargs
    )
    if not hasattr(model, "georoute"):
        if route_config is None:
            raise ValueError("Base checkpoint requires an explicit new routing config")
        install_georoute(model, route_config)
    elif route_config is not None and dict(route_config) != model.config.georoute:
        raise ValueError("Saved routing architecture cannot be changed on reload")
    return model

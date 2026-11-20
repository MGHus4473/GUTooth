"""Query-driven tooth segmentation with a frozen SAM2 image encoder."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment


class RegionHead(nn.Module):
    """Project mask tokens, pooled image features and positions for tooth numbering."""

    def __init__(self):
        super().__init__()
        self.token = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 128))
        self.image = nn.Sequential(nn.LayerNorm(352), nn.Linear(352, 128))
        self.position = nn.Linear(23, 128)
        self.hidden = nn.Sequential(
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 128),
            nn.GELU(),
        )
        self.output = nn.Linear(128, 16)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)


def region_descriptors(masks, fs, valid_mask):
    """Pool Q masks into image features (Q, 352), positions (Q, 7) and activity flags."""
    with torch.no_grad():
        masks = masks.detach().float()
        h, w = masks.shape[-2:]
        owner = torch.cat([masks.new_zeros(1, h, w), masks], 0).argmax(0)
        valid = F.interpolate(valid_mask[None, None].float(), (h, w), mode="area")[0, 0]
        weights = (
            owner[None]
            == torch.arange(1, len(masks) + 1, device=masks.device)[:, None, None]
        ).float() * valid
        mass = weights.sum((1, 2))
        active = mass > 0
        pools = []
        for k in ["f0", "f1", "f2"]:
            f = fs[k][0].detach().float()
            ww = F.interpolate(weights[:, None], f.shape[-2:], mode="area")[:, 0]
            pools.append(
                ww.flatten(1)
                @ f.flatten(1).T
                / ww.sum((1, 2))[:, None].clamp_min(1e-06)
            )
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, h, device=masks.device),
            torch.linspace(-1, 1, w, device=masks.device),
            indexing="ij",
        )
        norm = weights / mass[:, None, None].clamp_min(1e-06)
        cx = (norm * xx).sum((1, 2))
        cy = (norm * yy).sum((1, 2))
        dx = xx[None] - cx[:, None, None]
        dy = yy[None] - cy[:, None, None]
        sx = (norm * dx.square()).sum((1, 2)).clamp_min(0).sqrt()
        sy = (norm * dy.square()).sum((1, 2)).clamp_min(0).sqrt()
        cov = (norm * dx * dy).sum((1, 2))
        area = (mass / valid.sum().clamp_min(1)).clamp_min(1e-08)
        confidence = (norm * masks.sigmoid()).sum((1, 2))
        position = torch.stack([cx, cy, area.log() / 10, sx, sy, cov, confidence], -1)
        return (torch.cat(pools, -1), position, active)


@torch.no_grad()
def spatial_descriptors(masks, fs, valid_mask):
    """Return a (Q, 355, 4, 4) feature grid for each predicted tooth region."""
    masks = masks.detach().float()
    n, h, w = masks.shape
    owner = torch.cat([masks.new_zeros(1, h, w), masks], 0).argmax(0)
    valid = F.interpolate(valid_mask[None, None].float(), (h, w), mode="area")[0, 0]
    weights = (
        owner[None] == torch.arange(1, n + 1, device=masks.device)[:, None, None]
    ).float() * valid
    boxes = []
    for weight in weights:
        iy, ix = torch.where(weight > 0)
        boxes.append(
            None
            if not len(ix)
            else (int(iy.min()), int(iy.max()) + 1, int(ix.min()), int(ix.max()) + 1)
        )
    features = []
    occupancies = []
    with torch.autocast(masks.device.type, enabled=False):
        for key in ["f0", "f1", "f2"]:
            f = fs[key][0].detach().float()
            c, fh, fw = f.shape
            ww = F.interpolate(weights[:, None], (fh, fw), mode="area")[:, 0]
            pooled = f.new_zeros(n, c, 4, 4)
            occ = f.new_zeros(n, 1, 4, 4)
            for i, box in enumerate(boxes):
                if box is None:
                    continue
                y0, y1, x0, x1 = box
                ya, yb = (y0 * fh // h, min(fh, (y1 * fh + h - 1) // h))
                xa, xb = (x0 * fw // w, min(fw, (x1 * fw + w - 1) // w))
                weight = ww[i, ya:yb, xa:xb][None, None]
                denominator = F.adaptive_avg_pool2d(weight, (4, 4))
                numerator = F.adaptive_avg_pool2d(
                    f[None, :, ya:yb, xa:xb] * weight, (4, 4)
                )
                pooled[i] = numerator[0] / denominator[0].clamp_min(1e-08)
                occ[i] = denominator[0]
            features.append(pooled)
            occupancies.append(occ)
    return torch.cat(features + occupancies, 1)


RANKS = [7, 6, 5, 4, 3, 2, 1, 0, 8, 9, 10, 11, 12, 13, 14, 15]


class NumberingHead(nn.Module):
    """Refine tooth identities using region appearance, position and inter-region context."""

    def __init__(self):
        super().__init__()
        self.region = RegionHead()
        self.alpha_logit = nn.Parameter(torch.tensor(math.log(0.1 / 0.9)))
        self.spatial = nn.Sequential(
            nn.Conv2d(355, 64, 1),
            nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.GELU(),
            nn.Flatten(),
            nn.Linear(64 * 16, 128),
        )
        nn.init.zeros_(self.spatial[-1].weight)
        nn.init.zeros_(self.spatial[-1].bias)
        layer = nn.TransformerEncoderLayer(
            128, 4, 256, dropout=0.1, batch_first=True, norm_first=True
        )
        self.relation = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        for layer in self.relation.layers:
            nn.init.zeros_(layer.self_attn.out_proj.weight)
            nn.init.zeros_(layer.self_attn.out_proj.bias)
            nn.init.zeros_(layer.linear2.weight)
            nn.init.zeros_(layer.linear2.bias)
        self.gap_head = nn.Sequential(
            nn.Linear(263, 128), nn.GELU(), nn.Linear(128, 31)
        )

    def forward(self, tokens, pooled, position, active, spatial, old_logits):
        """Return fused class logits, regional logits and relation features for B x Q slots."""
        b, n = tokens.shape[:2]
        pos = position.reshape(b * n, 7).float()
        xy = pos[..., :2, None] * pos.new_tensor([1, 2, 4, 8]) * math.pi
        encoded = torch.cat([pos, xy.sin().flatten(-2), xy.cos().flatten(-2)], -1)
        h = self.region.token(tokens.reshape(b * n, 256).float())
        h = (
            h
            + self.region.image(pooled.reshape(b * n, 352).float())
            + self.region.position(encoded)
        )
        h = h + self.spatial(spatial.reshape(b * n, 355, 4, 4).float())
        h = h.reshape(b, n, 128)
        padding = ~active.clone()
        padding[:, 0] &= active.any(1)
        dtype = h.dtype
        with torch.autocast(h.device.type, enabled=False):
            h = self.relation(h.float(), src_key_padding_mask=padding)
        h = h.to(dtype)
        z = (
            self.region.output(self.region.hidden(h.reshape(b * n, 128)))
            .reshape(b, n, 16)
            .float()
        )
        alpha = self.alpha_logit.sigmoid()
        final = torch.where(
            active[..., None],
            (1 - alpha) * old_logits.float() + alpha * z,
            old_logits.float(),
        )
        return (final, z, h)

    def gap_loss(self, h, position, target):
        """Supervise signed tooth-order differences between matched regions; return a scalar."""
        ranks = torch.tensor(RANKS, device=h.device)
        losses = []
        for sample in range(len(target)):
            valid = torch.where(target[sample] >= 0)[0]
            if len(valid) < 2:
                continue
            ii, jj = torch.triu_indices(len(valid), len(valid), 1, device=h.device)
            a = torch.cat([valid[ii], valid[jj]])
            b = torch.cat([valid[jj], valid[ii]])
            features = torch.cat(
                [h[sample, a], h[sample, b], position[sample, b] - position[sample, a]],
                -1,
            )
            truth = ranks[target[sample, b]] - ranks[target[sample, a]] + 15
            losses.append(F.cross_entropy(self.gap_head(features).float(), truth))
        return torch.stack(losses).mean() if losses else h.sum() * 0


def case_ce(logits, target):
    ce = F.cross_entropy(
        logits.float().flatten(0, 1),
        target.flatten(),
        ignore_index=-100,
        reduction="none",
    ).reshape_as(target)
    return (ce.sum(1) / (target >= 0).sum(1).clamp_min(1)).mean()


def losses(out, batch, model, features):
    """Match one scan's queries to labelled vertices; return total loss and component values."""
    y = batch["point_labels"]
    present = torch.where(batch["present"])[0] + 1
    numbering_valid = batch["classification_valid"][present - 1]
    logits = model.b0.point_logits(out, features, batch, batch["point_uv"]).float()
    p = logits.detach().sigmoid()
    truth = (y[None] == present[:, None]).float()
    zero = logits.sum() * 0
    final_ce = regional_ce = gap = zero
    target = torch.full((len(logits),), -100, device=y.device, dtype=torch.long)
    existence_target = logits.new_zeros(len(logits))
    if len(present):
        dice = 1 - (2 * p @ truth.T + 1) / (p.sum(1)[:, None] + truth.sum(1)[None] + 1)
        bce = F.softplus(logits.detach()).mean(1)[
            :, None
        ] - logits.detach() @ truth.T / len(y)
        cls = -out["classes"].detach().float().log_softmax(-1)[:, present - 1]
        ri, ci = linear_sum_assignment(
            (2 * dice + bce + 0.25 * cls * numbering_valid[None]).cpu().numpy()
        )
        ri = torch.as_tensor(ri, device=y.device)
        ci = torch.as_tensor(ci, device=y.device)
        selected = truth[ci]
        probs = logits[ri].sigmoid()
        mask = (
            F.binary_cross_entropy_with_logits(logits[ri], selected)
            + 2
            * (
                1
                - (2 * (probs * selected).sum(1) + 1)
                / (probs.sum(1) + selected.sum(1) + 1)
            ).mean()
        )
        unmatched = torch.ones(len(logits), dtype=torch.bool, device=y.device)
        unmatched[ri] = False
        if unmatched.any():
            mask = mask + 0.1 * F.softplus(logits[unmatched]).mean()
        existence_target[ri] = 1
        target[ri] = torch.where(numbering_valid[ci], present[ci] - 1, -100)
        good = target[ri] >= 0
        if good.any():
            final_ce = F.cross_entropy(
                out["classes"][ri[good]].float(), target[ri[good]]
            )
        region_target = target.masked_fill(~out["region_active"], -100)
        regional_ce = case_ce(out["region_classes"][None], region_target[None])
        gap = model.numbering.gap_loss(
            out["relation_features"].float(),
            out["region_position"].float(),
            region_target[None],
        )
    else:
        mask = F.softplus(logits).mean()
    existence = F.binary_cross_entropy_with_logits(
        out["existence"].float(), existence_target
    )
    total = mask + 0.5 * existence + 0.3 * final_ce + 0.3 * regional_ce + 0.1 * gap
    return (
        total,
        dict(
            mask=float(mask.detach()),
            existence=float(existence.detach()),
            classification=float(final_ce.detach()),
            regional_classification=float(regional_ce.detach()),
            gap=float(gap.detach()),
            matched=int(existence_target.sum()),
            numbering_supervised=int((target >= 0).sum()),
            active_regions=int(out["region_active"].sum()),
        ),
    )


class QueryLayer(nn.Module):
    """Self-attention and feed-forward layers for the learned query slots."""

    def __init__(self, dim=128):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(dim, 4, dropout=0.0, batch_first=True)
        self.norm0 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim)
        )


class QueryDecoder(nn.Module):
    """Hold SAM2, learned queries and the projection from queries to prompt embeddings."""

    def __init__(self, checkpoint=None, num_queries=24):
        super().__init__()
        from sam2.build_sam import build_sam2

        self.sam = build_sam2(
            "configs/sam2.1/sam2.1_hiera_b+.yaml",
            ckpt_path=str(checkpoint) if checkpoint else None,
            device="cpu",
            mode="eval",
            apply_postprocessing=False,
        )
        self.sam.requires_grad_(False)
        decoder = self.sam.sam_mask_decoder
        decoder.requires_grad_(True)
        for name in [
            "conv_s0",
            "conv_s1",
            "iou_prediction_head",
            "pred_obj_score_head",
        ]:
            if hasattr(decoder, name):
                getattr(decoder, name).requires_grad_(False)
        for module in decoder.output_hypernetworks_mlps[1:]:
            module.requires_grad_(False)
        self.existence_head = nn.Linear(128, 1)
        self.class_head = nn.Linear(128, 16)
        self.query_slots = nn.Parameter(torch.randn(num_queries, 128) * 0.02)
        self.query_layers = nn.ModuleList([QueryLayer(), QueryLayer()])
        self.prompt_projection = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 256))
        self.register_buffer(
            "rgb_mean",
            torch.tensor([0.485, 0.456, 0.406])[None, :, None, None],
            persistent=False,
        )
        self.register_buffer(
            "rgb_std",
            torch.tensor([0.229, 0.224, 0.225])[None, :, None, None],
            persistent=False,
        )

    def point_logits(self, output, features, batch, uv, chunk_size=8192):
        """Sample Q image masks at N pixel-space UV coordinates, returning (Q, N) logits."""
        masks = output["masks"]
        high = F.interpolate(
            masks.float()[:, None], (1024, 1024), mode="bilinear", align_corners=False
        )
        result = []
        for points in uv.split(chunk_size):
            grid = (
                points.float()
                .mul(2 / 1024)
                .sub(1)[None, None]
                .expand(len(masks), -1, -1, -1)
            )
            result.append(
                F.grid_sample(high, grid, align_corners=False, padding_mode="border")[
                    :, 0, 0
                ]
            )
        return (
            torch.cat(result, 1)
            if result
            else masks.new_empty((len(masks), 0), dtype=torch.float32)
        )


class GUTooth(nn.Module):
    """Encode normal images, decode tooth masks and predict their tooth identities."""

    def __init__(self, sam_checkpoint=None, num_queries=24):
        super().__init__()
        self.b0 = QueryDecoder(sam_checkpoint, num_queries)
        self.identity_head = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 16))
        nn.init.zeros_(self.identity_head[-1].weight)
        nn.init.zeros_(self.identity_head[-1].bias)
        self.numbering = NumberingHead()

    def train(self, mode=True):
        super().train(mode)
        self.b0.sam.eval()
        self.b0.sam.sam_mask_decoder.train(mode)
        return self

    def forward(
        self,
        image,
        valid,
        uv=None,
        labels=None,
        present=None,
        classification_valid=None,
    ):
        """Accept images (B, 3, 1024, 1024) in [0, 1] and valid-pixel masks.

        Without labels, return per-scan predictions and image features. With
        vertex UVs and labels, return the mean training loss and component values.
        """
        device = image.device.type
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            features = self.encode_batch(image)
            outputs = self.forward_batch(features, valid)
        if labels is None:
            return (outputs, features)
        values = []
        parts = []
        for i, output in enumerate(outputs):
            loss, part = losses(
                output,
                dict(
                    point_uv=uv[i],
                    point_labels=labels[i],
                    present=present[i],
                    classification_valid=classification_valid[i],
                ),
                self,
                {k: v[i : i + 1] for k, v in features.items()},
            )
            values.append(loss)
            parts.append(part)
        return (
            torch.stack(values).mean(),
            {k: sum((x[k] for x in parts)) / len(parts) for k in parts[0]},
        )

    @torch.no_grad()
    def encode_batch(self, image):
        """Map a batch of normal images to frozen SAM2 feature maps f0, f1 and f2."""
        b = self.b0
        backbone = b.sam.forward_image((image.float() - b.rgb_mean) / b.rgb_std)
        _, fs, _, sizes = b.sam._prepare_backbone_features(backbone)
        if b.sam.directly_add_no_mem_embed:
            fs[-1] = fs[-1] + b.sam.no_mem_embed
        return {
            f"f{i}": x.permute(1, 2, 0)
            .reshape(len(image), -1, *s)
            .to(torch.bfloat16 if image.device.type == "cuda" else torch.float32)
            for i, (x, s) in enumerate(zip(fs, sizes))
        }

    def forward_batch(self, fs, valid):
        """Decode feature maps into per-scan mask, class, existence and region outputs."""
        b = self.b0
        bs = len(valid)
        n = len(b.query_slots)
        q = b.query_slots[None].expand(bs, -1, -1)
        for layer in b.query_layers:
            z = layer.norm0(q)
            q = q + layer.self_attn(z, z, z, need_weights=False)[0]
            q = q + layer.ffn(layer.norm2(q))
        prompt = b.prompt_projection(q)
        h, w = fs["f2"].shape[-2:]
        dense = b.sam.sam_prompt_encoder.no_mask_embed.weight.reshape(
            1, -1, 1, 1
        ).expand(bs * n, -1, h, w)
        masks, quality, tokens, _ = b.sam.sam_mask_decoder(
            image_embeddings=fs["f2"].repeat_interleave(n, 0),
            image_pe=b.sam.sam_prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=prompt.reshape(bs * n, 1, -1),
            dense_prompt_embeddings=dense,
            multimask_output=False,
            repeat_image=False,
            high_res_features=[fs[k].repeat_interleave(n, 0) for k in ["f0", "f1"]],
        )
        masks = masks[:, 0].reshape(bs, n, *masks.shape[-2:])
        tokens = tokens[:, 0].reshape(bs, n, -1)
        quality = quality[:, 0].reshape(bs, n)
        base = b.class_head(q) + self.identity_head(tokens.float())
        pooled = []
        pos = []
        active = []
        spatial = []
        for i in range(bs):
            f = {k: v[i : i + 1] for k, v in fs.items()}
            a, c, d = region_descriptors(masks[i], f, valid[i])
            pooled.append(a)
            pos.append(c)
            active.append(d)
            spatial.append(spatial_descriptors(masks[i], f, valid[i]))
        pos = torch.stack(pos)
        active = torch.stack(active)
        final, regional, rel = self.numbering(
            tokens, torch.stack(pooled), pos, active, torch.stack(spatial), base
        )
        existence = b.existence_head(q).squeeze(-1)
        return [
            dict(
                masks=masks[i],
                classes=final[i],
                existence=existence[i],
                sam_quality=quality[i],
                mask_tokens=tokens[i],
                query=q[i],
                predecoder_prompt=prompt[i],
                region_classes=regional[i],
                relation_features=rel[i : i + 1],
                region_position=pos[i : i + 1],
                region_active=active[i],
            )
            for i in range(bs)
        ]


def load_model(checkpoint, device="cpu", sam_checkpoint=None):
    """Combine trained parameters with SAM2 initialization; return an eval model and config."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = saved.get("config", {})
    model = GUTooth(sam_checkpoint, config.get("num_queries", 24))
    state = saved.get(
        "model", saved.get("weights", saved.get("trainable_state", saved))
    )
    expected = model.state_dict()
    extra = set(state) - set(expected)
    if extra:
        raise ValueError("Unexpected checkpoint parameters: " + str(sorted(extra)[:10]))
    missing = set(expected) - set(state)
    if missing and sam_checkpoint is None:
        raise ValueError(
            "This checkpoint contains partial weights; supply --sam-checkpoint"
        )
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    if missing & trainable:
        raise ValueError(
            "Checkpoint misses trainable parameters: "
            + str(sorted(missing & trainable))
        )
    model.load_state_dict(state, strict=not missing)
    return (model.to(device).eval(), config)

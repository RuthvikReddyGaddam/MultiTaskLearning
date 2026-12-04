import torch
from torch import nn

try:
    from mmcv.ops import MultiScaleDeformableAttention
except (ImportError, ModuleNotFoundError):
    try:
        from mmcv.ops.multi_scale_deform_attn import MultiScaleDeformableAttention
    except (ImportError, ModuleNotFoundError):
        class MultiScaleDeformableAttention(nn.Module):
            """
            Pure PyTorch fallback for MultiScaleDeformableAttention when mmcv is not installed.
            Computes multi-scale deformable attention using torch.nn.functional.grid_sample.
            """
            def __init__(self, embed_dims=128, num_heads=4, num_levels=4, num_points=4, batch_first=True, **kwargs):
                super().__init__()
                self.embed_dims = embed_dims
                self.num_heads = num_heads
                self.num_levels = num_levels
                self.num_points = num_points
                self.batch_first = batch_first

                self.sampling_offsets = nn.Linear(embed_dims, num_heads * num_levels * num_points * 2)
                self.attention_weights = nn.Linear(embed_dims, num_heads * num_levels * num_points)
                self.value_proj = nn.Linear(embed_dims, embed_dims)
                self.output_proj = nn.Linear(embed_dims, embed_dims)
                nn.init.zeros_(self.sampling_offsets.weight)
                nn.init.zeros_(self.sampling_offsets.bias)

            def forward(self, query, value, identity=None, reference_points=None, spatial_shapes=None, level_start_index=None):
                B, N_q, C = query.shape
                head_dim = C // self.num_heads
                v = self.value_proj(value)

                offsets = self.sampling_offsets(query).view(B, N_q, self.num_heads, self.num_levels, self.num_points, 2)
                attn = self.attention_weights(query).view(B, N_q, self.num_heads, self.num_levels * self.num_points)
                attn = torch.softmax(attn, dim=-1).view(B, N_q, self.num_heads, self.num_levels, self.num_points)

                if reference_points.ndim == 3:
                    ref_pts = reference_points[:, :, None, :].repeat(1, 1, self.num_levels, 1)
                else:
                    ref_pts = reference_points

                shapes = spatial_shapes.tolist() if isinstance(spatial_shapes, torch.Tensor) else spatial_shapes
                start_indices = level_start_index.tolist() if isinstance(level_start_index, torch.Tensor) else level_start_index

                v_levels = []
                for lvl, (h, w) in enumerate(shapes):
                    st = start_indices[lvl]
                    v_lvl = v[:, st:st + h * w, :].view(B, h, w, self.num_heads, head_dim)
                    v_lvl = v_lvl.permute(0, 3, 4, 1, 2)
                    v_levels.append(v_lvl)

                sampled_values = []
                for lvl, (h, w) in enumerate(shapes):
                    v_lvl = v_levels[lvl]
                    ref = ref_pts[:, :, lvl, :]
                    off = offsets[:, :, :, lvl, :, :]
                    scale = torch.tensor([w, h], device=query.device, dtype=query.dtype)
                    sample_loc = ref[:, :, None, None, :] + off / scale
                    grid = 2.0 * sample_loc - 1.0
                    v_flat = v_lvl.reshape(B * self.num_heads, head_dim, h, w)
                    grid_flat = grid.permute(0, 2, 1, 3, 4).reshape(B * self.num_heads, N_q, self.num_points, 2)
                    sampled = torch.nn.functional.grid_sample(v_flat, grid_flat, mode="bilinear", padding_mode="zeros", align_corners=False)
                    sampled = sampled.view(B, self.num_heads, head_dim, N_q, self.num_points)
                    sampled_values.append(sampled)

                all_sampled = torch.stack(sampled_values, dim=4)
                all_sampled = all_sampled.permute(0, 3, 1, 4, 5, 2)
                weighted = (all_sampled * attn.unsqueeze(-1)).sum(dim=(3, 4))
                out = weighted.reshape(B, N_q, C)
                out = self.output_proj(out)
                if identity is not None:
                    out = out + identity
                return out


class MSDAFusion(nn.Module):

    def __init__(
        self,
        image_channels,
        embed_dim=128,
        num_levels=3,
        num_heads=4,
        num_points=4,
    ):
        super().__init__()

        self.embed_dim = embed_dim
        self.num_levels = num_levels

        # --------------------------------------------------
        # Only the current decoder/image feature may need
        # projection because decoder channel counts can vary.
        # --------------------------------------------------

        if image_channels == embed_dim:
            self.query_proj = nn.Identity()
        else:
            self.query_proj = nn.Conv2d(
                image_channels,
                embed_dim,
                kernel_size=1,
            )

        # --------------------------------------------------
        # Independent MSDA for edge and geometry
        # --------------------------------------------------

        self.edge_msda = MultiScaleDeformableAttention(
            embed_dims=embed_dim,
            num_heads=num_heads,
            num_levels=num_levels,
            num_points=num_points,
            batch_first=True,
        )

        self.geometry_msda = MultiScaleDeformableAttention(
            embed_dims=embed_dim,
            num_heads=num_heads,
            num_levels=num_levels,
            num_points=num_points,
            batch_first=True,
        )

        # --------------------------------------------------
        # Per-query gates
        #
        # Each spatial location gets:
        #
        # edge gate
        # geometry gate
        # --------------------------------------------------

        self.gates = nn.Linear(
            embed_dim,
            2,
        )

        # Initially use very little auxiliary information.
        #
        # sigmoid(-2) ~= 0.119
        #
        # This makes training begin close to the original
        # image decoder.
        nn.init.zeros_(self.gates.weight)
        nn.init.constant_(self.gates.bias, -2.0)

        self.norm1 = nn.LayerNorm(embed_dim)

        # --------------------------------------------------
        # Transformer FFN
        # --------------------------------------------------

        self.ffn = nn.Sequential(
            nn.Linear(
                embed_dim,
                4 * embed_dim,
            ),

            nn.GELU(),

            nn.Linear(
                4 * embed_dim,
                embed_dim,
            ),
        )

        self.norm2 = nn.LayerNorm(embed_dim)

        # --------------------------------------------------
        # Convert back to decoder channel dimension
        # --------------------------------------------------

        if image_channels == embed_dim:
            self.out_proj = nn.Identity()
        else:
            self.out_proj = nn.Conv2d(
                embed_dim,
                image_channels,
                kernel_size=1,
            )

        # --------------------------------------------------
        # Spatial refinement
        # --------------------------------------------------

        self.refine = nn.Sequential(

            nn.Conv2d(
                image_channels,
                image_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),

            nn.BatchNorm2d(
                image_channels
            ),

            nn.ReLU(
                inplace=True
            ),
        )

    # ======================================================
    # Generate spatial reference points for the query map
    # ======================================================

    @staticmethod
    def make_reference_points(
        batch_size,
        height,
        width,
        num_levels,
        device,
        dtype,
    ):

        y = (
            torch.arange(
                height,
                device=device,
                dtype=dtype,
            )
            + 0.5
        )

        x = (
            torch.arange(
                width,
                device=device,
                dtype=dtype,
            )
            + 0.5
        )

        yy, xx = torch.meshgrid(
            y,
            x,
            indexing="ij",
        )

        ref_x = xx / width
        ref_y = yy / height

        reference_points = torch.stack(
            [ref_x, ref_y],
            dim=-1,
        )

        # [H, W, 2]
        #
        # ->
        #
        # [H*W, 2]

        reference_points = reference_points.reshape(
            height * width,
            2,
        )

        # ->
        #
        # [B, H*W, L, 2]

        reference_points = (
            reference_points[
                None,
                :,
                None,
                :
            ]
            .expand(
                batch_size,
                -1,
                num_levels,
                -1,
            )
            .contiguous()
        )

        return reference_points

    # ======================================================
    # Flatten pyramid
    # ======================================================

    @staticmethod
    def flatten_pyramid(features):

        flattened = []
        spatial_shapes = []

        for feature in features:

            B, C, H, W = feature.shape

            spatial_shapes.append(
                [H, W]
            )

            # B,C,H,W
            #
            # ->
            #
            # B,HW,C

            feature = (
                feature
                .flatten(2)
                .transpose(1, 2)
                .contiguous()
            )

            flattened.append(
                feature
            )

        # --------------------------------------------------
        # Concatenate all levels
        # --------------------------------------------------

        value = torch.cat(
            flattened,
            dim=1,
        )

        # Example:
        #
        # [
        #     [64,64],
        #     [32,32],
        #     [16,16]
        # ]

        spatial_shapes = torch.tensor(
            spatial_shapes,
            dtype=torch.long,
            device=value.device,
        )

        level_sizes = (
            spatial_shapes
            .prod(dim=1)
        )

        # Example:
        #
        # sizes:
        #
        # 4096
        # 1024
        # 256
        #
        # start:
        #
        # [0,4096,5120]

        level_start_index = torch.cat([
            level_sizes.new_zeros(1),
            level_sizes.cumsum(0)[:-1],
        ])

        return (
            value,
            spatial_shapes,
            level_start_index,
        )

    # ======================================================
    # Forward
    # ======================================================

    def forward(
        self,
        image,
        edge_features,
        geometry_features,
    ):

        # --------------------------------------------------
        # image:
        #
        # already upsampled +
        # image-skip fused decoder feature
        #
        # B,C,H,W
        # --------------------------------------------------

        B, _, H, W = image.shape

        assert len(edge_features) == self.num_levels
        assert len(geometry_features) == self.num_levels

        # --------------------------------------------------
        # Verify that encoder features were already projected
        # --------------------------------------------------

        for feature in edge_features:

            assert feature.shape[1] == self.embed_dim, (
                "Edge features must already be projected "
                f"to embed_dim={self.embed_dim}. "
                f"Got {feature.shape[1]} channels."
            )

        for feature in geometry_features:

            assert feature.shape[1] == self.embed_dim, (
                "Geometry features must already be projected "
                f"to embed_dim={self.embed_dim}. "
                f"Got {feature.shape[1]} channels."
            )

        # ==================================================
        # 1. IMAGE DECODER FEATURE -> QUERY
        # ==================================================

        q_map = self.query_proj(
            image
        )

        # B,D,H,W
        #
        # ->
        #
        # B,HW,D

        q = (
            q_map
            .flatten(2)
            .transpose(1, 2)
            .contiguous()
        )

        # ==================================================
        # 2. EDGE PYRAMID -> MSDA VALUE
        # ==================================================

        (
            edge_value,
            edge_shapes,
            edge_start_index,
        ) = self.flatten_pyramid(
            edge_features
        )

        # ==================================================
        # 3. GEOMETRY PYRAMID -> MSDA VALUE
        # ==================================================

        (
            geometry_value,
            geometry_shapes,
            geometry_start_index,
        ) = self.flatten_pyramid(
            geometry_features
        )

        # ==================================================
        # 4. REFERENCE POINTS
        # ==================================================

        reference_points = self.make_reference_points(
            batch_size=B,
            height=H,
            width=W,
            num_levels=self.num_levels,
            device=q.device,
            dtype=q.dtype,
        )

        # B,HW,L,2

        # ==================================================
        # 5. EDGE DEFORMABLE CROSS ATTENTION
        # ==================================================

        edge_out = self.edge_msda(
            query=q,

            value=edge_value,

            # We don't want MMCV's internal query residual,
            # because we add our own residual below.
            identity=torch.zeros_like(q),

            reference_points=reference_points,

            spatial_shapes=edge_shapes,

            level_start_index=edge_start_index,
        )

        # B,HW,D

        # ==================================================
        # 6. GEOMETRY DEFORMABLE CROSS ATTENTION
        # ==================================================

        geometry_out = self.geometry_msda(
            query=q,

            value=geometry_value,

            identity=torch.zeros_like(q),

            reference_points=reference_points,

            spatial_shapes=geometry_shapes,

            level_start_index=geometry_start_index,
        )

        # B,HW,D

        # ==================================================
        # 7. AUXILIARY GATES
        # ==================================================

        gates = torch.sigmoid(
            self.gates(q)
        )

        # B,HW,2

        edge_gate = gates[
            ...,
            0:1
        ]

        geometry_gate = gates[
            ...,
            1:2
        ]

        # ==================================================
        # 8. FUSION
        # ==================================================

        fused = (
            q
            + edge_gate * edge_out
            + geometry_gate * geometry_out
        )

        fused = self.norm1(
            fused
        )

        # ==================================================
        # 9. FFN
        # ==================================================

        fused = self.norm2(
            fused
            + self.ffn(fused)
        )

        # ==================================================
        # 10. TOKEN -> FEATURE MAP
        # ==================================================

        fused = (
            fused
            .transpose(1, 2)
            .reshape(
                B,
                self.embed_dim,
                H,
                W,
            )
        )

        # ==================================================
        # 11. RETURN TO DECODER DIMENSION
        # ==================================================

        fused = self.out_proj(
            fused
        )

        fused = self.refine(
            fused
        )

        return fused
from typing import Optional, Any
import torch
import torch.nn as nn
from SDENetFusionPointGrad.ImageEncoder.SDEBlock.SDOperator import SDOperator
from SDENetFusionPointGrad.ImageEncoder.SDEBlock.SEOperator import SEOperator

class SDEBlock(nn.Module):
    """
    SDEBlock with configurable structural fusion modes:
      - 'Full': Runs SDOperator (LBP + Motif feature difference + upsampled decoder features)
        followed by SEOperator (Squeeze-and-Excitation channel gating).
      - 'SE_only': Bypasses SDOperator; upsamples decoder feature (if not input),
        concatenates skip and decoder features, and applies SEOperator.
      - 'no_sdeblock' / 'none': Bypasses both SDOperator and SEOperator;
        upsamples decoder feature (if not input), concatenates skip and decoder features,
        and returns them directly to be sent to the conv block.
    """
    def __init__(
        self,
        in_channels: int = 3,
        dec_in_channels: int = 3,
        r: int = 3,
        k_size: int = 3,
        padding: int = 1,
        stride: int = 1,
        input: bool = True,
        sde_block: Optional[Any] = "Full",
        conv_type: str = "learned",
        **kwargs,
    ):
        super().__init__()
        self.C_enc = in_channels
        self.C_dec = dec_in_channels
        self.r = r
        self.input = input
        self.conv_type = kwargs.get("sd_conv_type", conv_type)

        # Normalize sde_block mode string
        mode_str = "full" if sde_block is None else str(sde_block).lower().strip()
        if mode_str in ("full", "sde_full"):
            self.mode = "full"
        elif mode_str in ("se_only", "se_operator_only", "se"):
            self.mode = "se_only"
        elif mode_str in ("no_sdeblock", "none", "no", "concat", "false"):
            self.mode = "no_sdeblock"
        else:
            self.mode = "full"

        self.C_sd = self.calculate_C_sd()

        if self.mode == "full":
            self.sd_operator = SDOperator(
                r=self.r,
                in_channels=in_channels,
                dec_in_channels=dec_in_channels,
                k_size=k_size,
                padding=padding,
                stride=stride,
                input=input,
                conv_type=self.conv_type,
            )
            self.se_operator = SEOperator(C_sd=self.C_sd)
        elif self.mode == "se_only":
            if not self.input:
                self.upsample = nn.ConvTranspose2d(
                    in_channels=self.C_dec,
                    out_channels=self.C_dec,
                    kernel_size=2,
                    padding=0,
                    stride=2,
                )
            self.se_operator = SEOperator(C_sd=self.C_sd)
        else:  # no_sdeblock
            if not self.input:
                self.upsample = nn.ConvTranspose2d(
                    in_channels=self.C_dec,
                    out_channels=self.C_dec,
                    kernel_size=2,
                    padding=0,
                    stride=2,
                )

    def calculate_C_sd(self):
        if self.mode == "full":
            C_sq = max(1, self.C_enc // self.r)
            C_lbp = 8 * C_sq
            C_motif = 15 * C_sq
            return C_lbp + C_motif + self.C_dec
        else:
            # For se_only and no_sdeblock: skip and decoder features are concatenated
            return self.C_enc + self.C_dec

    def forward(self, U_enc: torch.Tensor, U_dec: Optional[torch.Tensor] = None, *args, **kwargs) -> torch.Tensor:
        if U_dec is None:
            U_dec = U_enc

        if self.mode == "full":
            U_sd = self.sd_operator(U_enc, U_dec)
            return self.se_operator(U_sd)
        elif self.mode == "se_only":
            if not self.input:
                U_dec = self.upsample(U_dec)
            U_cat = torch.cat([U_enc, U_dec], dim=1)
            return self.se_operator(U_cat)
        else:  # no_sdeblock
            if not self.input:
                U_dec = self.upsample(U_dec)
            return torch.cat([U_enc, U_dec], dim=1)

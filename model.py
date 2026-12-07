"""CDEA baseline model (text / image_text / full / xattn modes)."""
from __future__ import annotations

from torchvision import models
from torchvision.models import DenseNet121_Weights
from transformers import AutoModel
import torch
import torch.nn as nn
from config import BIOBERT_NAME

# Model

class CDEAModel(nn.Module):
    """
    Image   : DenseNet-121 -> 512-d            (modes image_text, full)
    Text    : BioBERT [CLS] -> 512-d           (all modes)
    Grounding: BioViL-T features -> MLP -> 128-d (mode full)

    Laterality head: [img | grounding | text] -> 256 -> 1
    Shared head    : [img | text] (+ grounding if --grounding_shared) -> 256 -> 3
    Missing inputs for a mode are simply left out of the concatenation.
    Output order: [laterality, severity, fabrication, missing]
    """
    IMAGE_DIM, TEXT_DIM, GROUND_DIM, FUSION_DIM = 512, 512, 128, 256

    def __init__(self, mode: str, ground_in: int = 0, grounding_shared: bool = False,
                 text_model: str = BIOBERT_NAME, dropout: float = 0.5,
                 freeze_bert: bool = True, pretrained_image: bool = True):
        super().__init__()
        self.mode = mode
        self.use_image = mode in ("image_text", "full")
        self.use_ground = mode == "full"
        self.grounding_shared = grounding_shared and self.use_ground
        self.use_xattn = mode == "xattn"

        if self.use_image:
            dn = models.densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1 if pretrained_image else None)
            self.image_encoder = nn.Sequential(*list(dn.children())[:-1])
            self.image_projection = nn.Sequential(
                nn.ReLU(), nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
                nn.Linear(1024, self.IMAGE_DIM), nn.ReLU())
        if self.use_ground:
            self.ground_mlp = nn.Sequential(
                nn.Linear(ground_in, 64), nn.ReLU(), nn.Linear(64, self.GROUND_DIM), nn.ReLU())

        self.text_encoder = AutoModel.from_pretrained(text_model)
        self.text_projection = nn.Linear(self.text_encoder.config.hidden_size, self.TEXT_DIM)
        if freeze_bert:
            for p in self.text_encoder.parameters():
                p.requires_grad = False

        img = self.IMAGE_DIM if self.use_image else 0
        grd = self.GROUND_DIM if self.use_ground else 0
        lat_in = img + grd + self.TEXT_DIM
        shared_in = img + self.TEXT_DIM + (grd if self.grounding_shared else 0)
        if self.use_xattn:
            # BioViL-T's chest-X-ray ResNet-50 (hi-ml-multimodal) gives a 14x14 grid of
            # region features; every report token attends to the regions (2 layers).
            from health_multimodal.image.model.pretrained import get_biovil_t_image_encoder
            h = self.text_encoder.config.hidden_size
            self.image_encoder = get_biovil_t_image_encoder()
            self.image_projection = nn.Linear(self.image_encoder.feature_size, h)
            self.patch_pos = nn.Parameter(torch.zeros(1, 196, h))
            self.fusion = nn.TransformerDecoder(
                nn.TransformerDecoderLayer(h, 8, 4 * h, dropout=0.1, batch_first=True), num_layers=2)
            lat_in = shared_in = 2 * h          # [CLS | masked mean] of the fused tokens
        self.lat_fusion = nn.Sequential(nn.Linear(lat_in, self.FUSION_DIM), nn.ReLU(), nn.Dropout(dropout))
        self.lat_head = nn.Linear(self.FUSION_DIM, 1)
        self.shared_fusion = nn.Sequential(nn.Linear(shared_in, self.FUSION_DIM), nn.ReLU(),
                                           nn.Dropout(dropout))
        self.shared_head = nn.Linear(self.FUSION_DIM, 3)
        print(f"  CDEA mode={mode}: laterality head in={lat_in}, shared head in={shared_in}")

    def train(self, mode: bool = True):
        super().train(mode)
        if getattr(self, "use_xattn", False):    # batch of 4: keep pretrained BatchNorm statistics
            for m in self.image_encoder.modules():
                if isinstance(m, nn.modules.batchnorm._BatchNorm):
                    m.eval()
        return self

    def forward(self, image, input_ids, attention_mask, grounding=None):
        tokens = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        if self.use_xattn:
            patches = self.image_encoder(image).patch_embeddings              # (B, C, 14, 14)
            patches = self.image_projection(patches.flatten(2).transpose(1, 2))
            patches = patches + self.patch_pos[:, :patches.shape[1]]
            fused = self.fusion(tokens, patches, tgt_key_padding_mask=attention_mask == 0)
            m = attention_mask.unsqueeze(-1).to(fused.dtype)
            pooled = torch.cat([fused[:, 0], (fused * m).sum(1) / m.sum(1).clamp(min=1)], 1)
            return torch.cat([self.lat_head(self.lat_fusion(pooled)),
                              self.shared_head(self.shared_fusion(pooled))], 1)
        txt = self.text_projection(tokens[:, 0])
        lat_parts, shared_parts = [], []
        if self.use_image:
            img = self.image_projection(self.image_encoder(image))
            lat_parts.append(img)
            shared_parts.append(img)
        if self.use_ground:
            g = self.ground_mlp(grounding)
            lat_parts.append(g)
            if self.grounding_shared:
                shared_parts.append(g)
        lat_parts.append(txt)
        shared_parts.append(txt)
        lat = self.lat_head(self.lat_fusion(torch.cat(lat_parts, 1)))
        shared = self.shared_head(self.shared_fusion(torch.cat(shared_parts, 1)))
        return torch.cat([lat, shared], 1)

    def unfreeze_bert(self):
        for p in self.text_encoder.parameters():
            p.requires_grad = True



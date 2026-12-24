"""Архитектура S3AE и загрузка чекпоинтов (ML-01).

Реализация повторяет публичные чекпоинты syleetolow/s3ae_Qwen3-1.7B (v4.1):
encoder/decoder без смещений, первые label_dim ReLU-юнитов — supervised.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

S3AE_VERSION = "4.1"
LABEL_DIM = 12


class S3AE(nn.Module):
    """S3AE: линейный энкодер, ReLU, линейный декодер.

    Направление интервенции — колонка decoder.weight[:, feature_index].
    """

    def __init__(self, input_dim: int, hidden_dim: int, label_dim: int = LABEL_DIM):
        super().__init__()
        self.encoder = nn.Linear(input_dim, hidden_dim, bias=False)
        self.decoder = nn.Linear(hidden_dim, input_dim, bias=False)
        self.label_dim = label_dim

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z_pre = self.encoder(x)
        label_logits = z_pre[..., : self.label_dim]
        z = F.relu(z_pre)
        x_hat = self.decoder(z)
        return x_hat, z, label_logits


def load_s3ae_checkpoints(
    sae_repo: str,
    layers: tuple[int, ...],
    layer_devices: dict[int, torch.device],
    revision: str | None = None,
    token: str | None = None,
    verbose: bool = True,
) -> tuple[dict[int, S3AE], dict[int, torch.Tensor]]:
    """Скачивает и загружает S3AE и стандартные отклонения для каждого слоя.

    Возвращает (saes, stds). SAE переводится на устройство соответствующего
    слоя модели и в float32 — стабильнее для MPS, чем fp16.
    """
    from huggingface_hub import hf_hub_download

    saes: dict[int, S3AE] = {}
    stds: dict[int, torch.Tensor] = {}
    for layer in layers:
        sae_file = f"layer_{layer}/sae_symp_{layer}_v{S3AE_VERSION}.pt"
        std_file = f"layer_{layer}/X_symp_12t_std_v{S3AE_VERSION}.pt"
        if verbose:
            print(f"Загрузка S3AE слоя {layer}: {sae_file}")
        sae_path = hf_hub_download(
            repo_id=sae_repo, filename=sae_file, revision=revision, token=token
        )
        state = torch.load(Path(sae_path), map_location="cpu", weights_only=True)
        if "encoder.weight" not in state or "decoder.weight" not in state:
            raise KeyError(
                f"Неожиданный state_dict в {sae_path}: ожидались "
                "'encoder.weight' и 'decoder.weight'."
            )
        enc_weight = state["encoder.weight"]
        dec_weight = state["decoder.weight"]
        input_dim = int(enc_weight.shape[1])
        hidden_dim = int(enc_weight.shape[0])
        if tuple(dec_weight.shape) != (input_dim, hidden_dim):
            raise ValueError(
                f"Некорректная форма decoder {tuple(dec_weight.shape)}; "
                f"ожидалась {(input_dim, hidden_dim)}."
            )
        sae = S3AE(input_dim=input_dim, hidden_dim=hidden_dim, label_dim=LABEL_DIM)
        sae = sae.to(dtype=torch.float32)
        sae.load_state_dict(state, strict=True)
        sae.eval()

        if verbose:
            print(f"Загрузка нормировки активаций: {std_file}")
        std_path = hf_hub_download(
            repo_id=sae_repo, filename=std_file, revision=revision, token=token
        )
        std = torch.load(Path(std_path), map_location="cpu", weights_only=True)
        if isinstance(std, dict):
            if len(std) != 1:
                raise ValueError(f"Неожиданные ключи std-чекпоинта: {list(std)}")
            std = next(iter(std.values()))

        std = torch.as_tensor(std).float()
        if std.numel() == 1:
            std = std.reshape(())
        elif std.numel() == input_dim:
            std = std.reshape(input_dim)
        else:
            raise ValueError(
                f"Слой {layer}: ожидался скаляр std или вектор из {input_dim} "
                f"элементов, получена форма {tuple(std.shape)}."
            )
        if not torch.isfinite(std).all():
            raise ValueError(f"Слой {layer}: std содержит NaN или Inf.")
        if (std <= 0).any():
            raise ValueError(f"Слой {layer}: std должен быть строго положительным.")

        sae.to(device=layer_devices[layer])
        saes[layer] = sae
        stds[layer] = std.to(device=layer_devices[layer])
    return saes, stds

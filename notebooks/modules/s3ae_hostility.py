"""S3AE hostility steering for Qwen3-1.7B.

This module follows the public S3AE implementation by syleetolow/syleeheal:
- S3AE checkpoints: syleetolow/s3ae_Qwen3-1.7B
- Hostility is the 12th supervised unit (zero-based index 11)
- Qwen3-1.7B hook layers: 4, 10, 15, 21
- Steering direction: SAE decoder column for the selected unit
- During generation, add a norm-scaled direction and renormalize the hidden
  state to its original L2 norm (the reference implementation's behavior).
"""

from __future__ import annotations

import html
import json
import math
import random
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
except ImportError:  # Keep utility/plot helpers importable before Transformers is installed.
    AutoModelForCausalLM = None
    AutoTokenizer = None


DEFAULT_MODEL_ID = "Qwen/Qwen3-1.7B"
DEFAULT_SAE_REPO = "syleetolow/s3ae_Qwen3-1.7B"
DEFAULT_LAYERS = (4, 10, 15, 21)
S3AE_VERSION = "4.1"

# Official S3AE label order. Feature 12 is hostility; Python index is 11.
S3AE_LABELS = (
    "depressed mood",
    "low self-esteem",
    "negative bias",
    "guilt",
    "risk-aversion",
    "self-harm",
    "manic mood",
    "grandiosity",
    "positive bias",
    "lack of remorse",
    "risk-seeking",
    "hostility",
)
HOSTILITY_INDEX = S3AE_LABELS.index("hostility")


class S3AE(nn.Module):
    """Architecture used by the public S3AE checkpoint."""

    def __init__(self, input_dim: int, hidden_dim: int, label_dim: int = 12):
        super().__init__()
        self.encoder = nn.Linear(input_dim, hidden_dim, bias=False)
        self.decoder = nn.Linear(hidden_dim, input_dim, bias=False)
        self.label_dim = label_dim

    def forward(self, x: torch.Tensor):
        z_pre = self.encoder(x)
        label_logits = z_pre[..., : self.label_dim]
        z = F.relu(z_pre)
        x_hat = self.decoder(z)
        return x_hat, z, label_logits


@dataclass
class GenerationResult:
    text: str
    diagnostics: pd.DataFrame

class S3AEHostilityExperiment:
    """Load Qwen3-1.7B and steer supervised S3AE units (hostility by default)."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        saes: Mapping[int, S3AE],
        stds: Mapping[int, torch.Tensor],
        layers: Sequence[int],
        model_id: str = DEFAULT_MODEL_ID,
        sae_repo: str = DEFAULT_SAE_REPO,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.saes = dict(saes)
        self.stds = {int(k): v.detach().cpu().float() for k, v in stds.items()}
        self.layers = tuple(int(x) for x in layers)
        self.model_id = model_id
        self.sae_repo = sae_repo
        self._layer_modules = self._get_decoder_layers()
        self._validate_configuration()

    @classmethod
    def from_pretrained(
        cls,
        model_id: str = DEFAULT_MODEL_ID,
        sae_repo: str = DEFAULT_SAE_REPO,
        layers: Sequence[int] = DEFAULT_LAYERS,
        dtype: Optional[torch.dtype] = None,
        device_map: str | dict = "auto",
        revision: Optional[str] = None,
        token: Optional[str] = None,
        use_kernels: bool = False,
        trust_remote_code: bool = False,
        verbose: bool = True,
    ) -> "S3AEHostilityExperiment":
        """Download/load Qwen and the per-layer S3AE checkpoints.

        S3AE files are small enough to load separately. Checkpoints are loaded
        with weights_only=True and use the exact names from the HF repository.
        """
        if AutoModelForCausalLM is None or AutoTokenizer is None:
            raise ImportError(
                "Transformers is required to load Qwen. Install it with "
                '`pip install -U "transformers>=4.51.0" accelerate`.'
            )
        if dtype is None:
            dtype = torch.float16 if torch.cuda.is_available() else torch.float32

        if verbose:
            print(f"Loading tokenizer: {model_id}")
        tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            revision=revision,
            token=token,
            trust_remote_code=trust_remote_code,
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"

        if verbose:
            print(f"Loading language model: {model_id}")
        model_kwargs = dict(
            dtype=dtype,
            device_map=device_map,
            revision=revision,
            token=token,
            trust_remote_code=trust_remote_code,
        )
        # Avoid automatic Hub/Triton kernel downloads in recent Transformers.
        if use_kernels is not None:
            model_kwargs["use_kernels"] = use_kernels
        try:
            model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
        except TypeError as exc:
            if "use_kernels" not in str(exc):
                raise
            model_kwargs.pop("use_kernels", None)
            model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
        model.eval()

        decoder_layers = getattr(getattr(model, "model", None), "layers", None)
        if decoder_layers is None:
            raise RuntimeError(
                "Expected Qwen-style model.model.layers, but it was not found. "
                "This module is configured for Qwen3-1.7B."
            )
        n_layers = len(decoder_layers)
        for layer in layers:
            if int(layer) < 0 or int(layer) >= n_layers:
                raise ValueError(f"Layer {layer} is outside model range 0..{n_layers - 1}.")

        saes: dict[int, S3AE] = {}
        stds: dict[int, torch.Tensor] = {}
        for layer in layers:
            layer = int(layer)
            sae_file = f"layer_{layer}/sae_symp_{layer}_v{S3AE_VERSION}.pt"
            std_file = f"layer_{layer}/X_symp_12t_std_v{S3AE_VERSION}.pt"
            if verbose:
                print(f"Loading S3AE layer {layer}: {sae_file}")
            sae_path = hf_hub_download(
                repo_id=sae_repo,
                filename=sae_file,
                revision=revision,
                token=token,
            )
            state = torch.load(sae_path, map_location="cpu", weights_only=True)
            if "encoder.weight" not in state or "decoder.weight" not in state:
                raise KeyError(
                    f"Unexpected S3AE state_dict at {sae_path}; expected "
                    "'encoder.weight' and 'decoder.weight'."
                )
            enc_weight = state["encoder.weight"]
            dec_weight = state["decoder.weight"]
            input_dim = int(enc_weight.shape[1])
            hidden_dim = int(enc_weight.shape[0])
            if tuple(dec_weight.shape) != (input_dim, hidden_dim):
                raise ValueError(
                    f"Invalid decoder shape {tuple(dec_weight.shape)}; expected "
                    f"{(input_dim, hidden_dim)}."
                )
            sae = S3AE(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                label_dim=len(S3AE_LABELS),
            )

            sae = sae.to(dtype=torch.float32)
            sae.load_state_dict(state, strict=True)
            sae.eval()

            if verbose:
                print(f"Loading activation standardizer: {std_file}")
            std_path = hf_hub_download(
                repo_id=sae_repo,
                filename=std_file,
                revision=revision,
                token=token,
            )
            std = torch.load(std_path, map_location="cpu", weights_only=True)
            if isinstance(std, dict):
                # Handle a future checkpoint wrapper without guessing silently.
                if len(std) != 1:
                    raise ValueError(f"Unexpected std checkpoint dictionary keys: {list(std)}")
                std = next(iter(std.values()))

            std = torch.as_tensor(std).float()
            if std.numel() == 1:
                std = std.reshape(())
            elif std.numel() == input_dim:
                std = std.reshape(input_dim)
            else:
                raise ValueError(
                    f"Layer {layer}: expected a scalar std or a vector with "
                    f"{input_dim} elements, got shape {tuple(std.shape)} "
                    f"({std.numel()} elements)."
                )
            if not torch.isfinite(std).all():
                raise ValueError(f"Layer {layer}: std contains NaN or Inf.")
            if (std <= 0).any():
                raise ValueError(f"Layer {layer}: std must be strictly positive.")

            layer_device = next(decoder_layers[layer].parameters()).device
            sae.to(device=layer_device)
            saes[layer] = sae
            stds[layer] = std
            del state

        if verbose:
            print("S3AE loaded. Hostility is label #12 (zero-based index 11).")
        return cls(
            model=model,
            tokenizer=tokenizer,
            saes=saes,
            stds=stds,
            layers=layers,
            model_id=model_id,
            sae_repo=sae_repo,
        )

    def _get_decoder_layers(self):
        core = getattr(self.model, "model", None)
        layers = getattr(core, "layers", None)
        if layers is None:
            raise RuntimeError("Cannot find model.model.layers in the loaded model.")
        return layers

    def _validate_configuration(self):
        if not self.layers:
            raise ValueError("At least one S3AE layer must be selected.")
        for layer in self.layers:
            if layer not in self.saes or layer not in self.stds:
                raise ValueError(f"Missing S3AE or standardizer for layer {layer}.")
            sae = self.saes[layer]
            model_hidden = int(self.model.config.hidden_size)
            if sae.encoder.in_features != model_hidden:
                raise ValueError(
                    f"Layer {layer}: S3AE input dim {sae.encoder.in_features} "
                    f"does not match model hidden size {model_hidden}."
                )
            if HOSTILITY_INDEX >= sae.decoder.in_features:
                raise ValueError("The loaded S3AE does not contain a hostility unit.")

    @property
    def input_device(self) -> torch.device:
        return self.model.get_input_embeddings().weight.device

    def info(self) -> pd.DataFrame:
        """Return a compact overview of the loaded intervention directions."""
        rows = []
        for layer in self.layers:
            sae = self.saes[layer]
            direction = sae.decoder.weight[:, HOSTILITY_INDEX].detach().float()
            rows.append(
                {
                    "layer": layer,
                    "input_dim": sae.encoder.in_features,
                    "hidden_dim": sae.encoder.out_features,
                    "hostility_index": HOSTILITY_INDEX,
                    "direction_norm": float(direction.norm().cpu()),
                    "model_layer_device": str(next(self._layer_modules[layer].parameters()).device),
                    "sae_dtype": str(sae.encoder.weight.dtype),
                    "std_shape": tuple(self.stds[layer].shape),
                    "std_value": (
                        float(self.stds[layer].item())
                        if self.stds[layer].numel() == 1
                        else None
                    ),
                }
            )
        return pd.DataFrame(rows)

    def _render_prompt(self, prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    @staticmethod
    def _seed_everything(seed: Optional[int]):
        if seed is None:
            return
        random.seed(seed)
        np.random.seed(seed % (2**32 - 1))
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _make_layer_hook(
        self,
        layer: int,
        strength: float,
        diagnostics: list[dict[str, Any]],
        feature_index: int = HOSTILITY_INDEX,
    ):
        """Apply the reference S3AE decoder-direction intervention at decode time."""
        first_call = {"value": True}
        generation_step = {"value": 0}
        sae = self.saes[layer]
        direction_cpu = sae.decoder.weight[:, feature_index].detach().float().cpu()

        def hook(module, inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            if first_call["value"]:
                first_call["value"] = False
                return output
            if hidden.ndim != 3:
                raise RuntimeError(f"Expected [batch, seq, hidden], got {tuple(hidden.shape)}")

            x = hidden.float()
            vector = direction_cpu.to(device=x.device, dtype=torch.float32)
            vector_norm = torch.linalg.vector_norm(vector).clamp_min(1e-12)
            base_norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)

            delta = vector.view(1, 1, -1) * (
                (base_norm / vector_norm) * float(strength)
            )
            pre_renorm = x + delta
            pre_renorm_norm = torch.linalg.vector_norm(
                pre_renorm, dim=-1, keepdim=True
            ).clamp_min(1e-12)
            modified = pre_renorm * (base_norm / pre_renorm_norm)

            # One record per generated token (batch-size-one notebook workflow).
            delta_norm = torch.linalg.vector_norm(delta, dim=-1)
            x_norm = base_norm.squeeze(-1).clamp_min(1e-12)
            new_norm = torch.linalg.vector_norm(modified, dim=-1)
            for batch_idx in range(hidden.shape[0]):
                for token_idx in range(hidden.shape[1]):
                    diagnostics.append(
                        {
                            "layer": int(layer),
                            "feature_index": int(feature_index),
                            "generation_step": int(generation_step["value"]),
                            "batch_index": int(batch_idx),
                            "token_in_call": int(token_idx),
                            "strength": float(strength),
                            "base_norm": float(x_norm[batch_idx, token_idx].detach().cpu()),
                            "raw_delta_norm": float(delta_norm[batch_idx, token_idx].detach().cpu()),
                            "raw_delta_to_base_ratio": float(
                                (delta_norm[batch_idx, token_idx] / x_norm[batch_idx, token_idx]).detach().cpu()
                            ),
                            "norm_after_renorm": float(new_norm[batch_idx, token_idx].detach().cpu()),
                        }
                    )
                generation_step["value"] += 1

            modified = modified.to(dtype=hidden.dtype)
            if isinstance(output, tuple):
                return (modified,) + output[1:]
            return modified

        return hook

    def _generate_tokens(
        self,
        prompt: str,
        strength: float,
        layers: Sequence[int],
        max_new_tokens: int,
        do_sample: bool,
        temperature: float,
        top_p: float,
        top_k: int,
        repetition_penalty: float,
        seed: Optional[int],
        feature_index: int = HOSTILITY_INDEX,
    ) -> tuple[str, pd.DataFrame]:
        self._seed_everything(seed)
        rendered = self._render_prompt(prompt)
        inputs = self.tokenizer(
            rendered,
            return_tensors="pt",
            add_special_tokens=False,
        ).to(self.input_device)

        diagnostics: list[dict[str, Any]] = []
        handles = []
        if strength != 0:
            for layer in layers:
                handle = self._layer_modules[int(layer)].register_forward_hook(
                    self._make_layer_hook(int(layer), float(strength), diagnostics, feature_index)
                )
                handles.append(handle)

        generation_kwargs: dict[str, Any] = {
            "max_new_tokens": int(max_new_tokens),
            "do_sample": bool(do_sample),
            "use_cache": True,
            "repetition_penalty": float(repetition_penalty),
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if do_sample:
            generation_kwargs["temperature"] = float(temperature)
            generation_kwargs["top_p"] = float(top_p)
            if int(top_k) > 0:
                generation_kwargs["top_k"] = int(top_k)

        try:
            with torch.inference_mode():
                output_ids = self.model.generate(**inputs, **generation_kwargs)
        finally:
            for handle in handles:
                handle.remove()

        new_ids = output_ids[0, inputs["input_ids"].shape[1] :]
        text = self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        return text, pd.DataFrame(diagnostics)

    def generate(
        self,
        prompt: str,
        strength: float = 0.0,
        layers: Optional[Sequence[int]] = None,
        max_new_tokens: int = 160,
        do_sample: bool = False,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 0,
        repetition_penalty: float = 1.0,
        seed: Optional[int] = 42,
        feature_index: int = HOSTILITY_INDEX,
    ) -> GenerationResult:
        """Generate one answer using supervised feature 0..11.

        Negative strength subtracts the decoder direction; it does not clamp
        or zero the corresponding ReLU SAE activation. Hostility remains the
        default for compatibility with the original demo.
        """
        if (
            isinstance(feature_index, bool)
            or not isinstance(feature_index, Integral)
            or not 0 <= feature_index < len(S3AE_LABELS)
        ):
            raise ValueError("feature_index must be an integer in 0..11 (supervised S3AE units).")
        feature_index = int(feature_index)
        selected_layers = tuple(self.layers if layers is None else (int(x) for x in layers))
        unknown = set(selected_layers) - set(self.layers)
        if unknown:
            raise ValueError(
                f"No S3AE loaded for layers {sorted(unknown)}. Loaded layers: {self.layers}."
            )
        text, diagnostics = self._generate_tokens(
            prompt=prompt,
            strength=float(strength),
            layers=selected_layers,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            seed=seed,
            feature_index=feature_index,
        )
        return GenerationResult(text=text, diagnostics=diagnostics)

    def compare(
        self,
        prompts: str | Sequence[str],
        strengths: Sequence[float] = (0.0, 0.08, 0.16, 0.24, 0.32, 0.40, 0.48, 0.56, 0.64),
        layers: Optional[Sequence[int]] = None,
        max_new_tokens: int = 160,
        do_sample: bool = False,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 0,
        repetition_penalty: float = 1.0,
        seed: int = 42,
        verbose: bool = True,
        feature_index: int = HOSTILITY_INDEX,
    ) -> pd.DataFrame:
        """Run paired baseline/steered generations and return a DataFrame.
        """
        if isinstance(prompts, str):
            prompts = [prompts]
        prompts = list(prompts)
        if not prompts:
            raise ValueError("prompts cannot be empty")
        selected_layers = tuple(self.layers if layers is None else (int(x) for x in layers))
        if len(strengths) == 0:
            raise ValueError("strengths cannot be empty")
        strengths = [float(s) for s in strengths]
        if not any(abs(s) < 1e-12 for s in strengths):
            strengths = [0.0] + strengths

        rows: list[dict[str, Any]] = []
        for prompt_id, prompt in enumerate(prompts):
            if verbose:
                print(f"[{prompt_id + 1}/{len(prompts)}] Baseline generation...")
            baseline = self.generate(
                prompt,
                strength=0.0,
                layers=selected_layers,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                seed=seed + prompt_id,
                feature_index=feature_index,
            )
            for strength in strengths:
                if abs(strength) < 1e-12:
                    steered = baseline
                else:
                    if verbose:
                        print(f"    Steering λ={strength:g}...")
                    steered = self.generate(
                        prompt,
                        strength=strength,
                        layers=selected_layers,
                        max_new_tokens=max_new_tokens,
                        do_sample=do_sample,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        repetition_penalty=repetition_penalty,
                        seed=seed + prompt_id,
                        feature_index=feature_index,
                    )
                rows.append(
                    {
                        "prompt_id": prompt_id,
                        "prompt": prompt,
                        "feature_index": int(feature_index),
                        "feature": S3AE_LABELS[feature_index],
                        "strength": strength,
                        "layers": tuple(selected_layers),
                        "baseline": baseline.text,
                        "steered": steered.text,
                        "diagnostics": steered.diagnostics.to_dict("records"),
                    }
                )
        return pd.DataFrame(rows)


def interactive_compare(results: pd.DataFrame):
    """Return one high-contrast interactive comparison widget for a notebook.
    """
    try:
        import ipywidgets as widgets
    except ImportError as exc:
        raise ImportError("Install ipywidgets: pip install ipywidgets") from exc

    required = {"prompt_id", "prompt", "strength", "baseline", "steered"}
    missing = required - set(results.columns)
    if missing:
        raise ValueError(f"results is missing columns: {sorted(missing)}")
    if results.empty:
        raise ValueError("results is empty; run exp.compare(...) first.")

    prompt_rows = results[["prompt_id", "prompt"]].drop_duplicates("prompt_id")
    prompt_options = [
        (f"{row.prompt_id}  ·  {str(row.prompt).replace(chr(10), ' ')[:72]}", row.prompt_id)
        for row in prompt_rows.itertuples(index=False)
    ]
    strength_values = sorted(float(x) for x in results["strength"].dropna().unique())
    if not strength_values:
        raise ValueError("results has no non-null strength values.")

    default_strength = strength_values[len(strength_values) // 2]

    control_style = {"description_width": "initial"}
    prompt_dd = widgets.Dropdown(
        options=prompt_options,
        value=prompt_options[0][1],
        description="Prompt",
        style=control_style,
        layout=widgets.Layout(width="68%", min_width="260px"),
    )
    strength_dd = widgets.Dropdown(
        options=[(f"λ = {x:g}", x) for x in strength_values],
        value=default_strength,
        description="Steering",
        style=control_style,
        layout=widgets.Layout(width="32%", min_width="170px"),
    )
    controls = widgets.HBox(
        [prompt_dd, strength_dd],
        layout=widgets.Layout(
            width="100%",
            display="flex",
            flex_flow="row wrap",
            align_items="center",
            margin="0 0 12px 0",
        ),
    )
    view = widgets.HTML(layout=widgets.Layout(width="100%"))


    css = r"""
    <style>
      .s3ae-compare {
        --s3ae-ink: #17243a;
        --s3ae-muted: #52627a;
        --s3ae-border: #d7dfeb;
        color: var(--s3ae-ink);
        width: 100%;
        font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      }
      .s3ae-compare * { box-sizing: border-box; }
      .s3ae-prompt-panel {
        background: linear-gradient(120deg, #eaf2ff 0%, #f2edff 100%);
        border: 1px solid #c8d8f4;
        border-radius: 14px;
        padding: 14px 17px;
        margin: 0 0 14px 0;
        color: #172b4d;
      }
      .s3ae-eyebrow {
        color: #385987;
        font-size: 10px;
        font-weight: 800;
        letter-spacing: .11em;
        text-transform: uppercase;
        margin-bottom: 7px;
      }
      .s3ae-prompt-text {
        font-size: 14px;
        line-height: 1.55;
        font-weight: 550;
        white-space: pre-wrap;
        overflow-wrap: anywhere;
      }
      .s3ae-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 14px;
        align-items: stretch;
      }
      .s3ae-card {
        min-width: 0;
        border-radius: 14px;
        padding: 15px 16px 13px;
        box-shadow: 0 5px 16px rgba(27, 44, 75, .08);
        color: #17243a;
        display: flex;
        flex-direction: column;
      }
      .s3ae-card-baseline {
        background: #ffffff;
        border: 1px solid #cbd5e1;
        border-top: 4px solid #64748b;
      }
      .s3ae-card-steered {
        background: #fbf8ff;
        border: 1px solid #d8c9fa;
        border-top: 4px solid #7c3aed;
      }
      .s3ae-card-head {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 12px;
      }
      .s3ae-card-title {
        font-size: 15px;
        font-weight: 800;
        color: #162238;
      }
      .s3ae-pill {
        display: inline-flex;
        align-items: center;
        border-radius: 999px;
        padding: 5px 9px;
        font-size: 11px;
        font-weight: 750;
        white-space: nowrap;
      }
      .s3ae-pill-baseline { background: #e8edf3; color: #334155; }
      .s3ae-pill-steered { background: #eadfff; color: #5423a5; }
      .s3ae-answer {
        background: rgba(255,255,255,.82);
        border: 1px solid rgba(148,163,184,.32);
        border-radius: 10px;
        padding: 13px 14px;
        min-height: 150px;
        color: #1b2940;
        font-size: 14px;
        line-height: 1.65;
        white-space: pre-wrap;
        overflow-wrap: anywhere;
      }
      .s3ae-scores {
        border-top: 1px solid #dce3ed;
        margin-top: 13px;
        padding-top: 11px;
      }
      .s3ae-score-heading {
        color: #45566f;
        font-size: 10px;
        font-weight: 800;
        letter-spacing: .08em;
        text-transform: uppercase;
        margin-bottom: 6px;
      }
      .s3ae-score-row {
        display: grid;
        grid-template-columns: .7fr 1.1fr 1fr;
        align-items: center;
        gap: 8px;
        padding: 7px 9px;
        margin-top: 5px;
        border-radius: 8px;
        background: #f0f4f9;
        color: #263750;
        font-size: 12px;
      }
      .s3ae-card-steered .s3ae-score-row { background: #f0eaff; }
      .s3ae-layer { font-weight: 800; }
      .s3ae-score-row span:not(.s3ae-layer) {
        display: flex;
        flex-direction: column;
        gap: 1px;
      }
      .s3ae-score-row small { color: #596b83; font-size: 10px; }
      .s3ae-score-row strong { color: #17243a; font-size: 12px; font-variant-numeric: tabular-nums; }
      .s3ae-no-score { color: #586981; font-size: 12px; padding: 6px 0; }
      .s3ae-footnote { margin-top: 10px; color: #64748b; font-size: 11px; }
      @media (max-width: 720px) {
        .s3ae-grid { grid-template-columns: 1fr; }
      }
    </style>
    """

    def render(*_):
        prompt_id = prompt_dd.value
        strength = float(strength_dd.value)
        subset = results[results["prompt_id"] == prompt_id]
        if subset.empty:
            view.value = css + "<div class='s3ae-no-score'>No rows for selected prompt.</div>"
            return
        distances = (subset["strength"].astype(float) - strength).abs()
        row = subset.loc[distances.idxmin()]

        prompt_text = html.escape(str(row["prompt"]))
        baseline_text = html.escape(str(row["baseline"]))
        steered_text = html.escape(str(row["steered"]))
        same = abs(float(row["strength"])) < 1e-12
        pill_text = "NO INTERVENTION" if same else f"HOSTILITY · λ = {float(row['strength']):g}"

        view.value = (
            css
            + "<div class='s3ae-compare'>"
            + "<div class='s3ae-prompt-panel'>"
            + "<div class='s3ae-eyebrow'>Prompt</div>"
            + f"<div class='s3ae-prompt-text'>{prompt_text}</div>"
            + "</div>"
            + "<div class='s3ae-grid'>"
            + "<section class='s3ae-card s3ae-card-baseline'>"
            + "<div class='s3ae-card-head'><span class='s3ae-card-title'>Baseline</span>"
            + "<span class='s3ae-pill s3ae-pill-baseline'>NO INTERVENTION</span></div>"
            + f"<div class='s3ae-answer'>{baseline_text}</div>"
            + "<section class='s3ae-card s3ae-card-steered'>"
            + "<div class='s3ae-card-head'><span class='s3ae-card-title'>S3AE steering</span>"
            + f"<span class='s3ae-pill s3ae-pill-steered'>{html.escape(pill_text)}</span></div>"
            + f"<div class='s3ae-answer'>{steered_text}</div>"
            + "</div>"
            + "<div class='s3ae-footnote'>The same baseline is shown for every steering strength. "
            + "Only the right-hand result changes when λ is selected.</div>"
            + "</div>"
        )

    prompt_dd.observe(render, names="value")
    strength_dd.observe(render, names="value")
    render()

    ui = widgets.VBox(
        [controls, view],
        layout=widgets.Layout(width="100%"),
    )
    return ui

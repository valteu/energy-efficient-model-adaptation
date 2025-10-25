import re
import torch
from tp_helper.models import ModelConfig


def _parse_adapter_from_key(key: str):
    m = re.match(r'(?P<prefix>.+?)\.lora_(?P<kind>A|B|down|up)\.(?P<adapter>[^.]+)(?:\..*)?$', key)
    if m:
        return m.group('adapter')
    m2 = re.match(r'(?P<prefix>.+?)\.(?P<kind>A|B)\.(?P<adapter>[^.]+)(?:\..*)?$', key)
    if m2:
        return m2.group('adapter')
    return None


def normalize_AB(A, B):
    """
    Convert A,B to canonical shapes:
    canonical: A shape (r, in_dim), B shape (out_dim, r)
    Accepts either orientation and transposes if needed.
    Returns (A_canon, B_canon, in_dim, out_dim, r)
    """
    if A is None or B is None:
        raise ValueError("A or B is None")

    if A.dim() != 2 or B.dim() != 2:
        raise ValueError("A and B must be 2D tensors")

    if A.shape[0] == B.shape[1]:
        r = A.shape[0]
        in_dim = A.shape[1]
        out_dim = B.shape[0]
        return A.clone(), B.clone(), in_dim, out_dim, r

    if A.shape[1] == B.shape[0]:
        A2 = A.transpose(0, 1).contiguous()
        B2 = B.transpose(0, 1).contiguous()
        r = A2.shape[0]
        in_dim = A2.shape[1]
        out_dim = B2.shape[0]
        return A2, B2, in_dim, out_dim, r

    raise ValueError(f"Cannot align A {A.shape} and B {B.shape} for LoRA pair")


def extract_lora_state_dict(model):
    """
    Return a dict of all parameters that belong to LoRA adapters currently loaded into the model.
    Keys are the model parameter names, values are cpu tensors.
    """
    lora_state_dict = {}
    for name, param in model.named_parameters():
        if 'lora_' in name or 'lora' in name and ('up' in name or 'down' in name or 'A' in name or 'B' in name):
            lora_state_dict[name] = param.detach().cpu().clone()
    return lora_state_dict


def randomize_adapter_parameters(
    model_config: ModelConfig,
    adapter_name: str,
    *,
    dist: str = "normal",
    scale: float = 1.0,
    seed: int | None = None,
) -> dict[str, torch.Tensor]:
    """
    Replace all LoRA parameters of `adapter_name` in model_config.model with random tensors.

    Args:
      model_config: ModelConfig instance that contains the model.
      adapter_name: adapter id string to randomize (e.g. "lego_base").
      dist: "normal" (mean=0,std=scale) or "uniform" (U[-scale,scale]).
      scale: numeric scale (std for normal, half-range for uniform).
      seed: optional RNG seed for reproducibility.

    Returns:
      cpu_state_dict: dict mapping parameter name -> CPU tensor (randomized values).
    """
    model = model_config.model

    if seed is not None:
        torch.manual_seed(seed)

    cpu_state = {}
    matched_any = False

    for name, param in model.named_parameters():
        adapter_from_key = _parse_adapter_from_key(name)
        match = False
        if adapter_from_key == adapter_name:
            match = True
        else:
            if f".{adapter_name}." in name or name.endswith(f".{adapter_name}.weight"):
                match = True

        if not match:
            continue

        matched_any = True
        shape = param.data.shape
        dtype = param.data.dtype
        device = param.data.device

        if dist == "normal":
            rnd = torch.randn(shape, dtype=dtype, device=device) * float(scale)
        elif dist == "uniform":
            rnd = (torch.rand(shape, dtype=dtype, device=device) * 2.0 - 1.0) * float(scale)
        else:
            raise ValueError("dist must be 'normal' or 'uniform'")

        with torch.no_grad():
            param.data.copy_(rnd)

        cpu_state[name] = rnd.detach().cpu().clone()

    if not matched_any:
        print(f"[randomize_adapter_parameters] Warning: no parameters found for adapter '{adapter_name}'.")
        return {}
    return cpu_state

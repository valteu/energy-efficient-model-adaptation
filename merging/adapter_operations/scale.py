import re
import torch
from tp_helper.models import ModelConfig
from merging.adapter_operations.adapter_helpers import extract_lora_state_dict


def _parse_lora_key_with_adapter(key: str):
    m = re.match(r'(?P<prefix>.+?)\.lora_(?P<kind>A|B|down|up)\.(?P<adapter>[^.]+)(?:\..*)?$', key)
    if m:
        return m.group('prefix'), m.group('kind'), m.group('adapter')
    m2 = re.match(r'(?P<prefix>.+?)\.(?P<kind>A|B)\.(?P<adapter>[^.]+)(?:\..*)?$', key)
    if m2:
        return m2.group('prefix'), m2.group('kind'), m2.group('adapter')
    for kind in ('A', 'B', 'down', 'up'):
        pattern = f".lora_{kind}."
        if pattern in key:
            parts = key.split(pattern)
            prefix = parts[0]
            rest = parts[1]
            adapter = rest.split('.', 1)[0]
            return prefix, kind, adapter
    return None, None, None


def scale_adapter_params(
    model_config: ModelConfig,
    adapter_name: str,
    scale: float,
    apply_to_model: bool = True,
    out_name: str | None = None,
):
    model = model_config.model

    sd = extract_lora_state_dict(model)

    scaled_raw = {}
    for key, tensor in sd.items():
        prefix, kind, adapter = _parse_lora_key_with_adapter(key)
        if adapter is None:
            if f".{adapter_name}." in key or key.endswith(f".{adapter_name}.weight"):
                adapter = adapter_name
        if adapter == adapter_name:
            scaled_raw[key] = (tensor.clone() * float(scale)).cpu()

    if len(scaled_raw) == 0:
        print(f"[scale_adapter_params] Warning: no LoRA parameters found for adapter '{adapter_name}'.")
        return {}

    scaled_converted = {}
    if apply_to_model:
        try:
            model_param = next(model.parameters())
            model_device = model_param.device
            model_dtype = model_param.dtype
        except StopIteration:
            model_device = torch.device('cpu')
            model_dtype = torch.float32

        for k, v in scaled_raw.items():
            scaled_converted[k] = v.to(device=model_device, dtype=model_dtype)

        try:
            model.load_state_dict(scaled_converted, strict=False)
            print(f"[scale_adapter_params] Applied scaled adapter '{adapter_name}' to model (strict=False).")
        except Exception as e:
            print(f"[scale_adapter_params] Could not apply to model automatically: {e}")
        return scaled_converted

    return scaled_raw

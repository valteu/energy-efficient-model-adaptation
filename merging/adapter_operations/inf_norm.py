import re
import torch
from tp_helper.models import ModelConfig

from merging.adapter_operations.adapter_helpers import extract_lora_state_dict, normalize_AB


def parse_lora_key_with_adapter(key: str):
    m = re.match(r'(?P<prefix>.+?)\.lora_(?P<kind>A|B|down|up)\.(?P<adapter>[^.]+)(?:\..*)?$', key)
    if m:
        return m.group('prefix'), m.group('kind'), m.group('adapter')
    m2 = re.match(r'(?P<prefix>.+?)\.lora_(?P<kind>A|B|down|up)(?:\..*)?$', key)
    if m2:
        return m2.group('prefix'), m2.group('kind'), None
    m3 = re.match(r'(?P<prefix>.+?)\.(?P<kind>A|B)\.(?P<adapter>[^.]+)(?:\..*)?$', key)
    if m3:
        return m3.group('prefix'), m3.group('kind'), m3.group('adapter')
    m4 = re.match(r'(?P<prefix>.+?)\.(?P<kind>A|B)(?:\..*)?$', key)
    if m4:
        return m4.group('prefix'), m4.group('kind'), None
    return None, None, None


def rescale_adapter_inf_norm(model_config: ModelConfig, source_adapters: list, lego_name: str = "lego_base", eps: float = 1e-12):
    model = model_config.model

    sd = extract_lora_state_dict(model)

    per_layer = {}
    for k, v in sd.items():
        prefix, kind, adapter = parse_lora_key_with_adapter(k)
        if prefix is None:
            continue
        if adapter is None:
            if f".{lego_name}." in k:
                adapter = lego_name
            else:
                continue

        per_layer.setdefault(prefix, {})
        per_layer[prefix].setdefault(adapter, {'A': None, 'B': None, 'A_name': None, 'B_name': None})
        if kind in ('A', 'down'):
            per_layer[prefix][adapter]['A'] = v.clone()
            per_layer[prefix][adapter]['A_name'] = k
        elif kind in ('B', 'up'):
            per_layer[prefix][adapter]['B'] = v.clone()
            per_layer[prefix][adapter]['B_name'] = k

    rescaled_raw = {}

    for base, adapters_map in per_layer.items():
        if lego_name not in adapters_map:
            continue
        lego_pair = adapters_map[lego_name]
        A_lego = lego_pair.get('A')
        B_lego = lego_pair.get('B')
        if A_lego is None or B_lego is None:
            continue

        try:
            A_lego_c, B_lego_c, in_dim, out_dim, k_rank = normalize_AB(A_lego, B_lego)
        except Exception as e:
            print(f"[rescale] Cannot normalize lego layer {base}: {e}")
            continue

        pieces = []
        for src in source_adapters:
            pair = adapters_map.get(src)
            if pair is None:
                continue
            A_src = pair.get('A')
            B_src = pair.get('B')
            if A_src is None or B_src is None:
                continue
            try:
                A_src_c, B_src_c, in_d, out_d, r_src = normalize_AB(A_src, B_src)
            except Exception as e:
                print(f"[rescale] Skipping source {src} for layer {base} due to A/B normalize: {e}")
                continue
            if in_d != in_dim or out_d != out_dim:
                print(f"[rescale] Skipping source {src} for layer {base} due to dim mismatch (src: {(in_d, out_d)} vs lego: {(in_dim, out_dim)})")
                continue
            for j in range(r_src):
                B_col = B_src_c[:, j].reshape(-1)
                A_row = A_src_c[j, :].reshape(-1)
                vec = torch.cat([B_col, A_row])
                pieces.append(vec)

        if len(pieces) == 0:
            continue

        X = torch.stack(pieces, dim=0)
        centroids = []
        for idx in range(k_rank):
            B_col = B_lego_c[:, idx].reshape(-1)
            A_row = A_lego_c[idx, :].reshape(-1)
            centroids.append(torch.cat([B_col, A_row]))
        C = torch.stack(centroids, dim=0)

        dists = (X.unsqueeze(1) - C.unsqueeze(0)).pow(2).sum(dim=2)
        labels = torch.argmin(dists, dim=1)

        C_rescaled = C.clone()
        for cid in range(k_rank):
            member_mask = (labels == cid)
            if member_mask.sum().item() == 0:
                continue
            members = X[member_mask]
            member_inf_norms = members.abs().amax(dim=1)
            avg_norm = member_inf_norms.mean().item()
            centroid_inf = C_rescaled[cid].abs().amax().item()
            if centroid_inf <= 0:
                continue
            scale = avg_norm / (centroid_inf + eps)
            C_rescaled[cid] = C_rescaled[cid] * float(scale)

        D = C_rescaled.shape[1]
        assert D == (out_dim + in_dim)
        B_new = torch.zeros((out_dim, k_rank), dtype=C_rescaled.dtype)
        A_new = torch.zeros((k_rank, in_dim), dtype=C_rescaled.dtype)
        for idx in range(k_rank):
            c = C_rescaled[idx]
            B_new[:, idx] = c[:out_dim]
            A_new[idx, :] = c[out_dim:]

        try:
            origA = lego_pair.get('A')
            origB = lego_pair.get('B')
            if origA is not None and origB is not None:
                if origA.shape[0] == in_dim and origA.shape[1] == A_new.shape[0]:
                    A_to_save = A_new.transpose(0, 1).contiguous()
                else:
                    A_to_save = A_new.clone()
                if origB.shape[0] == out_dim and origB.shape[1] == B_new.shape[1]:
                    B_to_save = B_new.clone()
                else:
                    B_to_save = B_new.transpose(0, 1).contiguous()
            else:
                A_to_save = A_new.clone()
                B_to_save = B_new.clone()
        except Exception:
            A_to_save = A_new.clone()
            B_to_save = B_new.clone()

        a_name = f"{base}.lora_A.{lego_name}.weight"
        b_name = f"{base}.lora_B.{lego_name}.weight"
        rescaled_raw[a_name] = A_to_save.cpu()
        rescaled_raw[b_name] = B_to_save.cpu()

    rescaled_converted = {}
    try:
        model_param = next(model.parameters())
        model_device = model_param.device
        model_dtype = model_param.dtype
        for k, v in rescaled_raw.items():
            rescaled_converted[k] = v.to(device=model_device, dtype=model_dtype)
        model.load_state_dict(rescaled_converted, strict=False)
        print("[rescale] Applied rescaled lego adapter to model (strict=False).")
    except Exception as e:
        print("[rescale] Could not apply automatically:", e)
        print("[rescale] You can load manually from the saved file and call model.load_state_dict(..., strict=False)")

    return rescaled_converted

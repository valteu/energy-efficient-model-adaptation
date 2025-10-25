import math
import re

import torch
from tp_helper.models import ModelConfig

from merging.adapter_operations.adapter_helpers import extract_lora_state_dict, normalize_AB


def _slerp_unit(u: torch.Tensor, v: torch.Tensor, t: float, eps: float = 1e-12):
    """
    Spherical linear interpolation between two non-zero vectors u and v.
    Works on 1D tensors (D,). Returns a vector of same shape.
    If vectors are nearly collinear or either is zero, falls back to lerp.
    """
    if u.norm().item() == 0 or v.norm().item() == 0:
        return (1.0 - t) * u + t * v

    u_n = u / (u.norm() + eps)
    v_n = v / (v.norm() + eps)
    dot = float(torch.clamp(torch.dot(u_n, v_n), -1.0, 1.0))
    if abs(dot) > 0.9999:
        out = (1.0 - t) * u_n + t * v_n
        out = out / (out.norm() + eps)
        return out
    omega = math.acos(dot)
    sin_omega = math.sin(omega)
    a = math.sin((1 - t) * omega) / (sin_omega + eps)
    b = math.sin(t * omega) / (sin_omega + eps)
    out = a * u_n + b * v_n
    out = out / (out.norm() + eps)
    return out


def rescale_adapter_slerp(
    model_config: ModelConfig,
    adapter_a: str,
    adapter_b: str,
    lego_name: str = "lego_base",
    t: float | None = None,
    eps: float = 1e-12,
    fallback_to_inf_rescale: bool = True,
):
    """
    SLERP-based rescaling of lego_base using two source adapters A and B.

    Args:
      model_config: ModelConfig containing the model with all three adapters loaded.
      adapter_a, adapter_b: names of the two source adapters (strings).
      lego_name: name of the merged adapter present in the model to rescale.
      t: optional fixed interpolation factor in [0,1]. If None, t is computed per-centroid
         as norm_b / (norm_a + norm_b) using infinity norms of per-adapter mean vectors.
      eps: small numeric epsilon.
      fallback_to_inf_rescale: if True and one adapter has no members for a centroid, fall back to the
         ∞-norm reweighting procedure for that centroid (same as earlier function). If False, leave centroid unchanged.

    Returns:
      rescaled_converted: state dict converted to model device/dtype and loaded into model with strict=False.
    """
    model = model_config.model
    sd = extract_lora_state_dict(model)

    def parse_key_adapt(key: str):
        m = re.match(r'(?P<prefix>.+?)\.lora_(?P<kind>A|B|down|up)\.(?P<adapter>[^.]+)(?:\..*)?$', key)
        if m:
            return m.group('prefix'), m.group('kind'), m.group('adapter')
        m2 = re.match(r'(?P<prefix>.+?)\.(?P<kind>A|B)\.(?P<adapter>[^.]+)(?:\..*)?$', key)
        if m2:
            return m2.group('prefix'), m2.group('kind'), m2.group('adapter')
        if f".{lego_name}." in key:
            return key.split(f".{lego_name}.")[0].rstrip('.'), ('A' if '.lora_A' in key or '.A' in key else 'B'), lego_name
        return None, None, None

    per_layer = {}
    for k, v in sd.items():
        prefix, kind, adapter = parse_key_adapt(k)
        if prefix is None:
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
        if adapter_a not in adapters_map or adapter_b not in adapters_map:
            continue

        lego_pair = adapters_map[lego_name]
        A_lego = lego_pair.get('A')
        B_lego = lego_pair.get('B')
        if A_lego is None or B_lego is None:
            continue
        try:
            A_lego_c, B_lego_c, in_dim, out_dim, k_rank = normalize_AB(A_lego, B_lego)
        except Exception as e:
            print(f"[slerp] Cannot normalize lego layer {base}: {e}")
            continue

        def build_pieces_for_adapter(pair):
            A_src = pair.get('A')
            B_src = pair.get('B')
            if A_src is None or B_src is None:
                return None
            try:
                A_src_c, B_src_c, in_d, out_d, r_src = normalize_AB(A_src, B_src)
            except Exception:
                return None
            if in_d != in_dim or out_d != out_dim:
                return None
            pieces = []
            for j in range(r_src):
                B_col = B_src_c[:, j].reshape(-1)
                A_row = A_src_c[j, :].reshape(-1)
                pieces.append(torch.cat([B_col, A_row]))
            if len(pieces) == 0:
                return None
            return torch.stack(pieces, dim=0)
        pieces_a = build_pieces_for_adapter(adapters_map.get(adapter_a))
        pieces_b = build_pieces_for_adapter(adapters_map.get(adapter_b))
        if (pieces_a is None or pieces_a.numel() == 0) and (pieces_b is None or pieces_b.numel() == 0):
            continue

        centroids = []
        for idx in range(k_rank):
            B_col = B_lego_c[:, idx].reshape(-1)
            A_row = A_lego_c[idx, :].reshape(-1)
            centroids.append(torch.cat([B_col, A_row]))
        C = torch.stack(centroids, dim=0)

        piece_list = []
        piece_adapter_labels = []
        if pieces_a is not None:
            piece_list.append(pieces_a)
            piece_adapter_labels += [adapter_a] * pieces_a.shape[0]
        if pieces_b is not None:
            piece_list.append(pieces_b)
            piece_adapter_labels += [adapter_b] * pieces_b.shape[0]
        X = torch.cat(piece_list, dim=0)
        adapter_labels = piece_adapter_labels

        dists = (X.unsqueeze(1) - C.unsqueeze(0)).pow(2).sum(dim=2)
        labels = torch.argmin(dists, dim=1)
        C_rescaled = C.clone()

        for cid in range(k_rank):
            mask = (labels == cid)
            if mask.sum().item() == 0:
                continue
            members = X[mask]
            members_indices = torch.nonzero(mask, as_tuple=False).squeeze(-1).tolist()
            members_a = []
            members_b = []
            for local_idx, global_idx in enumerate(members_indices):
                adapter_label = adapter_labels[global_idx]
                if adapter_label == adapter_a:
                    members_a.append(X[global_idx])
                elif adapter_label == adapter_b:
                    members_b.append(X[global_idx])
            mu_a = None
            mu_b = None
            if len(members_a) > 0:
                mu_a = torch.stack(members_a, dim=0).mean(dim=0)
            if len(members_b) > 0:
                mu_b = torch.stack(members_b, dim=0).mean(dim=0)

            if (mu_a is not None) and (mu_b is not None):
                mu_a_inf = mu_a.abs().amax().item()
                mu_b_inf = mu_b.abs().amax().item()
                if t is None:
                    denom = (mu_a_inf + mu_b_inf + eps)
                    t_local = mu_b_inf / denom
                else:
                    t_local = float(t)
                slerp_dir = _slerp_unit(mu_a, mu_b, t_local, eps=eps)
                member_inf_norms = members.abs().amax(dim=1)
                avg_norm = float(member_inf_norms.mean().item())
                if avg_norm <= 0:
                    continue
                slerp_inf = slerp_dir.abs().amax().item()
                scale = avg_norm / (slerp_inf + eps)
                C_rescaled[cid] = slerp_dir * float(scale)
            else:
                if fallback_to_inf_rescale:
                    member_inf_norms = members.abs().amax(dim=1)
                    avg_norm = float(member_inf_norms.mean().item())
                    centroid_inf = C_rescaled[cid].abs().amax().item()
                    if centroid_inf <= 0:
                        continue
                    scale = avg_norm / (centroid_inf + eps)
                    C_rescaled[cid] = C_rescaled[cid] * float(scale)
                else:
                    continue

        B_new = torch.zeros((out_dim, k_rank), dtype=C_rescaled.dtype)
        A_new = torch.zeros((k_rank, in_dim), dtype=C_rescaled.dtype)
        for idx in range(k_rank):
            cvec = C_rescaled[idx]
            B_new[:, idx] = cvec[:out_dim]
            A_new[idx, :] = cvec[out_dim:]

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
        print("[slerp] Applied rescaled lego adapter to model (strict=False).")
    except Exception as e:
        print("[slerp] Could not apply automatically:", e)
        print("[slerp] You can load manually from the saved file and call model.load_state_dict(..., strict=False)")

    return rescaled_converted

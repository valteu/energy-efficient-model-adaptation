import torch
import torch.nn as nn
from typing import Any, Iterable
from peft.tuners.lora.layer import Linear


class LoraSoupsLayer(Linear):
    """
    Linear subclass that supports LoRA soups (learned combination / VeRA variants).
    Soup parameters are kept in float32 regardless of base layer dtype to preserve gradient precision.
    VeRA variants use proper diagonal matrix construction from alpha vectors.
    """

    def __init__(self, adapter_names: Iterable[str], merge_type: str, extra_weights: str, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.extra_weights = extra_weights
        self.merge_type = merge_type
        self.soups_adapters = list(adapter_names)

        device = self.base_layer.weight.device
        fp32 = torch.float32

        if extra_weights == "one":
            self.soups_alphas = nn.ParameterDict({
                n: nn.Parameter(torch.randn(1, device=device, dtype=fp32), requires_grad=True)
                for n in self.soups_adapters
            })
        elif extra_weights == "all":
            r = kwargs.get("r")
            if r is None:
                raise ValueError("'r' must be provided in kwargs for extra_weights='all'")
            self.soups_alphas = nn.ParameterDict({
                n: nn.Parameter(torch.randn((r, r), device=device, dtype=fp32), requires_grad=True)
                for n in self.soups_adapters
            })
        elif extra_weights in ("vera", "veraA", "veraB"):
            r = kwargs.get("r")
            if r is None and extra_weights in ("vera", "veraA"):
                raise ValueError("'r' must be provided in kwargs for vera/veraA variants")
            if extra_weights in ("vera", "veraA"):
                self.soups_alphas_A = nn.ParameterDict({
                    n: nn.Parameter(torch.ones(r, dtype=fp32, device=device), requires_grad=True)
                    for n in self.soups_adapters
                })
            if extra_weights in ("vera", "veraB"):
                out_dim = self.base_layer.weight.shape[0]
                self.soups_alphas_B = nn.ParameterDict({
                    n: nn.Parameter(torch.ones(out_dim, dtype=fp32, device=device), requires_grad=True)
                    for n in self.soups_adapters
                })
        else:
            raise ValueError(f"Unsupported extra_weights value: {extra_weights}")

        self._register_soups_parameters()

        self.softmax = nn.Softmax(dim=0)

    def _register_soups_parameters(self):
        """
        Ensure soups parameters are registered in the module's parameter dict (for state_dict/save/load).
        Register under names like 'soups_alphas_{adapter}' etc.
        """
        for dict_name in ("soups_alphas", "soups_alphas_A", "soups_alphas_B"):
            pd = getattr(self, dict_name, None)
            if isinstance(pd, nn.ParameterDict):
                for k, p in pd.items():
                    reg_name = f"{dict_name}_{k}"
                    if reg_name not in self._parameters:
                        self.register_parameter(reg_name, p)

    def _create_diagonal_matrix(self, alpha_vector: torch.Tensor) -> torch.Tensor:
        """
        Create a diagonal matrix from alpha vector for VeRA-style scaling.
        """
        return torch.diag(alpha_vector)

    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        self._check_forward_args(x, *args, **kwargs)
        result = self.base_layer(x, *args, **kwargs)
        torch_result_dtype = result.dtype

        lora_A_keys = set(self.lora_A.keys())

        if hasattr(self, "soups_alphas") and self.extra_weights in ("one", "veraA", "veraB"):
            wts_before_softmax_fp32 = torch.cat([p.to(torch.float32) for p in self.soups_alphas.values()], dim=0)

            if self.extra_weights == "one":
                wts_after_softmax_fp32 = torch.softmax(wts_before_softmax_fp32, dim=0)
            else:
                wts_after_softmax_fp32 = wts_before_softmax_fp32
        elif hasattr(self, "soups_alphas") and self.extra_weights == "all":
            wts_all_fp32 = [p.to(torch.float32) for p in self.soups_alphas.values()]
        else:
            wts_after_softmax_fp32 = None
            wts_all_fp32 = None

        for i, active_adapter in enumerate(self.soups_adapters):
            if active_adapter not in lora_A_keys:
                continue

            lora_A = self.lora_A[active_adapter]
            lora_B = self.lora_B[active_adapter]
            dropout = self.lora_dropout[active_adapter]
            scaling = self.scaling[active_adapter]

            x_cast = self._cast_input_dtype(x, lora_A.weight.dtype)

            if self.merge_type == "cat":
                if self.extra_weights == "one":
                    scalar_fp32 = wts_after_softmax_fp32[i]
                    a_out = lora_A(dropout(x_cast))
                    scalar_cast = scalar_fp32.to(a_out.dtype)
                    b_out = lora_B(a_out)
                    result = result + b_out * scalar_cast * scaling
                elif self.extra_weights == "all":
                    mat_fp32 = wts_all_fp32[i]
                    a_out = lora_A(dropout(x_cast))
                    mat_cast = mat_fp32.to(a_out.dtype)
                    a_out_scaled = a_out * mat_cast
                    b_out = lora_B(a_out_scaled)
                    result = result + b_out * scaling
                elif self.extra_weights in ("vera", "veraA", "veraB"):
                    a_out = lora_A(dropout(x_cast))

                    # Apply VeRA-style diagonal scaling to A output if needed
                    if self.extra_weights in ("vera", "veraA"):
                        alpha_A_vec = self.soups_alphas_A[active_adapter].to(a_out.dtype)
                        # Apply diagonal scaling: a_out @ diag(alpha_A)
                        # For efficiency, we can do element-wise multiplication since diag(v) @ x = v * x
                        a_out_scaled = a_out * alpha_A_vec.unsqueeze(0)
                    else:
                        a_out_scaled = a_out

                    b_out = lora_B(a_out_scaled)

                    # Apply VeRA-style diagonal scaling to B output if needed
                    if self.extra_weights in ("vera", "veraB"):
                        alpha_B_vec = self.soups_alphas_B[active_adapter].to(b_out.dtype)
                        # Apply diagonal scaling: diag(alpha_B) @ b_out
                        # For efficiency, we can do element-wise multiplication
                        b_out_scaled = b_out * alpha_B_vec.unsqueeze(0)
                    else:
                        b_out_scaled = b_out

                    result = result + b_out_scaled * scaling
                else:
                    raise ValueError(f"Unsupported extra_weights for cat merge: {self.extra_weights}")

            elif self.merge_type == "linear":
                if self.extra_weights in ("vera", "veraA", "veraB"):
                    raise ValueError(f"VeRA variants not supported for linear merge type: {self.extra_weights}")

                if i == 0:
                    lora_A_sums = torch.zeros_like(lora_A.weight)
                    lora_B_sums = torch.zeros_like(lora_B.weight)

                if self.extra_weights == "one":
                    alpha = self.soups_alphas[active_adapter].to(lora_A_sums.dtype)
                    lora_A_sums = lora_A_sums + lora_A.weight * alpha
                    lora_B_sums = lora_B_sums + lora_B.weight * alpha
                    result = result + torch.nn.functional.linear(
                        torch.nn.functional.linear(dropout(x_cast), lora_A_sums),
                        lora_B_sums
                    )
                elif self.extra_weights == "all":
                    mat_fp32 = self.soups_alphas[active_adapter].to(lora_A_sums.dtype)
                    lora_A_sums = lora_A_sums + mat_fp32 @ lora_A.weight
                    lora_B_sums = lora_B_sums + lora_B.weight
                    result = result + torch.nn.functional.linear(
                        torch.nn.functional.linear(dropout(x_cast), lora_A_sums),
                        lora_B_sums
                    )
                else:
                    raise ValueError(f"Unsupported extra_weights for linear merge: {self.extra_weights}")
            else:
                raise ValueError(f"Unsupported merge type: {self.merge_type}")

        result = result.to(torch_result_dtype)
        return result

    def apply_weights_to(self, adapter_names: Iterable[str], target_name: str):
        """
        Synthesize a target adapter's A/B weights from soups parameters and existing adapters.
        This writes new Parameter objects into self.lora_A[target_name] / self.lora_B[target_name].
        The soups parameters are converted to lora weight dtype before multiplication to avoid precision loss.
        For VeRA variants, properly constructs diagonal matrices from alpha vectors.
        """
        for adapter in self.soups_adapters:
            if adapter not in adapter_names:
                continue
            if adapter not in self.lora_A or adapter not in self.lora_B:
                continue

            src_A = self.lora_A[adapter]
            src_B = self.lora_B[adapter]

            if target_name not in self.lora_A:
                self.lora_A[target_name] = type(src_A)(src_A.in_features, src_A.out_features).to(src_A.weight.device)
            if target_name not in self.lora_B:
                self.lora_B[target_name] = type(src_B)(src_B.in_features, src_B.out_features).to(src_B.weight.device)

            tgt_A_dtype = src_A.weight.dtype
            tgt_B_dtype = src_B.weight.dtype

            if self.merge_type == "cat":
                if self.extra_weights == "one":
                    scalar = self.soups_alphas[adapter].to(tgt_A_dtype)
                    new_A = (src_A.weight * scalar).clone().detach()
                    new_B = src_B.weight.clone().detach()
                    self.lora_A[target_name].weight = nn.Parameter(new_A)
                    self.lora_B[target_name].weight = nn.Parameter(new_B)
                elif self.extra_weights == "all":
                    mat = self.soups_alphas[adapter].to(tgt_A_dtype)
                    new_A = (mat @ src_A.weight).clone().detach()
                    new_B = src_B.weight.clone().detach()
                    self.lora_A[target_name].weight = nn.Parameter(new_A)
                    self.lora_B[target_name].weight = nn.Parameter(new_B)
                elif self.extra_weights in ("vera", "veraA", "veraB"):
                    new_A = src_A.weight.clone().detach()
                    new_B = src_B.weight.clone().detach()

                    if self.extra_weights in ("vera", "veraA"):
                        # Create diagonal matrix from alpha_A vector and apply to A weights
                        alpha_A_vec = self.soups_alphas_A[adapter].to(tgt_A_dtype)
                        diag_A = self._create_diagonal_matrix(alpha_A_vec)
                        new_A = (diag_A @ src_A.weight).clone().detach()

                    if self.extra_weights in ("vera", "veraB"):
                        # Create diagonal matrix from alpha_B vector and apply to B weights
                        alpha_B_vec = self.soups_alphas_B[adapter].to(tgt_B_dtype)
                        diag_B = self._create_diagonal_matrix(alpha_B_vec)
                        new_B = (diag_B @ src_B.weight).clone().detach()

                    self.lora_A[target_name].weight = nn.Parameter(new_A)
                    self.lora_B[target_name].weight = nn.Parameter(new_B)
                else:
                    raise ValueError(f"Unsupported extra_weights in apply_weights_to: {self.extra_weights}")

            elif self.merge_type == "linear":
                if self.extra_weights in ("vera", "veraA", "veraB"):
                    raise ValueError(f"VeRA variants not supported for linear merge type: {self.extra_weights}")

                if self.extra_weights == "one":
                    scalar = self.soups_alphas[adapter].to(tgt_A_dtype)
                    self.lora_A[target_name].weight = nn.Parameter((src_A.weight * scalar).clone().detach())
                    self.lora_B[target_name].weight = nn.Parameter((src_B.weight * scalar).clone().detach())
                elif self.extra_weights == "all":
                    raise ValueError("extra_weights='all' with linear merge is not supported in apply_weights_to.")
                else:
                    raise ValueError(f"Unsupported extra_weights in linear merge apply: {self.extra_weights}")
            else:
                raise ValueError(f"Unsupported merge type in apply_weights_to: {self.merge_type}")

    def _cast_input_dtype(self, x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """
        Cast the forward input to the dtype expected by LoRA weight tensors.
        This avoids doing matmuls with mismatched dtypes.
        """
        if x.dtype == dtype:
            return x
        return x.to(dtype=dtype)

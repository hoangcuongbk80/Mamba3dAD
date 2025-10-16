"""
Backbone utilities: PointNetEncoder and PointMAEWrapper.

- PointNetEncoder
    Small, efficient PointNet-style encoder for a patch (K points -> fixed-length token).
    Accepts input shaped (B, M, K, C) or (M, K, C) or (K, C) and returns (B, M, D) or (M, D).

- PointMAEWrapper
    Generic wrapper around a pretrained transformer/MAE-style model.
    Designed to be robust: it tries several strategies to extract intermediate layer outputs
    (common APIs: `model.blocks` ModuleList, `model.encoder` / `model.transformer`, or
    `model.get_intermediate_layers` return signatures). If none are available it will
    fallback to returning the final output (projected if proj_dim is set).

Notes
-----
- This file does not download pretrained weights. Pass a model instance to PointMAEWrapper.
- The wrapper supports freezing the backbone.
"""

from typing import List, Optional, Sequence, Tuple, Callable, Dict, Any
import contextlib

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------
# PointNetEncoder
# ---------------------------
class PointNetEncoder(nn.Module):
    """
    Patch-level PointNet encoder.

    Parameters
    ----------
    in_ch : int
        Input channel dimension per point (usually 3: x,y,z; can include extra channels).
    out_dim : int
        Output token dimension per patch.
    per_point_mlp : Sequence[int]
        Hidden sizes for per-point MLP applied to each point before max-pooling.
    global_mlp : Sequence[int]
        Hidden sizes for MLP after max-pooling (applied per-patch).
    use_bn : bool
        Use BatchNorm1d after linear layers where sensible.
    activation : Callable
        Activation function (default: nn.ReLU()).
    """
    def __init__(
        self,
        in_ch: int = 3,
        out_dim: int = 768,
        per_point_mlp: Sequence[int] = (64, 128),
        global_mlp: Sequence[int] = (256,),
        use_bn: bool = True,
        activation: Callable[..., nn.Module] = nn.ReLU,
    ):
        super().__init__()
        self.in_ch = in_ch
        self.out_dim = out_dim
        self.use_bn = use_bn
        self.activation = activation

        # per-point MLP: applied to each point independently
        pp_layers = []
        last = in_ch
        for h in per_point_mlp:
            pp_layers.append(nn.Linear(last, h))
            if use_bn:
                pp_layers.append(nn.BatchNorm1d(h))
            pp_layers.append(activation())
            last = h
        self.per_point_mlp = nn.Sequential(*pp_layers) if len(pp_layers) > 0 else nn.Identity()

        # global/pool MLP
        gl_layers = []
        last_g = last
        for h in global_mlp:
            gl_layers.append(nn.Linear(last_g, h))
            if use_bn:
                gl_layers.append(nn.BatchNorm1d(h))
            gl_layers.append(activation())
            last_g = h

        # final projection to out_dim
        gl_layers.append(nn.Linear(last_g, out_dim))
        self.global_mlp = nn.Sequential(*gl_layers)

    def forward(self, patch_points: torch.Tensor) -> torch.Tensor:
        """
        Forward.

        Inputs
        ------
        patch_points : Tensor
            shape can be:
              - (B, M, K, C)
              - (M, K, C)         (interpreted as B=1)
              - (K, C)            (single patch -> returns (1,1,D) or (D,) depending on input)
        Returns
        -------
        tokens : Tensor
            - If input had batch dim B: (B, M, out_dim)
            - If input had no batch but had M patches: (M, out_dim)
            - If input was single patch (K,C): (out_dim,)
        """
        x = patch_points
        original_ndim = x.ndim

        # normalize inputs to (B, M, K, C)
        if x.ndim == 2:
            # (K, C) -> (1, 1, K, C)
            x = x.unsqueeze(0).unsqueeze(0)
        elif x.ndim == 3:
            # (M, K, C) -> (1, M, K, C)
            x = x.unsqueeze(0)

        # now x is (B, M, K, C)
        B, M, K, C = x.shape
        assert C >= self.in_ch, f"Expected at least {self.in_ch} channels, got {C}"

        # keep only first in_ch channels
        x_pts = x[..., :self.in_ch]  # (B, M, K, in_ch)

        # reshape to (B*M, K, in_ch) to process per-point MLP
        x_flat = x_pts.reshape(B * M, K, self.in_ch)  # (B*M, K, in_ch)

        # per-point MLP expects shape (B*M*K, in_ch) for BatchNorm1d compatibility
        if isinstance(self.per_point_mlp, nn.Sequential) and len(self.per_point_mlp) > 0:
            # apply pointwise linear layers manually to keep BN semantics correct
            # We'll flatten points dimension into batch for BN: (B*M*K, in_ch)
            x_pw = x_flat.reshape(-1, self.in_ch)
            # apply per-point sequential (which contains Linear, BN, ACT layers)
            x_pw = self.per_point_mlp(x_pw)  # (B*M*K, last_h)
            # reshape back to (B*M, K, last_h)
            last_h = x_pw.shape[-1]
            x_pw = x_pw.reshape(B * M, K, last_h)
        else:
            x_pw = x_flat  # identity

        # max-pool across K -> (B*M, last_h)
        x_pool, _ = x_pw.max(dim=1)  # (B*M, last_h)

        # apply global MLP (BatchNorm1d expects (B*M, feat))
        tokens = self.global_mlp(x_pool)  # (B*M, out_dim)

        # reshape back to (B, M, out_dim)
        tokens = tokens.reshape(B, M, self.out_dim)

        # adapt output shape to input style
        if original_ndim == 2:
            return tokens.squeeze(0).squeeze(0)  # (out_dim,)
        if original_ndim == 3:
            return tokens.squeeze(0)  # (M, out_dim)
        return tokens  # (B, M, out_dim)


# ---------------------------
# PointMAEWrapper
# ---------------------------
class PointMAEWrapper(nn.Module):
    """
    Wrapper for a transformer/MAE-like model that produces per-patch tokens.

    Parameters
    ----------
    model : nn.Module
        The pretrained MAE/transformer model. The wrapper does not assume a concrete API but
        tries the following strategies (in order) to capture intermediate layer outputs:
          1) model.get_intermediate_layers(x, n)   (some timm/vit-like wrappers)
          2) model(x) returning a dict with 'hidden_states' or 'intermediate' keys
          3) instrumenting model.blocks (ModuleList) via forward hooks if available
          4) fallback: run model(x) and project final output
    layers_to_extract : List[int]
        Indices of layers to extract (0-based). If None, returns final output only.
    freeze : bool
        If True, set backbone parameters to requires_grad = False.
    proj_dim : Optional[int]
        If provided, each extracted layer is projected to proj_dim via a small Linear.
    """
    def __init__(
        self,
        model: nn.Module,
        layers_to_extract: Optional[Sequence[int]] = None,
        freeze: bool = True,
        proj_dim: Optional[int] = None,
    ):
        super().__init__()
        self.model = model
        self.layers_to_extract = list(layers_to_extract) if layers_to_extract is not None else None
        self.proj_dim = proj_dim

        # small projector per-extracted-layer (created lazily when we know dims)
        self._projectors: nn.ModuleList = nn.ModuleList()  # len matches layers_to_extract or 1 for fallback

        if freeze:
            self.freeze_backbone()

        # We'll decide extraction strategy when first run (since we may need to register hooks)
        self._initialized = False
        self._hook_handles = []  # to store registered hooks
        self._extraction_strategy = None  # one of 'get_intermediate', 'dict', 'hooks', 'fallback'

    def freeze_backbone(self):
        for p in self.model.parameters():
            p.requires_grad = False

    def unfreeze_backbone(self):
        for p in self.model.parameters():
            p.requires_grad = True

    def _find_block_container(self) -> Optional[Tuple[str, nn.Module]]:
        """
        Try to locate a ModuleList of transformer blocks inside the model.
        Returns (attr_name, module) or None.
        """
        candidates = ['blocks', 'encoder', 'transformer', 'transformer_encoder', 'layers']
        for name in candidates:
            if hasattr(self.model, name):
                mod = getattr(self.model, name)
                # ModuleList or Sequential or nn.Module with children
                if isinstance(mod, (nn.ModuleList, nn.Sequential)):
                    return name, mod
                # For some models 'encoder' is a Module that contains 'layers' inside
                if isinstance(mod, nn.Module):
                    # try to find submodule 'layers' or 'blocks'
                    for subname in ('layers', 'blocks'):
                        if hasattr(mod, subname):
                            sub = getattr(mod, subname)
                            if isinstance(sub, (nn.ModuleList, nn.Sequential)):
                                return f"{name}.{subname}", sub
        return None

    def _register_hooks(self, layers_to_capture: Sequence[int]):
        """
        Register forward hooks on the block container's children at indices specified.
        Captured activations are written to self._hook_activations (list).
        """
        found = self._find_block_container()
        if found is None:
            return False
        attr_name, container = found
        # sanitize layer indices
        max_idx = len(container) - 1
        indices = [min(max(int(i), 0), max_idx) for i in layers_to_capture]

        self._hook_activations = [None] * len(indices)

        def make_hook(i_local, idx_global):
            def hook(module, input, output):
                # output is often (B, N, C) tokens after the block
                self._hook_activations[i_local] = output
            return hook

        # register hooks
        self._hook_handles = []
        for i_local, idx_global in enumerate(indices):
            module = container[idx_global]
            handle = module.register_forward_hook(make_hook(i_local, idx_global))
            self._hook_handles.append(handle)

        self._extraction_strategy = 'hooks'
        return True

    def _clear_hooks(self):
        for h in self._hook_handles:
            try:
                h.remove()
            except Exception:
                pass
        self._hook_handles = []
        self._hook_activations = []

    def _attempt_get_intermediate(self, x: torch.Tensor) -> Optional[List[torch.Tensor]]:
        """
        If model implements get_intermediate_layers(x, n), call it.
        Returns list of tensors or None.
        """
        if hasattr(self.model, 'get_intermediate_layers'):
            try:
                # try to request number of layers equal to max requested + 1
                if self.layers_to_extract is None:
                    # ask for last layer only
                    res = self.model.get_intermediate_layers(x, 1)
                    return res if isinstance(res, (list, tuple)) else None
                else:
                    n = max(self.layers_to_extract) + 1
                    res = self.model.get_intermediate_layers(x, n)
                    # Expect a list of layer outputs length n; pick layers_to_extract
                    if isinstance(res, (list, tuple)):
                        selected = [res[i] for i in self.layers_to_extract]
                        return selected
            except Exception:
                return None
        return None

    def _attempt_dict_output(self, out: Any) -> Optional[List[torch.Tensor]]:
        """
        If model(x) returned a dict with compatible keys, extract hidden states.
        """
        if isinstance(out, dict):
            for key in ('hidden_states', 'intermediate', 'features'):
                if key in out:
                    hs = out[key]
                    if isinstance(hs, (list, tuple)):
                        if self.layers_to_extract is None:
                            return [hs[-1]]
                        else:
                            return [hs[i] for i in self.layers_to_extract]
        return None

    def _prepare_projectors(self, sample_outputs: List[torch.Tensor]):
        """Create Linear projectors to proj_dim for each sample output if needed."""
        self._projectors = nn.ModuleList()
        for t in sample_outputs:
            # t shape typically (B, N, C) or (B, N, C_out). We'll project component dim C.
            C = t.shape[-1]
            if self.proj_dim is not None:
                self._projectors.append(nn.Linear(C, self.proj_dim))
            else:
                # identity mapping via nn.Identity to keep modulelist consistent
                self._projectors.append(nn.Identity())

    @contextlib.contextmanager
    def _temp_unfreeze_hooks(self):
        """
        Temporary unfreeze model parameters when registering hooks can be sensitive to training/eval modes.
        """
        # no-op placeholder, but keep for API symmetry
        yield

    def forward(self, patch_tokens: torch.Tensor) -> List[torch.Tensor]:
        """
        Forward through backbone and return list of extracted layer token tensors.

        Input
        -----
        patch_tokens: Tensor
            shape (B, M, D_in) or (M, D_in) or (D_in,) depending on user pipeline.
            Typically B is present.

        Returns
        -------
        outputs: List[Tensor]
            Each Tensor shape (B, M, C_out) where C_out is proj_dim if provided else original dim.
            If layers_to_extract is None: returns list with single element (final output).
        """
        x = patch_tokens
        # ensure batch dim
        unsqueezed = False
        if x.ndim == 2:
            # (M, D) -> (1, M, D)
            x = x.unsqueeze(0)
            unsqueezed = True
        elif x.ndim == 1:
            x = x.unsqueeze(0).unsqueeze(0)
            unsqueezed = True

        B, M, D_in = x.shape

        # Strategy initialization on first forward
        if not self._initialized:
            # 1) try get_intermediate_layers API by a dry-run
            try:
                res = self._attempt_get_intermediate(x)
                if res is not None:
                    # res might be list of tensors
                    selected = res
                    # prepare projectors
                    self._prepare_projectors(selected)
                    self._extraction_strategy = 'get_intermediate'
                    self._initialized = True
                else:
                    # 2) attempt to instrument hooks if layer container exists
                    if self.layers_to_extract is not None:
                        ok = self._register_hooks(self.layers_to_extract)
                        if ok:
                            # We'll rely on hooks and create projectors after first real forward
                            self._initialized = True
                        else:
                            # fallback: use model forward and look for dict/hiddens
                            self._extraction_strategy = 'fallback'
                            # run one forward to inspect outputs
                            out = self.model(x)
                            dict_try = self._attempt_dict_output(out)
                            if dict_try is not None:
                                self._prepare_projectors(dict_try)
                                self._extraction_strategy = 'dict'
                            else:
                                # fallback: out is tensor final. We'll project final.
                                if isinstance(out, torch.Tensor):
                                    self._prepare_projectors([out])
                                else:
                                    # can't reason about output - we'll handle at next forward
                                    self._prepare_projectors([torch.zeros((B, M, D_in), device=x.device)])
                            self._initialized = True
            except Exception:
                # any failure -> fallback
                self._extraction_strategy = 'fallback'
                self._prepare_projectors([torch.zeros((B, M, D_in), device=x.device)])
                self._initialized = True

        # Now run according to chosen strategy
        outputs: List[torch.Tensor] = []

        if self._extraction_strategy == 'get_intermediate':
            # call model.get_intermediate_layers and select layers
            if self.layers_to_extract is None:
                res = self.model.get_intermediate_layers(x, 1)
                # ensure list
                res = list(res) if not isinstance(res, list) else res
                final = res[-1]
                outputs = [self._projectors[0](final)]
            else:
                n = max(self.layers_to_extract) + 1
                res = self.model.get_intermediate_layers(x, n)
                res = list(res)
                selected = [res[i] for i in self.layers_to_extract]
                outputs = [self._projectors[i](selected[i]) for i in range(len(selected))]

        elif self._extraction_strategy == 'hooks':
            # clear previous activations
            self._hook_activations = [None] * len(self._hook_activations)
            # run forward - hooks will populate activations
            _ = self.model(x)
            # collect and project
            # if activations are e.g., (B, N+1, C) including cls token, we keep the patch tokens as-is
            activs = self._hook_activations
            # if we haven't prepared projectors yet (first time), set them now
            if len(self._projectors) == 0 or isinstance(self._projectors, nn.ModuleList) and len(self._projectors) != len(activs):
                # create projectors matching detected channels
                self._prepare_projectors([a for a in activs if a is not None])
            for i, a in enumerate(activs):
                if a is None:
                    raise RuntimeError(f"Hook activation {i} was not populated. Check model structure and registered indices.")
                outputs.append(self._projectors[i](a))

        elif self._extraction_strategy == 'dict':
            out = self.model(x)
            hs = out.get('hidden_states') or out.get('intermediate') or out.get('features')
            if not isinstance(hs, (list, tuple)):
                hs = [hs]
            if self.layers_to_extract is None:
                t = hs[-1]
                outputs = [self._projectors[0](t)]
            else:
                selected = [hs[i] for i in self.layers_to_extract]
                outputs = [self._projectors[i](selected[i]) for i in range(len(selected))]

        else:  # fallback
            out = self.model(x)
            if isinstance(out, dict):
                dict_try = self._attempt_dict_output(out)
                if dict_try is not None:
                    # project accordingly
                    if self.layers_to_extract is None:
                        outputs = [self._projectors[0](dict_try[-1])]
                    else:
                        selected = [dict_try[i] for i in range(len(self.layers_to_extract))]
                        outputs = [self._projectors[i](selected[i]) for i in range(len(selected))]
                else:
                    # try to find tensor in dict values
                    for v in out.values():
                        if isinstance(v, torch.Tensor):
                            tensor_out = v
                            break
                    else:
                        raise RuntimeError("PointMAEWrapper: model returned dict w/o tensor outputs we can use.")
                    outputs = [self._projectors[0](tensor_out)]
            elif isinstance(out, torch.Tensor):
                outputs = [self._projectors[0](out)]
            else:
                raise RuntimeError("PointMAEWrapper: unsupported model output type in fallback.")

        # Ensure outputs are tensors of shape (B, M, C). Some backbones include class token at position 0.
        # If necessary, try to detect class token: many ViT return (B, N, C) where N = M+1 (cls + patches).
        sanitized_outputs = []
        for t in outputs:
            if t.ndim == 3:
                B_t, N_t, C_t = t.shape
                if N_t == M + 1:
                    # assume cls token at 0; drop it
                    t = t[:, 1:, :].contiguous()
                elif N_t == M:
                    pass
                else:
                    # If shapes mismatch we try to reshape if possible
                    if B_t == B and (N_t % M == 0):
                        # e.g., output tokens were flattened blocks; try to reshape (B, M, -1)
                        factor = N_t // M
                        t = t.reshape(B_t, M, -1)
                    else:
                        # leave as-is and let user handle mismatch; but raise warning
                        # to avoid noisy logging here simply continue
                        pass
            elif t.ndim == 2:
                # (B, C) -> replicate across M
                t = t.unsqueeze(1).expand(-1, M, -1)
            else:
                raise RuntimeError(f"Unsupported extracted tensor shape: {t.shape}")
            sanitized_outputs.append(t)

        # If input was originally without batch we should unsqueeze/return accordingly
        if unsqueezed:
            # remove batch dim from outputs: (1, M, C) -> (M, C) or (C,) when appropriate
            final = []
            for t in sanitized_outputs:
                t0 = t.squeeze(0)
                final.append(t0)
            return final

        return sanitized_outputs


# ---------------------------
# Minimal smoke tests
# ---------------------------
if __name__ == "__main__":
    # Quick unit test for PointNetEncoder
    def _test_pointnet_encoder():
        B, M, K, C = 2, 8, 32, 3
        x = torch.rand(B, M, K, C)
        enc = PointNetEncoder(in_ch=3, out_dim=128, per_point_mlp=(32, 64), global_mlp=(128,))
        y = enc(x)
        assert y.shape == (B, M, 128)
        print("PointNetEncoder test passed:", y.shape)

    # Minimal dummy transformer for PointMAEWrapper testing
    class DummyBlock(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.lin = nn.Linear(dim, dim)
            self.act = nn.GELU()
        def forward(self, x):
            return self.act(self.lin(x))

    class DummyTransformer(nn.Module):
        def __init__(self, num_blocks=6, dim=64):
            super().__init__()
            self.blocks = nn.ModuleList([DummyBlock(dim) for _ in range(num_blocks)])
        def forward(self, x):
            # x: (B, M, D)
            hs = []
            out = x
            for b in self.blocks:
                out = b(out)
                hs.append(out)
            # simulate dict output with hidden_states
            return {'hidden_states': hs, 'last_hidden_state': out}

        def get_intermediate_layers(self, x, n):
            # return first n hidden layers
            out = x
            hs = []
            for i, b in enumerate(self.blocks):
                out = b(out)
                hs.append(out)
                if len(hs) >= n:
                    break
            return hs

    def _test_pointmae_wrapper():
        B, M, D = 2, 16, 64
        x = torch.rand(B, M, D)
        dummy = DummyTransformer(num_blocks=6, dim=D)
        wrapper = PointMAEWrapper(dummy, layers_to_extract=[1, 3, 5], freeze=False, proj_dim=32)
        outs = wrapper(x)  # list of tensors
        assert isinstance(outs, list) and len(outs) == 3
        for t in outs:
            assert t.shape[0] == B and t.shape[1] == M and t.shape[2] == 32
        print("PointMAEWrapper test passed:", [t.shape for t in outs])

    _test_pointnet_encoder()
    _test_pointmae_wrapper()
```

"""SCFC dictionary projection: normalized signature columns, FISTA L1 fit.

Dictionary columns are organized per adapted module and are never mixed across
modules.  Each column is the signature of a unit rank-1 atom ``u v^T``.  Columns
are L2-normalized for fitting and the reconstruction scale is saved separately,
so a physical coefficient is ``c_j = C'_j / ||psi_j||``.

FISTA solves ``1/2 ||Psi c - phi||^2 + eta ||c||_1`` with a coefficient-relative
stopping rule ``||c_{k+1} - c_k|| / max(1, ||c_k||) <= 1e-8``; the objective
change is not used as the stopping criterion.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch


def soft_threshold(x: torch.Tensor, threshold: float) -> torch.Tensor:
    return torch.sign(x) * torch.clamp(x.abs() - threshold, min=0.0)


@dataclass
class FISTAResult:
    coefficients: torch.Tensor
    objective: float
    iterations: int
    converged: bool
    relative_change: float


def fista_lasso(
    phi_target: torch.Tensor,
    dictionary: torch.Tensor,
    eta: float,
    max_iter: int = 5000,
    tol: float = 1e-8,
) -> FISTAResult:
    """Solve 1/2 ||D c - y||^2 + eta ||c||_1 with coefficient-relative stopping."""
    y = phi_target.float().flatten()
    D = dictionary.float()
    if D.ndim != 2 or D.shape[0] != y.numel():
        raise ValueError("dictionary must have shape [features, atoms]")
    if D.shape[1] == 0:
        return FISTAResult(torch.empty(0), float(0.5 * y.dot(y)), 0, True, 0.0)
    lipschitz = float(torch.linalg.norm(D, 2).item() ** 2)
    lipschitz = max(lipschitz, 1e-12)
    c = torch.zeros(D.shape[1], dtype=torch.float32)
    z = c.clone()
    momentum = 1.0
    rel = float("inf")
    iteration = 0
    for iteration in range(1, max_iter + 1):
        prev = c.clone()
        grad = D.T @ (D @ z - y)
        c = soft_threshold(z - grad / lipschitz, float(eta) / lipschitz)
        new_momentum = (1.0 + (1.0 + 4.0 * momentum * momentum) ** 0.5) / 2.0
        z = c + ((momentum - 1.0) / new_momentum) * (c - prev)
        momentum = new_momentum
        rel = float((c - prev).norm() / max(1.0, float(c.norm())))
        if rel <= tol:
            break
    residual = D @ c - y
    objective = float(0.5 * residual.dot(residual) + float(eta) * c.abs().sum())
    return FISTAResult(c, objective, iteration, rel <= tol, rel)


def fista_lasso_gram(
    phi_target: torch.Tensor,
    dictionary: torch.Tensor,
    eta: float,
    max_iter: int = 5000,
    tol: float = 1e-8,
) -> FISTAResult:
    """Gram-matrix FISTA; identical objective and coefficient-relative stopping."""
    y = phi_target.float().flatten()
    D = dictionary.float()
    if D.ndim != 2 or D.shape[0] != y.numel():
        raise ValueError("dictionary must have shape [features, atoms]")
    if D.shape[1] == 0:
        return FISTAResult(torch.empty(0), float(0.5 * y.dot(y)), 0, True, 0.0)
    gram = D.T @ D
    b = D.T @ y
    y_norm_sq = float(y.dot(y))
    eigenvalues = torch.linalg.eigvalsh(gram.double()).float()
    lipschitz = max(float(eigenvalues.max().item()), 1e-12)
    c = torch.zeros(D.shape[1], dtype=torch.float32)
    z = c.clone()
    momentum = 1.0
    rel = float("inf")
    iteration = 0
    for iteration in range(1, max_iter + 1):
        prev = c.clone()
        gradient = gram @ z - b
        c = soft_threshold(z - gradient / lipschitz, float(eta) / lipschitz)
        new_momentum = (1.0 + (1.0 + 4.0 * momentum * momentum) ** 0.5) / 2.0
        z = c + ((momentum - 1.0) / new_momentum) * (c - prev)
        momentum = new_momentum
        rel = float((c - prev).norm() / max(1.0, float(c.norm())))
        if rel <= tol:
            break
    objective = 0.5 * float(c @ gram @ c - 2.0 * (c @ b) + y_norm_sq) + float(eta) * float(c.abs().sum())
    return FISTAResult(c, objective, iteration, rel <= tol, rel)


def project_eta_grid(
    phi_target: torch.Tensor,
    dictionary: torch.Tensor,
    etas: Sequence[float] = (1e-6, 1e-5, 1e-4, 1e-3),
    **kwargs: Any,
) -> dict[float, FISTAResult]:
    return {float(eta): fista_lasso(phi_target, dictionary, float(eta), **kwargs) for eta in etas}


@dataclass
class DictionaryAtom:
    atom_id: str
    module_key: str
    layer: int
    u: torch.Tensor
    v: torch.Tensor
    signature: np.ndarray  # signature of the unit atom, float32 [65536]
    origin: str = "first_scene_svd"

    @property
    def weight_delta(self) -> torch.Tensor:
        return torch.outer(self.u.float(), self.v.float())

    @property
    def signature_norm(self) -> float:
        return float(np.linalg.norm(self.signature))


class ModuleDictionary:
    """Atoms for exactly one adapted module."""

    def __init__(self, module_key: str, atoms: Sequence[DictionaryAtom] | None = None) -> None:
        self.module_key = module_key
        self.atoms: list[DictionaryAtom] = list(atoms or [])
        scaled = []
        scales = []
        for atom in self.atoms:
            norm = atom.signature_norm
            if norm <= 1e-20:
                raise ValueError(f"dictionary atom {atom.atom_id} has zero signature")
            scaled.append(atom.signature.astype(np.float32) / norm)
            scales.append(norm)
        self._scaled = np.stack(scaled, axis=1) if scaled else np.zeros((65536, 0), dtype=np.float32)
        self.scales = np.asarray(scales, dtype=np.float32)

    def add_atom(self, atom: DictionaryAtom) -> None:
        self.atoms.append(atom)
        norm = atom.signature_norm
        if norm <= 1e-20:
            raise ValueError("cannot add zero-signature atom")
        column = (atom.signature.astype(np.float32) / norm).reshape(-1, 1)
        self._scaled = np.concatenate([self._scaled, column], axis=1)
        self.scales = np.concatenate([self.scales, np.asarray([norm], dtype=np.float32)])

    @property
    def psi(self) -> np.ndarray:
        return self._scaled

    @property
    def psi_tensor(self) -> torch.Tensor:
        return torch.from_numpy(self._scaled)

    def fit(self, phi: np.ndarray, eta: float, *, max_iter: int = 5000, tol: float = 1e-8) -> dict[str, Any]:
        if not self.atoms:
            zero = torch.zeros(0)
            return {
                "coefficients": zero,
                "normalized_coefficients": zero,
                "iterations": 0,
                "converged": True,
                "relative_change": 0.0,
                "objective": float(0.5 * np.dot(phi, phi)),
                "nnz": 0,
            }
        result = fista_lasso_gram(
            torch.from_numpy(np.asarray(phi, dtype=np.float32)),
            self.psi_tensor,
            eta,
            max_iter=max_iter,
            tol=tol,
        )
        scales = torch.from_numpy(self.scales.copy())
        physical = result.coefficients / scales
        return {
            "coefficients": physical,
            "normalized_coefficients": result.coefficients,
            "iterations": result.iterations,
            "converged": result.converged,
            "relative_change": result.relative_change,
            "objective": result.objective,
            "nnz": int((physical.abs() > 1e-12).sum().item()),
        }

    def coverage(self, phi: np.ndarray, normalized_coefficients: np.ndarray | torch.Tensor) -> float:
        target = np.asarray(phi, dtype=np.float32)
        denominator = float(np.dot(target, target))
        if denominator <= 1e-20:
            return 1.0
        c = np.asarray(
            normalized_coefficients.detach().cpu().numpy()
            if isinstance(normalized_coefficients, torch.Tensor)
            else normalized_coefficients,
            dtype=np.float32,
        )
        residual = self._scaled @ c - target
        return 1.0 - float(np.dot(residual, residual)) / denominator

    def parameter_lstsq(self, delta: torch.Tensor) -> tuple[torch.Tensor, float]:
        """Parameter-space least squares ``min_C ||T - D C||_F / ||T||_F``."""
        if not self.atoms:
            return torch.zeros(0), 1.0
        design = np.stack(
            [atom.weight_delta.detach().cpu().numpy().reshape(-1) for atom in self.atoms], axis=1
        ).astype(np.float64)
        target = delta.detach().float().cpu().numpy().reshape(-1).astype(np.float64)
        coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
        residual = design @ coefficients - target
        norm = float(np.linalg.norm(target))
        return torch.from_numpy(coefficients.astype(np.float32)), float(np.linalg.norm(residual) / max(norm, 1e-20))


@dataclass
class SCFCDictionary:
    modules: dict[str, ModuleDictionary] = field(default_factory=dict)
    version: str = "D0"
    history: list[dict[str, Any]] = field(default_factory=list)

    def module(self, module_key: str) -> ModuleDictionary:
        return self.modules[module_key]

    def atom_count(self) -> int:
        return sum(len(module.atoms) for module in self.modules.values())

    def signature_columns(self, module_key: str) -> np.ndarray:
        return self.modules[module_key].psi

    def fit_eta(
        self,
        phi_by_module: Mapping[str, np.ndarray],
        eta: float,
        *,
        max_iter: int = 5000,
        tol: float = 1e-8,
    ) -> dict[str, Any]:
        results = {
            key: module.fit(phi_by_module[key], eta, max_iter=max_iter, tol=tol)
            for key, module in self.modules.items()
        }
        return {
            "eta": float(eta),
            "modules": results,
            "coefficient_count": sum(result["nnz"] for result in results.values()),
            "iterations_max": max((result["iterations"] for result in results.values()), default=0),
            "converged_all": all(result["converged"] for result in results.values()),
            "objective_sum": sum(result["objective"] for result in results.values()),
        }

    def fit_eta_grid(
        self,
        phi_by_module: Mapping[str, np.ndarray],
        etas: Sequence[float] = (1e-6, 1e-5, 1e-4, 1e-3),
        *,
        max_iter: int = 5000,
        tol: float = 1e-8,
    ) -> dict[float, dict[str, Any]]:
        return {
            float(eta): self.fit_eta(phi_by_module, float(eta), max_iter=max_iter, tol=tol)
            for eta in etas
        }

    def coverage(self, phi_by_module: Mapping[str, np.ndarray], fit: Mapping[str, Any]) -> dict[str, float]:
        return {
            key: module.coverage(phi_by_module[key], fit["modules"][key]["normalized_coefficients"])
            for key, module in self.modules.items()
        }

    def deployment_bytes(self) -> int:
        total = 0
        for module in self.modules.values():
            for atom in module.atoms:
                total += 4 * (atom.u.numel() + atom.v.numel())
        return total


def coefficients_to_vectors(
    fit: Mapping[str, Any], dictionary: SCFCDictionary
) -> dict[str, torch.Tensor]:
    return {key: fit["modules"][key]["coefficients"] for key in dictionary.modules}


def coefficient_nnz(fit: Mapping[str, Any]) -> int:
    return sum(int((result["coefficients"].abs() > 1e-12).sum().item()) for result in fit["modules"].values())


def parameter_projection_error(
    dictionary: SCFCDictionary, deltas: Mapping[str, torch.Tensor]
) -> dict[str, float]:
    return {
        key: dictionary.module(key).parameter_lstsq(deltas[key])[1]
        for key in dictionary.modules
    }


def rebuild_coverage(
    dictionary: SCFCDictionary,
    phi_by_module: Mapping[str, np.ndarray],
    normalized: Mapping[str, torch.Tensor],
) -> dict[str, float]:
    return {
        key: dictionary.module(key).coverage(phi_by_module[key], normalized[key])
        for key in dictionary.modules
    }

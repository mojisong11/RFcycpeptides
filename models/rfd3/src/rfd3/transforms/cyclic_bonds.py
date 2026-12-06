"""Restore explicit polymer-polymer cyclization bonds at token level.

AtomWorks' AF3 bond featurizer intentionally removes polymer-polymer bonds.  That
is correct for ordinary backbone bonds, but also removes head-to-tail and
side-chain isopeptide ring closures read from PDB ``CONECT`` records.  The
transforms in this module run immediately after ``AddAF3TokenBondFeatures`` and
put only the requested ring closures back into ``feats["token_bonds"]``.
"""

from collections.abc import Iterable
from itertools import pairwise
from typing import ClassVar

import numpy as np
import torch
from atomworks.constants import STANDARD_AA
from atomworks.ml.transforms._checks import check_contains_keys
from atomworks.ml.transforms.base import Transform

from models.rfd3.src.rfd3.transforms.disulfide import (
    _current_token_index_map,
    _find_atom_index_in_token,
    _residue_key_for_seq_pos,
)

_STANDARD_AA = set(STANDARD_AA)
_MISSING_ATOM_NAMES = {"", ".", "?"}


def _copy_token_bonds(data):
    token_bonds = data["feats"]["token_bonds"]
    if isinstance(token_bonds, torch.Tensor):
        updated = token_bonds.clone()
    else:
        updated = np.asarray(token_bonds).copy()
    if updated.ndim != 2 or updated.shape[0] != updated.shape[1]:
        raise ValueError(f"token_bonds must be square, got shape {updated.shape}")
    return updated


def _atom_name(atom_array, atom_idx: int) -> str:
    """Return the pre-padding atom name when available."""
    categories = atom_array.get_annotation_categories()
    for annotation in ("orig_atom_name", "gt_atom_name", "atom_name"):
        if annotation not in categories:
            continue
        name = str(atom_array.get_annotation(annotation)[atom_idx]).strip()
        if name not in _MISSING_ATOM_NAMES:
            return name
    return ""


def _atom_to_token_map(token_starts: np.ndarray, n_atoms: int) -> np.ndarray:
    atom_to_token = np.empty(n_atoms, dtype=np.int64)
    for token_idx, (start, stop) in enumerate(pairwise(token_starts)):
        atom_to_token[int(start) : int(stop)] = token_idx
    return atom_to_token


def _iter_atom_bonds(atom_array) -> Iterable[tuple[int, int]]:
    if atom_array.bonds is None:
        return
    for atom_i, atom_j, _bond_type in atom_array.bonds.as_array():
        yield int(atom_i), int(atom_j)


def _canonical_token_pair(token_i: int, token_j: int) -> tuple[int, int]:
    return (min(token_i, token_j), max(token_i, token_j))


def _set_symmetric_token_bond(token_bonds, token_i: int, token_j: int) -> None:
    if token_i >= token_bonds.shape[0] or token_j >= token_bonds.shape[0]:
        raise ValueError(
            f"Token pair {(token_i, token_j)} exceeds token_bonds shape "
            f"{token_bonds.shape}"
        )
    token_bonds[token_i, token_j] = True
    token_bonds[token_j, token_i] = True


def _normalize_seq_pairs(raw_pairs) -> list[tuple[int, int]]:
    pairs = []
    for pair in raw_pairs or []:
        if isinstance(pair, dict):
            left = pair.get("left_pos", pair.get("lys_pos", pair.get("first_pos")))
            right = pair.get("right_pos", pair.get("acid_pos", pair.get("last_pos")))
            if left is None or right is None:
                raise ValueError(
                    f"Bond pair dictionary lacks endpoint positions: {pair}"
                )
        else:
            if len(pair) != 2:
                raise ValueError(f"Bond pair must contain two positions: {pair}")
            left, right = pair
        pairs.append((int(left), int(right)))
    return pairs


def _token_res_name(atom_array, token_starts, token_idx: int) -> str:
    return str(atom_array.res_name[int(token_starts[token_idx])])


class AddHeadToTailTokenBondFeats(Transform):
    """Restore explicit head-to-tail peptide bonds in ``token_bonds``.

    Training structures are detected from actual atom bonds between the first
    backbone ``N`` and last backbone ``C`` of a polymer chain.  Explicit design
    specifications may instead provide ``extra_info.head_to_tail_pairs`` as
    1-based design-sequence positions.  The existing
    ``extra_info.use_cyclic_pos_matrix`` flag is also supported and resolves to
    the first and last entries in ``design_seq_pos_to_residue_key``.
    """

    requires_previous_transforms: ClassVar[list[str]] = ["AddAF3TokenBondFeatures"]

    def check_input(self, data):
        check_contains_keys(data, ["atom_array", "feats"])
        if "token_bonds" not in data["feats"]:
            raise ValueError(
                "token_bonds must exist before adding head-to-tail token bonds"
            )

    @staticmethod
    def _is_terminal_closure(atom_array, atom_i: int, atom_j: int) -> bool:
        name_i = _atom_name(atom_array, atom_i)
        name_j = _atom_name(atom_array, atom_j)
        if {name_i, name_j} != {"N", "C"}:
            return False
        if atom_array.chain_id[atom_i] != atom_array.chain_id[atom_j]:
            return False
        if atom_array.res_id[atom_i] == atom_array.res_id[atom_j]:
            return False
        if (
            str(atom_array.res_name[atom_i]) not in _STANDARD_AA
            or str(atom_array.res_name[atom_j]) not in _STANDARD_AA
        ):
            return False

        categories = atom_array.get_annotation_categories()
        if "within_poly_res_idx" in categories:
            delta = abs(
                int(atom_array.within_poly_res_idx[atom_i])
                - int(atom_array.within_poly_res_idx[atom_j])
            )
            return delta > 1

        # PDB residue numbering may be non-contiguous.  Requiring both endpoints
        # of the current chain still excludes ordinary sequential peptide bonds.
        chain = atom_array.chain_id[atom_i]
        chain_mask = (atom_array.chain_id == chain) & np.isin(
            atom_array.res_name, list(_STANDARD_AA)
        )
        residue_ids = atom_array.res_id[chain_mask]
        endpoints = {int(np.min(residue_ids)), int(np.max(residue_ids))}
        return {
            int(atom_array.res_id[atom_i]),
            int(atom_array.res_id[atom_j]),
        } == endpoints

    def forward(self, data):
        atom_array = data["atom_array"]
        updated = _copy_token_bonds(data)
        token_map, token_starts = _current_token_index_map(atom_array)
        atom_to_token = _atom_to_token_map(token_starts, len(atom_array))

        # Values are ordered as (terminal C, terminal N), irrespective of the
        # order used in the source BondList.  The ordering lets the loss build
        # the peptide-bond geometry C_alpha-C-N-C_alpha consistently.
        token_pairs: dict[tuple[int, int], tuple[int, int] | None] = {}
        for atom_i, atom_j in _iter_atom_bonds(atom_array):
            if not self._is_terminal_closure(atom_array, atom_i, atom_j):
                continue
            token_i = int(atom_to_token[atom_i])
            token_j = int(atom_to_token[atom_j])
            if _atom_name(atom_array, atom_i) == "C":
                c_atom, n_atom = atom_i, atom_j
            else:
                c_atom, n_atom = atom_j, atom_i
            token_pairs[_canonical_token_pair(token_i, token_j)] = (c_atom, n_atom)

        extra = data.setdefault("extra_info", {})
        residue_keys = extra.get("design_seq_pos_to_residue_key", {})
        explicit_pairs = _normalize_seq_pairs(extra.get("head_to_tail_pairs", []))
        if (
            not explicit_pairs
            and extra.get("use_cyclic_pos_matrix", False)
            and residue_keys
        ):
            sequence_positions = sorted(int(pos) for pos in residue_keys)
            if len(sequence_positions) >= 2:
                explicit_pairs = [(sequence_positions[0], sequence_positions[-1])]

        kept_explicit_pairs = []
        for left_pos, right_pos in explicit_pairs:
            left_key = _residue_key_for_seq_pos(residue_keys, left_pos)
            right_key = _residue_key_for_seq_pos(residue_keys, right_pos)
            if left_key not in token_map or right_key not in token_map:
                # A crop may remove an endpoint from the current view.
                continue
            token_i = token_map[left_key]
            token_j = token_map[right_key]
            atom_i = _find_atom_index_in_token(
                atom_array, token_starts, token_i, "N", res_name="ALA"
            )
            atom_j = _find_atom_index_in_token(
                atom_array, token_starts, token_j, "C", res_name="ALA"
            )
            token_pairs[_canonical_token_pair(token_i, token_j)] = (
                (atom_j, atom_i) if atom_i is not None and atom_j is not None else None
            )
            kept_explicit_pairs.append((left_pos, right_pos))

        atom_pairs = []
        atom_quads = []
        for (token_i, token_j), atom_pair in sorted(token_pairs.items()):
            _set_symmetric_token_bond(updated, token_i, token_j)
            if atom_pair is not None:
                atom_pairs.append(atom_pair)
                c_atom, n_atom = atom_pair
                c_token = int(atom_to_token[c_atom])
                n_token = int(atom_to_token[n_atom])
                c_ca = _find_atom_index_in_token(
                    atom_array, token_starts, c_token, "CA"
                )
                n_ca = _find_atom_index_in_token(
                    atom_array, token_starts, n_token, "CA"
                )
                if c_ca is not None and n_ca is not None:
                    atom_quads.append((c_ca, c_atom, n_atom, n_ca))

        data["feats"]["token_bonds"] = updated
        extra["head_to_tail_pairs"] = kept_explicit_pairs
        extra["head_to_tail_token_pairs"] = sorted(token_pairs)
        extra["head_to_tail_atom_index_pairs"] = atom_pairs
        extra["head_to_tail_atom_index_quads"] = atom_quads
        return data


class AddIsopeptideTokenBondFeats(Transform):
    """Restore explicit Lys-Asp/Glu side-chain amide bonds in ``token_bonds``.

    Actual ``LYS NZ``--``ASP CG`` and ``LYS NZ``--``GLU CD`` atom bonds are
    recognized.  For design specifications, ``extra_info.isopeptide_pairs`` may
    contain ``(lys_position, acid_position)`` pairs using the same 1-based
    positions as ``design_seq_pos_to_residue_key``.
    """

    requires_previous_transforms: ClassVar[list[str]] = ["AddAF3TokenBondFeatures"]

    def check_input(self, data):
        check_contains_keys(data, ["atom_array", "feats"])
        if "token_bonds" not in data["feats"]:
            raise ValueError(
                "token_bonds must exist before adding isopeptide token bonds"
            )

    @staticmethod
    def _is_isopeptide_bond(atom_array, atom_i: int, atom_j: int) -> bool:
        if atom_array.chain_id[atom_i] != atom_array.chain_id[atom_j]:
            return False
        endpoint_i = (str(atom_array.res_name[atom_i]), _atom_name(atom_array, atom_i))
        endpoint_j = (str(atom_array.res_name[atom_j]), _atom_name(atom_array, atom_j))
        endpoints = {endpoint_i, endpoint_j}
        return endpoints in (
            {("LYS", "NZ"), ("ASP", "CG")},
            {("LYS", "NZ"), ("GLU", "CD")},
        )

    def forward(self, data):
        atom_array = data["atom_array"]
        updated = _copy_token_bonds(data)
        token_map, token_starts = _current_token_index_map(atom_array)
        atom_to_token = _atom_to_token_map(token_starts, len(atom_array))

        # Values contain (bond atom pair, Lys token, acidic token, acidic AA).
        # The atom pair itself is always ordered NZ--C(acid).
        token_pairs: dict[
            tuple[int, int], tuple[tuple[int, int], int, int, str] | None
        ] = {}
        for atom_i, atom_j in _iter_atom_bonds(atom_array):
            if not self._is_isopeptide_bond(atom_array, atom_i, atom_j):
                continue
            token_i = int(atom_to_token[atom_i])
            token_j = int(atom_to_token[atom_j])
            endpoint_i = (
                str(atom_array.res_name[atom_i]),
                _atom_name(atom_array, atom_i),
            )
            if endpoint_i == ("LYS", "NZ"):
                lys_atom, acid_atom = atom_i, atom_j
                lys_token, acid_token = token_i, token_j
            else:
                lys_atom, acid_atom = atom_j, atom_i
                lys_token, acid_token = token_j, token_i
            acid_res_name = str(atom_array.res_name[acid_atom])
            token_pairs[_canonical_token_pair(token_i, token_j)] = (
                (lys_atom, acid_atom),
                lys_token,
                acid_token,
                acid_res_name,
            )

        extra = data.setdefault("extra_info", {})
        residue_keys = extra.get("design_seq_pos_to_residue_key", {})
        explicit_pairs = _normalize_seq_pairs(extra.get("isopeptide_pairs", []))
        kept_explicit_pairs = []
        for left_pos, right_pos in explicit_pairs:
            left_key = _residue_key_for_seq_pos(residue_keys, left_pos)
            right_key = _residue_key_for_seq_pos(residue_keys, right_pos)
            if left_key not in token_map or right_key not in token_map:
                continue
            token_i = token_map[left_key]
            token_j = token_map[right_key]
            left_res_name = _token_res_name(atom_array, token_starts, token_i)
            right_res_name = _token_res_name(atom_array, token_starts, token_j)
            if left_res_name == "LYS" and right_res_name in {"ASP", "GLU"}:
                lys_token, acid_token, acid_res_name = (
                    token_i,
                    token_j,
                    right_res_name,
                )
            elif right_res_name == "LYS" and left_res_name in {"ASP", "GLU"}:
                lys_token, acid_token, acid_res_name = (
                    token_j,
                    token_i,
                    left_res_name,
                )
            else:
                # The pair is explicit conditioning even if sequence masking has
                # hidden the endpoint identities; retain its token-level bond.
                lys_token, acid_token, acid_res_name = token_i, token_j, "ASP"

            lys_nz = _find_atom_index_in_token(
                atom_array, token_starts, lys_token, "NZ", res_name="LYS"
            )
            acid_atom_name = "CG" if acid_res_name == "ASP" else "CD"
            acid_carbon = _find_atom_index_in_token(
                atom_array,
                token_starts,
                acid_token,
                acid_atom_name,
                res_name=acid_res_name,
            )
            token_pairs[_canonical_token_pair(token_i, token_j)] = (
                ((lys_nz, acid_carbon), lys_token, acid_token, acid_res_name)
                if lys_nz is not None and acid_carbon is not None
                else None
            )
            kept_explicit_pairs.append((left_pos, right_pos))

        atom_pairs = []
        atom_quads = []
        for (token_i, token_j), bond_info in sorted(token_pairs.items()):
            _set_symmetric_token_bond(updated, token_i, token_j)
            if bond_info is not None:
                atom_pair, lys_token, acid_token, acid_res_name = bond_info
                atom_pairs.append(atom_pair)
                lys_ce = _find_atom_index_in_token(
                    atom_array, token_starts, lys_token, "CE", res_name="LYS"
                )
                acid_neighbor_name = "CB" if acid_res_name == "ASP" else "CG"
                acid_neighbor = _find_atom_index_in_token(
                    atom_array,
                    token_starts,
                    acid_token,
                    acid_neighbor_name,
                    res_name=acid_res_name,
                )
                if lys_ce is not None and acid_neighbor is not None:
                    atom_quads.append(
                        (lys_ce, atom_pair[0], atom_pair[1], acid_neighbor)
                    )

        data["feats"]["token_bonds"] = updated
        extra["isopeptide_pairs"] = kept_explicit_pairs
        extra["isopeptide_token_pairs"] = sorted(token_pairs)
        extra["isopeptide_atom_index_pairs"] = atom_pairs
        extra["isopeptide_atom_index_quads"] = atom_quads
        return data

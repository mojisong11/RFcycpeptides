import numpy as np
import torch
from atomworks.ml.transforms._checks import check_contains_keys
from atomworks.ml.transforms.base import Transform
from atomworks.ml.utils.token import get_token_starts

from models.rfd3.src.rfd3.constants import ATOM14_ATOM_NAMES, association_schemes_stripped


def _current_token_index_map(atom_array):
    token_starts = get_token_starts(atom_array, add_exclusive_stop=True)
    mapping = {}
    for token_idx, start in enumerate(token_starts[:-1]):
        atom = atom_array[start]
        mapping[(atom.chain_id, int(atom.res_id), atom.ins_code)] = token_idx
    return mapping, token_starts


def _find_atom_index_in_token(atom_array, token_starts, token_idx, atom_name, res_name="CYS"):
    start = int(token_starts[token_idx])
    end = int(token_starts[token_idx + 1])
    token = atom_array[start:end]
    non_virtual = np.ones(len(token), dtype=bool)
    if "element" in token.get_annotation_categories():
        non_virtual = token.element != "VX"

    for annotation in ["orig_atom_name", "gt_atom_name", "atom_name"]:
        if annotation not in token.get_annotation_categories():
            continue
        names = token.get_annotation(annotation)
        matches = np.where((names == atom_name) & non_virtual)[0]
        if len(matches) == 1:
            return start + int(matches[0])

    scheme = association_schemes_stripped["dense"].get(res_name)
    if scheme is None or atom_name not in scheme:
        return None
    slot_idx = scheme.index(atom_name)
    slot_name = ATOM14_ATOM_NAMES[slot_idx]
    matches = np.where(token.atom_name == slot_name)[0]
    if len(matches) == 1:
        return start + int(matches[0])
    return None


def _residue_key_for_seq_pos(residue_keys, seq_pos):
    key_dict = residue_keys.get(int(seq_pos), residue_keys.get(str(seq_pos)))
    if key_dict is None:
        return None
    return (
        key_dict["chain_id"],
        int(key_dict["res_id"]),
        key_dict["ins_code"],
    )


class AddDisulfideTokenBondFeats(Transform):
    """Inject explicit disulfide token-token bonds into precomputed token_bonds."""

    requires_previous_transforms = ["AddAF3TokenBondFeatures"]

    def check_input(self, data):
        check_contains_keys(data, ["feats", "extra_info"])
        if "token_bonds" not in data["feats"]:
            raise ValueError("token_bonds must exist before adding disulfide token bonds")

    def forward(self, data):
        residue_keys = data.get("extra_info", {}).get("design_seq_pos_to_residue_key", {})
        disulfide_pairs = data.get("extra_info", {}).get("disulfide_pairs", [])
        if not disulfide_pairs or not residue_keys:
            return data

        token_bonds = data["feats"]["token_bonds"]
        if isinstance(token_bonds, torch.Tensor):
            updated = token_bonds.clone()
        else:
            updated = np.asarray(token_bonds).copy()

        token_map, token_starts = _current_token_index_map(data["atom_array"])
        n_tokens = updated.shape[0]
        current_pairs = []
        current_atom_pairs = []
        current_atom_quads = []
        current_atom_angle_triples = []
        current_atom_chi1_quads = []
        current_atom_chi2_quads = []
        kept_disulfide_pairs = []

        for left_pos, right_pos in disulfide_pairs:
            left_key = _residue_key_for_seq_pos(residue_keys, left_pos)
            right_key = _residue_key_for_seq_pos(residue_keys, right_pos)
            if left_key is None or right_key is None:
                continue
            if left_key not in token_map or right_key not in token_map:
                # Spatial cropping can remove one or both disulfide residues from the
                # current view, in which case we simply drop that bond for this sample.
                continue
            token_i = token_map[left_key]
            token_j = token_map[right_key]
            if token_i >= n_tokens or token_j >= n_tokens:
                raise ValueError(
                    f"Disulfide token pair {(token_i, token_j)} exceeds token_bonds shape {updated.shape}"
                )
            left_sg = _find_atom_index_in_token(
                data["atom_array"], token_starts, token_i, "SG"
            )
            right_sg = _find_atom_index_in_token(
                data["atom_array"], token_starts, token_j, "SG"
            )
            left_cb = _find_atom_index_in_token(
                data["atom_array"], token_starts, token_i, "CB"
            )
            right_cb = _find_atom_index_in_token(
                data["atom_array"], token_starts, token_j, "CB"
            )
            left_ca = _find_atom_index_in_token(
                data["atom_array"], token_starts, token_i, "CA"
            )
            right_ca = _find_atom_index_in_token(
                data["atom_array"], token_starts, token_j, "CA"
            )
            left_n = _find_atom_index_in_token(
                data["atom_array"], token_starts, token_i, "N"
            )
            right_n = _find_atom_index_in_token(
                data["atom_array"], token_starts, token_j, "N"
            )
            if (
                left_sg is None
                or right_sg is None
                or left_cb is None
                or right_cb is None
            ):
                continue
            updated[token_i, token_j] = True
            updated[token_j, token_i] = True
            kept_disulfide_pairs.append((left_pos, right_pos))
            current_pairs.append((token_i, token_j))
            current_atom_pairs.append((left_sg, right_sg))
            current_atom_quads.append((left_cb, left_sg, right_sg, right_cb))
            # Cβ-Sγ-Sγ angle (one per side)
            current_atom_angle_triples.append((left_cb, left_sg, right_sg))
            current_atom_angle_triples.append((right_cb, right_sg, left_sg))
            # χ1 = N-Cα-Cβ-Sγ (one per side, only if N + CA exist)
            if left_n is not None and left_ca is not None:
                current_atom_chi1_quads.append((left_n, left_ca, left_cb, left_sg))
            if right_n is not None and right_ca is not None:
                current_atom_chi1_quads.append((right_n, right_ca, right_cb, right_sg))
            # χ2 = Cα-Cβ-Sγ-Sγ (one per side, only if CA exists)
            if left_ca is not None:
                current_atom_chi2_quads.append((left_ca, left_cb, left_sg, right_sg))
            if right_ca is not None:
                current_atom_chi2_quads.append((right_ca, right_cb, right_sg, left_sg))

        data["feats"]["token_bonds"] = updated
        data["extra_info"]["disulfide_pairs"] = kept_disulfide_pairs
        data["extra_info"]["disulfide_token_pairs"] = current_pairs
        data["extra_info"]["disulfide_atom_index_pairs"] = current_atom_pairs
        data["extra_info"]["disulfide_atom_index_quads"] = current_atom_quads
        data["extra_info"]["disulfide_atom_index_angle_triples"] = current_atom_angle_triples
        data["extra_info"]["disulfide_atom_index_chi1_quads"] = current_atom_chi1_quads
        data["extra_info"]["disulfide_atom_index_chi2_quads"] = current_atom_chi2_quads
        return data


class AddAAConstraintMask(Transform):
    """Build a per-token allowed-AA mask from extra_info['aa_constraints']."""

    CANONICAL_AAS = [
        "ALA",
        "ARG",
        "ASN",
        "ASP",
        "CYS",
        "GLN",
        "GLU",
        "GLY",
        "HIS",
        "ILE",
        "LEU",
        "LYS",
        "MET",
        "PHE",
        "PRO",
        "SER",
        "THR",
        "TRP",
        "TYR",
        "VAL",
    ]
    AA_TO_INDEX = {aa: i for i, aa in enumerate(CANONICAL_AAS)}

    def check_input(self, data):
        check_contains_keys(data, ["atom_array", "feats", "extra_info"])

    def forward(self, data):
        atom_array = data["atom_array"]
        token_starts = np.concatenate(
            [[0], np.where(atom_array.token_id[1:] != atom_array.token_id[:-1])[0] + 1]
        )
        token_level = atom_array[token_starts]
        n_tokens = len(token_level)
        mask = np.ones((n_tokens, len(self.CANONICAL_AAS)), dtype=np.float32)

        aa_constraints = data.get("extra_info", {}).get("aa_constraints", {})
        residue_keys = data.get("extra_info", {}).get("design_seq_pos_to_residue_key", {})
        token_map, _ = _current_token_index_map(atom_array)
        filtered_constraints = {}
        for seq_pos, allowed_aas in aa_constraints.items():
            residue_key = _residue_key_for_seq_pos(residue_keys, seq_pos)
            if residue_key is None or residue_key not in token_map:
                continue
            token_idx = token_map[residue_key]
            mask[token_idx, :] = 0.0
            for aa in allowed_aas:
                if aa not in self.AA_TO_INDEX:
                    raise ValueError(f"Unsupported amino acid constraint: {aa}")
                mask[token_idx, self.AA_TO_INDEX[aa]] = 1.0
            filtered_constraints[seq_pos] = allowed_aas

        data["feats"]["aa_constraint_mask"] = torch.from_numpy(mask)
        data["extra_info"]["aa_constraints"] = filtered_constraints
        return data

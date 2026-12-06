import json
import logging
import os
import time
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import Dict, List, Optional

import torch
import yaml
import numpy as np
from atomworks.io.utils.io_utils import to_cif_file
from biotite.structure import AtomArray, AtomArrayStack, BondList, BondType
from toolz import merge_with

from foundry.common import exists
from foundry.inference_engines.base import BaseInferenceEngine
from foundry.utils.alignment import weighted_rigid_align
from foundry.utils.ddp import RankedLogger
from models.rfd3.src.rfd3.constants import SAVED_CONDITIONING_ANNOTATIONS
from models.rfd3.src.rfd3.inference.datasets import (
    assemble_distributed_inference_loader_from_json,
)
from models.rfd3.src.rfd3.inference.input_parsing import (
    DesignInputSpecification,
    ensure_input_is_abspath,
)
from models.rfd3.src.rfd3.model.inference_sampler import SampleDiffusionConfig
from models.rfd3.src.rfd3.utils.inference import (
    ensure_inference_sampler_matches_design_spec,
)
from models.rfd3.src.rfd3.utils.io import (
    CIF_LIKE_EXTENSIONS,
    build_stack_from_atom_array_and_batched_coords,
    extract_example_id_from_path,
    find_files_with_extension,
)

logging.basicConfig(level=logging.INFO)
ranked_logger = RankedLogger(__name__, rank_zero_only=True)


def _add_explicit_disulfide_bonds(atom_array: AtomArray, metadata: dict) -> AtomArray:
    """Add SG-SG bonds requested by specification.extra.disulfide_pairs."""
    extra = metadata.get("specification", {}).get("extra", {}) if metadata else {}
    disulfide_pairs = extra.get("disulfide_pairs", [])
    residue_keys = extra.get("design_seq_pos_to_residue_key", {})
    if not disulfide_pairs or not residue_keys:
        return atom_array

    atom_array = atom_array.copy()
    existing = set()
    if atom_array.bonds is not None:
        for atom_i, atom_j, _bond_type in atom_array.bonds.as_array():
            existing.add((min(int(atom_i), int(atom_j)), max(int(atom_i), int(atom_j))))
    else:
        atom_array.bonds = BondList(atom_array.array_length())

    bonds_to_add = []
    for left_pos, right_pos in disulfide_pairs:
        left_key = residue_keys.get(str(left_pos), residue_keys.get(left_pos))
        right_key = residue_keys.get(str(right_pos), residue_keys.get(right_pos))
        if left_key is None or right_key is None:
            ranked_logger.warning(
                f"Skipping explicit disulfide bond {(left_pos, right_pos)}: missing residue mapping."
            )
            continue

        left_mask = (
            (atom_array.chain_id == left_key["chain_id"])
            & (atom_array.res_id == int(left_key["res_id"]))
            & (atom_array.ins_code == left_key.get("ins_code", ""))
            & (atom_array.atom_name == "SG")
        )
        right_mask = (
            (atom_array.chain_id == right_key["chain_id"])
            & (atom_array.res_id == int(right_key["res_id"]))
            & (atom_array.ins_code == right_key.get("ins_code", ""))
            & (atom_array.atom_name == "SG")
        )
        left_indices = left_mask.nonzero()[0]
        right_indices = right_mask.nonzero()[0]
        if len(left_indices) != 1 or len(right_indices) != 1:
            ranked_logger.warning(
                f"Skipping explicit disulfide bond {(left_pos, right_pos)}: expected one SG on each residue, "
                f"found {len(left_indices)} and {len(right_indices)}."
            )
            continue

        atom_i = int(left_indices[0])
        atom_j = int(right_indices[0])
        pair = (min(atom_i, atom_j), max(atom_i, atom_j))
        if pair in existing:
            continue
        existing.add(pair)
        bonds_to_add.append([atom_i, atom_j, int(BondType.SINGLE)])

    if bonds_to_add:
        atom_array.bonds = atom_array.bonds.merge(
            BondList(atom_array.array_length(), np.asarray(bonds_to_add, dtype=np.int64))
        )
    return atom_array


def _add_explicit_isopeptide_bonds(atom_array: AtomArray, metadata: dict) -> AtomArray:
    """Add Lys NZ--Asp/Glu side-chain carbon bonds requested by the design spec."""
    extra = metadata.get("specification", {}).get("extra", {}) if metadata else {}
    isopeptide_pairs = extra.get("isopeptide_pairs", [])
    residue_keys = extra.get("design_seq_pos_to_residue_key", {})
    if not isopeptide_pairs or not residue_keys:
        return atom_array

    atom_array = atom_array.copy()
    existing = set()
    if atom_array.bonds is not None:
        for atom_i, atom_j, _bond_type in atom_array.bonds.as_array():
            existing.add((min(int(atom_i), int(atom_j)), max(int(atom_i), int(atom_j))))
    else:
        atom_array.bonds = BondList(atom_array.array_length())

    bonds_to_add = []
    for lys_pos, acid_pos in isopeptide_pairs:
        lys_key = residue_keys.get(str(lys_pos), residue_keys.get(lys_pos))
        acid_key = residue_keys.get(str(acid_pos), residue_keys.get(acid_pos))
        if lys_key is None or acid_key is None:
            ranked_logger.warning(
                f"Skipping explicit isopeptide bond {(lys_pos, acid_pos)}: "
                "missing residue mapping."
            )
            continue

        acid_res_name = str(acid_key.get("res_name", "ASP"))
        acid_atom_name = "CD" if acid_res_name == "GLU" else "CG"
        lys_mask = (
            (atom_array.chain_id == lys_key["chain_id"])
            & (atom_array.res_id == int(lys_key["res_id"]))
            & (atom_array.ins_code == lys_key.get("ins_code", ""))
            & (atom_array.atom_name == "NZ")
        )
        acid_mask = (
            (atom_array.chain_id == acid_key["chain_id"])
            & (atom_array.res_id == int(acid_key["res_id"]))
            & (atom_array.ins_code == acid_key.get("ins_code", ""))
            & (atom_array.atom_name == acid_atom_name)
        )
        lys_indices = lys_mask.nonzero()[0]
        acid_indices = acid_mask.nonzero()[0]
        if len(lys_indices) != 1 or len(acid_indices) != 1:
            ranked_logger.warning(
                f"Skipping explicit isopeptide bond {(lys_pos, acid_pos)}: "
                f"expected one NZ and one {acid_atom_name}, found "
                f"{len(lys_indices)} and {len(acid_indices)}."
            )
            continue

        atom_i = int(lys_indices[0])
        atom_j = int(acid_indices[0])
        pair = (min(atom_i, atom_j), max(atom_i, atom_j))
        if pair in existing:
            continue
        existing.add(pair)
        bonds_to_add.append([atom_i, atom_j, int(BondType.SINGLE)])

    if bonds_to_add:
        atom_array.bonds = atom_array.bonds.merge(
            BondList(
                atom_array.array_length(), np.asarray(bonds_to_add, dtype=np.int64)
            )
        )
    return atom_array


def _add_explicit_cyclic_backbone_bond(atom_array: AtomArray, metadata: dict) -> AtomArray:
    """Add an explicit N-C bond between the first and last residue of the design chain."""
    extra = metadata.get("specification", {}).get("extra", {}) if metadata else {}
    if not extra.get("use_cyclic_pos_matrix", False) and not extra.get(
        "head_to_tail_pairs", []
    ):
        return atom_array

    design_chain_id = extra.get("design_chain_id") or extra.get("design_label_chain_id")
    if not design_chain_id:
        return atom_array

    atom_array = atom_array.copy()
    existing = set()
    if atom_array.bonds is not None:
        for atom_i, atom_j, _bond_type in atom_array.bonds.as_array():
            existing.add((min(int(atom_i), int(atom_j)), max(int(atom_i), int(atom_j))))
    else:
        atom_array.bonds = BondList(atom_array.array_length())

    chain_mask = atom_array.chain_id == design_chain_id
    if not np.any(chain_mask):
        ranked_logger.warning(
            f"Skipping cyclic backbone bond: design chain {design_chain_id} not found."
        )
        return atom_array

    chain_atoms = atom_array[chain_mask]
    residue_ids = chain_atoms.res_id
    if residue_ids.size == 0:
        return atom_array

    first_res_id = int(np.min(residue_ids))
    last_res_id = int(np.max(residue_ids))
    if first_res_id == last_res_id:
        ranked_logger.warning(
            f"Skipping cyclic backbone bond: design chain {design_chain_id} has only one residue."
        )
        return atom_array

    c_mask = (
        (atom_array.chain_id == design_chain_id)
        & (atom_array.res_id == last_res_id)
        & (atom_array.atom_name == "C")
    )
    n_mask = (
        (atom_array.chain_id == design_chain_id)
        & (atom_array.res_id == first_res_id)
        & (atom_array.atom_name == "N")
    )
    c_indices = c_mask.nonzero()[0]
    n_indices = n_mask.nonzero()[0]
    if len(c_indices) != 1 or len(n_indices) != 1:
        ranked_logger.warning(
            f"Skipping cyclic backbone bond on chain {design_chain_id}: expected one C on residue {last_res_id} "
            f"and one N on residue {first_res_id}, found {len(c_indices)} and {len(n_indices)}."
        )
        return atom_array

    atom_i = int(c_indices[0])
    atom_j = int(n_indices[0])
    pair = (min(atom_i, atom_j), max(atom_i, atom_j))
    if pair in existing:
        return atom_array

    atom_array.bonds = atom_array.bonds.merge(
        BondList(
            atom_array.array_length(),
            np.asarray([[atom_i, atom_j, int(BondType.SINGLE)]], dtype=np.int64),
        )
    )
    return atom_array


@dataclass(kw_only=True)
class RFD3InferenceConfig:
    ckpt_path: str | Path = (
        "rfd3"  # Defaults to foundry installation upon instantiation
    )
    diffusion_batch_size: int = 16

    # RFD3 specific
    skip_existing: bool = True
    json_keys_subset: Optional[List[str]] = None
    specification: Optional[dict] = field(default_factory=dict)
    inference_sampler: SampleDiffusionConfig | dict = field(default_factory=dict)

    # Saving args
    cleanup_guideposts: bool = True
    cleanup_virtual_atoms: bool = True
    read_sequence_from_sequence_head: bool = True
    output_full_json: bool = True

    # Prefix to add to all output samples
    # Default: None      -> f'{jsonfilebasename}_{jsonkey}_{batch}_{model}'
    # Otherwise: string  -> f'{string}{jsonkey}_{batch}_{model}'
    # e.g. Empty string  -> f'{jsonkey}_{batch}_{model}'
    # e.g. Chunk string  -> f'{chunkprefix_}{jsonkey}_{batch}_{model}' (pipelines usage)
    global_prefix: Optional[str] = None
    dump_prediction_metadata_json: bool = True
    output_file_type: str = "cif.gz"
    dump_trajectories: bool = False
    align_trajectory_structures: bool = False
    prevalidate_inputs: bool = True
    low_memory_mode: bool = (
        False  # False for standard mode, True for memory efficient tokenization mode
    )

    # Other:
    num_nodes: int = 1
    devices_per_node: int = 1
    verbose: bool = False
    seed: Optional[int] = None

    # For use as mapping:
    def keys(self):
        return self.__dataclass_fields__.keys()

    def __getitem__(self, key):
        return getattr(self, key)


@dataclass
class RFD3Output:
    atom_array: AtomArray
    metadata: dict
    example_id: str
    denoised_trajectory_stack: Optional[AtomArrayStack] = None
    noisy_trajectory_stack: Optional[AtomArrayStack] = None

    def dump(
        self,
        out_dir,
        verbose=True,
        output_file_type: str = "cif.gz",
        dump_metadata_json: bool = True,
    ):
        base_path = os.path.join(out_dir, self.example_id)
        base_path = Path(base_path).absolute()
        atom_array = _add_explicit_disulfide_bonds(self.atom_array, self.metadata)
        atom_array = _add_explicit_isopeptide_bonds(atom_array, self.metadata)
        atom_array = _add_explicit_cyclic_backbone_bond(atom_array, self.metadata)
        to_cif_file(
            atom_array,
            base_path,
            file_type=output_file_type,
            include_entity_poly=False,
            extra_fields=SAVED_CONDITIONING_ANNOTATIONS,
        )
        if dump_metadata_json and self.metadata:
            with open(f"{base_path}.json", "w") as f:
                json.dump(self.metadata, f, indent=4)

        # Trajectory saving
        prefix = str(base_path)[:-1].rstrip("_model_")
        suffix = str(base_path)[-1]
        if self.denoised_trajectory_stack is not None:
            to_cif_file(
                self.denoised_trajectory_stack,
                "_denoised_model_".join([prefix, suffix]),
                file_type="cif.gz",
                include_entity_poly=False,
            )

        if self.noisy_trajectory_stack is not None:
            to_cif_file(
                self.noisy_trajectory_stack,
                "_noisy_model_".join([prefix, suffix]),
                file_type="cif.gz",
                include_entity_poly=False,
            )

        if verbose:
            ranked_logger.info(f"Outputs for {self.example_id} written to {base_path}.")


class RFD3InferenceEngine(BaseInferenceEngine):
    """Inference engine for RFdiffusion3"""

    def __init__(
        self,
        *,
        # Default input handling args
        skip_existing: bool,
        json_keys_subset: None | List[str],
        prevalidate_inputs: bool,
        # Base inference engine args
        diffusion_batch_size: int,
        inference_sampler: dict,
        specification: dict | None,
        # Structure dumping arguments
        global_prefix: str | None,
        cleanup_guideposts: bool,
        cleanup_virtual_atoms: bool,
        read_sequence_from_sequence_head: bool,
        output_full_json: bool,
        dump_prediction_metadata_json: bool,
        output_file_type: str,
        dump_trajectories: bool,
        align_trajectory_structures: bool,
        low_memory_mode: bool,
        **kwargs,
    ):
        super().__init__(
            transform_overrides={
                "diffusion_batch_size": diffusion_batch_size,
                "is_inference": True,
                "return_atom_array": True,
            },
            inference_sampler_overrides={**inference_sampler},
            trainer_overrides={
                "cleanup_guideposts": cleanup_guideposts,
                "cleanup_virtual_atoms": cleanup_virtual_atoms,
                "read_sequence_from_sequence_head": read_sequence_from_sequence_head,
                "output_full_json": output_full_json,
            },
            **kwargs,
        )
        # save
        self.specification_overrides = dict(specification or {})
        self.inference_sampler_overrides = dict(inference_sampler or {})

        # Setup output directories and args
        self.global_prefix = global_prefix
        self.json_keys_subset = json_keys_subset
        self.prevalidate_inputs = prevalidate_inputs
        self.skip_existing = skip_existing

        # Saving / other args
        self.dump_prediction_metadata_json = dump_prediction_metadata_json
        self.output_file_type = output_file_type
        self.dump_trajectories = dump_trajectories
        self.align_trajectory_structures = align_trajectory_structures
        if not cleanup_guideposts:
            ranked_logger.warning(
                "Guideposts will not be cleaned up. This is intended for debugging purposes."
            )
        if not cleanup_virtual_atoms:
            ranked_logger.warning(
                "Virtual atoms will not be cleaned up. Some tools like MPNN may run, but outputs will not be like native structures."
            )

        # Check which example ids already exist in the output directory
        if low_memory_mode:
            ranked_logger.info("Low memory mode enabled.")
            # HACK: Set attribute to the diffusion module
            os.environ["RFD3_LOW_MEMORY_MODE"] = "1"

    def run(
        self,
        *,
        inputs: str | PathLike | AtomArray | DesignInputSpecification,
        n_batches: int | None = None,
        out_dir: str | PathLike | None = None,
    ):
        self._set_out_dir(out_dir)
        inputs = self._canonicalize_inputs(inputs)
        design_specifications = self._multiply_specifications(
            inputs=inputs,
            n_batches=n_batches,
        )
        if len(design_specifications) == 0:
            ranked_logger.info("No design specifications to run. Skipping.")
            return None
        ensure_inference_sampler_matches_design_spec(
            design_specifications, self.inference_sampler_overrides
        )
        # init before
        self.initialize()
        outputs = self._run_multi(design_specifications)
        return outputs

    def _set_out_dir(self, out_dir: str | PathLike | None):
        out_dir = Path(out_dir) if out_dir else None
        if out_dir:
            out_dir.mkdir(parents=True, exist_ok=True)
            ranked_logger.info(f"Outputs will be written to {out_dir.resolve()}.")
        self.out_dir = out_dir

    def _run_multi(self, specs) -> None | Dict[str, List[RFD3Output]]:
        # ==============================================================================
        # Prepare pipeline and inference loader
        # ==============================================================================
        loader = assemble_distributed_inference_loader_from_json(
            # Passed directly to ContigJSONDataset
            data=specs,
            transform=self.pipeline,
            name="inference-dataset",
            cif_parser_args=None,
            subset_to_keys=None,
            eval_every_n=1,
            # Sampler args
            world_size=self.trainer.fabric.world_size,
            rank=self.trainer.fabric.global_rank,
        )
        loader = self.trainer.fabric.setup_dataloaders(
            loader,
            use_distributed_sampler=False,
        )

        # ==============================================================================
        # Evaluate, using `validation_step`
        # ==============================================================================
        outputs = {}
        for batch_idx, batch in enumerate(loader):
            pipeline_output = batch[0]
            example_id = pipeline_output["example_id"]

            # Run model
            output_list = self._model_forward(pipeline_output)
            if self.out_dir:
                for output in output_list:
                    output.dump(
                        out_dir=self.out_dir,
                        output_file_type=self.output_file_type,
                        dump_metadata_json=self.dump_prediction_metadata_json,
                    )
            else:
                outputs[example_id] = output_list
        return outputs

    def _model_forward(self, pipeline_output) -> List[RFD3Output]:
        # Wraps around the trainer validation step to create atom arrays for saving.
        t0 = time.time()
        with torch.no_grad():
            pipeline_output = self.trainer.fabric.to_device(pipeline_output)
            output_val = self.trainer.validation_step(
                batch=pipeline_output,
                batch_idx=0,
                compute_metrics=False,
            )
        t_end = time.time()

        # Add additional information to prediction metadata
        if self.dump_trajectories:
            X_noisy_L_traj = torch.stack(
                output_val["network_output"]["X_noisy_L_traj"]
            ).transpose(0, 1)  # [D, N_steps, L, 3]
            X_denoised_L_traj = torch.stack(
                output_val["network_output"]["X_denoised_L_traj"]
            ).transpose(0, 1)  # [D, N_steps, L, 3]

        outputs = []
        for idx in range(len(output_val["predicted_atom_array_stack"])):
            if self.dump_prediction_metadata_json:
                ckpt = Path(self.ckpt_path)
                if ckpt.is_symlink():
                    ckpt = ckpt.resolve(strict=True)  # follow symlink to target
                output_val["prediction_metadata"][idx]["ckpt_path"] = str(ckpt)
                output_val["prediction_metadata"][idx]["seed"] = self.seed

            # Append to outputs
            if self.dump_trajectories:
                X_denoised_L_traj_i = _reshape_trajectory(
                    X_noisy_L_traj[idx], self.align_trajectory_structures
                )
                X_noisy_L_traj_i = _reshape_trajectory(X_denoised_L_traj[idx], False)
                denoised_trajectory_stack = (
                    build_stack_from_atom_array_and_batched_coords(
                        X_denoised_L_traj_i, pipeline_output["atom_array"]
                    )
                )
                noisy_trajectory_stack = build_stack_from_atom_array_and_batched_coords(
                    X_noisy_L_traj_i, pipeline_output["atom_array"]
                )
            else:
                denoised_trajectory_stack = None
                noisy_trajectory_stack = None

            outputs.append(
                RFD3Output(
                    example_id=f"{pipeline_output['example_id']}_model_{idx}",
                    atom_array=output_val["predicted_atom_array_stack"][idx],
                    metadata=output_val["prediction_metadata"][idx],
                    denoised_trajectory_stack=denoised_trajectory_stack,
                    noisy_trajectory_stack=noisy_trajectory_stack,
                )
            )

        ranked_logger.info(f"Finished inference batch in {t_end - t0:.2f} seconds.")
        return outputs

    ###############################################
    # Input merging
    ###############################################

    def _canonicalize_inputs(
        self, inputs
    ) -> Dict[str, dict | DesignInputSpecification]:
        is_json_like = (isinstance(inputs, (str, PathLike, Path))) or (
            isinstance(inputs, list)
            and all([isinstance(i, (str, PathLike, Path)) for i in inputs])
        )
        is_specification_like = isinstance(inputs, DesignInputSpecification) or (
            isinstance(inputs, list)
            and all([isinstance(i, DesignInputSpecification) for i in inputs])
        )
        is_atom_array_like = isinstance(inputs, (AtomArray, list)) or (
            isinstance(inputs, list) and all([isinstance(i, AtomArray) for i in inputs])
        )
        if inputs is None:
            # Create empty specification dictionary
            return {"": {**self.specification_overrides}}
        elif is_json_like:
            # List of file paths
            inputs = process_input(
                inputs,
                json_keys_subset=self.json_keys_subset,
                global_prefix=self.global_prefix,
                specification_overrides=self.specification_overrides,
                validate=self.prevalidate_inputs,
            )  # any -> Dict[Name: DesignInputSpecification]
        elif is_specification_like:
            # List of DesignInputSpecifications
            if isinstance(inputs, DesignInputSpecification):
                inputs = [inputs]
            inputs = {f"backbone_{i}": spec for i, spec in enumerate(inputs)}
        elif is_atom_array_like:
            raise NotImplementedError("AtomArray inputs not yet supported.")
        else:
            raise ValueError(
                f"Invalid input type: {type(inputs)}. Expected JSON/YAML file paths, AtomArray, or DesignInputSpecification.\nInput: {inputs}"
            )

        return inputs

    def _multiply_specifications(
        self, inputs: Dict[str, dict | DesignInputSpecification], n_batches=None
    ) -> Dict[str, dict | DesignInputSpecification]:
        # Find existing example IDS in output directory
        if exists(self.out_dir):
            existing_example_ids_ = set(
                extract_example_id_from_path(path, CIF_LIKE_EXTENSIONS)
                for path in find_files_with_extension(self.out_dir, CIF_LIKE_EXTENSIONS)
            )
            existing_example_ids = set(
                [
                    "_model_".join(eid.split("_model_")[:-1])
                    for eid in existing_example_ids_
                ]
            )
            ranked_logger.info(
                f"Found {len(existing_example_ids)} existing example IDs in the output directory ({len(existing_example_ids_)} total)."
            )

        # Based on inputs, construct the specifications to loop through
        design_specifications = {}
        for prefix, example_spec in inputs.items():
            # Record task name in the specification
            if isinstance(example_spec, DesignInputSpecification):
                example_spec.extra = example_spec.extra or {}
                example_spec.extra["task_name"] = prefix
            else:
                if "extra" not in example_spec:
                    example_spec["extra"] = {}
                example_spec["extra"]["task_name"] = prefix

            # ... Create n_batches for example
            for batch_id in range((n_batches) if exists(n_batches) else 1):
                # ... Example ID
                example_id = f"{prefix}_{batch_id}" if exists(n_batches) else prefix
                if (
                    self.skip_existing
                    and exists(self.out_dir)
                    and example_id in existing_example_ids
                ):
                    ranked_logger.info(
                        f"Skipping design specification for example {example_id} | Already exists."
                    )
                    continue
                design_specifications[example_id] = example_spec
        return design_specifications


def normalize_inputs(inputs: str | list | None) -> list[str | None]:
    """
    inputs: str | list[str] | None
        - Can be:
            - A single path to a JSON, YAML, or regular input file (cif or pdb)
            - A comma-separated string of paths (e.g. "a.json,b.json")
            - A list of file paths
            - None or an empty list, in which case a dummy input is added (used for e.g. motif-only design)
        - Returns list of paths or [None] if no inputs are provided
    """
    if inputs is None or (isinstance(inputs, list) and len(inputs) == 0):
        inputs = [None]
    elif isinstance(inputs, str):
        inputs = inputs.split(",")
    elif not isinstance(inputs, list):
        raise ValueError(
            f"Invalid input type: {type(inputs)}. Expected str, list, or None.\nInput: {inputs}"
        )
    return inputs


def process_input(
    inputs: str | list | None,
    json_keys_subset: str | list | None = None,
    global_prefix: str | None = None,
    specification_overrides: dict | None = None,
    validate: bool = True,
) -> Dict[str, dict]:
    """
    inputs: Any -> list[str | None] (see normalize_inputs)
    json_keys_subset: extract only subset of JSON keys. None will keep all keys
    prefix: If provided, prefix all example ids with said prefix

    returns: Dictionaries of specifcation args pre-batching:
        {
            'jsonfile_jsonkey1': {
                **args_from_key1
            },
            'jsonfile_jsonkey2': {
                **args_from_key2
            }
        }
    """
    specification_overrides = dict(specification_overrides or {})

    def merge_args(example_args: dict) -> dict:
        return merge_with(lambda x: x[-1], example_args, specification_overrides)

    inputs = normalize_inputs(inputs)

    # If global_prefix is not provided, then default to using the basename of the JSON or YAML file (when provided)
    if global_prefix is None:
        use_json_basename_prefix = True
    else:
        use_json_basename_prefix = False

    # ... Convert all inputs to list of inputs (e.g. if comma-separated)
    if exists(inputs) and "," in inputs:
        inputs = inputs.split(",")
    elif not exists(inputs):
        # If inputs is None or empty, we will create a dummy input
        inputs = []
    inputs = inputs if isinstance(inputs, list) else [inputs]
    if len(inputs) == 0:
        inputs = [None]

    # ... Determine prefix of sample to create
    all_specs = {}
    for input in inputs:
        if exists(input) and (input.endswith(".json") or input.endswith(".yaml")):
            # ... Load JSON or YAML file
            with open(input, "r") as f:
                data = json.load(f) if input.endswith(".json") else yaml.safe_load(f)

            # ... Apply any global args for this input file
            if "global_args" in data:
                global_args = data.pop("global_args")
                for example in data:
                    data[example].update(global_args)

            # ... Subset to keys
            if json_keys_subset is not None:
                json_keys_subset = (
                    json_keys_subset.split(",")
                    if isinstance(json_keys_subset, str)
                    else json_keys_subset
                )
                data = {
                    example: data[example]
                    for example in json_keys_subset
                    if example in data
                }

            # ... Extract each accumulated example in data.
            for example, args in data.items():
                args = ensure_input_is_abspath(args, input)
                if use_json_basename_prefix:
                    name = os.path.splitext(os.path.basename(input))[0]
                    prefix = f"{name}_{example}"
                else:
                    prefix = f"{global_prefix}{example}"
                args["extra"] = args.get("extra", {}) | {"example": example}
                all_specs[prefix] = dict(merge_args(args))

        elif exists(input):
            prefix = os.path.basename(os.path.splitext(input)[0])
            if global_prefix is not None:
                prefix = f"{global_prefix}{prefix}"
            all_specs[prefix] = dict(merge_args({"input": input}))
        else:
            all_specs["backbone"] = dict(specification_overrides)

    if validate:
        for prefix, example_spec in all_specs.items():
            ranked_logger.info(
                f"Prevalidating design specification for example: {prefix}"
            )
            DesignInputSpecification.safe_init(**example_spec)

    return all_specs


def _reshape_trajectory(traj, align_structures: bool):
    traj = [traj[i] for i in range(len(traj))]  # make list of arrays
    max_frames = 100
    if len(traj) > max_frames:
        selected_indices = torch.linspace(0, len(traj) - 1, max_frames).long().tolist()
        traj = [traj[i] for i in selected_indices]
    if align_structures:
        # ... align the trajectories on the last prediction
        for step in range(len(traj) - 1):
            traj[step] = weighted_rigid_align(
                X_L=traj[-1][None],
                X_gt_L=traj[step][None],
            ).squeeze(0)
    traj = traj[::-1]  # reverse to go from noised -> denoised

    traj = torch.stack(traj).cpu().numpy()
    return traj

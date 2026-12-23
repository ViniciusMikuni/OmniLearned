"""Sequential streamed evaluation and schema-preserving generation.

For Belle II LCA evaluation, the preprocessed HDF5 shards supply graFEI
probabilities. The NPZ fields prediction_prob and belle2_lca_prob store
float32 class probabilities for unique unordered pairs. Slice either array
with lca_pair_offsets[i:i+2]; its rows follow np.triu_indices(n, 1) over the
n real slots from particle_mask[i]. Missing predictions are NaN. Use
prediction_class_to_native to sum fine-class probabilities into native stages.
b_assignment_prob follows b_assignment_classes. B1 and B2 are interchangeable
within each event and carry no flavor information. Earlier six-class checkpoints
retain their original flavor outputs. b_assignment stores the predicted indices.
Padding has unit probability in column 1. Clipped real slots have
zero probabilities and hard value -2.
"""

import json
import zipfile
from contextlib import ExitStack
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

import h5py
import numpy as np
import torch
import torch.distributed as dist
from tqdm import tqdm

from omnilearned.checkpoint import load_weights
from omnilearned.data_spec import FeatureLayout, multiplicity_counts
from omnilearned.diffusion import estimate_max_logp, generate
from omnilearned.packing import dense_batch
from omnilearned.runtime import make_loader, make_model, seed_everything, to_device
from omnilearned.utils import ddp_setup, get_checkpoint_name


class BatchProgress(tqdm):
    """Use flushed lines for Slurm pipes, an updating bar for terminals."""

    def display(self, msg=None, pos=None):
        if self.fp.isatty():
            return super().display(msg=msg, pos=pos)
        self.fp.write((str(self) if msg is None else msg) + "\n")
        self.fp.flush()
        return True


def append(group, name, value):
    value = np.asarray(value)
    if name not in group:
        group.create_dataset(
            name,
            shape=(0, *value.shape[1:]),
            maxshape=(None, *value.shape[1:]),
            dtype=value.dtype,
            chunks=True,
        )
    data = group[name]
    start = len(data)
    data.resize(start + len(value), axis=0)
    data[start:] = value


def copy_global(source, row, target):
    """Copy an original event's global metadata without reshaping or masking."""
    if "global" in source:
        append(target, "global", source["global"][row : row + 1])
        target["global"].attrs.update(source["global"].attrs)


def copy_metadata(source, rows, target, fid, reserved, particle_width=None):
    """Copy source metadata and, for classifier exports, the original particle data.

    Event arrays follow prediction order. Non-event datasets are stored once
    per input file under metadata/<file_id>/. Existing output names are skipped.
    """

    rows = np.asarray(rows, dtype=np.int64)
    unique, inverse = np.unique(rows, return_inverse=True)
    contiguous = len(unique) == unique[-1] - unique[0] + 1
    selection = slice(int(unique[0]), int(unique[-1]) + 1) if contiguous else unique
    ordered = np.array_equal(rows, unique)
    event_count = len(source["data"])

    def copy(name, dataset):
        if (
            not isinstance(dataset, h5py.Dataset)
            or (name == "data" and particle_width is None)
            or name.split("/")[0] in reserved
        ):
            return
        if dataset.ndim and len(dataset) == event_count:
            key = name
            new = key not in target
            values = dataset[selection]
            if (
                particle_width is not None and name in {"data", "data_pid"}
                and values.ndim >= 2
                and values.shape[1] == source["data"].shape[1] < particle_width
            ):
                padded = np.zeros((len(values), particle_width, *values.shape[2:]), dtype=values.dtype)
                padded[:, :values.shape[1]] = values
                values = padded
            append(target, key, values if ordered else values[inverse])
        else:
            key = f"metadata/{fid}/{name}"
            new = key not in target
            if new:
                target.create_dataset(key, data=dataset[()])
        if new:
            target[key].attrs.update(dataset.attrs)

    source.visititems(copy)


def export_npz(source, destination):
    with zipfile.ZipFile(
        destination, "w", compression=zipfile.ZIP_STORED, allowZip64=True
    ) as archive:

        def write(name, array):
            if not isinstance(array, h5py.Dataset):
                return
            with archive.open(f"{name}.npy", "w", force_zip64=True) as target:
                if array.dtype.hasobject:
                    value = array[()]
                    if h5py.check_string_dtype(array.dtype) is not None:
                        value = np.asarray(array.asstr()[()], dtype=str)
                    np.lib.format.write_array(target, value)
                    return
                np.lib.format.write_array_header_2_0(
                    target,
                    {
                        "descr": np.lib.format.dtype_to_descr(array.dtype),
                        "fortran_order": False,
                        "shape": array.shape,
                    },
                )
                if not array.ndim:
                    target.write(np.asarray(array[()]).tobytes())
                else:
                    for start in range(0, len(array), 1024):
                        target.write(
                            np.ascontiguousarray(array[start : start + 1024]).tobytes()
                        )

        source.visititems(write)


def copied_fields(source, rows):
    return {
        k: v[rows]
        for k, v in source.items()
        if isinstance(v, h5py.Dataset) and v.ndim and len(v) == len(source["data"])
    }


def load_for_evaluation(c, device, high_level=False):
    file = Path(
        c.get("checkpoint_path")
        or Path(c["indir"] or ".") / get_checkpoint_name(c["save_tag"])
    )
    saved = torch.load(file, map_location="cpu", weights_only=False)
    architecture = [
        "size",
        "num_feat",
        "num_part",
        "num_tokens",
        "interaction",
        "local_interaction",
        "num_coord",
        "K",
        "interaction_type",
        "conditional",
        "num_cond",
        "use_pid",
        "pid_idx",
        "pid_dim",
        "use_add",
        "num_add",
        "num_classes",
        "num_gen_classes",
        "num_lca_classes",
        "lca_target",
        "qk_norm",
    ]
    model_config = dict(c)
    input_layout = {"use_pid", "pid_idx", "use_add", "num_add"}

    for key in architecture:
        if key in saved.get("config", {}):
            model_config[key] = saved["config"][key]
            if key not in input_layout or c.get("mode") == "lca":
                c[key] = saved["config"][key]

    mode = saved.get("config", {}).get("mode")
    if mode in ("pretrain", "pretrain_regression", "pretrain_decoder", "ftag"):
        model_config["mode"] = mode
    model = make_model(model_config, high_level).to(device)
    if model_config.get("mode") == "lca" and not high_level:
        state = saved.get("model") or saved.get("state_dict", saved)
        if any(k.startswith("lca_head.b_assignment.") for k in state):
            raise ValueError("Unsupported token-based B assignment checkpoint")
        if not any(k.startswith("generator.") for k in state):
            model.generator = None  # LCA-only checkpoint
        elif state["generator.out.weight"].shape[0] == 6:
            # Older LCA configs did not record the actual flavor output width.
            model.generator.out = torch.nn.Linear(
                model.generator.out.in_features, 6, device=device
            )
    use_ema = c.get("use_ema", True) and (c.get("mode") == "generator" or high_level)
    if high_level and "ema_model" in saved and use_ema:
        saved["ema"] = saved["ema_model"]
    load_weights(model, saved, ema=use_ema)
    return model.eval()


def model_inputs(batch):
    return {
        k: batch[k] for k in ("cond", "pid", "add_info") if batch.get(k) is not None
    }


def generated_fields(source, row, prediction, i, counts, width, c):
    mode = c["mode"]
    fields = copied_fields(source, slice(row, row + 1))
    if mode == "generator":
        data = np.zeros_like(fields["data"])
        layout = FeatureLayout(
            data.shape[-1],
            c["pid_idx"] % data.shape[-1] if c.get("use_pid") else None,
            c["num_add"] if c.get("use_add") else 0,
        )
        count = int(counts[i])
        positions = np.flatnonzero(fields["data"][0, :, 2] != 0)
        positions = positions if len(positions) == count else np.arange(count)
        data[0][np.ix_(positions, layout.physical)] = (
            prediction[i, :count].cpu().numpy()
        )
        for column in (
            [layout.pid_idx] if layout.pid_idx is not None else []
        ) + layout.additional:
            data[0, positions, column] = fields["data"][0, positions, column]
        fields["data"] = data
    else:
        fields["data"] = prediction[i : i + 1].cpu().numpy()

    # Preserve the latent token count; only pad source particle arrays.
    for key in ("data", "data_pid") if mode == "generator" else ("data_pid",):
        if key in fields and fields[key].ndim >= 2:
            value = fields[key]
            padded_value = np.zeros(
                (len(value), width, *value.shape[2:]), dtype=value.dtype
            )
            padded_value[:, : value.shape[1]] = value
            fields[key] = padded_value
    return fields


def encoder_cloud(decoded, logits, raw):
    """Rank decoded particles by existence logit for multiplicity-matched export."""
    _, slots, features = decoded.shape
    if (raw["lengths"] > slots).any():
        raise ValueError("Encoder has fewer reconstruction slots than input particles")
    order = logits.reshape(decoded.shape[:2]).argsort(
        dim=1, descending=True, stable=True
    )
    ordered = decoded.gather(1, order[..., None].expand(-1, -1, features))
    return ordered.float().cpu().numpy()


def encoder_cloud_fields(data, decoded, positions, width, c):
    """Write only decoded feature columns, using the original padding positions."""
    layout = FeatureLayout(
        data.shape[-1],
        c["pid_idx"] % data.shape[-1] if c.get("use_pid") else None,
        c["num_add"] if c.get("use_add") else 0,
    )
    reconstructed = np.zeros((1, width, data.shape[-1]), dtype=np.float32)
    reconstructed[0][np.ix_(positions, layout.physical)] = decoded[: len(positions)]
    return reconstructed


# One probability vector per unordered pair, ordered by the upper triangle of
# the real particle slots. Event i occupies lca_pair_offsets[i:i+2].
LCA_SCORE_FIELDS = {
    "prediction_prob", "belle2_lca_prob", "lca_pair_offsets", "prediction_class_to_native",
    "b_assignment_prob", "b_assignment", "b_assignment_classes",
}


B_ASSIGNMENT_CLASSES = {
    4: ["unrelated", "zero-pad", "B1", "B2"],
    6: ["unrelated", "zero-pad", "B+", "B-", "B0", "anti-B0"],
}


def b_assignment_scores(logits, raw, width):
    """Scatter dense predictions back to the source slots without using truth."""
    scores = logits.softmax(dim=-1, dtype=torch.float32).cpu().numpy()
    event, index = np.nonzero(np.arange(scores.shape[1]) < raw["lengths"].numpy()[:, None])
    selected = scores[event, index]
    if not np.isfinite(selected).all():
        raise ValueError("Nonfinite OmniLearned B assignment probability")
    slots = raw["positions"].numpy()
    classes = scores.shape[-1]
    if classes not in B_ASSIGNMENT_CLASSES:
        raise ValueError(f"Unsupported B assignment width: {classes}")
    probability = np.zeros((len(scores), width, classes), dtype=np.float32)
    probability[:, :, 1] = 1.0
    hard = np.ones((len(scores), width), dtype=np.int8)
    hard[event, slots] = selected.argmax(axis=-1)
    probability[event, slots] = selected
    return {"b_assignment_prob": probability, "b_assignment": hard}


def lca_batch_scores(probability, raw, rows, dataset, width, clipped, assignments=None):
    values = np.full((len(rows), width, width), -2, dtype=np.int32)
    packed = []
    for i, positions in enumerate(raw["positions"].split(raw["lengths"].tolist())):
        slots = positions.numpy()
        left, right = np.triu_indices(len(slots), 1)
        scores = probability[i, left, right]
        if not np.isfinite(scores).all():
            raise ValueError(f"Nonfinite OmniLearned LCA probability at file/row {rows[i]}")
        hard = scores.argmax(axis=-1)
        values[i, slots[left], slots[right]] = hard
        values[i, slots[right], slots[left]] = hard
        values[i, slots, slots] = -1
        if clipped:
            fid, row = rows[i]
            original = np.flatnonzero(dataset._get_file(fid)["particle_mask"][row])
            if assignments is not None and "b_assignment" in assignments:
                excluded = np.setdiff1d(original, slots, assume_unique=True)
                assignments["b_assignment"][i, excluded] = -2
                assignments["b_assignment_prob"][i, excluded] = 0
            n = len(original)
            p = np.searchsorted(original, slots)
            a, b = p[left], p[right]
            indices = a * (2*n - a - 1) // 2 + b - a - 1
            expanded = np.full((n*(n-1)//2, scores.shape[-1]), np.nan, dtype=np.float32)
            expanded[indices] = scores
            scores = expanded
        packed.append(scores)
    counts = np.asarray([len(p) for p in packed], dtype=np.int64)
    return values, np.concatenate(packed), counts


def lca_native_map(source, target, classes):
    vocab = source[target].attrs.get("id_to_native_and_species")
    if vocab is not None:
        mapping = np.array([stage for stage, name in json.loads(vocab)], dtype=np.int64)
        if mapping.shape != (classes,):
            raise ValueError(f"LCA vocabulary and model width differ in {source.filename}")
        return mapping
    if classes == 7:
        return np.arange(7, dtype=np.int64)
    if "belle2_lca" in source:
        raise ValueError(f"Missing native LCA vocabulary on {target} in {source.filename}")
    return None


def check_grafei_input(source):
    has_baseline = "belle2_lca" in source
    if has_baseline:
        events, width = source["particle_mask"].shape
        capacity = width * (width - 1) // 2
        scores = source.get("belle2_lca_prob")
        if (scores is None or scores.shape != (events, capacity, 7)
                or scores.dtype != np.dtype("<f4")):
            raise ValueError(
                f"{source.filename}: expected preprocessed belle2_lca_prob with shape "
                f"({events}, {capacity}, 7). Rebuild the split with the updated preprocess.py."
            )
    return has_baseline


def read_grafei_batch(dataset, rows, pair_counts):
    """Read just the real pair prefix from each split row in the loader's order."""
    vectors = np.empty((int(pair_counts.sum()), 7), dtype=np.float32)
    start = 0
    for fid, group in groupby(enumerate(rows), key=lambda item: item[1][0]):
        scores = dataset._get_file(fid)["belle2_lca_prob"]
        for i, (_, row) in group:
            stop = start + int(pair_counts[i])
            if stop > start:
                vectors[start:stop] = scores[row, :stop-start]
            start = stop
    return vectors


def finish_lca_scores(output, dataset, target):
    if "b_assignment_prob" in output:
        output.create_dataset(
            "b_assignment_classes",
            data=B_ASSIGNMENT_CLASSES[output["b_assignment_prob"].shape[-1]],
            dtype=h5py.string_dtype(),
        )
    total = int(output["lca_pair_offsets"][-1])
    for name in ("prediction_prob", "belle2_lca_prob"):
        if name in output and len(output[name]) != total:
            raise ValueError(f"Pair count mismatch for {name}")
    classes = output["prediction_prob"].shape[-1]
    mapping = None
    for index, fid in enumerate(np.unique(output["file_id"][:])):
        current = lca_native_map(dataset._get_file(int(fid)), target, classes)
        if index and not np.array_equal(current, mapping):
            raise ValueError("Inconsistent LCA vocabularies across input files")
        mapping = current
    if mapping is not None:
        output.create_dataset("prediction_class_to_native", data=mapping)


def run(**c):
    local, rank, size = ddp_setup()
    device = torch.device(f"cuda:{local}" if torch.cuda.is_available() else "cpu")
    seed_everything(c.get("seed", 42) + rank)
    mode, sbi = c["mode"], c.get("sbi", False)
    if mode not in (
        "classifier",
        "regression",
        "segmentation",
        "lca",
        "generator",
        "encoder",
    ):
        raise ValueError(
            "Use classifier evaluation for ftag; supported modes are "
            "classifier, regression, segmentation, lca, generator and encoder"
        )
    if sbi and mode != "generator":
        raise ValueError("SBI requires generator mode")
    model = load_for_evaluation(c, device)
    loader = make_loader(c, "test", rank, size)
    outdir = Path(c["outdir"] or ".")
    outdir.mkdir(parents=True, exist_ok=True)
    stem = f"outputs_{c['save_tag']}_{c['dataset']}_{rank}"
    sources, width = loader.dataset.file_paths, 0
    tabular = mode in ("classifier", "regression", "segmentation", "lca") or sbi
    has_grafei = None
    try:
        if mode in ("classifier", "segmentation", "lca", "generator", "encoder"):
            for path in sources:
                with h5py.File(path) as source:
                    width = max(width, source["data"].shape[1])
                    if mode == "lca":
                        baseline = check_grafei_input(source)
                        if has_grafei is not None and has_grafei != baseline:
                            raise ValueError("Inconsistent graFEI fields across evaluation shards")
                        has_grafei = baseline
        with ExitStack() as stack:
            spool = target = None
            for raw in BatchProgress(
                loader,
                total=len(loader),
                desc="Evaluating",
                unit="batch",
                disable=rank != 0,
                dynamic_ncols=True,
                miniters=1,
                mininterval=1.0,
            ):
                if tabular and spool is None:
                    temporary = stack.enter_context(TemporaryFile(dir=outdir))
                    spool = stack.enter_context(h5py.File(temporary, "w"))
                    if mode == "lca":
                        append(spool, "lca_pair_offsets", np.zeros(1, dtype=np.int64))
                batch = to_device(raw, device)
                dense = dense_batch(batch)
                kwargs = model_inputs(dense)
                results = {}
                with torch.no_grad():
                    if mode in ("classifier", "regression"):
                        body, mask = model.body(
                            dense["X"], mask=dense["mask"], return_mask=True, **kwargs
                        )
                        prediction = model.classifier(body, mask=mask)
                        if mode == "classifier":
                            if c.get("use_event_loss"):
                                results["event_prediction"] = (
                                    prediction[:, 200:].softmax(-1).cpu()
                                )
                                prediction = prediction[:, :200]
                            prediction = prediction.softmax(-1)
                    elif mode in ("segmentation", "encoder", "lca"):
                        output = model(
                            batch["X"],
                            batch["y"],
                            offsets=batch["offsets"],
                            **model_inputs(batch),
                        )
                        if mode == "lca":
                            probabilities = output["lca_logits"].softmax(dim=-1, dtype=torch.float32)
                            prediction = probabilities.cpu().numpy()
                            del probabilities
                            if "b_assignment_logits" in output:
                                results.update(b_assignment_scores(output["b_assignment_logits"], raw, width))
                        elif mode == "segmentation":
                            prediction = output["z_pred"].chunk(2, dim=-1)[0]
                        else:
                            prediction = output["latent"]
                            reconstructed = encoder_cloud(
                                output["x_hat"], output["mask_logits"], raw
                            )
                    else:
                        maximum = int(batch["stored_shape"][:, 0].max())
                        mult = dense["cond"][:, -1]
                        if "camels" in c["dataset"] or "quijote" in c["dataset"]:
                            mult = maximum * torch.ones_like(mult) / 100.0
                        counts = multiplicity_counts(mult, maximum)
                        if (counts > batch["stored_shape"][:, 0]).any():
                            raise ValueError(
                                "Multiplicity exceeds source file particle capacity"
                            )
                        if c.get("sbi"):
                            ranges = json.loads(c["scan_ranges"])
                            result = estimate_max_logp(
                                model,
                                dense["X"],
                                batch["y"].long(),
                                **kwargs,
                                multiplicity=mult,
                                dataset=c["dataset"],
                                device=device,
                                scan_ranges=ranges,
                                num_param=len(ranges),
                                nsteps=c["scan_steps"],
                                refinements=c["scan_refinements"],
                                probes=c["scan_probes"],
                                candidate_batch=c["scan_candidate_batch"],
                                seed=c["seed"],
                            )
                            prediction = result["theta"]
                        else:
                            for key in ("pid", "add_info"):
                                if key in kwargs:
                                    value = kwargs[key]
                                    pad = value.new_zeros(
                                        (len(value), maximum, *value.shape[2:])
                                    )
                                    pad[:, : value.shape[1]] = value
                                    kwargs[key] = pad
                            prediction = generate(
                                model,
                                batch["y"].long(),
                                (len(batch["y"]), maximum, c["num_feat"]),
                                **kwargs,
                                nsteps=c["nsteps"],
                                dataset=c["dataset"],
                                device=device,
                            )

                rows = list(
                    zip(raw["file_id"].tolist(), raw["row_id"].tolist(), strict=True)
                )
                if mode == "segmentation":
                    values = np.zeros(
                        (len(rows), width, prediction.shape[-1]), np.float32
                    )
                    targets = np.zeros_like(values)
                    for i, (fid, row) in enumerate(rows):
                        start, stop = raw["offsets"][i : i + 2]
                        positions = raw["positions"][start:stop].numpy()
                        values[i, positions] = (
                            prediction[i, : len(positions)].cpu().numpy()
                        )
                        targets[i, positions] = loader.dataset._get_file(fid)[
                            "data_pid"
                        ][row][positions]
                    results.update(
                        prediction=values, pid=targets, lengths=raw["lengths"]
                    )
                elif mode == "lca":
                    values, probabilities, counts = lca_batch_scores(
                        prediction, raw, rows, loader.dataset, width, c.get("clip_inputs", False), results
                    )
                    if has_grafei:
                        results["belle2_lca_prob"] = read_grafei_batch(loader.dataset, rows, counts)
                    results.update(
                        prediction=values, prediction_prob=probabilities,
                        lca_pair_offsets=spool["lca_pair_offsets"][-1] + counts.cumsum(),
                        pid=raw["y"].long(), lengths=raw["lengths"],
                    )
                elif tabular:
                    results.update(prediction=prediction.cpu(), pid=batch["y"].cpu())
                if tabular:
                    results.update(file_id=raw["file_id"], row_id=raw["row_id"])
                    for name, value in results.items():
                        append(spool, name, value)
                    # Output metadata is independent of model conditioning.
                    for fid, group in groupby(rows, key=lambda item: item[0]):
                        copy_metadata(
                            loader.dataset._get_file(fid),
                            [row for _, row in group],
                            spool,
                            fid,
                            reserved={
                                "prediction",
                                "event_prediction",
                                "pid",
                                "lengths",
                                "file_id",
                                "row_id",
                                "source",
                                "metadata",
                            } | (LCA_SCORE_FIELDS if mode == "lca" else set()),
                            particle_width=width if mode == "classifier" else None,
                        )
                    continue
                for i, (fid, row) in enumerate(rows):
                    source = loader.dataset._get_file(fid)
                    if target is None:
                        destination = (
                            outdir / f"generated_{c['save_tag']}_rank{rank}.h5"
                        )
                        target = stack.enter_context(h5py.File(destination, "w"))
                        target.attrs.update(source.attrs)
                    fields = generated_fields(
                        source,
                        row,
                        prediction,
                        i,
                        counts if mode == "generator" else None,
                        width,
                        c,
                    )
                    if mode == "encoder":
                        start, stop = raw["offsets"][i : i + 2]
                        fields["ae_reconstructed"] = encoder_cloud_fields(
                            source["data"],
                            reconstructed[i],
                            raw["positions"][start:stop].numpy(),
                            width,
                            c,
                        )
                    fields.pop("global", None)
                    fields.pop("cond", None)
                    copy_global(source, row, target)
                    fields.update(
                        source_file=np.asarray(
                            [sources[fid]], dtype=h5py.string_dtype()
                        ),
                        source_row=np.asarray([row], np.int64),
                    )
                    for name, value in fields.items():
                        append(target, name, value)
                        if name == "ae_reconstructed":
                            target[name].attrs.update(source["data"].attrs)
                        elif name in source:
                            target[name].attrs.update(source[name].attrs)
            if spool is not None and "prediction" in spool:
                if mode == "lca":
                    finish_lca_scores(spool, loader.dataset, c.get("lca_target", "lca_labels"))
                    # Publish only complete archives, preserving an earlier run if export fails.
                    with TemporaryDirectory(dir=outdir) as staging:
                        temporary_path = Path(staging) / f"{stem}.npz"
                        export_npz(spool, temporary_path)
                        temporary_path.replace(outdir / f"{stem}.npz")
                else:
                    export_npz(spool, outdir / f"{stem}.npz")
        # Keep the store-owning rank alive until every rank has saved its output.
        # Only synchronize successful runs; a barrier in finally can hide errors.
        if dist.is_initialized():
            if dist.get_backend() == "nccl":
                dist.barrier(device_ids=[local])
            else:
                dist.barrier()
        print(f"Evaluation complete: {outdir}")
    finally:
        loader.dataset.close()
        if dist.is_initialized():
            dist.destroy_process_group()

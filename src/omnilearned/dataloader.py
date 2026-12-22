"""Rank-zero preparation, memory-mapped indices and packed HDF5 batches."""

import fcntl
import itertools
import json
import os
from collections import OrderedDict
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin

import h5py
import numpy as np
import requests
import torch
import torch.distributed as dist
from torch.utils.data import BatchSampler, DataLoader, Dataset, Sampler

from omnilearned.data_spec import LABEL_OFFSETS, PRETRAIN_DATASETS, FeatureLayout

BASE_URL = "https://portal.nersc.gov/cfs/dasrepo/omnilearned/"


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.files = []

    def handle_starttag(self, tag, attrs):
        href = dict(attrs).get("href", "")
        if tag == "a" and href.endswith((".h5", ".hdf5")) and Path(href).name == href:
            self.files.append(href)


def remote_files(url):
    try:
        response = requests.get(url, timeout=30)
        if response.status_code in (404, 410):
            return None
        response.raise_for_status()
    except requests.RequestException as error:
        raise RuntimeError(
            f"Could not check remote dataset at {url}: {error}"
        ) from error
    parser = Links()
    parser.feed(response.text)
    return sorted(set(parser.files))


def download_h5_files(base_url, destination_folder, filenames=None):
    folder = Path(destination_folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name in filenames if filenames is not None else remote_files(base_url) or []:
        target = folder / name
        if target.exists():
            continue
        temporary = target.with_suffix(target.suffix + ".part")
        with requests.get(urljoin(base_url, name), stream=True, timeout=60) as response:
            response.raise_for_status()
            with temporary.open("wb") as output:
                for chunk in response.iter_content(1024 * 1024):
                    output.write(chunk)
        with h5py.File(temporary) as source:
            if "data" not in source or "pid" not in source:
                raise ValueError(f"Downloaded file {name} lacks data/pid")
        temporary.replace(target)


def get_url(dataset_name, dataset_type, base_url=BASE_URL):
    return f"{base_url.rstrip('/')}/{dataset_name}/{dataset_type}/"


def _prepare(folder, name, split, base_url, check_remote):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".file_index.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _prepare_locked(folder, name, split, base_url, check_remote)


def _prepare_locked(folder, name, split, base_url, check_remote):
    folder.mkdir(parents=True, exist_ok=True)
    local = sorted([*folder.glob("*.h5"), *folder.glob("*.hdf5")])
    url = get_url(name, split, base_url)
    if check_remote or not local:
        try:
            remote = remote_files(url)
        except RuntimeError:
            if not local:
                raise
            print(f"Remote check failed for {url}; using available local files.")
            remote = None
        if remote:
            download_h5_files(url, folder, remote)
        elif not local:
            raise FileNotFoundError(
                f"Dataset '{name}/{split}' is unavailable: no HDF5 files in {folder} and no dataset files at {url}"
            )
    files = sorted([*folder.glob("*.h5"), *folder.glob("*.hdf5")])
    manifest, index = folder / "file_manifest.json", folder / "file_index.npy"
    if index.exists():
        # The index and manifest are a snapshot. Never rewrite an existing index.
        if not manifest.exists():
            raise ValueError(
                f"{index} exists without {manifest}; restore its manifest or remove the index explicitly"
            )
        entries = json.loads(manifest.read_text())
        if not isinstance(entries, list) or not all(
            isinstance(e, dict)
            and isinstance(e.get("name"), str)
            and Path(e["name"]).name == e["name"]
            and isinstance(e.get("events"), int)
            and e["events"] >= 0
            for e in entries
        ):
            raise ValueError(f"Invalid manifest {manifest}; index was not changed")
        array = np.load(index, mmap_mode="r", allow_pickle=False)
        if (
            array.shape != (sum(e["events"] for e in entries), 2)
            or array.dtype != np.int64
        ):
            raise ValueError(
                f"Invalid index {index}; restore it or remove it explicitly"
            )
        missing = [e["name"] for e in entries if not (folder / e["name"]).is_file()]
        if missing:
            raise FileNotFoundError(f"Indexed files missing in {folder}: {missing}")
        added = sorted({f.name for f in files} - {e["name"] for e in entries})
        if added:
            print(
                f"Reusing {index}; {len(added)} new files are not indexed. Remove file_index.npy explicitly to include them.",
                flush=True,
            )
        return
    entries = []
    for file in files:
        with h5py.File(file) as source:
            if "data" not in source or "pid" not in source:
                raise ValueError(f"Missing data/pid in {file}")
            if (
                source["data"].ndim != 3
                or source["data"].shape[-1] < 3
                or len(source["pid"]) != len(source["data"])
            ):
                raise ValueError(f"Invalid particle / label dimensions in {file}")
            entries.append(
                {
                    "name": file.name,
                    "events": len(source["data"]),
                    "size": file.stat().st_size,
                    "mtime_ns": file.stat().st_mtime_ns,
                }
            )
    temporary = folder / f"file_index.{os.getpid()}.tmp.npy"
    array = np.lib.format.open_memmap(
        temporary,
        mode="w+",
        dtype=np.int64,
        shape=(sum(e["events"] for e in entries), 2),
    )
    start = 0
    for i, entry in enumerate(entries):
        stop = start + entry["events"]
        array[start:stop, 0] = i
        array[start:stop, 1] = np.arange(entry["events"])
        start = stop
    del array
    temp = manifest.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(entries, indent=2))
    temp.replace(manifest)
    temporary.replace(index)
    print(f"Created {index}: {start:,} events in {len(entries):,} files", flush=True)


def prepare_dataset(
    dataset_name, path, dataset_type="train", base_url=BASE_URL, check_remote=True
):
    error = None
    if not dist.is_initialized() or dist.get_rank() == 0:
        try:
            for name in (
                PRETRAIN_DATASETS if dataset_name == "pretrain" else [dataset_name]
            ):
                _prepare(
                    Path(path) / name / dataset_type,
                    name,
                    dataset_type,
                    base_url,
                    check_remote,
                )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
    if dist.is_initialized():
        status = [error]
        dist.broadcast_object_list(status, src=0)
        error = status[0]
    if error:
        raise RuntimeError(error)


class IndexTable:
    def __init__(self, paths):
        self.paths = list(map(str, paths))
        self.maps = [np.load(p, mmap_mode="r") for p in paths]
        self.ends = np.cumsum([len(a) for a in self.maps])
        self.file_offsets = np.cumsum(
            [0]
            + [
                len(json.loads(Path(p).with_name("file_manifest.json").read_text()))
                for p in paths[:-1]
            ]
        )

    def __len__(self):
        return int(self.ends[-1]) if len(self.ends) else 0

    def __getitem__(self, index):
        group = int(np.searchsorted(self.ends, index, side="right"))
        start = self.ends[group - 1] if group else 0
        fid, row = self.maps[group][int(index - start)]
        return int(fid + self.file_offsets[group]), int(row)

    def lookup(self, indices):
        """Resolve a batch without one searchsorted/Python call per event."""
        indices = np.asarray(indices, dtype=np.int64)
        groups = np.searchsorted(self.ends, indices, side="right")
        result = np.empty((len(indices), 2), dtype=np.int64)
        for group in np.unique(groups):
            selected = groups == group
            start = self.ends[group - 1] if group else 0
            result[selected] = self.maps[group][indices[selected] - start]
            result[selected, 0] += self.file_offsets[group]
        return result

    def __getstate__(self):
        return {"paths": self.paths}

    def __setstate__(self, state):
        self.__init__(state["paths"])


class HEPDataset(Dataset):
    def __init__(
        self,
        file_paths,
        file_indices,
        use_cond=False,
        use_pid=False,
        pid_idx=4,
        use_add=False,
        num_add=4,
        clip_inputs=False,
        mode="",
        nevts=-1,
        global_only=False,
        zero_add=False,
        max_open_files=8,
        dataset_name="",
        lca_target="lca_labels",
        num_lca_classes=7,
    ):
        self.file_paths, self.file_indices = list(map(str, file_paths)), file_indices
        self.use_cond, self.use_pid, self.use_add = use_cond, use_pid, use_add
        self.pid_idx, self.num_add = pid_idx, num_add
        self.clip_inputs, self.mode = clip_inputs, mode
        self.nevts, self.global_only, self.zero_add = nevts, global_only, zero_add
        self.max_open_files = max_open_files
        self.lca_target = lca_target
        self.num_lca_classes = num_lca_classes
        self.label_shift = LABEL_OFFSETS.get(dataset_name, 0)
        self._file_cache, self._pid = OrderedDict(), os.getpid()

    def __len__(self):
        return (
            len(self.file_indices)
            if self.nevts < 0
            else min(self.nevts, len(self.file_indices))
        )

    def close(self):
        for f in self._file_cache.values():
            f.close()
        self._file_cache.clear()

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_file_cache"] = OrderedDict()
        return state

    def _get_file(self, i):
        if self._pid != os.getpid():
            self.close()
            self._pid = os.getpid()
        if i not in self._file_cache:
            while len(self._file_cache) >= self.max_open_files:
                _, old = self._file_cache.popitem(last=False)
                old.close()
            source = h5py.File(self.file_paths[i], "r")
            if self.mode == "lca":
                try:
                    self._check_lca_source(source)
                except Exception:
                    source.close()
                    raise
            self._file_cache[i] = source
        self._file_cache.move_to_end(i)
        return self._file_cache[i]

    def _check_lca_source(self, source):
        n, width, _ = source["data"].shape
        target = source[self.lca_target]
        if (
            source["particle_mask"].shape != (n, width)
            or target.shape != (n, width, width)
            or target.dtype.kind != "i"
        ):
            raise ValueError(
                f"Expected a signed integer LCA matrix aligned with particle_mask in {source.filename}"
            )
        sides = source.get("leaf_b_side")
        if sides is not None and (sides.shape != (n, width) or sides.dtype.kind != "i"):
            raise ValueError(
                f"Expected signed integer leaf_b_side aligned with particle_mask in {source.filename}"
            )
        pdg = source.get("b_pdg_at_decay")
        if pdg is not None and (pdg.shape != (n, 2) or pdg.dtype.kind != "i"):
            raise ValueError(f"Expected signed b_pdg_at_decay of shape ({n}, 2) in {source.filename}")
        vocab = target.attrs.get("id_to_native_and_species")
        expected = len(json.loads(vocab)) if vocab is not None else None
        if self.lca_target == "lca_labels_native" and "lca_labels" in source:
            projection = source["lca_labels"].attrs.get("id_to_native_and_species")
            if projection is not None:
                expected = 1 + max(stage for stage, _ in json.loads(projection))
        if expected is not None and expected != self.num_lca_classes:
            raise ValueError(
                f"num_lca_classes={self.num_lca_classes} disagrees with {self.lca_target} vocabulary in {source.filename}"
            )

    def _batch_keys(self, source, previous):
        keys = ["pid"] + ([] if self.global_only else ["data"])
        if self.use_cond:
            keys.append("global")
        if self.mode in ("ftag", "segmentation"):
            keys.append("data_pid")
        if self.mode == "lca":
            keys.extend(("particle_mask", self.lca_target))
            if "leaf_b_side" in source:
                keys.append("leaf_b_side")
                if "b_pdg_at_decay" in source:
                    keys.append("b_pdg_at_decay")
            if previous is not None and keys != previous:
                raise ValueError("Inconsistent B truth fields across LCA files in a batch")
        return keys

    @staticmethod
    def _selected_sides(values, index):
        # Only selected particles have a target. A real -1 is unrelated, not padding.
        sides = torch.as_tensor(values)[index]
        if ((sides < -1) | (sides > 1)).any():
            raise ValueError("Expected leaf_b_side in {-1, 0, 1} for selected particles")
        return sides.to(torch.int8)

    @staticmethod
    def _b_pdg(values):
        pdg = torch.as_tensor(values)
        if ((pdg.abs() != 521) & (pdg.abs() != 511)).any():
            raise ValueError("b_pdg_at_decay must contain only +521, -521, +511 or -511")
        return pdg.int()

    def _sample(self, fid, row, arrays):
        # Match upstream: pretrain preserves global IDs; standalone subtracts.
        label = np.asarray(arrays["pid"], dtype=np.float32) - self.label_shift
        out = {
            "y": torch.as_tensor(np.asarray(label), dtype=torch.float32),
            "file_id": fid,
            "row_id": row,
        }
        if "global" in arrays:
            out["cond"] = torch.as_tensor(arrays["global"], dtype=torch.float32)
        if self.global_only:
            return out
        x = torch.as_tensor(arrays["data"], dtype=torch.float32)
        out["stored_shape"] = tuple(x.shape)
        mask = (
            torch.as_tensor(arrays["particle_mask"], dtype=torch.bool)
            if self.mode == "lca"
            else x[:, 2] != 0
        )
        if self.clip_inputs:
            mask &= (torch.hypot(x[:, 0], x[:, 1]) < 0.8) & (x[:, 2] > -0.7)
            x[:, 3] = torch.maximum(x[:, 3], x[:, 2])
        positions = mask.nonzero().flatten()
        x = x[positions]
        pid_idx = self.pid_idx % x.shape[-1] if self.use_pid else None
        layout = FeatureLayout(
            x.shape[-1], pid_idx, self.num_add if self.use_add else 0
        )
        out["X"], out["positions"] = x[:, layout.physical], positions
        if self.use_pid:
            out["pid"] = x[:, pid_idx].long()
        if self.use_add:
            out["add_info"] = x[:, layout.additional]
            if self.zero_add:
                out["add_info"] = torch.zeros_like(out["add_info"])
        if self.mode == "lca":
            labels = torch.as_tensor(arrays[self.lca_target])[
                positions[:, None], positions
            ]
            if labels.numel() and int(labels.max()) >= self.num_lca_classes:
                raise ValueError(
                    f"LCA target exceeds num_lca_classes={self.num_lca_classes} in file {fid}, row {row}"
                )
            out["lca_labels"] = labels
            if "leaf_b_side" in arrays:
                out["leaf_b_side"] = self._selected_sides(arrays["leaf_b_side"], positions)
            if "b_pdg_at_decay" in arrays:
                out["b_pdg_at_decay"] = self._b_pdg(arrays["b_pdg_at_decay"])
        if "data_pid" in arrays:
            out["data_pid"] = torch.as_tensor(
                arrays["data_pid"],
                dtype=torch.float32 if self.mode == "segmentation" else torch.long,
            )[positions]
        return out

    def __getitems__(self, indices):
        groups, result = {}, [None] * len(indices)
        for order, index in enumerate(indices):
            fid, row = self.file_indices[index]
            groups.setdefault(fid, []).append((order, row))
        keys = None
        for fid, requests_ in groups.items():
            source = self._get_file(fid)
            rows, inverse = np.unique([r for _, r in requests_], return_inverse=True)
            keys = self._batch_keys(source, keys)
            selection = (
                slice(int(rows[0]), int(rows[-1]) + 1)
                if len(rows) == rows[-1] - rows[0] + 1
                else rows
            )
            arrays = {k: source[k][selection] for k in keys}
            for (order, row), j in zip(requests_, inverse, strict=False):
                result[order] = self._sample(
                    fid, row, {k: v[j] for k, v in arrays.items()}
                )
        return result

    def _pack_arrays(self, arrays, file_ids, rows):
        """Prepare equally shaped events together, including both LCA axes."""
        labels = np.asarray(arrays["pid"], dtype=np.float32) - self.label_shift
        out = {
            "y": torch.as_tensor(labels, dtype=torch.float32),
            "file_id": torch.as_tensor(file_ids, dtype=torch.long),
            "row_id": torch.as_tensor(rows, dtype=torch.long),
            "cond": (
                torch.as_tensor(arrays["global"], dtype=torch.float32)
                if "global" in arrays else None
            ),
        }
        if self.global_only:
            return out, None
        x = torch.as_tensor(arrays["data"], dtype=torch.float32)
        batch, stored_width, features = x.shape
        mask = (
            torch.as_tensor(arrays["particle_mask"], dtype=torch.bool)
            if self.mode == "lca" else x[..., 2] != 0
        )
        if self.clip_inputs:
            mask = mask & (torch.hypot(x[..., 0], x[..., 1]) < 0.8) & (x[..., 2] > -0.7)
            x[..., 3] = torch.maximum(x[..., 3], x[..., 2])
        event, positions = mask.nonzero(as_tuple=True)
        lengths = mask.sum(1, dtype=torch.long)
        offsets = torch.cat((lengths.new_zeros(1), lengths.cumsum(0)))
        packed = x[event, positions]
        pid_idx = self.pid_idx % features if self.use_pid else None
        layout = FeatureLayout(features, pid_idx, self.num_add if self.use_add else 0)
        out.update(
            lengths=lengths,
            offsets=offsets,
            stored_shape=torch.tensor([stored_width, features]).expand(batch, 2).clone(),
            X=packed[:, layout.physical],
            positions=positions,
            pid=packed[:, pid_idx].long() if self.use_pid else None,
            add_info=packed[:, layout.additional] if self.use_add else None,
            data_pid=None,
        )
        if self.use_add and self.zero_add:
            out["add_info"].zero_()
        if "data_pid" in arrays:
            out["data_pid"] = torch.as_tensor(
                arrays["data_pid"],
                dtype=torch.float32 if self.mode == "segmentation" else torch.long,
            )[event, positions]
        if self.mode == "lca":
            source = torch.as_tensor(arrays[self.lca_target])
            width = max(1, int(lengths.max()))
            column = torch.arange(len(event)) - offsets[event]
            if "leaf_b_side" in arrays:
                sides = self._selected_sides(arrays["leaf_b_side"], (event, positions))
                out["leaf_b_side"] = sides.new_full((batch, width), -2)
                out["leaf_b_side"][event, column] = sides
            if "b_pdg_at_decay" in arrays:
                out["b_pdg_at_decay"] = self._b_pdg(arrays["b_pdg_at_decay"])
            if stored_width:
                selected = torch.zeros((batch, width), dtype=torch.long)
                selected[event, column] = positions
                labels = source[
                    torch.arange(batch)[:, None, None],
                    selected[:, :, None], selected[:, None, :],
                ]
                valid = torch.arange(width)[None, :] < lengths[:, None]
                labels.masked_fill_(~(valid[:, :, None] & valid[:, None, :]), -2)
            else:
                labels = source.new_full((batch, width, width), -2)
            invalid = (labels >= self.num_lca_classes).flatten(1).any(1)
            if invalid.any():
                i = int(invalid.nonzero()[0, 0])
                raise ValueError(
                    f"LCA target exceeds num_lca_classes={self.num_lca_classes} "
                    f"in file {int(out['file_id'][i])}, row {int(out['row_id'][i])}"
                )
            out["lca_labels"] = labels
        return out, event

    def get_batch(self, indices):
        """Read the requested events and return the usual packed batch directly.

        Read selections and sample order are unchanged. Compatible arrays from
        different files are prepared together; different stored particle counts
        are packed separately and scattered back into the requested order.
        """
        if not len(indices):
            raise ValueError("Cannot prepare an empty batch")
        identities = (
            self.file_indices.lookup(indices)
            if isinstance(self.file_indices, IndexTable)
            else np.asarray([self.file_indices[i] for i in indices], dtype=np.int64)
        )
        keys = None
        files, first = np.unique(identities[:, 0], return_index=True)
        compatible = {}
        # Preserve first-use file order (and the existing file-handle LRU).
        for fid in files[np.argsort(first)]:
            order = np.flatnonzero(identities[:, 0] == fid)
            rows, inverse = np.unique(identities[order, 1], return_inverse=True)
            selection = (
                slice(int(rows[0]), int(rows[-1]) + 1)
                if len(rows) == rows[-1] - rows[0] + 1 else rows
            )
            source = self._get_file(int(fid))
            keys = self._batch_keys(source, keys)
            arrays = {key: source[key][selection][inverse] for key in keys}
            shape = tuple((key, arrays[key].shape[1:], arrays[key].dtype.str) for key in keys)
            compatible.setdefault(shape, []).append((order, arrays))
        parts = []
        for items in compatible.values():
            order = np.concatenate([item[0] for item in items])
            permutation = np.argsort(order, kind="stable")
            order = order[permutation]
            arrays = {}
            for key in keys:
                array = items[0][1][key] if len(items) == 1 else np.concatenate(
                    [item[1][key] for item in items], axis=0
                )
                arrays[key] = array if len(items) == 1 else array[permutation]
            batch, event = self._pack_arrays(arrays, identities[order, 0], identities[order, 1])
            parts.append((torch.as_tensor(order), batch, event))
        if len(parts) == 1:
            return parts[0][1]
        return _merge_prepared_batches(parts, len(indices))

    def __getitem__(self, index):
        if isinstance(index, (list, tuple, np.ndarray)):
            return self.get_batch(index)
        return self.__getitems__([index])[0]


def _merge_prepared_batches(parts, size):
    """Restore event and particle order across different stored array shapes."""
    first = parts[0][1]
    out = {}
    for key in ("y", "file_id", "row_id", "cond", "stored_shape", "lengths", "b_pdg_at_decay"):
        if key not in first:
            continue
        template = first[key]
        if template is None:
            out[key] = None
            continue
        out[key] = template.new_empty((size, *template.shape[1:]))
        for order, batch, _ in parts:
            if batch[key].shape[1:] != template.shape[1:]:
                raise ValueError(f"Incompatible {key} shapes across files")
            out[key][order] = batch[key]
    if "X" not in first:
        return out
    lengths = out["lengths"]
    out["offsets"] = torch.cat((lengths.new_zeros(1), lengths.cumsum(0)))
    for key in ("X", "pid", "add_info", "data_pid", "positions"):
        template = first[key]
        out[key] = None if template is None else template.new_empty(
            (int(out["offsets"][-1]), *template.shape[1:])
        )
    for order, batch, event in parts:
        destination = out["offsets"][order[event]] + torch.arange(len(event)) - batch["offsets"][event]
        for key in ("X", "pid", "add_info", "data_pid", "positions"):
            if out[key] is not None:
                if batch[key].shape[1:] != out[key].shape[1:]:
                    raise ValueError(f"Incompatible {key} shapes across files")
                out[key][destination] = batch[key]
    if "lca_labels" in first:
        width = max(1, int(lengths.max()))
        out["lca_labels"] = first["lca_labels"].new_full((size, width, width), -2)
        if "leaf_b_side" in first:
            out["leaf_b_side"] = first["leaf_b_side"].new_full((size, width), -2)
        for order, batch, _ in parts:
            n = batch["lca_labels"].shape[1]
            out["lca_labels"][order, :n, :n] = batch["lca_labels"].to(out["lca_labels"].dtype)
            if "leaf_b_side" in first:
                out["leaf_b_side"][order, :n] = batch["leaf_b_side"]
    return out


def collate_point_cloud(batch, max_part=None, k=None):
    if isinstance(batch, dict):
        # load_data disables automatic batching: get_batch already packed it.
        return batch
    out = {
        "y": torch.stack([b["y"] for b in batch]),
        "file_id": torch.tensor([b["file_id"] for b in batch]),
        "row_id": torch.tensor([b["row_id"] for b in batch]),
    }
    out["cond"] = (
        torch.stack([b["cond"] for b in batch])
        if all("cond" in b for b in batch)
        else None
    )
    if "X" not in batch[0]:
        return out
    lengths = torch.tensor([len(b["X"]) for b in batch], dtype=torch.long)
    out.update(
        lengths=lengths,
        offsets=torch.cat((lengths.new_zeros(1), lengths.cumsum(0))),
        stored_shape=torch.tensor([b["stored_shape"] for b in batch]),
    )
    for key in ("X", "pid", "add_info", "data_pid", "positions"):
        out[key] = (
            torch.cat([b[key] for b in batch]) if all(key in b for b in batch) else None
        )
    if "lca_labels" in batch[0]:
        width = max(1, int(lengths.max()))
        labels = batch[0]["lca_labels"].new_full((len(batch), width, width), -2)
        has_pdg = "b_pdg_at_decay" in batch[0]
        if any(("b_pdg_at_decay" in sample) != has_pdg for sample in batch):
            raise ValueError("Cannot mix samples with and without b_pdg_at_decay in one batch")
        if has_pdg:
            out["b_pdg_at_decay"] = torch.stack([b["b_pdg_at_decay"] for b in batch])
        if "leaf_b_side" in batch[0]:
            out["leaf_b_side"] = batch[0]["leaf_b_side"].new_full((len(batch), width), -2)
        for i, sample in enumerate(batch):
            n = len(sample["X"])
            labels[i, :n, :n] = sample["lca_labels"]
            if ("leaf_b_side" in sample) != ("leaf_b_side" in out):
                raise ValueError("Cannot mix samples with and without leaf_b_side in one batch")
            if "leaf_b_side" in out:
                out["leaf_b_side"][i, :n] = sample["leaf_b_side"]
        out["lca_labels"] = labels
    return out


class RankSampler(Sampler):
    """Fixed per-dataset rank shards; shuffle only this rank's events."""

    def __init__(
        self,
        size,
        rank=0,
        world_size=1,
        shuffle=True,
        seed=42,
        limit=-1,
        dataset_ends=None,
        equalize=False,
    ):
        if not 0 <= rank < world_size:
            raise ValueError("Expected 0 <= rank < world_size")
        self.size, self.rank, self.world_size = size, rank, world_size
        self.shuffle, self.seed, self.epoch = shuffle, seed, 0
        self.limit = limit
        self.dataset_ends = np.asarray(
            [size] if dataset_ends is None else dataset_ends, dtype=np.int64
        )
        self.starts = np.concatenate(([0], self.dataset_ends[:-1]))
        counts = self.dataset_ends - self.starts
        self.local_counts = np.maximum(
            0, (counts + world_size - 1 - rank) // world_size
        )
        self.local_ends = np.cumsum(self.local_counts)
        self.local_size = int(self.local_counts.sum())
        self.equal_size = (
            int((counts // world_size).sum()) if equalize else self.local_size
        )

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        if self.shuffle:
            n = self.equal_size
        else:
            n = (
                self.size * (self.rank + 1) // self.world_size
                - self.size * self.rank // self.world_size
            )
        return min(n, self.limit) if self.limit >= 0 else n

    def __iter__(self):
        if not self.shuffle:
            start = self.size * self.rank // self.world_size
            yield from range(start, start + len(self))
            return
        if len(self) == 0:
            return
        # One compact rank-local permutation, not a global event permutation.
        dtype = np.int32 if self.local_size <= np.iinfo(np.int32).max else np.int64
        order = np.arange(self.local_size, dtype=dtype)
        np.random.default_rng(self.seed + self.epoch).shuffle(order)
        local_starts = np.concatenate(([0], self.local_ends[:-1]))
        # Translate in bounded chunks; never build a full list of event tuples.
        for start in range(0, len(self), 65536):
            selected = order[start : min(start + 65536, len(self))]
            group = np.searchsorted(self.local_ends, selected, side="right")
            indices = (
                self.starts[group]
                + self.rank
                + (selected - local_starts[group]) * self.world_size
            )
            yield from map(int, indices)


class BucketBatchSampler(Sampler):
    def __init__(self, sampler, dataset, batch_size, window):
        self.sampler, self.dataset, self.batch_size = sampler, dataset, batch_size
        self.window = max(batch_size, window // batch_size * batch_size)

    def __len__(self):
        return (len(self.sampler) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        iterator = iter(self.sampler)
        while window := list(itertools.islice(iterator, self.window)):
            lengths = []
            for index in window:
                fid, row = self.dataset.file_indices[index]
                source = self.dataset._get_file(fid)
                mask = (
                    source["particle_mask"][row]
                    if self.dataset.mode == "lca"
                    else source["data"][row, :, 2]
                )
                lengths.append(np.count_nonzero(mask))
            ordered = [window[i] for i in np.argsort(lengths, kind="stable")]
            for start in range(0, len(ordered), self.batch_size):
                yield ordered[start : start + self.batch_size]


def load_data(
    dataset_name,
    path,
    batch=100,
    dataset_type="train",
    distributed=True,
    use_cond=False,
    use_pid=False,
    pid_idx=4,
    use_add=False,
    num_add=4,
    num_workers=0,
    rank=0,
    size=1,
    clip_inputs=False,
    mode="",
    shuffle=True,
    nevts=-1,
    seed=42,
    base_url=BASE_URL,
    check_remote=True,
    persistent_workers=False,
    prefetch_factor=1,
    max_open_files=8,
    global_only=False,
    zero_add=False,
    bucket_size=0,
    lca_target="lca_labels",
    num_lca_classes=7,
):
    if min(batch, prefetch_factor, max_open_files) < 1 or num_workers < 0:
        raise ValueError("Invalid batch, cache, prefetch or worker setting")
    prepare_dataset(dataset_name, path, dataset_type, base_url, check_remote)
    folders = (
        [
            Path(path) / name / dataset_type
            for name in PRETRAIN_DATASETS
            if dataset_name == "pretrain"
        ]
        if dataset_name == "pretrain"
        else [Path(path) / dataset_name / dataset_type]
    )
    entries = [
        (folder, e)
        for folder in folders
        for e in json.loads((folder / "file_manifest.json").read_text())
    ]
    files = [folder / e["name"] for folder, e in entries]
    indices = IndexTable([folder / "file_index.npy" for folder in folders])
    data = HEPDataset(
        files,
        indices,
        use_cond,
        use_pid,
        pid_idx,
        use_add,
        num_add,
        clip_inputs,
        mode,
        global_only=global_only,
        zero_add=zero_add,
        max_open_files=max_open_files,
        dataset_name=dataset_name,
        lca_target=lca_target,
        num_lca_classes=num_lca_classes,
    )
    sampler = RankSampler(
        len(data),
        rank if distributed else 0,
        size if distributed else 1,
        shuffle,
        seed,
        nevts,
        dataset_ends=indices.ends,
        equalize=dataset_type == "train",
    )
    options = (
        {"persistent_workers": persistent_workers, "prefetch_factor": prefetch_factor}
        if num_workers
        else {}
    )
    if bucket_size and shuffle:
        batches = BucketBatchSampler(sampler, data, batch, bucket_size)
    else:
        batches = BatchSampler(sampler, batch_size=batch, drop_last=False)
    loader = DataLoader(
        data,
        batch_size=None,
        sampler=batches,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_point_cloud,
        **options,
    )
    loader.rank_sampler = sampler
    return loader

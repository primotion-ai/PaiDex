"""Lazy WuJi B NPZ -> absolute or t0-relative joint58 Dataset.

The manifest addresses source parquet/NPZ rows. Status filtering preserves that
identity; invalid rows are never replaced by neighboring samples. Package data
is read-only. Each worker owns a bounded cache of Arrow tables, mmap and images.
"""
import bisect
import io
import json
import os
from collections import Counter, OrderedDict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import Dataset

from .fused_left_camera_dataset import CompactRows, FORMAT, task_condition
from .gt_archive import CameraGTArchive
from .joint58_frame import (
    REPRESENTATION, ABSOLUTE_REPRESENTATION, VERSION, Joint58Normalizer,
    encode_joint58, encode_absolute_joint58,
)
from .left_camera_frame import (
    REPRESENTATION as SOURCE_REPRESENTATION, GT_REPRESENTATION,
    STATE_REPRESENTATION, LEFT_CAMERA_KEY,
)


def local_path(root, name):
    """Validate manifest-relative paths without rejecting shared-data symlinks."""
    name = Path(name)
    if name.is_absolute() or '..' in name.parts:
        raise ValueError('Package paths must be relative without parent traversal')
    return root / name


SUPPORTED_PACKAGE_FORMATS = (FORMAT, 'fused_left_camera_v3_head20_square448')


class Joint58Dataset(Dataset):
    action_dim = 58
    action_coordinate_indices = None
    representation = REPRESENTATION
    action_delta_mode = 'observation'
    is_delta = True
    # Legacy is_camera means XYZ126; this representation has its own decoder.
    is_camera = False
    include_head = False

    def __init__(self, manifest, normalization, config):
        self.cache = OrderedDict()
        self._pid = os.getpid()
        self.config = dict(config)
        self.head_config = dict(config.get('head_motion_conditioning') or {})
        self.head_enabled = self.head_config.get('enabled', False)
        if config.get('label_source', 'stored_B') != 'stored_B':
            raise ValueError('Training and validation require converted stored B labels')
        mode = config.get('action_delta_mode', 'observation')
        representation = REPRESENTATION if mode == 'observation' else ABSOLUTE_REPRESENTATION if mode == 'absolute' else None
        if (config.get('representation') != representation
                or config.get('horizon') != 32
                or config.get('video_keys') != [LEFT_CAMERA_KEY]
                or config.get('include_head_pose', False)
                or config.get('action_keypoint_indices') is not None
                or config.get('image_resize_mode', 'stretch') != 'stretch'
                or config.get('task_text_format', 'task_name_details_v1') != 'task_name_details_v1'):
            raise ValueError('Joint58 requires horizon32, left image and stretch resize')
        if not isinstance(config.get('image_size'), int) or config['image_size'] <= 0:
            raise ValueError('image_size must be a positive integer')
        stats = json.loads(Path(normalization).read_text()) if normalization is not None else None
        if stats is None and not config.get('allow_unnormalized', False):
            raise ValueError('Provide joint58 normalization; raw mode is only for inspection/statistics fitting')
        root = config.get('data_root') or (stats or {}).get('data_root')
        if not root:
            raise ValueError('Set data_root explicitly or in normalization.json')
        if self.head_enabled:
            from .head_motion import resolve_path
            root = resolve_path(root)
        self.root = Path(root).resolve()
        self.action_delta_mode = mode
        self.representation = representation
        self.is_delta = mode != 'absolute'
        self.normalizer = Joint58Normalizer(stats) if stats else None
        self.state_normalizer = Joint58Normalizer(stats, 'state') if stats else None
        if stats and (stats['representation'] != representation or stats['action_delta_mode'] != mode):
            raise ValueError('Configured joint58 action mode disagrees with normalization')
        self.shards, ends, total = [], [], 0
        self.status_counts = Counter({0: 0, 1: 0, 2: 0})
        self.manifest = str(Path(manifest).resolve())
        seen = set()
        with Path(manifest).open() as stream:
            for line in stream:
                if not line.strip():
                    continue
                entry = json.loads(line)
                if entry.get('representation') not in (SOURCE_REPRESENTATION, REPRESENTATION):
                    raise ValueError('Unexpected manifest representation')
                if self.head_config.get('storage') == 'manifest':
                    if entry.get('head_storage') not in ('external_cache', 'embedded_gt'):
                        raise ValueError('Missing/unknown manifest head storage')
                    if entry['head_storage'] == 'external_cache' and not all(entry.get(k) for k in ('head_cache_root','head_cache_shard')):
                        raise ValueError('Missing external head cache identity')
                shard = local_path(self.root, entry['shard'])
                gt = local_path(self.root, entry['gt_path'])
                if shard.parent != gt.parent or shard.name != 'samples.parquet' or gt.name != 'gt.npz':
                    raise ValueError('Expected samples.parquet and gt.npz in the same package')
                if entry['gt_path'] in seen:
                    raise ValueError('Repeated package in manifest; combine its row indices first')
                seen.add(entry['gt_path'])
                if entry.get('example_only') and not config.get('allow_example_images', False):
                    raise ValueError('Example package requires explicit allow_example_images')
                rows = np.asarray(entry['row_indices'])
                if rows.dtype.kind not in 'iu' or rows.ndim != 1 or len(rows) != entry['length']:
                    raise ValueError('Invalid manifest row indices/length')
                CompactRows(rows)  # Validate sorted, unique, nonnegative rows.
                if entry.get('wuji_validated_version') == VERSION:
                    # Prepared immutable manifest; per-package receipt and row status
                    # are rechecked on first use. Avoid 24 full NAS scans at startup.
                    good = rows
                    self.status_counts.update({1: len(rows)})
                else:
                    self._receipt(shard.parent, entry, check_images=False)
                    archive = CameraGTArchive(gt, fields=['wuji20_status'])
                    try:
                        status = archive['wuji20_status']
                        if status.ndim != 1 or status.dtype != np.uint8 or rows[-1] >= len(status):
                            raise ValueError('Invalid status dimensions/dtype or manifest row bounds')
                        selected = np.array(status[rows], copy=True)
                        if not np.isin(selected, [0, 1, 2]).all():
                            raise ValueError('Unknown wuji20_status code')
                        self.status_counts.update(map(int, selected))
                        good = rows[selected == 1]
                    finally:
                        archive.close()
                if len(good):
                    entry['row_indices'] = CompactRows(good)
                    entry['length'] = len(good)
                    self.shards.append(entry)
                    total += len(good)
                    ends.append(total)
        self.ends = np.asarray(ends, dtype=np.int64)
        if not total:
            raise ValueError('Manifest contains no valid wuji20_status == 1 samples')

    @staticmethod
    def _receipt(folder, entry, check_images):
        receipt = json.loads((folder / 'result.json').read_text())
        meta = json.loads((folder / 'package_metadata.json').read_text())
        absolute = receipt.get('wuji20', {})
        if (receipt.get('status') != 'success'
                or meta.get('format_revision') not in SUPPORTED_PACKAGE_FORMATS or meta.get('units') != 'meters'
                or meta.get('frame') != 'observation_fixed_left_camera'
                or meta.get('source_package') != entry['source_package']):
            raise ValueError('WuJi B package receipt/metadata/version mismatch')
        if (absolute.get('version') != VERSION
                or absolute.get('state_key') != 'state_left_camera'
                or absolute.get('action_key') != 'action_wuji_joint20_camera'):
            raise ValueError('WuJi B package receipt/metadata/version mismatch')
        names = ['gt.npz', 'samples.parquet']
        if check_images and not entry.get('example_only'):
            names.append('images.tar')
        for name in names:
            if (folder / name).stat().st_size != receipt['files'][name]:
                raise ValueError('Package size mismatch: ' + name)
        return receipt, meta

    def __len__(self):
        return int(self.ends[-1]) if len(self.ends) else 0

    def _package(self, entry):
        if self._pid != os.getpid():
            self.close()
            self._pid = os.getpid()
        key = entry['gt_path']
        if key not in self.cache:
            folder = local_path(self.root, key).parent
            receipt, meta = self._receipt(folder, entry, check_images=False)
            table = pq.read_table(local_path(self.root, entry['shard']))
            fields = ['state_left_camera', 'observation_rows',
                'action_wuji_joint20_camera', 'wuji20_status', 'wuji20_flags', 'wuji20_error',
                'wuji20_raw_joint20', 'wuji20_repaired_bone_mask']
            if self.head_enabled:
                fields.append('camera_pose_world')
                if entry.get('head_storage') == 'embedded_gt':
                    fields.extend(['head_motion','head_time','head_known_mask','head_valid'])
            archive = CameraGTArchive(local_path(self.root, key), fields=fields)
            try:
                n = len(table)
                shapes = {'state_left_camera': (n, 2, 21, 3), 'observation_rows': (n,)}
                shapes.update({
                    'action_wuji_joint20_camera': (n,32,2,29), 'wuji20_status': (n,),
                    'wuji20_flags': (n,32,2,5), 'wuji20_error': (n,),
                    'wuji20_raw_joint20': (n,32,2,20), 'wuji20_repaired_bone_mask': (n,32,2,5,3)})
                if n != receipt['kept_chunks'] or any(archive[k].shape != shape for k, shape in shapes.items()):
                    raise ValueError('Joint58 archive/table dimensions mismatch')
                if entry['row_indices'][-1] >= n:
                    raise ValueError('Manifest row out of bounds')
                float_fields = ['state_left_camera', 'action_wuji_joint20_camera']
                if any(archive[k].dtype != np.float32 for k in float_fields):
                    raise ValueError('Expected float32 source state/action')
                refs = None
                if entry.get('example_only'):
                    schema = json.loads((folder / 'schema.json').read_text())
                    if schema.get('version') != VERSION:
                        raise ValueError('Example schema version mismatch')
                    refs = {r['archive_row']: r for r in schema['source_refs']}
                self.cache[key] = dict(archive=archive, table=table, meta=meta,
                                       folder=folder, refs=refs, image=None)
                if self.head_enabled:
                    from .head_motion import VERSION as HEAD_VERSION, cache_relative_path, read_native_head, sha256
                    cache_root = entry.get('head_cache_root') or self.head_config.get('cache_root')
                    if entry.get('head_storage') == 'embedded_gt':
                        fusion = receipt.get('head_wuji_fusion', {})
                        if (fusion.get('head_version') != HEAD_VERSION
                                or fusion.get('hand_version') != VERSION
                                or fusion.get('translation_scale') != self.head_config.get('translation_scale', .03)
                                or fusion.get('rotation_scale') != self.head_config.get('rotation_scale', .1)):
                            raise ValueError('Embedded head identity/scale mismatch')
                        shapes = {'head_motion':(n,32,9),'head_time':(n,32),'head_valid':(n,),'head_known_mask':(n,32)}
                        if any(archive[k].shape != shape for k,shape in shapes.items()):
                            raise ValueError('Invalid embedded head shapes')
                        self.cache[key]['embedded_head'] = True
                    elif cache_root:
                        root = Path(cache_root)
                        if not root.is_absolute():
                            root = Path(self.manifest).parent/root
                        from .head_motion import resolve_path
                        root = resolve_path(str(root))
                        path = root/cache_relative_path(entry.get('head_cache_shard', entry['shard']))
                        receipt = json.loads(path.with_suffix('.json').read_text())
                        if (receipt['version'] != HEAD_VERSION or receipt['source_package'] != entry['source_package']
                                or receipt['samples_sha256'] != sha256(local_path(self.root, entry['shard']))
                                or receipt['translation_scale'] != self.head_config.get('translation_scale', .03)
                                or receipt['rotation_scale'] != self.head_config.get('rotation_scale', .1)):
                            raise ValueError('Head cache identity/scale mismatch; rebuild prepared data')
                        head = CameraGTArchive(path)
                        self.cache[key]['head_archive'] = head
                        if (head['head_motion'].shape != (n,32,9) or head['valid'].shape != (n,)
                                or head['head_time'].shape != (n,32) or head['observation_rows'].shape != (n,)):
                            raise ValueError('Invalid head cache shapes')
                    else:
                        self.cache[key]['native_head'] = read_native_head(entry['source_package'])
            except Exception:
                failed = self.cache.pop(key, None)
                if failed and 'head_archive' in failed:
                    failed['head_archive'].close()
                archive.close()
                raise
            while len(self.cache) > 2:
                self._close_package(self.cache.popitem(last=False)[1])
        self.cache.move_to_end(key)
        return self.cache[key]

    def read_raw(self, index, load_image=True):
        """Physical action/state before normalization; skip image IO when fitting."""
        if not 0 <= index < len(self):
            raise IndexError(index)
        pos = bisect.bisect_right(self.ends, index)
        entry = self.shards[pos]
        row_id = entry['row_indices'][index - (int(self.ends[pos - 1]) if pos else 0)]
        package = self._package(entry)
        archive = package['archive']
        if (int(archive['wuji20_status'][row_id]) != 1 or int(archive['wuji20_error'][row_id]) != 0):
            raise ValueError('Selected row is no longer valid; rebuild the dataset index')
        row = package['table'].slice(row_id, 1).to_pylist()[0]
        if (row['format_revision'] != package['meta']['format_revision'] or row['representation'] != SOURCE_REPRESENTATION
                or row['gt_representation'] != GT_REPRESENTATION or row['state_representation'] != STATE_REPRESENTATION
                or row['source_package'] != entry['source_package'] or row['gt_row'] != row_id
                or row['observation_row'] != int(archive['observation_rows'][row_id])):
            raise ValueError('Source row/GT identity mismatch')
        frames = np.asarray(row['action_source_rows'])
        times = np.asarray([row['timestamp']] + list(row['action_timestamps']), dtype=np.float64)
        if (not np.array_equal(frames, np.arange(row['observation_row'] + 1, row['observation_row'] + 33))
                or times.shape != (33,) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)):
            raise ValueError('Expected future frames t0+1 through t0+32 and increasing timestamps')
        state = np.array(archive['state_left_camera'][row_id], dtype=np.float64, copy=True)
        absolute = np.array(archive['action_wuji_joint20_camera'][row_id], dtype=np.float64, copy=True).reshape(32, 58)
        action, state, metadata = (encode_joint58 if self.is_delta else encode_absolute_joint58)(state, absolute)
        if self.head_enabled:
            from .head_motion import KEYS, row_condition
            if package.get('embedded_head'):
                condition = {k: np.array(archive[k][row_id], copy=True) for k in KEYS}
                if (not bool(archive['head_valid'][row_id])
                        or not bool(np.all(archive['head_known_mask'][row_id]))
                        or not np.isfinite(condition['head_motion']).all()
                        or not np.allclose(condition['head_time'],times[1:]-times[0],atol=1e-6,rtol=0)):
                    raise ValueError('Invalid/misaligned embedded head row')
            elif 'head_archive' in package:
                head = package['head_archive']
                condition = {k: np.array(head[k][row_id], copy=True) for k in KEYS}
                if (int(head['observation_rows'][row_id]) != row['observation_row']
                        or not bool(head['valid'][row_id])
                        or not np.isfinite(condition['head_motion']).all()
                        or not np.allclose(condition['head_time'], times[1:]-times[0], atol=1e-6, rtol=0)):
                    raise ValueError('Invalid/misaligned head cache row; rebuild manifest')
            else:
                condition = row_condition(row, package['native_head'], self.head_config,
                                          archive['camera_pose_world'][row_id])
            metadata.update(condition)
        images = []
        if load_image:
            if entry.get('example_only'):
                ref = package['refs'][row_id]
                if (ref['observation_row'] != row['observation_row'] or ref['timestamp'] != row['timestamp']
                        or ref['action_source_rows'] != row['action_source_rows']):
                    raise ValueError('Example image/source row mismatch')
                source = local_path(package['folder'], ref['image'])
            else:
                if (row['image_archive'] != 'images.tar' or not row['image_member'].startswith(LEFT_CAMERA_KEY + '/')
                        or row['image_offset'] < 0 or row['image_length'] <= 0):
                    raise ValueError('Expected package-local left camera image')
                if package['image'] is None:
                    self._receipt(package['folder'], entry, check_images=True)
                    package['image'] = (package['folder'] / 'images.tar').open('rb')
                payload = os.pread(package['image'].fileno(), row['image_length'], row['image_offset'])
                if len(payload) != row['image_length']:
                    raise ValueError('Truncated image payload')
                source = io.BytesIO(payload)
            with Image.open(source) as image:
                images = [image.convert('RGB').resize((self.config['image_size'],) * 2)]
        name, details, instruction = task_condition(package['meta'], row)
        return dict(instruction=instruction, task_name=name, task_details=details,
                    subtask=row.get('subtask'), images=images, state=state, action=action,
                    action_mask=np.ones((32, 58), dtype=bool),
                    package=row['source_package'], timestamp=row['timestamp'],
                    archive_row=row_id, observation_row=row['observation_row'],
                    action_source_rows=frames.copy(), action_timestamps=times[1:].copy(),
                    representation=self.representation, action_delta_mode=self.action_delta_mode,
                    action_coordinate_indices=None,
                    label_source='stored_B',
                    **({key: np.array(archive[key][row_id], copy=True) for key in
                        ('wuji20_flags', 'wuji20_raw_joint20', 'wuji20_repaired_bone_mask')}),
                    **metadata)

    def reference_keypoints(self, index):
        pos = bisect.bisect_right(self.ends, index)
        entry = self.shards[pos]
        row = entry['row_indices'][index - (int(self.ends[pos - 1]) if pos else 0)]
        archive = CameraGTArchive(local_path(self.root, entry['gt_path']), fields=['gt_left_camera'])
        try:
            return np.array(archive['gt_left_camera'][row], dtype=np.float64, copy=True)
        finally:
            archive.close()

    def __getitem__(self, index):
        sample = self.read_raw(index)
        for kind, normalizer in [('state', self.state_normalizer), ('action', self.normalizer)]:
            values = normalizer.encode(sample[kind]) if normalizer else sample[kind].astype(np.float32)
            sample[kind] = torch.from_numpy(values)
        sample['action_mask'] = torch.from_numpy(sample['action_mask'])
        if self.head_enabled:
            from .head_motion import KEYS
            for key in KEYS:
                sample[key] = torch.from_numpy(sample[key])
        return sample

    @staticmethod
    def _close_package(package):
        package['archive'].close()
        if 'head_archive' in package:
            package['head_archive'].close()
        if package['image'] is not None:
            package['image'].close()

    def close(self):
        for package in self.cache.values():
            self._close_package(package)
        self.cache.clear()

    def __getstate__(self):
        state = self.__dict__.copy()
        state.update(cache=OrderedDict(), _pid=None)
        return state

    def __del__(self):
        if hasattr(self, 'cache'):
            self.close()

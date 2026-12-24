"""Read stored NPZ NPY members as read-only memmaps, without loading whole packages."""
import struct
import zipfile
import numpy as np

class CameraGTArchive:
    def __init__(self, path, fields=None):
        self.arrays = {}
        try:
            with zipfile.ZipFile(path) as archive, open(path, 'rb') as f:
                for info in archive.infolist():
                    if fields is not None and info.filename.removesuffix(".npy") not in fields: continue
                    if info.compress_type != zipfile.ZIP_STORED:
                        raise ValueError('Camera GT must use uncompressed NPZ for random row access')
                    f.seek(info.header_offset)
                    header = f.read(30)
                    if header[:4] != b'PK\x03\x04': raise ValueError('Invalid local ZIP header')
                    name_len, extra_len = struct.unpack('<HH', header[26:30])
                    f.seek(name_len+extra_len, 1)
                    version = np.lib.format.read_magic(f)
                    if version == (1, 0):
                        shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
                    elif version == (2, 0):
                        shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
                    else:
                        raise ValueError(f"Unsupported NPY header version: {version}")
                    if dtype.hasobject: raise ValueError('Object arrays are forbidden')
                    self.arrays[info.filename.removesuffix('.npy')] = np.memmap(
                        path, dtype=dtype, mode='r', offset=f.tell(), shape=shape,
                        order='F' if fortran else 'C')
        except Exception:
            self.close(); raise

    def __getitem__(self, key): return self.arrays[key]

    def close(self):
        for a in self.arrays.values():
            if getattr(a, '_mmap', None) is not None: a._mmap.close()
        self.arrays.clear()

    def __del__(self): self.close()

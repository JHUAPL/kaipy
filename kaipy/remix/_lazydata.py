"""
Shared lazy, read-only HDF5 Step-data mapping used by kaipy.remix.volt and
kaipy.remix.dk (the split-apart Voltron "Volt"/"DK" readers).

Both readers store a single global grid/field per Step spanning both
hemispheres, stacked along one grid axis (colatitude). LazyStepData factors
out the common "read one dataset only when asked, cache it, never hold the
file open" behavior shared by kaipy.remix.volt.LazyVoltData and
kaipy.remix.dk.LazyDKData. Hemisphere selection is not this class's concern:
it is a cheap view/flip (kaipy.remix._gridutils.split_hemisphere) applied by
the volt/dk classes to the already-loaded global arrays, not a separate read.
"""

import collections.abc

import h5py


class LazyStepData(collections.abc.Mapping):
	r"""
	Lazily-loading, read-only mapping over one Step's datasets in a Volt/DK
	HDF5 file.

	Subclasses declare which dataset names live at the file root (shared by
	every Step, e.g. the grid 'X'/'Y') via the `_root_keys` class attribute,
	and may override `_discover`/`_path_for` for any additional structure
	(e.g. kaipy.remix.volt's nested 'TubeShell' group).

	Nothing is read at construction time beyond cheap key-name metadata
	(`f[group].keys()`, no dataset access). Every dataset is read from the
	HDF5 file only when actually requested, via `__getitem__` (one dataset)
	or `preload` (several, in one open/close cycle), then cached in memory
	for the lifetime of this object.

	The underlying HDF5 file is opened and closed for every read; it is
	never held open on self, making instances of this class safe to use
	independently inside separate worker processes (e.g.
	multiprocessing.Pool), since no open file handle needs to be shared or
	pickled across process boundaries.

	Args:
		h5file (str): Path to the Volt/DK file in HDF5 format.
		step (int): The step number of the data to be loaded.
	"""

	# Dataset names stored once at the file root (shared by every Step)
	# rather than inside the per-Step group. Override in subclasses.
	_root_keys = frozenset()

	def __init__(self, h5file, step):
		self.h5file = h5file
		self.step = step
		self._group = 'Step#%d' % step
		self._cache = {}
		with h5py.File(h5file, 'r') as f:
			self._step_keys = frozenset(f[self._group].keys()) - self._root_keys
			self._discover(f)

	def _discover(self, f):
		"""Hook for subclasses to gather extra metadata (open file `f`, no data read)."""
		pass

	def _path_for(self, key):
		"""In-group dataset path for `key`, or None if `key` is not a per-Step dataset."""
		return key if key in self._step_keys else None

	def _extra_keys(self):
		"""Hook for subclasses with dataset names beyond root/_step_keys (e.g. nested groups)."""
		return frozenset()

	def __getitem__(self, key):
		if key in self._cache:
			return self._cache[key]
		with h5py.File(self.h5file, 'r') as f:
			if key in self._root_keys:
				data = f[key][:]
			else:
				path = self._path_for(key)
				if path is None:
					raise KeyError(key)
				data = f[self._group][path][:]
		self._cache[key] = data
		return data

	def preload(self, keys):
		"""Load multiple datasets in a single HDF5 open/close cycle."""
		missing = [k for k in keys if k not in self._cache and k in self]
		if not missing:
			return
		with h5py.File(self.h5file, 'r') as f:
			step_group = f[self._group]
			for key in missing:
				if key in self._root_keys:
					self._cache[key] = f[key][:]
				else:
					self._cache[key] = step_group[self._path_for(key)][:]

	def __contains__(self, key):
		# Checked against cached keys and known dataset names (cheap, no
		# file I/O) rather than the default Mapping.__contains__, which
		# would trigger a full read just to answer a membership test.
		return key in self._cache or key in self._root_keys or self._path_for(key) is not None

	def __iter__(self):
		return iter(set(self._cache) | self._root_keys | self._step_keys | self._extra_keys())

	def __len__(self):
		return sum(1 for _ in self)

	def clear_cache(self, keep=None):
		"""Drop cached datasets to free memory, optionally keeping `keep` (e.g. the grid keys)."""
		keep = keep if keep is not None else frozenset()
		for key in list(self._cache.keys()):
			if key not in keep:
				del self._cache[key]

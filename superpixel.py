import numpy as np
from ctypes import c_size_t, c_double
from scipy.spatial import KDTree
from . import _array_ptr, _lib
from .hologram_generator import HologramGenerator



class SuperpixelGenerator(HologramGenerator):
    # Normalisation divisors for Superpixel constellations of allowed orders
    _scale_radii = {2: 1.27, 3: 2.59, 4: 4.61, 5: 7.17}

    def __init__(self, n):
        if n not in self._scale_radii.keys():
            allowed = ", ".join(map(str, self._scale_radii.keys()))

            raise ValueError("Allowed superpixel orders are "+allowed)

        n_points = 2**(n*n)
        zs = np.empty(n_points, dtype = "c16")
        
        _lib.complex_values_sp(
            c_size_t(n), c_double(1/self._scale_radii[n]), _array_ptr(zs)
        )

        self.tree = KDTree(zs.view(("f8", 2)))
        self.n = n

    @property
    def zs(self):
        return self.tree.data.view("c16").ravel()

    def get_nearest(self, zs):
        if type(zs) != np.ndarray: zs = np.array(zs, dtype = "c16")
        elif zs.dtype != np.complex128: zs = zs.astype("c16")

        dists, idcs = self.tree.query(zs.view(("f8", 2)))

        return self.zs[idcs].reshape(zs.shape)

    # Get the binary pattern indices for the given complex values.
    #
    #     zs : ND array of any shape
    #
    # Returns an array of integer pattern indices of the same shape as zs.
    def get_pattern_idcs(self, zs):
        if type(zs) != np.ndarray: zs = np.array(zs, dtype = "c16")
        elif zs.dtype != np.complex128: zs = zs.astype("c16")

        dists, idcs = self.tree.query(zs.ravel().view(("f8", 2)))

        return idcs.reshape(zs.shape)

    # Get the base (unshifted) macropixel state for the given complex values.
    #
    #     zs: ND array of any shape (...)
    #
    # Returns an array of shape (..., n, n) containing the n by n macropixels.
    def get_macropixel(self, zs):
        if type(zs) != np.ndarray: zs = np.array(zs, dtype = "c16")

        n = self.n
        pat_idcs = self.get_pattern_idcs(zs.ravel())
        mp = np.arange(n*n).reshape(n, n).T
        mps = (pat_idcs[:, None, None] >> mp) & 1

        return mps.reshape(*zs.shape, n, n)

    def gen_from_template(self, template, zs):
        if template.ndim != 2: raise ValueError("template must be 2D")

        zs_shape_original = zs.shape

        zs = zs.reshape(-1, zs_shape_original[-1])
        template = np.ascontiguousarray(template, dtype = "u2")
        pat_idcs = np.ascontiguousarray(self.get_pattern_idcs(zs), dtype = "u8")
        out = np.zeros((zs.shape[0], *template.shape), dtype = "u1")

        for pat_idcs_sub, out_sub in zip(pat_idcs, out):
            _lib.template_coeffs_sp(
                c_size_t(self.n),
                c_size_t(template.shape[1]), c_size_t(template.shape[0]),
                _array_ptr(pat_idcs_sub), _array_ptr(template),
                _array_ptr(out_sub)
            )

        return out.reshape(*zs_shape_original[:-1], *template.shape)

    def hadamard_template(self, template, shifts):
        template = np.ascontiguousarray(template, dtype = "u2")
        shifts = np.ascontiguousarray(shifts, dtype = "i1")
        n_zs = template.max()+1
        out = np.empty((n_zs*len(shifts), *template.shape), dtype = "u1")

        _lib.template_hadamard_sp(
            c_size_t(self.n),
            c_size_t(template.shape[1]), c_size_t(template.shape[0]),
            c_size_t(len(shifts)),
            _array_ptr(shifts), _array_ptr(template), _array_ptr(out)
        )

        return out

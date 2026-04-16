import numpy as np
from ctypes import c_size_t, c_double
from scipy.spatial import KDTree
from . import _array_ptr, _lib



class SuperpixelGenerator:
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

    # Generate holograms by filling in a template image from the given complex
    # values. Each set of complex values should have the same length as the
    # number of sections in the template.
    #
    #     template : 2D template image of shape (h, w) with s sections
    #     zs : ND array of shape (..., s)
    #
    # Returns an array of binary images of shape (..., h, w).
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

    # Generate every Hadamard state of a series of groups as specified by the
    # given template, using macropixels of the given size, with the given phase
    # shifts.
    #
    #     template : 2D array of integer pixels each holding its group number
    #     shifts : Sequence of phase shifts as integer pixel offsets
    #     n : Macropixel size
    #
    # Returns a 3D array of shape (N, h, w) where N is the number of images in
    # the Hadamard sequence, and (h, w) is the shape of the template. N will be
    # the number of sections in the template times the number of shifts. A shift
    # may be -1 to produce a blank output.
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

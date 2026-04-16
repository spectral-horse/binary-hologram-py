import numpy as np
from ctypes import c_size_t
from scipy.spatial import KDTree
from . import _array_ptr, _lib



# Class to initialise and hold a KDTree lookup table for Haskell hologram
# generation. We can then easily retrieve the Haskell coefficients for a target
# z, or generate the associated macropixel representation.
class HaskellGenerator:
    # Normalisation divisors for Haskell constellations of allowed orders
    _scale_radii = {3: 2.8, 4: 4.5, 5: 7.9, 6: 10.7, 7: 15.5}

    def __init__(self, n):
        if n not in self._scale_radii.keys():
            allowed = ", ".join(map(str, self._scale_radii.keys()))

            raise ValueError("Allowed Haskell orders are "+allowed)

        n_points = (n+1)**n
        units = (n+1)**np.arange(n)
        basis = np.exp(2j*np.pi*np.arange(n)/n)
        idcs = np.arange(n_points)
        
        self.coeffs = ((np.tile(idcs[:, None], n)//units)%(n+1)).astype("u1")

        zs = (self.coeffs*basis).sum(axis = 1)
        zs /= self._scale_radii[n]

        self.tree = KDTree(zs.astype("c16").view(("f8", 2)))

    @property
    def zs(self):
        return self.tree.data.view("c16").ravel()

    @property
    def n(self):
        return self.coeffs.shape[1]

    def get_nearest(self, zs):
        if type(zs) != np.ndarray: zs = np.array(zs, dtype = "c16")
        elif zs.dtype != np.complex128: zs = zs.astype("c16")

        dists, idcs = self.tree.query(zs.view(("f8", 2)))

        return self.zs[idcs].reshape(zs.shape)

    # Get the macropixel column coefficients for the given complex values.
    #
    #     zs : ND array of any shape (...)
    #
    # Returns an array of integer coefficients of shape (..., n) where n is the
    # size of the macropixels for this generator.
    def get_coeffs(self, zs):
        if type(zs) != np.ndarray: zs = np.array(zs, dtype = "c16")
        elif zs.dtype != np.complex128: zs = zs.astype("c16")

        dists, idcs = self.tree.query(zs.view(("f8", 2)))

        return self.coeffs[idcs].reshape(*zs.shape, -1)

    def get_macropixel(self, zs):
        if type(zs) != np.ndarray: zs = np.array(zs, dtype = "c16")

        coeffs = self.get_coeffs(zs)
        row_idcs = np.tile(np.arange(self.n, dtype = "u1")[:, None], self.n)

        if coeffs.ndim == 2:
            return (row_idcs < coeffs[:, None, :]).astype("u1")
        else:
            return (row_idcs < coeffs).astype("u1")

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
        coeffs = np.ascontiguousarray(self.get_coeffs(zs), dtype = "u1")
        out = np.zeros((zs.shape[0], *template.shape), dtype = "u1")

        for coeffs_sub, out_sub in zip(coeffs, out):
            _lib.template_coeffs(
                c_size_t(self.n),
                c_size_t(template.shape[1]), c_size_t(template.shape[0]),
                _array_ptr(coeffs_sub), _array_ptr(template),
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

        _lib.template_hadamard(
            c_size_t(self.n),
            c_size_t(template.shape[1]), c_size_t(template.shape[0]),
            c_size_t(len(shifts)),
            _array_ptr(shifts), _array_ptr(template), _array_ptr(out)
        )

        return out

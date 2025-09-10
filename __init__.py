from scipy.spatial import KDTree
from ctypes import CDLL, c_size_t, c_void_p, c_double
from os import path
import numpy as np



# Library which performs performance bottlenecks, like moving large amounts
# of data around in very specific ways that are hard to optimise with numpy.
_lib_dir = path.join(path.dirname(__file__), "rustbits", "target", "release")
_lib_names = ["librustbits.so", "rustbits.dll"]

try:
    _lib_paths = [ path.join(_lib_dir, name) for name in _lib_names ]
    _lib_path = next(filter(path.exists, _lib_paths))
    _lib = CDLL(_lib_path)
except StopIteration:
    raise RuntimeError("rustbits shared library not found")


# Internal utility that returns a ctypes void pointer to the data of an ndarray
def _array_ptr(array):
    return c_void_p(array.__array_interface__["data"][0])

# Create a simple template with the given number of sections by dividing the
# image space into a rectangular grid. The division is done so that each section
# is as square as possible, and n should be very factorisable to make this easy.
#
#     img_shape : Shape of the 2D image space as (height, width)
#     n : Number of sections to create
#
# Returns a 2D array of shape (height, width) where each pixel holds its section
# number as a uint16.
def make_template_grid(img_shape, n):
    factors = [ f for f in range(1, int(np.sqrt(n))+1) if n%f == 0 ]
    factors += [ n//f for f in factors ]
    ratios = np.array(factors)**2/n
    idx = np.argmin(np.abs(ratios-img_shape[1]/img_shape[0]))
    nx = factors[idx]
    ny = n//nx

    xx, yy = np.meshgrid(*map(np.arange, img_shape[::-1]))
    template = (nx*xx)//img_shape[1]+((ny*yy)//img_shape[0])*nx
    template = template.astype("u2")

    return template

# Pack every chunk of 8 binary-valued bytes into one byte, reducing the size
# of the given array by a factor of 8.
#
#     imgs : ND array, shape (..., w/8), of bytes whose values are all 0 or 1
#
# Returns a new array of shape (..., w/8) where each byte contains a group of 8
# input array values as its bits, starting from the LSB.
def pack_bits(imgs):
    if imgs.shape[-1]%8 != 0:
        raise ValueError(f"image width {imgs.shape}[-1] must be divisible by 8")

    imgs = np.ascontiguousarray(imgs, dtype = "u1")
    out = np.empty((*imgs.shape[:-1], imgs.shape[-1]//8), dtype = "u1")

    _lib.pack_bits(
        c_size_t(imgs.size), _array_ptr(imgs), _array_ptr(out)
    )

    return out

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
    #     shifts : Sequence of 3 phase shifts as integer pixel offsets
    #     n : Macropixel size
    #
    # Returns a 3D array of shape (N, h, w) where N is the number of images in
    # the Hadamard sequence, and (h, w) is the shape of the template. N will be
    # 4 times the number of sections in the template: 3 phase shifts and a
    # blank, per Hadamard pattern.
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

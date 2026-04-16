from abc import ABC, abstractmethod
from numpy import ndarray



class HologramGenerator(ABC):
    @property
    @abstractmethod
    def zs(self) -> ndarray:
        """
        All possible complex values this holographic scheme can encode. These
        form some constellation lying on the complex unit disc.

        Returns:
            A 1D array of complex values in no particular order.
        """

        pass

    @property
    @abstractmethod
    def center_frequency(self) -> ndarray:
        """
        The central frequency vector [fx, fy] in Fourier space of the generated
        holograms.
        """

        pass

    @abstractmethod
    def get_nearest(self, zs: ndarray) -> ndarray:
        """
        Find the nearest representable complex values to the requested ones.

        Args:
            zs: Target complex values, any-dimensional array

        Returns:
            Nearest complex values, same shape as the input array.
        """
        
        pass

    @abstractmethod
    def gen_from_template(self, template: ndarray, zs: ndarray) -> ndarray:
        """
        Generate holograms by filling in a template image from the given complex
        values. Each set of complex values should have the same length as the
        number of sections in the template.
        
        Args:
            template: 2D template image of shape (h, w) with s sections
            zs: ND array of shape (..., s). Can be 1D to generate one hologram
        
        Returns:
            An array of binary images of shape (..., h, w), where `...`
            represents the same dimensions as in the `zs` argument.
        """

        pass

    @abstractmethod
    def hadamard_template(self, template: ndarray, shifts: ndarray) -> ndarray:
        """
        Generate every Hadamard state of a series of groups as specified by the
        given template, using macropixels of the given size, with the given
        phase shifts.
        
        Args:
            template: 2D template image of shape (h, w)
            shifts: Sequence of phase shifts as integer pixel offsets
        
        Returns:
            A 3D array of shape (n, h, w), where n is the number of images in
            the Hadamard sequence, and (h, w) is the shape of the template. n
            will be the number of sections in the template times the number of
            shifts. A shift may be -1 to produce a blank hologram just for that
            shift.
        """

        pass

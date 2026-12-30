from __future__ import annotations

import math
import warnings
from enum import Enum
from typing import Union, Any

import torch

GuidanceMatrix = dict[str, Any]


class Temp(Enum):
    """
    Temperature determines how restrictive the matrix will be for training. Lower temperature
    means that more parameters will be restricted in training. Higher temperature means that more
    parameters are allowed to be trained.

    There are six levels of temperature that can be selected staring from the coldest "freezing"
    and ending with the warmest "evaporating":

    "freezing" - Only top 1% of parameters with the highest guidance values are allowed to change.
        (v2: exactly the top 1% by count; values equal to the layer minimum are never selected.)
    "icy" - Only the raw guidance values above the mean are allowed to change. Their values scale between 0.0 and
        maximum. (v2: implemented as documented; v1 kept values above HALF THE RANGE instead.)
    "icy_midrange" - The v1 "icy": keeps values above (max - min) / 2, scaled by 2. Kept to reproduce old results.
    "chilly" - All guidance values are scaled between zero and maximum. This is a different way to enforce zero.
    "room" (temperature) - If room temperature is selected, parameter values are not changed. This is the default.
    "warm" - More freedom is given for parameter changes. Computes 0.5 * G + (max - min) / 2, so for a normalized
        matrix the values go from 0.5 to 1.0. (v2 note: the v1 text said "begin with the mean"; the code begins at
        half of the range. The code is unchanged.)
    "evaporating" - This is the least restricted form of guidance. Computes 0.25 * G + (max - min), so for a
        normalized matrix the values go from 1.0 to 1.25: every update is kept and the largest ones are made
        25% BIGGER. (v2 note: the v1 text said it begins "with the fourth quantile". The code is unchanged.)
    "step" - Same as "freezing".
    """

    FREEZING = "freezing"
    ICY = "icy"
    ICY_MIDRANGE = "icy_midrange"
    CHILLY = "chilly"
    ROOM = "room"
    STEP = "step"
    WARM = "warm"
    EVAPORATING = "evaporating"


class Focus(Enum):
    """The focus determines how the guidance matrix will be adjusted. There are four types of focus:

    "raw" - The guidance matrix will not be adjusted.
    "zero_enforced" - The guidance matrix will be adjusted to enforce zero.
    "zero_enforced_and_normalized" - The guidance matrix will be adjusted to enforce zero and normalized.
    "normalized" - The guidance matrix will be adjusted to be normalized.
    """

    RAW = "raw"
    ZERO_ENFORCED = "zero_enforced"
    ZERO_ENFORCED_AND_NORMALIZED = "zero_enforced_and_normalized"
    NORMALIZED = "normalized"


class AdjustGuidanceMatrix:
    """Class for adjusting the guidance matrix based on different types and temperatures.

    Args:
        guidance_matrix (GuidanceMatrix): The guidance matrix containing the data for the guidance system.
        focus (Focus | str): The type of focus to be applied. Default is Type.ZERO_ENFORCED_AND_NORMALIZED.
        temperature (Temp | str): The temperature to be used for adjustment. Default is Temp.ROOM.
        slope (float): The slope value for adjustment. If not provided, no adjustment will be applied.
        intercept (float): The intercept value for adjustment. If not provided, no adjustment will be applied.
        should_save_guidance (bool): Whether or not to save the adjusted guidance. Default is False.
        inplace (bool): True (default, same as v1): the given matrix is changed in place and also returned.
            False: the given matrix is left untouched and a new adjusted matrix is returned.

    Example usage:
    ```python
    guide = GuidanceMatrix()
    adjuster = AdjustGuidanceMatrix(guide)
    adjuster.apply_focus_and_temperature()
    ```
    """

    def __init__(
        self,
        guidance_matrix: GuidanceMatrix,
        focus: Focus | str = Focus.ZERO_ENFORCED_AND_NORMALIZED,
        temperature: Temp | str = Temp.ROOM,
        slope: float = None,
        intercept: float = None,
        should_save_guidance: bool = False,
        inplace: bool = True,
    ):
        self._previous_adjustment = next(
            (getattr(t, "_gtl_adjusted", None) for t in guidance_matrix.values()), None
        )
        if not inplace:
            guidance_matrix = {k: v.clone() for k, v in guidance_matrix.items()}
        self.guidance_matrix = guidance_matrix
        self.focus = self.__interpret_enum(Focus, focus)
        self.temperature = self.__interpret_enum(Temp, temperature)
        self.slope = slope
        self.intercept = intercept
        self.should_save_guidance = should_save_guidance
        self.temperature_mapping = {
            Temp.CHILLY: self.adjust_temperature_chilly,
            Temp.ROOM: self.adjust_temperature_room,
            Temp.ICY: self.adjust_temperature_icy,
            Temp.ICY_MIDRANGE: self.adjust_temperature_icy_midrange,
            Temp.FREEZING: self.adjust_temperature_freezing,
            Temp.STEP: self.adjust_temperature_freezing,
            Temp.WARM: self.adjust_temperature_warm,
            Temp.EVAPORATING: self.adjust_temperature_evaporating,
        }
        self.focus_mapping = {
            Focus.RAW: self.raw,
            Focus.ZERO_ENFORCED: self.zero_enforced,
            Focus.ZERO_ENFORCED_AND_NORMALIZED: self.zero_enforced_and_normalized,
            Focus.NORMALIZED: self.normalized,
        }

    @staticmethod
    def __interpret_enum(
        enum_class: Focus | Temp, enum_key: str | Focus | Temp
    ) -> Focus | Temp:
        if isinstance(enum_key, str):
            try:
                return enum_class[enum_key.upper()]
            except KeyError:
                name = "focus" if enum_class == Focus else "temperature"
                raise ValueError(f"Unknown {name}: {enum_key}.")
        return enum_key

    def adjust_temperature_freezing(self, layer: str) -> None:
        """Only top 1% of parameters with the highest guidance values are allowed to change.

        v2 fix: v1 used `value >= 99th percentile`. When most values are equal (for example a matrix that is mostly
        zeros), the 99th percentile equals that common value, so EVERY value passed the test and the whole layer
        became 1 (nothing frozen). v2 selects exactly the top 1% by count, and never selects values equal to the layer
        minimum. A layer where all values are equal has no "top" values and becomes all 0.

        Args:
            layer (str): The name of the layer to adjust.

        Returns:
            None
        """
        g = self.guidance_matrix[layer]
        flat = g.reshape(-1)
        mask = torch.zeros_like(flat)
        if flat.numel() > 0 and flat.max() > flat.min():
            k = max(1, math.ceil(0.01 * flat.numel()))
            values, indexes = torch.topk(flat, k)
            mask[indexes[values > flat.min()]] = 1.0
        self.guidance_matrix[layer] = mask.reshape(g.shape)

    def adjust_temperature_icy(self, layer: str) -> None:
        """Only the raw guidance values above the mean are allowed to change. Their values scale between 0.0 and
        maximum.

        v2 fix: v1 subtracted HALF THE RANGE, (max - min) / 2, not the mean, and multiplied by 2. After
        normalization that keeps only values above 0.5 of the maximum. Guidance values are usually very skewed (most
        are tiny), so v1 set almost every weight to 0. v2 does what the description says:
            new = max(G - mean, 0) * max / (max - mean)     ->  values from 0 to max, only above the mean
        The v1 behaviour is still available as temperature "icy_midrange".

        Args:
            layer (str): The name of the layer to adjust.

        Returns:
            None
        """
        g = self.guidance_matrix[layer]
        mean, maximum = g.mean(), torch.amax(g)
        if maximum > mean:
            self.guidance_matrix[layer] = torch.clamp(g - mean, min=0) * (maximum / (maximum - mean))
        else:
            self.guidance_matrix[layer] = torch.zeros_like(g)   # all values equal: none is above the mean

    def adjust_temperature_icy_midrange(self, layer: str) -> None:
        """The v1 "icy" (kept unchanged so old results can be reproduced): keeps values above (max - min) / 2,
        multiplied by 2. Negative results are set to 0 by apply_temperature.

        Args:
            layer (str): The name of the layer to adjust.

        Returns:
            None
        """
        slope = 1
        intercept = (
            torch.amax(self.guidance_matrix[layer])
            - torch.amin(self.guidance_matrix[layer])
        ) / 2
        self.guidance_matrix[layer] = (
            self.guidance_matrix[layer] * slope - intercept
        ) * 2

    def adjust_temperature_chilly(self, layer: str) -> None:
        """All guidance values are scaled between zero and maximum. This is a different way to enforce zero.

        Args:
            layer (str): The name of the layer to adjust.

        Returns:
            None
        """
        slope = 1
        intercept = torch.amin(self.guidance_matrix[layer])
        self.guidance_matrix[layer] = self.guidance_matrix[layer] * slope - intercept

    def adjust_temperature_room(self, layer: str) -> None:
        """If room temperature is selected, parameter values are not changed. This is the default.

        Args:
            layer (str): The name of the layer to adjust.

        Returns:
            None
        """
        pass  # Do nothing

    def adjust_temperature_warm(self, layer: str) -> None:
        """
        More freedom is given for parameter changes.
        Computes 0.5 * G + (max - min) / 2: for a normalized matrix, values go from 0.5 to 1.0.
        (The v1 text said "begin with the mean of the guidance values"; the code begins at half of the range.)

        Args:
            layer (str): The name of the layer to adjust.

        Returns:
            None
        """
        slope = 0.5
        intercept = (
            -(
                torch.amax(self.guidance_matrix[layer])
                - torch.amin(self.guidance_matrix[layer])
            )
            / 2
        )
        self.guidance_matrix[layer] = self.guidance_matrix[layer] * slope - intercept

    def adjust_temperature_evaporating(self, layer: str) -> None:
        """
        This is the least restricted form of guidance.
        Computes 0.25 * G + (max - min): for a normalized matrix, values go from 1.0 to 1.25, so every update is
        kept and the largest ones are made up to 25% bigger.
        (The v1 text said it begins "with the fourth quantile of the guiding matrix".)

        Args:
            layer (str): The name of the layer to adjust.

        Returns:
            None
        """
        slope = 0.25
        intercept = -(
            torch.amax(self.guidance_matrix[layer])
            - torch.amin(self.guidance_matrix[layer])
        )
        self.guidance_matrix[layer] = self.guidance_matrix[layer] * slope - intercept

    def apply_temperature(self) -> None:
        """
        Applies temperature adjustments to the guide layers.

        Raises:
            ValueError: If the given temperature is not defined in the temperature_mapping.

        Returns:
            None
        """
        for layer in self.guidance_matrix:
            if self.slope is None or self.intercept is None:
                self.temperature_mapping[self.temperature](layer)
            else:
                self.guidance_matrix[layer] = (
                    self.guidance_matrix[layer] * self.slope - self.intercept
                )
            self.guidance_matrix[layer] = torch.where(
                self.guidance_matrix[layer] < 0, 0, self.guidance_matrix[layer]
            )

    @staticmethod
    def percentile(t: torch.tensor, q: float) -> Union[int, float]:
        """Return the ``q``-th percentile of the flattened input tensor's data.

        CAUTION:
         * Needs PyTorch >= 1.1.0, as ``torch.kthvalue()`` is used.
         * Values are not interpolated, which corresponds to ``numpy.percentile(..., interpolation="nearest")``.

        Args:
            t (torch.tensor): Input tensor.
            q (float): Percentile to compute, which must be between 0 and 100 inclusive.

        Returns:
            Resulting value (scalar).

        Notes:
            ``kthvalue()`` works one-based, i.e. the first sorted value indeed corresponds to k=1, not k=0!
            Use float(q) instead of q directly, so that ``round()`` returns an integer, even if q is a np.float32.

        Credit: https://gist.github.com/sailfish009/28b54c8aa6398148a6358b8f03c0b611
        """
        k = 1 + round(0.01 * float(q) * (t.numel() - 1))
        result = t.view(-1).kthvalue(k).values.item()
        return result

    @staticmethod
    def zero_to_max_normalized(sum_diff: torch.Tensor) -> torch.Tensor:
        min_ls = torch.min(sum_diff)
        max_ls = torch.max(sum_diff)
        spread = max_ls - min_ls
        if spread > 0:
            return (sum_diff - min_ls) / spread
        else:
            return sum_diff

    @staticmethod
    def normalized_values(sum_diff: torch.Tensor) -> torch.Tensor:
        max_ls = torch.max(sum_diff)
        if max_ls > 0:
            return sum_diff / max_ls
        else:
            return sum_diff

    def raw(self):
        pass  # Do nothing

    def zero_enforced(self) -> None:
        for layer in self.guidance_matrix:
            self.guidance_matrix[layer] -= torch.min(self.guidance_matrix[layer])

    def zero_enforced_and_normalized(self) -> None:
        for layer in self.guidance_matrix:
            self.guidance_matrix[layer] = self.zero_to_max_normalized(
                self.guidance_matrix[layer]
            )

    def normalized(self) -> None:
        for layer in self.guidance_matrix:
            self.guidance_matrix[layer] = self.normalized_values(
                self.guidance_matrix[layer]
            )

    def apply_focus(self) -> None:
        self.focus_mapping[self.focus]()

    def apply_focus_and_temperature(self) -> GuidanceMatrix:
        """Applies focus and temperature to the guidance matrix.

        This method applies focus and temperature to the guidance matrix by calling the `apply_focus` and
        `apply_temperature` methods. If the flag `should_save_guidance` is set to `True`, the guidance matrix is saved
        to the file 'guidance_matrix.pt' using the torch.save() function.

        v2: warns if the matrix was already adjusted before (adjusting twice compounds the two adjustments; for
        example "icy" then "freezing" on the same matrix turned every value into 1 in v1).

        Returns:
            The guidance matrix after applying focus and temperature.
        """
        previous = self._previous_adjustment
        if previous is not None:
            warnings.warn(
                f"This guidance matrix was already adjusted ({previous}). Adjusting it again applies both "
                f"adjustments one after the other. Reload the raw matrix, or use inplace=False, to adjust it once.",
                stacklevel=3,
            )
        self.apply_focus()
        self.apply_temperature()
        label = f"focus={self.focus.value}, temperature={self.temperature.value}"
        for layer in self.guidance_matrix:
            try:
                self.guidance_matrix[layer]._gtl_adjusted = label
            except AttributeError:
                pass
        if self.should_save_guidance:
            torch.save(self.guidance_matrix, "guidance_matrix.pt")
        return self.guidance_matrix

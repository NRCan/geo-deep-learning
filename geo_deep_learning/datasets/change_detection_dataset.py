import logging
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio as rio
import torch
from torch import Tensor

from geo_deep_learning.datasets.csv_dataset import CSVDataset
from geo_deep_learning.utils.tensors import normalization, standardization

logger = logging.getLogger(__name__)


class ChangeDetectionDataset(CSVDataset):
    """

    Change Detection Dataset base class.
    Loads geospatial image and mask patches from csv files.

    Dataset format:

    * images are composed of arbitrary number of bands
    ** By default, the post-image is the input and the pre-image is additional input
       (``image_pre``).
    * Masks are single-band images with binary change values (0=no change, 1=change).
    * images and masks are stored in separate folders as

    * csv files contain the path part for each association as PRE / POST / LABEL
        e.g. 'image/pre_0.tif;image/post_0.tif;label/0_lbl.tif'

    * csv files may contain additional columns for other metadata
                e.g. 'image/pre_0.tif;image/post_0.tif;label/0_lbl.tif;aoi_id'

    * CSV files do not need split-specific names (e.g. ``trn.csv``, ``val.csv``,
      ``tst.csv``).

    root_directory
    ├───data
    │   ├───image
    │   │       pre_0.tif
    │   │       post_0.tif
    │   │       pre_1.tif
    │   │       post_1.tif
    │   ├───label
    │           0_lbl.tif
    │           1_lbl.tif
    ├───pre_post_association.csv
    """

    def __init__(
        self,
        csv_root_folder: str,
        patches_root_folder: str,
        split_or_csv_file_name: str = None,
        norm_stats: dict[str, list[float]] | None = None,
    ) -> None:
        super().__init__(
            csv_root_folder, patches_root_folder, split_or_csv_file_name, norm_stats
        )

    def _get_csv_path(self) -> Path:
        """Resolve the CSV path, accepting either a split name or a file name."""
        file_name = self.split if self.split.endswith(".csv") else f"{self.split}.csv"
        csv_path = Path(self.csv_root_folder) / file_name
        if not csv_path.exists():
            msg = f"CSV file {csv_path} not found."
            raise FileNotFoundError(msg)
        return csv_path

    def _load_files(self) -> list[dict[str, str]]:
        """
        Load image (pre - post) and mask paths from csv files.
        Return image-pre, image-post, and mask paths from the CSV rows.
        """
        csv_path = self._get_csv_path()
        df_csv = pd.read_csv(csv_path, header=None, sep=";")
        if len(df_csv.columns) == 1:
            msg = (
                "CSV file must contain at least three columns: "
                "image_pre;image_post;mask_path"
            )
            raise ValueError(msg)

        return [
            {
                "image_pre": Path(self.patches_root_folder) / img_pre,
                "image": Path(self.patches_root_folder) / img,
                "mask": Path(self.patches_root_folder) / lbl,
            }
            for img_pre, img, lbl in df_csv[[0, 1, 2]].itertuples(index=False)
        ]

    # ----------------------------------------------------------------------
    # Dataset protocol
    # ----------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        """
        Return the image and mask tensors for the given index.

        Args:
            index (int): index of the sample to return

        Returns:
            dict[str, Tensor]: image, mask and associated metadata tensors

        """
        image_pre, image_post, common_mask_tensor, image_pre_name, image_post_name = (
            self._load_image(index)
        )
        image_pre = self._apply_common_mask_to_tensor(common_mask_tensor, image_pre)
        image_post = self._apply_common_mask_to_tensor(common_mask_tensor, image_post)

        mask, mask_name = self._load_mask(index)
        mask = self._apply_common_mask_to_tensor(common_mask_tensor, mask)

        image_post, image_pre, mean, std = self._normalize_and_standardize(
            image_post, image_pre
        )

        return {
            "image": image_post,
            "image_pre": image_pre,
            "mask": mask,
            "image_pre_name": image_pre_name,
            "image_name": image_post_name,
            "mask_name": mask_name,
            "mean": mean,
            "std": std,
        }

    def _normalize_and_standardize(
        self, image_post: Tensor, image_pre: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        image_pre, image_post = normalization(image_pre), normalization(image_post)
        mean = torch.tensor(self.norm_stats["mean"], dtype=torch.float32).view(-1, 1, 1)
        std = torch.tensor(self.norm_stats["std"], dtype=torch.float32).view(-1, 1, 1)

        image_pre = standardization(image_pre, mean, std)
        image_post = standardization(image_post, mean, std)
        return image_post, image_pre, mean, std

    # ----------------------------------------------------------------------
    # Image / label loaders
    # ----------------------------------------------------------------------

    def _load_image(self, index: int) -> tuple[Tensor, Tensor, Tensor, str, str]:
        """
        Load pre/post images and compute their common validity mask.

        Returns:
            image_pre, image_post, common_mask (``[1, H, W]`` bool), pre_name, post_name

        """
        data_at_index = self.files[index]
        image_pre = data_at_index["image_pre"]
        image_post = data_at_index["image"]
        image_pre_name = Path(image_pre).name
        image_post_name = Path(image_post).name

        image_pre_tensor, pre_data_mask = self.convert_tif_to_tensor(image_pre)
        image_post_tensor, post_data_mask = self.convert_tif_to_tensor(image_post)

        if pre_data_mask is not None and post_data_mask is not None:
            # Common mask = areas where both the pre and post data masks are valid.
            common_mask = (pre_data_mask == 1) & (post_data_mask == 1)
            common_mask_tensor = torch.from_numpy(common_mask).unsqueeze(0)
        else:
            # No data mask available: consider every pixel valid.
            height, width = image_pre_tensor.shape[1], image_pre_tensor.shape[2]
            common_mask_tensor = torch.ones((1, height, width), dtype=torch.bool)

        return (
            image_pre_tensor,
            image_post_tensor,
            common_mask_tensor,
            image_pre_name,
            image_post_name,
        )

    @staticmethod
    def _apply_common_mask_to_tensor(
        common_mask_tensor: Tensor,
        in_image_tensor: Tensor,
        fill_value: float = np.nan,
    ) -> Tensor:
        """Fill pixels outside the common validity mask with *fill_value* (in place)."""
        return in_image_tensor.masked_fill_(~common_mask_tensor, fill_value)

    @staticmethod
    def _read_image_and_get_no_data(
        path: str, in_dtype: np.dtype
    ) -> tuple[np.ndarray, np.ndarray]:
        """Read image and return array and no data mask (0 = no data; 1 = data)."""
        with rio.open(path) as src:
            arr = src.read().astype(in_dtype)  # shape (C, H, W)
            mask = ~np.isnan(arr[0, :, :])
        return arr, mask

    def convert_tif_to_tensor(
        self, in_image: str, in_dtype: np.dtype = np.int32
    ) -> tuple[Tensor, np.ndarray]:
        """Read a GeoTIFF as a float tensor and return its no-data mask."""
        img_array, no_data_mask = self._read_image_and_get_no_data(
            in_image, in_dtype=in_dtype
        )
        img_as_tensor = torch.from_numpy(img_array).float()
        return img_as_tensor, no_data_mask

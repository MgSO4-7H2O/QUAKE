import abc
from abc import abstractmethod
from pathlib import Path
from typing import List, Union

import numpy as np
import torch

from quake.utils import download_url, extract_file, fvecs_to_tensor, ivecs_to_tensor, to_path

import h5py
import torch.nn.functional as F

DEFAULT_DOWNLOAD_DIR = Path("data/")


class Dataset(abc.ABC):
    url: str = None
    download_dir: Path = None
    metric: str = "l2"

    @abstractmethod
    def is_downloaded(self) -> bool:
        pass

    @abstractmethod
    def download(self, overwrite: bool = False):
        pass

    @abstractmethod
    def load_vectors(self) -> Union[np.ndarray, torch.Tensor]:
        pass

    @abstractmethod
    def load_queries(self) -> Union[np.ndarray, torch.Tensor]:
        pass

    @abstractmethod
    def load_ground_truth(self) -> Union[np.ndarray, torch.Tensor]:
        pass

    def load(self) -> List[Union[np.ndarray, torch.Tensor]]:
        return [self.load_vectors(), self.load_queries(), self.load_ground_truth()]


class Sift1m(Dataset):
    url = "ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz"

    def __init__(self, download_dir: Union[str, Path] = DEFAULT_DOWNLOAD_DIR):
        self.download_dir = to_path(download_dir)
        self.data_dir = self.download_dir / "sift"
        self.downloaded = False
        self.metric = "l2"

    def is_downloaded(self) -> bool:
        print(self.data_dir.absolute())
        base = self.data_dir / "sift_base.fvecs"
        query = self.data_dir / "sift_query.fvecs"
        gt = self.data_dir / "sift_groundtruth.ivecs"
        return base.exists() and query.exists() and gt.exists()

    def download(self, overwrite: bool = False):
        if not self.is_downloaded() or overwrite:
            download_file = download_url(self.url, output_dir=self.download_dir, overwrite=overwrite)
            extract_file(download_file, remove_input=False)
            self.downloaded = True

    def load_vectors(self) -> Union[np.ndarray, torch.Tensor]:
        return fvecs_to_tensor(self.data_dir / "sift_base.fvecs")

    def load_queries(self) -> Union[np.ndarray, torch.Tensor]:
        return fvecs_to_tensor(self.data_dir / "sift_query.fvecs")

    def load_ground_truth(self) -> Union[np.ndarray, torch.Tensor]:
        return ivecs_to_tensor(self.data_dir / "sift_groundtruth.ivecs")

class Deep10m(Dataset):
    url = "http://ann-benchmarks.com/deep-image-96-angular.hdf5"

    def __init__(self, download_dir: Union[str, Path] = DEFAULT_DOWNLOAD_DIR):
        self.download_dir = to_path(download_dir)
        self.hdf5_path = self.download_dir / "deep-image-96-angular.hdf5"
        self.downloaded = False
        self.metric = "ip"
    
    def is_downloaded(self) -> bool:
        return self.hdf5_path.exists()
    
    def download(self, overwrite: bool = False):
        if self.is_downloaded() and not overwrite:
            return
        download_file = download_url(self.url, output_dir=self.download_dir, overwrite=overwrite)
        extract_file(download_file, remove_input=False)
        self.downloaded = True
    
    def load_from_hdf5(self, dataset_name: str) -> torch.Tensor:
        print(f"From {self.hdf5_path.name} loading '{dataset_name}'...")
        with h5py.File(self.hdf5_path, "r") as f:
            dset = f[dataset_name]
            print(f"  -> data type: {dset.dtype}")
            numpy_array = dset[:]

        tensor = torch.from_numpy(numpy_array)
        print(f"Loaded '{dataset_name}': {tensor.shape}, PyTorch dtype: {tensor.dtype}")
        return tensor
    
    def load_vectors(self) -> torch.Tensor:
        vectors = self.load_from_hdf5("train")
        print("正在对基础向量进行L2归一化...")
        return F.normalize(vectors, p=2, dim=1)
    
    def load_queries(self) -> torch.Tensor:
        queries = self.load_from_hdf5("test")
        print("正在对查询向量进行L2归一化...")
        return F.normalize(queries, p=2, dim=1)
    
    def load_ground_truth(self) -> torch.Tensor:
        return self.load_from_hdf5("neighbors").to(torch.int64)

class Gist1M(Dataset):
    # dim 960
    url = "ftp://ftp.irisa.fr/local/texmex/corpus/gist.tar.gz"

    def __init__(self, download_dir: Union[str, Path] = DEFAULT_DOWNLOAD_DIR):
        self.download_dir = to_path(download_dir)
        self.data_dir = self.download_dir / "gist"
        self.metric = "l2"
        self.downloaded = False

    def is_downloaded(self) -> bool:
        print(self.data_dir.absolute())
        base = self.data_dir / "gist_base.fvecs"
        query = self.data_dir / "gist_query.fvecs"
        gt = self.data_dir / "gist_groundtruth.ivecs"
        return base.exists() and query.exists() and gt.exists()

    def download(self, overwrite: bool = False):
        if not self.is_downloaded() or overwrite:
            download_file = download_url(self.url, output_dir=self.download_dir, overwrite=overwrite)
            extract_file(download_file, remove_input=False)
            self.downloaded = True
    
    def load_vectors(self) -> Union[np.ndarray, torch.Tensor]:
        return fvecs_to_tensor(self.data_dir / "gist_base.fvecs")

    def load_queries(self) -> Union[np.ndarray, torch.Tensor]:
        return fvecs_to_tensor(self.data_dir / "gist_query.fvecs")

    def load_ground_truth(self) -> Union[np.ndarray, torch.Tensor]:
        return ivecs_to_tensor(self.data_dir / "gist_groundtruth.ivecs")

def load_dataset(
    name: str, download_dir: str = DEFAULT_DOWNLOAD_DIR, overwrite_download: bool = False
) -> List[Union[np.ndarray, torch.Tensor]]:
    if name.lower() == "sift1m":
        dataset = Sift1m(download_dir=download_dir)
    elif name.lower() == "deep10m":
        dataset = Deep10m(download_dir=download_dir)
    elif name.lower() == "gist1m":
        dataset = Gist1M(download_dir=download_dir)
    else:
        raise RuntimeError("Unimplemented dataset")

    dataset.download(overwrite=overwrite_download)
    return dataset.load()

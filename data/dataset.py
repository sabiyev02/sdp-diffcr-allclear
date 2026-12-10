import torch.utils.data as data
from torchvision import transforms
from PIL import Image
import os
import torch
import random
import numpy as np
import tifffile as tiff

# from .util.mask import (bbox2mask, brush_stroke_mask,
#                         get_irregular_mask, random_bbox, random_cropping_bbox)

IMG_EXTENSIONS = [
    '.jpg', '.JPG', '.jpeg', '.JPEG',
    '.png', '.PNG', '.ppm', '.PPM', '.bmp', '.BMP',
]


def is_image_file(filename):
    return any(filename.endswith(extension) for extension in IMG_EXTENSIONS)


def make_dataset(dir):
    if os.path.isfile(dir):
        images = [i for i in np.genfromtxt(
            dir, dtype=np.str, encoding='utf-8')]
    else:
        images = []
        assert os.path.isdir(dir), '%s is not a valid directory' % dir
        for root, _, fnames in sorted(os.walk(dir)):
            for fname in sorted(fnames):
                if is_image_file(fname):
                    path = os.path.join(root, fname)
                    images.append(path)

    return images


def pil_loader(path):
    return Image.open(path).convert('RGB')

class Sen2_MTC_New_Multi(data.Dataset):
    def __init__(self, data_root, mode='train'):
        self.data_root = data_root
        self.mode = mode
        self.filepair = []
        self.image_name = []

        if mode == 'train':
            self.tile_list = np.loadtxt(os.path.join(
                self.data_root, 'train.txt'), dtype=str)
        elif mode == 'val':
            self.data_augmentation = None
            self.tile_list = np.loadtxt(
                os.path.join(self.data_root, 'val.txt'), dtype=str)
        elif mode == 'test':
            self.data_augmentation = None
            self.tile_list = np.loadtxt(
                os.path.join(self.data_root, 'test.txt'), dtype=str)

        for tile in self.tile_list:
            image_name_list = [image_name.split('.')[0] for image_name in os.listdir(
                os.path.join(self.data_root, 'Sen2_MTC', tile, 'cloudless'))]
                

            for image_name in image_name_list:
                image_cloud_path0 = os.path.join(
                    self.data_root, 'Sen2_MTC', tile, 'cloud', image_name + '_0.tif')
                image_cloud_path1 = os.path.join(
                    self.data_root, 'Sen2_MTC', tile, 'cloud', image_name + '_1.tif')
                image_cloud_path2 = os.path.join(
                    self.data_root, 'Sen2_MTC', tile, 'cloud', image_name + '_2.tif')
                image_cloudless_path = os.path.join(
                    self.data_root, 'Sen2_MTC', tile, 'cloudless', image_name + '.tif')

                self.filepair.append(
                    [image_cloud_path0, image_cloud_path1, image_cloud_path2, image_cloudless_path])
                self.image_name.append(image_name)

        self.augment_rotation_param = np.random.randint(
            0, 4, len(self.filepair))
        self.augment_flip_param = np.random.randint(0, 3, len(self.filepair))
        self.index = 0

    def __getitem__(self, index):
        cloud_image_path0, cloud_image_path1, cloud_image_path2 = self.filepair[
            index][0], self.filepair[index][1], self.filepair[index][2]
        cloudless_image_path = self.filepair[index][3]

        image_cloud0 = self.image_read(cloud_image_path0)
        image_cloud1 = self.image_read(cloud_image_path1)
        image_cloud2 = self.image_read(cloud_image_path2)
        image_cloudless = self.image_read(cloudless_image_path)

        # return [image_cloud0, image_cloud1, image_cloud2], image_cloudless, self.image_name[index]
        ret = {}
        ret['gt_image'] = image_cloudless[:3, :, :]
        ret['cond_image'] = torch.cat([image_cloud0[:3, :, :], image_cloud1[:3, :, :], image_cloud2[:3, :, :]])
        ret['path'] = self.image_name[index]+".png"
        return ret

    def __len__(self):
        return len(self.filepair)

    def image_read(self, image_path):
        img = tiff.imread(image_path)
        img = (img / 1.0).transpose((2, 0, 1))

        if self.mode == 'train':
            if not self.augment_flip_param[self.index // 4] == 0:
                img = np.flip(img, self.augment_flip_param[self.index//4])
            if not self.augment_rotation_param[self.index // 4] == 0:
                img = np.rot90(
                    img, self.augment_rotation_param[self.index // 4], (1, 2))
            self.index += 1

        if self.index // 4 >= len(self.filepair):
            self.index = 0

        image = torch.from_numpy((img.copy())).float()
        image = image / 10000.0
        mean = torch.as_tensor([0.5, 0.5, 0.5, 0.5],
                               dtype=image.dtype, device=image.device)
        std = torch.as_tensor([0.5, 0.5, 0.5, 0.5],
                              dtype=image.dtype, device=image.device)
        if mean.ndim == 1:
            mean = mean.view(-1, 1, 1)
        if std.ndim == 1:
            std = std.view(-1, 1, 1)
        image.sub_(mean).div_(std)

        return image


class Sen2_MTC_New1(data.Dataset):
    def __init__(self, data_root, mode='train'):
        self.data_root = data_root
        self.mode = mode
        self.filepair = []
        self.image_name = []

        if mode == 'train':
            self.tile_list = np.loadtxt(os.path.join(
                self.data_root, 'train.txt'), dtype=str)
        elif mode == 'val':
            self.data_augmentation = None
            self.tile_list = np.loadtxt(
                os.path.join(self.data_root, 'val.txt'), dtype=str)
        elif mode == 'test':
            self.data_augmentation = None
            self.tile_list = np.loadtxt(
                os.path.join(self.data_root, 'test.txt'), dtype=str)

        for tile in self.tile_list:
            image_name_list = [image_name.split('.')[0] for image_name in os.listdir(
                os.path.join(self.data_root, 'Sen2_MTC', tile, 'cloudless'))]
                

            for image_name in image_name_list:
                image_cloud_path0 = os.path.join(
                    self.data_root, 'Sen2_MTC', tile, 'cloud', image_name + '_0.tif')
                image_cloud_path1 = os.path.join(
                    self.data_root, 'Sen2_MTC', tile, 'cloud', image_name + '_1.tif')
                image_cloud_path2 = os.path.join(
                    self.data_root, 'Sen2_MTC', tile, 'cloud', image_name + '_2.tif')
                image_cloudless_path = os.path.join(
                    self.data_root, 'Sen2_MTC', tile, 'cloudless', image_name + '.tif')

                self.filepair.append(
                    [image_cloud_path0, image_cloud_path1, image_cloud_path2, image_cloudless_path])
                self.image_name.append(image_name)

        self.augment_rotation_param = np.random.randint(
            0, 4, len(self.filepair))
        self.augment_flip_param = np.random.randint(0, 3, len(self.filepair))
        self.index = 0

    def __getitem__(self, index):
        cloud_image_path0, cloud_image_path1, cloud_image_path2 = self.filepair[
            index][0], self.filepair[index][1], self.filepair[index][2]
        cloudless_image_path = self.filepair[index][3]

        image_cloud0 = self.image_read(cloud_image_path0)
        image_cloud1 = self.image_read(cloud_image_path1)
        image_cloud2 = self.image_read(cloud_image_path2)
        image_cloudless = self.image_read(cloudless_image_path)

        # return [image_cloud0, image_cloud1, image_cloud2], image_cloudless, self.image_name[index]
        ret = {}
        ret['gt_image'] = image_cloudless[:3, :, :]
        if self.mode=="train":
            ret['cond_image'] = random.choice([image_cloud0, image_cloud1, image_cloud2])[:3, :, :]
        else:
            ret['cond_image'] = image_cloud0[:3, :, :]
        ret['path'] = self.image_name[index]+".png"
        return ret

    def __len__(self):
        return len(self.filepair)

    def image_read(self, image_path):
        img = tiff.imread(image_path)
        img = (img / 1.0).transpose((2, 0, 1))

        if self.mode == 'train':
            if not self.augment_flip_param[self.index // 4] == 0:
                img = np.flip(img, self.augment_flip_param[self.index//4])
            if not self.augment_rotation_param[self.index // 4] == 0:
                img = np.rot90(
                    img, self.augment_rotation_param[self.index // 4], (1, 2))
            self.index += 1

        if self.index // 4 >= len(self.filepair):
            self.index = 0

        image = torch.from_numpy((img.copy())).float()
        image = image / 10000.0
        mean = torch.as_tensor([0.5, 0.5, 0.5, 0.5],
                               dtype=image.dtype, device=image.device)
        std = torch.as_tensor([0.5, 0.5, 0.5, 0.5],
                              dtype=image.dtype, device=image.device)
        if mean.ndim == 1:
            mean = mean.view(-1, 1, 1)
        if std.ndim == 1:
            std = std.view(-1, 1, 1)
        image.sub_(mean).div_(std)

        return image

class Sen2_MTC_New2(data.Dataset):
    def __init__(self, data_root, mode='train'):
        self.data_root = data_root
        self.mode = mode
        self.filepair = []
        self.image_name = []

        if mode == 'train':
            self.tile_list = np.loadtxt(os.path.join(
                self.data_root, 'train.txt'), dtype=str)
        elif mode == 'val':
            self.data_augmentation = None
            self.tile_list = np.loadtxt(
                os.path.join(self.data_root, 'val.txt'), dtype=str)
        elif mode == 'test':
            self.data_augmentation = None
            self.tile_list = np.loadtxt(
                os.path.join(self.data_root, 'test.txt'), dtype=str)

        for tile in self.tile_list:
            image_name_list = [image_name.split('.')[0] for image_name in os.listdir(
                os.path.join(self.data_root, 'Sen2_MTC', tile, 'cloudless'))]
                

            for image_name in image_name_list:
                image_cloud_path0 = os.path.join(
                    self.data_root, 'Sen2_MTC', tile, 'cloud', image_name + '_0.tif')
                image_cloud_path1 = os.path.join(
                    self.data_root, 'Sen2_MTC', tile, 'cloud', image_name + '_1.tif')
                image_cloud_path2 = os.path.join(
                    self.data_root, 'Sen2_MTC', tile, 'cloud', image_name + '_2.tif')
                image_cloudless_path = os.path.join(
                    self.data_root, 'Sen2_MTC', tile, 'cloudless', image_name + '.tif')

                self.filepair.append(
                    [image_cloud_path0, image_cloud_path1, image_cloud_path2, image_cloudless_path])
                self.image_name.append(image_name)

        self.augment_rotation_param = np.random.randint(
            0, 4, len(self.filepair))
        self.augment_flip_param = np.random.randint(0, 3, len(self.filepair))
        self.index = 0

    def __getitem__(self, index):
        cloud_image_path0, cloud_image_path1, cloud_image_path2 = self.filepair[
            index][0], self.filepair[index][1], self.filepair[index][2]
        cloudless_image_path = self.filepair[index][3]

        image_cloud0 = self.image_read(cloud_image_path0)
        image_cloud1 = self.image_read(cloud_image_path1)
        image_cloud2 = self.image_read(cloud_image_path2)
        image_cloudless = self.image_read(cloudless_image_path)

        # return [image_cloud0, image_cloud1, image_cloud2], image_cloudless, self.image_name[index]
        ret = {}
        ret['gt_image'] = image_cloudless[:3, :, :]
        if self.mode=="train":
            ret['cond_image'] = torch.cat(random.sample((image_cloud0[:3, :, :], image_cloud1[:3, :, :], image_cloud2[:3, :, :]), 2))
        else:
            ret['cond_image'] = torch.cat([image_cloud0[:3, :, :], image_cloud1[:3, :, :]])
        ret['path'] = self.image_name[index]+".png"
        return ret

    def __len__(self):
        return len(self.filepair)

    def image_read(self, image_path):
        img = tiff.imread(image_path)
        img = (img / 1.0).transpose((2, 0, 1))

        if self.mode == 'train':
            if not self.augment_flip_param[self.index // 4] == 0:
                img = np.flip(img, self.augment_flip_param[self.index//4])
            if not self.augment_rotation_param[self.index // 4] == 0:
                img = np.rot90(
                    img, self.augment_rotation_param[self.index // 4], (1, 2))
            self.index += 1

        if self.index // 4 >= len(self.filepair):
            self.index = 0

        image = torch.from_numpy((img.copy())).float()
        image = image / 10000.0
        mean = torch.as_tensor([0.5, 0.5, 0.5, 0.5],
                               dtype=image.dtype, device=image.device)
        std = torch.as_tensor([0.5, 0.5, 0.5, 0.5],
                              dtype=image.dtype, device=image.device)
        if mean.ndim == 1:
            mean = mean.view(-1, 1, 1)
        if std.ndim == 1:
            std = std.view(-1, 1, 1)
        image.sub_(mean).div_(std)

        return image

class InpaintDataset(data.Dataset):
    def __init__(self, data_root, mask_config={}, data_len=-1, image_size=[256, 256], loader=pil_loader):
        imgs = make_dataset(data_root)
        if data_len > 0:
            self.imgs = imgs[:int(data_len)]
        else:
            self.imgs = imgs
        self.tfs = transforms.Compose([
            transforms.Resize((image_size[0], image_size[1])),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        self.loader = loader
        self.mask_config = mask_config
        self.mask_mode = self.mask_config['mask_mode']
        self.image_size = image_size

    def __getitem__(self, index):
        ret = {}
        path = self.imgs[index]
        img = self.tfs(self.loader(path))
        mask = self.get_mask()
        cond_image = img*(1. - mask) + mask*torch.randn_like(img)
        mask_img = img*(1. - mask) + mask

        ret['gt_image'] = img
        ret['cond_image'] = cond_image
        ret['mask_image'] = mask_img
        ret['mask'] = mask
        ret['path'] = path.rsplit("/")[-1].rsplit("\\")[-1]
        return ret

    def __len__(self):
        return len(self.imgs)

    def get_mask(self):
        if self.mask_mode == 'bbox':
            mask = bbox2mask(self.image_size, random_bbox())
        elif self.mask_mode == 'center':
            h, w = self.image_size
            mask = bbox2mask(self.image_size, (h//4, w//4, h//2, w//2))
        elif self.mask_mode == 'irregular':
            mask = get_irregular_mask(self.image_size)
        elif self.mask_mode == 'free_form':
            mask = brush_stroke_mask(self.image_size)
        elif self.mask_mode == 'hybrid':
            regular_mask = bbox2mask(self.image_size, random_bbox())
            irregular_mask = brush_stroke_mask(self.image_size, )
            mask = regular_mask | irregular_mask
        elif self.mask_mode == 'file':
            pass
        else:
            raise NotImplementedError(
                f'Mask mode {self.mask_mode} has not been implemented.')
        return torch.from_numpy(mask).permute(2, 0, 1)


class UncroppingDataset(data.Dataset):
    def __init__(self, data_root, mask_config={}, data_len=-1, image_size=[256, 256], loader=pil_loader):
        imgs = make_dataset(data_root)
        if data_len > 0:
            self.imgs = imgs[:int(data_len)]
        else:
            self.imgs = imgs
        self.tfs = transforms.Compose([
            transforms.Resize((image_size[0], image_size[1])),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        self.loader = loader
        self.mask_config = mask_config
        self.mask_mode = self.mask_config['mask_mode']
        self.image_size = image_size

    def __getitem__(self, index):
        ret = {}
        path = self.imgs[index]
        img = self.tfs(self.loader(path))
        mask = self.get_mask()
        cond_image = img*(1. - mask) + mask*torch.randn_like(img)
        mask_img = img*(1. - mask) + mask

        ret['gt_image'] = img
        ret['cond_image'] = cond_image
        ret['mask_image'] = mask_img
        ret['mask'] = mask
        ret['path'] = path.rsplit("/")[-1].rsplit("\\")[-1]
        return ret

    def __len__(self):
        return len(self.imgs)

    def get_mask(self):
        if self.mask_mode == 'manual':
            mask = bbox2mask(self.image_size, self.mask_config['shape'])
        elif self.mask_mode == 'fourdirection' or self.mask_mode == 'onedirection':
            mask = bbox2mask(self.image_size, random_cropping_bbox(
                mask_mode=self.mask_mode))
        elif self.mask_mode == 'hybrid':
            if np.random.randint(0, 2) < 1:
                mask = bbox2mask(self.image_size, random_cropping_bbox(
                    mask_mode='onedirection'))
            else:
                mask = bbox2mask(self.image_size, random_cropping_bbox(
                    mask_mode='fourdirection'))
        elif self.mask_mode == 'file':
            pass
        else:
            raise NotImplementedError(
                f'Mask mode {self.mask_mode} has not been implemented.')
        return torch.from_numpy(mask).permute(2, 0, 1)


class ColorizationDataset(data.Dataset):
    def __init__(self, data_root, data_flist, data_len=-1, image_size=[224, 224], loader=pil_loader):
        self.data_root = data_root
        flist = make_dataset(data_flist)
        if data_len > 0:
            self.flist = flist[:int(data_len)]
        else:
            self.flist = flist
        self.tfs = transforms.Compose([
            transforms.Resize((image_size[0], image_size[1])),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        self.loader = loader
        self.image_size = image_size

    def __getitem__(self, index):
        ret = {}
        file_name = str(self.flist[index]).zfill(5) + '.png'

        img = self.tfs(self.loader(
            '{}/{}/{}'.format(self.data_root, 'color', file_name)))
        cond_image = self.tfs(self.loader(
            '{}/{}/{}'.format(self.data_root, 'gray', file_name)))

        ret['gt_image'] = img
        ret['cond_image'] = cond_image
        ret['path'] = file_name
        return ret

    def __len__(self):
        return len(self.flist)

if __name__=='__main__':
    import numpy as np
    def get_rgb_tensor(image):
        image = image*0.5+0.5
        rgb = image[:3, :, :]
        rgb = rgb - torch.min(rgb)

        # treat saturated images, scale values
        if torch.max(rgb) == 0:
            rgb = 255 * torch.ones_like(rgb)
        else:
            rgb = 255 * (rgb / torch.max(rgb))

        rgb = rgb.type(torch.uint8)

        # return rgb.float()
        return rgb.permute(1, 2, 0).contiguous()
    def get_rgb(image):
        image = image.mul(0.5).add_(0.5)
        image = image.squeeze()
        image = image.mul(10000).add_(0.5).clamp_(0, 10000)
        image = image.permute(1, 2, 0).cpu().detach().numpy()
        image = image.astype(np.uint16)

        r = image[:, :, 0]
        g = image[:, :, 1]
        b = image[:, :, 2]

        r = np.clip(r, 0, 2000)
        g = np.clip(g, 0, 2000)
        b = np.clip(b, 0, 2000)

        rgb = np.dstack((r, g, b))
        rgb = rgb - np.nanmin(rgb)

        if np.nanmax(rgb) == 0:
            rgb = 255 * np.ones_like(rgb)
        else:
            rgb = 255 * (rgb / np.nanmax(rgb))

        rgb[np.isnan(rgb)] = np.nanmean(rgb)
        rgb = rgb.astype(np.uint8)

        return rgb
    for ret in Sen2_MTC_New("datasets", "val"):
        # if ret["path"] == "T34TDT_R036_69.png":
        #     img = ret['gt_image'].permute(1, 2, 0)[:, :, :3]
        #     img = img.clamp_(*(-1, 1)).numpy()
        #     # img = ((img+1) * 127.5).round()
        #     img = img*10000
        #     img = img.astype(np.uint8)
        #     Image.fromarray(img).save("gt.png")
        # import time
        # t1 = time.time()
        # img = get_rgb_tensor(ret['gt_image'])
        # delta = time.time()-t1
        # print(delta)
        Image.fromarray(((ret['cond_image']*0.5+0.5)*255).permute(1, 2, 0).numpy().astype(np.uint8)).save("cond.png")
        break



# ---------------------------------------------------------------------------
# AllClear dataset for DiffCR (with optional Sentinel-1)
#
# Paste this whole block at the END of data/dataset.py.
# Needs:  pip install rasterio
#
# It reads AllClear's own metadata JSON (e.g. train_tx3_s2-s1_100pct.json) and
# the per-ROI .tif files from AllClear's download.py (data_root/<roi_id>/...).
# Samples whose files are not on disk are skipped, so a partial download works.
#
# Returns what DiffCR's Palette model expects:
#   gt_image   : 3 x H x W            target S2 RGB, in [-1, 1]
#   cond_image : 9 x H x W            3 cloudy S2 RGB dates          (use_sar=False)
#                15 x H x W           + 3 S1 dates x (VV, VH)        (use_sar=True)
#   path       : file name used when saving test outputs
# ---------------------------------------------------------------------------
import json
import random
from datetime import datetime

try:
    import rasterio
    from rasterio.windows import Window
except ImportError:
    rasterio = None


class AllClearDiffCR(data.Dataset):
    S2_RGB_BANDS = [4, 3, 2]   # rasterio band numbers (1-based) of B4, B3, B2 in AllClear's 13-band s2_toa
    S1_BANDS = [1, 2]          # VV, VH

    def __init__(self, data_root, metadata_json, mode='train', use_sar=True,
                 tx=3, crop_size=256, max_diff_days=2, max_samples=None):
        if rasterio is None:
            raise ImportError("AllClearDiffCR needs rasterio: pip install rasterio")
        self.data_root = data_root
        self.mode = mode
        self.use_sar = use_sar
        self.tx = tx
        self.crop = crop_size
        self.max_diff = max_diff_days

        with open(metadata_json) as f:
            meta = json.load(f)

        # keep only samples that have tx inputs, a target, and all files present locally
        self.samples = []
        skipped = 0
        for key, s in meta.items():
            roi = s["roi"][0]
            if len(s.get("s2_toa", [])) != tx or not s.get("target"):
                skipped += 1
                continue
            s2 = [(t, self._local(p, roi)) for t, p in s["s2_toa"]]
            tgt = [(t, self._local(p, roi)) for t, p in s["target"][:1]]
            # S1 files are checked even when use_sar=False, so the baseline and the
            # SAR model always train and test on exactly the same samples
            s1 = [(t, self._local(p, roi)) for t, p in s.get("s1", [])]
            files = [p for _, p in s2 + tgt + s1]
            if not all(os.path.exists(p) for p in files):
                skipped += 1
                continue
            self.samples.append({"id": key, "roi": roi, "s2": s2, "s1": s1, "target": tgt[0]})
            if max_samples is not None and len(self.samples) >= max_samples:
                break
        print(f"[AllClearDiffCR:{mode}] {len(self.samples)} samples usable, {skipped} skipped (missing files)")

    # ---- paths -----------------------------------------------------------
    def _local(self, fpath, roi):
        """Map the absolute path stored in AllClear's JSON onto data_root/<roi>/..."""
        fpath = "/" + fpath.replace("\\", "/").lstrip("/")   # works for relative and absolute JSON paths
        marker = f"/{roi}/"
        if marker in fpath:
            return os.path.join(self.data_root, fpath[fpath.index(marker) + 1:])
        return os.path.join(self.data_root, os.path.basename(fpath))

    # ---- reading ---------------------------------------------------------
    def _read(self, fpath, bands):
        """Center-crop crop x crop pixels (AllClear tiles have NaN borders)."""
        with rasterio.open(fpath) as src:
            off_x = src.width // 2 - self.crop // 2
            off_y = src.height // 2 - self.crop // 2
            arr = src.read(bands, window=Window(off_x, off_y, self.crop, self.crop))
        return torch.from_numpy(arr.astype(np.float32))

    def _s2(self, fpath):
        img = self._read(fpath, self.S2_RGB_BANDS)
        img = torch.nan_to_num(img, nan=0.0)
        img = torch.clamp(img, 0, 10000) / 10000.0          # reflectance, same as AllClear
        return img * 2 - 1                                  # -> [-1, 1] for diffusion

    def _s1(self, fpath):
        img = self._read(fpath, self.S1_BANDS)              # dB values
        nan = torch.isnan(img)
        img[0] = torch.clamp(img[0] + 25.0, 0, 25.0) / 25.0      # VV: [-25, 0] dB -> [0, 1]  (AllClear default)
        img[1] = torch.clamp(img[1] + 32.5, 0, 32.5) / 32.5      # VH: [-32.5, 0] dB -> [0, 1]
        img = img * 2 - 1                                   # -> [-1, 1]
        img[nan] = 0.0
        return img

    @staticmethod
    def _time(t):
        return datetime.strptime(t, "%Y-%m-%d %H:%M:%S")

    # ---- one sample ------------------------------------------------------
    def __getitem__(self, index):
        s = self.samples[index]

        s2_items = sorted(s["s2"], key=lambda x: self._time(x[0]))
        s2_times = [self._time(t) for t, _ in s2_items]
        s2_imgs = [self._s2(p) for _, p in s2_items]
        gt = self._s2(s["target"][1])

        images = s2_imgs + [gt]
        n_s1_present = 0
        if self.use_sar:
            # one S1 slot per S2 date; take the closest S1 within max_diff days; missing slot = zeros
            slots = [None] * self.tx
            best = [None] * self.tx
            for t, p in s["s1"]:
                diffs = [abs(self._time(t) - st) for st in s2_times]
                j = int(np.argmin(diffs))
                if diffs[j].days <= self.max_diff and (best[j] is None or diffs[j] < best[j]):
                    slots[j], best[j] = p, diffs[j]
            s1_imgs = []
            for p in slots:
                if p is None:
                    s1_imgs.append(torch.zeros(2, self.crop, self.crop))
                else:
                    s1_imgs.append(self._s1(p))
                    n_s1_present += 1
            images = images + s1_imgs

        # same random flip / rotation for every image of the sample
        if self.mode == 'train':
            k = random.randint(0, 3)
            flip = random.random() < 0.5
            out = []
            for im in images:
                im = torch.rot90(im, k, dims=(1, 2))
                if flip:
                    im = torch.flip(im, dims=(2,))
                out.append(im)
            images = out

        s2_imgs, gt = images[:self.tx], images[self.tx]
        cond = list(s2_imgs)
        if self.use_sar:
            cond += images[self.tx + 1:]

        return {
            'gt_image': gt.contiguous(),                          # 3 x H x W
            'cond_image': torch.cat(cond, dim=0).contiguous(),    # 9 or 15 x H x W
            'path': f"{s['roi']}_{s['id']}.png",
            'n_s1_present': n_s1_present,                         # for analysis only; the model ignores it
        }

    def __len__(self):
        return len(self.samples)
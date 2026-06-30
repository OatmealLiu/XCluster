import json
import logging
import os
from PIL import Image
from tqdm import tqdm
from icrawler.builtin import BingImageCrawler, GoogleImageCrawler


def process_image_to_jpg(input_path, output_path, resolution=512):
    """
    Convert and resize the image to JPG format with max dimension of 512.

    Parameters:
    - input_path (str): Path to the source image.
    - output_path (str): Path to save the processed JPG image.

    Returns:
    None
    """

    with Image.open(input_path) as img:
        img = img.convert("RGB")

        aspect_ratio = img.width / img.height

        if img.width > img.height:
            new_width = resolution
            new_height = int(new_width / aspect_ratio)
        else:
            new_height = resolution
            new_width = int(new_height * aspect_ratio)

        img_resized = img.resize((new_width, new_height), resample=Image.LANCZOS)

        img_resized.save(output_path, "JPEG")


def crawl_the_text(save_dir, num_rounds=1, prompt="cute dogs", max_num=10):
    for idx in range(num_rounds):
        os.makedirs(f"{save_dir}/bing/search_{idx}", exist_ok=True)

        print(f"##### Bing Processing {idx} ({prompt}) #####")
        bing_crawler = BingImageCrawler(
            feeder_threads=2,
            parser_threads=4,
            downloader_threads=16,
            storage={
                "root_dir": f"{save_dir}/bing/search_{idx}"
            },
        )
        bing_crawler.crawl(keyword=prompt, max_num=max_num)



def release(save_dir, num_rounds=1, prompt="hello mama", max_num=10):
    for idx in range(num_rounds):
        bing_files   = sorted(os.listdir(f"{save_dir}/bing/search_{idx}"))

        os.makedirs(f"{save_dir}/processed_bing/search_{idx}", exist_ok=True)

        for image_idx, image in enumerate(bing_files):
            process_image_to_jpg(
                f"{save_dir}/bing/search_{idx}/{image}",
                f"{save_dir}/processed_bing/search_{idx}/{image.split('.')[0]}.jpg",
            )


def rename_images(folder_path):
    files = os.listdir(folder_path)

    jpg_files = [f for f in files if f.endswith('.jpg') or f.endswith('.jpeg')]

    jpg_files.sort()

    for idx, filename in enumerate(jpg_files):
        new_filename = f"image_{idx}.jpg"
        old_file_path = os.path.join(folder_path, filename)
        new_file_path = os.path.join(folder_path, new_filename)

        os.rename(old_file_path, new_file_path)
        print(f"Renamed {filename} to {new_filename}")


if __name__ == "__main__":
    save_dir = "datasets/generated/"
    prompt = "hello mama"

    crawl_the_text(save_dir, num_rounds=1, prompt=prompt, max_num=100)
    release(save_dir, num_rounds=1, prompt=prompt, max_num=100)

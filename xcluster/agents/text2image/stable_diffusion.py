from torch import autocast
import sys
import torch
from diffusers import DiffusionPipeline
from diffusers import StableDiffusionPipeline, EulerDiscreteScheduler, DPMSolverMultistepScheduler
from diffusers import StableDiffusion3Pipeline
import numpy as np




GEN_SETTING = {
    'batch_size': 1,
    'inference_steps': 40,
    'neg_prompt': "unrealistic, disfigured, ugly, bad, immature, digital art, cartoon, anime, painting, bad anatomy, "
                  "deformed body parts, "
                  "low quality, worst quality, bad hands, blur, low resolution, missing fingers, extra digit, "
                  "fewer digits, cropped, duplicate, extra legs, long body"
}


def dummy_checker(images, **kwargs):
    return images, [False] * len(images)


SDXL_ZOO = {
    "sdxl": {'generator': "stabilityai/stable-diffusion-xl-base-1.0",
             'refiner': "stabilityai/stable-diffusion-xl-refiner-1.0"},
}

SD_ZOO = {
    "sd3-m": "stabilityai/stable-diffusion-3-medium-diffusers",
    "sd2-1": "stabilityai/stable-diffusion-2-1",
    "sd2":   "stabilityai/stable-diffusion-2",
    "sd1-5": "runwayml/stable-diffusion-v1-5",
}


class StableDiffusionXL:
    def __init__(
            self,
            model_tag,
            device,
            n_images,
            safe_checker=False
    ):
        self.base = DiffusionPipeline.from_pretrained(
            SDXL_ZOO[model_tag]['generator'],
            torch_dtype=torch.float16,
            use_safetensors=True,
            variant="fp16"
        ).to(device)
        self.base.set_progress_bar_config(disable=True)
        if not safe_checker:
            self.base.safety_checker = dummy_checker

        self.refiner = DiffusionPipeline.from_pretrained(
            SDXL_ZOO[model_tag]['refiner'],
            text_encoder_2=self.base.text_encoder_2,
            vae=self.base.vae,
            torch_dtype=torch.float16,
            use_safetensors=True,
            variant="fp16",
        ).to(device)
        self.refiner.set_progress_bar_config(disable=True)
        if not safe_checker:
            self.refiner.safety_checker = dummy_checker

        self.high_noise_frac = 0.8
        self.inference_steps = GEN_SETTING['inference_steps']
        self.n_images = n_images
        self.neg_prompt = [GEN_SETTING['neg_prompt']] * GEN_SETTING['batch_size']

    def set_n_images(self, n_images):
        self.n_images = n_images

    @torch.no_grad()
    def generate_images(self, prompt):
        torch.cuda.empty_cache()
        images = self.base(
            prompt,
            negative_prompt=self.neg_prompt,
            num_inference_steps=self.inference_steps,
            num_images_per_prompt=self.n_images,
            denoising_end=self.high_noise_frac,
            output_type="latent",
        ).images
        images = self.refiner(
            prompt=prompt,
            negative_prompt=self.neg_prompt,
            num_inference_steps=self.inference_steps,
            num_images_per_prompt=self.n_images,
            denoising_start=self.high_noise_frac,
            image=images,
        ).images
        return images


class StableDiffusion:
    def __init__(
            self,
            model_tag,
            device,
            n_images,
            safe_checker=False
    ):
        self.model_tag = model_tag
        if model_tag == 'sd3-m':
            self.dm = StableDiffusion3Pipeline.from_pretrained(
                "stabilityai/stable-diffusion-3-medium-diffusers",
                torch_dtype=torch.float16
            )
            self.dm = self.dm.to(device)
        elif model_tag == 'sd2-1':
            self.dm = StableDiffusionPipeline.from_pretrained(
                SD_ZOO[model_tag],
                torch_dtype=torch.float16,
                use_safetensors=True,
            )
            self.dm.scheduler = DPMSolverMultistepScheduler.from_config(self.dm.scheduler.config)
            self.dm = self.dm.to(device)
        elif model_tag == 'sd2':
            scheduler = EulerDiscreteScheduler.from_pretrained(SD_ZOO[model_tag], subfolder="scheduler")
            self.dm = StableDiffusionPipeline.from_pretrained(
                SD_ZOO[model_tag],
                scheduler=scheduler,
                torch_dtype=torch.float16,
                use_safetensors=True
            ).to(device)
        else:
            self.dm = StableDiffusionPipeline.from_pretrained(
                SD_ZOO[model_tag],
                torch_dtype=torch.float16,
                use_safetensors=True
            ).to(device)

        self.dm.set_progress_bar_config(disable=True)
        if not safe_checker:
            self.dm.safety_checker = dummy_checker

        self.inference_steps = GEN_SETTING['inference_steps']
        self.n_images = n_images
        self.neg_prompt = GEN_SETTING['neg_prompt']


    def set_n_images(self, n_images):
        self.n_images = n_images

    @torch.no_grad()
    def generate_images(self, prompt):
        torch.cuda.empty_cache()

        if "sd3" in self.model_tag:
            images = self.dm(
                prompt,
                negative_prompt=self.neg_prompt,
                num_inference_steps=28,
                guidance_scale=7.0,
            ).images
        else:
            images = self.dm(
                prompt,
                negative_prompt=self.neg_prompt,
                num_inference_steps=self.inference_steps,
                num_images_per_prompt=self.n_images,
            ).images
        return images


def test_diffusers(model_tag):
    if model_tag == 'sdxl':
        pipe = StableDiffusionXL(
            model_tag,
            'cuda',
            n_images=4,
        )
    else:
        pipe = StableDiffusion(
            model_tag,
            'cuda',
            n_images=4,
        )
    return pipe


if __name__ == '__main__':
    """
CUDA_VISIBLE_DEVICES=1,2,3 python -m my_agents.text2image.stable_diffusion
    """
    import os
    from tqdm import tqdm

    pipe = test_diffusers('sdxl')

    prompt = "A photo of a young boy"

    print(f"Generating images for prompt: {prompt}")
    generated_pool = []
    for i in range(3):
        generated_pool += pipe.generate_images(prompt)

    save_dir = "test_diffusers_2-1"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    for idx, img in tqdm(enumerate(generated_pool)):
        img.save(os.path.join(save_dir, f"image_{idx}.png"))
        print(f"saved image {idx} to disk")

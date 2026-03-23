"""
================================================================================
Baseline Implementation: LETIG (Language-free Evolutionary Text-to-Image)
================================================================================

This file contains the implementation of the framework proposed in:
M.-Y. Ying and R.-T. Liaw, "A language-free evolutionary framework 
for text-to-image generation," pp. 01–08, 2024.

[Usage in this Project]
This script serves as the PRIMARY BASELINE for our proposed EDITOR framework. 
It is utilized to provide a quantitative and qualitative performance comparison 
against our ROI-guided evolutionary sampling with Stable Diffusion 3.5.

Note:
The core evolutionary logic and sampling mechanism follow the original 
methodology of Ying & Liaw (2024) to ensure a fair and rigorous benchmark.
================================================================================
"""

import os
import gc
import json
import torch
import numpy as np
import argparse, os
import folder_paths
import latent_preview
import safetensors.torch
from PIL import Image
from PIL.PngImagePlugin import PngInfo
import comfy.sd
import comfy.utils
import comfy.sample
import comfy.model_sampling
import comfy.model_management
from comfy.cli_args import args
from comfy.comfy_types import ComfyNodeABC
from evolution.Fitness_LETIG import FitnessEvaluator
from cmaes import SepCMA
from tqdm import tqdm, trange
from concurrent.futures import ThreadPoolExecutor

def load_checkpoint(ckpt_name):
    ckpt_path = folder_paths.get_full_path_or_raise("checkpoints", ckpt_name)
    model, clip, vae, _  = comfy.sd.load_checkpoint_guess_config(ckpt_path, output_vae=True, output_clip=True, embedding_directory=folder_paths.get_folder_paths("embeddings"))
    return model, clip, vae

def SD3LatentImage(width, height, batch_size, seed):
    device = comfy.model_management.intermediate_device()
    latent_image = torch.zeros([batch_size, 16, height // 8, width // 8], device=device)
    torch.manual_seed(seed)
    latent_noise = torch.randn([batch_size, 16, height // 8, width // 8], device=device)
    return latent_image ,latent_noise
    
def load_clip(clip_name1, clip_name2, clip_name3):
    clip_path1 = folder_paths.get_full_path_or_raise("text_encoders", clip_name1)
    clip_path2 = folder_paths.get_full_path_or_raise("text_encoders", clip_name2)
    clip_path3 = folder_paths.get_full_path_or_raise("text_encoders", clip_name3)
    clip = comfy.sd.load_clip(ckpt_paths=[clip_path1, clip_path2, clip_path3], embedding_directory=folder_paths.get_folder_paths("embeddings"))
    return clip

def encode(clip, text):
    if clip is None:
        raise RuntimeError("ERROR: clip input is invalid: None\n\nIf the clip is from a checkpoint loader node your checkpoint does not contain a valid clip or text encoder model.")
    tokens = clip.tokenize(text)
    Cond = clip.encode_from_tokens_scheduled(tokens)
    return Cond

def ModelSamplingSD3(model, shift=3.0, multiplier=1000):
    m = model.clone()

    sampling_base = comfy.model_sampling.ModelSamplingDiscreteFlow
    sampling_type = comfy.model_sampling.CONST

    class ModelSamplingAdvanced(sampling_base, sampling_type):
        pass

    model_sampling = ModelSamplingAdvanced(model.model.model_config)
    model_sampling.set_parameters(shift=shift, multiplier=multiplier)
    m.add_object_patch("model_sampling", model_sampling)
    return m
    
def flatten_latent(latent_tensor: torch.Tensor) -> np.ndarray:
    return latent_tensor.reshape(-1).cpu().numpy()

def reshape_latent(flat_array: np.ndarray, shape=(1, 16, 64, 64)) -> torch.Tensor:
    return torch.tensor(flat_array, dtype=torch.float32).view(*shape)
    
def fold_clip(x: torch.Tensor, b: float, s: float) -> torch.Tensor:
    x[x > b] = 2 * b - x[x > b]
    x[x < s] = 2 * s - x[x < s]

def ksampler(model, noise, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, callback, denoise=1.0, disable_noise=False, start_step=None, last_step=None, force_full_denoise=False):
    samples = comfy.sample.sample(model, noise, steps, cfg, sampler_name, scheduler, positive, negative, latent_image,
                                  denoise=denoise, disable_noise=disable_noise, start_step=start_step, last_step=last_step,
                                  force_full_denoise=force_full_denoise, noise_mask=None, callback=callback, disable_pbar=True, seed=seed)
    return samples

def decode(vae, samples):
    images = vae.decode(samples)
    if len(images.shape) == 5: 
        images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
    return images

def save_images(images, output_path, iteration, base_count):
    images = 255. * images[0].detach().cpu().numpy()
    img = Image.fromarray(np.clip(images, 0, 255).astype(np.uint8))
    file = f"{iteration}_{base_count:05}.png"
    img.save(os.path.join(output_path, file), compress_level=4)

def run_evolution(m, noise, vae, opt, PosCond, NegCond, latent, callback, output_path, Fitness):
    upperbound = 3
    lowerbound = -3
    base_count = len(os.listdir(output_path))
    flat = flatten_latent(noise)
    optimizer = SepCMA(mean=flat, sigma=0.2, population_size=100)
    with torch.no_grad():
        for iteration in trange(1, 51, desc="sampling"):
            fitness_list.clear()
            for _ in range(optimizer.population_size):
                x = optimizer.ask()
                latent_reshaped = reshape_latent(x)
                fold_clip(latent_reshaped, upperbound, lowerbound)

                samples = ksampler(m, latent_reshaped, opt.seed, opt.steps, opt.cfg, opt.sampler_name, opt.scheduler, PosCond, NegCond, latent, callback)
                images = decode(vae, samples)

                if opt.save_interval > 0 and iteration % opt.save_interval == 0:
                    save_images(images, output_path, iteration, base_count)
                    base_count += 1
                
                fitness = Fitness.compute_fitness(images.detach())
                fitness_list.append((x, -fitness))

            optimizer.tell(fitness_list)
            if optimizer.should_stop():
                break

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--prompt",
        type=str,
        default="a painting of a virus monster playing guitar",
        help="the prompt to render"
    )
    parser.add_argument(
        "--NegPrompt",
        type=str,
        default="",
        help="the prompt not to render"
    )
    parser.add_argument(
        "--outdir",
        type=str,
        nargs="?",
        help="dir to write results to",
        default="default"
    )
    parser.add_argument(
        "--skip_save",
        action='store_true',
        help="do not save individual samples. For speed measurements.",
    )
    parser.add_argument(
        "--save_interval", 
        type=int, 
        default=0, 
        help="Frequency of saving intermediate images (0 to disable)."
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=40,
        help="number of sampling steps",
    )
    parser.add_argument(
        "--sampler_name",
        type=str,
        default="dpmpp_2m",
        help="use which sampling",
    )
    parser.add_argument(
        "--scheduler",
        type=str,
        default="sgm_uniform",
        help="use which denoise",
    )
    parser.add_argument(
        "--H",
        type=int,
        default=512,
        help="image height, in pixel space",
    )
    parser.add_argument(
        "--W",
        type=int,
        default=512,
        help="image width, in pixel space",
    )
    parser.add_argument(
        "--n_samples",
        type=int,
        default=1,
        help="how many samples to produce for each given prompt. A.k.a. batch size",
    )
    parser.add_argument(
        "--cfg",
        type=float,
        default=8.0,
        help="Classifier-Free Guidance scale",
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default="sd3.5_medium.safetensors",
        help="path to checkpoint of model",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="the seed (for reproducible sampling)",
    )
    parser.add_argument(
        "--clips",
        type=str,
        nargs='+',
        default=["clip_g.safetensors", "clip_l.safetensors", "t5xxl.safetensors"],
        help="text encoder",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        nargs='+',
        default=0.5,
        help="text encoder",
    )
    opt = parser.parse_args()

    gc.collect()
    torch.cuda.empty_cache()

    clip = load_clip(*opt.clips)
    PosCond, NegCond = encode(clip, opt.prompt), encode(clip, opt.NegPrompt)
    del clip
    gc.collect()
    torch.cuda.empty_cache()

    model, _, vae = load_checkpoint(opt.ckpt)
    latent, noise = SD3LatentImage(opt.W, opt.H, opt.n_samples, opt.seed)
    m = ModelSamplingSD3(model)
    callback = latent_preview.prepare_callback(m, opt.steps)

    output_path = os.path.join(folder_paths.get_output_directory(), opt.outdir)
    os.makedirs(output_path, exist_ok=True)

    global fitness_list
    fitness_list = []

    Fitness = FitnessEvaluator(opt.prompt, 0.5, 0.5)

    run_evolution(m, noise, vae, opt, PosCond, NegCond, latent, callback, output_path, Fitness)

    print("All done!")


if __name__ == "__main__":
    main()

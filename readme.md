# AstroVision 2.0

![noisy photo, denoised photo, constellations drawn on it](images/results_images/synthetic_1.png)
*Left to right: a night-sky photo with heavy noise added, the same photo after the denoiser, and the constellations the solver found on the denoised one. (The photo is a synthetic sky, so the stars are faint; more examples further down.)*

AstroVision takes a noisy night-sky photo, cleans it with a modified U-Net, and then works out where the camera was pointing and draws the constellations on top. It started as my BYOP project ([v1 is here](https://github.com/prasadparth29-ops/BYOP_AstroVision)). Almost everything in this version is new: new dataset, new noise model, a rewritten plate solver and a proper evaluation.

The reason the two parts sit together is simple. A plate solver needs clean, sharp stars, and noise breaks it. I wanted to know if putting a denoiser in front of it actually helps, and by how much.

Two numbers from the results below:

- At heavy noise the U-Net scores 39.2 dB PSNR, against 34.3 dB for a tuned non-local-means filter and 21.8 dB for the noisy image.
- On 58 synthetic skies with heavy noise, the solver gets the right answer on 1 noisy photo and on 53 denoised ones.

## Denoiser results

I trained on real night photos taken with Pixel phones and added the noise myself (Poisson first, then Gaussian). Everything below is on a test set of 500 crops (256x256) from photos the model never saw. Light, medium and heavy are fixed noise levels with a fixed seed, so the numbers repeat. The full table, with how it was produced, is in [docs/evaluation_results.md](docs/evaluation_results.md).

| Noise level | No denoising | Non-local means | U-Net |
|---|---|---|---|
| light | 28.52 dB / 0.477 | 39.55 dB / 0.955 | 42.16 dB / 0.974 |
| medium | 25.14 dB / 0.332 | 37.05 dB / 0.932 | 41.13 dB / 0.968 |
| heavy | 21.82 dB / 0.207 | 34.27 dB / 0.878 | 39.16 dB / 0.948 |

*PSNR / SSIM. The gap to non-local means grows with the noise: 2.6 dB at light, 4.9 dB at heavy.*

![PSNR comparison](images/results_metrics/psnr_comparison.png)
![SSIM comparison](images/results_metrics/ssim_comparison.png)

Training curves on the validation set. The best checkpoint is epoch 313 (about 9 hours on a Kaggle GPU), and the curves are almost flat by then.

![loss, PSNR and SSIM during training](images/results_metrics/denoised_loss_psnr_ssim.png)

Two test crops, with PSNR in the titles:

![test crop 1](images/results_images/result_1.png)
![test crop 4](images/results_images/result_4.png)

And two full-size photos that were not in the training data, with synthetic noise added. The output has exactly the same size as the input, nothing is resized or cropped.

![real photo 1](images/results_images/real_1.png)
![real photo 2](images/results_images/real_2.png)

You can see what it costs: the faintest stars get smoothed away. The bright ones, which the solver needs, stay sharp.

## Constellation solver results

For each photo I ran the solver on the original, then on a noisy copy and on a denoised copy. A run counts as a success if it finds a fit that agrees with the fit it found on the original (stars land within 1% of the image diagonal). Only photos the solver could solve on the original are counted. The test skies are 60 synthetic photos made from the real HYG star catalogue, so I know exactly where the camera pointed. The solver found a fit on the original for 58 of them.

![solver success on noisy and denoised photos](images/results_metrics/solver_comparison.png)

| Noise level | Noisy photo | Denoised photo |
|---|---|---|
| light | 42 / 58 | 54 / 58 |
| medium | 16 / 58 | 57 / 58 |
| heavy | 1 / 58 | 53 / 58 |

Here is one of the 58, at heavy noise. On the noisy photo (middle) the solver returns a fit that is simply wrong, and on the denoised photo (right) it lands within 0.3 px of the fit on the original.

![solver on original, noisy and denoised](images/results_images/example_1.png)

That middle panel is also a weakness: on very noisy photos the solver can return a wrong fit instead of saying it found nothing. More about that in the limitations.

<details>
<summary>More examples (same photos as the experiment, noisy | denoised | constellations)</summary>

![synthetic 2](images/results_images/synthetic_2.png)
![synthetic 3](images/results_images/synthetic_3.png)
![synthetic 4](images/results_images/synthetic_4.png)
![synthetic 5](images/results_images/synthetic_5.png)

And the solver experiment's own pictures for the same photos (original | noisy | denoised, each with the solver's result):

![example 2](images/results_images/example_2.png)
![example 3](images/results_images/example_3.png)
![example 4](images/results_images/example_4.png)
![example 5](images/results_images/example_5.png)

</details>

I have not yet run the solver experiment on a set of real photos, only on the synthetic skies. The real-photo pictures above are denoising only.

## How it works

**Data.** The [AstroSmartphoneDataset](https://zenodo.org/records/14933725) has 4,832 wide-field night photos from four Pixel phones. Neighbouring shots are often almost identical, so I split by blocks of 25 consecutive files instead of photo by photo (otherwise test photos leak into training). That gives roughly 80% train, 10% validation and 10% test. Validation and test get one random 256x256 crop per held-out photo, and training uses the full photos with random crops cut on the fly. `prepare_data.py` does the split.

**Noise.** Poisson noise first (a signal-dependent shot noise), then Gaussian read noise. Training uses a random Poisson scale between 30 and 120 and a Gaussian sigma between 0 and 0.03, and leaves about one sample in five clean. The order matters: read noise is added by the electronics after the photons are counted, so it has to come second. It also puts noise back into the dark sky, which Poisson noise alone leaves almost clean.

**Model.** A modified U-Net with four down-steps (channels 32, 64, 128, 256, then 512 at the bottom), skip connections and LeakyReLU, about 7.8 million parameters ([model/unet.py](model/unet.py)). The idea comes from the Astro U-Net paper. My first version also had its extra input for exposure time, but I had no real exposure data, so I dropped it. L1 loss, Adam with a learning rate of 1e-5, batch size 10. Training ran in a Kaggle notebook ([notebooks/astrovision_training.ipynb](notebooks/astrovision_training.ipynb)).

**Plate solver** ([plate_solver.py](plate_solver.py)). It works from the star pattern alone:

1. Find star-like blobs (Laplacian of Gaussian, adaptive threshold) and keep the brightest ones.
2. Take groups of four stars and turn each into four numbers that do not change if the photo is rotated, scaled or shifted (a "quad hash").
3. Build the same hashes for the 288 brightest catalogue stars (magnitude below 3.5) and look for matches.
4. Fit the mapping between sky and pixels with RANSAC. The sky is projected on a tangent plane first, because that is what a camera sees.
5. Check the fit: the matched stars must be spread over the picture, and the other bright stars it predicts must land on a blob.
6. Draw the constellation lines from `ConstellationLines.csv`.

The first version of this solver was my own code, based on a paper by Jamal, Abid and Ismail. I rewrote parts of it after it failed on a photo it should have solved.

## Running it
```
git clone https://github.com/prasadparth29-ops/AstroVision-v2.git
cd AstroVision-v2
pip install -r requirements.txt
```

The weights (`epoch_best_loss313.pth`, 31 MB) are in the repo. For the solver you also need the star catalogue, `hygdata_v41.csv`, from the [HYG database](https://github.com/astronexus/HYG-Database) (file `hyg/CURRENT/hygdata_v41.csv`). Put it in the repo's top folder. The dataset is only needed if you want to redo the training split.

Everything is run from the top folder:

```
python prepare_data.py            # split the dataset (needs AstroSmartphoneDataset/ next to it)
python low_medium_heavy.py        # PSNR / SSIM for no denoising, non-local means and the U-Net, plus example crops
python denoise_test1.py           # denoise your own photos from test_1/ at full size
python make_synthetic_skies.py    # make synthetic_images/ (with truth.csv)
python solver_experiment.py       # the real-vs-synthetic experiment (photos in real_images/ and synthetic_images/)
python complete_check.py          # noisy | denoised | constellations, for the same photos as the experiment
python plate_solver.py            # solver demo on one photo named test2.jpg
```

## What's where

```
plate_solver.py            the solver
make_synthetic_skies.py    synthetic sky photos from the HYG catalogue
solver_experiment.py       noisy vs denoised, success rates and graphs
complete_check.py          the 1x3 pictures
low_medium_heavy.py        denoiser evaluation (the table above)
denoise_test1.py           denoise your own photos
prepare_data.py            dataset split
model/unet.py              the network
notebooks/                 the Kaggle training notebook
docs/                      evaluation table
images/                    the pictures in this README
```

## Limitations

- The noise is simulated. The model has never been tested on real camera noise, only on noise I generated.
- The "clean" photos the model learns from were already stacked and denoised by the phone, so it learns to match that look. All photos are from Pixel phones, other cameras are untested.
- The synthetic skies have perfect round stars. Real stars are messier, so the solver numbers are best read as "how much does denoising help when the stars are cleanly defined".
- The solver needs at least six stars brighter than magnitude 3.5 in the picture. A narrow or very faint field cannot be solved. It assumes a pinhole camera, so strong lens distortion will hurt.
- On noisy photos the solver can return a wrong fit instead of "no fit" (see the example above). My success count catches this because it compares with the original photo, but the solver itself does not know.
- The faintest stars are smoothed away by the denoiser.

## How I built this

My first version had a lot of gaps. I didn't know enough theory yet, and it showed in the results. I started version 2 because the project felt unfinished. This time I used real phone photos (AstroSmartphoneDataset), redid the noise as Poisson then Gaussian, and kept the same U-Net but dropped the extra `etr` input. In version 1 that input was just a random number, not real exposure data, so the network had nothing to learn from it.

I took help of Claude (claude.ai) for this version. It helped me find and fix the bugs in my plate solver (the quad hash order, how stars were paired, and the sky projection). It also wrote the synthetic-sky generator and the experiment scripts, and the docs. I ran the training on Kaggle, ran every script, and checked the results.

## Credits and licences

- Photos: [AstroSmartphoneDataset](https://zenodo.org/records/14933725) by Parisot and Fernandes (2025), CC BY-NC 4.0. Because the weights were trained on it, please treat them as non-commercial. The mountain photo in the real-photo examples is by Marek Piwnicki on Pexels. The other real photo is my own.
- Star catalogue: [HYG database](https://github.com/astronexus/HYG-Database), CC BY-SA 4.0.
- Constellation lines: [ConstellationLines](https://doi.org/10.5281/zenodo.10401591) by Marc van der Sluys, CC BY 4.0 (the file `ConstellationLines.csv` in this repo).
- Vojtekova et al. (2021), Learning to denoise astronomical images with U-nets, MNRAS 503, 3204.
- Ronneberger et al. (2015), U-Net.
- Jamal, Abid and Ismail (2024), Intelligent constellation detection using pattern recognition, Physica Scripta 99, 076011.
- The quad-hash idea is the one used by astrometry.net (Lang et al., 2010).

My own code is under the MIT licence (see [LICENSE](LICENSE)). The data and weights keep the licences listed above.
